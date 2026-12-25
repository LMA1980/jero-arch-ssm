//! Hybrid Mamba-2 + GQA recipes for `Zaya-1` (`"zaya1"`), `Metis-1.6` (`"metis16"`), and
//! `PLaMo-2` (`"plamo2"`) with unified `dt_bias` / `A_log` / `mixer` tensor resolution.
//!
//! Supports both GGUF (`blk.{l}.ssm_*`) and Hugging Face `SafeTensors`
//! (`model.layers.{l}.mixer.*`, `backbone.layers.{l}.mixer.*`, `model.layers.{l}.mamba.*`)
//! checkpoints, O(1) double-buffered ping-pong recurrent state slots, optional sparse `MoE`
//! dispatch, and strict fail-closed validation.

use core::mem::size_of;
use std::sync::Arc;

use jero_core::{
    ArchRecipe, ExecutionContext, GgufFile, K3Error, KvGeometry, ModelMetadata, ModelWeights,
    QuantType, SafeTensorsFile,
};
use jero_kernels_rvv::{
    RopeType, mamba2_conv1d_silu_chunk_f32, mamba2_conv1d_silu_step, mamba2_ssd_chunk_scan_f32,
    mamba2_ssd_state_step_f32,
};

use crate::arena::{PingPongRecurrentArena, RECURRENT_HEADER_FLOATS};
use crate::cache::{
    CachedLayerFlags, CachedModelState, cached_layer_flags_with, cached_mamba_a_neg_with,
    cached_optional_f32_with, cached_required_f32_with, cached_ssm_heads_hint_with,
    model_cache_for, with_tls_scratch,
};
use crate::dense::{
    DenseAttnLayerSpec, DenseScratch, dispatch_moe_ffn_batch, finalize_scaled_logits_with_prequant,
    rmsnorm_standard, router_present, run_decode_with, run_dense_attention_prefill_scaled,
    run_dense_attention_sublayer_scaled, run_dense_swiglu_ffn_cached, run_dense_swiglu_ffn_prefill,
};
use crate::hybrid::partition_hybrid_arena;
use crate::mamba2::{MambaScratch, apply_grouped_ssm_norm, resolve_divisible_ssm_geometry};
use crate::schedule::{
    HybridLayerKind, KV_BLOCK_SIZE, estimate_hybrid_ssm_arena_bytes,
    resolve_hybrid_schedule_by_probe,
};
use crate::weights::{
    embed_token_into, has_any_tensor, is_supported_quant, matmul_linear_batch_strict_with_prequant,
    project_linear_into_with_prequant, resolve_optional_tensor, resolve_required_tensor,
    tensor_bounds_err,
};

/// Canonical architecture identifier for `Zaya-1`.
pub const ZAYA1_ARCH_ID: &str = "zaya1";

/// Canonical architecture identifier for `Metis-1.6`.
pub const METIS16_ARCH_ID: &str = "metis16";

/// Canonical architecture identifier for `PLaMo-2`.
pub const PLAMO2_ARCH_ID: &str = "plamo2";

/// Shared configuration and execution kernel for `zaya1`, `metis16`, and `plamo2`.
#[derive(Debug, Clone)]
pub struct HybridVariantConfig {
    /// Exact architecture identifier (`"zaya1"`, `"metis16"`, or `"plamo2"`).
    pub architecture_id: &'static str,
    /// Per-layer dispatch schedule mapping each layer to compact KV or recurrent slots.
    pub layer_schedule: Vec<HybridLayerKind>,
    /// Model embedding and hidden dimension.
    pub hidden_dim: usize,
    /// Dense `SwiGLU` MLP intermediate dimension.
    pub ffn_dim: usize,
    /// Attention query head count.
    pub n_heads_q: usize,
    /// Attention key/value head count (`GQA`).
    pub n_heads_kv: usize,
    /// Scalar dimension per attention head.
    pub head_dim: usize,
    /// Mamba-2 inner expansion width (`ssm.inner_size`).
    pub d_inner: usize,
    /// Mamba-2 causal depthwise convolution width (`ssm.conv_kernel`).
    pub d_conv: usize,
    /// Mamba-2 state dimension (`ssm.state_size`).
    pub d_state: usize,
    /// Mamba-2 SSM head count (`ssm.time_step_rank`; `0` auto-infers from `ssm_a`/`A_log`).
    pub ssm_heads: usize,
    /// Mamba-2 B/C group count (`ssm.group_count`).
    pub n_groups: usize,
    /// Output vocabulary size.
    pub vocab_size: usize,
    /// `RMSNorm` epsilon.
    pub rms_eps: f32,
    /// `RoPE` base frequency (`rope.freq_base`).
    pub rope_theta: f32,
    /// Whether attention layers apply rotary embeddings.
    pub use_rope: bool,
    /// `RoPE` memory layout (`Norm` for GGUF checkpoints, `NeoX` for Hugging Face `SafeTensors`).
    pub rope_type: RopeType,
    /// Optional explicit QK attention score scale overriding `1 / sqrt(head_dim)`.
    pub attention_scale: Option<f32>,
    /// Number of routed `MoE` experts (`0` for dense-only checkpoints).
    pub num_experts: usize,
    /// Active routed experts selected per token when `num_experts > 0`.
    pub num_experts_per_tok: usize,
    /// Per-expert feed-forward intermediate dimension when `num_experts > 0`.
    pub expert_ffn_dim: usize,
}

impl HybridVariantConfig {
    /// Creates default configuration matching `Zaya-1` (`"zaya1"`).
    #[must_use]
    pub fn zaya1() -> Self {
        Self {
            architecture_id: ZAYA1_ARCH_ID,
            layer_schedule: default_variant_schedule(ZAYA1_ARCH_ID, 28),
            hidden_dim: 2048,
            ffn_dim: 8192,
            n_heads_q: 16,
            n_heads_kv: 4,
            head_dim: 128,
            d_inner: 4096,
            d_conv: 4,
            d_state: 64,
            ssm_heads: 0,
            n_groups: 4,
            vocab_size: 65_536,
            rms_eps: 1e-5,
            rope_theta: 100_000.0,
            use_rope: true,
            rope_type: RopeType::Norm,
            attention_scale: None,
            num_experts: 0,
            num_experts_per_tok: 2,
            expert_ffn_dim: 0,
        }
    }

    /// Creates default configuration matching `Metis-1.6` (`"metis16"`).
    #[must_use]
    pub fn metis16() -> Self {
        Self {
            architecture_id: METIS16_ARCH_ID,
            layer_schedule: default_variant_schedule(METIS16_ARCH_ID, 24),
            hidden_dim: 2048,
            ffn_dim: 5632,
            n_heads_q: 16,
            n_heads_kv: 4,
            head_dim: 128,
            d_inner: 4096,
            d_conv: 4,
            d_state: 64,
            ssm_heads: 0,
            n_groups: 4,
            vocab_size: 65_536,
            rms_eps: 1e-5,
            rope_theta: 100_000.0,
            use_rope: true,
            rope_type: RopeType::Norm,
            attention_scale: None,
            num_experts: 0,
            num_experts_per_tok: 2,
            expert_ffn_dim: 0,
        }
    }

    /// Creates default configuration matching `PLaMo-2` (`"plamo2"`).
    #[must_use]
    pub fn plamo2() -> Self {
        Self {
            architecture_id: PLAMO2_ARCH_ID,
            layer_schedule: default_variant_schedule(PLAMO2_ARCH_ID, 32),
            hidden_dim: 4096,
            ffn_dim: 11_008,
            n_heads_q: 32,
            n_heads_kv: 8,
            head_dim: 128,
            d_inner: 4096,
            d_conv: 4,
            d_state: 64,
            ssm_heads: 0,
            n_groups: 1,
            vocab_size: 99_584,
            rms_eps: 1e-5,
            rope_theta: 10_000.0,
            use_rope: true,
            rope_type: RopeType::Norm,
            attention_scale: None,
            num_experts: 0,
            num_experts_per_tok: 2,
            expert_ffn_dim: 0,
        }
    }

    fn for_arch(arch: &'static str) -> Self {
        match arch {
            ZAYA1_ARCH_ID => Self::zaya1(),
            METIS16_ARCH_ID => Self::metis16(),
            _ => Self::plamo2(),
        }
    }

    fn from_metadata(arch: &'static str, metadata: &ModelMetadata) -> Self {
        let mut cfg = Self::for_arch(arch);
        let num_layers = if metadata.layer_count() > 0 {
            metadata.layer_count()
        } else {
            cfg.layer_schedule.len()
        };
        cfg.layer_schedule =
            resolve_variant_schedule_from_metadata(arch, num_layers, Some(metadata));
        if metadata.embedding_dim() > 0 {
            cfg.hidden_dim = metadata.embedding_dim();
        }
        if let Some(tensor_ffn) =
            infer_variant_ffn_from_descriptors(metadata.tensors(), cfg.hidden_dim, num_layers)
        {
            cfg.ffn_dim = tensor_ffn;
        } else if let Some(ffn) = metadata.feed_forward_length().filter(|&v| v > 0) {
            cfg.ffn_dim = ffn;
        }
        if metadata.head_count() > 0 {
            cfg.n_heads_q = metadata.head_count();
        }
        if metadata.head_count_kv() > 0 {
            cfg.n_heads_kv = metadata.head_count_kv();
        } else if let Some(&first_kv) = metadata.head_count_kv_per_layer().iter().find(|&&v| v > 0)
        {
            cfg.n_heads_kv = first_kv;
        }
        if let Some(kl) = metadata.key_length().filter(|&v| v > 0) {
            cfg.head_dim = kl;
        } else if cfg.n_heads_q > 0 && cfg.hidden_dim >= cfg.n_heads_q {
            cfg.head_dim = (cfg.hidden_dim / cfg.n_heads_q).max(1);
        }
        if let Some(d_inner) = metadata.ssm_inner_size() {
            cfg.d_inner = d_inner;
        } else if metadata.embedding_dim() > 0 {
            cfg.d_inner = metadata.embedding_dim().saturating_mul(2);
        }
        if let Some(d_conv) = metadata.ssm_conv_kernel() {
            cfg.d_conv = d_conv;
        }
        if let Some(d_state) = metadata.ssm_state_size() {
            cfg.d_state = d_state;
        }
        if let Some(rank) = metadata.ssm_time_step_rank() {
            cfg.ssm_heads = rank;
        }
        if let Some(groups) = metadata.ssm_group_count() {
            cfg.n_groups = groups;
        }
        if let Some(vocab) = metadata.vocab_size() {
            cfg.vocab_size = vocab;
        }
        if let Some(eps) = metadata.rms_norm_eps() {
            cfg.rms_eps = eps;
        }
        if let Some(theta) = metadata.rope_freq_base() {
            cfg.rope_theta = theta;
        }
        if metadata.attention_scale().is_some() {
            cfg.attention_scale = metadata.attention_scale();
        }
        if let Some(ec) = metadata.expert_count() {
            cfg.num_experts = ec;
        }
        if let Some(euc) = metadata.expert_used_count() {
            cfg.num_experts_per_tok = euc;
        }
        if let Some(eff) = metadata.expert_feed_forward_length() {
            cfg.expert_ffn_dim = eff;
        }
        cfg
    }

    fn from_gguf(arch: &'static str, gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let found = gguf.architecture();
        if found != arch {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!("expected '{arch}' in GGUF, found '{found}'"),
            });
        }
        let meta = gguf.metadata();
        let mut cfg = Self::from_metadata(arch, meta);
        if meta.layer_count() == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!("{arch} GGUF missing positive block_count"),
            });
        }
        if meta.embedding_dim() == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!("{arch} GGUF missing positive embedding_length"),
            });
        }
        let num_layers = meta.layer_count();
        cfg.layer_schedule = resolve_variant_layer_schedule(arch, num_layers, Some(meta), gguf);
        if let Some(tensor_ffn) = infer_variant_ffn_from_weights(gguf, cfg.hidden_dim, num_layers) {
            cfg.ffn_dim = tensor_ffn;
        }
        if let Some(val) = lookup_variant_gguf_f32(
            arch,
            gguf,
            &format!("{arch}.attention.layer_norm_rms_epsilon"),
        )? {
            cfg.rms_eps = val;
        }
        if let Some(val) = lookup_variant_gguf_f32(arch, gguf, &format!("{arch}.rope.freq_base"))? {
            cfg.rope_theta = val;
        }
        if let Some(val) = lookup_variant_gguf_f32(arch, gguf, &format!("{arch}.attention.scale"))?
        {
            cfg.attention_scale = Some(val);
        }
        cfg.validate_config()?;
        Ok(cfg)
    }

    fn from_safetensors(arch: &'static str, st: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
        let found = st.architecture();
        if found != arch {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!("expected '{arch}' in SafeTensors, found '{found}'"),
            });
        }
        let meta = st.metadata();
        let mut cfg = Self::from_metadata(arch, meta);
        cfg.rope_type = RopeType::NeoX;
        if meta.layer_count() == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!("{arch} SafeTensors missing layers"),
            });
        }
        if meta.embedding_dim() == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!("{arch} SafeTensors missing positive embedding_dim"),
            });
        }
        let num_layers = meta.layer_count();
        cfg.layer_schedule = resolve_variant_layer_schedule(arch, num_layers, Some(meta), st);
        if let Some(tensor_ffn) = infer_variant_ffn_from_weights(st, cfg.hidden_dim, num_layers) {
            cfg.ffn_dim = tensor_ffn;
        }
        cfg.apply_safetensors_overrides(arch, st)?;
        cfg.validate_config()?;
        Ok(cfg)
    }

    fn apply_safetensors_overrides(
        &mut self,
        arch: &'static str,
        st: &SafeTensorsFile<'_>,
    ) -> Result<(), K3Error> {
        if let Some(v) = lookup_variant_st_usize(
            arch,
            st,
            &[
                &format!("{arch}.attention.head_count"),
                "num_attention_heads",
            ],
        )? {
            self.n_heads_q = v;
        }
        if let Some(v) = lookup_variant_st_usize(
            arch,
            st,
            &[
                &format!("{arch}.attention.head_count_kv"),
                "num_key_value_heads",
            ],
        )? {
            self.n_heads_kv = v;
        }
        if let Some(v) = lookup_variant_st_usize(
            arch,
            st,
            &[&format!("{arch}.attention.key_length"), "head_dim"],
        )? {
            self.head_dim = v;
        }
        if let Some(v) = lookup_variant_st_usize(
            arch,
            st,
            &[&format!("{arch}.ssm.inner_size"), "ssm_inner_size"],
        )? {
            self.d_inner = v;
        }
        if let Some(v) =
            lookup_variant_st_usize(arch, st, &[&format!("{arch}.ssm.conv_kernel"), "d_conv"])?
        {
            self.d_conv = v;
        }
        if let Some(v) =
            lookup_variant_st_usize(arch, st, &[&format!("{arch}.ssm.state_size"), "d_state"])?
        {
            self.d_state = v;
        }
        if let Some(v) = lookup_variant_st_usize(
            arch,
            st,
            &[&format!("{arch}.ssm.time_step_rank"), "ssm_heads"],
        )? {
            self.ssm_heads = v;
        }
        if let Some(v) =
            lookup_variant_st_usize(arch, st, &[&format!("{arch}.ssm.group_count"), "n_groups"])?
        {
            self.n_groups = v;
        }
        if let Some(v) =
            lookup_variant_st_f32(arch, st, &[&format!("{arch}.rope.freq_base"), "rope_theta"])?
        {
            self.rope_theta = v;
        }
        if let Some(v) = lookup_variant_st_f32(
            arch,
            st,
            &[
                &format!("{arch}.attention.layer_norm_rms_epsilon"),
                "rms_norm_eps",
            ],
        )? {
            self.rms_eps = v;
        }
        if let Some(v) = lookup_variant_st_f32(
            arch,
            st,
            &[&format!("{arch}.attention.scale"), "attention_scale"],
        )? {
            self.attention_scale = Some(v);
        }
        Ok(())
    }

    /// Validates all structural dimensions, layer schedule slots, and numeric parameters fail-closed.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if any invariant fails.
    pub fn validate_config(&self) -> Result<(), K3Error> {
        let reject = |reason: String| K3Error::CapabilityMismatch {
            architecture: self.architecture_id.to_owned(),
            reason,
        };
        if self.layer_schedule.is_empty() {
            return Err(reject("layer_schedule cannot be empty".to_owned()));
        }
        if self.hidden_dim == 0
            || self.ffn_dim == 0
            || self.n_heads_q == 0
            || self.n_heads_kv == 0
            || self.head_dim == 0
            || self.d_inner == 0
            || self.d_state == 0
            || self.n_groups == 0
        {
            return Err(reject(
                "hybrid variant dimensions must all be greater than zero".to_owned(),
            ));
        }
        if self.d_conv < 2 {
            return Err(reject(format!("d_conv must be >= 2, got {}", self.d_conv)));
        }
        if self.head_dim % 2 != 0 {
            return Err(reject(format!(
                "head_dim ({}) must be even for RoPE",
                self.head_dim
            )));
        }
        if self.n_heads_kv > self.n_heads_q || self.n_heads_q % self.n_heads_kv != 0 {
            return Err(reject(format!(
                "n_heads_q ({}) must be a positive multiple of n_heads_kv ({})",
                self.n_heads_q, self.n_heads_kv
            )));
        }
        if self.d_inner % self.n_groups != 0 {
            return Err(reject(format!(
                "d_inner ({}) must be divisible by n_groups ({})",
                self.d_inner, self.n_groups
            )));
        }
        if self.ssm_heads > 0
            && (self.d_inner % self.ssm_heads != 0 || self.ssm_heads % self.n_groups != 0)
        {
            return Err(reject(format!(
                "ssm_heads ({}) must divide d_inner ({}) and be divisible by n_groups ({})",
                self.ssm_heads, self.d_inner, self.n_groups
            )));
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return Err(reject(
                "rms_eps must be finite and strictly positive".to_owned(),
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(reject(
                "rope_theta must be finite and strictly positive".to_owned(),
            ));
        }
        if self.attention_scale.is_some_and(|s| !s.is_finite()) {
            return Err(reject("attention_scale must be finite".to_owned()));
        }
        if self.num_experts > 0
            && (self.num_experts_per_tok == 0 || self.num_experts_per_tok > self.num_experts)
        {
            return Err(reject(format!(
                "num_experts_per_tok ({}) must be in 1..={}",
                self.num_experts_per_tok, self.num_experts
            )));
        }
        validate_schedule_slots(self.architecture_id, &self.layer_schedule)?;
        Ok(())
    }

    /// Returns the number of GQA attention layers and recurrent Mamba-2 layers in `layer_schedule`.
    #[must_use]
    pub fn layer_counts(&self) -> (usize, usize) {
        let attn = self
            .layer_schedule
            .iter()
            .filter(|k| matches!(k, HybridLayerKind::GqaAttention { .. }))
            .count();
        (attn, self.layer_schedule.len().saturating_sub(attn))
    }

    /// Returns the validated [`KvGeometry`] covering attention layers, or `Ok(None)` when the
    /// schedule contains only recurrent SSM layers.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if configuration validation fails, `n_ctx == 0`, or sizing overflows.
    pub fn kv_geometry(&self, n_ctx: usize) -> Result<Option<KvGeometry>, K3Error> {
        self.validate_config()?;
        if n_ctx == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.architecture_id.to_owned(),
                reason: "requested context length n_ctx must be greater than zero".to_owned(),
            });
        }
        let (attn_layers, _) = self.layer_counts();
        if attn_layers == 0 {
            return Ok(None);
        }
        KvGeometry::new(attn_layers, self.n_heads_kv, self.head_dim, n_ctx, None).map(Some)
    }

    /// Returns the checked per-layer O(1) recurrent slot element count (`f32`) covering both
    /// `x`-only and `xBC` causal convolution layouts.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if dimensions are invalid or arithmetic overflows `usize`.
    pub fn recurrent_slot_floats(&self) -> Result<usize, K3Error> {
        self.validate_config()?;
        let bc_dim = self
            .n_groups
            .checked_mul(self.d_state)
            .ok_or_else(|| variant_overflow_err(self.architecture_id, "bc_dim overflowed usize"))?;
        let xbc_channels = bc_dim
            .checked_mul(2)
            .and_then(|v| v.checked_add(self.d_inner))
            .ok_or_else(|| {
                variant_overflow_err(self.architecture_id, "xBC conv channels overflowed usize")
            })?;
        let conv_elems = xbc_channels.checked_mul(self.d_conv - 1).ok_or_else(|| {
            variant_overflow_err(self.architecture_id, "conv state elements overflowed usize")
        })?;
        let ssm_elems = self.d_inner.checked_mul(self.d_state).ok_or_else(|| {
            variant_overflow_err(self.architecture_id, "ssm state elements overflowed usize")
        })?;
        conv_elems.checked_add(ssm_elems).ok_or_else(|| {
            variant_overflow_err(self.architecture_id, "slot elements overflowed usize")
        })
    }

    fn effective_schedule(&self, weights: &dyn ModelWeights) -> Vec<HybridLayerKind> {
        if weights.tensor_count() > 0 {
            let (probed, saw_known) =
                probe_variant_schedule(self.layer_schedule.len().max(1), |n| {
                    weights.contains_tensor(n)
                });
            if saw_known {
                return probed;
            }
        }
        self.layer_schedule.clone()
    }

    fn resolve_ssm_geometry(
        &self,
        cache: Option<&CachedModelState>,
        schedule: &[HybridLayerKind],
        weights: &dyn ModelWeights,
    ) -> Result<(usize, usize, usize), K3Error> {
        let req_heads = if self.ssm_heads > 0 {
            self.ssm_heads
        } else {
            cached_ssm_heads_hint_with(cache, || {
                let first_ssm = schedule
                    .iter()
                    .position(|k| matches!(k, HybridLayerKind::Mamba2Ssd { .. }))?;
                let a_g = format!("blk.{first_ssm}.ssm_a");
                let a_m = format!("model.layers.{first_ssm}.mixer.A_log");
                let a_b = format!("backbone.layers.{first_ssm}.mixer.A_log");
                let a_h = format!("model.layers.{first_ssm}.mamba.A_log");
                let d_g = format!("blk.{first_ssm}.ssm_d");
                let d_m = format!("model.layers.{first_ssm}.mixer.D");
                let view = resolve_optional_tensor(weights, &[&a_g, &a_m, &a_b, &a_h, &d_g, &d_m])
                    .ok()??;
                let elems = view.num_elements();
                if elems > 0 { Some(elems) } else { None }
            })
            .unwrap_or(self.n_heads_q)
        };
        let (ssm_heads, ssm_head_dim, n_groups) =
            resolve_divisible_ssm_geometry(self.d_inner, req_heads, self.n_groups);
        if self.ssm_heads > 0 && (ssm_heads != self.ssm_heads || n_groups != self.n_groups) {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.architecture_id.to_owned(),
                reason: format!(
                    "SSM geometry not divisible: d_inner={}, ssm_heads={}, n_groups={}",
                    self.d_inner, self.ssm_heads, self.n_groups
                ),
            });
        }
        Ok((ssm_heads, ssm_head_dim, n_groups))
    }

    fn run_ffn_batch(
        &self,
        cache: Option<&CachedModelState>,
        layer: usize,
        seq_len: usize,
        norm_in: &[f32],
        weights: &dyn ModelWeights,
        scratch: &mut DenseScratch,
    ) -> Result<(), K3Error> {
        if self.num_experts > 0 && router_present(weights, layer) {
            let eff_exp_ffn = if self.expert_ffn_dim > 0 {
                self.expert_ffn_dim
            } else {
                self.ffn_dim
            };
            scratch.ffn_out.resize(seq_len * self.hidden_dim, 0.0);
            let mut ffn_out = std::mem::take(&mut scratch.ffn_out);
            let res = dispatch_moe_ffn_batch(
                cache,
                &mut ffn_out[..seq_len * self.hidden_dim],
                norm_in,
                seq_len,
                self.hidden_dim,
                layer,
                self.num_experts,
                self.num_experts_per_tok,
                eff_exp_ffn,
                weights,
                scratch,
            );
            scratch.ffn_out = ffn_out;
            res
        } else if seq_len == 1 {
            run_dense_swiglu_ffn_cached(
                cache,
                layer,
                self.hidden_dim,
                self.ffn_dim,
                norm_in,
                weights,
                scratch,
            )
        } else {
            run_dense_swiglu_ffn_prefill(
                layer,
                seq_len,
                self.hidden_dim,
                self.ffn_dim,
                norm_in,
                weights,
                scratch,
            )
        }
    }

    fn attn_layer_flags(
        cache: Option<&CachedModelState>,
        weights: &dyn ModelWeights,
        layer: usize,
    ) -> CachedLayerFlags {
        cached_layer_flags_with(cache, layer, || {
            CachedLayerFlags::default()
                .with_qk_norm(has_any_tensor(
                    weights,
                    &[
                        &format!("blk.{layer}.attn_q_norm.weight"),
                        &format!("blk.{layer}.attn_k_norm.weight"),
                        &format!("model.layers.{layer}.self_attn.q_layernorm.weight"),
                        &format!("model.layers.{layer}.self_attn.k_layernorm.weight"),
                    ],
                ))
                .with_qkv_bias(has_any_tensor(
                    weights,
                    &[
                        &format!("blk.{layer}.attn_q.bias"),
                        &format!("blk.{layer}.attn_k.bias"),
                        &format!("blk.{layer}.attn_v.bias"),
                        &format!("model.layers.{layer}.self_attn.q_proj.bias"),
                        &format!("model.layers.{layer}.self_attn.k_proj.bias"),
                        &format!("model.layers.{layer}.self_attn.v_proj.bias"),
                    ],
                ))
                .with_o_bias(has_any_tensor(
                    weights,
                    &[
                        &format!("blk.{layer}.attn_output.bias"),
                        &format!("model.layers.{layer}.self_attn.o_proj.bias"),
                    ],
                ))
        })
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "single-token execution across heterogeneous GQA attention and mixer Mamba-2 layers"
    )]
    fn execute_single_token(
        &self,
        cache: Option<&CachedModelState>,
        step: (u32, usize, usize, usize),
        logits: &mut [f32],
        kv_cache: &mut [f32],
        weights: &dyn ModelWeights,
        dense_scratch: &mut DenseScratch,
        mamba_scratch: &mut MambaScratch,
    ) -> Result<(), K3Error> {
        self.validate_config()?;
        let (tok, pos, seq_len, n_ctx) = step;
        let schedule = self.effective_schedule(weights);
        validate_schedule_slots(self.architecture_id, &schedule)?;
        let num_kv_layers = schedule
            .iter()
            .filter(|k| matches!(k, HybridLayerKind::GqaAttention { .. }))
            .count();
        let num_rec_layers = schedule.len().saturating_sub(num_kv_layers);
        let (ssm_heads, ssm_head_dim, n_groups) =
            self.resolve_ssm_geometry(cache, &schedule, weights)?;
        let rec_slot_floats = self.recurrent_slot_floats()?;
        let rec_needed = if num_rec_layers > 0 {
            RECURRENT_HEADER_FLOATS.saturating_add(2 * num_rec_layers * rec_slot_floats)
        } else {
            0
        };
        let kv_dim = self.n_heads_kv * self.head_dim;
        let (kv_region_len, rec_end) = partition_hybrid_arena(
            kv_cache.len(),
            num_kv_layers,
            num_rec_layers,
            kv_dim,
            n_ctx,
            rec_needed,
        );
        let (kv_region, rest) = kv_cache.split_at_mut(kv_region_len);
        let rec_len = rec_end.saturating_sub(kv_region_len).min(rest.len());
        let rec_region = &mut rest[..rec_len];

        let mut rec_arena =
            PingPongRecurrentArena::open(rec_region, num_rec_layers, rec_slot_floats);
        if pos == 0 {
            rec_arena.reset();
        }

        let hidden_dim = self.hidden_dim;
        dense_scratch.hidden.resize(hidden_dim, 0.0);
        let mut hidden = std::mem::take(&mut dense_scratch.hidden);
        if let Err(err) = embed_token_into(tok, hidden_dim, weights, &mut hidden) {
            dense_scratch.hidden = hidden;
            return Err(err);
        }

        let base_spec = DenseAttnLayerSpec {
            ffn_dim: self.ffn_dim,
            n_heads_q: self.n_heads_q,
            n_heads_kv: self.n_heads_kv,
            head_dim: self.head_dim,
            rms_eps: self.rms_eps,
            rope_theta: self.rope_theta,
            rope_type: self.rope_type,
            use_rope: self.use_rope,
            layer_flags: CachedLayerFlags::default(),
            sliding_window: None,
        };
        let layer_stride = kv_region.len().checked_div(num_kv_layers).unwrap_or(0);
        let mut slot_buf = std::mem::take(&mut mamba_scratch.slot_buf);
        slot_buf.resize(rec_slot_floats, 0.0);

        let res = (|| -> Result<(), K3Error> {
            for (layer, &kind) in schedule.iter().enumerate() {
                match kind {
                    HybridLayerKind::GqaAttention { kv_layer_slot } => {
                        let layer_kv = if kv_layer_slot < num_kv_layers
                            && layer_stride > 0
                            && (kv_layer_slot + 1) * layer_stride <= kv_region.len()
                        {
                            &mut kv_region
                                [kv_layer_slot * layer_stride..(kv_layer_slot + 1) * layer_stride]
                        } else {
                            &mut kv_region[..0]
                        };
                        let mut layer_spec = base_spec;
                        layer_spec.layer_flags = Self::attn_layer_flags(cache, weights, layer);
                        run_dense_attention_sublayer_scaled(
                            cache,
                            layer_spec,
                            layer,
                            pos,
                            seq_len,
                            &mut hidden,
                            layer_kv,
                            weights,
                            self.attention_scale,
                            1.0,
                            dense_scratch,
                        )?;
                    }
                    HybridLayerKind::Mamba2Ssd {
                        recurrent_layer_slot,
                    }
                    | HybridLayerKind::Lfm2ShortConv {
                        recurrent_layer_slot,
                    } => {
                        let norm_w = read_variant_input_norm(cache, weights, layer, hidden_dim)?;
                        dense_scratch.norm_hidden.resize(hidden_dim, 0.0);
                        rmsnorm_standard(
                            &mut dense_scratch.norm_hidden[..hidden_dim],
                            &hidden,
                            &norm_w,
                            self.rms_eps,
                        )?;
                        rec_arena.read_slot(recurrent_layer_slot, &mut slot_buf);
                        run_variant_mixer_step(
                            cache,
                            layer,
                            &dense_scratch.norm_hidden[..hidden_dim],
                            &mut hidden,
                            &mut slot_buf,
                            (
                                self.d_inner,
                                self.d_conv,
                                self.d_state,
                                ssm_heads,
                                ssm_head_dim,
                                n_groups,
                            ),
                            self.rms_eps,
                            weights,
                            mamba_scratch,
                        )?;
                        rec_arena.write_staging_slot(recurrent_layer_slot, &slot_buf);
                    }
                }

                let ffn_norm_w = read_variant_ffn_norm(cache, weights, layer, hidden_dim)?;
                dense_scratch.norm_ffn_in.resize(hidden_dim, 0.0);
                rmsnorm_standard(
                    &mut dense_scratch.norm_ffn_in[..hidden_dim],
                    &hidden,
                    &ffn_norm_w,
                    self.rms_eps,
                )?;
                let norm_ffn_copy = std::mem::take(&mut dense_scratch.norm_ffn_in);
                let ffn_res =
                    self.run_ffn_batch(cache, layer, 1, &norm_ffn_copy, weights, dense_scratch);
                dense_scratch.norm_ffn_in = norm_ffn_copy;
                ffn_res?;
                for (h, &f) in hidden
                    .iter_mut()
                    .zip(dense_scratch.ffn_out[..hidden_dim].iter())
                {
                    *h += f;
                }
            }
            if !logits.is_empty() {
                dense_scratch.norm_hidden.resize(hidden_dim, 0.0);
                finalize_scaled_logits_with_prequant(
                    cache,
                    &hidden,
                    self.rms_eps,
                    1.0,
                    false,
                    logits,
                    weights,
                    &mut dense_scratch.norm_hidden[..hidden_dim],
                    &mut dense_scratch.prequant,
                )?;
            }
            Ok(())
        })();

        dense_scratch.hidden = hidden;
        mamba_scratch.slot_buf = slot_buf;
        res?;
        if num_rec_layers > 0 {
            rec_arena.commit(u32::try_from(pos + 1).unwrap_or(u32::MAX));
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "batched prefill dispatches GQA attention and mixer Mamba-2 chunk scan across M tokens"
    )]
    fn execute_batched_prefill(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_config()?;
        let prompt = ctx
            .jump_forward_tokens()
            .unwrap_or_else(|| ctx.prompt_tokens())
            .to_vec();
        if prompt.is_empty() {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.architecture_id.to_owned(),
                reason: "prefill prompt_tokens cannot be empty".to_owned(),
            });
        }
        let seq_len = prompt.len();
        let start_pos = ctx.position();
        let end_pos = start_pos
            .checked_add(seq_len)
            .ok_or(K3Error::ContextLengthExceeded {
                requested_tokens: usize::MAX,
                max_context_tokens: ctx.n_ctx(),
            })?;
        if end_pos > ctx.n_ctx() {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: end_pos,
                max_context_tokens: ctx.n_ctx(),
            });
        }

        let cache_arc = model_cache_for(weights);
        let cache = cache_arc.as_deref();
        let mut dense_scratch = DenseScratch::default();
        let mut mamba_scratch = MambaScratch::default();
        let n_ctx = ctx.n_ctx();

        if seq_len == 1 {
            let compute_logits = ctx.compute_logits();
            let (logits_buf, kv_cache, _) = ctx.buffers_and_scratch_mut();
            let step_logits = if compute_logits { logits_buf } else { &mut [] };
            self.execute_single_token(
                cache,
                (prompt[0], start_pos, end_pos, n_ctx),
                step_logits,
                kv_cache,
                weights,
                &mut dense_scratch,
                &mut mamba_scratch,
            )?;
            let _ = ctx.advance_position(1)?;
            return Ok(());
        }

        let schedule = self.effective_schedule(weights);
        validate_schedule_slots(self.architecture_id, &schedule)?;
        let num_kv_layers = schedule
            .iter()
            .filter(|k| matches!(k, HybridLayerKind::GqaAttention { .. }))
            .count();
        let num_rec_layers = schedule.len().saturating_sub(num_kv_layers);
        let (ssm_heads, ssm_head_dim, n_groups) =
            self.resolve_ssm_geometry(cache, &schedule, weights)?;
        let rec_slot_floats = self.recurrent_slot_floats()?;
        let rec_needed = if num_rec_layers > 0 {
            RECURRENT_HEADER_FLOATS.saturating_add(2 * num_rec_layers * rec_slot_floats)
        } else {
            0
        };

        let hidden_dim = self.hidden_dim;
        let mut h_seq = vec![0.0_f32; seq_len * hidden_dim];
        for (t, &tok) in prompt.iter().enumerate() {
            embed_token_into(
                tok,
                hidden_dim,
                weights,
                &mut h_seq[t * hidden_dim..(t + 1) * hidden_dim],
            )?;
        }

        let compute_logits = ctx.compute_logits();
        let (final_logits, kv_slice, _) = ctx.buffers_and_scratch_mut();
        let kv_dim = self.n_heads_kv * self.head_dim;
        let (kv_region_len, rec_end) = partition_hybrid_arena(
            kv_slice.len(),
            num_kv_layers,
            num_rec_layers,
            kv_dim,
            n_ctx,
            rec_needed,
        );
        let (kv_region, rest) = kv_slice.split_at_mut(kv_region_len);
        let rec_len = rec_end.saturating_sub(kv_region_len).min(rest.len());
        let rec_region = &mut rest[..rec_len];

        let mut rec_arena =
            PingPongRecurrentArena::open(rec_region, num_rec_layers, rec_slot_floats);
        if start_pos == 0 {
            rec_arena.reset();
        }

        let base_spec = DenseAttnLayerSpec {
            ffn_dim: self.ffn_dim,
            n_heads_q: self.n_heads_q,
            n_heads_kv: self.n_heads_kv,
            head_dim: self.head_dim,
            rms_eps: self.rms_eps,
            rope_theta: self.rope_theta,
            rope_type: self.rope_type,
            use_rope: self.use_rope,
            layer_flags: CachedLayerFlags::default(),
            sliding_window: None,
        };
        let layer_stride = kv_region.len().checked_div(num_kv_layers).unwrap_or(0);
        mamba_scratch.slot_buf.resize(rec_slot_floats, 0.0);

        for (layer, &kind) in schedule.iter().enumerate() {
            match kind {
                HybridLayerKind::GqaAttention { kv_layer_slot } => {
                    let layer_kv = if kv_layer_slot < num_kv_layers
                        && layer_stride > 0
                        && (kv_layer_slot + 1) * layer_stride <= kv_region.len()
                    {
                        &mut kv_region
                            [kv_layer_slot * layer_stride..(kv_layer_slot + 1) * layer_stride]
                    } else {
                        &mut kv_region[..0]
                    };
                    let mut layer_spec = base_spec;
                    layer_spec.layer_flags = Self::attn_layer_flags(cache, weights, layer);
                    run_dense_attention_prefill_scaled(
                        cache,
                        layer_spec,
                        layer,
                        start_pos,
                        seq_len,
                        hidden_dim,
                        &mut h_seq,
                        layer_kv,
                        weights,
                        self.attention_scale,
                        1.0,
                        &mut dense_scratch,
                    )?;
                }
                HybridLayerKind::Mamba2Ssd {
                    recurrent_layer_slot,
                }
                | HybridLayerKind::Lfm2ShortConv {
                    recurrent_layer_slot,
                } => {
                    let norm_w = read_variant_input_norm(cache, weights, layer, hidden_dim)?;
                    dense_scratch.norm_hidden.resize(seq_len * hidden_dim, 0.0);
                    for t in 0..seq_len {
                        rmsnorm_standard(
                            &mut dense_scratch.norm_hidden[t * hidden_dim..(t + 1) * hidden_dim],
                            &h_seq[t * hidden_dim..(t + 1) * hidden_dim],
                            &norm_w,
                            self.rms_eps,
                        )?;
                    }
                    let mut slot_buf = std::mem::take(&mut mamba_scratch.slot_buf);
                    rec_arena.read_slot(recurrent_layer_slot, &mut slot_buf);
                    let res = run_variant_mixer_prefill(
                        cache,
                        layer,
                        seq_len,
                        hidden_dim,
                        &dense_scratch.norm_hidden[..seq_len * hidden_dim],
                        &mut h_seq,
                        &mut slot_buf,
                        (
                            self.d_inner,
                            self.d_conv,
                            self.d_state,
                            ssm_heads,
                            ssm_head_dim,
                            n_groups,
                        ),
                        self.rms_eps,
                        weights,
                        &mut mamba_scratch,
                    );
                    rec_arena.write_staging_slot(recurrent_layer_slot, &slot_buf);
                    mamba_scratch.slot_buf = slot_buf;
                    res?;
                }
            }

            let ffn_norm_w = read_variant_ffn_norm(cache, weights, layer, hidden_dim)?;
            dense_scratch.norm_ffn_in.resize(seq_len * hidden_dim, 0.0);
            for t in 0..seq_len {
                rmsnorm_standard(
                    &mut dense_scratch.norm_ffn_in[t * hidden_dim..(t + 1) * hidden_dim],
                    &h_seq[t * hidden_dim..(t + 1) * hidden_dim],
                    &ffn_norm_w,
                    self.rms_eps,
                )?;
            }
            let norm_ffn_copy = std::mem::take(&mut dense_scratch.norm_ffn_in);
            let ffn_res = self.run_ffn_batch(
                cache,
                layer,
                seq_len,
                &norm_ffn_copy,
                weights,
                &mut dense_scratch,
            );
            dense_scratch.norm_ffn_in = norm_ffn_copy;
            ffn_res?;
            for (h, &f) in h_seq
                .iter_mut()
                .zip(dense_scratch.ffn_out[..seq_len * hidden_dim].iter())
            {
                *h += f;
            }
        }

        if compute_logits && !final_logits.is_empty() {
            dense_scratch.norm_hidden.resize(hidden_dim, 0.0);
            let last_hidden = &h_seq[(seq_len - 1) * hidden_dim..];
            finalize_scaled_logits_with_prequant(
                cache,
                last_hidden,
                self.rms_eps,
                1.0,
                false,
                final_logits,
                weights,
                &mut dense_scratch.norm_hidden[..hidden_dim],
                &mut dense_scratch.prequant,
            )?;
        }

        if num_rec_layers > 0 {
            rec_arena.commit(u32::try_from(end_pos).unwrap_or(u32::MAX));
        }
        let _ = ctx.advance_position(seq_len)?;
        Ok(())
    }
}

/// Execution recipe for `Zaya-1` (`"zaya1"`) hybrid Mamba-2 + GQA models.
#[derive(Debug, Clone)]
pub struct Zaya1Recipe {
    /// Underlying hybrid variant configuration (`architecture_id == "zaya1"`).
    pub config: HybridVariantConfig,
}

/// Execution recipe for `Metis-1.6` (`"metis16"`) hybrid Mamba-2 + GQA models.
#[derive(Debug, Clone)]
pub struct Metis16Recipe {
    /// Underlying hybrid variant configuration (`architecture_id == "metis16"`).
    pub config: HybridVariantConfig,
}

/// Execution recipe for `PLaMo-2` (`"plamo2"`) hybrid Mamba-2 + GQA models.
#[derive(Debug, Clone)]
pub struct Plamo2Recipe {
    /// Underlying hybrid variant configuration (`architecture_id == "plamo2"`).
    pub config: HybridVariantConfig,
}

macro_rules! impl_hybrid_variant_recipe {
    ($name:ident, $arch:expr, $ctor:ident, $tls:ident, $doc:literal) => {
        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl $name {
            #[doc = $doc]
            #[must_use]
            pub fn new() -> Self {
                Self {
                    config: HybridVariantConfig::$ctor(),
                }
            }

            /// Hydrates the recipe from [`ModelMetadata`].
            #[must_use]
            pub fn from_metadata(metadata: &ModelMetadata) -> Self {
                Self {
                    config: HybridVariantConfig::from_metadata($arch, metadata),
                }
            }

            /// Hydrates and validates the recipe from a parsed [`GgufFile`].
            ///
            /// # Errors
            ///
            /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid metadata.
            pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
                Ok(Self {
                    config: HybridVariantConfig::from_gguf($arch, gguf)?,
                })
            }

            /// Hydrates and validates the recipe from a parsed [`SafeTensorsFile`].
            ///
            /// # Errors
            ///
            /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid metadata.
            pub fn from_safetensors(st: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
                Ok(Self {
                    config: HybridVariantConfig::from_safetensors($arch, st)?,
                })
            }

            /// Returns the validated [`KvGeometry`] covering attention layers, if any.
            ///
            /// # Errors
            ///
            /// Returns [`K3Error`] on invalid dimensions, `n_ctx == 0`, or overflow.
            pub fn kv_geometry(&self, n_ctx: usize) -> Result<Option<KvGeometry>, K3Error> {
                self.config.kv_geometry(n_ctx)
            }

            /// Estimates total paged-KV plus double-buffered recurrent state bytes for `n_ctx`.
            ///
            /// # Errors
            ///
            /// Returns [`K3Error`] on invalid dimensions, `n_ctx == 0`, or overflow.
            pub fn estimate_state_bytes(&self, n_ctx: usize) -> Result<usize, K3Error> {
                estimate_variant_state_bytes(&self.config, n_ctx)
            }
        }

        std::thread_local! {
            static $tls: std::cell::RefCell<Option<(DenseScratch, MambaScratch)>> =
                const { std::cell::RefCell::new(None) };
        }

        impl ArchRecipe for $name {
            fn architecture_id(&self) -> &'static str {
                $arch
            }

            fn target_layouts(&self) -> &'static [&'static str] {
                &["native", "ime_tile_8x16"]
            }

            fn supports_quant(&self, quant: QuantType) -> bool {
                is_supported_quant(quant)
            }

            fn prefill_step(
                &self,
                ctx: &mut ExecutionContext<'_>,
                weights: &dyn ModelWeights,
            ) -> Result<(), K3Error> {
                self.config.execute_batched_prefill(ctx, weights)
            }

            fn decode_step(
                &self,
                ctx: &mut ExecutionContext<'_>,
                weights: &dyn ModelWeights,
            ) -> Result<(), K3Error> {
                let cache_arc = model_cache_for(weights);
                let cache = cache_arc.as_deref();
                let n_ctx = ctx.n_ctx();
                with_tls_scratch(&$tls, |(dense_scratch, mamba_scratch)| {
                    run_decode_with(ctx, $arch, |tok, pos, kv, logits| {
                        self.config.execute_single_token(
                            cache,
                            (tok, pos, pos + 1, n_ctx),
                            logits,
                            kv,
                            weights,
                            dense_scratch,
                            mamba_scratch,
                        )
                    })
                })
            }
        }
    };
}

impl_hybrid_variant_recipe!(
    Zaya1Recipe,
    ZAYA1_ARCH_ID,
    zaya1,
    ZAYA1_DECODE_SCRATCH,
    "Creates a default `Zaya-1` hybrid recipe targeting `\"zaya1\"`."
);
impl_hybrid_variant_recipe!(
    Metis16Recipe,
    METIS16_ARCH_ID,
    metis16,
    METIS16_DECODE_SCRATCH,
    "Creates a default `Metis-1.6` hybrid recipe targeting `\"metis16\"`."
);
impl_hybrid_variant_recipe!(
    Plamo2Recipe,
    PLAMO2_ARCH_ID,
    plamo2,
    PLAMO2_DECODE_SCRATCH,
    "Creates a default `PLaMo-2` hybrid recipe targeting `\"plamo2\"`."
);

/// Computes the default layer schedule for `zaya1`, `metis16`, or `plamo2`.
#[must_use]
fn default_variant_schedule(arch: &str, num_layers: usize) -> Vec<HybridLayerKind> {
    let mut schedule = Vec::with_capacity(num_layers);
    let mut kv_slot = 0_usize;
    let mut rec_slot = 0_usize;
    for idx in 0..num_layers {
        let is_attn = match arch {
            ZAYA1_ARCH_ID => idx % 4 == 3,
            METIS16_ARCH_ID => idx % 6 == 5,
            _ => idx % 8 == 7,
        };
        if is_attn {
            schedule.push(HybridLayerKind::GqaAttention {
                kv_layer_slot: kv_slot,
            });
            kv_slot += 1;
        } else {
            schedule.push(HybridLayerKind::Mamba2Ssd {
                recurrent_layer_slot: rec_slot,
            });
            rec_slot += 1;
        }
    }
    schedule
}

fn probe_variant_schedule(
    num_layers: usize,
    mut contains: impl FnMut(&str) -> bool,
) -> (Vec<HybridLayerKind>, bool) {
    let (mut base, mut saw_known) = resolve_hybrid_schedule_by_probe(num_layers, &mut contains);
    let mut next_kv = 0_usize;
    let mut next_rec = 0_usize;
    for (layer, kind) in base.iter_mut().enumerate() {
        let is_model_mixer = contains(&format!("model.layers.{layer}.mixer.in_proj.weight"))
            || contains(&format!("model.layers.{layer}.mixer.out_proj.weight"))
            || contains(&format!("model.layers.{layer}.mixer.conv1d.weight"))
            || contains(&format!("model.layers.{layer}.mixer.A_log"))
            || contains(&format!("model.layers.{layer}.mixer.dt_bias"));
        let is_attn = contains(&format!("blk.{layer}.attn_q.weight"))
            || contains(&format!("blk.{layer}.attn_k.weight"))
            || contains(&format!("blk.{layer}.attn_qkv.weight"))
            || contains(&format!("model.layers.{layer}.self_attn.q_proj.weight"))
            || contains(&format!("model.layers.{layer}.self_attn.k_proj.weight"))
            || contains(&format!("model.layers.{layer}.self_attn.qkv_proj.weight"));
        if !is_attn && is_model_mixer {
            saw_known = true;
            *kind = HybridLayerKind::Mamba2Ssd {
                recurrent_layer_slot: next_rec,
            };
            next_rec += 1;
        } else if matches!(kind, HybridLayerKind::GqaAttention { .. }) {
            *kind = HybridLayerKind::GqaAttention {
                kv_layer_slot: next_kv,
            };
            next_kv += 1;
        } else if matches!(kind, HybridLayerKind::Mamba2Ssd { .. }) {
            *kind = HybridLayerKind::Mamba2Ssd {
                recurrent_layer_slot: next_rec,
            };
            next_rec += 1;
        } else {
            *kind = HybridLayerKind::Lfm2ShortConv {
                recurrent_layer_slot: next_rec,
            };
            next_rec += 1;
        }
    }
    (base, saw_known)
}

fn resolve_variant_schedule_from_metadata(
    arch: &str,
    num_layers: usize,
    metadata: Option<&ModelMetadata>,
) -> Vec<HybridLayerKind> {
    if let Some(meta) = metadata {
        if !meta.tensors().is_empty() {
            let (probed, saw_known) =
                probe_variant_schedule(num_layers, |n| meta.find_tensor(n).is_some());
            if saw_known {
                return probed;
            }
        }
        let per_layer_kv = meta.head_count_kv_per_layer();
        if !per_layer_kv.is_empty() {
            let mut schedule = Vec::with_capacity(num_layers);
            let mut kv_slot = 0_usize;
            let mut rec_slot = 0_usize;
            for idx in 0..num_layers {
                if per_layer_kv.get(idx).copied().unwrap_or(0) > 0 {
                    schedule.push(HybridLayerKind::GqaAttention {
                        kv_layer_slot: kv_slot,
                    });
                    kv_slot += 1;
                } else {
                    schedule.push(HybridLayerKind::Mamba2Ssd {
                        recurrent_layer_slot: rec_slot,
                    });
                    rec_slot += 1;
                }
            }
            return schedule;
        }
    }
    default_variant_schedule(arch, num_layers)
}

/// Resolves the hybrid mixer schedule for `zaya1`, `metis16`, or `plamo2` by inspecting tensor
/// names (`blk.{l}.ssm_*`, `model.layers.{l}.mixer.*`, `backbone.layers.{l}.mixer.*`,
/// `model.layers.{l}.mamba.*`), `head_count_kv_per_layer` metadata, and architecture defaults.
#[must_use]
pub fn resolve_variant_layer_schedule(
    arch: &str,
    num_layers: usize,
    metadata: Option<&ModelMetadata>,
    weights: &dyn ModelWeights,
) -> Vec<HybridLayerKind> {
    if weights.tensor_count() > 0 {
        let (probed, saw_known) =
            probe_variant_schedule(num_layers, |n| weights.contains_tensor(n));
        if saw_known {
            return probed;
        }
    }
    resolve_variant_schedule_from_metadata(arch, num_layers, metadata)
}

/// Estimates combined paged-KV (`KV_BLOCK_SIZE`-padded) and double-buffered O(1) ping-pong
/// recurrent arena bytes for `config` at context length `n_ctx`.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] if `n_ctx == 0` or `config` is invalid, or
/// [`K3Error::TensorBoundsError`] if byte accumulation overflows `usize`.
pub fn estimate_variant_state_bytes(
    config: &HybridVariantConfig,
    n_ctx: usize,
) -> Result<usize, K3Error> {
    config.validate_config()?;
    if n_ctx == 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: config.architecture_id.to_owned(),
            reason: "requested context length n_ctx must be greater than zero".to_owned(),
        });
    }
    let kv_tokens_padded = n_ctx
        .div_ceil(KV_BLOCK_SIZE)
        .checked_mul(KV_BLOCK_SIZE)
        .ok_or_else(|| {
            variant_overflow_err(config.architecture_id, "KV block padding overflowed usize")
        })?;
    let kv_bytes_per_layer = config
        .n_heads_kv
        .checked_mul(config.head_dim)
        .and_then(|d| d.checked_mul(2))
        .and_then(|d| d.checked_mul(kv_tokens_padded))
        .and_then(|d| d.checked_mul(size_of::<f32>()))
        .ok_or_else(|| {
            variant_overflow_err(
                config.architecture_id,
                "KV bytes per layer overflowed usize",
            )
        })?;
    let state_bytes_per_ssm = config
        .recurrent_slot_floats()?
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| {
            variant_overflow_err(
                config.architecture_id,
                "recurrent state bytes per layer overflowed usize",
            )
        })?;
    estimate_hybrid_ssm_arena_bytes(
        &config.layer_schedule,
        n_ctx,
        kv_bytes_per_layer,
        state_bytes_per_ssm,
    )
}

#[derive(Debug)]
struct VariantMixerParams {
    conv_channels: usize,
    conv_is_xbc: bool,
    conv_weight: Arc<[f32]>,
    conv_bias: Option<Arc<[f32]>>,
    dt_bias: Option<Arc<[f32]>>,
    a_neg: Arc<[f32]>,
    d_skip: Arc<[f32]>,
    ssm_norm: Option<Arc<[f32]>>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "resolves GGUF and HF mixer/mamba tensor layouts for zaya1/metis16/plamo2"
)]
fn load_variant_mixer_params(
    cache: Option<&CachedModelState>,
    weights: &dyn ModelWeights,
    layer: usize,
    d_inner: usize,
    d_conv: usize,
    d_state: usize,
    n_heads: usize,
    n_groups: usize,
) -> Result<VariantMixerParams, K3Error> {
    let cw_g = format!("blk.{layer}.ssm_conv1d.weight");
    let cw_m = format!("model.layers.{layer}.mixer.conv1d.weight");
    let cw_b = format!("backbone.layers.{layer}.mixer.conv1d.weight");
    let cw_h = format!("model.layers.{layer}.mamba.conv1d.weight");
    let cw_view = resolve_required_tensor(weights, &[&cw_g, &cw_m, &cw_b, &cw_h])?;
    let elems = cw_view.num_elements();
    let xbc_channels = d_inner + 2 * n_groups * d_state;
    let (conv_channels, conv_is_xbc) = if elems == xbc_channels * d_conv {
        (xbc_channels, true)
    } else if elems == d_inner * d_conv {
        (d_inner, false)
    } else {
        return Err(tensor_bounds_err(
            &cw_view,
            format!(
                "mixer conv1d elements {elems} match neither d_inner*d_conv ({}) nor xBC*d_conv ({})",
                d_inner * d_conv,
                xbc_channels * d_conv
            ),
        ));
    };
    let conv_weight = cached_required_f32_with(
        cache,
        weights,
        &[&cw_g, &cw_m, &cw_b, &cw_h],
        conv_channels * d_conv,
    )?;

    let conv_bias_g = format!("blk.{layer}.ssm_conv1d.bias");
    let conv_bias_m = format!("model.layers.{layer}.mixer.conv1d.bias");
    let conv_bias_b = format!("backbone.layers.{layer}.mixer.conv1d.bias");
    let conv_bias_h = format!("model.layers.{layer}.mamba.conv1d.bias");
    let conv_bias = cached_optional_f32_with(
        cache,
        weights,
        &[&conv_bias_g, &conv_bias_m, &conv_bias_b, &conv_bias_h],
        conv_channels,
    )?;

    let dtb_g = format!("blk.{layer}.ssm_dt.bias");
    let dtb_m = format!("model.layers.{layer}.mixer.dt_bias");
    let dtb_b = format!("backbone.layers.{layer}.mixer.dt_bias");
    let dtb_h = format!("model.layers.{layer}.mamba.dt_bias");
    let dt_bias =
        cached_optional_f32_with(cache, weights, &[&dtb_g, &dtb_m, &dtb_b, &dtb_h], n_heads)?;

    let a_g = format!("blk.{layer}.ssm_a");
    let a_m = format!("model.layers.{layer}.mixer.A_log");
    let a_b = format!("backbone.layers.{layer}.mixer.A_log");
    let a_h = format!("model.layers.{layer}.mamba.A_log");
    let a_neg = cached_mamba_a_neg_with(cache, weights, &[&a_g, &a_m, &a_b, &a_h], n_heads)?;

    let d_g = format!("blk.{layer}.ssm_d");
    let d_m = format!("model.layers.{layer}.mixer.D");
    let d_b = format!("backbone.layers.{layer}.mixer.D");
    let d_h = format!("model.layers.{layer}.mamba.D");
    let d_skip = cached_required_f32_with(cache, weights, &[&d_g, &d_m, &d_b, &d_h], n_heads)?;

    let has_separate_in_norm = has_any_tensor(
        weights,
        &[
            &format!("blk.{layer}.attn_norm.weight"),
            &format!("blk.{layer}.operator_norm.weight"),
            &format!("model.layers.{layer}.input_layernorm.weight"),
            &format!("backbone.layers.{layer}.norm.weight"),
            &format!("model.layers.{layer}.norm.weight"),
        ],
    );
    let sn_m = format!("model.layers.{layer}.mixer.norm.weight");
    let sn_b = format!("backbone.layers.{layer}.mixer.norm.weight");
    let sn_h = format!("model.layers.{layer}.mamba.norm.weight");
    let ssm_norm = if has_separate_in_norm {
        let sn_g = format!("blk.{layer}.ssm_norm.weight");
        cached_optional_f32_with(cache, weights, &[&sn_g, &sn_m, &sn_b, &sn_h], d_inner)?
    } else {
        cached_optional_f32_with(cache, weights, &[&sn_m, &sn_b, &sn_h], d_inner)?
    };

    Ok(VariantMixerParams {
        conv_channels,
        conv_is_xbc,
        conv_weight,
        conv_bias,
        dt_bias,
        a_neg,
        d_skip,
        ssm_norm,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-token Mamba-2 mixer step supporting GGUF ssm_* and HF mixer.* aliases"
)]
fn run_variant_mixer_step(
    cache: Option<&CachedModelState>,
    layer: usize,
    x_norm: &[f32],
    hidden: &mut [f32],
    slot_buf: &mut [f32],
    ssm_geom: (usize, usize, usize, usize, usize, usize),
    rms_eps: f32,
    weights: &dyn ModelWeights,
    scratch: &mut MambaScratch,
) -> Result<(), K3Error> {
    let (d_inner, d_conv, d_state, n_heads, head_dim, n_groups) = ssm_geom;
    let hidden_dim = hidden.len();
    let bc_dim = n_groups * d_state;
    let proj_dim = 2 * d_inner + 2 * bc_dim + n_heads;

    let params = load_variant_mixer_params(
        cache, weights, layer, d_inner, d_conv, d_state, n_heads, n_groups,
    )?;
    let conv_elems = params.conv_channels * (d_conv - 1);
    let (conv_state, ssm_rest) = slot_buf.split_at_mut(conv_elems);
    let ssm_state = &mut ssm_rest[..d_inner * d_state];

    scratch.in_proj.resize(proj_dim, 0.0);
    let in_g = format!("blk.{layer}.ssm_in.weight");
    let in_m = format!("model.layers.{layer}.mixer.in_proj.weight");
    let in_b = format!("backbone.layers.{layer}.mixer.in_proj.weight");
    let in_h = format!("model.layers.{layer}.mamba.in_proj.weight");
    scratch.prequant.reset();
    project_linear_into_with_prequant(
        weights,
        &[&in_g, &in_m, &in_b, &in_h],
        x_norm,
        &mut scratch.prequant,
        &mut scratch.in_proj[..proj_dim],
    )?;

    let z_gate = &scratch.in_proj[0..d_inner];
    let xbc_in = &scratch.in_proj[d_inner..d_inner + params.conv_channels];
    let b_off = 2 * d_inner;
    let c_off = b_off + bc_dim;
    let dt_off = c_off + bc_dim;
    let dt_raw = &scratch.in_proj[dt_off..dt_off + n_heads];

    scratch.conv_out.resize(params.conv_channels, 0.0);
    mamba2_conv1d_silu_step(
        conv_state,
        xbc_in,
        &params.conv_weight,
        params.conv_bias.as_deref(),
        &mut scratch.conv_out[..params.conv_channels],
        params.conv_channels,
        d_conv,
    )?;

    let (x_ssm, b_vec, c_vec) = if params.conv_is_xbc {
        (
            &scratch.conv_out[..d_inner],
            &scratch.conv_out[d_inner..d_inner + bc_dim],
            &scratch.conv_out[d_inner + bc_dim..d_inner + 2 * bc_dim],
        )
    } else {
        (
            &scratch.conv_out[..d_inner],
            &scratch.in_proj[b_off..c_off],
            &scratch.in_proj[c_off..dt_off],
        )
    };

    scratch.ssm_y.resize(d_inner, 0.0);
    mamba2_ssd_state_step_f32(
        ssm_state,
        &mut scratch.ssm_y[..d_inner],
        x_ssm,
        dt_raw,
        params.dt_bias.as_deref(),
        &params.a_neg,
        b_vec,
        c_vec,
        Some(&params.d_skip),
        Some(z_gate),
        n_heads,
        head_dim,
        d_state,
        n_groups,
    )?;

    if let Some(norm_w) = params.ssm_norm.as_deref() {
        scratch.norm_tmp.resize(d_inner / n_groups.max(1), 0.0);
        apply_grouped_ssm_norm(
            &mut scratch.ssm_y[..d_inner],
            norm_w,
            n_groups,
            rms_eps,
            &mut scratch.norm_tmp,
        )?;
    }

    scratch.out_proj.resize(hidden_dim, 0.0);
    let out_g = format!("blk.{layer}.ssm_out.weight");
    let out_m = format!("model.layers.{layer}.mixer.out_proj.weight");
    let out_b = format!("backbone.layers.{layer}.mixer.out_proj.weight");
    let out_h = format!("model.layers.{layer}.mamba.out_proj.weight");
    scratch.prequant.reset();
    project_linear_into_with_prequant(
        weights,
        &[&out_g, &out_m, &out_b, &out_h],
        &scratch.ssm_y[..d_inner],
        &mut scratch.prequant,
        &mut scratch.out_proj[..hidden_dim],
    )?;
    for (h, &o) in hidden.iter_mut().zip(scratch.out_proj[..hidden_dim].iter()) {
        *h += o;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "batched Mamba-2 mixer prefill supporting GGUF ssm_* and HF mixer.* aliases"
)]
fn run_variant_mixer_prefill(
    cache: Option<&CachedModelState>,
    layer: usize,
    seq_len: usize,
    hidden_dim: usize,
    norm_seq: &[f32],
    h_seq: &mut [f32],
    slot_buf: &mut [f32],
    ssm_geom: (usize, usize, usize, usize, usize, usize),
    rms_eps: f32,
    weights: &dyn ModelWeights,
    scratch: &mut MambaScratch,
) -> Result<(), K3Error> {
    let (d_inner, d_conv, d_state, n_heads, head_dim, n_groups) = ssm_geom;
    let bc_dim = n_groups * d_state;
    let proj_dim = 2 * d_inner + 2 * bc_dim + n_heads;

    let params = load_variant_mixer_params(
        cache, weights, layer, d_inner, d_conv, d_state, n_heads, n_groups,
    )?;
    let conv_elems = params.conv_channels * (d_conv - 1);
    let (conv_state, ssm_rest) = slot_buf.split_at_mut(conv_elems);
    let ssm_state = &mut ssm_rest[..d_inner * d_state];

    scratch.in_proj.resize(seq_len * proj_dim, 0.0);
    let in_g = format!("blk.{layer}.ssm_in.weight");
    let in_m = format!("model.layers.{layer}.mixer.in_proj.weight");
    let in_b = format!("backbone.layers.{layer}.mixer.in_proj.weight");
    let in_h = format!("model.layers.{layer}.mamba.in_proj.weight");
    scratch.prequant.reset();
    matmul_linear_batch_strict_with_prequant(
        weights,
        &[&in_g, &in_m, &in_b, &in_h],
        norm_seq,
        seq_len,
        hidden_dim,
        proj_dim,
        &mut scratch.prequant,
        &mut scratch.in_proj[..seq_len * proj_dim],
    )?;

    scratch.z_seq.resize(seq_len * d_inner, 0.0);
    scratch.xbc_seq.resize(seq_len * params.conv_channels, 0.0);
    scratch.dt_seq.resize(seq_len * n_heads, 0.0);
    scratch.x_proj_seq.resize(seq_len * bc_dim, 0.0);
    scratch.norm_tmp.resize(seq_len * bc_dim, 0.0);

    for t in 0..seq_len {
        let p = &scratch.in_proj[t * proj_dim..(t + 1) * proj_dim];
        scratch.z_seq[t * d_inner..(t + 1) * d_inner].copy_from_slice(&p[0..d_inner]);
        scratch.xbc_seq[t * params.conv_channels..(t + 1) * params.conv_channels]
            .copy_from_slice(&p[d_inner..d_inner + params.conv_channels]);
        let b_off = 2 * d_inner;
        let c_off = b_off + bc_dim;
        let dt_off = c_off + bc_dim;
        if !params.conv_is_xbc {
            scratch.x_proj_seq[t * bc_dim..(t + 1) * bc_dim].copy_from_slice(&p[b_off..c_off]);
            scratch.norm_tmp[t * bc_dim..(t + 1) * bc_dim].copy_from_slice(&p[c_off..dt_off]);
        }
        scratch.dt_seq[t * n_heads..(t + 1) * n_heads]
            .copy_from_slice(&p[dt_off..dt_off + n_heads]);
    }

    scratch.conv_out.resize(seq_len * params.conv_channels, 0.0);
    mamba2_conv1d_silu_chunk_f32(
        conv_state,
        &scratch.xbc_seq[..seq_len * params.conv_channels],
        &params.conv_weight,
        params.conv_bias.as_deref(),
        &mut scratch.conv_out[..seq_len * params.conv_channels],
        seq_len,
        params.conv_channels,
        d_conv,
    )?;

    if params.conv_is_xbc {
        scratch.ssm_y.resize(seq_len * d_inner, 0.0);
        for t in 0..seq_len {
            let c_row = &scratch.conv_out[t * params.conv_channels..(t + 1) * params.conv_channels];
            scratch.ssm_y[t * d_inner..(t + 1) * d_inner].copy_from_slice(&c_row[..d_inner]);
            scratch.x_proj_seq[t * bc_dim..(t + 1) * bc_dim]
                .copy_from_slice(&c_row[d_inner..d_inner + bc_dim]);
            scratch.norm_tmp[t * bc_dim..(t + 1) * bc_dim]
                .copy_from_slice(&c_row[d_inner + bc_dim..d_inner + 2 * bc_dim]);
        }
        scratch.conv_out[..seq_len * d_inner].copy_from_slice(&scratch.ssm_y[..seq_len * d_inner]);
    }

    scratch.ssm_y.resize(seq_len * d_inner, 0.0);
    mamba2_ssd_chunk_scan_f32(
        ssm_state,
        &mut scratch.ssm_y[..seq_len * d_inner],
        &scratch.conv_out[..seq_len * d_inner],
        &scratch.dt_seq[..seq_len * n_heads],
        params.dt_bias.as_deref(),
        &params.a_neg,
        &scratch.x_proj_seq[..seq_len * bc_dim],
        &scratch.norm_tmp[..seq_len * bc_dim],
        Some(&params.d_skip),
        Some(&scratch.z_seq[..seq_len * d_inner]),
        seq_len,
        n_heads,
        head_dim,
        d_state,
        n_groups,
    )?;

    if let Some(norm_w) = params.ssm_norm.as_deref() {
        scratch.norm_tmp.resize(d_inner / n_groups.max(1), 0.0);
        for t in 0..seq_len {
            apply_grouped_ssm_norm(
                &mut scratch.ssm_y[t * d_inner..(t + 1) * d_inner],
                norm_w,
                n_groups,
                rms_eps,
                &mut scratch.norm_tmp,
            )?;
        }
    }

    scratch.out_proj.resize(seq_len * hidden_dim, 0.0);
    let out_g = format!("blk.{layer}.ssm_out.weight");
    let out_m = format!("model.layers.{layer}.mixer.out_proj.weight");
    let out_b = format!("backbone.layers.{layer}.mixer.out_proj.weight");
    let out_h = format!("model.layers.{layer}.mamba.out_proj.weight");
    scratch.prequant.reset();
    matmul_linear_batch_strict_with_prequant(
        weights,
        &[&out_g, &out_m, &out_b, &out_h],
        &scratch.ssm_y[..seq_len * d_inner],
        seq_len,
        d_inner,
        hidden_dim,
        &mut scratch.prequant,
        &mut scratch.out_proj[..seq_len * hidden_dim],
    )?;
    for (h, &o) in h_seq
        .iter_mut()
        .zip(scratch.out_proj[..seq_len * hidden_dim].iter())
    {
        *h += o;
    }
    Ok(())
}

fn read_variant_input_norm(
    cache: Option<&CachedModelState>,
    weights: &dyn ModelWeights,
    layer: usize,
    hidden_dim: usize,
) -> Result<Arc<[f32]>, K3Error> {
    let n1 = format!("blk.{layer}.attn_norm.weight");
    let n2 = format!("blk.{layer}.operator_norm.weight");
    let n3 = format!("model.layers.{layer}.input_layernorm.weight");
    let n4 = format!("backbone.layers.{layer}.norm.weight");
    let n5 = format!("model.layers.{layer}.norm.weight");
    cached_required_f32_with(cache, weights, &[&n1, &n2, &n3, &n4, &n5], hidden_dim)
}

fn read_variant_ffn_norm(
    cache: Option<&CachedModelState>,
    weights: &dyn ModelWeights,
    layer: usize,
    hidden_dim: usize,
) -> Result<Arc<[f32]>, K3Error> {
    let n1 = format!("blk.{layer}.ffn_norm.weight");
    let n2 = format!("blk.{layer}.pre_ff_layernorm.weight");
    let n3 = format!("model.layers.{layer}.post_attention_layernorm.weight");
    let n4 = format!("model.layers.{layer}.pre_ff_layernorm.weight");
    cached_required_f32_with(cache, weights, &[&n1, &n2, &n3, &n4], hidden_dim)
}

fn validate_schedule_slots(arch: &str, schedule: &[HybridLayerKind]) -> Result<(), K3Error> {
    let mut expected_kv = 0_usize;
    let mut expected_rec = 0_usize;
    for (idx, kind) in schedule.iter().enumerate() {
        match *kind {
            HybridLayerKind::GqaAttention { kv_layer_slot } => {
                if kv_layer_slot != expected_kv {
                    return Err(K3Error::CapabilityMismatch {
                        architecture: arch.to_owned(),
                        reason: format!(
                            "layer {idx} has non-monotonic kv_layer_slot {kv_layer_slot} (expected {expected_kv})"
                        ),
                    });
                }
                expected_kv += 1;
            }
            HybridLayerKind::Mamba2Ssd {
                recurrent_layer_slot,
            }
            | HybridLayerKind::Lfm2ShortConv {
                recurrent_layer_slot,
            } => {
                if recurrent_layer_slot != expected_rec {
                    return Err(K3Error::CapabilityMismatch {
                        architecture: arch.to_owned(),
                        reason: format!(
                            "layer {idx} has non-monotonic recurrent_layer_slot {recurrent_layer_slot} (expected {expected_rec})"
                        ),
                    });
                }
                expected_rec += 1;
            }
        }
    }
    Ok(())
}

fn variant_overflow_err(arch: &str, reason: &str) -> K3Error {
    K3Error::TensorBoundsError {
        tensor_name: format!("{arch}_state"),
        offset: 0,
        byte_len: 0,
        buffer_len: usize::MAX,
        reason: reason.to_owned(),
    }
}

fn lookup_variant_gguf_f32(
    arch: &str,
    gguf: &GgufFile<'_>,
    key: &str,
) -> Result<Option<f32>, K3Error> {
    let Some(raw) = gguf.metadata_value(key) else {
        return Ok(None);
    };
    let Some(val) = raw.as_f32() else {
        return Err(K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: format!("GGUF key '{key}' is not a valid float scalar"),
        });
    };
    if !val.is_finite() {
        return Err(K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: format!("GGUF key '{key}' must be finite"),
        });
    }
    Ok(Some(val))
}

fn lookup_variant_st_f32(
    arch: &str,
    st: &SafeTensorsFile<'_>,
    keys: &[&str],
) -> Result<Option<f32>, K3Error> {
    for &key in keys {
        if let Some(raw) = st.metadata_value(key) {
            let val = raw
                .trim()
                .parse::<f32>()
                .map_err(|err| K3Error::CapabilityMismatch {
                    architecture: arch.to_owned(),
                    reason: format!("SafeTensors key '{key}' failed f32 parse: {err}"),
                })?;
            if !val.is_finite() {
                return Err(K3Error::CapabilityMismatch {
                    architecture: arch.to_owned(),
                    reason: format!("SafeTensors key '{key}' must be finite"),
                });
            }
            return Ok(Some(val));
        }
    }
    Ok(None)
}

fn lookup_variant_st_usize(
    arch: &str,
    st: &SafeTensorsFile<'_>,
    keys: &[&str],
) -> Result<Option<usize>, K3Error> {
    for &key in keys {
        if let Some(raw) = st.metadata_value(key) {
            let val = raw
                .trim()
                .parse::<usize>()
                .map_err(|err| K3Error::CapabilityMismatch {
                    architecture: arch.to_owned(),
                    reason: format!("SafeTensors key '{key}' failed usize parse: {err}"),
                })?;
            if val == 0 {
                return Err(K3Error::CapabilityMismatch {
                    architecture: arch.to_owned(),
                    reason: format!("SafeTensors key '{key}' must be greater than zero"),
                });
            }
            return Ok(Some(val));
        }
    }
    Ok(None)
}

fn infer_variant_ffn_from_descriptors(
    descriptors: &[jero_core::TensorDescriptor],
    hidden_dim: usize,
    layer_count: usize,
) -> Option<usize> {
    if hidden_dim == 0 || descriptors.is_empty() {
        return None;
    }
    for layer in 0..layer_count.max(1) {
        for name in [
            format!("blk.{layer}.ffn_gate.weight"),
            format!("blk.{layer}.ffn_up.weight"),
            format!("model.layers.{layer}.mlp.gate_proj.weight"),
            format!("model.layers.{layer}.mlp.up_proj.weight"),
        ] {
            if let Some(desc) = descriptors.iter().find(|t| t.name() == name) {
                let shape = desc.shape();
                if shape.len() == 2 {
                    if shape[0] == hidden_dim && shape[1] > 0 {
                        return Some(shape[1]);
                    }
                    if shape[1] == hidden_dim && shape[0] > 0 {
                        return Some(shape[0]);
                    }
                }
            }
        }
    }
    None
}

fn infer_variant_ffn_from_weights(
    weights: &dyn ModelWeights,
    hidden_dim: usize,
    layer_count: usize,
) -> Option<usize> {
    if hidden_dim == 0 || weights.tensor_count() == 0 {
        return None;
    }
    for layer in 0..layer_count.max(1) {
        for name in [
            format!("blk.{layer}.ffn_gate.weight"),
            format!("blk.{layer}.ffn_up.weight"),
            format!("model.layers.{layer}.mlp.gate_proj.weight"),
            format!("model.layers.{layer}.mlp.up_proj.weight"),
        ] {
            if let Ok(view) = weights.tensor(&name) {
                let shape = view.shape();
                if shape.len() == 2 {
                    if shape[0] == hidden_dim && shape[1] > 0 {
                        return Some(shape[1]);
                    }
                    if shape[1] == hidden_dim && shape[0] > 0 {
                        return Some(shape[0]);
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use jero_core::safetensors::test_helpers::create_synthetic_safetensors;
    use jero_core::test_helpers::create_synthetic_gguf_v3_with_kvs;
    use jero_core::{
        ArchRecipe, ExecutionContext, GgufArray, GgufFile, GgufValue, K3Error, ModelWeights,
        QuantType, SafeTensorsFile, TensorView,
    };

    use super::{
        HybridVariantConfig, METIS16_ARCH_ID, Metis16Recipe, PLAMO2_ARCH_ID, Plamo2Recipe,
        ZAYA1_ARCH_ID, Zaya1Recipe, estimate_variant_state_bytes, resolve_variant_layer_schedule,
    };
    use crate::schedule::HybridLayerKind;

    struct VariantWeights {
        tensors: BTreeMap<String, (QuantType, Vec<usize>, Vec<u8>)>,
        total_bytes: usize,
    }

    impl VariantWeights {
        fn new() -> Self {
            Self {
                tensors: BTreeMap::new(),
                total_bytes: 0,
            }
        }

        fn insert_f32(&mut self, name: &str, shape: &[usize], values: &[f32]) {
            let mut bytes = Vec::with_capacity(values.len() * 4);
            for &v in values {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            if let Some((_, _, old)) = self.tensors.remove(name) {
                self.total_bytes = self.total_bytes.saturating_sub(old.len());
            }
            self.total_bytes += bytes.len();
            self.tensors
                .insert(name.to_owned(), (QuantType::F32, shape.to_vec(), bytes));
        }

        fn fill_pattern(&mut self, name: &str, shape: &[usize], base: f32, step: f32) {
            let len: usize = shape.iter().product();
            let vals: Vec<f32> = (0..len)
                .map(|i| {
                    let centered = f32::from(u16::try_from(i % 13).unwrap_or(0)) - 6.0;
                    base + centered * step
                })
                .collect();
            self.insert_f32(name, shape, &vals);
        }

        fn fill_ones(&mut self, name: &str, len: usize) {
            self.insert_f32(name, &[len], &vec![1.0_f32; len]);
        }

        fn to_gguf_bytes(&self, arch: &str, kvs: &[(&str, GgufValue<'_>)]) -> Vec<u8> {
            let specs: Vec<(&str, QuantType, &[usize])> = self
                .tensors
                .iter()
                .map(|(n, (q, s, _))| (n.as_str(), *q, s.as_slice()))
                .collect();
            let mut buf = create_synthetic_gguf_v3_with_kvs(arch, 32, kvs, &specs);
            let spans: Vec<(usize, usize)> = {
                let parsed = GgufFile::parse(&buf).expect("parse gguf scaffold");
                self.tensors
                    .keys()
                    .map(|n| {
                        let v = parsed.tensor(n).expect("tensor present");
                        (v.offset(), v.byte_len())
                    })
                    .collect()
            };
            for ((_, _, raw), (off, len)) in self.tensors.values().zip(spans) {
                buf[off..off + len].copy_from_slice(raw);
            }
            buf
        }

        fn to_safetensors_bytes(&self, meta: &[(&str, &str)]) -> Vec<u8> {
            let refs: Vec<(&str, QuantType, &[usize], &[u8])> = self
                .tensors
                .iter()
                .map(|(n, (q, s, b))| (n.as_str(), *q, s.as_slice(), b.as_slice()))
                .collect();
            create_synthetic_safetensors(meta, &refs)
        }
    }

    impl ModelWeights for VariantWeights {
        fn tensor(&self, name: &str) -> Result<TensorView<'_>, K3Error> {
            let (k, (q, shape, bytes)) =
                self.tensors
                    .get_key_value(name)
                    .ok_or_else(|| K3Error::TensorBoundsError {
                        tensor_name: name.to_owned(),
                        offset: 0,
                        byte_len: 0,
                        buffer_len: self.total_bytes,
                        reason: format!("missing tensor '{name}'"),
                    })?;
            TensorView::from_bytes(k.as_str(), *q, shape, 0, bytes)
        }

        fn tensor_count(&self) -> usize {
            self.tensors.len()
        }

        fn total_weight_bytes(&self) -> usize {
            self.total_bytes
        }
    }

    #[derive(Clone, Copy)]
    struct VariantTestDims {
        hidden: usize,
        ffn: usize,
        n_q: usize,
        n_kv: usize,
        head_dim: usize,
        d_inner: usize,
        d_conv: usize,
        d_state: usize,
        ssm_heads: usize,
        n_groups: usize,
        vocab: usize,
    }

    const SMALL_VARIANT: VariantTestDims = VariantTestDims {
        hidden: 8,
        ffn: 16,
        n_q: 2,
        n_kv: 1,
        head_dim: 4,
        d_inner: 8,
        d_conv: 3,
        d_state: 4,
        ssm_heads: 2,
        n_groups: 1,
        vocab: 10,
    };

    fn build_gguf_hybrid(d: VariantTestDims) -> VariantWeights {
        let mut w = VariantWeights::new();
        w.fill_pattern("token_embd.weight", &[d.hidden, d.vocab], 0.1, 0.02);
        w.fill_ones("output_norm.weight", d.hidden);
        w.fill_pattern("output.weight", &[d.hidden, d.vocab], 0.08, 0.015);
        let q_dim = d.n_q * d.head_dim;
        let kv_dim = d.n_kv * d.head_dim;
        let bc_dim = d.n_groups * d.d_state;
        let proj_dim = 2 * d.d_inner + 2 * bc_dim + d.ssm_heads;
        // Layer 0: Mamba-2 SSD
        w.fill_ones("blk.0.attn_norm.weight", d.hidden);
        w.fill_pattern("blk.0.ssm_in.weight", &[d.hidden, proj_dim], 0.03, 0.01);
        w.fill_pattern(
            "blk.0.ssm_conv1d.weight",
            &[d.d_conv, d.d_inner],
            0.08,
            0.01,
        );
        w.insert_f32(
            "blk.0.ssm_dt.bias",
            &[d.ssm_heads],
            &vec![0.1_f32; d.ssm_heads],
        );
        w.insert_f32("blk.0.ssm_a", &[d.ssm_heads], &vec![-0.4_f32; d.ssm_heads]);
        w.insert_f32("blk.0.ssm_d", &[d.ssm_heads], &vec![0.5_f32; d.ssm_heads]);
        w.fill_pattern("blk.0.ssm_out.weight", &[d.d_inner, d.hidden], 0.04, 0.01);
        w.fill_ones("blk.0.ffn_norm.weight", d.hidden);
        w.fill_pattern("blk.0.ffn_gate.weight", &[d.hidden, d.ffn], 0.025, 0.01);
        w.fill_pattern("blk.0.ffn_up.weight", &[d.hidden, d.ffn], -0.02, 0.01);
        w.fill_pattern("blk.0.ffn_down.weight", &[d.ffn, d.hidden], 0.03, 0.01);
        // Layer 1: GQA attention
        w.fill_ones("blk.1.attn_norm.weight", d.hidden);
        w.fill_pattern("blk.1.attn_q.weight", &[d.hidden, q_dim], 0.05, 0.01);
        w.fill_pattern("blk.1.attn_k.weight", &[d.hidden, kv_dim], 0.04, 0.01);
        w.fill_pattern("blk.1.attn_v.weight", &[d.hidden, kv_dim], -0.03, 0.01);
        w.fill_pattern("blk.1.attn_output.weight", &[q_dim, d.hidden], 0.03, 0.01);
        w.fill_ones("blk.1.ffn_norm.weight", d.hidden);
        w.fill_pattern("blk.1.ffn_gate.weight", &[d.hidden, d.ffn], 0.03, 0.01);
        w.fill_pattern("blk.1.ffn_up.weight", &[d.hidden, d.ffn], -0.015, 0.01);
        w.fill_pattern("blk.1.ffn_down.weight", &[d.ffn, d.hidden], 0.02, 0.01);
        w
    }

    fn build_hf_mixer_hybrid(d: VariantTestDims) -> VariantWeights {
        let mut w = VariantWeights::new();
        w.fill_pattern("model.embed_tokens.weight", &[d.vocab, d.hidden], 0.1, 0.02);
        w.fill_ones("model.norm.weight", d.hidden);
        w.fill_pattern("lm_head.weight", &[d.vocab, d.hidden], 0.08, 0.015);
        insert_hf_mixer_layer0(&mut w, d);
        insert_hf_attn_layer1(&mut w, d);
        w
    }

    fn insert_hf_mixer_layer0(w: &mut VariantWeights, d: VariantTestDims) {
        let bc_dim = d.n_groups * d.d_state;
        let proj_dim = 2 * d.d_inner + 2 * bc_dim + d.ssm_heads;
        let conv_channels = d.d_inner + 2 * bc_dim;
        w.fill_ones("model.layers.0.input_layernorm.weight", d.hidden);
        w.fill_pattern(
            "model.layers.0.mixer.in_proj.weight",
            &[proj_dim, d.hidden],
            0.03,
            0.01,
        );
        w.fill_pattern(
            "model.layers.0.mixer.conv1d.weight",
            &[conv_channels, d.d_conv],
            0.08,
            0.01,
        );
        w.insert_f32(
            "model.layers.0.mixer.conv1d.bias",
            &[conv_channels],
            &vec![0.02_f32; conv_channels],
        );
        w.insert_f32(
            "model.layers.0.mixer.dt_bias",
            &[d.ssm_heads],
            &vec![0.1_f32; d.ssm_heads],
        );
        w.insert_f32(
            "model.layers.0.mixer.A_log",
            &[d.ssm_heads],
            &vec![(-0.4_f32).abs().ln(); d.ssm_heads],
        );
        w.insert_f32(
            "model.layers.0.mixer.D",
            &[d.ssm_heads],
            &vec![0.5_f32; d.ssm_heads],
        );
        w.fill_ones("model.layers.0.mixer.norm.weight", d.d_inner);
        w.fill_pattern(
            "model.layers.0.mixer.out_proj.weight",
            &[d.hidden, d.d_inner],
            0.04,
            0.01,
        );
        w.fill_ones("model.layers.0.post_attention_layernorm.weight", d.hidden);
        w.fill_pattern(
            "model.layers.0.mlp.gate_proj.weight",
            &[d.ffn, d.hidden],
            0.025,
            0.01,
        );
        w.fill_pattern(
            "model.layers.0.mlp.up_proj.weight",
            &[d.ffn, d.hidden],
            -0.02,
            0.01,
        );
        w.fill_pattern(
            "model.layers.0.mlp.down_proj.weight",
            &[d.hidden, d.ffn],
            0.03,
            0.01,
        );
    }

    fn insert_hf_attn_layer1(w: &mut VariantWeights, d: VariantTestDims) {
        let q_dim = d.n_q * d.head_dim;
        let kv_dim = d.n_kv * d.head_dim;
        w.fill_ones("model.layers.1.input_layernorm.weight", d.hidden);
        w.fill_pattern(
            "model.layers.1.self_attn.q_proj.weight",
            &[q_dim, d.hidden],
            0.05,
            0.01,
        );
        w.fill_pattern(
            "model.layers.1.self_attn.k_proj.weight",
            &[kv_dim, d.hidden],
            0.04,
            0.01,
        );
        w.fill_pattern(
            "model.layers.1.self_attn.v_proj.weight",
            &[kv_dim, d.hidden],
            -0.03,
            0.01,
        );
        w.fill_pattern(
            "model.layers.1.self_attn.o_proj.weight",
            &[d.hidden, q_dim],
            0.03,
            0.01,
        );
        w.fill_ones("model.layers.1.post_attention_layernorm.weight", d.hidden);
        w.fill_pattern(
            "model.layers.1.mlp.gate_proj.weight",
            &[d.ffn, d.hidden],
            0.03,
            0.01,
        );
        w.fill_pattern(
            "model.layers.1.mlp.up_proj.weight",
            &[d.ffn, d.hidden],
            -0.015,
            0.01,
        );
        w.fill_pattern(
            "model.layers.1.mlp.down_proj.weight",
            &[d.hidden, d.ffn],
            0.02,
            0.01,
        );
    }

    fn assert_prefill_decode_parity(
        recipe: &dyn ArchRecipe,
        weights: &dyn ModelWeights,
        tokens: &[u32],
        n_ctx: usize,
        arena_floats: usize,
        label: &str,
    ) {
        let mut kv_prefill = vec![0.0_f32; arena_floats];
        let mut logits_prefill = vec![0.0_f32; SMALL_VARIANT.vocab];
        let mut ctx_prefill =
            ExecutionContext::new(tokens, n_ctx, &mut logits_prefill, &mut kv_prefill).unwrap();
        recipe.prefill_step(&mut ctx_prefill, weights).unwrap();

        let mut kv_decode = vec![0.0_f32; arena_floats];
        let mut logits_decode = vec![0.0_f32; SMALL_VARIANT.vocab];
        let mut ctx_decode =
            ExecutionContext::new(tokens, n_ctx, &mut logits_decode, &mut kv_decode).unwrap();
        for &tok in tokens {
            ctx_decode.prepare_decode(tok).unwrap();
            recipe.decode_step(&mut ctx_decode, weights).unwrap();
        }
        assert_close(&logits_prefill, &logits_decode, 1e-4, label);
    }

    fn assert_close(a: &[f32], b: &[f32], tol: f32, label: &str) {
        assert_eq!(a.len(), b.len());
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                x.is_finite() && y.is_finite() && (x - y).abs() <= tol,
                "{label}[{i}]: {x} vs {y}"
            );
        }
    }

    #[test]
    fn hybrid_variants_default_schedules_and_state_sizing() {
        let z = Zaya1Recipe::new();
        let m = Metis16Recipe::new();
        let p = Plamo2Recipe::new();
        assert_eq!(z.architecture_id(), ZAYA1_ARCH_ID);
        assert_eq!(m.architecture_id(), METIS16_ARCH_ID);
        assert_eq!(p.architecture_id(), PLAMO2_ARCH_ID);
        assert_eq!(z.config.layer_counts(), (7, 21));
        assert_eq!(m.config.layer_counts(), (4, 20));
        assert_eq!(p.config.layer_counts(), (4, 28));
        assert!(z.estimate_state_bytes(64).unwrap() > 0);
        assert!(m.estimate_state_bytes(64).unwrap() > 0);
        assert!(p.estimate_state_bytes(64).unwrap() > 0);
        assert!(z.kv_geometry(64).unwrap().is_some());
        assert!(m.kv_geometry(64).unwrap().is_some());
        assert!(p.kv_geometry(64).unwrap().is_some());
    }

    fn check_single_variant_parity(
        arch: &str,
        weights_g: &VariantWeights,
        weights_st: &VariantWeights,
    ) {
        let tokens = [1_u32, 4, 2];
        let n_ctx = 16_usize;
        let kvs = [
            (format!("{arch}.block_count"), GgufValue::Uint32(2)),
            (format!("{arch}.embedding_length"), GgufValue::Uint32(8)),
            (format!("{arch}.feed_forward_length"), GgufValue::Uint32(16)),
            (format!("{arch}.attention.head_count"), GgufValue::Uint32(2)),
            (
                format!("{arch}.attention.head_count_kv"),
                GgufValue::Uint32(1),
            ),
            (format!("{arch}.attention.key_length"), GgufValue::Uint32(4)),
            (format!("{arch}.ssm.inner_size"), GgufValue::Uint32(8)),
            (format!("{arch}.ssm.conv_kernel"), GgufValue::Uint32(3)),
            (format!("{arch}.ssm.state_size"), GgufValue::Uint32(4)),
            (format!("{arch}.ssm.time_step_rank"), GgufValue::Uint32(2)),
            (format!("{arch}.ssm.group_count"), GgufValue::Uint32(1)),
            (format!("{arch}.vocab_size"), GgufValue::Uint32(10)),
        ];
        let kv_refs: Vec<(&str, GgufValue<'_>)> =
            kvs.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        let g_bytes = weights_g.to_gguf_bytes(arch, &kv_refs);
        let gguf = GgufFile::parse(&g_bytes).expect("parse variant gguf");

        let st_meta = [
            ("general.architecture", arch),
            ("num_attention_heads", "2"),
            ("num_key_value_heads", "1"),
            ("head_dim", "4"),
            ("ssm_inner_size", "8"),
            ("d_conv", "3"),
            ("d_state", "4"),
            ("ssm_heads", "2"),
            ("n_groups", "1"),
        ];
        let st_bytes = weights_st.to_safetensors_bytes(&st_meta);
        let st = SafeTensorsFile::from_bytes(&st_bytes).expect("parse variant safetensors");

        let expected_sched = vec![
            HybridLayerKind::Mamba2Ssd {
                recurrent_layer_slot: 0,
            },
            HybridLayerKind::GqaAttention { kv_layer_slot: 0 },
        ];
        assert_eq!(
            resolve_variant_layer_schedule(arch, 2, Some(gguf.metadata()), &gguf),
            expected_sched
        );
        assert_eq!(
            resolve_variant_layer_schedule(arch, 2, Some(st.metadata()), &st),
            expected_sched
        );

        let (recipe_g, recipe_st, arena_floats): (Box<dyn ArchRecipe>, Box<dyn ArchRecipe>, usize) =
            match arch {
                ZAYA1_ARCH_ID => {
                    let rg = Zaya1Recipe::from_gguf(&gguf).unwrap();
                    let floats = rg.estimate_state_bytes(n_ctx).unwrap() / 4;
                    (
                        Box::new(rg),
                        Box::new(Zaya1Recipe::from_safetensors(&st).unwrap()),
                        floats,
                    )
                }
                METIS16_ARCH_ID => {
                    let rg = Metis16Recipe::from_gguf(&gguf).unwrap();
                    let floats = rg.estimate_state_bytes(n_ctx).unwrap() / 4;
                    (
                        Box::new(rg),
                        Box::new(Metis16Recipe::from_safetensors(&st).unwrap()),
                        floats,
                    )
                }
                _ => {
                    let rg = Plamo2Recipe::from_gguf(&gguf).unwrap();
                    let floats = rg.estimate_state_bytes(n_ctx).unwrap() / 4;
                    (
                        Box::new(rg),
                        Box::new(Plamo2Recipe::from_safetensors(&st).unwrap()),
                        floats,
                    )
                }
            };

        assert_prefill_decode_parity(recipe_g.as_ref(), &gguf, &tokens, n_ctx, arena_floats, arch);
        assert_prefill_decode_parity(
            recipe_st.as_ref(),
            &st,
            &tokens,
            n_ctx,
            arena_floats,
            &format!("{arch}_st"),
        );
    }

    #[test]
    fn hybrid_variants_gguf_and_safetensors_mixer_parity() {
        let weights_g = build_gguf_hybrid(SMALL_VARIANT);
        let weights_st = build_hf_mixer_hybrid(SMALL_VARIANT);
        for arch in [ZAYA1_ARCH_ID, METIS16_ARCH_ID, PLAMO2_ARCH_ID] {
            check_single_variant_parity(arch, &weights_g, &weights_st);
        }
    }

    #[test]
    fn hybrid_variants_metadata_schedule_and_fail_closed() {
        let kvs = [
            (
                "plamo2.attention.head_count_kv",
                GgufValue::Array(GgufArray::Uint32(vec![0, 0, 2, 0])),
            ),
            ("plamo2.block_count", GgufValue::Uint32(4)),
            ("plamo2.embedding_length", GgufValue::Uint32(8)),
            ("plamo2.attention.head_count", GgufValue::Uint32(4)),
            ("plamo2.attention.key_length", GgufValue::Uint32(2)),
            ("plamo2.feed_forward_length", GgufValue::Uint32(16)),
            ("plamo2.ssm.inner_size", GgufValue::Uint32(8)),
            ("plamo2.ssm.conv_kernel", GgufValue::Uint32(4)),
            ("plamo2.ssm.state_size", GgufValue::Uint32(4)),
        ];
        let bytes = create_synthetic_gguf_v3_with_kvs(PLAMO2_ARCH_ID, 32, &kvs, &[]);
        let gguf = GgufFile::parse(&bytes).unwrap();
        let recipe = Plamo2Recipe::from_gguf(&gguf).unwrap();
        assert_eq!(recipe.config.layer_counts(), (1, 3));

        // Architecture mismatch fails closed.
        assert!(matches!(
            Zaya1Recipe::from_gguf(&gguf),
            Err(K3Error::CapabilityMismatch { .. })
        ));
        assert!(matches!(
            Metis16Recipe::from_gguf(&gguf),
            Err(K3Error::CapabilityMismatch { .. })
        ));

        // Non-monotonic schedule slots, zero n_ctx, and NaN attention_scale fail closed.
        let mut bad = HybridVariantConfig::zaya1();
        bad.layer_schedule = vec![HybridLayerKind::GqaAttention { kv_layer_slot: 2 }];
        assert!(matches!(
            bad.validate_config(),
            Err(K3Error::CapabilityMismatch { .. })
        ));

        let mut bad_scale = HybridVariantConfig::metis16();
        bad_scale.attention_scale = Some(f32::INFINITY);
        assert!(matches!(
            bad_scale.validate_config(),
            Err(K3Error::CapabilityMismatch { .. })
        ));

        assert!(matches!(
            estimate_variant_state_bytes(&HybridVariantConfig::plamo2(), 0),
            Err(K3Error::CapabilityMismatch { .. })
        ));

        // Missing required mixer tensor fails closed during execution.
        let mut missing_w = VariantWeights::new();
        missing_w.fill_pattern("model.embed_tokens.weight", &[4, 8], 0.1, 0.01);
        missing_w.fill_ones("model.layers.0.input_layernorm.weight", 8);
        let st_bytes = missing_w.to_safetensors_bytes(&[("general.architecture", ZAYA1_ARCH_ID)]);
        let st = SafeTensorsFile::from_bytes(&st_bytes).unwrap();
        let mut z = Zaya1Recipe::new();
        z.config.hidden_dim = 8;
        z.config.ffn_dim = 16;
        z.config.n_heads_q = 2;
        z.config.n_heads_kv = 1;
        z.config.head_dim = 4;
        z.config.d_inner = 8;
        z.config.d_conv = 3;
        z.config.d_state = 4;
        z.config.n_groups = 1;
        z.config.layer_schedule = vec![HybridLayerKind::Mamba2Ssd {
            recurrent_layer_slot: 0,
        }];
        let mut kv = vec![0.0_f32; 256];
        let mut logits = vec![0.0_f32; 4];
        let mut ctx = ExecutionContext::new(&[0_u32], 16, &mut logits, &mut kv).unwrap();
        assert!(z.prefill_step(&mut ctx, &st).is_err());

        // Malformed numeric metadata in SafeTensors fails closed.
        let bad_st = missing_w.to_safetensors_bytes(&[
            ("general.architecture", METIS16_ARCH_ID),
            ("attention_scale", "not-a-float"),
        ]);
        let bad_st_parsed = SafeTensorsFile::from_bytes(&bad_st).unwrap();
        assert!(matches!(
            Metis16Recipe::from_safetensors(&bad_st_parsed),
            Err(K3Error::CapabilityMismatch { .. })
        ));
    }
}
