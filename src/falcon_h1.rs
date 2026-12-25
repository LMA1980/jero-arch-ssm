//! `Falcon-H1` (`"falcon-h1"`, `0.5B`–`34B`) parallel hybrid Mamba-2 SSM + GQA attention recipe.
//!
//! Each transformer block runs Mamba-2 SSD and GQA attention in parallel over the same pre-norm
//! residual stream, combines both branch deltas with configurable scaling multipliers
//! (`attn_out_multiplier`, `ssm_out_multiplier`, `key_multiplier`, `embedding_multiplier`,
//! `lm_head_multiplier`), and applies a dense `SwiGLU` MLP sublayer. All weight projections stream
//! directly from zero-copy [`ModelWeights`] views without eager `RepackedWeight` expansion.

use core::mem::size_of;

use jero_core::{
    ArchRecipe, ExecutionContext, GgufFile, K3Error, KvGeometry, ModelMetadata, ModelWeights,
    QuantType, RecurrentStateSlotHeader, SafeTensorsFile,
};
use jero_kernels_rvv::RopeType;

use crate::arena::{PingPongRecurrentArena, RECURRENT_HEADER_FLOATS};
use crate::cache::{
    CachedLayerFlags, CachedModelState, cached_layer_flags_with, cached_required_f32_with,
    cached_ssm_heads_hint_with, model_cache_for, with_tls_scratch,
};
use crate::dense::{
    DenseAttnLayerSpec, DenseScratch, finalize_scaled_logits_with_prequant, rmsnorm_standard,
    run_decode_with, run_dense_attention_branch_prefill, run_dense_attention_branch_sublayer,
    run_dense_swiglu_ffn_cached, run_dense_swiglu_ffn_prefill,
};
use crate::hybrid::partition_hybrid_arena;
use crate::mamba2::{
    MambaScratch, load_mamba2_layer_params, resolve_divisible_ssm_geometry,
    run_mamba2_layer_prefill_into, run_mamba2_layer_step,
};
use crate::schedule::KV_BLOCK_SIZE;
use crate::weights::{
    embed_token_into, has_any_tensor, is_supported_quant, resolve_optional_tensor,
};

/// Canonical GGUF / `SafeTensors` architecture identifier for `Falcon-H1`.
pub const FALCON_H1_ARCH_ID: &str = "falcon-h1";

/// Execution recipe for `Falcon-H1` (`0.5B`–`34B`) parallel hybrid Mamba-2 + GQA models.
#[derive(Debug, Clone)]
pub struct FalconH1Recipe {
    /// Number of parallel hybrid transformer blocks.
    pub num_layers: usize,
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
    /// `RoPE` memory layout (`Norm` for GGUF checkpoints, `NeoX` for Hugging Face `SafeTensors`).
    pub rope_type: RopeType,
    /// Optional explicit QK attention score scale overriding `1 / sqrt(head_dim)`.
    pub attention_scale: Option<f32>,
    /// `mu_p` input embedding multiplier applied immediately after token lookup.
    pub embedding_multiplier: f32,
    /// Attention key projection multiplier applied to QK dot-product scaling.
    pub key_multiplier: f32,
    /// Multiplier applied to the parallel GQA attention output delta.
    pub attn_out_multiplier: f32,
    /// Multiplier applied to the parallel Mamba-2 SSM output delta.
    pub ssm_out_multiplier: f32,
    /// Multiplier applied to final LM head logits.
    pub lm_head_multiplier: f32,
}

impl Default for FalconH1Recipe {
    fn default() -> Self {
        Self::new()
    }
}

impl FalconH1Recipe {
    /// Creates the default `Falcon-H1-7B` recipe configuration.
    #[must_use]
    pub const fn new() -> Self {
        Self::falcon_h1_7b()
    }

    /// Preset dimensions matching the `Falcon-H1-0.5B` configuration class.
    #[must_use]
    pub const fn falcon_h1_0_5b() -> Self {
        Self {
            num_layers: 36,
            hidden_dim: 1024,
            ffn_dim: 2560,
            n_heads_q: 8,
            n_heads_kv: 2,
            head_dim: 128,
            d_inner: 1536,
            d_conv: 4,
            d_state: 128,
            ssm_heads: 24,
            n_groups: 1,
            vocab_size: 32_784,
            rms_eps: 1e-5,
            rope_theta: 100_000.0,
            rope_type: RopeType::Norm,
            attention_scale: None,
            embedding_multiplier: 1.0,
            key_multiplier: 1.0,
            attn_out_multiplier: 1.0,
            ssm_out_multiplier: 1.0,
            lm_head_multiplier: 1.0,
        }
    }

    /// Preset dimensions matching the `Falcon-H1-1.5B` configuration class.
    #[must_use]
    pub const fn falcon_h1_1_5b() -> Self {
        Self {
            num_layers: 36,
            hidden_dim: 1536,
            ffn_dim: 4096,
            n_heads_q: 12,
            n_heads_kv: 2,
            head_dim: 128,
            d_inner: 2048,
            d_conv: 4,
            d_state: 128,
            ssm_heads: 32,
            n_groups: 1,
            vocab_size: 32_784,
            rms_eps: 1e-5,
            rope_theta: 100_000.0,
            rope_type: RopeType::Norm,
            attention_scale: None,
            embedding_multiplier: 1.0,
            key_multiplier: 1.0,
            attn_out_multiplier: 1.0,
            ssm_out_multiplier: 1.0,
            lm_head_multiplier: 1.0,
        }
    }

    /// Preset dimensions matching the `Falcon-H1-3B` configuration class.
    #[must_use]
    pub const fn falcon_h1_3b() -> Self {
        Self {
            num_layers: 36,
            hidden_dim: 2560,
            ffn_dim: 9216,
            n_heads_q: 16,
            n_heads_kv: 2,
            head_dim: 160,
            d_inner: 4096,
            d_conv: 4,
            d_state: 128,
            ssm_heads: 64,
            n_groups: 1,
            vocab_size: 65_536,
            rms_eps: 1e-5,
            rope_theta: 100_000.0,
            rope_type: RopeType::Norm,
            attention_scale: None,
            embedding_multiplier: 1.0,
            key_multiplier: 1.0,
            attn_out_multiplier: 1.0,
            ssm_out_multiplier: 1.0,
            lm_head_multiplier: 1.0,
        }
    }

    /// Preset dimensions matching the `Falcon-H1-7B` configuration class.
    #[must_use]
    pub const fn falcon_h1_7b() -> Self {
        Self {
            num_layers: 44,
            hidden_dim: 4096,
            ffn_dim: 14_336,
            n_heads_q: 32,
            n_heads_kv: 4,
            head_dim: 128,
            d_inner: 6144,
            d_conv: 4,
            d_state: 128,
            ssm_heads: 96,
            n_groups: 1,
            vocab_size: 131_072,
            rms_eps: 1e-5,
            rope_theta: 100_000.0,
            rope_type: RopeType::Norm,
            attention_scale: None,
            embedding_multiplier: 1.0,
            key_multiplier: 1.0,
            attn_out_multiplier: 1.0,
            ssm_out_multiplier: 1.0,
            lm_head_multiplier: 1.0,
        }
    }

    /// Preset dimensions matching the `Falcon-H1-34B` configuration class.
    ///
    /// Execution streams quantized tensors directly via zero-copy [`ModelWeights`] views without
    /// expanding checkpoints into eager `RepackedWeight` allocations.
    #[must_use]
    pub const fn falcon_h1_34b() -> Self {
        Self {
            num_layers: 72,
            hidden_dim: 6144,
            ffn_dim: 20_480,
            n_heads_q: 48,
            n_heads_kv: 8,
            head_dim: 128,
            d_inner: 9216,
            d_conv: 4,
            d_state: 256,
            ssm_heads: 144,
            n_groups: 1,
            vocab_size: 131_072,
            rms_eps: 1e-5,
            rope_theta: 100_000.0,
            rope_type: RopeType::Norm,
            attention_scale: None,
            embedding_multiplier: 1.0,
            key_multiplier: 1.0,
            attn_out_multiplier: 1.0,
            ssm_out_multiplier: 1.0,
            lm_head_multiplier: 1.0,
        }
    }

    /// Hydrates a `Falcon-H1` recipe from [`ModelMetadata`], preferring tensor shapes over raw
    /// metadata where available.
    #[must_use]
    pub fn from_metadata(metadata: &ModelMetadata) -> Self {
        let mut recipe = Self::new();
        if metadata.layer_count() > 0 {
            recipe.num_layers = metadata.layer_count();
        }
        if metadata.embedding_dim() > 0 {
            recipe.hidden_dim = metadata.embedding_dim();
        }
        if let Some(tensor_ffn) =
            infer_ffn_dim_from_descriptors(metadata.tensors(), recipe.hidden_dim, recipe.num_layers)
        {
            recipe.ffn_dim = tensor_ffn;
        } else if let Some(ffn) = metadata.feed_forward_length().filter(|&v| v > 0) {
            recipe.ffn_dim = ffn;
        }
        if metadata.head_count() > 0 {
            recipe.n_heads_q = metadata.head_count();
        }
        if metadata.head_count_kv() > 0 {
            recipe.n_heads_kv = metadata.head_count_kv();
        } else if let Some(&first_kv) = metadata.head_count_kv_per_layer().iter().find(|&&v| v > 0)
        {
            recipe.n_heads_kv = first_kv;
        }
        if let Some(kl) = metadata.key_length().filter(|&v| v > 0) {
            recipe.head_dim = kl;
        } else if recipe.n_heads_q > 0 && recipe.hidden_dim >= recipe.n_heads_q {
            recipe.head_dim = (recipe.hidden_dim / recipe.n_heads_q).max(1);
        }
        if let Some(d_inner) = metadata.ssm_inner_size() {
            recipe.d_inner = d_inner;
        } else if metadata.embedding_dim() > 0 {
            recipe.d_inner = metadata.embedding_dim().saturating_mul(2);
        }
        if let Some(d_conv) = metadata.ssm_conv_kernel() {
            recipe.d_conv = d_conv;
        }
        if let Some(d_state) = metadata.ssm_state_size() {
            recipe.d_state = d_state;
        }
        if let Some(rank) = metadata.ssm_time_step_rank() {
            recipe.ssm_heads = rank;
        }
        if let Some(groups) = metadata.ssm_group_count() {
            recipe.n_groups = groups;
        }
        if let Some(vocab) = metadata.vocab_size() {
            recipe.vocab_size = vocab;
        }
        if let Some(eps) = metadata.rms_norm_eps() {
            recipe.rms_eps = eps;
        }
        if let Some(theta) = metadata.rope_freq_base() {
            recipe.rope_theta = theta;
        }
        if metadata.attention_scale().is_some() {
            recipe.attention_scale = metadata.attention_scale();
        }
        if let Some(em) = metadata.embedding_scale() {
            recipe.embedding_multiplier = em;
        }
        if let Some(ls) = metadata.logit_scale() {
            recipe.lm_head_multiplier = ls;
        }
        recipe
    }

    /// Hydrates and validates a `Falcon-H1` recipe from a parsed [`GgufFile`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if `gguf.architecture()` is not `"falcon-h1"`, if
    /// metadata multipliers are non-finite, or if dimensions fail [`Self::validate_config`].
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let arch = gguf.architecture();
        if arch != FALCON_H1_ARCH_ID {
            return Err(K3Error::CapabilityMismatch {
                architecture: FALCON_H1_ARCH_ID.to_owned(),
                reason: format!("expected '{FALCON_H1_ARCH_ID}' in GGUF, found '{arch}'"),
            });
        }
        let meta = gguf.metadata();
        let mut recipe = Self::from_metadata(meta);
        if meta.layer_count() == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: FALCON_H1_ARCH_ID.to_owned(),
                reason: "Falcon-H1 GGUF missing positive block_count".to_owned(),
            });
        }
        if meta.embedding_dim() == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: FALCON_H1_ARCH_ID.to_owned(),
                reason: "Falcon-H1 GGUF missing positive embedding_length".to_owned(),
            });
        }
        if let Some(tensor_ffn) =
            infer_ffn_dim_from_weights(gguf, recipe.hidden_dim, recipe.num_layers)
        {
            recipe.ffn_dim = tensor_ffn;
        }
        if let Some(val) = lookup_gguf_f32(
            gguf,
            &[
                "falcon-h1.embedding_multiplier",
                "falcon-h1.embedding_scale",
                "falcon-h1.mu_p",
            ],
        )? {
            recipe.embedding_multiplier = val;
        }
        if let Some(val) = lookup_gguf_f32(
            gguf,
            &[
                "falcon-h1.attention.key_multiplier",
                "falcon-h1.attention.key_scale",
                "falcon-h1.key_multiplier",
            ],
        )? {
            recipe.key_multiplier = val;
        }
        if let Some(val) = lookup_gguf_f32(
            gguf,
            &[
                "falcon-h1.attention.out_multiplier",
                "falcon-h1.attn_out_multiplier",
                "falcon-h1.attention_out_multiplier",
            ],
        )? {
            recipe.attn_out_multiplier = val;
        }
        if let Some(val) = lookup_gguf_f32(
            gguf,
            &[
                "falcon-h1.ssm.out_multiplier",
                "falcon-h1.ssm_out_multiplier",
                "falcon-h1.mamba_out_multiplier",
            ],
        )? {
            recipe.ssm_out_multiplier = val;
        }
        if let Some(val) = lookup_gguf_f32(
            gguf,
            &["falcon-h1.lm_head_multiplier", "falcon-h1.logit_scale"],
        )? {
            recipe.lm_head_multiplier = val;
        }
        if let Some(val) = lookup_gguf_f32(
            gguf,
            &["falcon-h1.attention.scale", "falcon-h1.attention_scale"],
        )? {
            recipe.attention_scale = Some(val);
        }
        if let Some(val) = lookup_gguf_f32(gguf, &["falcon-h1.attention.layer_norm_rms_epsilon"])? {
            recipe.rms_eps = val;
        }
        if let Some(val) = lookup_gguf_f32(gguf, &["falcon-h1.rope.freq_base"])? {
            recipe.rope_theta = val;
        }
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Hydrates and validates a `Falcon-H1` recipe from a parsed [`SafeTensorsFile`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if `st.architecture()` is not `"falcon-h1"`, if
    /// metadata strings are malformed or non-finite, or if dimensions fail [`Self::validate_config`].
    pub fn from_safetensors(st: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
        let arch = st.architecture();
        if arch != FALCON_H1_ARCH_ID {
            return Err(K3Error::CapabilityMismatch {
                architecture: FALCON_H1_ARCH_ID.to_owned(),
                reason: format!("expected '{FALCON_H1_ARCH_ID}' in SafeTensors, found '{arch}'"),
            });
        }
        let meta = st.metadata();
        let mut recipe = Self::from_metadata(meta);
        recipe.rope_type = RopeType::NeoX;
        if meta.layer_count() == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: FALCON_H1_ARCH_ID.to_owned(),
                reason: "Falcon-H1 SafeTensors missing layers".to_owned(),
            });
        }
        if meta.embedding_dim() == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: FALCON_H1_ARCH_ID.to_owned(),
                reason: "Falcon-H1 SafeTensors missing positive embedding_dim".to_owned(),
            });
        }
        if let Some(tensor_ffn) =
            infer_ffn_dim_from_weights(st, recipe.hidden_dim, recipe.num_layers)
        {
            recipe.ffn_dim = tensor_ffn;
        }
        recipe.apply_safetensors_overrides(st)?;
        recipe.validate_config()?;
        Ok(recipe)
    }

    fn apply_safetensors_overrides(&mut self, st: &SafeTensorsFile<'_>) -> Result<(), K3Error> {
        if let Some(v) = lookup_st_usize(
            st,
            &["falcon-h1.ssm.inner_size", "mamba_d_ssm", "ssm_inner_size"],
        )? {
            self.d_inner = v;
        }
        if let Some(v) =
            lookup_st_usize(st, &["falcon-h1.ssm.conv_kernel", "mamba_d_conv", "d_conv"])?
        {
            self.d_conv = v;
        }
        if let Some(v) = lookup_st_usize(
            st,
            &["falcon-h1.ssm.state_size", "mamba_d_state", "d_state"],
        )? {
            self.d_state = v;
        }
        if let Some(v) = lookup_st_usize(
            st,
            &["falcon-h1.ssm.time_step_rank", "mamba_n_heads", "ssm_heads"],
        )? {
            self.ssm_heads = v;
        }
        if let Some(v) = lookup_st_usize(
            st,
            &["falcon-h1.ssm.group_count", "mamba_n_groups", "n_groups"],
        )? {
            self.n_groups = v;
        }
        if let Some(v) = lookup_st_usize(
            st,
            &[
                "falcon-h1.attention.head_count",
                "num_attention_heads",
                "n_heads_q",
            ],
        )? {
            self.n_heads_q = v;
        }
        if let Some(v) = lookup_st_usize(
            st,
            &[
                "falcon-h1.attention.head_count_kv",
                "num_key_value_heads",
                "n_heads_kv",
            ],
        )? {
            self.n_heads_kv = v;
        }
        if let Some(v) = lookup_st_usize(st, &["falcon-h1.attention.key_length", "head_dim"])? {
            self.head_dim = v;
        }
        self.apply_safetensors_float_overrides(st)
    }

    fn apply_safetensors_float_overrides(
        &mut self,
        st: &SafeTensorsFile<'_>,
    ) -> Result<(), K3Error> {
        if let Some(v) = lookup_st_f32(
            st,
            &[
                "falcon-h1.embedding_multiplier",
                "embedding_multiplier",
                "mu_p",
            ],
        )? {
            self.embedding_multiplier = v;
        }
        if let Some(v) = lookup_st_f32(
            st,
            &["falcon-h1.attention.key_multiplier", "key_multiplier"],
        )? {
            self.key_multiplier = v;
        }
        if let Some(v) = lookup_st_f32(
            st,
            &[
                "falcon-h1.attention.out_multiplier",
                "attn_out_multiplier",
                "attention_out_multiplier",
            ],
        )? {
            self.attn_out_multiplier = v;
        }
        if let Some(v) = lookup_st_f32(
            st,
            &[
                "falcon-h1.ssm.out_multiplier",
                "ssm_out_multiplier",
                "mamba_out_multiplier",
            ],
        )? {
            self.ssm_out_multiplier = v;
        }
        if let Some(v) = lookup_st_f32(st, &["falcon-h1.lm_head_multiplier", "lm_head_multiplier"])?
        {
            self.lm_head_multiplier = v;
        }
        if let Some(v) = lookup_st_f32(st, &["falcon-h1.attention.scale", "attention_scale"])? {
            self.attention_scale = Some(v);
        }
        if let Some(v) = lookup_st_f32(st, &["falcon-h1.rope.freq_base", "rope_theta"])? {
            self.rope_theta = v;
        }
        if let Some(v) = lookup_st_f32(
            st,
            &["falcon-h1.attention.layer_norm_rms_epsilon", "rms_norm_eps"],
        )? {
            self.rms_eps = v;
        }
        Ok(())
    }

    /// Validates all structural dimensions and scalar multipliers fail-closed.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if any dimension, divisibility invariant, epsilon,
    /// rotary base, or multiplier is invalid or non-finite.
    pub fn validate_config(&self) -> Result<(), K3Error> {
        let reject = |reason: String| K3Error::CapabilityMismatch {
            architecture: FALCON_H1_ARCH_ID.to_owned(),
            reason,
        };
        if self.num_layers == 0
            || self.hidden_dim == 0
            || self.ffn_dim == 0
            || self.n_heads_q == 0
            || self.n_heads_kv == 0
            || self.head_dim == 0
            || self.d_inner == 0
            || self.d_state == 0
            || self.n_groups == 0
        {
            return Err(reject(
                "Falcon-H1 dimensions must all be greater than zero".to_owned(),
            ));
        }
        if self.d_conv < 2 {
            return Err(reject(format!(
                "Falcon-H1 d_conv must be >= 2, got {}",
                self.d_conv
            )));
        }
        if self.head_dim % 2 != 0 {
            return Err(reject(format!(
                "Falcon-H1 head_dim ({}) must be even for RoPE",
                self.head_dim
            )));
        }
        if self.n_heads_kv > self.n_heads_q || self.n_heads_q % self.n_heads_kv != 0 {
            return Err(reject(format!(
                "Falcon-H1 n_heads_q ({}) must be a positive multiple of n_heads_kv ({})",
                self.n_heads_q, self.n_heads_kv
            )));
        }
        if self.d_inner % self.n_groups != 0 {
            return Err(reject(format!(
                "Falcon-H1 d_inner ({}) must be divisible by n_groups ({})",
                self.d_inner, self.n_groups
            )));
        }
        if self.ssm_heads > 0
            && (self.d_inner % self.ssm_heads != 0 || self.ssm_heads % self.n_groups != 0)
        {
            return Err(reject(format!(
                "Falcon-H1 ssm_heads ({}) must divide d_inner ({}) and be divisible by n_groups ({})",
                self.ssm_heads, self.d_inner, self.n_groups
            )));
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return Err(reject(
                "Falcon-H1 rms_eps must be finite and strictly positive".to_owned(),
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(reject(
                "Falcon-H1 rope_theta must be finite and strictly positive".to_owned(),
            ));
        }
        if !self.embedding_multiplier.is_finite()
            || !self.key_multiplier.is_finite()
            || !self.attn_out_multiplier.is_finite()
            || !self.ssm_out_multiplier.is_finite()
            || !self.lm_head_multiplier.is_finite()
            || self.attention_scale.is_some_and(|s| !s.is_finite())
        {
            return Err(reject(
                "Falcon-H1 multipliers and attention_scale must be finite".to_owned(),
            ));
        }
        Ok(())
    }

    /// Returns the validated contiguous [`KvGeometry`] covering every parallel attention sublayer.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if recipe dimensions fail validation, `n_ctx == 0`, or sizing overflows.
    pub fn kv_geometry(&self, n_ctx: usize) -> Result<KvGeometry, K3Error> {
        self.validate_config()?;
        if n_ctx == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: FALCON_H1_ARCH_ID.to_owned(),
                reason: "requested context length n_ctx must be greater than zero".to_owned(),
            });
        }
        KvGeometry::new(self.num_layers, self.n_heads_kv, self.head_dim, n_ctx, None)
    }

    /// Returns the checked per-layer O(1) recurrent slot element count (`f32`) covering both
    /// `x`-only and `xBC` causal convolution layouts.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] on invalid dimensions or
    /// [`K3Error::TensorBoundsError`] on `usize` overflow.
    pub fn recurrent_slot_floats(&self) -> Result<usize, K3Error> {
        self.validate_config()?;
        let bc_dim = self
            .n_groups
            .checked_mul(self.d_state)
            .ok_or_else(|| overflow_err("falcon-h1 bc_dim overflowed usize"))?;
        let xbc_channels = bc_dim
            .checked_mul(2)
            .and_then(|v| v.checked_add(self.d_inner))
            .ok_or_else(|| overflow_err("falcon-h1 xBC conv channels overflowed usize"))?;
        let conv_hist = self.d_conv - 1;
        let conv_elems = xbc_channels
            .checked_mul(conv_hist)
            .ok_or_else(|| overflow_err("falcon-h1 conv state elements overflowed usize"))?;
        let ssm_elems = self
            .d_inner
            .checked_mul(self.d_state)
            .ok_or_else(|| overflow_err("falcon-h1 ssm state elements overflowed usize"))?;
        conv_elems
            .checked_add(ssm_elems)
            .ok_or_else(|| overflow_err("falcon-h1 recurrent slot elements overflowed usize"))
    }

    fn effective_attention_scale(&self) -> f32 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "head_dim fits cleanly in f32 mantissa"
        )]
        let base = self
            .attention_scale
            .unwrap_or_else(|| 1.0_f32 / (self.head_dim as f32).sqrt());
        base * self.key_multiplier
    }

    fn resolve_ssm_geometry(
        &self,
        cache: Option<&CachedModelState>,
        weights: &dyn ModelWeights,
    ) -> Result<(usize, usize, usize), K3Error> {
        let req_heads = if self.ssm_heads > 0 {
            self.ssm_heads
        } else {
            cached_ssm_heads_hint_with(cache, || {
                let view = resolve_optional_tensor(
                    weights,
                    &[
                        "blk.0.ssm_a",
                        "backbone.layers.0.mixer.A_log",
                        "model.layers.0.mamba.A_log",
                        "blk.0.ssm_d",
                        "backbone.layers.0.mixer.D",
                        "model.layers.0.mamba.D",
                    ],
                )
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
                architecture: FALCON_H1_ARCH_ID.to_owned(),
                reason: format!(
                    "SSM geometry not divisible: d_inner={}, ssm_heads={}, n_groups={}",
                    self.d_inner, self.ssm_heads, self.n_groups
                ),
            });
        }
        Ok((ssm_heads, ssm_head_dim, n_groups))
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

    fn read_ffn_norm(
        cache: Option<&CachedModelState>,
        weights: &dyn ModelWeights,
        layer: usize,
        hidden_dim: usize,
    ) -> Result<std::sync::Arc<[f32]>, K3Error> {
        let n1 = format!("blk.{layer}.ffn_norm.weight");
        let n2 = format!("blk.{layer}.pre_ff_layernorm.weight");
        let n3 = format!("model.layers.{layer}.post_attention_layernorm.weight");
        let n4 = format!("model.layers.{layer}.pre_ff_layernorm.weight");
        cached_required_f32_with(cache, weights, &[&n1, &n2, &n3, &n4], hidden_dim)
    }

    fn finalize_logits(
        &self,
        cache: Option<&CachedModelState>,
        hidden: &[f32],
        logits: &mut [f32],
        weights: &dyn ModelWeights,
        dense_scratch: &mut DenseScratch,
    ) -> Result<(), K3Error> {
        if logits.is_empty() {
            return Ok(());
        }
        dense_scratch.norm_hidden.resize(self.hidden_dim, 0.0);
        finalize_scaled_logits_with_prequant(
            cache,
            hidden,
            self.rms_eps,
            1.0,
            false,
            logits,
            weights,
            &mut dense_scratch.norm_hidden[..self.hidden_dim],
            &mut dense_scratch.prequant,
        )?;
        if (self.lm_head_multiplier - 1.0).abs() > f32::EPSILON {
            for logit in logits.iter_mut() {
                *logit *= self.lm_head_multiplier;
                if !logit.is_finite() {
                    return Err(overflow_err(
                        "Falcon-H1 lm_head_multiplier produced non-finite logit",
                    ));
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "single-token Falcon-H1 decode executes parallel Mamba-2 + GQA sublayers with O(1) ping-pong state"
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
        let hidden_dim = self.hidden_dim;
        let (ssm_heads, ssm_head_dim, n_groups) = self.resolve_ssm_geometry(cache, weights)?;
        let rec_slot_floats = self.recurrent_slot_floats()?;
        let rec_needed =
            RECURRENT_HEADER_FLOATS.saturating_add(2 * self.num_layers * rec_slot_floats);
        let kv_dim = self.n_heads_kv * self.head_dim;
        let (kv_region_len, rec_end) = partition_hybrid_arena(
            kv_cache.len(),
            self.num_layers,
            self.num_layers,
            kv_dim,
            n_ctx,
            rec_needed,
        );
        let (kv_region, rest) = kv_cache.split_at_mut(kv_region_len);
        let rec_len = rec_end.saturating_sub(kv_region_len).min(rest.len());
        let rec_region = &mut rest[..rec_len];

        let mut rec_arena =
            PingPongRecurrentArena::open(rec_region, self.num_layers, rec_slot_floats);
        if pos == 0 {
            rec_arena.reset();
        }

        dense_scratch.hidden.resize(hidden_dim, 0.0);
        let mut hidden = std::mem::take(&mut dense_scratch.hidden);
        if let Err(err) = embed_token_into(tok, hidden_dim, weights, &mut hidden) {
            dense_scratch.hidden = hidden;
            return Err(err);
        }
        scale_slice_checked(
            &mut hidden,
            self.embedding_multiplier,
            "Falcon-H1 embedding_multiplier produced non-finite activation",
        )?;

        let attn_scale = self.effective_attention_scale();
        let base_spec = DenseAttnLayerSpec {
            ffn_dim: self.ffn_dim,
            n_heads_q: self.n_heads_q,
            n_heads_kv: self.n_heads_kv,
            head_dim: self.head_dim,
            rms_eps: self.rms_eps,
            rope_theta: self.rope_theta,
            rope_type: self.rope_type,
            use_rope: true,
            layer_flags: CachedLayerFlags::default(),
            sliding_window: None,
        };
        let layer_stride = kv_region.len() / self.num_layers;
        let mut slot_buf = std::mem::take(&mut mamba_scratch.slot_buf);
        slot_buf.resize(rec_slot_floats, 0.0);
        let mut ssm_delta = std::mem::take(&mut mamba_scratch.hidden);
        ssm_delta.resize(hidden_dim, 0.0);

        let res = (|| -> Result<(), K3Error> {
            for layer in 0..self.num_layers {
                let mut layer_spec = base_spec;
                layer_spec.layer_flags = Self::attn_layer_flags(cache, weights, layer);
                let layer_kv = if layer_stride > 0 && (layer + 1) * layer_stride <= kv_region.len()
                {
                    &mut kv_region[layer * layer_stride..(layer + 1) * layer_stride]
                } else {
                    &mut kv_region[..0]
                };

                run_dense_attention_branch_sublayer(
                    cache,
                    layer_spec,
                    layer,
                    pos,
                    seq_len,
                    &hidden,
                    layer_kv,
                    weights,
                    Some(attn_scale),
                    None,
                    dense_scratch,
                )?;

                rec_arena.read_slot(layer, &mut slot_buf);
                let ssm_params = load_mamba2_layer_params(
                    cache,
                    weights,
                    layer,
                    self.d_inner,
                    self.d_conv,
                    self.d_state,
                    ssm_heads,
                    n_groups,
                )?;
                let conv_elems = ssm_params.conv_channels * (self.d_conv - 1);
                let (conv_state, ssm_rest) = slot_buf.split_at_mut(conv_elems);
                let ssm_state = &mut ssm_rest[..self.d_inner * self.d_state];
                ssm_delta.fill(0.0);
                run_mamba2_layer_step(
                    cache,
                    layer,
                    &dense_scratch.norm_hidden[..hidden_dim],
                    &mut ssm_delta,
                    conv_state,
                    ssm_state,
                    self.d_inner,
                    self.d_conv,
                    self.d_state,
                    ssm_heads,
                    ssm_head_dim,
                    n_groups,
                    self.rms_eps,
                    weights,
                    mamba_scratch,
                )?;
                rec_arena.write_staging_slot(layer, &slot_buf);

                for ((h, &a), &s) in hidden
                    .iter_mut()
                    .zip(dense_scratch.proj_attn[..hidden_dim].iter())
                    .zip(ssm_delta[..hidden_dim].iter())
                {
                    *h += a * self.attn_out_multiplier + s * self.ssm_out_multiplier;
                    if !h.is_finite() {
                        return Err(overflow_err(
                            "Falcon-H1 parallel branch merge produced non-finite activation",
                        ));
                    }
                }

                let ffn_norm_w = Self::read_ffn_norm(cache, weights, layer, hidden_dim)?;
                dense_scratch.norm_ffn_in.resize(hidden_dim, 0.0);
                rmsnorm_standard(
                    &mut dense_scratch.norm_ffn_in[..hidden_dim],
                    &hidden,
                    &ffn_norm_w,
                    self.rms_eps,
                )?;
                let norm_ffn_copy = std::mem::take(&mut dense_scratch.norm_ffn_in);
                let ffn_res = run_dense_swiglu_ffn_cached(
                    cache,
                    layer,
                    hidden_dim,
                    self.ffn_dim,
                    &norm_ffn_copy,
                    weights,
                    dense_scratch,
                );
                dense_scratch.norm_ffn_in = norm_ffn_copy;
                ffn_res?;
                for (h, &f) in hidden
                    .iter_mut()
                    .zip(dense_scratch.ffn_out[..hidden_dim].iter())
                {
                    *h += f;
                }
            }
            self.finalize_logits(cache, &hidden, logits, weights, dense_scratch)
        })();

        dense_scratch.hidden = hidden;
        mamba_scratch.slot_buf = slot_buf;
        mamba_scratch.hidden = ssm_delta;
        res?;
        rec_arena.commit(u32::try_from(pos + 1).unwrap_or(u32::MAX));
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "batched Falcon-H1 prefill executes parallel Mamba-2 chunk scan + GQA prefill GEMMs"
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
                architecture: FALCON_H1_ARCH_ID.to_owned(),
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

        let hidden_dim = self.hidden_dim;
        let (ssm_heads, ssm_head_dim, n_groups) = self.resolve_ssm_geometry(cache, weights)?;
        let rec_slot_floats = self.recurrent_slot_floats()?;
        let rec_needed =
            RECURRENT_HEADER_FLOATS.saturating_add(2 * self.num_layers * rec_slot_floats);

        let mut h_seq = vec![0.0_f32; seq_len * hidden_dim];
        for (t, &tok) in prompt.iter().enumerate() {
            embed_token_into(
                tok,
                hidden_dim,
                weights,
                &mut h_seq[t * hidden_dim..(t + 1) * hidden_dim],
            )?;
        }
        scale_slice_checked(
            &mut h_seq,
            self.embedding_multiplier,
            "Falcon-H1 embedding_multiplier produced non-finite activation",
        )?;

        let compute_logits = ctx.compute_logits();
        let (final_logits, kv_slice, _) = ctx.buffers_and_scratch_mut();
        let kv_dim = self.n_heads_kv * self.head_dim;
        let (kv_region_len, rec_end) = partition_hybrid_arena(
            kv_slice.len(),
            self.num_layers,
            self.num_layers,
            kv_dim,
            n_ctx,
            rec_needed,
        );
        let (kv_region, rest) = kv_slice.split_at_mut(kv_region_len);
        let rec_len = rec_end.saturating_sub(kv_region_len).min(rest.len());
        let rec_region = &mut rest[..rec_len];

        let mut rec_arena =
            PingPongRecurrentArena::open(rec_region, self.num_layers, rec_slot_floats);
        if start_pos == 0 {
            rec_arena.reset();
        }

        let attn_scale = self.effective_attention_scale();
        let base_spec = DenseAttnLayerSpec {
            ffn_dim: self.ffn_dim,
            n_heads_q: self.n_heads_q,
            n_heads_kv: self.n_heads_kv,
            head_dim: self.head_dim,
            rms_eps: self.rms_eps,
            rope_theta: self.rope_theta,
            rope_type: self.rope_type,
            use_rope: true,
            layer_flags: CachedLayerFlags::default(),
            sliding_window: None,
        };
        let layer_stride = kv_region.len() / self.num_layers;
        mamba_scratch.slot_buf.resize(rec_slot_floats, 0.0);

        for layer in 0..self.num_layers {
            let mut layer_spec = base_spec;
            layer_spec.layer_flags = Self::attn_layer_flags(cache, weights, layer);
            let layer_kv = if layer_stride > 0 && (layer + 1) * layer_stride <= kv_region.len() {
                &mut kv_region[layer * layer_stride..(layer + 1) * layer_stride]
            } else {
                &mut kv_region[..0]
            };

            run_dense_attention_branch_prefill(
                cache,
                layer_spec,
                layer,
                start_pos,
                seq_len,
                hidden_dim,
                &h_seq,
                layer_kv,
                weights,
                Some(attn_scale),
                None,
                &mut dense_scratch,
            )?;

            let mut slot_buf = std::mem::take(&mut mamba_scratch.slot_buf);
            rec_arena.read_slot(layer, &mut slot_buf);
            let ssm_params = load_mamba2_layer_params(
                cache,
                weights,
                layer,
                self.d_inner,
                self.d_conv,
                self.d_state,
                ssm_heads,
                n_groups,
            )?;
            let conv_elems = ssm_params.conv_channels * (self.d_conv - 1);
            let (conv_state, ssm_rest) = slot_buf.split_at_mut(conv_elems);
            let ssm_state = &mut ssm_rest[..self.d_inner * self.d_state];
            let ssm_res = run_mamba2_layer_prefill_into(
                cache,
                layer,
                seq_len,
                hidden_dim,
                &dense_scratch.norm_hidden[..seq_len * hidden_dim],
                self.d_inner,
                self.d_conv,
                self.d_state,
                ssm_heads,
                ssm_head_dim,
                n_groups,
                self.rms_eps,
                conv_state,
                ssm_state,
                weights,
                &mut mamba_scratch,
            );
            rec_arena.write_staging_slot(layer, &slot_buf);
            mamba_scratch.slot_buf = slot_buf;
            ssm_res?;

            for ((h, &a), &s) in h_seq
                .iter_mut()
                .zip(dense_scratch.proj_attn[..seq_len * hidden_dim].iter())
                .zip(mamba_scratch.out_proj[..seq_len * hidden_dim].iter())
            {
                *h += a * self.attn_out_multiplier + s * self.ssm_out_multiplier;
                if !h.is_finite() {
                    return Err(overflow_err(
                        "Falcon-H1 parallel prefill branch merge produced non-finite activation",
                    ));
                }
            }

            let ffn_norm_w = Self::read_ffn_norm(cache, weights, layer, hidden_dim)?;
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
            let ffn_res = run_dense_swiglu_ffn_prefill(
                layer,
                seq_len,
                hidden_dim,
                self.ffn_dim,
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
            let last_hidden = &h_seq[(seq_len - 1) * hidden_dim..];
            self.finalize_logits(
                cache,
                last_hidden,
                final_logits,
                weights,
                &mut dense_scratch,
            )?;
        }

        rec_arena.commit(u32::try_from(end_pos).unwrap_or(u32::MAX));
        let _ = ctx.advance_position(seq_len)?;
        Ok(())
    }
}

/// Estimates total workspace bytes for a `Falcon-H1` model: paged-KV planes (`KV_BLOCK_SIZE`-padded)
/// plus the double-buffered O(1) ping-pong recurrent arena header and banks.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] if `n_ctx == 0` or recipe dimensions are invalid, or
/// [`K3Error::TensorBoundsError`] if byte sizing overflows `usize`.
pub fn estimate_falcon_h1_state_bytes(
    recipe: &FalconH1Recipe,
    n_ctx: usize,
) -> Result<usize, K3Error> {
    let kv_geom = recipe.kv_geometry(n_ctx)?;
    let kv_tokens_padded = n_ctx
        .div_ceil(KV_BLOCK_SIZE)
        .checked_mul(KV_BLOCK_SIZE)
        .ok_or_else(|| overflow_err("falcon-h1 KV block padding overflowed usize"))?;
    let kv_bytes_per_layer = kv_geom
        .kv_dim()?
        .checked_mul(2)
        .and_then(|v| v.checked_mul(kv_tokens_padded))
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .ok_or_else(|| overflow_err("falcon-h1 KV bytes per layer overflowed usize"))?;
    let kv_total = kv_bytes_per_layer
        .checked_mul(recipe.num_layers)
        .ok_or_else(|| overflow_err("falcon-h1 total KV bytes overflowed usize"))?;
    let rec_slot_bytes = recipe
        .recurrent_slot_floats()?
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| overflow_err("falcon-h1 recurrent slot bytes overflowed usize"))?;
    let rec_banks_bytes = recipe
        .num_layers
        .checked_mul(2)
        .and_then(|slots| slots.checked_mul(rec_slot_bytes))
        .ok_or_else(|| overflow_err("falcon-h1 dual-bank recurrent bytes overflowed usize"))?;
    let rec_total = size_of::<RecurrentStateSlotHeader>()
        .checked_add(rec_banks_bytes)
        .ok_or_else(|| overflow_err("falcon-h1 recurrent region bytes overflowed usize"))?;
    kv_total
        .checked_add(rec_total)
        .ok_or_else(|| overflow_err("falcon-h1 combined state bytes overflowed usize"))
}

std::thread_local! {
    static FALCON_H1_DECODE_SCRATCH: std::cell::RefCell<Option<(DenseScratch, MambaScratch)>> =
        const { std::cell::RefCell::new(None) };
}

impl ArchRecipe for FalconH1Recipe {
    fn architecture_id(&self) -> &'static str {
        FALCON_H1_ARCH_ID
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
        self.execute_batched_prefill(ctx, weights)
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let cache_arc = model_cache_for(weights);
        let cache = cache_arc.as_deref();
        let n_ctx = ctx.n_ctx();
        with_tls_scratch(
            &FALCON_H1_DECODE_SCRATCH,
            |(dense_scratch, mamba_scratch)| {
                run_decode_with(ctx, FALCON_H1_ARCH_ID, |tok, pos, kv, logits| {
                    self.execute_single_token(
                        cache,
                        (tok, pos, pos + 1, n_ctx),
                        logits,
                        kv,
                        weights,
                        dense_scratch,
                        mamba_scratch,
                    )
                })
            },
        )
    }
}

fn overflow_err(reason: &str) -> K3Error {
    K3Error::TensorBoundsError {
        tensor_name: "falcon_h1_state".to_owned(),
        offset: 0,
        byte_len: 0,
        buffer_len: usize::MAX,
        reason: reason.to_owned(),
    }
}

fn scale_slice_checked(values: &mut [f32], factor: f32, err_msg: &str) -> Result<(), K3Error> {
    if (factor - 1.0).abs() <= f32::EPSILON {
        return Ok(());
    }
    for val in values {
        *val *= factor;
        if !val.is_finite() {
            return Err(overflow_err(err_msg));
        }
    }
    Ok(())
}

fn lookup_gguf_f32(gguf: &GgufFile<'_>, keys: &[&str]) -> Result<Option<f32>, K3Error> {
    for &key in keys {
        if let Some(raw) = gguf.metadata_value(key) {
            let Some(val) = raw.as_f32() else {
                return Err(K3Error::CapabilityMismatch {
                    architecture: FALCON_H1_ARCH_ID.to_owned(),
                    reason: format!("GGUF key '{key}' is not a valid float scalar"),
                });
            };
            if !val.is_finite() {
                return Err(K3Error::CapabilityMismatch {
                    architecture: FALCON_H1_ARCH_ID.to_owned(),
                    reason: format!("GGUF key '{key}' must be finite"),
                });
            }
            return Ok(Some(val));
        }
    }
    Ok(None)
}

fn lookup_st_f32(st: &SafeTensorsFile<'_>, keys: &[&str]) -> Result<Option<f32>, K3Error> {
    for &key in keys {
        if let Some(raw) = st.metadata_value(key) {
            let trimmed = raw.trim();
            let val = trimmed
                .parse::<f32>()
                .map_err(|err| K3Error::CapabilityMismatch {
                    architecture: FALCON_H1_ARCH_ID.to_owned(),
                    reason: format!("SafeTensors key '{key}' failed f32 parse: {err}"),
                })?;
            if !val.is_finite() {
                return Err(K3Error::CapabilityMismatch {
                    architecture: FALCON_H1_ARCH_ID.to_owned(),
                    reason: format!("SafeTensors key '{key}' must be finite"),
                });
            }
            return Ok(Some(val));
        }
    }
    Ok(None)
}

fn lookup_st_usize(st: &SafeTensorsFile<'_>, keys: &[&str]) -> Result<Option<usize>, K3Error> {
    for &key in keys {
        if let Some(raw) = st.metadata_value(key) {
            let trimmed = raw.trim();
            let val = trimmed
                .parse::<usize>()
                .map_err(|err| K3Error::CapabilityMismatch {
                    architecture: FALCON_H1_ARCH_ID.to_owned(),
                    reason: format!("SafeTensors key '{key}' failed usize parse: {err}"),
                })?;
            if val == 0 {
                return Err(K3Error::CapabilityMismatch {
                    architecture: FALCON_H1_ARCH_ID.to_owned(),
                    reason: format!("SafeTensors key '{key}' must be greater than zero"),
                });
            }
            return Ok(Some(val));
        }
    }
    Ok(None)
}

fn infer_ffn_dim_from_descriptors(
    descriptors: &[jero_core::TensorDescriptor],
    hidden_dim: usize,
    layer_count: usize,
) -> Option<usize> {
    if hidden_dim == 0 || descriptors.is_empty() {
        return None;
    }
    for layer in 0..layer_count.max(1) {
        for suffix in [
            format!("blk.{layer}.ffn_gate.weight"),
            format!("blk.{layer}.ffn_up.weight"),
            format!("model.layers.{layer}.mlp.gate_proj.weight"),
            format!("model.layers.{layer}.mlp.up_proj.weight"),
        ] {
            if let Some(desc) = descriptors.iter().find(|t| t.name() == suffix) {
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

fn infer_ffn_dim_from_weights(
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
        ArchRecipe, ExecutionContext, GgufFile, GgufValue, K3Error, ModelWeights, QuantType,
        SafeTensorsFile, TensorView,
    };

    use super::{FALCON_H1_ARCH_ID, FalconH1Recipe, estimate_falcon_h1_state_bytes};
    use crate::arena::inspect_ping_pong_header;
    use crate::hybrid::partition_hybrid_arena;
    use crate::schedule::KV_BLOCK_SIZE;

    struct SyntheticWeights {
        tensors: BTreeMap<String, (QuantType, Vec<usize>, Vec<u8>)>,
        total_bytes: usize,
    }

    impl SyntheticWeights {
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
            self.insert_raw(name, QuantType::F32, shape, bytes);
        }

        fn insert_raw(&mut self, name: &str, quant: QuantType, shape: &[usize], bytes: Vec<u8>) {
            if let Some((_, _, old)) = self.tensors.remove(name) {
                self.total_bytes = self.total_bytes.saturating_sub(old.len());
            }
            self.total_bytes += bytes.len();
            self.tensors
                .insert(name.to_owned(), (quant, shape.to_vec(), bytes));
        }

        fn fill_pattern(&mut self, name: &str, shape: &[usize], base: f32, step: f32) {
            let len: usize = shape.iter().product();
            let vals: Vec<f32> = (0..len)
                .map(|i| {
                    let centered = f32::from(u16::try_from(i % 17).unwrap_or(0)) - 8.0;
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

    impl ModelWeights for SyntheticWeights {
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
    struct Dims {
        layers: usize,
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

    const SMALL: Dims = Dims {
        layers: 2,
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
        vocab: 12,
    };

    fn build_gguf_falcon_h1_weights(d: Dims, use_xbc_conv: bool) -> SyntheticWeights {
        let mut w = SyntheticWeights::new();
        w.fill_pattern("token_embd.weight", &[d.hidden, d.vocab], 0.12, 0.02);
        w.fill_ones("output_norm.weight", d.hidden);
        w.fill_pattern("output.weight", &[d.hidden, d.vocab], 0.08, 0.015);
        let q_dim = d.n_q * d.head_dim;
        let kv_dim = d.n_kv * d.head_dim;
        let bc_dim = d.n_groups * d.d_state;
        let proj_dim = 2 * d.d_inner + 2 * bc_dim + d.ssm_heads;
        let conv_channels = if use_xbc_conv {
            d.d_inner + 2 * bc_dim
        } else {
            d.d_inner
        };
        for l in 0..d.layers {
            let s = 0.012 * f32::from(u8::try_from(l + 1).unwrap_or(1));
            w.fill_ones(&format!("blk.{l}.attn_norm.weight"), d.hidden);
            w.fill_pattern(
                &format!("blk.{l}.attn_q.weight"),
                &[d.hidden, q_dim],
                0.05,
                s,
            );
            w.fill_pattern(
                &format!("blk.{l}.attn_k.weight"),
                &[d.hidden, kv_dim],
                0.04,
                s,
            );
            w.fill_pattern(
                &format!("blk.{l}.attn_v.weight"),
                &[d.hidden, kv_dim],
                -0.03,
                s,
            );
            w.fill_pattern(
                &format!("blk.{l}.attn_output.weight"),
                &[q_dim, d.hidden],
                0.03,
                s,
            );

            w.fill_pattern(
                &format!("blk.{l}.ssm_in.weight"),
                &[d.hidden, proj_dim],
                0.03,
                s,
            );
            w.fill_pattern(
                &format!("blk.{l}.ssm_conv1d.weight"),
                &[d.d_conv, conv_channels],
                0.09,
                0.01,
            );
            w.insert_f32(
                &format!("blk.{l}.ssm_conv1d.bias"),
                &[conv_channels],
                &vec![0.02_f32; conv_channels],
            );
            w.insert_f32(
                &format!("blk.{l}.ssm_dt.bias"),
                &[d.ssm_heads],
                &vec![0.1_f32; d.ssm_heads],
            );
            w.insert_f32(
                &format!("blk.{l}.ssm_a"),
                &[d.ssm_heads],
                &vec![-0.35_f32; d.ssm_heads],
            );
            w.insert_f32(
                &format!("blk.{l}.ssm_d"),
                &[d.ssm_heads],
                &vec![0.6_f32; d.ssm_heads],
            );
            w.fill_ones(&format!("blk.{l}.ssm_norm.weight"), d.d_inner);
            w.fill_pattern(
                &format!("blk.{l}.ssm_out.weight"),
                &[d.d_inner, d.hidden],
                0.04,
                s,
            );

            w.fill_ones(&format!("blk.{l}.ffn_norm.weight"), d.hidden);
            w.fill_pattern(
                &format!("blk.{l}.ffn_gate.weight"),
                &[d.hidden, d.ffn],
                0.03,
                s,
            );
            w.fill_pattern(
                &format!("blk.{l}.ffn_up.weight"),
                &[d.hidden, d.ffn],
                -0.02,
                s,
            );
            w.fill_pattern(
                &format!("blk.{l}.ffn_down.weight"),
                &[d.ffn, d.hidden],
                0.025,
                s,
            );
        }
        w
    }

    fn build_hf_falcon_h1_weights(d: Dims) -> SyntheticWeights {
        let mut w = SyntheticWeights::new();
        w.fill_pattern(
            "model.embed_tokens.weight",
            &[d.vocab, d.hidden],
            0.12,
            0.02,
        );
        w.fill_ones("model.norm.weight", d.hidden);
        w.fill_pattern("lm_head.weight", &[d.vocab, d.hidden], 0.08, 0.015);
        for l in 0..d.layers {
            insert_hf_falcon_h1_layer(&mut w, d, l);
        }
        w
    }

    fn insert_hf_falcon_h1_layer(w: &mut SyntheticWeights, d: Dims, l: usize) {
        let q_dim = d.n_q * d.head_dim;
        let kv_dim = d.n_kv * d.head_dim;
        let bc_dim = d.n_groups * d.d_state;
        let proj_dim = 2 * d.d_inner + 2 * bc_dim + d.ssm_heads;
        let conv_channels = d.d_inner + 2 * bc_dim;
        let s = 0.012 * f32::from(u8::try_from(l + 1).unwrap_or(1));
        w.fill_ones(
            &format!("model.layers.{l}.input_layernorm.weight"),
            d.hidden,
        );
        w.fill_pattern(
            &format!("model.layers.{l}.self_attn.q_proj.weight"),
            &[q_dim, d.hidden],
            0.05,
            s,
        );
        w.fill_pattern(
            &format!("model.layers.{l}.self_attn.k_proj.weight"),
            &[kv_dim, d.hidden],
            0.04,
            s,
        );
        w.fill_pattern(
            &format!("model.layers.{l}.self_attn.v_proj.weight"),
            &[kv_dim, d.hidden],
            -0.03,
            s,
        );
        w.fill_pattern(
            &format!("model.layers.{l}.self_attn.o_proj.weight"),
            &[d.hidden, q_dim],
            0.03,
            s,
        );
        w.fill_pattern(
            &format!("model.layers.{l}.mamba.in_proj.weight"),
            &[proj_dim, d.hidden],
            0.03,
            s,
        );
        w.fill_pattern(
            &format!("model.layers.{l}.mamba.conv1d.weight"),
            &[conv_channels, d.d_conv],
            0.09,
            0.01,
        );
        w.insert_f32(
            &format!("model.layers.{l}.mamba.conv1d.bias"),
            &[conv_channels],
            &vec![0.02_f32; conv_channels],
        );
        w.insert_f32(
            &format!("model.layers.{l}.mamba.dt_bias"),
            &[d.ssm_heads],
            &vec![0.1_f32; d.ssm_heads],
        );
        w.insert_f32(
            &format!("model.layers.{l}.mamba.A_log"),
            &[d.ssm_heads],
            &vec![(-0.35_f32).abs().ln(); d.ssm_heads],
        );
        w.insert_f32(
            &format!("model.layers.{l}.mamba.D"),
            &[d.ssm_heads],
            &vec![0.6_f32; d.ssm_heads],
        );
        w.fill_ones(&format!("model.layers.{l}.mamba.norm.weight"), d.d_inner);
        w.fill_pattern(
            &format!("model.layers.{l}.mamba.out_proj.weight"),
            &[d.hidden, d.d_inner],
            0.04,
            s,
        );
        w.fill_ones(
            &format!("model.layers.{l}.pre_ff_layernorm.weight"),
            d.hidden,
        );
        w.fill_pattern(
            &format!("model.layers.{l}.mlp.gate_proj.weight"),
            &[d.ffn, d.hidden],
            0.03,
            s,
        );
        w.fill_pattern(
            &format!("model.layers.{l}.mlp.up_proj.weight"),
            &[d.ffn, d.hidden],
            -0.02,
            s,
        );
        w.fill_pattern(
            &format!("model.layers.{l}.mlp.down_proj.weight"),
            &[d.hidden, d.ffn],
            0.025,
            s,
        );
    }

    fn gguf_kvs(d: Dims) -> Vec<(&'static str, GgufValue<'static>)> {
        vec![
            (
                "falcon-h1.block_count",
                GgufValue::Uint32(u32::try_from(d.layers).unwrap()),
            ),
            (
                "falcon-h1.embedding_length",
                GgufValue::Uint32(u32::try_from(d.hidden).unwrap()),
            ),
            (
                "falcon-h1.feed_forward_length",
                GgufValue::Uint32(u32::try_from(d.ffn).unwrap()),
            ),
            (
                "falcon-h1.attention.head_count",
                GgufValue::Uint32(u32::try_from(d.n_q).unwrap()),
            ),
            (
                "falcon-h1.attention.head_count_kv",
                GgufValue::Uint32(u32::try_from(d.n_kv).unwrap()),
            ),
            (
                "falcon-h1.attention.key_length",
                GgufValue::Uint32(u32::try_from(d.head_dim).unwrap()),
            ),
            (
                "falcon-h1.ssm.inner_size",
                GgufValue::Uint32(u32::try_from(d.d_inner).unwrap()),
            ),
            (
                "falcon-h1.ssm.conv_kernel",
                GgufValue::Uint32(u32::try_from(d.d_conv).unwrap()),
            ),
            (
                "falcon-h1.ssm.state_size",
                GgufValue::Uint32(u32::try_from(d.d_state).unwrap()),
            ),
            (
                "falcon-h1.ssm.time_step_rank",
                GgufValue::Uint32(u32::try_from(d.ssm_heads).unwrap()),
            ),
            (
                "falcon-h1.ssm.group_count",
                GgufValue::Uint32(u32::try_from(d.n_groups).unwrap()),
            ),
            (
                "falcon-h1.vocab_size",
                GgufValue::Uint32(u32::try_from(d.vocab).unwrap()),
            ),
            ("falcon-h1.embedding_multiplier", GgufValue::Float32(1.25)),
            (
                "falcon-h1.attention.key_multiplier",
                GgufValue::Float32(0.8),
            ),
            (
                "falcon-h1.attention.out_multiplier",
                GgufValue::Float32(0.75),
            ),
            ("falcon-h1.ssm.out_multiplier", GgufValue::Float32(0.6)),
            ("falcon-h1.lm_head_multiplier", GgufValue::Float32(0.5)),
        ]
    }

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                a.is_finite() && e.is_finite() && (a - e).abs() <= tol,
                "{label}[{i}]: actual={a}, expected={e}, tol={tol}"
            );
        }
    }

    #[test]
    fn falcon_h1_presets_and_34b_state_sizing() {
        for (name, recipe) in [
            ("0.5b", FalconH1Recipe::falcon_h1_0_5b()),
            ("1.5b", FalconH1Recipe::falcon_h1_1_5b()),
            ("3b", FalconH1Recipe::falcon_h1_3b()),
            ("7b", FalconH1Recipe::falcon_h1_7b()),
            ("34b", FalconH1Recipe::falcon_h1_34b()),
        ] {
            recipe
                .validate_config()
                .unwrap_or_else(|e| panic!("preset {name} invalid: {e}"));
            assert_eq!(recipe.architecture_id(), FALCON_H1_ARCH_ID);
            let bytes = estimate_falcon_h1_state_bytes(&recipe, 128)
                .unwrap_or_else(|e| panic!("preset {name} sizing failed: {e}"));
            assert!(bytes > 0);
            let kv = recipe.kv_geometry(128).expect("kv geometry");
            assert_eq!(kv.num_layers, recipe.num_layers);
            assert_eq!(kv.n_heads_kv, recipe.n_heads_kv);
            assert_eq!(kv.head_dim, recipe.head_dim);
        }

        let r34 = FalconH1Recipe::falcon_h1_34b();
        let n_ctx = 64_usize;
        let expected_kv_floats = r34.num_layers * 2 * r34.n_heads_kv * r34.head_dim * n_ctx;
        let rec_floats = r34.recurrent_slot_floats().expect("34b rec slot floats");
        let rec_needed = crate::arena::RECURRENT_HEADER_FLOATS + 2 * r34.num_layers * rec_floats;
        let total_bytes = estimate_falcon_h1_state_bytes(&r34, n_ctx).expect("34b state bytes");
        let (kv_len, rec_end) = partition_hybrid_arena(
            total_bytes / 4,
            r34.num_layers,
            r34.num_layers,
            r34.n_heads_kv * r34.head_dim,
            n_ctx,
            rec_needed,
        );
        assert_eq!(kv_len, expected_kv_floats);
        assert_eq!(rec_end, total_bytes / 4);
        assert_eq!(n_ctx % KV_BLOCK_SIZE, 0);
    }

    #[test]
    fn falcon_h1_gguf_prefill_decode_parity_and_multipliers() {
        let weights = build_gguf_falcon_h1_weights(SMALL, true);
        let kvs = gguf_kvs(SMALL);
        let gguf_bytes = weights.to_gguf_bytes(FALCON_H1_ARCH_ID, &kvs);
        let gguf = GgufFile::parse(&gguf_bytes).expect("parse falcon-h1 gguf");
        let recipe = FalconH1Recipe::from_gguf(&gguf).expect("hydrate falcon-h1 gguf");
        assert!((recipe.embedding_multiplier - 1.25).abs() <= f32::EPSILON);
        assert!((recipe.key_multiplier - 0.8).abs() <= f32::EPSILON);
        assert!((recipe.attn_out_multiplier - 0.75).abs() <= f32::EPSILON);
        assert!((recipe.ssm_out_multiplier - 0.6).abs() <= f32::EPSILON);
        assert!((recipe.lm_head_multiplier - 0.5).abs() <= f32::EPSILON);
        recipe
            .validate_model(gguf.metadata(), &gguf)
            .expect("validate");

        let n_ctx = 16_usize;
        let arena_floats = estimate_falcon_h1_state_bytes(&recipe, n_ctx).unwrap() / 4;
        let tokens = [1_u32, 3, 5];

        let mut kv_prefill = vec![0.0_f32; arena_floats];
        let mut logits_prefill = vec![0.0_f32; SMALL.vocab];
        let mut ctx_p = ExecutionContext::new(&tokens, n_ctx, &mut logits_prefill, &mut kv_prefill)
            .expect("prefill ctx");
        recipe.prefill_step(&mut ctx_p, &gguf).expect("prefill");
        assert_eq!(ctx_p.position(), tokens.len());

        let mut kv_step = vec![0.0_f32; arena_floats];
        let mut logits_step = vec![0.0_f32; SMALL.vocab];
        let mut ctx_s = ExecutionContext::new(&tokens, n_ctx, &mut logits_step, &mut kv_step)
            .expect("step ctx");
        for &tok in &tokens {
            ctx_s.prepare_decode(tok).expect("stage token");
            recipe.decode_step(&mut ctx_s, &gguf).expect("decode");
        }
        assert_close(&logits_prefill, &logits_step, 1e-4, "falcon-h1 parity");

        // Verify ping-pong recurrent header committed after prefill.
        let kv_dim = SMALL.n_kv * SMALL.head_dim;
        let rec_slot = recipe.recurrent_slot_floats().unwrap();
        let rec_needed = crate::arena::RECURRENT_HEADER_FLOATS + 2 * SMALL.layers * rec_slot;
        let (kv_len, rec_end) = partition_hybrid_arena(
            arena_floats,
            SMALL.layers,
            SMALL.layers,
            kv_dim,
            n_ctx,
            rec_needed,
        );
        let (_, committed_step) =
            inspect_ping_pong_header(&kv_prefill[kv_len..rec_end]).expect("initialized header");
        assert_eq!(committed_step, 3);

        // Verify attn_out_multiplier and ssm_out_multiplier actively alter outputs.
        let mut attn_only = recipe.clone();
        attn_only.ssm_out_multiplier = 0.0;
        let mut kv_a = vec![0.0_f32; arena_floats];
        let mut logits_a = vec![0.0_f32; SMALL.vocab];
        let mut ctx_a =
            ExecutionContext::new(&tokens, n_ctx, &mut logits_a, &mut kv_a).expect("attn ctx");
        attn_only
            .prefill_step(&mut ctx_a, &gguf)
            .expect("attn only");

        let mut ssm_only = recipe;
        ssm_only.attn_out_multiplier = 0.0;
        let mut kv_m = vec![0.0_f32; arena_floats];
        let mut logits_m = vec![0.0_f32; SMALL.vocab];
        let mut ctx_m =
            ExecutionContext::new(&tokens, n_ctx, &mut logits_m, &mut kv_m).expect("ssm ctx");
        ssm_only.prefill_step(&mut ctx_m, &gguf).expect("ssm only");

        let diff_a: f32 = logits_prefill
            .iter()
            .zip(logits_a.iter())
            .map(|(x, y)| (x - y).abs())
            .sum();
        let diff_m: f32 = logits_prefill
            .iter()
            .zip(logits_m.iter())
            .map(|(x, y)| (x - y).abs())
            .sum();
        assert!(diff_a > 1e-4, "ssm_out_multiplier had no effect");
        assert!(diff_m > 1e-4, "attn_out_multiplier had no effect");
    }

    #[test]
    fn falcon_h1_safetensors_hydration_and_quantized_streaming() {
        let weights = build_hf_falcon_h1_weights(SMALL);
        let meta = [
            ("general.architecture", FALCON_H1_ARCH_ID),
            ("falcon-h1.attention.head_count", "2"),
            ("falcon-h1.attention.head_count_kv", "1"),
            ("falcon-h1.attention.key_length", "4"),
            ("falcon-h1.ssm.inner_size", "8"),
            ("falcon-h1.ssm.conv_kernel", "3"),
            ("falcon-h1.ssm.state_size", "4"),
            ("falcon-h1.ssm.time_step_rank", "2"),
            ("falcon-h1.ssm.group_count", "1"),
            ("embedding_multiplier", "1.0"),
            ("key_multiplier", "1.0"),
            ("attn_out_multiplier", "1.0"),
            ("ssm_out_multiplier", "1.0"),
        ];
        let st_bytes = weights.to_safetensors_bytes(&meta);
        let st = SafeTensorsFile::from_bytes(&st_bytes).expect("parse falcon-h1 safetensors");
        let recipe = FalconH1Recipe::from_safetensors(&st).expect("hydrate falcon-h1 st");
        assert_eq!(recipe.num_layers, SMALL.layers);
        assert_eq!(recipe.hidden_dim, SMALL.hidden);
        assert_eq!(recipe.ffn_dim, SMALL.ffn);

        let n_ctx = 16_usize;
        let arena_floats = estimate_falcon_h1_state_bytes(&recipe, n_ctx).unwrap() / 4;
        let mut kv = vec![0.0_f32; arena_floats];
        let mut logits = vec![0.0_f32; SMALL.vocab];
        let mut ctx = ExecutionContext::new(&[0_u32, 2], n_ctx, &mut logits, &mut kv).unwrap();
        recipe.prefill_step(&mut ctx, &st).expect("st prefill");
        assert!(logits.iter().all(|v| v.is_finite()));

        // Verify quantized Q8_0 support without eager weight repacking.
        assert!(recipe.supports_quant(QuantType::Q4_0));
        assert!(recipe.supports_quant(QuantType::Q8_0));
        assert!(recipe.supports_quant(QuantType::Q4_K_M));
    }

    #[test]
    fn falcon_h1_fail_closed_validation() {
        let mut bad = FalconH1Recipe::falcon_h1_0_5b();
        bad.ssm_out_multiplier = f32::NAN;
        assert!(matches!(
            bad.validate_config(),
            Err(K3Error::CapabilityMismatch { .. })
        ));

        let mut bad_conv = FalconH1Recipe::falcon_h1_0_5b();
        bad_conv.d_conv = 1;
        assert!(matches!(
            bad_conv.validate_config(),
            Err(K3Error::CapabilityMismatch { .. })
        ));

        let valid = FalconH1Recipe::falcon_h1_0_5b();
        assert!(matches!(
            estimate_falcon_h1_state_bytes(&valid, 0),
            Err(K3Error::CapabilityMismatch { .. })
        ));

        let weights = build_gguf_falcon_h1_weights(SMALL, false);
        let kvs = gguf_kvs(SMALL);
        let wrong_arch_bytes = weights.to_gguf_bytes("llama", &kvs);
        let wrong_gguf = GgufFile::parse(&wrong_arch_bytes).unwrap();
        assert!(matches!(
            FalconH1Recipe::from_gguf(&wrong_gguf),
            Err(K3Error::CapabilityMismatch { .. })
        ));

        let st_bytes = weights.to_safetensors_bytes(&[
            ("general.architecture", FALCON_H1_ARCH_ID),
            ("ssm_out_multiplier", "NaN"),
        ]);
        let st = SafeTensorsFile::from_bytes(&st_bytes).unwrap();
        assert!(matches!(
            FalconH1Recipe::from_safetensors(&st),
            Err(K3Error::CapabilityMismatch { .. })
        ));
    }
}
