//! Hybrid attention + SSM/short-conv recipes (`jamba`, `zamba2`, `granitehybrid`, `lfm2`, `lfm2moe`)
//! with cached 1D parameters, pre-quantized decode, and batched prefill GEMM.

use jero_core::{
    ArchRecipe, ExecutionContext, GgufFile, K3Error, ModelMetadata, ModelWeights, QuantType,
};
use jero_kernels_rvv::{
    RopeType, lfm2_shortconv_step_f32, mamba2_conv1d_silu_chunk_f32, mamba2_ssd_chunk_scan_f32,
};

use crate::arena::{PingPongRecurrentArena, RECURRENT_HEADER_FLOATS};
use crate::cache::{
    CachedLayerFlags, CachedModelState, ShortConvLayerParams, cached_ffn_norm_with,
    cached_layer_flags_with, cached_optional_f32_with, cached_required_f32_with,
    cached_shortconv_layer_with, cached_ssm_heads_hint_with, model_cache_for, with_tls_scratch,
};
use crate::dense::{
    DenseAttnLayerSpec, DenseScratch, dispatch_moe_ffn_batch, even_head_dim,
    finalize_scaled_logits_with_prequant, rmsnorm_standard, router_present, run_decode_with,
    run_dense_attention_prefill_scaled, run_dense_attention_sublayer_scaled,
    run_dense_swiglu_ffn_cached, run_dense_swiglu_ffn_into, run_dense_swiglu_ffn_prefill,
};
use crate::mamba2::{
    MambaScratch, apply_grouped_ssm_norm, load_mamba2_layer_params, probe_ssm_conv_channels,
    read_ssm_input_norm, resolve_divisible_ssm_geometry, run_mamba2_layer_step,
};
use crate::schedule::{
    HybridLayerKind, KV_BLOCK_SIZE, hybrid_recurrent_slot_floats, resolve_hybrid_layer_schedule,
    resolve_hybrid_layer_schedule_for_metadata, resolve_hybrid_layer_schedule_with_metadata,
};
use crate::weights::{
    embed_token_into, has_any_tensor, infer_dense_ffn_dim_from_descriptors,
    infer_dense_ffn_dim_from_weights, is_supported_quant, matmul_linear_batch_strict_with_prequant,
    project_named_into_with_prequant, resolve_optional_tensor, resolve_required_tensor,
};

/// Executes one `LFM2` gated causal depthwise short-convolution operator step, delegating
/// directly to [`lfm2_shortconv_step_f32`] over `[dim, l_cache - 1]` history and `[dim, l_cache]`
/// filter weights.
///
/// # Errors
///
/// Returns [`K3Error`] if dimensions or buffer lengths fail kernel validation.
#[expect(
    clippy::too_many_arguments,
    reason = "matches lfm2_shortconv_step_f32 gate, projection, state, and kernel arguments"
)]
pub fn lfm2_shortconv_step(
    conv_state: &mut [f32],
    b_gate: &[f32],
    c_gate: &[f32],
    x_proj: &[f32],
    conv_weight: &[f32],
    conv_bias: Option<&[f32]>,
    out: &mut [f32],
    dim: usize,
    l_cache: usize,
) -> Result<(), K3Error> {
    lfm2_shortconv_step_f32(
        conv_state,
        b_gate,
        c_gate,
        x_proj,
        conv_weight,
        conv_bias,
        out,
        dim,
        l_cache,
    )
}

/// Hybrid attention + SSM/short-convolution execution recipe covering `jamba`, `zamba2`,
/// `granitehybrid`, and `LiquidAI` `lfm2`.
///
/// Dispatches each layer via [`HybridLayerKind`]: `GqaAttention` layers update paged KV cache
/// planes through their compact `kv_layer_slot`, while `Mamba2Ssd` and `Lfm2ShortConv` layers
/// execute linear-time state updates over trailing double-buffered ping-pong recurrent banks.
#[derive(Debug, Clone)]
pub struct HybridSsmTransformerRecipe {
    /// Exact architecture identifier (`"jamba"`, `"zamba2"`, `"granitehybrid"`, or `"lfm2"`).
    pub architecture_id: &'static str,
    /// Per-layer dispatch schedule built at load time or via [`resolve_hybrid_layer_schedule`].
    pub layer_schedule: Vec<HybridLayerKind>,
    /// Model embedding and hidden dimension.
    pub hidden_dim: usize,
    /// Feed-forward intermediate dimension.
    pub ffn_dim: usize,
    /// Attention query head count.
    pub n_heads_q: usize,
    /// Attention key/value head count.
    pub n_heads_kv: usize,
    /// Scalar dimension per attention head.
    pub head_dim: usize,
    /// Inner SSM expansion width (`ssm.inner_size`).
    pub d_inner: usize,
    /// Causal conv kernel width (`ssm.conv_kernel`).
    pub d_conv: usize,
    /// Mamba-2 state width (`ssm.state_size`).
    pub d_state: usize,
    /// Mamba-2 SSM head count (`ssm.time_step_rank`; `0` auto-infers from checkpoint `ssm_a`).
    pub ssm_heads: usize,
    /// Mamba-2 B/C group count (`ssm.group_count`).
    pub n_groups: usize,
    /// LFM2 short-convolution cache length (`shortconv.l_cache`).
    pub shortconv_l_cache: usize,
    /// Output vocabulary size.
    pub vocab_size: usize,
    /// `RMSNorm` epsilon.
    pub rms_eps: f32,
    /// `RoPE` base frequency (`rope.freq_base`).
    pub rope_theta: f32,
    /// Whether attention layers apply rotary embeddings (`false` for `NoPE` Granite-4 hybrid).
    pub use_rope: bool,
    /// `RoPE` memory layout (`NeoX` for `LFM2`, `Norm` for `Jamba`/`Zamba2`/`GraniteHybrid`).
    pub rope_type: RopeType,
    /// Optional `GraniteHybrid` embedding multiplier (`1.0` default).
    pub embedding_scale: f32,
    /// Optional `GraniteHybrid` residual branch multiplier (`1.0` default).
    pub residual_scale: f32,
    /// Optional `GraniteHybrid` explicit attention score scale override.
    pub attention_scale: Option<f32>,
    /// Optional `GraniteHybrid` output logit divisor (`1.0` default).
    pub logit_scale: f32,
}

/// Type alias exposing [`HybridSsmTransformerRecipe`] as `Lfm2Recipe`.
pub type Lfm2Recipe = HybridSsmTransformerRecipe;

impl Default for HybridSsmTransformerRecipe {
    fn default() -> Self {
        Self::new_lfm2()
    }
}

impl HybridSsmTransformerRecipe {
    /// Creates an alternating 1:7 `Jamba` hybrid attention + Mamba-2 recipe (`"jamba"`).
    #[must_use]
    pub fn new_jamba() -> Self {
        let mut schedule = Vec::with_capacity(32);
        let mut kv_slot = 0_usize;
        let mut ssm_slot = 0_usize;
        for idx in 0..32_usize {
            if idx % 8 == 4 {
                schedule.push(HybridLayerKind::GqaAttention {
                    kv_layer_slot: kv_slot,
                });
                kv_slot += 1;
            } else {
                schedule.push(HybridLayerKind::Mamba2Ssd {
                    recurrent_layer_slot: ssm_slot,
                });
                ssm_slot += 1;
            }
        }
        Self {
            architecture_id: "jamba",
            layer_schedule: schedule,
            hidden_dim: 4096,
            ffn_dim: 14_336,
            n_heads_q: 32,
            n_heads_kv: 8,
            head_dim: 128,
            d_inner: 8192,
            d_conv: 4,
            d_state: 16,
            ssm_heads: 0,
            n_groups: 1,
            shortconv_l_cache: 3,
            vocab_size: 65_536,
            rms_eps: 1e-6,
            rope_theta: 10_000.0,
            use_rope: true,
            rope_type: RopeType::Norm,
            embedding_scale: 1.0,
            residual_scale: 1.0,
            attention_scale: None,
            logit_scale: 1.0,
        }
    }

    /// Creates a `Zamba2` hybrid attention + Mamba-2 recipe (`"zamba2"`).
    #[must_use]
    pub fn new_zamba2() -> Self {
        let mut recipe = Self::new_jamba();
        recipe.architecture_id = "zamba2";
        recipe
    }

    /// Creates a `GraniteHybrid` (`Granite 4.0` / `Bamba`) recipe (`"granitehybrid"`).
    #[must_use]
    pub fn new_granitehybrid() -> Self {
        let mut schedule = Vec::with_capacity(32);
        let mut kv_slot = 0_usize;
        let mut ssm_slot = 0_usize;
        for idx in 0..32_usize {
            if idx % 8 == 7 {
                schedule.push(HybridLayerKind::GqaAttention {
                    kv_layer_slot: kv_slot,
                });
                kv_slot += 1;
            } else {
                schedule.push(HybridLayerKind::Mamba2Ssd {
                    recurrent_layer_slot: ssm_slot,
                });
                ssm_slot += 1;
            }
        }
        Self {
            architecture_id: "granitehybrid",
            layer_schedule: schedule,
            hidden_dim: 4096,
            ffn_dim: 11_008,
            n_heads_q: 32,
            n_heads_kv: 8,
            head_dim: 128,
            d_inner: 8192,
            d_conv: 4,
            d_state: 128,
            ssm_heads: 0,
            n_groups: 1,
            shortconv_l_cache: 3,
            vocab_size: 49_152,
            rms_eps: 1e-5,
            rope_theta: 1_000_000.0,
            use_rope: false,
            rope_type: RopeType::Norm,
            embedding_scale: 1.0,
            residual_scale: 1.0,
            attention_scale: None,
            logit_scale: 1.0,
        }
    }

    /// Creates a `LiquidAI` `LFM2` hybrid GQA + `ShortConv` recipe (`"lfm2"`).
    #[must_use]
    pub fn new_lfm2() -> Self {
        let mut schedule = Vec::with_capacity(16);
        let mut kv_slot = 0_usize;
        let mut sc_slot = 0_usize;
        for idx in 0..16_usize {
            if matches!(idx, 2 | 5 | 8 | 10 | 12 | 14) {
                schedule.push(HybridLayerKind::GqaAttention {
                    kv_layer_slot: kv_slot,
                });
                kv_slot += 1;
            } else {
                schedule.push(HybridLayerKind::Lfm2ShortConv {
                    recurrent_layer_slot: sc_slot,
                });
                sc_slot += 1;
            }
        }
        Self {
            architecture_id: "lfm2",
            layer_schedule: schedule,
            hidden_dim: 2048,
            ffn_dim: 8192,
            n_heads_q: 32,
            n_heads_kv: 8,
            head_dim: 64,
            d_inner: 2048,
            d_conv: 3,
            d_state: 16,
            ssm_heads: 0,
            n_groups: 1,
            shortconv_l_cache: 3,
            vocab_size: 65_536,
            rms_eps: 1e-5,
            rope_theta: 1_000_000.0,
            use_rope: true,
            rope_type: RopeType::NeoX,
            embedding_scale: 1.0,
            residual_scale: 1.0,
            attention_scale: None,
            logit_scale: 1.0,
        }
    }

    /// Constructs a compact hybrid recipe with an explicit [`HybridLayerKind`] schedule.
    #[must_use]
    pub fn from_schedule(
        architecture_id: &'static str,
        layer_schedule: Vec<HybridLayerKind>,
    ) -> Self {
        let mut base = match architecture_id {
            "jamba" => Self::new_jamba(),
            "zamba2" => Self::new_zamba2(),
            "granitehybrid" => Self::new_granitehybrid(),
            _ => Self::new_lfm2(),
        };
        base.architecture_id = architecture_id;
        base.layer_schedule = layer_schedule;
        base
    }

    /// Hydrates a hybrid recipe (`"jamba"`, `"zamba2"`, `"granitehybrid"`, `"lfm2"`, or `"lfm2moe"`)
    /// from [`ModelMetadata`], preferring `blk.{l}.ffn_gate.weight` / `blk.{l}.ffn_up.weight` tensor
    /// shapes (`[hidden, ffn_dim]`) over raw `{arch}.feed_forward_length` metadata.
    #[must_use]
    pub fn from_metadata(metadata: &ModelMetadata) -> Self {
        let arch_id = match metadata.architecture() {
            "jamba" => "jamba",
            "zamba2" => "zamba2",
            "granitehybrid" => "granitehybrid",
            "lfm2moe" => "lfm2moe",
            _ => "lfm2",
        };
        let mut recipe = Self::from_schedule(arch_id, Vec::new());
        let num_layers = if metadata.layer_count() > 0 {
            metadata.layer_count()
        } else {
            match arch_id {
                "lfm2" | "lfm2moe" => 16,
                _ => 32,
            }
        };
        recipe.layer_schedule =
            resolve_hybrid_layer_schedule_for_metadata(arch_id, num_layers, Some(metadata));
        if metadata.embedding_dim() > 0 {
            recipe.hidden_dim = metadata.embedding_dim();
        }
        if let Some(tensor_ffn) =
            infer_dense_ffn_dim_from_descriptors(metadata.tensors(), recipe.hidden_dim, num_layers)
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
        recipe.n_heads_kv = recipe.n_heads_kv.min(recipe.n_heads_q).max(1);
        if let Some(kl) = metadata.key_length().filter(|&v| v > 0) {
            recipe.head_dim = kl;
        } else if recipe.n_heads_q > 0 && recipe.hidden_dim >= recipe.n_heads_q {
            recipe.head_dim = (recipe.hidden_dim / recipe.n_heads_q).max(1);
        }
        if let Some(d_inner) = metadata.ssm_inner_size() {
            recipe.d_inner = d_inner;
        } else if metadata.embedding_dim() > 0 && !matches!(arch_id, "lfm2" | "lfm2moe") {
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
        if let Some(l_cache) = metadata.shortconv_l_cache() {
            recipe.shortconv_l_cache = l_cache;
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
        if let Some(es) = metadata.embedding_scale() {
            recipe.embedding_scale = es;
        }
        if let Some(rs) = metadata.residual_scale() {
            recipe.residual_scale = rs;
        }
        if metadata.attention_scale().is_some() {
            recipe.attention_scale = metadata.attention_scale();
        }
        if let Some(ls) = metadata.logit_scale() {
            recipe.logit_scale = ls;
        }
        recipe
    }

    /// Hydrates a hybrid recipe directly from a parsed [`GgufFile`], preferring
    /// `blk.0.ffn_gate.weight` / `blk.{l}.ffn_gate.weight` tensor shapes over raw metadata.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if the checkpoint has zero layers or zero hidden dim.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let meta = gguf.metadata();
        let mut recipe = Self::from_metadata(meta);
        let num_layers = meta.layer_count().max(recipe.layer_schedule.len()).max(1);
        recipe.layer_schedule = resolve_hybrid_layer_schedule_with_metadata(
            recipe.architecture_id,
            num_layers,
            Some(meta),
            gguf,
        );
        if let Some(tensor_ffn) =
            infer_dense_ffn_dim_from_weights(gguf, recipe.hidden_dim, num_layers)
        {
            recipe.ffn_dim = tensor_ffn;
        }
        if recipe.hidden_dim == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: recipe.architecture_id.to_owned(),
                reason: "hybrid GGUF missing positive embedding_length".to_owned(),
            });
        }
        Ok(recipe)
    }

    fn effective_schedule(&self, weights: &dyn ModelWeights) -> Vec<HybridLayerKind> {
        if weights.tensor_count() > 0 {
            let inferred = resolve_hybrid_layer_schedule(self.layer_schedule.len().max(1), weights);
            if inferred
                .iter()
                .any(|k| !matches!(k, HybridLayerKind::GqaAttention { .. }))
            {
                return inferred;
            }
        }
        if self.layer_schedule.is_empty() {
            vec![HybridLayerKind::GqaAttention { kv_layer_slot: 0 }]
        } else {
            self.layer_schedule.clone()
        }
    }

    fn resolve_ssm_heads(
        &self,
        cache: Option<&CachedModelState>,
        schedule: &[HybridLayerKind],
        weights: &dyn ModelWeights,
    ) -> usize {
        if self.ssm_heads > 0 {
            return self.ssm_heads;
        }
        let probed = cached_ssm_heads_hint_with(cache, || {
            let first_ssm = schedule
                .iter()
                .position(|k| matches!(k, HybridLayerKind::Mamba2Ssd { .. }))?;
            let a_g = format!("blk.{first_ssm}.ssm_a");
            let a_b = format!("backbone.layers.{first_ssm}.mixer.A_log");
            let a_m = format!("model.layers.{first_ssm}.mamba.A_log");
            let d_g = format!("blk.{first_ssm}.ssm_d");
            if let Ok(Some(view)) = resolve_optional_tensor(weights, &[&a_g, &a_b, &a_m, &d_g]) {
                let elems = view.num_elements();
                if elems > 0 {
                    return Some(elems);
                }
            }
            None
        });
        probed.unwrap_or(self.n_heads_q)
    }

    fn attn_layer_flags(
        cache: Option<&CachedModelState>,
        weights: &dyn ModelWeights,
        layer_idx: usize,
    ) -> CachedLayerFlags {
        cached_layer_flags_with(cache, layer_idx, || {
            let q_norm_gguf = format!("blk.{layer_idx}.attn_q_norm.weight");
            let k_norm_gguf = format!("blk.{layer_idx}.attn_k_norm.weight");
            let q_norm_hf = format!("model.layers.{layer_idx}.self_attn.q_layernorm.weight");
            let k_norm_hf = format!("model.layers.{layer_idx}.self_attn.k_layernorm.weight");
            let q_bias_gguf = format!("blk.{layer_idx}.attn_q.bias");
            let k_bias_gguf = format!("blk.{layer_idx}.attn_k.bias");
            let v_bias_gguf = format!("blk.{layer_idx}.attn_v.bias");
            let q_bias_hf = format!("model.layers.{layer_idx}.self_attn.q_proj.bias");
            let k_bias_hf = format!("model.layers.{layer_idx}.self_attn.k_proj.bias");
            let v_bias_hf = format!("model.layers.{layer_idx}.self_attn.v_proj.bias");
            CachedLayerFlags::default()
                .with_qk_norm(has_any_tensor(
                    weights,
                    &[&q_norm_gguf, &k_norm_gguf, &q_norm_hf, &k_norm_hf],
                ))
                .with_qkv_bias(has_any_tensor(
                    weights,
                    &[
                        &q_bias_gguf,
                        &k_bias_gguf,
                        &v_bias_gguf,
                        &q_bias_hf,
                        &k_bias_hf,
                        &v_bias_hf,
                    ],
                ))
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches single-layer Mamba2 SSD update inside hybrid loop"
    )]
    fn run_hybrid_ssm_layer(
        &self,
        cache: Option<&CachedModelState>,
        layer_idx: usize,
        recurrent_layer_slot: usize,
        hidden: &mut [f32],
        slot_buf: &mut [f32],
        rec_arena: &mut PingPongRecurrentArena<'_>,
        ssm_geom: (usize, usize, usize, usize, usize, usize),
        weights: &dyn ModelWeights,
        dense_scratch: &mut DenseScratch,
        mamba_scratch: &mut MambaScratch,
    ) -> Result<(), K3Error> {
        let hidden_dim = hidden.len();
        let (d_inner, d_conv, d_state, ssm_heads, ssm_head_dim, n_groups) = ssm_geom;
        let norm_w = read_ssm_input_norm(cache, weights, layer_idx, hidden_dim)?;
        dense_scratch.norm_hidden.resize(hidden_dim, 0.0);
        rmsnorm_standard(
            &mut dense_scratch.norm_hidden,
            hidden,
            &norm_w,
            self.rms_eps,
        )?;

        let (conv_channels, _) =
            probe_ssm_conv_channels(weights, layer_idx, d_inner, d_conv, n_groups, d_state)?;
        rec_arena.read_slot(recurrent_layer_slot, slot_buf);
        let conv_elems = conv_channels * (d_conv - 1);
        let (conv_state, ssm_rest) = slot_buf.split_at_mut(conv_elems);
        let ssm_state = &mut ssm_rest[..d_inner * d_state];
        dense_scratch.expert_out.resize(hidden_dim, 0.0);
        dense_scratch.expert_out[..hidden_dim].copy_from_slice(hidden);
        run_mamba2_layer_step(
            cache,
            layer_idx,
            &dense_scratch.norm_hidden[..hidden_dim],
            &mut dense_scratch.expert_out[..hidden_dim],
            conv_state,
            ssm_state,
            d_inner,
            d_conv,
            d_state,
            ssm_heads,
            ssm_head_dim,
            n_groups,
            self.rms_eps,
            weights,
            mamba_scratch,
        )?;
        for (h, &d) in hidden
            .iter_mut()
            .zip(dense_scratch.expert_out[..hidden_dim].iter())
        {
            let branch = d - *h;
            *h += branch * self.residual_scale;
        }
        rec_arena.write_staging_slot(recurrent_layer_slot, slot_buf);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared single-token ShortConv branch computes output into mamba_scratch.out_proj"
    )]
    pub(crate) fn run_shortconv_branch_step(
        cache: Option<&CachedModelState>,
        layer_idx: usize,
        recurrent_layer_slot: usize,
        l_cache: usize,
        rms_eps: f32,
        hidden: &[f32],
        slot_buf: &mut [f32],
        rec_arena: &mut PingPongRecurrentArena<'_>,
        weights: &dyn ModelWeights,
        dense_scratch: &mut DenseScratch,
        mamba_scratch: &mut MambaScratch,
    ) -> Result<(), K3Error> {
        let hidden_dim = hidden.len();
        let l_cache = l_cache.max(2);
        let sc = cached_shortconv_layer_with(cache, (layer_idx, hidden_dim, l_cache), || {
            let n_op = format!("blk.{layer_idx}.operator_norm.weight");
            let n_attn = format!("blk.{layer_idx}.attn_norm.weight");
            let n_hf_op = format!("model.layers.{layer_idx}.operator_norm.weight");
            let n_hf_in = format!("model.layers.{layer_idx}.input_layernorm.weight");
            let norm_w = cached_required_f32_with(
                cache,
                weights,
                &[&n_op, &n_attn, &n_hf_op, &n_hf_in],
                hidden_dim,
            )?;
            let conv_weight_gguf = format!("blk.{layer_idx}.shortconv.conv.weight");
            let conv_weight_alt = format!("blk.{layer_idx}.shortconv_conv.weight");
            let conv_weight_hf = format!("model.layers.{layer_idx}.conv.conv.weight");
            let conv_weight = cached_required_f32_with(
                cache,
                weights,
                &[&conv_weight_gguf, &conv_weight_alt, &conv_weight_hf],
                hidden_dim * l_cache,
            )?;
            let conv_bias_gguf = format!("blk.{layer_idx}.shortconv.conv.bias");
            let conv_bias_hf = format!("model.layers.{layer_idx}.conv.conv.bias");
            let conv_bias = cached_optional_f32_with(
                cache,
                weights,
                &[&conv_bias_gguf, &conv_bias_hf],
                hidden_dim,
            )?;
            let in_g = format!("blk.{layer_idx}.shortconv.in_proj.weight");
            let in_hf = format!("model.layers.{layer_idx}.conv.in_proj.weight");
            let in_proj_name = resolve_required_tensor(weights, &[&in_g, &in_hf])?
                .name()
                .to_owned();
            let out_g = format!("blk.{layer_idx}.shortconv.out_proj.weight");
            let out_hf = format!("model.layers.{layer_idx}.conv.out_proj.weight");
            let out_proj_name = resolve_required_tensor(weights, &[&out_g, &out_hf])?
                .name()
                .to_owned();
            Ok(std::sync::Arc::new(ShortConvLayerParams {
                norm_w,
                conv_weight,
                conv_bias,
                in_proj_name,
                out_proj_name,
            }))
        })?;
        dense_scratch.norm_hidden.resize(hidden_dim, 0.0);
        rmsnorm_standard(&mut dense_scratch.norm_hidden, hidden, &sc.norm_w, rms_eps)?;

        mamba_scratch.in_proj.resize(3 * hidden_dim, 0.0);
        mamba_scratch.prequant.reset();
        project_named_into_with_prequant(
            weights,
            &sc.in_proj_name,
            &dense_scratch.norm_hidden[..hidden_dim],
            &mut mamba_scratch.prequant,
            &mut mamba_scratch.in_proj[..3 * hidden_dim],
        )?;
        let b_gate = &mamba_scratch.in_proj[0..hidden_dim];
        let c_gate = &mamba_scratch.in_proj[hidden_dim..2 * hidden_dim];
        let x_proj = &mamba_scratch.in_proj[2 * hidden_dim..3 * hidden_dim];

        let conv_elems = hidden_dim * (l_cache - 1);
        rec_arena.read_slot(recurrent_layer_slot, slot_buf);
        let conv_state = &mut slot_buf[..conv_elems];
        mamba_scratch.conv_out.resize(hidden_dim, 0.0);
        lfm2_shortconv_step(
            conv_state,
            b_gate,
            c_gate,
            x_proj,
            &sc.conv_weight,
            sc.conv_bias.as_deref(),
            &mut mamba_scratch.conv_out[..hidden_dim],
            hidden_dim,
            l_cache,
        )?;

        mamba_scratch.out_proj.resize(hidden_dim, 0.0);
        mamba_scratch.prequant.reset();
        project_named_into_with_prequant(
            weights,
            &sc.out_proj_name,
            &mamba_scratch.conv_out[..hidden_dim],
            &mut mamba_scratch.prequant,
            &mut mamba_scratch.out_proj[..hidden_dim],
        )?;
        rec_arena.write_staging_slot(recurrent_layer_slot, slot_buf);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared batched ShortConv branch computes output into mamba_scratch.out_proj"
    )]
    pub(crate) fn run_shortconv_branch_prefill(
        cache: Option<&CachedModelState>,
        layer_idx: usize,
        recurrent_layer_slot: usize,
        seq_len: usize,
        hidden_dim: usize,
        l_cache: usize,
        rms_eps: f32,
        h_seq: &[f32],
        slot_buf: &mut [f32],
        rec_arena: &mut PingPongRecurrentArena<'_>,
        weights: &dyn ModelWeights,
        dense_scratch: &mut DenseScratch,
        mamba_scratch: &mut MambaScratch,
    ) -> Result<(), K3Error> {
        let l_cache = l_cache.max(2);
        let n_op = format!("blk.{layer_idx}.operator_norm.weight");
        let n_attn = format!("blk.{layer_idx}.attn_norm.weight");
        let n_hf_op = format!("model.layers.{layer_idx}.operator_norm.weight");
        let n_hf_in = format!("model.layers.{layer_idx}.input_layernorm.weight");
        let norm_w = cached_required_f32_with(
            cache,
            weights,
            &[&n_op, &n_attn, &n_hf_op, &n_hf_in],
            hidden_dim,
        )?;
        dense_scratch.norm_hidden.resize(seq_len * hidden_dim, 0.0);
        for t in 0..seq_len {
            rmsnorm_standard(
                &mut dense_scratch.norm_hidden[t * hidden_dim..(t + 1) * hidden_dim],
                &h_seq[t * hidden_dim..(t + 1) * hidden_dim],
                &norm_w,
                rms_eps,
            )?;
        }

        let in_g = format!("blk.{layer_idx}.shortconv.in_proj.weight");
        let in_hf = format!("model.layers.{layer_idx}.conv.in_proj.weight");
        mamba_scratch.in_proj.resize(seq_len * 3 * hidden_dim, 0.0);
        mamba_scratch.prequant.reset();
        matmul_linear_batch_strict_with_prequant(
            weights,
            &[&in_g, &in_hf],
            &dense_scratch.norm_hidden[..seq_len * hidden_dim],
            seq_len,
            hidden_dim,
            3 * hidden_dim,
            &mut mamba_scratch.prequant,
            &mut mamba_scratch.in_proj[..seq_len * 3 * hidden_dim],
        )?;

        let cw_g = format!("blk.{layer_idx}.shortconv.conv.weight");
        let cw_alt = format!("blk.{layer_idx}.shortconv_conv.weight");
        let cw_hf = format!("model.layers.{layer_idx}.conv.conv.weight");
        let conv_w = cached_required_f32_with(
            cache,
            weights,
            &[&cw_g, &cw_alt, &cw_hf],
            hidden_dim * l_cache,
        )?;
        let conv_bias_gguf = format!("blk.{layer_idx}.shortconv.conv.bias");
        let conv_bias_hf = format!("model.layers.{layer_idx}.conv.conv.bias");
        let conv_b = cached_optional_f32_with(
            cache,
            weights,
            &[&conv_bias_gguf, &conv_bias_hf],
            hidden_dim,
        )?;

        let conv_elems = hidden_dim * (l_cache - 1);
        rec_arena.read_slot(recurrent_layer_slot, slot_buf);
        let conv_state = &mut slot_buf[..conv_elems];
        mamba_scratch.conv_out.resize(seq_len * hidden_dim, 0.0);
        for t in 0..seq_len {
            let row = &mamba_scratch.in_proj[t * 3 * hidden_dim..(t + 1) * 3 * hidden_dim];
            lfm2_shortconv_step(
                conv_state,
                &row[0..hidden_dim],
                &row[hidden_dim..2 * hidden_dim],
                &row[2 * hidden_dim..3 * hidden_dim],
                &conv_w,
                conv_b.as_deref(),
                &mut mamba_scratch.conv_out[t * hidden_dim..(t + 1) * hidden_dim],
                hidden_dim,
                l_cache,
            )?;
        }

        let out_g = format!("blk.{layer_idx}.shortconv.out_proj.weight");
        let out_hf = format!("model.layers.{layer_idx}.conv.out_proj.weight");
        mamba_scratch.out_proj.resize(seq_len * hidden_dim, 0.0);
        mamba_scratch.prequant.reset();
        matmul_linear_batch_strict_with_prequant(
            weights,
            &[&out_g, &out_hf],
            &mamba_scratch.conv_out[..seq_len * hidden_dim],
            seq_len,
            hidden_dim,
            hidden_dim,
            &mut mamba_scratch.prequant,
            &mut mamba_scratch.out_proj[..seq_len * hidden_dim],
        )?;
        rec_arena.write_staging_slot(recurrent_layer_slot, slot_buf);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches single-layer LFM2 ShortConv update inside hybrid loop"
    )]
    fn run_hybrid_shortconv_layer(
        &self,
        cache: Option<&CachedModelState>,
        layer_idx: usize,
        recurrent_layer_slot: usize,
        hidden: &mut [f32],
        slot_buf: &mut [f32],
        rec_arena: &mut PingPongRecurrentArena<'_>,
        weights: &dyn ModelWeights,
        dense_scratch: &mut DenseScratch,
        mamba_scratch: &mut MambaScratch,
    ) -> Result<(), K3Error> {
        let hidden_dim = hidden.len();
        Self::run_shortconv_branch_step(
            cache,
            layer_idx,
            recurrent_layer_slot,
            self.shortconv_l_cache,
            self.rms_eps,
            hidden,
            slot_buf,
            rec_arena,
            weights,
            dense_scratch,
            mamba_scratch,
        )?;
        for (h, &o) in hidden
            .iter_mut()
            .zip(mamba_scratch.out_proj[..hidden_dim].iter())
        {
            *h += o * self.residual_scale;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches GqaAttention, Mamba2Ssd, or Lfm2ShortConv across disjoint arena planes"
    )]
    fn run_hybrid_layer_step(
        &self,
        cache: Option<&CachedModelState>,
        layer_idx: usize,
        kind: HybridLayerKind,
        step: (usize, usize),
        hidden: &mut [f32],
        attn_spec: DenseAttnLayerSpec,
        kv_region: &mut [f32],
        rec_arena: &mut PingPongRecurrentArena<'_>,
        slot_buf: &mut [f32],
        ssm_geom: (usize, usize, usize, usize, usize, usize),
        num_kv_layers: usize,
        weights: &dyn ModelWeights,
        dense_scratch: &mut DenseScratch,
        mamba_scratch: &mut MambaScratch,
    ) -> Result<(), K3Error> {
        let (pos, seq_len) = step;
        let layer_stride = kv_region.len().checked_div(num_kv_layers).unwrap_or(0);
        match kind {
            HybridLayerKind::GqaAttention { kv_layer_slot } => {
                let layer_kv = if kv_layer_slot < num_kv_layers
                    && layer_stride > 0
                    && (kv_layer_slot + 1) * layer_stride <= kv_region.len()
                {
                    &mut kv_region[kv_layer_slot * layer_stride..(kv_layer_slot + 1) * layer_stride]
                } else {
                    &mut kv_region[..0]
                };
                let flags = Self::attn_layer_flags(cache, weights, layer_idx);
                let mut layer_spec = attn_spec;
                layer_spec.layer_flags = flags;
                run_dense_attention_sublayer_scaled(
                    cache,
                    layer_spec,
                    layer_idx,
                    pos,
                    seq_len,
                    hidden,
                    layer_kv,
                    weights,
                    self.attention_scale,
                    self.residual_scale,
                    dense_scratch,
                )?;
            }
            HybridLayerKind::Mamba2Ssd {
                recurrent_layer_slot,
            } => {
                self.run_hybrid_ssm_layer(
                    cache,
                    layer_idx,
                    recurrent_layer_slot,
                    hidden,
                    slot_buf,
                    rec_arena,
                    ssm_geom,
                    weights,
                    dense_scratch,
                    mamba_scratch,
                )?;
            }
            HybridLayerKind::Lfm2ShortConv {
                recurrent_layer_slot,
            } => {
                self.run_hybrid_shortconv_layer(
                    cache,
                    layer_idx,
                    recurrent_layer_slot,
                    hidden,
                    slot_buf,
                    rec_arena,
                    weights,
                    dense_scratch,
                    mamba_scratch,
                )?;
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "batched hybrid prefill executes batched ShortConv/Mamba2/GQA layers across M tokens"
    )]
    fn run_hybrid_layer_prefill(
        &self,
        cache: Option<&CachedModelState>,
        layer_idx: usize,
        kind: HybridLayerKind,
        start_pos: usize,
        seq_len: usize,
        hidden_dim: usize,
        h_seq: &mut [f32],
        attn_spec: DenseAttnLayerSpec,
        kv_region: &mut [f32],
        rec_arena: &mut PingPongRecurrentArena<'_>,
        slot_buf: &mut [f32],
        ssm_geom: (usize, usize, usize, usize, usize, usize),
        num_kv_layers: usize,
        weights: &dyn ModelWeights,
        dense_scratch: &mut DenseScratch,
        mamba_scratch: &mut MambaScratch,
    ) -> Result<(), K3Error> {
        let layer_stride = kv_region.len().checked_div(num_kv_layers).unwrap_or(0);
        match kind {
            HybridLayerKind::GqaAttention { kv_layer_slot } => {
                let layer_kv = if kv_layer_slot < num_kv_layers
                    && layer_stride > 0
                    && (kv_layer_slot + 1) * layer_stride <= kv_region.len()
                {
                    &mut kv_region[kv_layer_slot * layer_stride..(kv_layer_slot + 1) * layer_stride]
                } else {
                    &mut kv_region[..0]
                };
                let flags = Self::attn_layer_flags(cache, weights, layer_idx);
                let mut layer_spec = attn_spec;
                layer_spec.layer_flags = flags;
                run_dense_attention_prefill_scaled(
                    cache,
                    layer_spec,
                    layer_idx,
                    start_pos,
                    seq_len,
                    hidden_dim,
                    h_seq,
                    layer_kv,
                    weights,
                    self.attention_scale,
                    self.residual_scale,
                    dense_scratch,
                )?;
            }
            HybridLayerKind::Lfm2ShortConv {
                recurrent_layer_slot,
            } => {
                Self::run_shortconv_branch_prefill(
                    cache,
                    layer_idx,
                    recurrent_layer_slot,
                    seq_len,
                    hidden_dim,
                    self.shortconv_l_cache,
                    self.rms_eps,
                    h_seq,
                    slot_buf,
                    rec_arena,
                    weights,
                    dense_scratch,
                    mamba_scratch,
                )?;
                for (h, &o) in h_seq
                    .iter_mut()
                    .zip(mamba_scratch.out_proj[..seq_len * hidden_dim].iter())
                {
                    *h += o * self.residual_scale;
                }
            }
            HybridLayerKind::Mamba2Ssd {
                recurrent_layer_slot,
            } => {
                let (d_inner, d_conv, d_state, ssm_heads, ssm_head_dim, n_groups) = ssm_geom;
                let bc_dim = n_groups * d_state;
                let proj_dim = 2 * d_inner + 2 * bc_dim + ssm_heads;

                let norm_w = read_ssm_input_norm(cache, weights, layer_idx, hidden_dim)?;
                dense_scratch.norm_hidden.resize(seq_len * hidden_dim, 0.0);
                for t in 0..seq_len {
                    rmsnorm_standard(
                        &mut dense_scratch.norm_hidden[t * hidden_dim..(t + 1) * hidden_dim],
                        &h_seq[t * hidden_dim..(t + 1) * hidden_dim],
                        &norm_w,
                        self.rms_eps,
                    )?;
                }

                mamba_scratch.in_proj.resize(seq_len * proj_dim, 0.0);
                let in_g = format!("blk.{layer_idx}.ssm_in.weight");
                let in_b = format!("backbone.layers.{layer_idx}.mixer.in_proj.weight");
                let in_m = format!("model.layers.{layer_idx}.mamba.in_proj.weight");
                mamba_scratch.prequant.reset();
                matmul_linear_batch_strict_with_prequant(
                    weights,
                    &[&in_g, &in_b, &in_m],
                    &dense_scratch.norm_hidden[..seq_len * hidden_dim],
                    seq_len,
                    hidden_dim,
                    proj_dim,
                    &mut mamba_scratch.prequant,
                    &mut mamba_scratch.in_proj[..seq_len * proj_dim],
                )?;

                let params = load_mamba2_layer_params(
                    cache, weights, layer_idx, d_inner, d_conv, d_state, ssm_heads, n_groups,
                )?;
                mamba_scratch.z_seq.resize(seq_len * d_inner, 0.0);
                mamba_scratch
                    .xbc_seq
                    .resize(seq_len * params.conv_channels, 0.0);
                mamba_scratch.dt_seq.resize(seq_len * ssm_heads, 0.0);
                mamba_scratch.x_proj_seq.resize(seq_len * bc_dim, 0.0);
                mamba_scratch.norm_tmp.resize(seq_len * bc_dim, 0.0);

                for t in 0..seq_len {
                    let p = &mamba_scratch.in_proj[t * proj_dim..(t + 1) * proj_dim];
                    mamba_scratch.z_seq[t * d_inner..(t + 1) * d_inner]
                        .copy_from_slice(&p[0..d_inner]);
                    mamba_scratch.xbc_seq[t * params.conv_channels..(t + 1) * params.conv_channels]
                        .copy_from_slice(&p[d_inner..d_inner + params.conv_channels]);
                    let b_off = 2 * d_inner;
                    let c_off = b_off + bc_dim;
                    let dt_off = c_off + bc_dim;
                    if !params.conv_is_xbc {
                        mamba_scratch.x_proj_seq[t * bc_dim..(t + 1) * bc_dim]
                            .copy_from_slice(&p[b_off..c_off]);
                        mamba_scratch.norm_tmp[t * bc_dim..(t + 1) * bc_dim]
                            .copy_from_slice(&p[c_off..dt_off]);
                    }
                    mamba_scratch.dt_seq[t * ssm_heads..(t + 1) * ssm_heads]
                        .copy_from_slice(&p[dt_off..dt_off + ssm_heads]);
                }

                let conv_elems = params.conv_channels * (d_conv - 1);
                rec_arena.read_slot(recurrent_layer_slot, slot_buf);
                let (conv_state, ssm_rest) = slot_buf.split_at_mut(conv_elems);
                let ssm_state = &mut ssm_rest[..d_inner * d_state];

                mamba_scratch
                    .conv_out
                    .resize(seq_len * params.conv_channels, 0.0);
                mamba2_conv1d_silu_chunk_f32(
                    conv_state,
                    &mamba_scratch.xbc_seq[..seq_len * params.conv_channels],
                    &params.conv_weight,
                    params.conv_bias.as_deref(),
                    &mut mamba_scratch.conv_out[..seq_len * params.conv_channels],
                    seq_len,
                    params.conv_channels,
                    d_conv,
                )?;

                if params.conv_is_xbc {
                    mamba_scratch.x_proj_seq.resize(seq_len * bc_dim, 0.0);
                    mamba_scratch.norm_tmp.resize(seq_len * bc_dim, 0.0);
                    mamba_scratch.ssm_y.resize(seq_len * d_inner, 0.0);
                    for t in 0..seq_len {
                        let c_row = &mamba_scratch.conv_out
                            [t * params.conv_channels..(t + 1) * params.conv_channels];
                        mamba_scratch.ssm_y[t * d_inner..(t + 1) * d_inner]
                            .copy_from_slice(&c_row[..d_inner]);
                        mamba_scratch.x_proj_seq[t * bc_dim..(t + 1) * bc_dim]
                            .copy_from_slice(&c_row[d_inner..d_inner + bc_dim]);
                        mamba_scratch.norm_tmp[t * bc_dim..(t + 1) * bc_dim]
                            .copy_from_slice(&c_row[d_inner + bc_dim..d_inner + 2 * bc_dim]);
                    }
                    mamba_scratch.conv_out[..seq_len * d_inner]
                        .copy_from_slice(&mamba_scratch.ssm_y[..seq_len * d_inner]);
                }

                mamba_scratch.ssm_y.resize(seq_len * d_inner, 0.0);
                mamba2_ssd_chunk_scan_f32(
                    ssm_state,
                    &mut mamba_scratch.ssm_y[..seq_len * d_inner],
                    &mamba_scratch.conv_out[..seq_len * d_inner],
                    &mamba_scratch.dt_seq[..seq_len * ssm_heads],
                    params.dt_bias.as_deref(),
                    &params.a_neg,
                    &mamba_scratch.x_proj_seq[..seq_len * bc_dim],
                    &mamba_scratch.norm_tmp[..seq_len * bc_dim],
                    Some(&params.d_skip),
                    Some(&mamba_scratch.z_seq[..seq_len * d_inner]),
                    seq_len,
                    ssm_heads,
                    ssm_head_dim,
                    d_state,
                    n_groups,
                )?;

                if let Some(norm_w) = params.ssm_norm.as_deref() {
                    mamba_scratch
                        .norm_tmp
                        .resize(d_inner / n_groups.max(1), 0.0);
                    for t in 0..seq_len {
                        apply_grouped_ssm_norm(
                            &mut mamba_scratch.ssm_y[t * d_inner..(t + 1) * d_inner],
                            norm_w,
                            n_groups,
                            self.rms_eps,
                            &mut mamba_scratch.norm_tmp,
                        )?;
                    }
                }

                mamba_scratch.out_proj.resize(seq_len * hidden_dim, 0.0);
                let out_g = format!("blk.{layer_idx}.ssm_out.weight");
                let out_b = format!("backbone.layers.{layer_idx}.mixer.out_proj.weight");
                let out_m = format!("model.layers.{layer_idx}.mamba.out_proj.weight");
                mamba_scratch.prequant.reset();
                matmul_linear_batch_strict_with_prequant(
                    weights,
                    &[&out_g, &out_b, &out_m],
                    &mamba_scratch.ssm_y[..seq_len * d_inner],
                    seq_len,
                    d_inner,
                    hidden_dim,
                    &mut mamba_scratch.prequant,
                    &mut mamba_scratch.out_proj[..seq_len * hidden_dim],
                )?;
                rec_arena.write_staging_slot(recurrent_layer_slot, slot_buf);
                for (h, &o) in h_seq
                    .iter_mut()
                    .zip(mamba_scratch.out_proj[..seq_len * hidden_dim].iter())
                {
                    *h += o * self.residual_scale;
                }
            }
        }
        Ok(())
    }

    fn resolve_rec_slot_floats(
        &self,
        schedule: &[HybridLayerKind],
        hidden_dim: usize,
        dims: (usize, usize, usize, usize, usize),
    ) -> usize {
        let (d_inner, d_conv, d_state, n_groups, l_cache) = dims;
        let mut slot_floats = hybrid_recurrent_slot_floats(
            self.architecture_id,
            hidden_dim,
            d_inner,
            d_conv,
            d_state,
            l_cache,
        )
        .unwrap_or(hidden_dim * (l_cache - 1));
        if schedule
            .iter()
            .any(|k| matches!(k, HybridLayerKind::Mamba2Ssd { .. }))
        {
            let conv_ch = d_inner + 2 * n_groups * d_state;
            slot_floats = slot_floats.max(conv_ch * (d_conv - 1) + d_inner * d_state);
        }
        if schedule
            .iter()
            .any(|k| matches!(k, HybridLayerKind::Lfm2ShortConv { .. }))
        {
            slot_floats = slot_floats.max(hidden_dim * (l_cache - 1));
        }
        slot_floats
    }

    fn validate_scales(&self) -> Result<(), K3Error> {
        if !self.embedding_scale.is_finite()
            || !self.residual_scale.is_finite()
            || !self.logit_scale.is_finite()
            || self.attention_scale.is_some_and(|s| !s.is_finite())
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.architecture_id.to_owned(),
                reason: "hybrid recipe multipliers must be finite".to_owned(),
            });
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "single-token hybrid forward executes mixed layers, FFN/MoE, logits, and ping-pong commit"
    )]
    fn execute_hybrid_token<Ffn>(
        &self,
        cache: Option<&CachedModelState>,
        step: (u32, usize, usize, usize),
        logits: &mut [f32],
        kv_cache: &mut [f32],
        weights: &dyn ModelWeights,
        dense_scratch: &mut DenseScratch,
        mamba_scratch: &mut MambaScratch,
        mut run_ffn: Ffn,
    ) -> Result<(), K3Error>
    where
        Ffn: FnMut(usize, &[f32], &dyn ModelWeights, &mut DenseScratch) -> Result<(), K3Error>,
    {
        self.validate_scales()?;
        let (tok, pos, seq_len, n_ctx) = step;
        let schedule = self.effective_schedule(weights);
        let hidden_dim = self.hidden_dim.max(2);
        let head_d_even = even_head_dim(self.head_dim);
        let n_kv = self.n_heads_kv.max(1);
        let num_kv_layers = schedule
            .iter()
            .filter(|k| matches!(k, HybridLayerKind::GqaAttention { .. }))
            .count();
        let num_rec_layers = schedule.len().saturating_sub(num_kv_layers);

        let attn_spec = DenseAttnLayerSpec {
            ffn_dim: self.ffn_dim.max(4),
            n_heads_q: self.n_heads_q.max(1),
            n_heads_kv: n_kv,
            head_dim: head_d_even,
            rms_eps: self.rms_eps,
            rope_theta: self.rope_theta,
            rope_type: self.rope_type,
            use_rope: self.use_rope,
            layer_flags: CachedLayerFlags::default(),
            sliding_window: None,
        };

        let d_inner = if self.d_inner == 0 {
            hidden_dim
        } else {
            self.d_inner
        }
        .max(1);
        let d_conv = self.d_conv.max(2);
        let d_state = self.d_state.max(1);
        let l_cache = self.shortconv_l_cache.max(2);
        let req_ssm_heads = self.resolve_ssm_heads(cache, &schedule, weights);
        let (ssm_heads, ssm_head_dim, n_groups) =
            resolve_divisible_ssm_geometry(d_inner, req_ssm_heads, self.n_groups);

        let rec_slot_floats = self.resolve_rec_slot_floats(
            &schedule,
            hidden_dim,
            (d_inner, d_conv, d_state, n_groups, l_cache),
        );
        let rec_needed = if num_rec_layers > 0 {
            RECURRENT_HEADER_FLOATS.saturating_add(2 * num_rec_layers * rec_slot_floats)
        } else {
            0
        };

        dense_scratch.hidden.resize(hidden_dim, 0.0);
        let mut hidden = std::mem::take(&mut dense_scratch.hidden);
        if let Err(err) = embed_token_into(tok, hidden_dim, weights, &mut hidden) {
            dense_scratch.hidden = hidden;
            return Err(err);
        }
        if (self.embedding_scale - 1.0).abs() > f32::EPSILON {
            for h in &mut hidden {
                *h *= self.embedding_scale;
            }
        }

        let kv_dim = n_kv * head_d_even;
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
        mamba_scratch.slot_buf.resize(rec_slot_floats, 0.0);
        let residual_scale = self.residual_scale;
        let ssm_geom = (d_inner, d_conv, d_state, ssm_heads, ssm_head_dim, n_groups);

        for (layer_idx, &kind) in schedule.iter().enumerate() {
            let mut slot_buf = std::mem::take(&mut mamba_scratch.slot_buf);
            let res = self.run_hybrid_layer_step(
                cache,
                layer_idx,
                kind,
                (pos, seq_len),
                &mut hidden,
                attn_spec,
                kv_region,
                &mut rec_arena,
                &mut slot_buf,
                ssm_geom,
                num_kv_layers,
                weights,
                dense_scratch,
                mamba_scratch,
            );
            mamba_scratch.slot_buf = slot_buf;
            res?;

            let ffn_norm_w = cached_ffn_norm_with(cache, layer_idx, || {
                cached_required_f32_with(
                    cache,
                    weights,
                    &[
                        &format!("blk.{layer_idx}.ffn_norm.weight"),
                        &format!("blk.{layer_idx}.pre_ff_layernorm.weight"),
                        &format!("model.layers.{layer_idx}.post_attention_layernorm.weight"),
                        &format!("model.layers.{layer_idx}.pre_ff_layernorm.weight"),
                    ],
                    hidden_dim,
                )
            })?;
            dense_scratch.norm_ffn_in.resize(hidden_dim, 0.0);
            rmsnorm_standard(
                &mut dense_scratch.norm_ffn_in,
                &hidden,
                &ffn_norm_w,
                self.rms_eps,
            )?;
            let norm_ffn_in = std::mem::take(&mut dense_scratch.norm_ffn_in);
            let ffn_res = run_ffn(layer_idx, &norm_ffn_in, weights, dense_scratch);
            dense_scratch.norm_ffn_in = norm_ffn_in;
            if let Err(err) = ffn_res {
                dense_scratch.hidden = hidden;
                return Err(err);
            }
            for (h, &f) in hidden
                .iter_mut()
                .zip(dense_scratch.ffn_out[..hidden_dim].iter())
            {
                *h += f * residual_scale;
            }
        }

        if logits.is_empty() {
            dense_scratch.hidden = hidden;
        } else {
            dense_scratch.norm_hidden.resize(hidden_dim, 0.0);
            let logit_res = finalize_scaled_logits_with_prequant(
                cache,
                &hidden,
                self.rms_eps,
                self.logit_scale,
                false,
                logits,
                weights,
                &mut dense_scratch.norm_hidden[..hidden_dim],
                &mut dense_scratch.prequant,
            );
            dense_scratch.hidden = hidden;
            logit_res?;
        }

        let step_num = u32::try_from(pos + 1).unwrap_or(u32::MAX);
        rec_arena.commit(step_num);
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "batched hybrid prefill dispatches single-token fast path and batched ShortConv/GQA/FFN/MoE layer pipeline"
    )]
    fn execute_hybrid_prefill<Ffn>(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
        mut run_ffn_batch: Ffn,
    ) -> Result<(), K3Error>
    where
        Ffn: FnMut(
            Option<&CachedModelState>,
            usize,
            usize,
            &[f32],
            &dyn ModelWeights,
            &mut DenseScratch,
        ) -> Result<(), K3Error>,
    {
        self.validate_scales()?;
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
            self.execute_hybrid_token(
                cache,
                (prompt[0], start_pos, end_pos, n_ctx),
                step_logits,
                kv_cache,
                weights,
                &mut dense_scratch,
                &mut mamba_scratch,
                |layer, norm_in, w, ds| run_ffn_batch(cache, layer, 1, norm_in, w, ds),
            )?;
            let _ = ctx.advance_position(1)?;
            return Ok(());
        }

        let schedule = self.effective_schedule(weights);
        let hidden_dim = self.hidden_dim.max(2);
        let head_d_even = even_head_dim(self.head_dim);
        let n_kv = self.n_heads_kv.max(1);
        let num_kv_layers = schedule
            .iter()
            .filter(|k| matches!(k, HybridLayerKind::GqaAttention { .. }))
            .count();
        let num_rec_layers = schedule.len().saturating_sub(num_kv_layers);

        let attn_spec = DenseAttnLayerSpec {
            ffn_dim: self.ffn_dim.max(4),
            n_heads_q: self.n_heads_q.max(1),
            n_heads_kv: n_kv,
            head_dim: head_d_even,
            rms_eps: self.rms_eps,
            rope_theta: self.rope_theta,
            rope_type: self.rope_type,
            use_rope: self.use_rope,
            layer_flags: CachedLayerFlags::default(),
            sliding_window: None,
        };

        let d_inner = if self.d_inner == 0 {
            hidden_dim
        } else {
            self.d_inner
        }
        .max(1);
        let d_conv = self.d_conv.max(2);
        let d_state = self.d_state.max(1);
        let l_cache = self.shortconv_l_cache.max(2);
        let req_ssm_heads = self.resolve_ssm_heads(cache, &schedule, weights);
        let (ssm_heads, ssm_head_dim, n_groups) =
            resolve_divisible_ssm_geometry(d_inner, req_ssm_heads, self.n_groups);

        let rec_slot_floats = self.resolve_rec_slot_floats(
            &schedule,
            hidden_dim,
            (d_inner, d_conv, d_state, n_groups, l_cache),
        );
        let rec_needed = if num_rec_layers > 0 {
            RECURRENT_HEADER_FLOATS.saturating_add(2 * num_rec_layers * rec_slot_floats)
        } else {
            0
        };

        let mut h_seq = vec![0.0_f32; seq_len * hidden_dim];
        for (t, &tok) in prompt.iter().enumerate() {
            embed_token_into(
                tok,
                hidden_dim,
                weights,
                &mut h_seq[t * hidden_dim..(t + 1) * hidden_dim],
            )?;
        }
        if (self.embedding_scale - 1.0).abs() > f32::EPSILON {
            for h in &mut h_seq {
                *h *= self.embedding_scale;
            }
        }

        let compute_logits = ctx.compute_logits();
        let (final_logits, kv_slice, _) = ctx.buffers_and_scratch_mut();
        let logits_len = final_logits.len();
        let kv_dim = n_kv * head_d_even;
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
        mamba_scratch.slot_buf.resize(rec_slot_floats, 0.0);
        let residual_scale = self.residual_scale;
        let ssm_geom = (d_inner, d_conv, d_state, ssm_heads, ssm_head_dim, n_groups);

        for (layer_idx, &kind) in schedule.iter().enumerate() {
            let mut slot_buf = std::mem::take(&mut mamba_scratch.slot_buf);
            let res = self.run_hybrid_layer_prefill(
                cache,
                layer_idx,
                kind,
                start_pos,
                seq_len,
                hidden_dim,
                &mut h_seq,
                attn_spec,
                kv_region,
                &mut rec_arena,
                &mut slot_buf,
                ssm_geom,
                num_kv_layers,
                weights,
                &mut dense_scratch,
                &mut mamba_scratch,
            );
            mamba_scratch.slot_buf = slot_buf;
            res?;

            let ffn_norm_w = cached_required_f32_with(
                cache,
                weights,
                &[
                    &format!("blk.{layer_idx}.ffn_norm.weight"),
                    &format!("blk.{layer_idx}.pre_ff_layernorm.weight"),
                    &format!("model.layers.{layer_idx}.post_attention_layernorm.weight"),
                    &format!("model.layers.{layer_idx}.pre_ff_layernorm.weight"),
                ],
                hidden_dim,
            )?;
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
            let ffn_res = run_ffn_batch(
                cache,
                layer_idx,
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
                *h += f * residual_scale;
            }
        }

        if compute_logits && logits_len > 0 {
            dense_scratch.norm_hidden.resize(hidden_dim, 0.0);
            let last_hidden = &h_seq[(seq_len - 1) * hidden_dim..];
            finalize_scaled_logits_with_prequant(
                cache,
                last_hidden,
                self.rms_eps,
                self.logit_scale,
                false,
                final_logits,
                weights,
                &mut dense_scratch.norm_hidden[..hidden_dim],
                &mut dense_scratch.prequant,
            )?;
        }

        let step_num = u32::try_from(end_pos).unwrap_or(u32::MAX);
        rec_arena.commit(step_num);
        let _ = ctx.advance_position(seq_len)?;
        Ok(())
    }
}

/// Partitions a flat hybrid workspace slice into step-invariant paged-KV and ping-pong
/// recurrent sub-slices whose boundary matches single-slot arena allocation.
pub(crate) fn partition_hybrid_arena(
    total_floats: usize,
    num_kv_layers: usize,
    num_rec_layers: usize,
    kv_dim: usize,
    n_ctx: usize,
    rec_needed: usize,
) -> (usize, usize) {
    if num_kv_layers == 0 {
        return (0, rec_needed.min(total_floats));
    }
    if num_rec_layers == 0 {
        return (total_floats, total_floats);
    }
    let kv_tokens_padded = n_ctx.max(1).div_ceil(KV_BLOCK_SIZE) * KV_BLOCK_SIZE;
    let arena_kv_floats = num_kv_layers
        .saturating_mul(2)
        .saturating_mul(kv_dim)
        .saturating_mul(kv_tokens_padded);
    if arena_kv_floats > 0 && total_floats >= arena_kv_floats.saturating_add(rec_needed) {
        return (arena_kv_floats, arena_kv_floats + rec_needed);
    }
    if total_floats > rec_needed && kv_dim > 0 {
        let kv_avail = total_floats - rec_needed;
        let kv_slot_unit = num_kv_layers.saturating_mul(2).saturating_mul(kv_dim);
        let per_layer_kv = if kv_slot_unit > 0 && kv_avail >= kv_slot_unit {
            (kv_avail / kv_slot_unit) * 2 * kv_dim
        } else {
            kv_avail / num_kv_layers
        };
        let kv_region_len = per_layer_kv * num_kv_layers;
        return (
            kv_region_len,
            (kv_region_len + rec_needed).min(total_floats),
        );
    }
    (0, total_floats)
}

std::thread_local! {
    static HYBRID_DECODE_SCRATCH: std::cell::RefCell<Option<(DenseScratch, MambaScratch)>> =
        const { std::cell::RefCell::new(None) };
}

impl ArchRecipe for HybridSsmTransformerRecipe {
    fn architecture_id(&self) -> &'static str {
        self.architecture_id
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        is_supported_quant(quant)
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let hidden_dim = self.hidden_dim.max(2);
        let ffn_dim = self.ffn_dim.max(4);
        self.execute_hybrid_prefill(ctx, weights, |_cache, layer, seq_len, norm_in, w, ds| {
            if seq_len == 1 {
                run_dense_swiglu_ffn_into(layer, hidden_dim, ffn_dim, norm_in, w, ds)
            } else {
                run_dense_swiglu_ffn_prefill(layer, seq_len, hidden_dim, ffn_dim, norm_in, w, ds)
            }
        })
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let hidden_dim = self.hidden_dim.max(2);
        let ffn_dim = self.ffn_dim.max(4);
        let n_ctx = ctx.n_ctx();
        let cache_arc = model_cache_for(weights);
        let cache = cache_arc.as_deref();
        with_tls_scratch(&HYBRID_DECODE_SCRATCH, |(dense_scratch, mamba_scratch)| {
            run_decode_with(ctx, self.architecture_id, |tok, pos, kv, logits| {
                self.execute_hybrid_token(
                    cache,
                    (tok, pos, pos + 1, n_ctx),
                    logits,
                    kv,
                    weights,
                    dense_scratch,
                    mamba_scratch,
                    |layer, norm_in, w, ds| {
                        let cache_arc = model_cache_for(w);
                        run_dense_swiglu_ffn_cached(
                            cache_arc.as_deref(),
                            layer,
                            hidden_dim,
                            ffn_dim,
                            norm_in,
                            w,
                            ds,
                        )
                    },
                )
            })
        })
    }
}

/// Execution recipe for `LiquidAI` `LFM2.5-MoE` (`lfm2moe`) combining gated causal
/// short-convolution + GQA hybrid layers with sparse top-`k` `MoE` FFN blocks.
#[derive(Debug, Clone)]
pub struct Lfm2MoeRecipe {
    /// Underlying hybrid `ShortConv` + GQA backbone configuration.
    pub base: HybridSsmTransformerRecipe,
    /// Number of routed sparse experts per `MoE` layer.
    pub num_experts: usize,
    /// Number of active experts selected per token (`top_k`).
    pub num_experts_per_tok: usize,
    /// Per-expert feed-forward intermediate dimension.
    pub expert_ffn_dim: usize,
    /// Number of leading dense `SwiGLU` layers before sparse `MoE` layers begin.
    pub num_dense_layers: usize,
}

impl Default for Lfm2MoeRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl Lfm2MoeRecipe {
    /// Creates an `LFM2.5-MoE` recipe targeting `"lfm2moe"`.
    #[must_use]
    pub fn new() -> Self {
        let mut base = HybridSsmTransformerRecipe::new_lfm2();
        base.architecture_id = "lfm2moe";
        Self {
            base,
            num_experts: 32,
            num_experts_per_tok: 4,
            expert_ffn_dim: 1792,
            num_dense_layers: 2,
        }
    }

    /// Hydrates an `LFM2.5-MoE` recipe from [`ModelMetadata`], preferring tensor-derived dense
    /// FFN dimensions over raw metadata when dense leading layers are present.
    #[must_use]
    pub fn from_metadata(metadata: &ModelMetadata) -> Self {
        let mut recipe = Self::new();
        recipe.base = HybridSsmTransformerRecipe::from_metadata(metadata);
        if let Some(ec) = metadata.expert_count() {
            recipe.num_experts = ec;
        }
        if let Some(euc) = metadata.expert_used_count() {
            recipe.num_experts_per_tok = euc;
        }
        if let Some(eff) = metadata.expert_feed_forward_length() {
            recipe.expert_ffn_dim = eff;
        }
        recipe
    }

    /// Hydrates an `LFM2.5-MoE` recipe directly from a parsed [`GgufFile`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if base hydration fails.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::from_metadata(gguf.metadata());
        recipe.base = HybridSsmTransformerRecipe::from_gguf(gguf)?;
        Ok(recipe)
    }

    fn execute_layer_ffn_batch(
        &self,
        cache: Option<&CachedModelState>,
        layer: usize,
        seq_len: usize,
        norm_in: &[f32],
        weights: &dyn ModelWeights,
        dense_scratch: &mut DenseScratch,
    ) -> Result<(), K3Error> {
        let hidden_dim = self.base.hidden_dim.max(2);
        let dense_dim = self.base.ffn_dim.max(4);
        let is_moe = layer >= self.num_dense_layers || router_present(weights, layer);
        if !is_moe {
            if seq_len == 1 {
                return run_dense_swiglu_ffn_into(
                    layer,
                    hidden_dim,
                    dense_dim,
                    norm_in,
                    weights,
                    dense_scratch,
                );
            }
            return run_dense_swiglu_ffn_prefill(
                layer,
                seq_len,
                hidden_dim,
                dense_dim,
                norm_in,
                weights,
                dense_scratch,
            );
        }
        let mut ffn_out = std::mem::take(&mut dense_scratch.ffn_out);
        ffn_out.resize(seq_len * hidden_dim, 0.0);
        let res = dispatch_moe_ffn_batch(
            cache,
            &mut ffn_out[..seq_len * hidden_dim],
            norm_in,
            seq_len,
            hidden_dim,
            layer,
            self.num_experts,
            self.num_experts_per_tok,
            self.expert_ffn_dim,
            weights,
            dense_scratch,
        );
        dense_scratch.ffn_out = ffn_out;
        res
    }
}

impl ArchRecipe for Lfm2MoeRecipe {
    fn architecture_id(&self) -> &'static str {
        "lfm2moe"
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        is_supported_quant(quant)
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.base
            .execute_hybrid_prefill(ctx, weights, |cache, layer, seq_len, norm_in, w, ds| {
                self.execute_layer_ffn_batch(cache, layer, seq_len, norm_in, w, ds)
            })
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let n_ctx = ctx.n_ctx();
        let cache_arc = model_cache_for(weights);
        let cache = cache_arc.as_deref();
        with_tls_scratch(&HYBRID_DECODE_SCRATCH, |(dense_scratch, mamba_scratch)| {
            run_decode_with(ctx, "lfm2moe", |tok, pos, kv, logits| {
                self.base.execute_hybrid_token(
                    cache,
                    (tok, pos, pos + 1, n_ctx),
                    logits,
                    kv,
                    weights,
                    dense_scratch,
                    mamba_scratch,
                    |layer, norm_in, w, ds| {
                        self.execute_layer_ffn_batch(cache, layer, 1, norm_in, w, ds)
                    },
                )
            })
        })
    }
}
