//! `LiquidAI` `LFM3` (`"lfm3"`) hybrid `ShortConv` + gated SWA/full-attention recipe with
//! optional sandwich post-norms (`post_attention_norm`, `post_ffw_norm`), `Q/K` `RMSNorm`,
//! dense `SwiGLU`, and sparse `MoE` (`exp_probs_b`) FFN blocks.

use jero_core::{
    ArchRecipe, ExecutionContext, GgufArray, GgufFile, K3Error, ModelMetadata, ModelWeights,
    QuantType,
};
use jero_kernels_rvv::{RopeType, precompute_rope_inv_freq};

use crate::arena::{PingPongRecurrentArena, RECURRENT_HEADER_FLOATS};
use crate::cache::{
    CachedLayerFlags, CachedModelState, cached_layer_flags_with, cached_optional_f32_with,
    cached_required_f32_with, model_cache_for,
};
use crate::dense::{
    DenseAttnLayerSpec, DenseScratch, dispatch_moe_ffn_strict, even_head_dim,
    finalize_scaled_logits_with_prequant, rmsnorm_standard, router_present, run_decode_with,
    run_dense_attention_branch_prefill, run_dense_attention_branch_sublayer,
    run_dense_swiglu_ffn_into, run_dense_swiglu_ffn_prefill,
};
use crate::hybrid::{HybridSsmTransformerRecipe, partition_hybrid_arena};
use crate::mamba2::MambaScratch;
use crate::schedule::{
    HybridLayerKind, resolve_hybrid_layer_schedule_for_metadata,
    resolve_hybrid_layer_schedule_with_metadata,
};
use crate::weights::{
    embed_token_into, has_any_tensor, infer_dense_ffn_dim_from_descriptors,
    infer_dense_ffn_dim_from_weights, is_supported_quant,
};

/// Execution recipe for `LiquidAI` `LFM3` (`"lfm3"`).
///
/// Combines gated causal `ShortConv` layers (`head_count_kv[i] == 0` or `blk.{l}.shortconv.*`
/// tensors present) with `GQA` attention layers featuring `Q/K` `RMSNorm`, optional sliding-window
/// attention (`sliding_window_pattern`, `rope_theta_swa`), optional per-head sigmoid attention
/// output gating (`attn_gate`), optional sandwich post-norms (`post_attention_norm`,
/// `post_ffw_norm`), and dense `SwiGLU` or sparse `MoE` (`exp_probs_b`) FFN blocks.
#[derive(Debug, Clone)]
pub struct Lfm3Recipe {
    /// Underlying hybrid `ShortConv` + `GQA` configuration (`architecture_id == "lfm3"`).
    pub base: HybridSsmTransformerRecipe,
    /// Per-layer sliding-window flags (`true` = SWA, `false` = full causal attention).
    pub swa_layers: Vec<bool>,
    /// Sliding-window attention span in tokens (`lfm3.attention.sliding_window`).
    pub sliding_window: usize,
    /// Optional `RoPE` base frequency override for SWA layers (`lfm3.rope.freq_base_swa`).
    pub rope_theta_swa: Option<f32>,
    /// Number of routed sparse experts per `MoE` layer (`0` for dense `LFM3` models).
    pub num_experts: usize,
    /// Number of active experts selected per token (`top_k`).
    pub num_experts_per_tok: usize,
    /// Per-expert feed-forward intermediate dimension.
    pub expert_ffn_dim: usize,
    /// Number of leading dense `SwiGLU` layers before `MoE` routing when `num_experts > 0`.
    pub num_dense_layers: usize,
}

impl Default for Lfm3Recipe {
    fn default() -> Self {
        Self::new()
    }
}

impl Lfm3Recipe {
    /// Creates an `LFM3` recipe targeting `"lfm3"` with 1.7B-class defaults.
    #[must_use]
    pub fn new() -> Self {
        let mut base = HybridSsmTransformerRecipe::new_lfm2();
        base.architecture_id = "lfm3";
        base.rope_type = RopeType::NeoX;
        base.use_rope = true;
        let swa_layers = vec![false; base.layer_schedule.len()];
        Self {
            base,
            swa_layers,
            sliding_window: 0,
            rope_theta_swa: None,
            num_experts: 0,
            num_experts_per_tok: 4,
            expert_ffn_dim: 0,
            num_dense_layers: 0,
        }
    }

    /// Constructs an `LFM3` recipe with an explicit [`HybridLayerKind`] schedule.
    #[must_use]
    pub fn from_schedule(layer_schedule: Vec<HybridLayerKind>) -> Self {
        let mut recipe = Self::new();
        recipe.swa_layers = vec![false; layer_schedule.len()];
        recipe.base.layer_schedule = layer_schedule;
        recipe
    }

    /// Hydrates an `LFM3` recipe from [`ModelMetadata`], preferring `blk.{l}.ffn_gate.weight`
    /// shapes over raw `lfm3.feed_forward_length` metadata and routing `head_count_kv[i] == 0`
    /// or `blk.{l}.shortconv.*` layers to `ShortConv`.
    #[must_use]
    pub fn from_metadata(metadata: &ModelMetadata) -> Self {
        let mut recipe = Self::new();
        let num_layers = if metadata.layer_count() > 0 {
            metadata.layer_count()
        } else {
            recipe.base.layer_schedule.len().max(1)
        };
        recipe.base.layer_schedule =
            resolve_hybrid_layer_schedule_for_metadata("lfm3", num_layers, Some(metadata));
        recipe.swa_layers = vec![false; recipe.base.layer_schedule.len()];
        if metadata.embedding_dim() > 0 {
            recipe.base.hidden_dim = metadata.embedding_dim();
        }
        if let Some(tensor_ffn) = infer_dense_ffn_dim_from_descriptors(
            metadata.tensors(),
            recipe.base.hidden_dim,
            num_layers,
        ) {
            recipe.base.ffn_dim = tensor_ffn;
        } else if let Some(ffn) = metadata.feed_forward_length().filter(|&v| v > 0) {
            recipe.base.ffn_dim = ffn;
        }
        if metadata.head_count() > 0 {
            recipe.base.n_heads_q = metadata.head_count();
        }
        if metadata.head_count_kv() > 0 {
            recipe.base.n_heads_kv = metadata.head_count_kv();
        } else if let Some(&first_kv) = metadata.head_count_kv_per_layer().iter().find(|&&v| v > 0)
        {
            recipe.base.n_heads_kv = first_kv;
        }
        recipe.base.n_heads_kv = recipe.base.n_heads_kv.min(recipe.base.n_heads_q).max(1);
        if let Some(kl) = metadata.key_length().filter(|&v| v > 0) {
            recipe.base.head_dim = kl;
        } else if recipe.base.n_heads_q > 0 && recipe.base.hidden_dim >= recipe.base.n_heads_q {
            recipe.base.head_dim = (recipe.base.hidden_dim / recipe.base.n_heads_q).max(1);
        }
        if let Some(l_cache) = metadata.shortconv_l_cache() {
            recipe.base.shortconv_l_cache = l_cache;
        }
        if let Some(vocab) = metadata.vocab_size() {
            recipe.base.vocab_size = vocab;
        }
        if let Some(eps) = metadata.rms_norm_eps() {
            recipe.base.rms_eps = eps;
        }
        if let Some(theta) = metadata.rope_freq_base() {
            recipe.base.rope_theta = theta;
        }
        if let Some(swa) = metadata.sliding_window() {
            recipe.sliding_window = swa;
        }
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

    /// Hydrates an `LFM3` recipe from a parsed [`GgufFile`], resolving `sliding_window_pattern`,
    /// `rope.freq_base_swa`, `leading_dense_block_count`, per-layer `head_count_kv`, and tensor
    /// shapes.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if `gguf` is not an `"lfm3"` checkpoint or lacks a
    /// positive `embedding_length`.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let arch = gguf.architecture();
        if arch != "lfm3" {
            return Err(K3Error::CapabilityMismatch {
                architecture: "lfm3".to_owned(),
                reason: format!("expected 'lfm3' architecture in GGUF, found '{arch}'"),
            });
        }
        let meta = gguf.metadata();
        let mut recipe = Self::from_metadata(meta);
        let num_layers = meta
            .layer_count()
            .max(recipe.base.layer_schedule.len())
            .max(1);
        recipe.base.layer_schedule =
            resolve_hybrid_layer_schedule_with_metadata("lfm3", num_layers, Some(meta), gguf);
        if let Some(tensor_ffn) =
            infer_dense_ffn_dim_from_weights(gguf, recipe.base.hidden_dim, num_layers)
        {
            recipe.base.ffn_dim = tensor_ffn;
        }
        if recipe.base.hidden_dim == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "lfm3".to_owned(),
                reason: "lfm3 GGUF missing positive embedding_length".to_owned(),
            });
        }
        if let Some(swa_theta) = gguf
            .metadata_value("lfm3.rope.freq_base_swa")
            .and_then(jero_core::GgufValue::as_f32)
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            recipe.rope_theta_swa = Some(swa_theta);
        }
        if let Some(dense_lead) = gguf
            .metadata_value("lfm3.leading_dense_block_count")
            .and_then(jero_core::GgufValue::as_usize)
        {
            recipe.num_dense_layers = dense_lead;
        }
        recipe.swa_layers = parse_swa_pattern_from_gguf(gguf, num_layers);
        Ok(recipe)
    }

    fn effective_schedule(&self, weights: &dyn ModelWeights) -> Vec<HybridLayerKind> {
        if weights.tensor_count() > 0 {
            let num_layers = self.base.layer_schedule.len().max(1);
            let mut schedule = Vec::with_capacity(num_layers);
            let mut next_kv = 0_usize;
            let mut next_rec = 0_usize;
            for layer in 0..num_layers {
                let has_shortconv = has_any_tensor(
                    weights,
                    &[
                        &format!("blk.{layer}.shortconv.conv.weight"),
                        &format!("blk.{layer}.shortconv.in_proj.weight"),
                        &format!("blk.{layer}.shortconv.out_proj.weight"),
                        &format!("model.layers.{layer}.conv.conv.weight"),
                        &format!("model.layers.{layer}.conv.in_proj.weight"),
                    ],
                );
                let has_attn = has_any_tensor(
                    weights,
                    &[
                        &format!("blk.{layer}.attn_q.weight"),
                        &format!("blk.{layer}.attn_k.weight"),
                        &format!("model.layers.{layer}.self_attn.q_proj.weight"),
                    ],
                );
                let is_rec = if has_shortconv {
                    true
                } else if has_attn {
                    false
                } else {
                    matches!(
                        self.base.layer_schedule.get(layer),
                        Some(HybridLayerKind::Lfm2ShortConv { .. })
                    )
                };
                if is_rec {
                    schedule.push(HybridLayerKind::Lfm2ShortConv {
                        recurrent_layer_slot: next_rec,
                    });
                    next_rec += 1;
                } else {
                    schedule.push(HybridLayerKind::GqaAttention {
                        kv_layer_slot: next_kv,
                    });
                    next_kv += 1;
                }
            }
            return schedule;
        }
        if self.base.layer_schedule.is_empty() {
            vec![HybridLayerKind::GqaAttention { kv_layer_slot: 0 }]
        } else {
            self.base.layer_schedule.clone()
        }
    }

    fn layer_flags(
        cache: Option<&CachedModelState>,
        weights: &dyn ModelWeights,
        layer_idx: usize,
    ) -> CachedLayerFlags {
        cached_layer_flags_with(cache, layer_idx, || {
            CachedLayerFlags::default()
                .with_qk_norm(has_any_tensor(
                    weights,
                    &[
                        &format!("blk.{layer_idx}.attn_q_norm.weight"),
                        &format!("blk.{layer_idx}.attn_k_norm.weight"),
                        &format!("model.layers.{layer_idx}.self_attn.q_layernorm.weight"),
                        &format!("model.layers.{layer_idx}.self_attn.k_layernorm.weight"),
                    ],
                ))
                .with_qkv_bias(has_any_tensor(
                    weights,
                    &[
                        &format!("blk.{layer_idx}.attn_q.bias"),
                        &format!("blk.{layer_idx}.attn_k.bias"),
                        &format!("blk.{layer_idx}.attn_v.bias"),
                        &format!("model.layers.{layer_idx}.self_attn.q_proj.bias"),
                        &format!("model.layers.{layer_idx}.self_attn.k_proj.bias"),
                        &format!("model.layers.{layer_idx}.self_attn.v_proj.bias"),
                    ],
                ))
                .with_attn_gate(has_any_tensor(
                    weights,
                    &[
                        &format!("blk.{layer_idx}.attn_gate.weight"),
                        &format!("model.layers.{layer_idx}.self_attn.gate_proj.weight"),
                        &format!("model.layers.{layer_idx}.self_attn.g_proj.weight"),
                    ],
                ))
                .with_post_attn_norm(has_any_tensor(
                    weights,
                    &[
                        &format!("blk.{layer_idx}.post_attention_norm.weight"),
                        &format!("model.layers.{layer_idx}.post_operator_norm.weight"),
                        &format!("model.layers.{layer_idx}.post_attention_norm.weight"),
                    ],
                ))
                .with_post_ffn_norm(has_any_tensor(
                    weights,
                    &[
                        &format!("blk.{layer_idx}.post_ffw_norm.weight"),
                        &format!("blk.{layer_idx}.post_ffn_norm.weight"),
                        &format!("model.layers.{layer_idx}.post_ffn_norm.weight"),
                        &format!("model.layers.{layer_idx}.post_feedforward_layernorm.weight"),
                    ],
                ))
        })
    }

    fn resolve_layer_rope_inv_freq(
        cache: Option<&CachedModelState>,
        weights: &dyn ModelWeights,
        layer_idx: usize,
        head_dim: usize,
        theta: f32,
        seq_len: usize,
    ) -> Result<Option<Vec<f32>>, K3Error> {
        let half = head_dim / 2;
        if half == 0 {
            return Ok(None);
        }
        let rf_layer = format!("blk.{layer_idx}.rope_freqs.weight");
        let Some(factors) =
            cached_optional_f32_with(cache, weights, &[&rf_layer, "rope_freqs.weight"], half)?
        else {
            return Ok(None);
        };
        let mut inv_freq = precompute_rope_inv_freq(head_dim, theta, None, seq_len.max(1))?;
        for (idx, (slot, &factor)) in inv_freq.iter_mut().zip(factors.iter()).enumerate() {
            if !factor.is_finite() || factor <= 0.0 {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "lfm3".to_owned(),
                    reason: format!("rope_freqs factor at index {idx} must be finite and > 0"),
                });
            }
            *slot /= factor;
        }
        Ok(Some(inv_freq))
    }

    fn apply_optional_post_norm(
        &self,
        cache: Option<&CachedModelState>,
        weights: &dyn ModelWeights,
        candidates: &[&str],
        seq_len: usize,
        branch_out: &mut [f32],
        tmp: &mut Vec<f32>,
    ) -> Result<(), K3Error> {
        let hidden_dim = self.base.hidden_dim.max(2);
        let norm_w = cached_required_f32_with(cache, weights, candidates, hidden_dim)?;
        tmp.resize(hidden_dim, 0.0);
        for t in 0..seq_len {
            let row = &mut branch_out[t * hidden_dim..(t + 1) * hidden_dim];
            rmsnorm_standard(&mut tmp[..hidden_dim], row, &norm_w, self.base.rms_eps)?;
            row.copy_from_slice(&tmp[..hidden_dim]);
        }
        Ok(())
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
        let has_dense = has_any_tensor(
            weights,
            &[
                &format!("blk.{layer}.ffn_up.weight"),
                &format!("model.layers.{layer}.mlp.up_proj.weight"),
            ],
        );
        let is_moe = router_present(weights, layer)
            || (self.num_experts > 0 && layer >= self.num_dense_layers && !has_dense);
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
        let n_exp = self.num_experts.max(1);
        let top_k = self.num_experts_per_tok.max(1);
        let exp_ffn = self.expert_ffn_dim.max(4);
        dense_scratch.ffn_out.resize(seq_len * hidden_dim, 0.0);
        let mut out_tok = vec![0.0_f32; hidden_dim];
        for t in 0..seq_len {
            let _ = dispatch_moe_ffn_strict(
                cache,
                &mut out_tok,
                &norm_in[t * hidden_dim..(t + 1) * hidden_dim],
                layer,
                n_exp,
                top_k,
                exp_ffn,
                weights,
                dense_scratch,
            )?;
            dense_scratch.ffn_out[t * hidden_dim..(t + 1) * hidden_dim].copy_from_slice(&out_tok);
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "single-token LFM3 forward executes ShortConv/GQA+SWA+gate, post-norms, FFN/MoE, and ping-pong commit"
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
        let (tok, pos, seq_len, n_ctx) = step;
        let schedule = self.effective_schedule(weights);
        let hidden_dim = self.base.hidden_dim.max(2);
        let head_d_even = even_head_dim(self.base.head_dim);
        let n_kv = self.base.n_heads_kv.max(1);
        let num_kv_layers = schedule
            .iter()
            .filter(|k| matches!(k, HybridLayerKind::GqaAttention { .. }))
            .count();
        let num_rec_layers = schedule.len().saturating_sub(num_kv_layers);
        let l_cache = self.base.shortconv_l_cache.max(2);
        let rec_slot_floats = hidden_dim * (l_cache - 1);
        let rec_needed = if num_rec_layers > 0 {
            RECURRENT_HEADER_FLOATS.saturating_add(2 * num_rec_layers * rec_slot_floats)
        } else {
            0
        };

        let mut hidden = vec![0.0_f32; hidden_dim];
        embed_token_into(tok, hidden_dim, weights, &mut hidden)?;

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
        mamba_scratch.slot_buf.resize(rec_slot_floats, 0.0);
        let layer_stride = kv_region.len().checked_div(num_kv_layers).unwrap_or(0);
        let mut post_norm_tmp = Vec::new();

        for (layer_idx, &kind) in schedule.iter().enumerate() {
            let flags = Self::layer_flags(cache, weights, layer_idx);
            match kind {
                HybridLayerKind::GqaAttention { kv_layer_slot } => {
                    let is_swa = self.swa_layers.get(layer_idx).copied().unwrap_or(false);
                    let theta = if is_swa {
                        self.rope_theta_swa.unwrap_or(self.base.rope_theta)
                    } else {
                        self.base.rope_theta
                    };
                    let inv_freq = Self::resolve_layer_rope_inv_freq(
                        cache,
                        weights,
                        layer_idx,
                        head_d_even,
                        theta,
                        seq_len,
                    )?;
                    let spec = DenseAttnLayerSpec {
                        ffn_dim: self.base.ffn_dim.max(4),
                        n_heads_q: self.base.n_heads_q.max(1),
                        n_heads_kv: n_kv,
                        head_dim: head_d_even,
                        rms_eps: self.base.rms_eps,
                        rope_theta: theta,
                        rope_type: self.base.rope_type,
                        use_rope: self.base.use_rope,
                        layer_flags: flags,
                        sliding_window: if is_swa && self.sliding_window > 0 {
                            Some(self.sliding_window)
                        } else {
                            None
                        },
                    };
                    let layer_kv = if kv_layer_slot < num_kv_layers
                        && layer_stride > 0
                        && (kv_layer_slot + 1) * layer_stride <= kv_region.len()
                    {
                        &mut kv_region
                            [kv_layer_slot * layer_stride..(kv_layer_slot + 1) * layer_stride]
                    } else {
                        &mut kv_region[..0]
                    };
                    run_dense_attention_branch_sublayer(
                        cache,
                        spec,
                        layer_idx,
                        pos,
                        seq_len,
                        &hidden,
                        layer_kv,
                        weights,
                        self.base.attention_scale,
                        inv_freq.as_deref(),
                        dense_scratch,
                    )?;
                    if flags.has_post_attn_norm() {
                        self.apply_optional_post_norm(
                            cache,
                            weights,
                            &[
                                &format!("blk.{layer_idx}.post_attention_norm.weight"),
                                &format!("model.layers.{layer_idx}.post_operator_norm.weight"),
                                &format!("model.layers.{layer_idx}.post_attention_norm.weight"),
                            ],
                            1,
                            &mut dense_scratch.proj_attn[..hidden_dim],
                            &mut post_norm_tmp,
                        )?;
                    }
                    for (h, &r) in hidden.iter_mut().zip(dense_scratch.proj_attn.iter()) {
                        *h += r * self.base.residual_scale;
                    }
                }
                HybridLayerKind::Lfm2ShortConv {
                    recurrent_layer_slot,
                }
                | HybridLayerKind::Mamba2Ssd {
                    recurrent_layer_slot,
                } => {
                    let mut slot_buf = std::mem::take(&mut mamba_scratch.slot_buf);
                    let res = HybridSsmTransformerRecipe::run_shortconv_branch_step(
                        cache,
                        layer_idx,
                        recurrent_layer_slot,
                        l_cache,
                        self.base.rms_eps,
                        &hidden,
                        &mut slot_buf,
                        &mut rec_arena,
                        weights,
                        dense_scratch,
                        mamba_scratch,
                    );
                    mamba_scratch.slot_buf = slot_buf;
                    res?;
                    if flags.has_post_attn_norm() {
                        self.apply_optional_post_norm(
                            cache,
                            weights,
                            &[
                                &format!("blk.{layer_idx}.post_attention_norm.weight"),
                                &format!("model.layers.{layer_idx}.post_operator_norm.weight"),
                                &format!("model.layers.{layer_idx}.post_attention_norm.weight"),
                            ],
                            1,
                            &mut mamba_scratch.out_proj[..hidden_dim],
                            &mut post_norm_tmp,
                        )?;
                    }
                    for (h, &o) in hidden
                        .iter_mut()
                        .zip(mamba_scratch.out_proj[..hidden_dim].iter())
                    {
                        *h += o * self.base.residual_scale;
                    }
                }
            }

            let ffn_norm_w = cached_required_f32_with(
                cache,
                weights,
                &[
                    &format!("blk.{layer_idx}.ffn_norm.weight"),
                    &format!("blk.{layer_idx}.pre_ff_layernorm.weight"),
                    &format!("model.layers.{layer_idx}.ffn_norm.weight"),
                    &format!("model.layers.{layer_idx}.post_attention_layernorm.weight"),
                    &format!("model.layers.{layer_idx}.pre_ff_layernorm.weight"),
                ],
                hidden_dim,
            )?;
            dense_scratch.norm_ffn_in.resize(hidden_dim, 0.0);
            rmsnorm_standard(
                &mut dense_scratch.norm_ffn_in,
                &hidden,
                &ffn_norm_w,
                self.base.rms_eps,
            )?;
            let norm_copy = std::mem::take(&mut dense_scratch.norm_ffn_in);
            let ffn_res = self.execute_layer_ffn_batch(
                cache,
                layer_idx,
                1,
                &norm_copy,
                weights,
                dense_scratch,
            );
            dense_scratch.norm_ffn_in = norm_copy;
            ffn_res?;
            if flags.has_post_ffn_norm() {
                self.apply_optional_post_norm(
                    cache,
                    weights,
                    &[
                        &format!("blk.{layer_idx}.post_ffw_norm.weight"),
                        &format!("blk.{layer_idx}.post_ffn_norm.weight"),
                        &format!("model.layers.{layer_idx}.post_ffn_norm.weight"),
                        &format!("model.layers.{layer_idx}.post_feedforward_layernorm.weight"),
                    ],
                    1,
                    &mut dense_scratch.ffn_out[..hidden_dim],
                    &mut post_norm_tmp,
                )?;
            }
            for (h, &f) in hidden
                .iter_mut()
                .zip(dense_scratch.ffn_out[..hidden_dim].iter())
            {
                *h += f * self.base.residual_scale;
            }
        }

        if !logits.is_empty() {
            dense_scratch.norm_hidden.resize(hidden_dim, 0.0);
            finalize_scaled_logits_with_prequant(
                cache,
                &hidden,
                self.base.rms_eps,
                self.base.logit_scale,
                false,
                logits,
                weights,
                &mut dense_scratch.norm_hidden[..hidden_dim],
                &mut dense_scratch.prequant,
            )?;
        }

        let step_num = u32::try_from(pos + 1).unwrap_or(u32::MAX);
        rec_arena.commit(step_num);
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "batched LFM3 prefill runs ShortConv/GQA+SWA+gate, post-norms, FFN/MoE, and ping-pong commit"
    )]
    fn execute_batched_prefill(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let prompt = ctx
            .jump_forward_tokens()
            .unwrap_or_else(|| ctx.prompt_tokens())
            .to_vec();
        if prompt.is_empty() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "lfm3".to_owned(),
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
            let logits_len = ctx.logits().len();
            let compute_logits = ctx.compute_logits();
            let mut step_logits = if compute_logits && logits_len > 0 {
                vec![0.0_f32; logits_len]
            } else {
                Vec::new()
            };
            self.execute_single_token(
                cache,
                (prompt[0], start_pos, end_pos, n_ctx),
                &mut step_logits,
                ctx.kv_cache_mut(),
                weights,
                &mut dense_scratch,
                &mut mamba_scratch,
            )?;
            if compute_logits && logits_len > 0 {
                ctx.logits_mut().copy_from_slice(&step_logits);
            }
            let _ = ctx.advance_position(1)?;
            return Ok(());
        }

        let schedule = self.effective_schedule(weights);
        let hidden_dim = self.base.hidden_dim.max(2);
        let head_d_even = even_head_dim(self.base.head_dim);
        let n_kv = self.base.n_heads_kv.max(1);
        let num_kv_layers = schedule
            .iter()
            .filter(|k| matches!(k, HybridLayerKind::GqaAttention { .. }))
            .count();
        let num_rec_layers = schedule.len().saturating_sub(num_kv_layers);
        let l_cache = self.base.shortconv_l_cache.max(2);
        let rec_slot_floats = hidden_dim * (l_cache - 1);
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

        let compute_logits = ctx.compute_logits();
        let logits_len = ctx.logits().len();
        let kv_dim = n_kv * head_d_even;
        let kv_slice = ctx.kv_cache_mut();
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
        mamba_scratch.slot_buf.resize(rec_slot_floats, 0.0);
        let layer_stride = kv_region.len().checked_div(num_kv_layers).unwrap_or(0);
        let mut post_norm_tmp = Vec::new();

        for (layer_idx, &kind) in schedule.iter().enumerate() {
            let flags = Self::layer_flags(cache, weights, layer_idx);
            match kind {
                HybridLayerKind::GqaAttention { kv_layer_slot } => {
                    let is_swa = self.swa_layers.get(layer_idx).copied().unwrap_or(false);
                    let theta = if is_swa {
                        self.rope_theta_swa.unwrap_or(self.base.rope_theta)
                    } else {
                        self.base.rope_theta
                    };
                    let inv_freq = Self::resolve_layer_rope_inv_freq(
                        cache,
                        weights,
                        layer_idx,
                        head_d_even,
                        theta,
                        end_pos,
                    )?;
                    let spec = DenseAttnLayerSpec {
                        ffn_dim: self.base.ffn_dim.max(4),
                        n_heads_q: self.base.n_heads_q.max(1),
                        n_heads_kv: n_kv,
                        head_dim: head_d_even,
                        rms_eps: self.base.rms_eps,
                        rope_theta: theta,
                        rope_type: self.base.rope_type,
                        use_rope: self.base.use_rope,
                        layer_flags: flags,
                        sliding_window: if is_swa && self.sliding_window > 0 {
                            Some(self.sliding_window)
                        } else {
                            None
                        },
                    };
                    let layer_kv = if kv_layer_slot < num_kv_layers
                        && layer_stride > 0
                        && (kv_layer_slot + 1) * layer_stride <= kv_region.len()
                    {
                        &mut kv_region
                            [kv_layer_slot * layer_stride..(kv_layer_slot + 1) * layer_stride]
                    } else {
                        &mut kv_region[..0]
                    };
                    run_dense_attention_branch_prefill(
                        cache,
                        spec,
                        layer_idx,
                        start_pos,
                        seq_len,
                        hidden_dim,
                        &h_seq,
                        layer_kv,
                        weights,
                        self.base.attention_scale,
                        inv_freq.as_deref(),
                        &mut dense_scratch,
                    )?;
                    if flags.has_post_attn_norm() {
                        self.apply_optional_post_norm(
                            cache,
                            weights,
                            &[
                                &format!("blk.{layer_idx}.post_attention_norm.weight"),
                                &format!("model.layers.{layer_idx}.post_operator_norm.weight"),
                                &format!("model.layers.{layer_idx}.post_attention_norm.weight"),
                            ],
                            seq_len,
                            &mut dense_scratch.proj_attn[..seq_len * hidden_dim],
                            &mut post_norm_tmp,
                        )?;
                    }
                    for (h, &r) in h_seq.iter_mut().zip(dense_scratch.proj_attn.iter()) {
                        *h += r * self.base.residual_scale;
                    }
                }
                HybridLayerKind::Lfm2ShortConv {
                    recurrent_layer_slot,
                }
                | HybridLayerKind::Mamba2Ssd {
                    recurrent_layer_slot,
                } => {
                    let mut slot_buf = std::mem::take(&mut mamba_scratch.slot_buf);
                    let res = HybridSsmTransformerRecipe::run_shortconv_branch_prefill(
                        cache,
                        layer_idx,
                        recurrent_layer_slot,
                        seq_len,
                        hidden_dim,
                        l_cache,
                        self.base.rms_eps,
                        &h_seq,
                        &mut slot_buf,
                        &mut rec_arena,
                        weights,
                        &mut dense_scratch,
                        &mut mamba_scratch,
                    );
                    mamba_scratch.slot_buf = slot_buf;
                    res?;
                    if flags.has_post_attn_norm() {
                        self.apply_optional_post_norm(
                            cache,
                            weights,
                            &[
                                &format!("blk.{layer_idx}.post_attention_norm.weight"),
                                &format!("model.layers.{layer_idx}.post_operator_norm.weight"),
                                &format!("model.layers.{layer_idx}.post_attention_norm.weight"),
                            ],
                            seq_len,
                            &mut mamba_scratch.out_proj[..seq_len * hidden_dim],
                            &mut post_norm_tmp,
                        )?;
                    }
                    for (h, &o) in h_seq
                        .iter_mut()
                        .zip(mamba_scratch.out_proj[..seq_len * hidden_dim].iter())
                    {
                        *h += o * self.base.residual_scale;
                    }
                }
            }

            let ffn_norm_w = cached_required_f32_with(
                cache,
                weights,
                &[
                    &format!("blk.{layer_idx}.ffn_norm.weight"),
                    &format!("blk.{layer_idx}.pre_ff_layernorm.weight"),
                    &format!("model.layers.{layer_idx}.ffn_norm.weight"),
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
                    self.base.rms_eps,
                )?;
            }
            let norm_copy = std::mem::take(&mut dense_scratch.norm_ffn_in);
            let ffn_res = self.execute_layer_ffn_batch(
                cache,
                layer_idx,
                seq_len,
                &norm_copy,
                weights,
                &mut dense_scratch,
            );
            dense_scratch.norm_ffn_in = norm_copy;
            ffn_res?;
            if flags.has_post_ffn_norm() {
                self.apply_optional_post_norm(
                    cache,
                    weights,
                    &[
                        &format!("blk.{layer_idx}.post_ffw_norm.weight"),
                        &format!("blk.{layer_idx}.post_ffn_norm.weight"),
                        &format!("model.layers.{layer_idx}.post_ffn_norm.weight"),
                        &format!("model.layers.{layer_idx}.post_feedforward_layernorm.weight"),
                    ],
                    seq_len,
                    &mut dense_scratch.ffn_out[..seq_len * hidden_dim],
                    &mut post_norm_tmp,
                )?;
            }
            for (h, &f) in h_seq
                .iter_mut()
                .zip(dense_scratch.ffn_out[..seq_len * hidden_dim].iter())
            {
                *h += f * self.base.residual_scale;
            }
        }

        let mut final_logits = if compute_logits && logits_len > 0 {
            vec![0.0_f32; logits_len]
        } else {
            Vec::new()
        };
        if !final_logits.is_empty() {
            dense_scratch.norm_hidden.resize(hidden_dim, 0.0);
            let last_hidden = &h_seq[(seq_len - 1) * hidden_dim..];
            finalize_scaled_logits_with_prequant(
                cache,
                last_hidden,
                self.base.rms_eps,
                self.base.logit_scale,
                false,
                &mut final_logits,
                weights,
                &mut dense_scratch.norm_hidden[..hidden_dim],
                &mut dense_scratch.prequant,
            )?;
        }

        let step_num = u32::try_from(end_pos).unwrap_or(u32::MAX);
        rec_arena.commit(step_num);
        if !final_logits.is_empty() {
            ctx.logits_mut().copy_from_slice(&final_logits);
        }
        let _ = ctx.advance_position(seq_len)?;
        Ok(())
    }
}

fn parse_swa_pattern_from_gguf(gguf: &GgufFile<'_>, num_layers: usize) -> Vec<bool> {
    let mut out = vec![false; num_layers];
    let Some(val) = gguf.metadata_value("lfm3.attention.sliding_window_pattern") else {
        return out;
    };
    if let Some(arr) = val.as_array() {
        match arr {
            GgufArray::Bool(items) => {
                for (dst, &flag) in out.iter_mut().zip(items.iter()) {
                    *dst = flag;
                }
            }
            _ => {
                if let Some(ints) = val.as_usize_array() {
                    for (dst, &flag) in out.iter_mut().zip(ints.iter()) {
                        *dst = flag != 0;
                    }
                }
            }
        }
    }
    out
}

impl ArchRecipe for Lfm3Recipe {
    fn architecture_id(&self) -> &'static str {
        "lfm3"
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
        let n_ctx = ctx.n_ctx();
        let cache_arc = model_cache_for(weights);
        let cache = cache_arc.as_deref();
        let mut dense_scratch = DenseScratch::default();
        let mut mamba_scratch = MambaScratch::default();
        run_decode_with(ctx, "lfm3", |tok, pos, kv, logits| {
            self.execute_single_token(
                cache,
                (tok, pos, pos + 1, n_ctx),
                logits,
                kv,
                weights,
                &mut dense_scratch,
                &mut mamba_scratch,
            )
        })
    }
}
