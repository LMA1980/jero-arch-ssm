//! Dense IBM `Granite` (`granite`) execution recipe with calibrated scaling multipliers,
//! cached 1D weights, shared pre-quantized `Q8` decode, and batched prefill GEMM.

use jero_core::{ArchRecipe, ExecutionContext, K3Error, ModelWeights, QuantType};
use jero_kernels_rvv::RopeType;

use crate::cache::{
    CachedLayerFlags, CachedModelState, cached_layer_flags_with, cached_required_f32_with,
    model_cache_for,
};
use crate::dense::{
    DenseAttnLayerSpec, DenseScratch, even_head_dim, finalize_scaled_logits_with_prequant,
    rmsnorm_standard, run_decode_with, run_dense_attention_prefill_scaled,
    run_dense_attention_sublayer_scaled, run_dense_swiglu_ffn_into, run_dense_swiglu_ffn_prefill,
};
use crate::weights::{
    add_bias_if_present_strict, add_optional_bias_batch, embed_token_into, has_any_tensor,
    is_supported_quant,
};

/// Execution recipe for dense IBM `Granite` (`granite` — Granite 3 / `Granite-4.1-Guardian-8B`)
/// transformers supporting GGUF `embedding_scale`, `residual_scale`, `attention.scale`, and
/// `logit_scale` multipliers.
#[derive(Debug, Clone)]
pub struct GraniteRecipe {
    /// Number of transformer layers.
    pub num_layers: usize,
    /// Model embedding and hidden dimension.
    pub hidden_dim: usize,
    /// Dense `SwiGLU` intermediate dimension.
    pub ffn_dim: usize,
    /// Query attention head count.
    pub n_heads_q: usize,
    /// Key/value attention head count (`GQA`).
    pub n_heads_kv: usize,
    /// Scalar dimension per attention head.
    pub head_dim: usize,
    /// Output vocabulary size.
    pub vocab_size: usize,
    /// `RMSNorm` epsilon.
    pub rms_eps: f32,
    /// `RoPE` base frequency.
    pub rope_theta: f32,
    /// `RoPE` memory layout (`Norm` for GGUF Granite checkpoints, `NeoX` for unpermuted HF).
    pub rope_type: RopeType,
    /// Multiplier applied to input token embeddings (`granite.embedding_scale`).
    pub embedding_scale: f32,
    /// Multiplier applied to residual branch deltas (`granite.residual_scale`).
    pub residual_scale: f32,
    /// Explicit QK score scale overriding `1 / sqrt(head_dim)` (`granite.attention.scale`).
    pub attention_scale: Option<f32>,
    /// Final logit divisor (`granite.logit_scale`, scaling output logits by `1.0 / logit_scale`).
    pub logit_scale: f32,
}

impl Default for GraniteRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl GraniteRecipe {
    /// Creates a `Granite` dense recipe with 8B-class defaults.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            num_layers: 40,
            hidden_dim: 4096,
            ffn_dim: 12_800,
            n_heads_q: 32,
            n_heads_kv: 8,
            head_dim: 128,
            vocab_size: 49_155,
            rms_eps: 1e-5,
            rope_theta: 10_000.0,
            rope_type: RopeType::Norm,
            embedding_scale: 1.0,
            residual_scale: 1.0,
            attention_scale: None,
            logit_scale: 1.0,
        }
    }

    fn validate_scales(&self) -> Result<(), K3Error> {
        if !self.embedding_scale.is_finite()
            || !self.residual_scale.is_finite()
            || !self.logit_scale.is_finite()
            || self.attention_scale.is_some_and(|s| !s.is_finite())
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "granite".to_owned(),
                reason: "Granite scaling multipliers must be finite".to_owned(),
            });
        }
        Ok(())
    }

    fn layer_flags(
        cache: Option<&CachedModelState>,
        weights: &dyn ModelWeights,
        layer: usize,
    ) -> CachedLayerFlags {
        cached_layer_flags_with(cache, layer, || {
            CachedLayerFlags::default()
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
                .with_ffn_down_bias(has_any_tensor(
                    weights,
                    &[
                        &format!("blk.{layer}.ffn_down.bias"),
                        &format!("model.layers.{layer}.mlp.down_proj.bias"),
                    ],
                ))
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "single-token Granite decode uses model multipliers, KV slice, weights, cache, and scratch"
    )]
    fn execute_single_token(
        &self,
        cache: Option<&CachedModelState>,
        tok: u32,
        pos: usize,
        seq_len: usize,
        logits: &mut [f32],
        kv_cache: &mut [f32],
        weights: &dyn ModelWeights,
        scratch: &mut DenseScratch,
    ) -> Result<(), K3Error> {
        self.validate_scales()?;
        let hidden_dim = self.hidden_dim.max(2);
        let head_d_even = even_head_dim(self.head_dim);
        let n_kv = self.n_heads_kv.max(1);
        let num_layers = self.num_layers.max(1);

        let base_spec = DenseAttnLayerSpec {
            ffn_dim: self.ffn_dim.max(4),
            n_heads_q: self.n_heads_q.max(1),
            n_heads_kv: n_kv,
            head_dim: head_d_even,
            rms_eps: self.rms_eps,
            rope_theta: self.rope_theta,
            rope_type: self.rope_type,
            use_rope: true,
            layer_flags: CachedLayerFlags::default(),
            sliding_window: None,
        };

        let mut hidden = vec![0.0_f32; hidden_dim];
        let mut norm_ffn_buf = vec![0.0_f32; hidden_dim];
        embed_token_into(tok, hidden_dim, weights, &mut hidden)?;
        if (self.embedding_scale - 1.0).abs() > f32::EPSILON {
            for h in &mut hidden {
                *h *= self.embedding_scale;
            }
        }

        let layer_stride = kv_cache.len() / num_layers;
        for layer in 0..num_layers {
            let flags = Self::layer_flags(cache, weights, layer);
            let mut layer_spec = base_spec;
            layer_spec.layer_flags = flags;
            let layer_kv = if layer_stride > 0 && (layer + 1) * layer_stride <= kv_cache.len() {
                &mut kv_cache[layer * layer_stride..(layer + 1) * layer_stride]
            } else {
                &mut kv_cache[..0]
            };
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
                self.residual_scale,
                scratch,
            )?;

            let ffn_norm_g = format!("blk.{layer}.ffn_norm.weight");
            let ffn_norm_hf = format!("model.layers.{layer}.post_attention_layernorm.weight");
            let ffn_norm_w =
                cached_required_f32_with(cache, weights, &[&ffn_norm_g, &ffn_norm_hf], hidden_dim)?;
            rmsnorm_standard(&mut norm_ffn_buf, &hidden, &ffn_norm_w, self.rms_eps)?;
            run_dense_swiglu_ffn_into(
                layer,
                hidden_dim,
                base_spec.ffn_dim,
                &norm_ffn_buf,
                weights,
                scratch,
            )?;
            if flags.has_ffn_down_bias() {
                let down_b_g = format!("blk.{layer}.ffn_down.bias");
                let down_b_hf = format!("model.layers.{layer}.mlp.down_proj.bias");
                add_bias_if_present_strict(
                    cache,
                    &mut scratch.ffn_out,
                    weights,
                    &[&down_b_g, &down_b_hf],
                )?;
            }
            for (h, &f) in hidden.iter_mut().zip(scratch.ffn_out.iter()) {
                *h += f * self.residual_scale;
            }
        }

        if !logits.is_empty() {
            finalize_scaled_logits_with_prequant(
                cache,
                &hidden,
                self.rms_eps,
                self.logit_scale,
                false,
                logits,
                weights,
                &mut scratch.norm_hidden,
                &mut scratch.prequant,
            )?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "batched Granite prefill runs embedding scaling, batched GQA/FFN GEMMs, and scaled residual logits"
    )]
    fn execute_batched_prefill(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_scales()?;
        let prompt = ctx
            .jump_forward_tokens()
            .unwrap_or_else(|| ctx.prompt_tokens())
            .to_vec();
        if prompt.is_empty() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "granite".to_owned(),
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
        let mut scratch = DenseScratch::default();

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
                prompt[0],
                start_pos,
                end_pos,
                &mut step_logits,
                ctx.kv_cache_mut(),
                weights,
                &mut scratch,
            )?;
            if compute_logits && logits_len > 0 {
                ctx.logits_mut().copy_from_slice(&step_logits);
            }
            let _ = ctx.advance_position(1)?;
            return Ok(());
        }

        let hidden_dim = self.hidden_dim.max(2);
        let ffn_dim = self.ffn_dim.max(4);
        let head_d_even = even_head_dim(self.head_dim);
        let n_kv = self.n_heads_kv.max(1);
        let num_layers = self.num_layers.max(1);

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

        let base_spec = DenseAttnLayerSpec {
            ffn_dim,
            n_heads_q: self.n_heads_q.max(1),
            n_heads_kv: n_kv,
            head_dim: head_d_even,
            rms_eps: self.rms_eps,
            rope_theta: self.rope_theta,
            rope_type: self.rope_type,
            use_rope: true,
            layer_flags: CachedLayerFlags::default(),
            sliding_window: None,
        };

        let compute_logits = ctx.compute_logits();
        let logits_len = ctx.logits().len();
        let layer_stride = ctx.kv_cache().len() / num_layers;
        let mut norm_ffn_seq = vec![0.0_f32; seq_len * hidden_dim];

        for layer in 0..num_layers {
            let flags = Self::layer_flags(cache, weights, layer);
            let mut layer_spec = base_spec;
            layer_spec.layer_flags = flags;
            let kv_slice = ctx.kv_cache_mut();
            let layer_kv = if layer_stride > 0 && (layer + 1) * layer_stride <= kv_slice.len() {
                &mut kv_slice[layer * layer_stride..(layer + 1) * layer_stride]
            } else {
                &mut kv_slice[..0]
            };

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
                self.residual_scale,
                &mut scratch,
            )?;

            let ffn_norm_g = format!("blk.{layer}.ffn_norm.weight");
            let ffn_norm_hf = format!("model.layers.{layer}.post_attention_layernorm.weight");
            let ffn_norm_w =
                cached_required_f32_with(cache, weights, &[&ffn_norm_g, &ffn_norm_hf], hidden_dim)?;
            for t in 0..seq_len {
                rmsnorm_standard(
                    &mut norm_ffn_seq[t * hidden_dim..(t + 1) * hidden_dim],
                    &h_seq[t * hidden_dim..(t + 1) * hidden_dim],
                    &ffn_norm_w,
                    self.rms_eps,
                )?;
            }
            run_dense_swiglu_ffn_prefill(
                layer,
                seq_len,
                hidden_dim,
                ffn_dim,
                &norm_ffn_seq,
                weights,
                &mut scratch,
            )?;
            if flags.has_ffn_down_bias() {
                let down_b_g = format!("blk.{layer}.ffn_down.bias");
                let down_b_hf = format!("model.layers.{layer}.mlp.down_proj.bias");
                add_optional_bias_batch(
                    cache,
                    &mut scratch.ffn_out,
                    seq_len,
                    hidden_dim,
                    weights,
                    &[&down_b_g, &down_b_hf],
                )?;
            }
            for (h, &f) in h_seq.iter_mut().zip(scratch.ffn_out.iter()) {
                *h += f * self.residual_scale;
            }
        }

        if compute_logits && logits_len > 0 {
            let mut final_logits = vec![0.0_f32; logits_len];
            let last_hidden = &h_seq[(seq_len - 1) * hidden_dim..];
            finalize_scaled_logits_with_prequant(
                cache,
                last_hidden,
                self.rms_eps,
                self.logit_scale,
                false,
                &mut final_logits,
                weights,
                &mut scratch.norm_hidden[..hidden_dim],
                &mut scratch.prequant,
            )?;
            ctx.logits_mut().copy_from_slice(&final_logits);
        }

        let _ = ctx.advance_position(seq_len)?;
        Ok(())
    }
}

impl ArchRecipe for GraniteRecipe {
    fn architecture_id(&self) -> &'static str {
        "granite"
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
        let mut scratch = DenseScratch::default();
        run_decode_with(ctx, "granite", |tok, pos, kv, logits| {
            self.execute_single_token(cache, tok, pos, pos + 1, logits, kv, weights, &mut scratch)
        })
    }
}
