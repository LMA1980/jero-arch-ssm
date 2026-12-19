//! NVIDIA `Nemotron-H` (`"nemotron_h"`) and `Nemotron-H MoE` (`"nemotron_h_moe"`) hybrid
//! Mamba-2 + `NoPE` GQA + `ReLU^2`/`SwiGLU` MLP + `ReLU^2`/`SwiGLU` `MoE` execution recipe.
//!
//! Each layer `blk.{l}` executes a single pre-normalized block (with residual addition) whose type
//! is inferred directly from GGUF/`SafeTensors` tensor presence:
//! - `ssm_in.weight` -> Mamba-2 SSD
//! - `attn_q.weight` -> `NoPE` GQA Attention (with optional Q/K/V/O biases)
//! - `ffn_up_exps.weight` / `ffn_gate_inp.weight` -> Sigmoid-gated `MoE` (`exp_probs_b`, optional
//!   latent projections, `routed_scaling_factor`, and shared experts `ffn_{up,down,gate}_shexp`)
//! - `ffn_up.weight` -> Dense MLP (`relu(x)^2` when `ffn_gate.weight` is absent, `SwiGLU` when present)

use jero_core::{
    ArchRecipe, ExecutionContext, GgufFile, K3Error, ModelMetadata, ModelWeights, QuantType,
    TensorView,
};
use jero_kernels_rvv::{RopeType, swiglu_f32};

use crate::arena::{PingPongRecurrentArena, RECURRENT_HEADER_FLOATS};
use crate::cache::{
    CachedLayerFlags, CachedModelState, cached_layer_flags_with, cached_optional_f32_with,
    cached_required_f32_with, cached_ssm_heads_hint_with, model_cache_for, with_tls_scratch,
};
use crate::dense::{
    DenseAttnLayerSpec, DenseScratch, ExpertBucket, MoeExpertBatchSpec, MoeExpertLayout,
    MoeRoutingMode, even_head_dim, finalize_scaled_logits_with_prequant, relu_squared_inplace,
    rmsnorm_standard, route_tokens_into_buckets, run_bucketed_moe_experts_batch, run_decode_with,
    run_dense_attention_branch_prefill, run_dense_attention_branch_sublayer,
    run_dense_relu2_ffn_batch, run_dense_swiglu_ffn_into, run_dense_swiglu_ffn_prefill,
    select_top_k_experts_sigmoid,
};
use crate::hybrid::partition_hybrid_arena;
use crate::mamba2::{
    MambaScratch, load_mamba2_layer_params, probe_ssm_conv_channels, read_ssm_input_norm,
    resolve_divisible_ssm_geometry, run_mamba2_layer_prefill_into, run_mamba2_layer_step,
};
use crate::weights::{
    add_optional_bias_batch, embed_token_into, has_any_tensor,
    infer_dense_ffn_dim_from_descriptors, infer_dense_ffn_dim_from_weights, is_supported_quant,
    matvec_any, resolve_expert_matrix_strict, resolve_optional_tensor, resolve_required_tensor,
    tensor_bounds_err, validate_projection_view,
};

/// Per-layer block classification for heterogeneous `Nemotron-H` / `Nemotron-H MoE` checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemotronHLayerKind {
    /// Mamba-2 Selective State-Space Duality (SSD) layer (`blk.{l}.ssm_in.weight`).
    Mamba2Ssd {
        /// Compact recurrent layer slot index (`0..num_recurrent_layers`).
        recurrent_layer_slot: usize,
    },
    /// `NoPE` Grouped-Query Attention layer (`blk.{l}.attn_q.weight`).
    NopeGqaAttention {
        /// Compact attention-only KV layer slot index (`0..num_attention_layers`).
        kv_layer_slot: usize,
    },
    /// Dense feed-forward layer (`blk.{l}.ffn_up.weight` with `relu^2` or `SwiGLU`).
    DenseMlp,
    /// Sparse `MoE` feed-forward layer (`blk.{l}.ffn_up_exps.weight` / `blk.{l}.ffn_gate_inp.weight`).
    MoeFfn,
}

/// Execution recipe for NVIDIA `Nemotron-H` (`"nemotron_h"`) and `Nemotron-H MoE`
/// (`"nemotron_h_moe"` / `Nemotron-3.5-Lightning-30B-A3B`) hybrid architectures.
#[derive(Debug, Clone)]
pub struct NemotronHRecipe {
    /// Exact architecture identifier (`"nemotron_h"` or `"nemotron_h_moe"`).
    pub architecture_id: &'static str,
    /// Per-layer block schedule (refined at runtime from tensor presence when weights are populated).
    pub layer_schedule: Vec<NemotronHLayerKind>,
    /// Model embedding and hidden dimension.
    pub hidden_dim: usize,
    /// Default dense MLP intermediate dimension (when a layer does not carry 2D `ffn_up` shape).
    pub ffn_dim: usize,
    /// Attention query head count.
    pub n_heads_q: usize,
    /// Attention key/value head count (`GQA`).
    pub n_heads_kv: usize,
    /// Scalar dimension per attention head.
    pub head_dim: usize,
    /// Inner SSM expansion width (`ssm.inner_size`).
    pub d_inner: usize,
    /// Causal conv kernel width (`ssm.conv_kernel`).
    pub d_conv: usize,
    /// Mamba-2 state width (`ssm.state_size`).
    pub d_state: usize,
    /// Mamba-2 SSM head count (`ssm.time_step_rank`; `0` auto-infers from `ssm_a`).
    pub ssm_heads: usize,
    /// Mamba-2 B/C group count (`ssm.group_count`).
    pub n_groups: usize,
    /// Output vocabulary size.
    pub vocab_size: usize,
    /// `RMSNorm` epsilon.
    pub rms_eps: f32,
    /// Optional attention score scale override (`1 / sqrt(head_dim)` when `None`).
    pub attention_scale: Option<f32>,
    /// Maximum routed experts per `MoE` layer (`0` when dense-only).
    pub num_experts: usize,
    /// Default active experts selected per token (`top_k`).
    pub num_experts_per_tok: usize,
    /// Optional per-layer `top_k` overrides (`Puzzle` heterogeneous `MoE` models).
    pub per_layer_expert_used: Vec<usize>,
    /// Default routed expert intermediate dimension.
    pub expert_ffn_dim: usize,
    /// Shared expert intermediate dimension (`expert_shared_feed_forward_length`).
    pub shared_expert_ffn_dim: usize,
    /// Optional `MoE` latent projection width (`moe_latent_size`).
    pub moe_latent_size: Option<usize>,
    /// Whether selected sigmoid expert weights are normalized (`expert_weights_norm`).
    pub normalize_expert_weights: bool,
    /// Multiplier applied to routed expert weights (`expert_weights_scale` / `routed_scaling_factor`).
    pub routed_scaling_factor: f32,
}

impl Default for NemotronHRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl NemotronHRecipe {
    /// Creates a `Nemotron-H` recipe targeting `"nemotron_h"`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            architecture_id: "nemotron_h",
            layer_schedule: vec![
                NemotronHLayerKind::Mamba2Ssd {
                    recurrent_layer_slot: 0,
                },
                NemotronHLayerKind::DenseMlp,
                NemotronHLayerKind::NopeGqaAttention { kv_layer_slot: 0 },
                NemotronHLayerKind::DenseMlp,
            ],
            hidden_dim: 4096,
            ffn_dim: 14_336,
            n_heads_q: 32,
            n_heads_kv: 8,
            head_dim: 128,
            d_inner: 8192,
            d_conv: 4,
            d_state: 128,
            ssm_heads: 0,
            n_groups: 8,
            vocab_size: 131_072,
            rms_eps: 1e-5,
            attention_scale: None,
            num_experts: 0,
            num_experts_per_tok: 6,
            per_layer_expert_used: Vec::new(),
            expert_ffn_dim: 1856,
            shared_expert_ffn_dim: 3712,
            moe_latent_size: None,
            normalize_expert_weights: true,
            routed_scaling_factor: 1.0,
        }
    }

    /// Creates a `Nemotron-H MoE` recipe targeting `"nemotron_h_moe"`.
    #[must_use]
    pub fn new_moe() -> Self {
        let mut recipe = Self::new();
        recipe.architecture_id = "nemotron_h_moe";
        recipe.num_experts = 128;
        recipe.num_experts_per_tok = 6;
        recipe.layer_schedule = vec![
            NemotronHLayerKind::Mamba2Ssd {
                recurrent_layer_slot: 0,
            },
            NemotronHLayerKind::MoeFfn,
            NemotronHLayerKind::NopeGqaAttention { kv_layer_slot: 0 },
            NemotronHLayerKind::MoeFfn,
        ];
        recipe
    }

    /// Constructs a `Nemotron-H` / `Nemotron-H MoE` recipe with an explicit layer schedule.
    #[must_use]
    pub fn from_schedule(
        architecture_id: &'static str,
        layer_schedule: Vec<NemotronHLayerKind>,
    ) -> Self {
        let mut recipe = if architecture_id == "nemotron_h_moe" {
            Self::new_moe()
        } else {
            Self::new()
        };
        recipe.architecture_id = architecture_id;
        recipe.layer_schedule = layer_schedule;
        recipe
    }

    /// Infers a heterogeneous [`NemotronHLayerKind`] schedule by probing tensor presence per layer.
    #[must_use]
    pub fn resolve_layer_schedule(
        num_layers: usize,
        weights: &dyn ModelWeights,
    ) -> Vec<NemotronHLayerKind> {
        resolve_nemotron_schedule_by_probe(num_layers, |name| weights.contains_tensor(name))
    }

    /// Hydrates a `Nemotron-H` or `Nemotron-H MoE` recipe from [`ModelMetadata`].
    #[must_use]
    pub fn from_metadata(metadata: &ModelMetadata) -> Self {
        let arch_id = if metadata.architecture() == "nemotron_h_moe"
            || metadata.expert_count().unwrap_or(0) > 0
        {
            "nemotron_h_moe"
        } else {
            "nemotron_h"
        };
        let mut recipe = if arch_id == "nemotron_h_moe" {
            Self::new_moe()
        } else {
            Self::new()
        };
        let num_layers = if metadata.layer_count() > 0 {
            metadata.layer_count()
        } else {
            recipe.layer_schedule.len().max(1)
        };
        if metadata.tensors().is_empty() {
            recipe.layer_schedule =
                default_nemotron_schedule_from_kv(num_layers, metadata.head_count_kv_per_layer());
        } else {
            recipe.layer_schedule = resolve_nemotron_schedule_by_probe(num_layers, |name| {
                metadata.find_tensor(name).is_some()
            });
        }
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
        if metadata.attention_scale().is_some() {
            recipe.attention_scale = metadata.attention_scale();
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

    /// Hydrates a `Nemotron-H` or `Nemotron-H MoE` recipe from a parsed [`GgufFile`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if `gguf` is neither `"nemotron_h"` nor
    /// `"nemotron_h_moe"` or lacks a positive `embedding_length`.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let arch = gguf.architecture();
        if !matches!(arch, "nemotron_h" | "nemotron_h_moe") {
            return Err(K3Error::CapabilityMismatch {
                architecture: "nemotron_h".to_owned(),
                reason: format!(
                    "expected 'nemotron_h' or 'nemotron_h_moe' in GGUF, found '{arch}'"
                ),
            });
        }
        let meta = gguf.metadata();
        let mut recipe = Self::from_metadata(meta);
        recipe.architecture_id = if arch == "nemotron_h_moe" {
            "nemotron_h_moe"
        } else {
            "nemotron_h"
        };
        let num_layers = meta.layer_count().max(recipe.layer_schedule.len()).max(1);
        recipe.layer_schedule = Self::resolve_layer_schedule(num_layers, gguf);
        if let Some(tensor_ffn) =
            infer_dense_ffn_dim_from_weights(gguf, recipe.hidden_dim, num_layers)
        {
            recipe.ffn_dim = tensor_ffn;
        }
        if recipe.hidden_dim == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: recipe.architecture_id.to_owned(),
                reason: "Nemotron-H GGUF missing positive embedding_length".to_owned(),
            });
        }
        if meta.rms_norm_eps().is_none()
            && let Some(ln_eps) = gguf
                .metadata_value(&format!("{arch}.attention.layer_norm_epsilon"))
                .and_then(jero_core::GgufValue::as_f32)
                .filter(|v| v.is_finite() && *v > 0.0)
        {
            recipe.rms_eps = ln_eps;
        }
        if let Some(val) = gguf.metadata_value(&format!("{arch}.expert_used_count"))
            && let Some(arr) = val.as_usize_array()
            && !arr.is_empty()
        {
            if let Some(&first_used) = arr.iter().find(|&&v| v > 0) {
                recipe.num_experts_per_tok = first_used;
            }
            recipe.per_layer_expert_used = arr;
        }
        if let Some(val) = gguf.metadata_value(&format!("{arch}.expert_feed_forward_length"))
            && let Some(arr) = val.as_usize_array()
            && let Some(&first_eff) = arr.iter().find(|&&v| v > 0)
        {
            recipe.expert_ffn_dim = first_eff;
        }
        if let Some(shexp) = gguf
            .metadata_value(&format!("{arch}.expert_shared_feed_forward_length"))
            .and_then(jero_core::GgufValue::as_usize)
            .filter(|&v| v > 0)
        {
            recipe.shared_expert_ffn_dim = shexp;
        }
        if let Some(latent) = gguf
            .metadata_value(&format!("{arch}.moe_latent_size"))
            .and_then(jero_core::GgufValue::as_usize)
            .filter(|&v| v > 0)
        {
            recipe.moe_latent_size = Some(latent);
        }
        if let Some(norm_flag) = gguf
            .metadata_value(&format!("{arch}.expert_weights_norm"))
            .and_then(jero_core::GgufValue::as_bool)
        {
            recipe.normalize_expert_weights = norm_flag;
        }
        if let Some(scale) = gguf
            .metadata_value(&format!("{arch}.expert_weights_scale"))
            .and_then(jero_core::GgufValue::as_f32)
            .filter(|v| v.is_finite())
        {
            recipe.routed_scaling_factor = scale;
        }
        Ok(recipe)
    }

    fn effective_schedule(&self, weights: &dyn ModelWeights) -> Vec<NemotronHLayerKind> {
        if weights.tensor_count() > 0 {
            let num_layers = self.layer_schedule.len().max(1);
            let probed = Self::resolve_layer_schedule(num_layers, weights);
            if probed
                .iter()
                .any(|k| !matches!(k, NemotronHLayerKind::DenseMlp))
                || has_any_tensor(
                    weights,
                    &[
                        "blk.0.ffn_up.weight",
                        "blk.0.ffn_gate.weight",
                        "model.layers.0.mlp.up_proj.weight",
                    ],
                )
            {
                return probed;
            }
        }
        if self.layer_schedule.is_empty() {
            vec![NemotronHLayerKind::DenseMlp]
        } else {
            self.layer_schedule.clone()
        }
    }

    fn resolve_ssm_heads(
        &self,
        cache: Option<&CachedModelState>,
        schedule: &[NemotronHLayerKind],
        weights: &dyn ModelWeights,
    ) -> usize {
        if self.ssm_heads > 0 {
            return self.ssm_heads;
        }
        let probed = cached_ssm_heads_hint_with(cache, || {
            let first_ssm = schedule
                .iter()
                .position(|k| matches!(k, NemotronHLayerKind::Mamba2Ssd { .. }))?;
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
                .with_o_bias(has_any_tensor(
                    weights,
                    &[
                        &format!("blk.{layer_idx}.attn_output.bias"),
                        &format!("model.layers.{layer_idx}.self_attn.o_proj.bias"),
                    ],
                ))
        })
    }

    fn read_block_norm(
        cache: Option<&CachedModelState>,
        weights: &dyn ModelWeights,
        layer: usize,
        hidden_dim: usize,
    ) -> Result<std::sync::Arc<[f32]>, K3Error> {
        let n_attn = format!("blk.{layer}.attn_norm.weight");
        let n_ffn = format!("blk.{layer}.ffn_norm.weight");
        let n_bb = format!("backbone.layers.{layer}.norm.weight");
        let n_hf = format!("model.layers.{layer}.input_layernorm.weight");
        let n_hf_post = format!("model.layers.{layer}.post_attention_layernorm.weight");
        cached_required_f32_with(
            cache,
            weights,
            &[&n_attn, &n_ffn, &n_bb, &n_hf, &n_hf_post],
            hidden_dim,
        )
    }

    fn resolve_dense_mlp_mode_and_dim(
        &self,
        weights: &dyn ModelWeights,
        layer: usize,
        hidden_dim: usize,
    ) -> Result<(bool, usize), K3Error> {
        let up_g = format!("blk.{layer}.ffn_up.weight");
        let up_h = format!("model.layers.{layer}.mlp.up_proj.weight");
        let up_b = format!("backbone.layers.{layer}.mixer.up_proj.weight");
        let up_view = resolve_required_tensor(weights, &[&up_g, &up_h, &up_b])?;
        let layer_ffn_dim = infer_dim_from_proj_view(&up_view, hidden_dim, self.ffn_dim.max(1))?;
        let gate_g = format!("blk.{layer}.ffn_gate.weight");
        let gate_h = format!("model.layers.{layer}.mlp.gate_proj.weight");
        let gate_b = format!("backbone.layers.{layer}.mixer.gate_proj.weight");
        let has_gate = has_any_tensor(weights, &[&gate_g, &gate_h, &gate_b]);
        Ok((has_gate, layer_ffn_dim))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "evaluates dense ReLU^2 or SwiGLU MLP block across seq_len tokens"
    )]
    fn run_dense_mlp_block(
        &self,
        cache: Option<&CachedModelState>,
        layer: usize,
        seq_len: usize,
        hidden_dim: usize,
        h_seq: &mut [f32],
        weights: &dyn ModelWeights,
        dense_scratch: &mut DenseScratch,
    ) -> Result<(), K3Error> {
        let norm_w = Self::read_block_norm(cache, weights, layer, hidden_dim)?;
        dense_scratch.norm_ffn_in.resize(seq_len * hidden_dim, 0.0);
        for t in 0..seq_len {
            rmsnorm_standard(
                &mut dense_scratch.norm_ffn_in[t * hidden_dim..(t + 1) * hidden_dim],
                &h_seq[t * hidden_dim..(t + 1) * hidden_dim],
                &norm_w,
                self.rms_eps,
            )?;
        }
        let (has_gate, layer_ffn_dim) =
            self.resolve_dense_mlp_mode_and_dim(weights, layer, hidden_dim)?;
        let norm_copy = std::mem::take(&mut dense_scratch.norm_ffn_in);
        let res = if has_gate {
            let swiglu_res = if seq_len == 1 {
                run_dense_swiglu_ffn_into(
                    layer,
                    hidden_dim,
                    layer_ffn_dim,
                    &norm_copy,
                    weights,
                    dense_scratch,
                )
            } else {
                run_dense_swiglu_ffn_prefill(
                    layer,
                    seq_len,
                    hidden_dim,
                    layer_ffn_dim,
                    &norm_copy,
                    weights,
                    dense_scratch,
                )
            };
            if swiglu_res.is_ok() {
                let db_g = format!("blk.{layer}.ffn_down.bias");
                let db_h = format!("model.layers.{layer}.mlp.down_proj.bias");
                add_optional_bias_batch(
                    cache,
                    &mut dense_scratch.ffn_out[..seq_len * hidden_dim],
                    seq_len,
                    hidden_dim,
                    weights,
                    &[&db_g, &db_h],
                )
            } else {
                swiglu_res
            }
        } else {
            run_dense_relu2_ffn_batch(
                cache,
                layer,
                seq_len,
                hidden_dim,
                layer_ffn_dim,
                &norm_copy,
                weights,
                dense_scratch,
            )
        };
        dense_scratch.norm_ffn_in = norm_copy;
        res?;
        for (h, &f) in h_seq
            .iter_mut()
            .zip(dense_scratch.ffn_out[..seq_len * hidden_dim].iter())
        {
            *h += f;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "evaluates Nemotron-H MoE block (sigmoid router + exp_probs_b + optional latent + ReLU^2/SwiGLU experts + shared experts)"
    )]
    fn run_moe_token(
        &self,
        cache: Option<&CachedModelState>,
        layer: usize,
        norm_in: &[f32],
        out: &mut [f32],
        weights: &dyn ModelWeights,
        scratch: &mut DenseScratch,
    ) -> Result<(), K3Error> {
        let hidden_dim = norm_in.len();
        out.fill(0.0);

        let router_g = format!("blk.{layer}.ffn_gate_inp.weight");
        let router_h1 = format!("model.layers.{layer}.mlp.gate.weight");
        let router_h2 = format!("model.layers.{layer}.block_sparse_moe.gate.weight");
        let router_h3 = format!("backbone.layers.{layer}.mixer.gate.weight");
        let router_view =
            resolve_required_tensor(weights, &[&router_g, &router_h1, &router_h2, &router_h3])?;
        let eff_experts = infer_dim_from_proj_view(&router_view, hidden_dim, 0)?;
        if self.num_experts > 0 && eff_experts > self.num_experts {
            return Err(tensor_bounds_err(
                &router_view,
                format!(
                    "MoE router row count {eff_experts} exceeds configured num_experts {}",
                    self.num_experts
                ),
            ));
        }

        scratch.router_logits.resize(eff_experts, 0.0);
        scratch.prequant.reset();
        scratch.prequant.matvec(
            &mut scratch.router_logits[..eff_experts],
            &router_view,
            norm_in,
        )?;

        let bias_g = format!("blk.{layer}.exp_probs_b.bias");
        let bias_raw = format!("blk.{layer}.exp_probs_b");
        let bias_h1 = format!("model.layers.{layer}.mlp.gate.e_score_correction_bias");
        let bias_h2 = format!("model.layers.{layer}.feed_forward.expert_bias");
        let bias_opt = cached_optional_f32_with(
            cache,
            weights,
            &[&bias_g, &bias_raw, &bias_h1, &bias_h2],
            eff_experts,
        )?;
        let top_k = self
            .per_layer_expert_used
            .get(layer)
            .copied()
            .filter(|&v| v > 0)
            .unwrap_or(self.num_experts_per_tok)
            .max(1)
            .min(eff_experts);
        let selected = select_top_k_experts_sigmoid(
            &scratch.router_logits[..eff_experts],
            bias_opt.as_deref(),
            top_k,
            self.normalize_expert_weights,
            self.routed_scaling_factor,
        );

        // Optional shared expert runs on full `norm_in` while `scratch.prequant` still caches `norm_in`.
        let sh_up_g = format!("blk.{layer}.ffn_up_shexp.weight");
        let sh_up_h1 = format!("model.layers.{layer}.mlp.shared_experts.up_proj.weight");
        let sh_up_h2 = format!("model.layers.{layer}.mlp.shared_expert.up_proj.weight");
        if let Some(sh_up_view) =
            resolve_optional_tensor(weights, &[&sh_up_g, &sh_up_h1, &sh_up_h2])?
        {
            let sh_ffn_dim = infer_dim_from_proj_view(
                &sh_up_view,
                hidden_dim,
                self.shared_expert_ffn_dim.max(1),
            )?;
            let sh_dn_g = format!("blk.{layer}.ffn_down_shexp.weight");
            let sh_dn_h1 = format!("model.layers.{layer}.mlp.shared_experts.down_proj.weight");
            let sh_dn_h2 = format!("model.layers.{layer}.mlp.shared_expert.down_proj.weight");
            let sh_dn_view = resolve_required_tensor(weights, &[&sh_dn_g, &sh_dn_h1, &sh_dn_h2])?;
            let sh_gt_g = format!("blk.{layer}.ffn_gate_shexp.weight");
            let sh_gt_h1 = format!("model.layers.{layer}.mlp.shared_experts.gate_proj.weight");
            let sh_gt_h2 = format!("model.layers.{layer}.mlp.shared_expert.gate_proj.weight");
            let sh_gt_view = resolve_optional_tensor(weights, &[&sh_gt_g, &sh_gt_h1, &sh_gt_h2])?;

            scratch.up.resize(sh_ffn_dim, 0.0);
            scratch
                .prequant
                .matvec(&mut scratch.up[..sh_ffn_dim], &sh_up_view, norm_in)?;
            if let Some(gt_view) = sh_gt_view {
                scratch.gate.resize(sh_ffn_dim, 0.0);
                scratch.act.resize(sh_ffn_dim, 0.0);
                scratch
                    .prequant
                    .matvec(&mut scratch.gate[..sh_ffn_dim], &gt_view, norm_in)?;
                swiglu_f32(
                    &mut scratch.act[..sh_ffn_dim],
                    &scratch.gate[..sh_ffn_dim],
                    &scratch.up[..sh_ffn_dim],
                )?;
                matvec_any(out, &sh_dn_view, &scratch.act[..sh_ffn_dim])?;
            } else {
                relu_squared_inplace(&mut scratch.up[..sh_ffn_dim]);
                matvec_any(out, &sh_dn_view, &scratch.up[..sh_ffn_dim])?;
            }
        }

        // Optional latent down-projection before routed experts.
        let latent_down_g = format!("blk.{layer}.ffn_latent_down.weight");
        let latent_down_h = format!("model.layers.{layer}.mlp.fc1_latent_proj.weight");
        let latent_down_view = resolve_optional_tensor(weights, &[&latent_down_g, &latent_down_h])?;
        let mut latent_buf = Vec::new();
        let (moe_in, moe_dim): (&[f32], usize) = if let Some(ld_view) = latent_down_view {
            let l_dim = infer_dim_from_proj_view(
                &ld_view,
                hidden_dim,
                self.moe_latent_size.unwrap_or(hidden_dim),
            )?;
            latent_buf.resize(l_dim, 0.0);
            scratch
                .prequant
                .matvec(&mut latent_buf[..l_dim], &ld_view, norm_in)?;
            scratch.prequant.reset();
            (&latent_buf[..l_dim], l_dim)
        } else {
            (norm_in, hidden_dim)
        };

        let mut moe_acc = vec![0.0_f32; moe_dim];
        let u_stack = format!("blk.{layer}.ffn_up_exps.weight");
        let d_stack = format!("blk.{layer}.ffn_down_exps.weight");
        let g_stack = format!("blk.{layer}.ffn_gate_exps.weight");
        let has_stacked_gate = weights.contains_tensor(&g_stack);

        for &(expert_idx, gate_weight) in &selected {
            let u_idx = format!("blk.{layer}.ffn_up_exps.{expert_idx}.weight");
            let u_h = format!("model.layers.{layer}.mlp.experts.{expert_idx}.up_proj.weight");
            let d_idx = format!("blk.{layer}.ffn_down_exps.{expert_idx}.weight");
            let d_h = format!("model.layers.{layer}.mlp.experts.{expert_idx}.down_proj.weight");
            let u_view = resolve_expert_matrix_strict(
                weights,
                &[&u_stack],
                &[&u_idx, &u_h],
                expert_idx,
                eff_experts,
            )?;
            let d_view = resolve_expert_matrix_strict(
                weights,
                &[&d_stack],
                &[&d_idx, &d_h],
                expert_idx,
                eff_experts,
            )?;
            let eff_exp_ffn =
                infer_dim_from_proj_view(&u_view, moe_dim, self.expert_ffn_dim.max(1))?;

            let g_idx = format!("blk.{layer}.ffn_gate_exps.{expert_idx}.weight");
            let g_h = format!("model.layers.{layer}.mlp.experts.{expert_idx}.gate_proj.weight");
            let g_view = if has_stacked_gate || has_any_tensor(weights, &[&g_idx, &g_h]) {
                Some(resolve_expert_matrix_strict(
                    weights,
                    &[&g_stack],
                    &[&g_idx, &g_h],
                    expert_idx,
                    eff_experts,
                )?)
            } else {
                None
            };

            scratch.up.resize(eff_exp_ffn, 0.0);
            scratch.expert_out.resize(moe_dim, 0.0);
            scratch
                .prequant
                .matvec(&mut scratch.up[..eff_exp_ffn], &u_view, moe_in)?;
            if let Some(ref gv) = g_view {
                scratch.gate.resize(eff_exp_ffn, 0.0);
                scratch.act.resize(eff_exp_ffn, 0.0);
                scratch
                    .prequant
                    .matvec(&mut scratch.gate[..eff_exp_ffn], gv, moe_in)?;
                swiglu_f32(
                    &mut scratch.act[..eff_exp_ffn],
                    &scratch.gate[..eff_exp_ffn],
                    &scratch.up[..eff_exp_ffn],
                )?;
                matvec_any(
                    &mut scratch.expert_out[..moe_dim],
                    &d_view,
                    &scratch.act[..eff_exp_ffn],
                )?;
            } else {
                relu_squared_inplace(&mut scratch.up[..eff_exp_ffn]);
                matvec_any(
                    &mut scratch.expert_out[..moe_dim],
                    &d_view,
                    &scratch.up[..eff_exp_ffn],
                )?;
            }

            for (dst, &src) in moe_acc.iter_mut().zip(scratch.expert_out[..moe_dim].iter()) {
                *dst += gate_weight * src;
            }
        }

        // Optional latent up-projection back to `hidden_dim`.
        if moe_dim < hidden_dim {
            let latent_up_g = format!("blk.{layer}.ffn_latent_up.weight");
            let latent_up_h = format!("model.layers.{layer}.mlp.fc2_latent_proj.weight");
            let lu_view = resolve_required_tensor(weights, &[&latent_up_g, &latent_up_h])?;
            scratch.expert_out.resize(hidden_dim, 0.0);
            matvec_any(&mut scratch.expert_out[..hidden_dim], &lu_view, &moe_acc)?;
            for (dst, &src) in out.iter_mut().zip(scratch.expert_out[..hidden_dim].iter()) {
                *dst += src;
            }
        } else {
            for (dst, &src) in out.iter_mut().zip(moe_acc.iter()) {
                *dst += src;
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "batched shared expert evaluates up + optional gate + down across seq_len tokens reusing prequant"
    )]
    fn run_shared_expert_batch(
        &self,
        layer: usize,
        seq_len: usize,
        hidden_dim: usize,
        norm_in: &[f32],
        out: &mut [f32],
        weights: &dyn ModelWeights,
        scratch: &mut DenseScratch,
    ) -> Result<(), K3Error> {
        let Some(sh_up_view) = resolve_optional_tensor(
            weights,
            &[
                &format!("blk.{layer}.ffn_up_shexp.weight"),
                &format!("model.layers.{layer}.mlp.shared_experts.up_proj.weight"),
                &format!("model.layers.{layer}.mlp.shared_expert.up_proj.weight"),
            ],
        )?
        else {
            out.fill(0.0);
            return Ok(());
        };
        let sh_ffn_dim =
            infer_dim_from_proj_view(&sh_up_view, hidden_dim, self.shared_expert_ffn_dim.max(1))?;
        let sh_dn_view = resolve_required_tensor(
            weights,
            &[
                &format!("blk.{layer}.ffn_down_shexp.weight"),
                &format!("model.layers.{layer}.mlp.shared_experts.down_proj.weight"),
                &format!("model.layers.{layer}.mlp.shared_expert.down_proj.weight"),
            ],
        )?;
        let sh_gt_view = resolve_optional_tensor(
            weights,
            &[
                &format!("blk.{layer}.ffn_gate_shexp.weight"),
                &format!("model.layers.{layer}.mlp.shared_experts.gate_proj.weight"),
                &format!("model.layers.{layer}.mlp.shared_expert.gate_proj.weight"),
            ],
        )?;
        validate_projection_view(&sh_up_view, sh_ffn_dim, hidden_dim)?;
        validate_projection_view(&sh_dn_view, hidden_dim, sh_ffn_dim)?;
        if let Some(ref gt_view) = sh_gt_view {
            validate_projection_view(gt_view, sh_ffn_dim, hidden_dim)?;
        }

        scratch.up.resize(seq_len * sh_ffn_dim, 0.0);
        scratch.prequant.matmul_batch(
            &mut scratch.up[..seq_len * sh_ffn_dim],
            &sh_up_view,
            norm_in,
            seq_len,
        )?;
        if let Some(ref gt_view) = sh_gt_view {
            scratch.gate.resize(seq_len * sh_ffn_dim, 0.0);
            scratch.act.resize(seq_len * sh_ffn_dim, 0.0);
            scratch.prequant.matmul_batch(
                &mut scratch.gate[..seq_len * sh_ffn_dim],
                gt_view,
                norm_in,
                seq_len,
            )?;
            swiglu_f32(
                &mut scratch.act[..seq_len * sh_ffn_dim],
                &scratch.gate[..seq_len * sh_ffn_dim],
                &scratch.up[..seq_len * sh_ffn_dim],
            )?;
            scratch.prequant.reset();
            scratch.prequant.matmul_batch(
                out,
                &sh_dn_view,
                &scratch.act[..seq_len * sh_ffn_dim],
                seq_len,
            )?;
        } else {
            relu_squared_inplace(&mut scratch.up[..seq_len * sh_ffn_dim]);
            scratch.prequant.reset();
            scratch.prequant.matmul_batch(
                out,
                &sh_dn_view,
                &scratch.up[..seq_len * sh_ffn_dim],
                seq_len,
            )?;
        }
        Ok(())
    }

    fn compute_moe_buckets_batch(
        &self,
        cache: Option<&CachedModelState>,
        layer: usize,
        seq_len: usize,
        norm_in: &[f32],
        weights: &dyn ModelWeights,
        scratch: &mut DenseScratch,
    ) -> Result<Vec<ExpertBucket>, K3Error> {
        let hidden_dim = self.hidden_dim.max(2);
        let router_view = resolve_required_tensor(
            weights,
            &[
                &format!("blk.{layer}.ffn_gate_inp.weight"),
                &format!("model.layers.{layer}.mlp.gate.weight"),
                &format!("model.layers.{layer}.block_sparse_moe.gate.weight"),
                &format!("backbone.layers.{layer}.mixer.gate.weight"),
            ],
        )?;
        let eff_experts = infer_dim_from_proj_view(&router_view, hidden_dim, 0)?;
        if self.num_experts > 0 && eff_experts > self.num_experts {
            return Err(tensor_bounds_err(
                &router_view,
                format!(
                    "MoE router row count {eff_experts} exceeds configured num_experts {}",
                    self.num_experts
                ),
            ));
        }
        scratch.router_logits.resize(seq_len * eff_experts, 0.0);
        scratch.prequant.reset();
        scratch.prequant.matmul_batch(
            &mut scratch.router_logits[..seq_len * eff_experts],
            &router_view,
            norm_in,
            seq_len,
        )?;
        let bias_opt = cached_optional_f32_with(
            cache,
            weights,
            &[
                &format!("blk.{layer}.exp_probs_b.bias"),
                &format!("blk.{layer}.exp_probs_b"),
                &format!("model.layers.{layer}.mlp.gate.e_score_correction_bias"),
                &format!("model.layers.{layer}.feed_forward.expert_bias"),
            ],
            eff_experts,
        )?;
        let top_k = self
            .per_layer_expert_used
            .get(layer)
            .copied()
            .filter(|&v| v > 0)
            .unwrap_or(self.num_experts_per_tok)
            .max(1)
            .min(eff_experts);
        let buckets = route_tokens_into_buckets(
            &scratch.router_logits[..seq_len * eff_experts],
            seq_len,
            eff_experts,
            bias_opt.as_deref(),
            MoeRoutingMode::Sigmoid {
                top_k,
                normalize_weights: self.normalize_expert_weights,
                routed_scaling_factor: self.routed_scaling_factor,
            },
        );
        Ok(buckets)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "batched Nemotron-H MoE evaluates router, shared expert, optional latent, and bucketed experts via matmul_batch"
    )]
    fn run_moe_batch(
        &self,
        cache: Option<&CachedModelState>,
        layer: usize,
        seq_len: usize,
        norm_in: &[f32],
        out: &mut [f32],
        weights: &dyn ModelWeights,
        scratch: &mut DenseScratch,
    ) -> Result<(), K3Error> {
        let hidden_dim = self.hidden_dim.max(2);
        let buckets =
            self.compute_moe_buckets_batch(cache, layer, seq_len, norm_in, weights, scratch)?;
        let eff_experts = buckets.len();

        let latent_down_view = resolve_optional_tensor(
            weights,
            &[
                &format!("blk.{layer}.ffn_latent_down.weight"),
                &format!("model.layers.{layer}.mlp.fc1_latent_proj.weight"),
            ],
        )?;
        let mut latent_buf = Vec::new();
        let moe_dim = if let Some(ref ld_view) = latent_down_view {
            let l_dim = infer_dim_from_proj_view(
                ld_view,
                hidden_dim,
                self.moe_latent_size.unwrap_or(hidden_dim),
            )?;
            validate_projection_view(ld_view, l_dim, hidden_dim)?;
            latent_buf.resize(seq_len * l_dim, 0.0);
            scratch.prequant.matmul_batch(
                &mut latent_buf[..seq_len * l_dim],
                ld_view,
                norm_in,
                seq_len,
            )?;
            l_dim
        } else {
            hidden_dim
        };

        self.run_shared_expert_batch(layer, seq_len, hidden_dim, norm_in, out, weights, scratch)?;

        Self::run_routed_moe_with_latent_batch(
            weights,
            MoeExpertBatchSpec {
                layer,
                moe_dim,
                eff_experts,
                expert_ffn_dim: self.expert_ffn_dim.max(1),
                layout: MoeExpertLayout::NemotronOptionalGate,
            },
            seq_len,
            hidden_dim,
            latent_down_view
                .is_some()
                .then_some(&latent_buf[..seq_len * moe_dim]),
            norm_in,
            &buckets,
            out,
            scratch,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "evaluates bucketed routed experts and optional latent up-projection into out"
    )]
    fn run_routed_moe_with_latent_batch(
        weights: &dyn ModelWeights,
        expert_spec: MoeExpertBatchSpec,
        seq_len: usize,
        hidden_dim: usize,
        latent_in: Option<&[f32]>,
        norm_in: &[f32],
        buckets: &[ExpertBucket],
        out: &mut [f32],
        scratch: &mut DenseScratch,
    ) -> Result<(), K3Error> {
        let layer = expert_spec.layer;
        let moe_dim = expert_spec.moe_dim;
        let latent_up_view = if latent_in.is_some() {
            Some(resolve_required_tensor(
                weights,
                &[
                    &format!("blk.{layer}.ffn_latent_up.weight"),
                    &format!("model.layers.{layer}.mlp.fc2_latent_proj.weight"),
                ],
            )?)
        } else {
            resolve_optional_tensor(
                weights,
                &[
                    &format!("blk.{layer}.ffn_latent_up.weight"),
                    &format!("model.layers.{layer}.mlp.fc2_latent_proj.weight"),
                ],
            )?
        };
        let moe_in = latent_in.unwrap_or(norm_in);
        if latent_in.is_none() && latent_up_view.is_none() {
            return run_bucketed_moe_experts_batch(
                weights,
                expert_spec,
                moe_in,
                buckets,
                out,
                scratch,
            );
        }
        let mut moe_acc = vec![0.0_f32; seq_len * moe_dim];
        run_bucketed_moe_experts_batch(
            weights,
            expert_spec,
            moe_in,
            buckets,
            &mut moe_acc,
            scratch,
        )?;
        if let Some(ref lu_view) = latent_up_view {
            validate_projection_view(lu_view, hidden_dim, moe_dim)?;
            scratch.expert_out.resize(seq_len * hidden_dim, 0.0);
            scratch.prequant.reset();
            scratch.prequant.matmul_batch(
                &mut scratch.expert_out[..seq_len * hidden_dim],
                lu_view,
                &moe_acc,
                seq_len,
            )?;
            for (dst, &src) in out
                .iter_mut()
                .zip(scratch.expert_out[..seq_len * hidden_dim].iter())
            {
                *dst += src;
            }
        } else {
            for (dst, &src) in out.iter_mut().zip(moe_acc.iter()) {
                *dst += src;
            }
        }
        Ok(())
    }

    fn run_moe_block(
        &self,
        cache: Option<&CachedModelState>,
        layer: usize,
        seq_len: usize,
        h_seq: &mut [f32],
        weights: &dyn ModelWeights,
        scratch: &mut DenseScratch,
    ) -> Result<(), K3Error> {
        let hidden_dim = self.hidden_dim.max(2);
        let norm_w = Self::read_block_norm(cache, weights, layer, hidden_dim)?;
        scratch.norm_ffn_in.resize(seq_len * hidden_dim, 0.0);
        for t in 0..seq_len {
            rmsnorm_standard(
                &mut scratch.norm_ffn_in[t * hidden_dim..(t + 1) * hidden_dim],
                &h_seq[t * hidden_dim..(t + 1) * hidden_dim],
                &norm_w,
                self.rms_eps,
            )?;
        }
        let norm_copy = std::mem::take(&mut scratch.norm_ffn_in);
        let mut ffn_out = std::mem::take(&mut scratch.ffn_out);
        ffn_out.resize(seq_len * hidden_dim, 0.0);
        let res = if seq_len <= 1 {
            self.run_moe_token(
                cache,
                layer,
                &norm_copy[..hidden_dim],
                &mut ffn_out[..hidden_dim],
                weights,
                scratch,
            )
        } else {
            self.run_moe_batch(
                cache,
                layer,
                seq_len,
                &norm_copy[..seq_len * hidden_dim],
                &mut ffn_out[..seq_len * hidden_dim],
                weights,
                scratch,
            )
        };
        scratch.norm_ffn_in = norm_copy;
        scratch.ffn_out = ffn_out;
        res?;
        for (h, &f) in h_seq
            .iter_mut()
            .zip(scratch.ffn_out[..seq_len * hidden_dim].iter())
        {
            *h += f;
        }
        Ok(())
    }

    fn resolve_ssm_dims(&self, hidden_dim: usize) -> (usize, usize, usize, usize, usize, usize) {
        let d_inner = if self.d_inner == 0 {
            hidden_dim.saturating_mul(2)
        } else {
            self.d_inner
        }
        .max(1);
        let d_conv = self.d_conv.max(2);
        let d_state = self.d_state.max(1);
        let req_heads = if self.ssm_heads > 0 {
            self.ssm_heads
        } else {
            self.n_heads_q
        };
        let (ssm_heads, ssm_head_dim, n_groups) =
            resolve_divisible_ssm_geometry(d_inner, req_heads, self.n_groups);
        (d_inner, d_conv, d_state, ssm_heads, ssm_head_dim, n_groups)
    }

    fn resolve_rec_slot_floats(
        schedule: &[NemotronHLayerKind],
        ssm_geom: (usize, usize, usize, usize, usize, usize),
        weights: &dyn ModelWeights,
    ) -> usize {
        let (d_inner, d_conv, d_state, _ssm_heads, _ssm_head_dim, n_groups) = ssm_geom;
        let first_ssm = schedule
            .iter()
            .enumerate()
            .find_map(|(i, k)| matches!(k, NemotronHLayerKind::Mamba2Ssd { .. }).then_some(i));
        let Some(layer) = first_ssm else {
            return 0;
        };
        let conv_ch = probe_ssm_conv_channels(weights, layer, d_inner, d_conv, n_groups, d_state)
            .map_or(d_inner + 2 * n_groups * d_state, |(c, _)| c);
        conv_ch * (d_conv - 1) + d_inner * d_state
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "single-token Nemotron-H forward executes heterogeneous Mamba-2, NoPE GQA, Dense MLP, and MoE layers"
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
        let hidden_dim = self.hidden_dim.max(2);
        let head_d_even = even_head_dim(self.head_dim);
        let n_kv = self.n_heads_kv.max(1);
        let num_kv_layers = schedule
            .iter()
            .filter(|k| matches!(k, NemotronHLayerKind::NopeGqaAttention { .. }))
            .count();
        let num_rec_layers = schedule
            .iter()
            .filter(|k| matches!(k, NemotronHLayerKind::Mamba2Ssd { .. }))
            .count();

        let (d_inner, d_conv, d_state, _req_h, _req_hd, n_groups_base) =
            self.resolve_ssm_dims(hidden_dim);
        let req_ssm_heads = self.resolve_ssm_heads(cache, &schedule, weights);
        let (ssm_heads, ssm_head_dim, n_groups) =
            resolve_divisible_ssm_geometry(d_inner, req_ssm_heads, n_groups_base);
        let ssm_geom = (d_inner, d_conv, d_state, ssm_heads, ssm_head_dim, n_groups);
        let rec_slot_floats = Self::resolve_rec_slot_floats(&schedule, ssm_geom, weights);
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
        if pos == 0 {
            rec_arena.reset();
        }
        mamba_scratch.slot_buf.resize(rec_slot_floats, 0.0);
        let layer_stride = kv_region.len().checked_div(num_kv_layers).unwrap_or(0);

        for (layer_idx, &kind) in schedule.iter().enumerate() {
            match kind {
                NemotronHLayerKind::Mamba2Ssd {
                    recurrent_layer_slot,
                } => {
                    let norm_w = read_ssm_input_norm(cache, weights, layer_idx, hidden_dim)?;
                    dense_scratch.norm_hidden.resize(hidden_dim, 0.0);
                    rmsnorm_standard(
                        &mut dense_scratch.norm_hidden,
                        &hidden,
                        &norm_w,
                        self.rms_eps,
                    )?;
                    let params = load_mamba2_layer_params(
                        cache, weights, layer_idx, d_inner, d_conv, d_state, ssm_heads, n_groups,
                    )?;
                    let mut slot_buf = std::mem::take(&mut mamba_scratch.slot_buf);
                    rec_arena.read_slot(recurrent_layer_slot, &mut slot_buf);
                    let conv_elems = params.conv_channels * (d_conv - 1);
                    let res = if slot_buf.len() >= conv_elems + d_inner * d_state {
                        let (conv_state, ssm_rest) = slot_buf.split_at_mut(conv_elems);
                        let ssm_state = &mut ssm_rest[..d_inner * d_state];
                        run_mamba2_layer_step(
                            cache,
                            layer_idx,
                            &dense_scratch.norm_hidden[..hidden_dim],
                            &mut hidden,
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
                        )
                    } else {
                        Err(K3Error::TensorBoundsError {
                            tensor_name: format!("blk.{layer_idx}.ssm_in.weight"),
                            offset: 0,
                            byte_len: slot_buf.len(),
                            buffer_len: conv_elems + d_inner * d_state,
                            reason: "Nemotron-H recurrent slot buffer undersized".to_owned(),
                        })
                    };
                    if res.is_ok() {
                        rec_arena.write_staging_slot(recurrent_layer_slot, &slot_buf);
                    }
                    mamba_scratch.slot_buf = slot_buf;
                    res?;
                }
                NemotronHLayerKind::NopeGqaAttention { kv_layer_slot } => {
                    let flags = Self::attn_layer_flags(cache, weights, layer_idx);
                    let spec = DenseAttnLayerSpec {
                        ffn_dim: self.ffn_dim.max(4),
                        n_heads_q: self.n_heads_q.max(1),
                        n_heads_kv: n_kv,
                        head_dim: head_d_even,
                        rms_eps: self.rms_eps,
                        rope_theta: 10_000.0,
                        rope_type: RopeType::Norm,
                        use_rope: false,
                        layer_flags: flags,
                        sliding_window: None,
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
                        self.attention_scale,
                        None,
                        dense_scratch,
                    )?;
                    for (h, &r) in hidden.iter_mut().zip(dense_scratch.proj_attn.iter()) {
                        *h += r;
                    }
                }
                NemotronHLayerKind::DenseMlp => {
                    self.run_dense_mlp_block(
                        cache,
                        layer_idx,
                        1,
                        hidden_dim,
                        &mut hidden,
                        weights,
                        dense_scratch,
                    )?;
                }
                NemotronHLayerKind::MoeFfn => {
                    self.run_moe_block(cache, layer_idx, 1, &mut hidden, weights, dense_scratch)?;
                }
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

        let step_num = u32::try_from(pos + 1).unwrap_or(u32::MAX);
        rec_arena.commit(step_num);
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "batched Nemotron-H prefill runs heterogeneous Mamba-2, NoPE GQA, Dense MLP, and MoE blocks"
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
        let hidden_dim = self.hidden_dim.max(2);
        let head_d_even = even_head_dim(self.head_dim);
        let n_kv = self.n_heads_kv.max(1);
        let num_kv_layers = schedule
            .iter()
            .filter(|k| matches!(k, NemotronHLayerKind::NopeGqaAttention { .. }))
            .count();
        let num_rec_layers = schedule
            .iter()
            .filter(|k| matches!(k, NemotronHLayerKind::Mamba2Ssd { .. }))
            .count();

        let (d_inner, d_conv, d_state, _req_h, _req_hd, n_groups_base) =
            self.resolve_ssm_dims(hidden_dim);
        let req_ssm_heads = self.resolve_ssm_heads(cache, &schedule, weights);
        let (ssm_heads, ssm_head_dim, n_groups) =
            resolve_divisible_ssm_geometry(d_inner, req_ssm_heads, n_groups_base);
        let ssm_geom = (d_inner, d_conv, d_state, ssm_heads, ssm_head_dim, n_groups);
        let rec_slot_floats = Self::resolve_rec_slot_floats(&schedule, ssm_geom, weights);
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

        let start_pos = ctx.position();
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
        let layer_stride = kv_region.len().checked_div(num_kv_layers).unwrap_or(0);

        for (layer_idx, &kind) in schedule.iter().enumerate() {
            match kind {
                NemotronHLayerKind::Mamba2Ssd {
                    recurrent_layer_slot,
                } => {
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
                    let params = load_mamba2_layer_params(
                        cache, weights, layer_idx, d_inner, d_conv, d_state, ssm_heads, n_groups,
                    )?;
                    let mut slot_buf = std::mem::take(&mut mamba_scratch.slot_buf);
                    rec_arena.read_slot(recurrent_layer_slot, &mut slot_buf);
                    let conv_elems = params.conv_channels * (d_conv - 1);
                    let res = if slot_buf.len() >= conv_elems + d_inner * d_state {
                        let (conv_state, ssm_rest) = slot_buf.split_at_mut(conv_elems);
                        let ssm_state = &mut ssm_rest[..d_inner * d_state];
                        run_mamba2_layer_prefill_into(
                            cache,
                            layer_idx,
                            seq_len,
                            hidden_dim,
                            &dense_scratch.norm_hidden[..seq_len * hidden_dim],
                            d_inner,
                            d_conv,
                            d_state,
                            ssm_heads,
                            ssm_head_dim,
                            n_groups,
                            self.rms_eps,
                            conv_state,
                            ssm_state,
                            weights,
                            &mut mamba_scratch,
                        )
                    } else {
                        Err(K3Error::TensorBoundsError {
                            tensor_name: format!("blk.{layer_idx}.ssm_in.weight"),
                            offset: 0,
                            byte_len: slot_buf.len(),
                            buffer_len: conv_elems + d_inner * d_state,
                            reason: "Nemotron-H recurrent slot buffer undersized".to_owned(),
                        })
                    };
                    if res.is_ok() {
                        rec_arena.write_staging_slot(recurrent_layer_slot, &slot_buf);
                    }
                    mamba_scratch.slot_buf = slot_buf;
                    res?;
                    for (h, &o) in h_seq
                        .iter_mut()
                        .zip(mamba_scratch.out_proj[..seq_len * hidden_dim].iter())
                    {
                        *h += o;
                    }
                }
                NemotronHLayerKind::NopeGqaAttention { kv_layer_slot } => {
                    let flags = Self::attn_layer_flags(cache, weights, layer_idx);
                    let spec = DenseAttnLayerSpec {
                        ffn_dim: self.ffn_dim.max(4),
                        n_heads_q: self.n_heads_q.max(1),
                        n_heads_kv: n_kv,
                        head_dim: head_d_even,
                        rms_eps: self.rms_eps,
                        rope_theta: 10_000.0,
                        rope_type: RopeType::Norm,
                        use_rope: false,
                        layer_flags: flags,
                        sliding_window: None,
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
                        self.attention_scale,
                        None,
                        &mut dense_scratch,
                    )?;
                    for (h, &r) in h_seq.iter_mut().zip(dense_scratch.proj_attn.iter()) {
                        *h += r;
                    }
                }
                NemotronHLayerKind::DenseMlp => {
                    self.run_dense_mlp_block(
                        cache,
                        layer_idx,
                        seq_len,
                        hidden_dim,
                        &mut h_seq,
                        weights,
                        &mut dense_scratch,
                    )?;
                }
                NemotronHLayerKind::MoeFfn => {
                    self.run_moe_block(
                        cache,
                        layer_idx,
                        seq_len,
                        &mut h_seq,
                        weights,
                        &mut dense_scratch,
                    )?;
                }
            }
        }

        if compute_logits && logits_len > 0 {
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

        let step_num = u32::try_from(end_pos).unwrap_or(u32::MAX);
        rec_arena.commit(step_num);
        let _ = ctx.advance_position(seq_len)?;
        Ok(())
    }
}

fn infer_dim_from_proj_view(
    view: &TensorView<'_>,
    in_dim: usize,
    fallback_dim: usize,
) -> Result<usize, K3Error> {
    let shape = view.shape();
    if shape.len() == 2 {
        if shape[0] == in_dim && shape[1] > 0 {
            return Ok(shape[1]);
        }
        if shape[1] == in_dim && shape[0] > 0 {
            return Ok(shape[0]);
        }
        return Err(tensor_bounds_err(
            view,
            format!(
                "projection shape [{}, {}] incompatible with input dim {in_dim}",
                shape[0], shape[1]
            ),
        ));
    }
    let elems = view.num_elements();
    if in_dim > 0 && elems > 0 && elems % in_dim == 0 {
        return Ok(elems / in_dim);
    }
    if fallback_dim > 0 && elems == in_dim * fallback_dim {
        return Ok(fallback_dim);
    }
    Err(tensor_bounds_err(
        view,
        format!("cannot infer projection output dim from elements {elems} and in_dim {in_dim}"),
    ))
}

fn resolve_nemotron_schedule_by_probe(
    num_layers: usize,
    mut contains: impl FnMut(&str) -> bool,
) -> Vec<NemotronHLayerKind> {
    let mut schedule = Vec::with_capacity(num_layers);
    let mut next_kv = 0_usize;
    let mut next_rec = 0_usize;
    for layer in 0..num_layers {
        let is_ssm = contains(&format!("blk.{layer}.ssm_in.weight"))
            || contains(&format!("backbone.layers.{layer}.mixer.in_proj.weight"))
            || contains(&format!("model.layers.{layer}.mamba.in_proj.weight"));
        if is_ssm {
            schedule.push(NemotronHLayerKind::Mamba2Ssd {
                recurrent_layer_slot: next_rec,
            });
            next_rec += 1;
            continue;
        }
        let is_attn = contains(&format!("blk.{layer}.attn_q.weight"))
            || contains(&format!("blk.{layer}.attn_qkv.weight"))
            || contains(&format!("model.layers.{layer}.self_attn.q_proj.weight"))
            || contains(&format!("backbone.layers.{layer}.mixer.q_proj.weight"));
        if is_attn {
            schedule.push(NemotronHLayerKind::NopeGqaAttention {
                kv_layer_slot: next_kv,
            });
            next_kv += 1;
            continue;
        }
        let is_moe = contains(&format!("blk.{layer}.ffn_up_exps.weight"))
            || contains(&format!("blk.{layer}.ffn_up_exps.0.weight"))
            || contains(&format!("blk.{layer}.ffn_gate_inp.weight"))
            || contains(&format!("model.layers.{layer}.mlp.gate.weight"))
            || contains(&format!(
                "model.layers.{layer}.block_sparse_moe.gate.weight"
            ));
        if is_moe {
            schedule.push(NemotronHLayerKind::MoeFfn);
            continue;
        }
        schedule.push(NemotronHLayerKind::DenseMlp);
    }
    schedule
}

fn default_nemotron_schedule_from_kv(
    num_layers: usize,
    head_count_kv_per_layer: &[usize],
) -> Vec<NemotronHLayerKind> {
    let mut schedule = Vec::with_capacity(num_layers);
    let mut next_kv = 0_usize;
    let mut next_rec = 0_usize;
    for layer in 0..num_layers {
        let kv = head_count_kv_per_layer.get(layer).copied().unwrap_or(0);
        if kv > 0 {
            schedule.push(NemotronHLayerKind::NopeGqaAttention {
                kv_layer_slot: next_kv,
            });
            next_kv += 1;
        } else {
            schedule.push(NemotronHLayerKind::Mamba2Ssd {
                recurrent_layer_slot: next_rec,
            });
            next_rec += 1;
        }
    }
    schedule
}

std::thread_local! {
    static NEMOTRON_H_DECODE_SCRATCH: std::cell::RefCell<Option<(DenseScratch, MambaScratch)>> =
        const { std::cell::RefCell::new(None) };
}

impl ArchRecipe for NemotronHRecipe {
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
        with_tls_scratch(
            &NEMOTRON_H_DECODE_SCRATCH,
            |(dense_scratch, mamba_scratch)| {
                run_decode_with(ctx, self.architecture_id, |tok, pos, kv, logits| {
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
