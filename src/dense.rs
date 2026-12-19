//! Self-contained normalization, attention, `SwiGLU` FFN, `MoE` routing, reusable scratch buffers,
//! and batched prefill helpers.

use std::sync::Arc;

use jero_core::{ExecutionContext, K3Error, ModelWeights, TensorView};
use jero_kernels_rvv::{
    AttentionMaskConfig, BaselineKernel, RopeType, VectorKernel, apply_rope_inplace_with_layout,
    apply_rope_with_inv_freq_and_layout, gqa_causal_attention_f32,
    gqa_causal_attention_prefill_f32, layernorm_f32, swiglu_f32,
};

use crate::cache::{
    CachedLayerFlags, CachedModelState, DenseAttnLayerNames, DenseFfnLayerNames,
    cached_dense_attn_layer_with, cached_dense_ffn_layer_with, cached_optional_f32_with,
    cached_required_f32_with,
};
use crate::weights::{
    OUTPUT_NORM_BIAS_CANDIDATES, OUTPUT_NORM_CANDIDATES, PrequantizedInput,
    add_bias_if_present_strict, add_optional_bias_batch, has_any_tensor,
    matmul_linear_batch_strict_with_prequant, matvec_any, project_linear_into_with_prequant,
    project_lm_head_strict_with_prequant, project_named_into_with_prequant,
    resolve_expert_matrix_strict, resolve_optional_tensor, resolve_required_tensor,
    tensor_bounds_err, validate_projection_view,
};

#[must_use]
pub(crate) const fn even_head_dim(raw: usize) -> usize {
    let clamped = if raw < 2 { 2 } else { raw };
    if clamped % 2 == 0 {
        clamped
    } else {
        clamped - 1
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DenseAttnLayerSpec {
    pub(crate) ffn_dim: usize,
    pub(crate) n_heads_q: usize,
    pub(crate) n_heads_kv: usize,
    pub(crate) head_dim: usize,
    pub(crate) rms_eps: f32,
    pub(crate) rope_theta: f32,
    pub(crate) rope_type: RopeType,
    pub(crate) use_rope: bool,
    pub(crate) layer_flags: CachedLayerFlags,
    pub(crate) sliding_window: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
struct GqaHeadDims {
    n_heads_q: usize,
    n_heads_kv: usize,
    head_dim: usize,
}

/// Reusable scratch buffers shared across layers during single-token decode and batched prefill.
#[derive(Debug, Default)]
pub(crate) struct DenseScratch {
    pub(crate) hidden: Vec<f32>,
    pub(crate) norm_hidden: Vec<f32>,
    pub(crate) q: Vec<f32>,
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) attn_out: Vec<f32>,
    pub(crate) attn_scores: Vec<f32>,
    pub(crate) attn_gate: Vec<f32>,
    pub(crate) proj_attn: Vec<f32>,
    pub(crate) norm_ffn_in: Vec<f32>,
    pub(crate) gate: Vec<f32>,
    pub(crate) up: Vec<f32>,
    pub(crate) act: Vec<f32>,
    pub(crate) ffn_out: Vec<f32>,
    pub(crate) head_tmp: Vec<f32>,
    pub(crate) expert_in: Vec<f32>,
    pub(crate) expert_out: Vec<f32>,
    pub(crate) router_logits: Vec<f32>,
    pub(crate) prequant: PrequantizedInput,
}

impl DenseScratch {
    pub(crate) fn resize_single(
        &mut self,
        hidden_dim: usize,
        q_dim: usize,
        kv_dim: usize,
        ffn_dim: usize,
        head_dim: usize,
    ) {
        self.norm_hidden.resize(hidden_dim, 0.0);
        self.q.resize(q_dim, 0.0);
        self.k.resize(kv_dim, 0.0);
        self.v.resize(kv_dim, 0.0);
        self.attn_out.resize(q_dim, 0.0);
        self.proj_attn.resize(hidden_dim, 0.0);
        self.norm_ffn_in.resize(hidden_dim, 0.0);
        self.gate.resize(ffn_dim, 0.0);
        self.up.resize(ffn_dim, 0.0);
        self.act.resize(ffn_dim, 0.0);
        self.ffn_out.resize(hidden_dim, 0.0);
        self.head_tmp.resize(head_dim, 0.0);
        self.expert_out.resize(hidden_dim, 0.0);
    }

    pub(crate) fn resize_batch(
        &mut self,
        seq_len: usize,
        hidden_dim: usize,
        q_dim: usize,
        kv_dim: usize,
        ffn_dim: usize,
        head_dim: usize,
    ) {
        self.norm_hidden.resize(seq_len * hidden_dim, 0.0);
        self.q.resize(seq_len * q_dim, 0.0);
        self.k.resize(seq_len * kv_dim, 0.0);
        self.v.resize(seq_len * kv_dim, 0.0);
        self.attn_out.resize(seq_len * q_dim, 0.0);
        self.proj_attn.resize(seq_len * hidden_dim, 0.0);
        self.norm_ffn_in.resize(seq_len * hidden_dim, 0.0);
        self.gate.resize(seq_len * ffn_dim, 0.0);
        self.up.resize(seq_len * ffn_dim, 0.0);
        self.act.resize(seq_len * ffn_dim, 0.0);
        self.ffn_out.resize(seq_len * hidden_dim, 0.0);
        self.head_tmp.resize(head_dim, 0.0);
        self.expert_out.resize(hidden_dim, 0.0);
    }
}

pub(crate) fn rmsnorm_standard(
    output: &mut [f32],
    input: &[f32],
    weight: &[f32],
    eps: f32,
) -> Result<(), K3Error> {
    BaselineKernel::new().rmsnorm(output, input, weight, eps)
}

pub(crate) fn layernorm_optional_bias(
    output: &mut [f32],
    input: &[f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) -> Result<(), K3Error> {
    layernorm_f32(output, input, weight, bias, eps)
}

fn apply_per_head_standard_rmsnorm(
    heads: &mut [f32],
    head_dim: usize,
    weight: &[f32],
    eps: f32,
    head_tmp: &mut [f32],
) -> Result<(), K3Error> {
    if head_dim == 0
        || weight.len() != head_dim
        || heads.len() % head_dim != 0
        || head_tmp.len() < head_dim
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "qk_norm".to_owned(),
            offset: 0,
            byte_len: size_of_val(heads),
            buffer_len: size_of_val(weight),
            reason: format!(
                "invalid per-head rmsnorm dimensions: heads_len={}, head_dim={head_dim}, weight_len={}",
                heads.len(),
                weight.len()
            ),
        });
    }
    let kernel = BaselineKernel::new();
    let tmp = &mut head_tmp[..head_dim];
    for head in heads.chunks_exact_mut(head_dim) {
        kernel.rmsnorm(tmp, head, weight, eps)?;
        head.copy_from_slice(tmp);
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "causal GQA helper accepts split Q/K/V, layer KV ring, position, dims, scale override, SWA, scratch, and output"
)]
fn run_gqa_causal_with_cache_scaled(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    layer_kv: &mut [f32],
    pos: usize,
    dims: GqaHeadDims,
    attn_scale_override: Option<f32>,
    sliding_window: Option<usize>,
    scores_scratch: &mut Vec<f32>,
    attn_out: &mut [f32],
) -> Result<(), K3Error> {
    let kv_dim = k.len();
    #[expect(
        clippy::cast_precision_loss,
        reason = "head_dim fits comfortably in f32"
    )]
    let scale = attn_scale_override.unwrap_or_else(|| 1.0_f32 / (dims.head_dim as f32).sqrt());

    let capacity_slots = layer_kv.len().checked_div(2 * kv_dim.max(1)).unwrap_or(0);
    if capacity_slots > 0 {
        let slot = pos % capacity_slots;
        let active_len = (pos + 1).min(capacity_slots);
        let ring_elems = capacity_slots * kv_dim;
        let (k_ring, v_ring) = layer_kv[..2 * ring_elems].split_at_mut(ring_elems);
        k_ring[slot * kv_dim..(slot + 1) * kv_dim].copy_from_slice(k);
        v_ring[slot * kv_dim..(slot + 1) * kv_dim].copy_from_slice(v);
        if let Some(win) = sliding_window.filter(|&w| w > 0 && w < active_len) {
            if pos < capacity_slots {
                let start = (pos + 1).saturating_sub(win);
                let win_len = active_len - start;
                gqa_causal_attention_f32(
                    attn_out,
                    q,
                    &k_ring[start * kv_dim..active_len * kv_dim],
                    &v_ring[start * kv_dim..active_len * kv_dim],
                    dims.n_heads_q,
                    dims.n_heads_kv,
                    dims.head_dim,
                    win_len,
                    scale,
                )?;
            } else {
                let win_len = win.min(capacity_slots);
                scores_scratch.resize(2 * win_len * kv_dim, 0.0);
                let (k_win, v_win) = scores_scratch.split_at_mut(win_len * kv_dim);
                let first_pos = pos + 1 - win_len;
                for (i, p) in (first_pos..=pos).enumerate() {
                    let s = p % capacity_slots;
                    k_win[i * kv_dim..(i + 1) * kv_dim]
                        .copy_from_slice(&k_ring[s * kv_dim..(s + 1) * kv_dim]);
                    v_win[i * kv_dim..(i + 1) * kv_dim]
                        .copy_from_slice(&v_ring[s * kv_dim..(s + 1) * kv_dim]);
                }
                gqa_causal_attention_f32(
                    attn_out,
                    q,
                    k_win,
                    v_win,
                    dims.n_heads_q,
                    dims.n_heads_kv,
                    dims.head_dim,
                    win_len,
                    scale,
                )?;
            }
        } else {
            gqa_causal_attention_f32(
                attn_out,
                q,
                &k_ring[..active_len * kv_dim],
                &v_ring[..active_len * kv_dim],
                dims.n_heads_q,
                dims.n_heads_kv,
                dims.head_dim,
                active_len,
                scale,
            )?;
        }
    } else {
        gqa_causal_attention_f32(
            attn_out,
            q,
            k,
            v,
            dims.n_heads_q,
            dims.n_heads_kv,
            dims.head_dim,
            1,
            scale,
        )?;
    }
    Ok(())
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

fn apply_attention_gate(
    attn_out: &mut [f32],
    gate_logits: &[f32],
    n_heads_q: usize,
    head_dim: usize,
) -> Result<(), K3Error> {
    let q_dim = n_heads_q * head_dim;
    if attn_out.len() != q_dim {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "attn_gate".to_owned(),
            offset: 0,
            byte_len: size_of_val(attn_out),
            buffer_len: size_of_val(gate_logits),
            reason: format!(
                "attn_out length {} != n_heads_q({n_heads_q}) * head_dim({head_dim})",
                attn_out.len()
            ),
        });
    }
    if gate_logits.len() == n_heads_q {
        for (h, &g_raw) in gate_logits.iter().enumerate() {
            let g = sigmoid_f32(g_raw);
            let head_slice = &mut attn_out[h * head_dim..(h + 1) * head_dim];
            for val in head_slice {
                *val *= g;
            }
        }
        return Ok(());
    }
    if gate_logits.len() == q_dim {
        for (dst, &g_raw) in attn_out.iter_mut().zip(gate_logits.iter()) {
            *dst *= sigmoid_f32(g_raw);
        }
        return Ok(());
    }
    Err(K3Error::TensorBoundsError {
        tensor_name: "attn_gate".to_owned(),
        offset: 0,
        byte_len: size_of_val(gate_logits),
        buffer_len: q_dim,
        reason: format!(
            "attn_gate len {} matches neither n_heads_q ({n_heads_q}) nor q_dim ({q_dim})",
            gate_logits.len()
        ),
    })
}

fn resolve_attn_gate_out_len(
    weights: &dyn ModelWeights,
    layer: usize,
    hidden_dim: usize,
    n_heads_q: usize,
    q_dim: usize,
) -> Result<Option<usize>, K3Error> {
    let g_g = format!("blk.{layer}.attn_gate.weight");
    let g_h1 = format!("model.layers.{layer}.self_attn.gate_proj.weight");
    let g_h2 = format!("model.layers.{layer}.self_attn.g_proj.weight");
    let Some(view) = resolve_optional_tensor(weights, &[&g_g, &g_h1, &g_h2])? else {
        return Ok(None);
    };
    let elems = view.num_elements();
    if hidden_dim > 0 && elems == hidden_dim * n_heads_q {
        Ok(Some(n_heads_q))
    } else if hidden_dim > 0 && elems == hidden_dim * q_dim {
        Ok(Some(q_dim))
    } else {
        Err(tensor_bounds_err(
            &view,
            format!(
                "attn_gate elements {elems} match neither hidden*n_heads_q ({}) nor hidden*q_dim ({})",
                hidden_dim * n_heads_q,
                hidden_dim * q_dim
            ),
        ))
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared GQA attention helper supports Granite scaling, LFM3 gate/SWA/rope_freqs, and Nemotron wo_b"
)]
pub(crate) fn run_dense_attention_sublayer_scaled(
    cache: Option<&CachedModelState>,
    spec: DenseAttnLayerSpec,
    layer: usize,
    pos: usize,
    seq_len: usize,
    hidden: &mut [f32],
    layer_kv: &mut [f32],
    weights: &dyn ModelWeights,
    attn_scale_override: Option<f32>,
    residual_scale: f32,
    scratch: &mut DenseScratch,
) -> Result<(), K3Error> {
    run_dense_attention_sublayer_with_rope_freqs(
        cache,
        spec,
        layer,
        pos,
        seq_len,
        hidden,
        layer_kv,
        weights,
        attn_scale_override,
        residual_scale,
        None,
        scratch,
    )
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "shared GQA attention branch computes output into scratch.proj_attn without adding residual"
)]
pub(crate) fn run_dense_attention_branch_sublayer(
    cache: Option<&CachedModelState>,
    spec: DenseAttnLayerSpec,
    layer: usize,
    pos: usize,
    seq_len: usize,
    hidden: &[f32],
    layer_kv: &mut [f32],
    weights: &dyn ModelWeights,
    attn_scale_override: Option<f32>,
    rope_inv_freq: Option<&[f32]>,
    scratch: &mut DenseScratch,
) -> Result<(), K3Error> {
    let hidden_dim = hidden.len();
    let attn_names = cached_dense_attn_layer_with(cache, layer, || {
        let attn_norm_gguf = format!("blk.{layer}.attn_norm.weight");
        let attn_norm_op = format!("blk.{layer}.operator_norm.weight");
        let attn_norm_hf = format!("model.layers.{layer}.input_layernorm.weight");
        let attn_norm_hf_op = format!("model.layers.{layer}.operator_norm.weight");
        let norm_w = cached_required_f32_with(
            cache,
            weights,
            &[
                &attn_norm_gguf,
                &attn_norm_op,
                &attn_norm_hf,
                &attn_norm_hf_op,
            ],
            hidden_dim,
        )?;
        let q_gguf = format!("blk.{layer}.attn_q.weight");
        let q_hf = format!("model.layers.{layer}.self_attn.q_proj.weight");
        let k_gguf = format!("blk.{layer}.attn_k.weight");
        let k_hf = format!("model.layers.{layer}.self_attn.k_proj.weight");
        let v_gguf = format!("blk.{layer}.attn_v.weight");
        let v_hf = format!("model.layers.{layer}.self_attn.v_proj.weight");
        let o_gguf = format!("blk.{layer}.attn_output.weight");
        let o_hf = format!("model.layers.{layer}.self_attn.o_proj.weight");
        Ok(Arc::new(DenseAttnLayerNames {
            norm_w,
            q: resolve_required_tensor(weights, &[&q_gguf, &q_hf])?
                .name()
                .to_owned(),
            k: resolve_required_tensor(weights, &[&k_gguf, &k_hf])?
                .name()
                .to_owned(),
            v: resolve_required_tensor(weights, &[&v_gguf, &v_hf])?
                .name()
                .to_owned(),
            o: resolve_required_tensor(weights, &[&o_gguf, &o_hf])?
                .name()
                .to_owned(),
        }))
    })?;

    let head_d_even = even_head_dim(spec.head_dim);
    let n_q = spec.n_heads_q.max(1);
    let n_kv = spec.n_heads_kv.max(1);
    let q_dim = n_q * head_d_even;
    let kv_dim = n_kv * head_d_even;
    scratch.resize_single(hidden_dim, q_dim, kv_dim, spec.ffn_dim.max(4), head_d_even);

    rmsnorm_standard(
        &mut scratch.norm_hidden,
        hidden,
        &attn_names.norm_w,
        spec.rms_eps,
    )?;

    scratch.prequant.reset();
    project_named_into_with_prequant(
        weights,
        &attn_names.q,
        &scratch.norm_hidden,
        &mut scratch.prequant,
        &mut scratch.q,
    )?;
    project_named_into_with_prequant(
        weights,
        &attn_names.k,
        &scratch.norm_hidden,
        &mut scratch.prequant,
        &mut scratch.k,
    )?;
    project_named_into_with_prequant(
        weights,
        &attn_names.v,
        &scratch.norm_hidden,
        &mut scratch.prequant,
        &mut scratch.v,
    )?;

    let gate_out_len = if spec.layer_flags.has_attn_gate() {
        resolve_attn_gate_out_len(weights, layer, hidden_dim, n_q, q_dim)?
    } else {
        None
    };
    if let Some(g_len) = gate_out_len {
        let g_g = format!("blk.{layer}.attn_gate.weight");
        let g_h1 = format!("model.layers.{layer}.self_attn.gate_proj.weight");
        let g_h2 = format!("model.layers.{layer}.self_attn.g_proj.weight");
        scratch.attn_gate.resize(g_len, 0.0);
        project_linear_into_with_prequant(
            weights,
            &[&g_g, &g_h1, &g_h2],
            &scratch.norm_hidden,
            &mut scratch.prequant,
            &mut scratch.attn_gate[..g_len],
        )?;
    }

    if spec.layer_flags.use_qkv_bias() {
        let qb_g = format!("blk.{layer}.attn_q.bias");
        let qb_h = format!("model.layers.{layer}.self_attn.q_proj.bias");
        let kb_g = format!("blk.{layer}.attn_k.bias");
        let kb_h = format!("model.layers.{layer}.self_attn.k_proj.bias");
        let vb_g = format!("blk.{layer}.attn_v.bias");
        let vb_h = format!("model.layers.{layer}.self_attn.v_proj.bias");
        add_bias_if_present_strict(cache, &mut scratch.q, weights, &[&qb_g, &qb_h])?;
        add_bias_if_present_strict(cache, &mut scratch.k, weights, &[&kb_g, &kb_h])?;
        add_bias_if_present_strict(cache, &mut scratch.v, weights, &[&vb_g, &vb_h])?;
    }

    if spec.layer_flags.use_qk_norm() {
        let qn_g = format!("blk.{layer}.attn_q_norm.weight");
        let qn_h = format!("model.layers.{layer}.self_attn.q_layernorm.weight");
        let kn_g = format!("blk.{layer}.attn_k_norm.weight");
        let kn_h = format!("model.layers.{layer}.self_attn.k_layernorm.weight");
        let q_norm_w = cached_required_f32_with(cache, weights, &[&qn_g, &qn_h], head_d_even)?;
        let k_norm_w = cached_required_f32_with(cache, weights, &[&kn_g, &kn_h], head_d_even)?;
        apply_per_head_standard_rmsnorm(
            &mut scratch.q,
            head_d_even,
            &q_norm_w,
            spec.rms_eps,
            &mut scratch.head_tmp,
        )?;
        apply_per_head_standard_rmsnorm(
            &mut scratch.k,
            head_d_even,
            &k_norm_w,
            spec.rms_eps,
            &mut scratch.head_tmp,
        )?;
    }

    if spec.use_rope {
        let rope_seq = seq_len.max(pos + 1);
        if let Some(inv_freq) = rope_inv_freq {
            apply_rope_with_inv_freq_and_layout(
                &mut scratch.q,
                head_d_even,
                head_d_even,
                spec.rope_type,
                pos,
                inv_freq,
            )?;
            apply_rope_with_inv_freq_and_layout(
                &mut scratch.k,
                head_d_even,
                head_d_even,
                spec.rope_type,
                pos,
                inv_freq,
            )?;
        } else {
            apply_rope_inplace_with_layout(
                &mut scratch.q,
                head_d_even,
                head_d_even,
                spec.rope_type,
                pos,
                rope_seq,
                spec.rope_theta,
                None,
            )?;
            apply_rope_inplace_with_layout(
                &mut scratch.k,
                head_d_even,
                head_d_even,
                spec.rope_type,
                pos,
                rope_seq,
                spec.rope_theta,
                None,
            )?;
        }
    }

    run_gqa_causal_with_cache_scaled(
        &scratch.q,
        &scratch.k,
        &scratch.v,
        layer_kv,
        pos,
        GqaHeadDims {
            n_heads_q: n_q,
            n_heads_kv: n_kv,
            head_dim: head_d_even,
        },
        attn_scale_override,
        spec.sliding_window,
        &mut scratch.attn_scores,
        &mut scratch.attn_out,
    )?;

    if let Some(g_len) = gate_out_len {
        apply_attention_gate(
            &mut scratch.attn_out[..q_dim],
            &scratch.attn_gate[..g_len],
            n_q,
            head_d_even,
        )?;
    }

    scratch.prequant.reset();
    project_named_into_with_prequant(
        weights,
        &attn_names.o,
        &scratch.attn_out,
        &mut scratch.prequant,
        &mut scratch.proj_attn,
    )?;
    if spec.layer_flags.has_o_bias() {
        let ob_g = format!("blk.{layer}.attn_output.bias");
        let ob_h = format!("model.layers.{layer}.self_attn.o_proj.bias");
        add_bias_if_present_strict(cache, &mut scratch.proj_attn, weights, &[&ob_g, &ob_h])?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared GQA attention helper applies branch delta scaled by residual_scale"
)]
pub(crate) fn run_dense_attention_sublayer_with_rope_freqs(
    cache: Option<&CachedModelState>,
    spec: DenseAttnLayerSpec,
    layer: usize,
    pos: usize,
    seq_len: usize,
    hidden: &mut [f32],
    layer_kv: &mut [f32],
    weights: &dyn ModelWeights,
    attn_scale_override: Option<f32>,
    residual_scale: f32,
    rope_inv_freq: Option<&[f32]>,
    scratch: &mut DenseScratch,
) -> Result<(), K3Error> {
    run_dense_attention_branch_sublayer(
        cache,
        spec,
        layer,
        pos,
        seq_len,
        hidden,
        layer_kv,
        weights,
        attn_scale_override,
        rope_inv_freq,
        scratch,
    )?;
    for (h, &r) in hidden.iter_mut().zip(scratch.proj_attn.iter()) {
        *h += r * residual_scale;
    }
    Ok(())
}

/// Batched multi-token prefill attention sublayer using `matmul_prequant_q8_parallel` for `Q, K, V, O`.
#[expect(
    clippy::too_many_arguments,
    reason = "batched GQA prefill executes Q/K/V/O GEMM and causal KV updates across M tokens"
)]
pub(crate) fn run_dense_attention_prefill_scaled(
    cache: Option<&CachedModelState>,
    spec: DenseAttnLayerSpec,
    layer: usize,
    start_pos: usize,
    seq_len: usize,
    hidden_dim: usize,
    h_seq: &mut [f32],
    layer_kv: &mut [f32],
    weights: &dyn ModelWeights,
    attn_scale_override: Option<f32>,
    residual_scale: f32,
    scratch: &mut DenseScratch,
) -> Result<(), K3Error> {
    run_dense_attention_prefill_with_rope_freqs(
        cache,
        spec,
        layer,
        start_pos,
        seq_len,
        hidden_dim,
        h_seq,
        layer_kv,
        weights,
        attn_scale_override,
        residual_scale,
        None,
        scratch,
    )
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "batched GQA prefill branch computes output into scratch.proj_attn without adding residual"
)]
pub(crate) fn run_dense_attention_branch_prefill(
    cache: Option<&CachedModelState>,
    spec: DenseAttnLayerSpec,
    layer: usize,
    start_pos: usize,
    seq_len: usize,
    hidden_dim: usize,
    h_seq: &[f32],
    layer_kv: &mut [f32],
    weights: &dyn ModelWeights,
    attn_scale_override: Option<f32>,
    rope_inv_freq: Option<&[f32]>,
    scratch: &mut DenseScratch,
) -> Result<(), K3Error> {
    let end_pos = start_pos + seq_len;
    let head_d_even = even_head_dim(spec.head_dim);
    let n_q = spec.n_heads_q.max(1);
    let n_kv = spec.n_heads_kv.max(1);
    let q_dim = n_q * head_d_even;
    let kv_dim = n_kv * head_d_even;
    scratch.resize_batch(
        seq_len,
        hidden_dim,
        q_dim,
        kv_dim,
        spec.ffn_dim.max(4),
        head_d_even,
    );

    let attn_norm_gguf = format!("blk.{layer}.attn_norm.weight");
    let attn_norm_op = format!("blk.{layer}.operator_norm.weight");
    let attn_norm_hf = format!("model.layers.{layer}.input_layernorm.weight");
    let attn_norm_hf_op = format!("model.layers.{layer}.operator_norm.weight");
    let attn_norm_w = cached_required_f32_with(
        cache,
        weights,
        &[
            &attn_norm_gguf,
            &attn_norm_op,
            &attn_norm_hf,
            &attn_norm_hf_op,
        ],
        hidden_dim,
    )?;
    for t in 0..seq_len {
        rmsnorm_standard(
            &mut scratch.norm_hidden[t * hidden_dim..(t + 1) * hidden_dim],
            &h_seq[t * hidden_dim..(t + 1) * hidden_dim],
            &attn_norm_w,
            spec.rms_eps,
        )?;
    }

    let q_gguf = format!("blk.{layer}.attn_q.weight");
    let q_hf = format!("model.layers.{layer}.self_attn.q_proj.weight");
    let k_gguf = format!("blk.{layer}.attn_k.weight");
    let k_hf = format!("model.layers.{layer}.self_attn.k_proj.weight");
    let v_gguf = format!("blk.{layer}.attn_v.weight");
    let v_hf = format!("model.layers.{layer}.self_attn.v_proj.weight");
    let o_gguf = format!("blk.{layer}.attn_output.weight");
    let o_hf = format!("model.layers.{layer}.self_attn.o_proj.weight");

    scratch.prequant.reset();
    matmul_linear_batch_strict_with_prequant(
        weights,
        &[&q_gguf, &q_hf],
        &scratch.norm_hidden,
        seq_len,
        hidden_dim,
        q_dim,
        &mut scratch.prequant,
        &mut scratch.q,
    )?;
    matmul_linear_batch_strict_with_prequant(
        weights,
        &[&k_gguf, &k_hf],
        &scratch.norm_hidden,
        seq_len,
        hidden_dim,
        kv_dim,
        &mut scratch.prequant,
        &mut scratch.k,
    )?;
    matmul_linear_batch_strict_with_prequant(
        weights,
        &[&v_gguf, &v_hf],
        &scratch.norm_hidden,
        seq_len,
        hidden_dim,
        kv_dim,
        &mut scratch.prequant,
        &mut scratch.v,
    )?;

    let gate_out_len = if spec.layer_flags.has_attn_gate() {
        resolve_attn_gate_out_len(weights, layer, hidden_dim, n_q, q_dim)?
    } else {
        None
    };
    if let Some(g_len) = gate_out_len {
        let g_g = format!("blk.{layer}.attn_gate.weight");
        let g_h1 = format!("model.layers.{layer}.self_attn.gate_proj.weight");
        let g_h2 = format!("model.layers.{layer}.self_attn.g_proj.weight");
        scratch.attn_gate.resize(seq_len * g_len, 0.0);
        matmul_linear_batch_strict_with_prequant(
            weights,
            &[&g_g, &g_h1, &g_h2],
            &scratch.norm_hidden,
            seq_len,
            hidden_dim,
            g_len,
            &mut scratch.prequant,
            &mut scratch.attn_gate[..seq_len * g_len],
        )?;
    }

    if spec.layer_flags.use_qkv_bias() {
        let qb_g = format!("blk.{layer}.attn_q.bias");
        let qb_h = format!("model.layers.{layer}.self_attn.q_proj.bias");
        let kb_g = format!("blk.{layer}.attn_k.bias");
        let kb_h = format!("model.layers.{layer}.self_attn.k_proj.bias");
        let vb_g = format!("blk.{layer}.attn_v.bias");
        let vb_h = format!("model.layers.{layer}.self_attn.v_proj.bias");
        add_optional_bias_batch(
            cache,
            &mut scratch.q,
            seq_len,
            q_dim,
            weights,
            &[&qb_g, &qb_h],
        )?;
        add_optional_bias_batch(
            cache,
            &mut scratch.k,
            seq_len,
            kv_dim,
            weights,
            &[&kb_g, &kb_h],
        )?;
        add_optional_bias_batch(
            cache,
            &mut scratch.v,
            seq_len,
            kv_dim,
            weights,
            &[&vb_g, &vb_h],
        )?;
    }

    let qk_norm_weights = if spec.layer_flags.use_qk_norm() {
        let qn_g = format!("blk.{layer}.attn_q_norm.weight");
        let qn_h = format!("model.layers.{layer}.self_attn.q_layernorm.weight");
        let kn_g = format!("blk.{layer}.attn_k_norm.weight");
        let kn_h = format!("model.layers.{layer}.self_attn.k_layernorm.weight");
        Some((
            cached_required_f32_with(cache, weights, &[&qn_g, &qn_h], head_d_even)?,
            cached_required_f32_with(cache, weights, &[&kn_g, &kn_h], head_d_even)?,
        ))
    } else {
        None
    };

    for t in 0..seq_len {
        let pos = start_pos + t;
        let q_tok = &mut scratch.q[t * q_dim..(t + 1) * q_dim];
        let k_tok = &mut scratch.k[t * kv_dim..(t + 1) * kv_dim];
        if let Some((qn_w, kn_w)) = qk_norm_weights.as_ref() {
            apply_per_head_standard_rmsnorm(
                q_tok,
                head_d_even,
                qn_w,
                spec.rms_eps,
                &mut scratch.head_tmp,
            )?;
            apply_per_head_standard_rmsnorm(
                k_tok,
                head_d_even,
                kn_w,
                spec.rms_eps,
                &mut scratch.head_tmp,
            )?;
        }
        if spec.use_rope {
            if let Some(inv_freq) = rope_inv_freq {
                apply_rope_with_inv_freq_and_layout(
                    q_tok,
                    head_d_even,
                    head_d_even,
                    spec.rope_type,
                    pos,
                    inv_freq,
                )?;
                apply_rope_with_inv_freq_and_layout(
                    k_tok,
                    head_d_even,
                    head_d_even,
                    spec.rope_type,
                    pos,
                    inv_freq,
                )?;
            } else {
                apply_rope_inplace_with_layout(
                    q_tok,
                    head_d_even,
                    head_d_even,
                    spec.rope_type,
                    pos,
                    end_pos,
                    spec.rope_theta,
                    None,
                )?;
                apply_rope_inplace_with_layout(
                    k_tok,
                    head_d_even,
                    head_d_even,
                    spec.rope_type,
                    pos,
                    end_pos,
                    spec.rope_theta,
                    None,
                )?;
            }
        }
    }

    let capacity_slots = layer_kv.len().checked_div(2 * kv_dim.max(1)).unwrap_or(0);
    if capacity_slots > 0 && end_pos <= capacity_slots {
        let ring_elems = capacity_slots * kv_dim;
        let (k_ring, v_ring) = layer_kv[..2 * ring_elems].split_at_mut(ring_elems);
        k_ring[start_pos * kv_dim..end_pos * kv_dim].copy_from_slice(&scratch.k);
        v_ring[start_pos * kv_dim..end_pos * kv_dim].copy_from_slice(&scratch.v);
        #[expect(
            clippy::cast_precision_loss,
            reason = "head_dim fits comfortably in f32"
        )]
        let scale = attn_scale_override.unwrap_or_else(|| 1.0_f32 / (head_d_even as f32).sqrt());
        let mask_cfg =
            AttentionMaskConfig::causal(start_pos, scale).with_sliding_window(spec.sliding_window);
        scratch.attn_scores.resize(seq_len * end_pos, 0.0);
        gqa_causal_attention_prefill_f32(
            &mut scratch.attn_out,
            &scratch.q,
            &k_ring[..end_pos * kv_dim],
            &v_ring[..end_pos * kv_dim],
            seq_len,
            n_q,
            n_kv,
            head_d_even,
            end_pos,
            mask_cfg,
            &mut scratch.attn_scores,
        )?;
    } else {
        for t in 0..seq_len {
            let pos = start_pos + t;
            let q_tok = &scratch.q[t * q_dim..(t + 1) * q_dim];
            let k_tok = &scratch.k[t * kv_dim..(t + 1) * kv_dim];
            let v_tok = &scratch.v[t * kv_dim..(t + 1) * kv_dim];
            run_gqa_causal_with_cache_scaled(
                q_tok,
                k_tok,
                v_tok,
                layer_kv,
                pos,
                GqaHeadDims {
                    n_heads_q: n_q,
                    n_heads_kv: n_kv,
                    head_dim: head_d_even,
                },
                attn_scale_override,
                spec.sliding_window,
                &mut scratch.attn_scores,
                &mut scratch.attn_out[t * q_dim..(t + 1) * q_dim],
            )?;
        }
    }

    if let Some(g_len) = gate_out_len {
        for t in 0..seq_len {
            apply_attention_gate(
                &mut scratch.attn_out[t * q_dim..(t + 1) * q_dim],
                &scratch.attn_gate[t * g_len..(t + 1) * g_len],
                n_q,
                head_d_even,
            )?;
        }
    }

    scratch.prequant.reset();
    matmul_linear_batch_strict_with_prequant(
        weights,
        &[&o_gguf, &o_hf],
        &scratch.attn_out,
        seq_len,
        q_dim,
        hidden_dim,
        &mut scratch.prequant,
        &mut scratch.proj_attn,
    )?;
    if spec.layer_flags.has_o_bias() {
        let ob_g = format!("blk.{layer}.attn_output.bias");
        let ob_h = format!("model.layers.{layer}.self_attn.o_proj.bias");
        add_optional_bias_batch(
            cache,
            &mut scratch.proj_attn,
            seq_len,
            hidden_dim,
            weights,
            &[&ob_g, &ob_h],
        )?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "batched GQA prefill helper applies branch delta scaled by residual_scale"
)]
pub(crate) fn run_dense_attention_prefill_with_rope_freqs(
    cache: Option<&CachedModelState>,
    spec: DenseAttnLayerSpec,
    layer: usize,
    start_pos: usize,
    seq_len: usize,
    hidden_dim: usize,
    h_seq: &mut [f32],
    layer_kv: &mut [f32],
    weights: &dyn ModelWeights,
    attn_scale_override: Option<f32>,
    residual_scale: f32,
    rope_inv_freq: Option<&[f32]>,
    scratch: &mut DenseScratch,
) -> Result<(), K3Error> {
    run_dense_attention_branch_prefill(
        cache,
        spec,
        layer,
        start_pos,
        seq_len,
        hidden_dim,
        h_seq,
        layer_kv,
        weights,
        attn_scale_override,
        rope_inv_freq,
        scratch,
    )?;
    for (h, &r) in h_seq.iter_mut().zip(scratch.proj_attn.iter()) {
        *h += r * residual_scale;
    }
    Ok(())
}

/// Evaluates a single-token dense `SwiGLU` FFN into `scratch.ffn_out`, sharing `PreQuantizedInput`
/// across `gate` and `up` projections with zero heap allocations.
pub(crate) fn run_dense_swiglu_ffn_cached(
    cache: Option<&CachedModelState>,
    layer: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    norm_ffn_in: &[f32],
    weights: &dyn ModelWeights,
    scratch: &mut DenseScratch,
) -> Result<(), K3Error> {
    let w_dim = ffn_dim.max(4);
    scratch.gate.resize(w_dim, 0.0);
    scratch.up.resize(w_dim, 0.0);
    scratch.act.resize(w_dim, 0.0);
    scratch.ffn_out.resize(hidden_dim, 0.0);

    let ffn_names = cached_dense_ffn_layer_with(cache, layer, || {
        let gate_g = format!("blk.{layer}.ffn_gate.weight");
        let gate_h = format!("model.layers.{layer}.mlp.gate_proj.weight");
        let gate_h2 = format!("model.layers.{layer}.feed_forward.w1.weight");
        let up_g = format!("blk.{layer}.ffn_up.weight");
        let up_h = format!("model.layers.{layer}.mlp.up_proj.weight");
        let up_h2 = format!("model.layers.{layer}.feed_forward.w3.weight");
        let down_g = format!("blk.{layer}.ffn_down.weight");
        let down_h = format!("model.layers.{layer}.mlp.down_proj.weight");
        let down_h2 = format!("model.layers.{layer}.feed_forward.w2.weight");
        Ok(Arc::new(DenseFfnLayerNames {
            gate: resolve_required_tensor(weights, &[&gate_g, &gate_h, &gate_h2])?
                .name()
                .to_owned(),
            up: resolve_required_tensor(weights, &[&up_g, &up_h, &up_h2])?
                .name()
                .to_owned(),
            down: resolve_required_tensor(weights, &[&down_g, &down_h, &down_h2])?
                .name()
                .to_owned(),
        }))
    })?;

    scratch.prequant.reset();
    project_named_into_with_prequant(
        weights,
        &ffn_names.gate,
        norm_ffn_in,
        &mut scratch.prequant,
        &mut scratch.gate[..w_dim],
    )?;
    project_named_into_with_prequant(
        weights,
        &ffn_names.up,
        norm_ffn_in,
        &mut scratch.prequant,
        &mut scratch.up[..w_dim],
    )?;
    swiglu_f32(
        &mut scratch.act[..w_dim],
        &scratch.gate[..w_dim],
        &scratch.up[..w_dim],
    )?;
    scratch.prequant.reset();
    project_named_into_with_prequant(
        weights,
        &ffn_names.down,
        &scratch.act[..w_dim],
        &mut scratch.prequant,
        &mut scratch.ffn_out[..hidden_dim],
    )
}

pub(crate) fn run_dense_swiglu_ffn_into(
    layer: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    norm_ffn_in: &[f32],
    weights: &dyn ModelWeights,
    scratch: &mut DenseScratch,
) -> Result<(), K3Error> {
    run_dense_swiglu_ffn_cached(
        None,
        layer,
        hidden_dim,
        ffn_dim,
        norm_ffn_in,
        weights,
        scratch,
    )
}

/// Batched multi-token dense `SwiGLU` FFN sharing `PreQuantizedInput` across `gate` and `up`.
pub(crate) fn run_dense_swiglu_ffn_prefill(
    layer: usize,
    seq_len: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    norm_ffn_seq: &[f32],
    weights: &dyn ModelWeights,
    scratch: &mut DenseScratch,
) -> Result<(), K3Error> {
    let w_dim = ffn_dim.max(4);
    scratch.gate.resize(seq_len * w_dim, 0.0);
    scratch.up.resize(seq_len * w_dim, 0.0);
    scratch.act.resize(seq_len * w_dim, 0.0);
    scratch.ffn_out.resize(seq_len * hidden_dim, 0.0);

    let gate_g = format!("blk.{layer}.ffn_gate.weight");
    let gate_h = format!("model.layers.{layer}.mlp.gate_proj.weight");
    let gate_h2 = format!("model.layers.{layer}.feed_forward.w1.weight");
    let up_g = format!("blk.{layer}.ffn_up.weight");
    let up_h = format!("model.layers.{layer}.mlp.up_proj.weight");
    let up_h2 = format!("model.layers.{layer}.feed_forward.w3.weight");
    let down_g = format!("blk.{layer}.ffn_down.weight");
    let down_h = format!("model.layers.{layer}.mlp.down_proj.weight");
    let down_h2 = format!("model.layers.{layer}.feed_forward.w2.weight");

    scratch.prequant.reset();
    matmul_linear_batch_strict_with_prequant(
        weights,
        &[&gate_g, &gate_h, &gate_h2],
        norm_ffn_seq,
        seq_len,
        hidden_dim,
        w_dim,
        &mut scratch.prequant,
        &mut scratch.gate[..seq_len * w_dim],
    )?;
    matmul_linear_batch_strict_with_prequant(
        weights,
        &[&up_g, &up_h, &up_h2],
        norm_ffn_seq,
        seq_len,
        hidden_dim,
        w_dim,
        &mut scratch.prequant,
        &mut scratch.up[..seq_len * w_dim],
    )?;
    swiglu_f32(
        &mut scratch.act[..seq_len * w_dim],
        &scratch.gate[..seq_len * w_dim],
        &scratch.up[..seq_len * w_dim],
    )?;
    scratch.prequant.reset();
    matmul_linear_batch_strict_with_prequant(
        weights,
        &[&down_g, &down_h, &down_h2],
        &scratch.act[..seq_len * w_dim],
        seq_len,
        w_dim,
        hidden_dim,
        &mut scratch.prequant,
        &mut scratch.ffn_out[..seq_len * hidden_dim],
    )
}

#[inline]
pub(crate) fn relu_squared_inplace(vals: &mut [f32]) {
    for v in vals {
        let r = v.max(0.0_f32);
        *v = r * r;
    }
}

/// Evaluates an ungated `relu(x)^2` MLP block (`ffn_up` -> optional bias -> `relu^2` -> `ffn_down`
/// -> optional bias) across `seq_len` tokens (`Nemotron-H` dense MLP).
#[expect(
    clippy::too_many_arguments,
    reason = "shared single-token and batched ReLU^2 MLP helper"
)]
pub(crate) fn run_dense_relu2_ffn_batch(
    cache: Option<&CachedModelState>,
    layer: usize,
    seq_len: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    norm_ffn_seq: &[f32],
    weights: &dyn ModelWeights,
    scratch: &mut DenseScratch,
) -> Result<(), K3Error> {
    let w_dim = ffn_dim.max(1);
    scratch.up.resize(seq_len * w_dim, 0.0);
    scratch.ffn_out.resize(seq_len * hidden_dim, 0.0);

    let up_g = format!("blk.{layer}.ffn_up.weight");
    let up_h = format!("model.layers.{layer}.mlp.up_proj.weight");
    let up_b = format!("backbone.layers.{layer}.mixer.up_proj.weight");
    let down_g = format!("blk.{layer}.ffn_down.weight");
    let down_h = format!("model.layers.{layer}.mlp.down_proj.weight");
    let down_b = format!("backbone.layers.{layer}.mixer.down_proj.weight");

    scratch.prequant.reset();
    matmul_linear_batch_strict_with_prequant(
        weights,
        &[&up_g, &up_h, &up_b],
        norm_ffn_seq,
        seq_len,
        hidden_dim,
        w_dim,
        &mut scratch.prequant,
        &mut scratch.up[..seq_len * w_dim],
    )?;

    let bias_up_g = format!("blk.{layer}.ffn_up.bias");
    let bias_up_h = format!("model.layers.{layer}.mlp.up_proj.bias");
    add_optional_bias_batch(
        cache,
        &mut scratch.up[..seq_len * w_dim],
        seq_len,
        w_dim,
        weights,
        &[&bias_up_g, &bias_up_h],
    )?;

    relu_squared_inplace(&mut scratch.up[..seq_len * w_dim]);

    scratch.prequant.reset();
    matmul_linear_batch_strict_with_prequant(
        weights,
        &[&down_g, &down_h, &down_b],
        &scratch.up[..seq_len * w_dim],
        seq_len,
        w_dim,
        hidden_dim,
        &mut scratch.prequant,
        &mut scratch.ffn_out[..seq_len * hidden_dim],
    )?;

    let bias_down_g = format!("blk.{layer}.ffn_down.bias");
    let bias_down_h = format!("model.layers.{layer}.mlp.down_proj.bias");
    add_optional_bias_batch(
        cache,
        &mut scratch.ffn_out[..seq_len * hidden_dim],
        seq_len,
        hidden_dim,
        weights,
        &[&bias_down_g, &bias_down_h],
    )
}

/// Selects the top-`k` experts deterministically from `router_logits` with ascending index
/// tie-breaking, returning `(expert_idx, gating_weight)` pairs.
#[must_use]
pub fn select_top_k_experts(
    router_logits: &[f32],
    top_k: usize,
    normalize: bool,
) -> Vec<(usize, f32)> {
    if router_logits.is_empty() || top_k == 0 {
        return Vec::new();
    }

    let max_logit = router_logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);

    let mut probs = Vec::with_capacity(router_logits.len());
    let mut sum_exp = 0.0_f32;
    for &logit in router_logits {
        let e = if logit.is_finite() && max_logit.is_finite() {
            (logit - max_logit).exp()
        } else {
            0.0_f32
        };
        probs.push(e);
        sum_exp += e;
    }

    if sum_exp > 0.0_f32 && sum_exp.is_finite() {
        for p in &mut probs {
            *p /= sum_exp;
        }
    } else {
        #[expect(
            clippy::cast_precision_loss,
            reason = "expert count fits comfortably in f32"
        )]
        let uniform = 1.0_f32 / (router_logits.len() as f32);
        probs.fill(uniform);
    }

    let mut ranked: Vec<(usize, f32, f32)> = router_logits
        .iter()
        .copied()
        .zip(probs)
        .enumerate()
        .map(|(idx, (logit, prob))| {
            let finite_logit = if logit.is_finite() {
                logit
            } else {
                f32::NEG_INFINITY
            };
            (idx, finite_logit, prob)
        })
        .collect();

    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let k = top_k.min(ranked.len());
    let mut selected: Vec<(usize, f32)> = ranked
        .into_iter()
        .take(k)
        .map(|(idx, _, prob)| (idx, prob))
        .collect();

    if normalize {
        let selected_sum: f32 = selected.iter().map(|&(_, w)| w).sum();
        if selected_sum > 0.0_f32 && selected_sum.is_finite() {
            for (_, w) in &mut selected {
                *w /= selected_sum;
            }
        } else {
            #[expect(clippy::cast_precision_loss, reason = "top_k fits comfortably in f32")]
            let uniform = 1.0_f32 / (k as f32);
            for (_, w) in &mut selected {
                *w = uniform;
            }
        }
    }

    selected
}

/// Selects top-`k` experts using sigmoid probabilities (`sigmoid(logit)`), optional
/// `exp_probs_b` bias added strictly for ranking, optional weight normalization, and
/// `routed_scaling_factor` multiplier (`Nemotron-H MoE`).
#[must_use]
pub(crate) fn select_top_k_experts_sigmoid(
    router_logits: &[f32],
    router_bias: Option<&[f32]>,
    top_k: usize,
    normalize: bool,
    routed_scaling_factor: f32,
) -> Vec<(usize, f32)> {
    if router_logits.is_empty() || top_k == 0 {
        return Vec::new();
    }
    let probs: Vec<f32> = router_logits
        .iter()
        .map(|&l| if l.is_finite() { sigmoid_f32(l) } else { 0.0 })
        .collect();
    let mut ranked: Vec<(usize, f32, f32)> = probs
        .iter()
        .copied()
        .enumerate()
        .map(|(idx, p)| {
            let b = router_bias
                .and_then(|bias| bias.get(idx))
                .copied()
                .unwrap_or(0.0);
            let score = if router_logits[idx].is_finite() {
                p + if b.is_finite() { b } else { 0.0 }
            } else {
                f32::NEG_INFINITY
            };
            (idx, score, p)
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let k = top_k.min(ranked.len());
    let mut selected: Vec<(usize, f32)> = ranked
        .into_iter()
        .take(k)
        .map(|(idx, _, prob)| (idx, prob))
        .collect();

    if normalize {
        let sum: f32 = selected.iter().map(|&(_, w)| w).sum();
        if sum > 0.0 && sum.is_finite() {
            for (_, w) in &mut selected {
                *w /= sum;
            }
        } else {
            #[expect(clippy::cast_precision_loss, reason = "top_k fits comfortably in f32")]
            let uniform = 1.0_f32 / (k as f32);
            for (_, w) in &mut selected {
                *w = uniform;
            }
        }
    }
    if (routed_scaling_factor - 1.0).abs() > f32::EPSILON {
        for (_, w) in &mut selected {
            *w *= routed_scaling_factor;
        }
    }
    selected
}

fn select_experts_with_optional_bias(
    router_logits: &[f32],
    router_bias: Option<&[f32]>,
    top_k: usize,
) -> Vec<(usize, f32)> {
    let Some(bias) = router_bias else {
        return select_top_k_experts(router_logits, top_k, true);
    };
    let n = router_logits.len();
    if n == 0 || top_k == 0 {
        return Vec::new();
    }
    let biased: Vec<f32> = router_logits
        .iter()
        .enumerate()
        .map(|(idx, &l)| l + bias.get(idx).copied().unwrap_or(0.0))
        .collect();
    let chosen = select_top_k_experts(&biased, top_k, false);
    let max_logit = router_logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    let probs: Vec<f32> = router_logits
        .iter()
        .map(|&l| {
            if l.is_finite() && max_logit.is_finite() {
                (l - max_logit).exp()
            } else {
                0.0
            }
        })
        .collect();
    let sum_probs: f32 = probs.iter().sum();
    let mut out: Vec<(usize, f32)> = chosen
        .into_iter()
        .map(|(idx, _)| {
            let p = if sum_probs > 0.0 && sum_probs.is_finite() {
                probs[idx] / sum_probs
            } else {
                0.0
            };
            (idx, p)
        })
        .collect();
    let sel_sum: f32 = out.iter().map(|&(_, w)| w).sum();
    if sel_sum > 0.0 && sel_sum.is_finite() {
        for (_, w) in &mut out {
            *w /= sel_sum;
        }
    } else {
        #[expect(clippy::cast_precision_loss, reason = "top_k fits comfortably in f32")]
        let uniform = 1.0_f32 / (out.len().max(1) as f32);
        for (_, w) in &mut out {
            *w = uniform;
        }
    }
    out
}

fn run_single_swiglu_expert_into(
    expert_gate: &TensorView<'_>,
    expert_up: &TensorView<'_>,
    expert_down: &TensorView<'_>,
    norm_ffn_in: &[f32],
    expert_ffn_dim: usize,
    scratch: &mut DenseScratch,
) -> Result<(), K3Error> {
    let hidden_dim = norm_ffn_in.len();
    let gate_elems = expert_gate.num_elements();
    let eff_ffn = if gate_elems > 0 && hidden_dim > 0 && gate_elems % hidden_dim == 0 {
        gate_elems / hidden_dim
    } else {
        return Err(tensor_bounds_err(
            expert_gate,
            format!(
                "expert gate elements {gate_elems} incompatible with hidden_dim {hidden_dim} (expected expert_ffn_dim={expert_ffn_dim})"
            ),
        ));
    };
    scratch.gate.resize(eff_ffn, 0.0);
    scratch.up.resize(eff_ffn, 0.0);
    scratch.act.resize(eff_ffn, 0.0);
    scratch.expert_out.resize(hidden_dim, 0.0);

    scratch
        .prequant
        .matvec(&mut scratch.gate[..eff_ffn], expert_gate, norm_ffn_in)?;
    scratch
        .prequant
        .matvec(&mut scratch.up[..eff_ffn], expert_up, norm_ffn_in)?;
    swiglu_f32(
        &mut scratch.act[..eff_ffn],
        &scratch.gate[..eff_ffn],
        &scratch.up[..eff_ffn],
    )?;
    matvec_any(
        &mut scratch.expert_out[..hidden_dim],
        expert_down,
        &scratch.act[..eff_ffn],
    )
}

fn resolve_expert_views(
    weights: &dyn ModelWeights,
    layer: usize,
    expert_idx: usize,
    eff_experts: usize,
    layout: MoeExpertLayout,
) -> Result<(Option<TensorView<'_>>, TensorView<'_>, TensorView<'_>), K3Error> {
    let gate_stack = format!("blk.{layer}.ffn_gate_exps.weight");
    let up_stack = format!("blk.{layer}.ffn_up_exps.weight");
    let down_stack = format!("blk.{layer}.ffn_down_exps.weight");
    match layout {
        MoeExpertLayout::SwigluStandard => {
            let gate_view = resolve_expert_matrix_strict(
                weights,
                &[&gate_stack],
                &[
                    &format!("blk.{layer}.ffn_gate_exps.{expert_idx}.weight"),
                    &format!(
                        "model.layers.{layer}.block_sparse_moe.experts.{expert_idx}.w1.weight"
                    ),
                    &format!("model.layers.{layer}.feed_forward.experts.{expert_idx}.w1.weight"),
                ],
                expert_idx,
                eff_experts,
            )?;
            let up_view = resolve_expert_matrix_strict(
                weights,
                &[&up_stack],
                &[
                    &format!("blk.{layer}.ffn_up_exps.{expert_idx}.weight"),
                    &format!(
                        "model.layers.{layer}.block_sparse_moe.experts.{expert_idx}.w3.weight"
                    ),
                    &format!("model.layers.{layer}.feed_forward.experts.{expert_idx}.w3.weight"),
                ],
                expert_idx,
                eff_experts,
            )?;
            let down_view = resolve_expert_matrix_strict(
                weights,
                &[&down_stack],
                &[
                    &format!("blk.{layer}.ffn_down_exps.{expert_idx}.weight"),
                    &format!(
                        "model.layers.{layer}.block_sparse_moe.experts.{expert_idx}.w2.weight"
                    ),
                    &format!("model.layers.{layer}.feed_forward.experts.{expert_idx}.w2.weight"),
                ],
                expert_idx,
                eff_experts,
            )?;
            Ok((Some(gate_view), up_view, down_view))
        }
        MoeExpertLayout::NemotronOptionalGate => {
            let up_view = resolve_expert_matrix_strict(
                weights,
                &[&up_stack],
                &[
                    &format!("blk.{layer}.ffn_up_exps.{expert_idx}.weight"),
                    &format!("model.layers.{layer}.mlp.experts.{expert_idx}.up_proj.weight"),
                ],
                expert_idx,
                eff_experts,
            )?;
            let down_view = resolve_expert_matrix_strict(
                weights,
                &[&down_stack],
                &[
                    &format!("blk.{layer}.ffn_down_exps.{expert_idx}.weight"),
                    &format!("model.layers.{layer}.mlp.experts.{expert_idx}.down_proj.weight"),
                ],
                expert_idx,
                eff_experts,
            )?;
            let gate_idx_gguf = format!("blk.{layer}.ffn_gate_exps.{expert_idx}.weight");
            let gate_idx_hf =
                format!("model.layers.{layer}.mlp.experts.{expert_idx}.gate_proj.weight");
            let gate_view = if weights.contains_tensor(&gate_stack)
                || has_any_tensor(weights, &[&gate_idx_gguf, &gate_idx_hf])
            {
                Some(resolve_expert_matrix_strict(
                    weights,
                    &[&gate_stack],
                    &[&gate_idx_gguf, &gate_idx_hf],
                    expert_idx,
                    eff_experts,
                )?)
            } else {
                None
            };
            Ok((gate_view, up_view, down_view))
        }
    }
}

fn infer_expert_ffn_dim(
    view: &TensorView<'_>,
    moe_dim: usize,
    fallback_dim: usize,
) -> Result<usize, K3Error> {
    let shape = view.shape();
    if shape.len() == 2 {
        if shape[0] == moe_dim && shape[1] > 0 {
            return Ok(shape[1]);
        }
        if shape[1] == moe_dim && shape[0] > 0 {
            return Ok(shape[0]);
        }
        return Err(tensor_bounds_err(
            view,
            format!(
                "expert projection shape [{}, {}] incompatible with moe_dim {moe_dim}",
                shape[0], shape[1]
            ),
        ));
    }
    let elems = view.num_elements();
    if elems > 0 && moe_dim > 0 && elems % moe_dim == 0 {
        return Ok(elems / moe_dim);
    }
    Err(tensor_bounds_err(
        view,
        format!(
            "expert projection elements {elems} incompatible with moe_dim {moe_dim} (expected expert_ffn_dim={fallback_dim})"
        ),
    ))
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum MoeRoutingMode {
    Softmax {
        top_k: usize,
    },
    Sigmoid {
        top_k: usize,
        normalize_weights: bool,
        routed_scaling_factor: f32,
    },
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum MoeExpertLayout {
    SwigluStandard,
    NemotronOptionalGate,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct MoeExpertBatchSpec {
    pub(crate) layer: usize,
    pub(crate) moe_dim: usize,
    pub(crate) eff_experts: usize,
    pub(crate) expert_ffn_dim: usize,
    pub(crate) layout: MoeExpertLayout,
}

pub(crate) type ExpertBucket = Vec<(usize, f32)>;

pub(crate) fn route_tokens_into_buckets(
    router_logits: &[f32],
    seq_len: usize,
    eff_experts: usize,
    bias_opt: Option<&[f32]>,
    routing: MoeRoutingMode,
) -> Vec<ExpertBucket> {
    let mut buckets = vec![Vec::new(); eff_experts];
    for tok_idx in 0..seq_len {
        let tok_logits = &router_logits[tok_idx * eff_experts..(tok_idx + 1) * eff_experts];
        let selected = match routing {
            MoeRoutingMode::Softmax { top_k } => {
                select_experts_with_optional_bias(tok_logits, bias_opt, top_k.min(eff_experts))
            }
            MoeRoutingMode::Sigmoid {
                top_k,
                normalize_weights,
                routed_scaling_factor,
            } => select_top_k_experts_sigmoid(
                tok_logits,
                bias_opt,
                top_k.min(eff_experts),
                normalize_weights,
                routed_scaling_factor,
            ),
        };
        for (expert_idx, gate_weight) in selected {
            if expert_idx < eff_experts {
                buckets[expert_idx].push((tok_idx, gate_weight));
            }
        }
    }
    buckets
}

pub(crate) fn run_bucketed_moe_experts_batch(
    weights: &dyn ModelWeights,
    spec: MoeExpertBatchSpec,
    moe_in: &[f32],
    buckets: &[ExpertBucket],
    moe_out: &mut [f32],
    scratch: &mut DenseScratch,
) -> Result<(), K3Error> {
    let moe_dim = spec.moe_dim;
    for (expert_idx, bucket) in buckets.iter().enumerate() {
        if bucket.is_empty() {
            continue;
        }
        let m_e = bucket.len();
        let (gate_view_opt, up_view, down_view) = resolve_expert_views(
            weights,
            spec.layer,
            expert_idx,
            spec.eff_experts,
            spec.layout,
        )?;
        let eff_exp_ffn = infer_expert_ffn_dim(&up_view, moe_dim, spec.expert_ffn_dim)?;
        validate_projection_view(&up_view, eff_exp_ffn, moe_dim)?;
        validate_projection_view(&down_view, moe_dim, eff_exp_ffn)?;
        if let Some(ref gate_view) = gate_view_opt {
            validate_projection_view(gate_view, eff_exp_ffn, moe_dim)?;
        }

        scratch.expert_in.resize(m_e * moe_dim, 0.0);
        for (row_idx, &(tok_idx, _)) in bucket.iter().enumerate() {
            let src = &moe_in[tok_idx * moe_dim..(tok_idx + 1) * moe_dim];
            scratch.expert_in[row_idx * moe_dim..(row_idx + 1) * moe_dim].copy_from_slice(src);
        }

        scratch.up.resize(m_e * eff_exp_ffn, 0.0);
        scratch.expert_out.resize(m_e * moe_dim, 0.0);
        scratch.prequant.reset();
        scratch.prequant.matmul_batch(
            &mut scratch.up[..m_e * eff_exp_ffn],
            &up_view,
            &scratch.expert_in[..m_e * moe_dim],
            m_e,
        )?;
        if let Some(ref gate_view) = gate_view_opt {
            scratch.gate.resize(m_e * eff_exp_ffn, 0.0);
            scratch.act.resize(m_e * eff_exp_ffn, 0.0);
            scratch.prequant.matmul_batch(
                &mut scratch.gate[..m_e * eff_exp_ffn],
                gate_view,
                &scratch.expert_in[..m_e * moe_dim],
                m_e,
            )?;
            swiglu_f32(
                &mut scratch.act[..m_e * eff_exp_ffn],
                &scratch.gate[..m_e * eff_exp_ffn],
                &scratch.up[..m_e * eff_exp_ffn],
            )?;
            scratch.prequant.reset();
            scratch.prequant.matmul_batch(
                &mut scratch.expert_out[..m_e * moe_dim],
                &down_view,
                &scratch.act[..m_e * eff_exp_ffn],
                m_e,
            )?;
        } else {
            relu_squared_inplace(&mut scratch.up[..m_e * eff_exp_ffn]);
            scratch.prequant.reset();
            scratch.prequant.matmul_batch(
                &mut scratch.expert_out[..m_e * moe_dim],
                &down_view,
                &scratch.up[..m_e * eff_exp_ffn],
                m_e,
            )?;
        }

        for (row_idx, &(tok_idx, gate_weight)) in bucket.iter().enumerate() {
            let src = &scratch.expert_out[row_idx * moe_dim..(row_idx + 1) * moe_dim];
            let dst = &mut moe_out[tok_idx * moe_dim..(tok_idx + 1) * moe_dim];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += gate_weight * s;
            }
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "batched MoE FFN dispatch accepts sequence dims, layer geometry, weights, cache, and reusable scratch"
)]
pub(crate) fn dispatch_moe_ffn_batch(
    cache: Option<&CachedModelState>,
    out: &mut [f32],
    norm_ffn_in: &[f32],
    seq_len: usize,
    hidden_dim: usize,
    layer: usize,
    num_experts: usize,
    top_k: usize,
    expert_ffn_dim: usize,
    weights: &dyn ModelWeights,
    scratch: &mut DenseScratch,
) -> Result<(), K3Error> {
    if seq_len <= 1 {
        let _ = dispatch_moe_ffn_strict(
            cache,
            out,
            norm_ffn_in,
            layer,
            num_experts,
            top_k,
            expert_ffn_dim,
            weights,
            scratch,
        )?;
        return Ok(());
    }
    if out.len() != seq_len * hidden_dim
        || norm_ffn_in.len() != seq_len * hidden_dim
        || hidden_dim == 0
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: format!("blk.{layer}.ffn_gate_inp.weight"),
            offset: 0,
            byte_len: out.len(),
            buffer_len: seq_len * hidden_dim,
            reason: "batched MoE FFN buffer length mismatch".to_owned(),
        });
    }
    if num_experts == 0 || top_k == 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: "lfm2moe".to_owned(),
            reason: format!(
                "MoE dispatch requires num_experts > 0 and top_k > 0 (got {num_experts}, {top_k})"
            ),
        });
    }
    out.fill(0.0);

    let router_view = resolve_required_tensor(
        weights,
        &[
            &format!("blk.{layer}.ffn_gate_inp.weight"),
            &format!("model.layers.{layer}.block_sparse_moe.gate.weight"),
            &format!("model.layers.{layer}.feed_forward.gate.weight"),
        ],
    )?;
    let router_elems = router_view.num_elements();
    if router_elems == 0 || router_elems % hidden_dim != 0 {
        return Err(tensor_bounds_err(
            &router_view,
            format!("MoE router elements {router_elems} not divisible by hidden_dim {hidden_dim}"),
        ));
    }
    let eff_experts = router_elems / hidden_dim;
    if eff_experts == 0 || eff_experts > num_experts {
        return Err(tensor_bounds_err(
            &router_view,
            format!(
                "MoE router row count {eff_experts} outside configured num_experts {num_experts}"
            ),
        ));
    }

    scratch.router_logits.resize(seq_len * eff_experts, 0.0);
    scratch.prequant.reset();
    scratch.prequant.matmul_batch(
        &mut scratch.router_logits[..seq_len * eff_experts],
        &router_view,
        norm_ffn_in,
        seq_len,
    )?;

    let bias_opt = cached_optional_f32_with(
        cache,
        weights,
        &[
            &format!("blk.{layer}.exp_probs_b.bias"),
            &format!("blk.{layer}.exp_probs_b"),
            &format!("model.layers.{layer}.feed_forward.expert_bias"),
        ],
        eff_experts,
    )?;
    let buckets = route_tokens_into_buckets(
        &scratch.router_logits[..seq_len * eff_experts],
        seq_len,
        eff_experts,
        bias_opt.as_deref(),
        MoeRoutingMode::Softmax { top_k },
    );
    run_bucketed_moe_experts_batch(
        weights,
        MoeExpertBatchSpec {
            layer,
            moe_dim: hidden_dim,
            eff_experts,
            expert_ffn_dim,
            layout: MoeExpertLayout::SwigluStandard,
        },
        norm_ffn_in,
        &buckets,
        out,
        scratch,
    )
}

/// Strictly evaluates a sparse top-`k` `MoE` FFN layer, failing closed on missing router or
/// selected expert weight tensors rather than falling back to dense stubs.
#[expect(
    clippy::too_many_arguments,
    reason = "MoE FFN dispatch accepts layer geometry, weights, cache, and reusable scratch"
)]
pub(crate) fn dispatch_moe_ffn_strict(
    cache: Option<&CachedModelState>,
    out: &mut [f32],
    norm_ffn_in: &[f32],
    layer: usize,
    num_experts: usize,
    top_k: usize,
    expert_ffn_dim: usize,
    weights: &dyn ModelWeights,
    scratch: &mut DenseScratch,
) -> Result<Vec<(usize, f32)>, K3Error> {
    let hidden_dim = norm_ffn_in.len();
    if out.len() != hidden_dim || hidden_dim == 0 {
        return Err(K3Error::TensorBoundsError {
            tensor_name: format!("blk.{layer}.ffn_gate_inp.weight"),
            offset: 0,
            byte_len: out.len(),
            buffer_len: hidden_dim,
            reason: "MoE FFN output slice length mismatch".to_owned(),
        });
    }
    if num_experts == 0 || top_k == 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: "lfm2moe".to_owned(),
            reason: format!(
                "MoE dispatch requires num_experts > 0 and top_k > 0 (got {num_experts}, {top_k})"
            ),
        });
    }
    out.fill(0.0);

    let router_g = format!("blk.{layer}.ffn_gate_inp.weight");
    let router_h1 = format!("model.layers.{layer}.block_sparse_moe.gate.weight");
    let router_h2 = format!("model.layers.{layer}.feed_forward.gate.weight");
    let router_view = resolve_required_tensor(weights, &[&router_g, &router_h1, &router_h2])?;
    let router_elems = router_view.num_elements();
    if router_elems == 0 || router_elems % hidden_dim != 0 {
        return Err(tensor_bounds_err(
            &router_view,
            format!("MoE router elements {router_elems} not divisible by hidden_dim {hidden_dim}"),
        ));
    }
    let eff_experts = router_elems / hidden_dim;
    if eff_experts == 0 || eff_experts > num_experts {
        return Err(tensor_bounds_err(
            &router_view,
            format!(
                "MoE router row count {eff_experts} outside configured num_experts {num_experts}"
            ),
        ));
    }

    scratch.router_logits.resize(eff_experts, 0.0);
    scratch.prequant.reset();
    scratch.prequant.matvec(
        &mut scratch.router_logits[..eff_experts],
        &router_view,
        norm_ffn_in,
    )?;

    let bias_g = format!("blk.{layer}.exp_probs_b.bias");
    let bias_raw = format!("blk.{layer}.exp_probs_b");
    let bias_h = format!("model.layers.{layer}.feed_forward.expert_bias");
    let bias_opt =
        cached_optional_f32_with(cache, weights, &[&bias_g, &bias_raw, &bias_h], eff_experts)?;
    let selected = select_experts_with_optional_bias(
        &scratch.router_logits[..eff_experts],
        bias_opt.as_deref(),
        top_k.min(eff_experts),
    );

    for &(expert_idx, gate_weight) in &selected {
        let (Some(g_view), u_view, d_view) = resolve_expert_views(
            weights,
            layer,
            expert_idx,
            eff_experts,
            MoeExpertLayout::SwigluStandard,
        )?
        else {
            unreachable!("SwigluStandard layout always returns a gate tensor view");
        };
        run_single_swiglu_expert_into(
            &g_view,
            &u_view,
            &d_view,
            norm_ffn_in,
            expert_ffn_dim,
            scratch,
        )?;
        for (dst, &src) in out.iter_mut().zip(scratch.expert_out[..hidden_dim].iter()) {
            *dst += gate_weight * src;
        }
    }

    Ok(selected)
}

pub(crate) fn router_present(weights: &dyn ModelWeights, layer: usize) -> bool {
    let r_g = format!("blk.{layer}.ffn_gate_inp.weight");
    let r_h1 = format!("model.layers.{layer}.block_sparse_moe.gate.weight");
    let r_h2 = format!("model.layers.{layer}.feed_forward.gate.weight");
    has_any_tensor(weights, &[&r_g, &r_h1, &r_h2])
}

#[expect(
    clippy::too_many_arguments,
    reason = "final norm + LM head helper accepts optional LayerNorm bias, logit_scale divisor, cache, and norm scratch"
)]
pub(crate) fn finalize_scaled_logits(
    cache: Option<&CachedModelState>,
    hidden: &[f32],
    rms_eps: f32,
    logit_scale: f32,
    use_layernorm: bool,
    logits: &mut [f32],
    weights: &dyn ModelWeights,
    normed_buf: &mut [f32],
) -> Result<(), K3Error> {
    let mut prequant = PrequantizedInput::default();
    finalize_scaled_logits_with_prequant(
        cache,
        hidden,
        rms_eps,
        logit_scale,
        use_layernorm,
        logits,
        weights,
        normed_buf,
        &mut prequant,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "final norm + LM head helper reuses caller PrequantizedInput across decode/prefill"
)]
pub(crate) fn finalize_scaled_logits_with_prequant(
    cache: Option<&CachedModelState>,
    hidden: &[f32],
    rms_eps: f32,
    logit_scale: f32,
    use_layernorm: bool,
    logits: &mut [f32],
    weights: &dyn ModelWeights,
    normed_buf: &mut [f32],
    prequant: &mut PrequantizedInput,
) -> Result<(), K3Error> {
    if !logit_scale.is_finite() {
        return Err(K3Error::CapabilityMismatch {
            architecture: "ssm".to_owned(),
            reason: format!("logit_scale must be finite, got {logit_scale}"),
        });
    }
    let hidden_dim = hidden.len();
    let norm_out_w = cached_required_f32_with(cache, weights, OUTPUT_NORM_CANDIDATES, hidden_dim)?;
    let norm_out_b = if use_layernorm {
        cached_optional_f32_with(cache, weights, OUTPUT_NORM_BIAS_CANDIDATES, hidden_dim)?
    } else {
        None
    };
    if use_layernorm {
        layernorm_optional_bias(
            &mut normed_buf[..hidden_dim],
            hidden,
            Some(&norm_out_w),
            norm_out_b.as_deref(),
            rms_eps,
        )?;
    } else {
        rmsnorm_standard(&mut normed_buf[..hidden_dim], hidden, &norm_out_w, rms_eps)?;
    }
    prequant.reset();
    project_lm_head_strict_with_prequant(weights, &normed_buf[..hidden_dim], prequant, logits)?;
    if logit_scale > 0.0 && (logit_scale - 1.0).abs() > f32::EPSILON {
        let inv_scale = 1.0_f32 / logit_scale;
        for val in logits.iter_mut() {
            *val *= inv_scale;
        }
    }
    Ok(())
}

pub(crate) fn run_decode_with<F>(
    ctx: &mut ExecutionContext<'_>,
    architecture: &str,
    mut step_fn: F,
) -> Result<(), K3Error>
where
    F: FnMut(u32, usize, &mut [f32], &mut [f32]) -> Result<(), K3Error>,
{
    let tok = ctx
        .decode_token()
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: architecture.to_owned(),
            reason: "decode_step called without a staged decode token".to_owned(),
        })?;
    let pos = ctx.position();
    if pos >= ctx.n_ctx() {
        return Err(K3Error::ContextLengthExceeded {
            requested_tokens: pos.saturating_add(1),
            max_context_tokens: ctx.n_ctx(),
        });
    }
    let (step_logits, kv_cache, _) = ctx.buffers_and_scratch_mut();
    step_fn(tok, pos, kv_cache, step_logits)?;
    let _ = ctx.advance_position(1)?;
    Ok(())
}
