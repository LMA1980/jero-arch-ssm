//! `RWKV-6` (`Finch`) and `RWKV-7` (`Goose`) linear-RNN execution recipe.

use std::sync::Arc;

use jero_core::{ArchRecipe, ExecutionContext, K3Error, ModelWeights, QuantType};
use jero_kernels_rvv::{rwkv_token_shift_lerp_f32, rwkv7_wkv_delta_rule_step_f32, softplus_f32};

use crate::arena::PingPongRecurrentArena;
use crate::cache::{
    CachedModelState, RwkvCmLayerNames, cached_is_rwkv7_authoritative_with,
    cached_optional_f32_with, cached_required_f32_with, cached_rwkv_cm_names_with, model_cache_for,
    with_tls_scratch,
};
use crate::dense::{
    finalize_scaled_logits_with_prequant, layernorm_optional_bias, rmsnorm_standard,
    run_decode_with,
};
use crate::weights::{
    PrequantizedInput, add_bias_if_present_strict, add_optional_bias_batch, embed_token_into,
    has_any_tensor, is_supported_quant, matmul_linear_batch_strict_with_prequant,
    project_linear_into, project_linear_into_with_prequant, project_named_into_with_prequant,
    resolve_optional_tensor, resolve_required_tensor, tensor_bounds_err,
};

const RWKV7_DECAY_SCALE: f32 = -0.606_530_66;
const RWKV7_GROUP_NORM_EPS: f32 = 64e-5;
const AUTHORITATIVE_PROBE_NAMES: &[&str] = &[
    "blk.0.time_mix_lerp_fused.weight",
    "blk.0.time_mix_receptance.weight",
    "blk.0.time_mix_w0",
    "blk.0.time_mix_w0.weight",
    "blk.0.time_mix_w1.weight",
    "blk.0.time_mix_k_k",
    "blk.0.time_mix_k_k.weight",
    "blk.0.time_mix_ln.weight",
    "rwkv.blocks.0.att.w0",
    "rwkv.blocks.0.att.k_k",
    "rwkv.blocks.0.att.ln_x.weight",
];

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

/// Reusable scratch buffers for `RWKV-6` and `RWKV-7` decode and batched-CMix prefill.
#[derive(Debug, Default)]
struct RwkvScratch {
    hidden: Vec<f32>,
    hidden_batch: Vec<f32>,
    x_norm: Vec<f32>,
    x_norm_batch: Vec<f32>,
    shifted: Vec<f32>,
    shifted_batch: Vec<f32>,
    shifted_w: Vec<f32>,
    shifted_k: Vec<f32>,
    shifted_v: Vec<f32>,
    shifted_a: Vec<f32>,
    shifted_g: Vec<f32>,
    shifted_r: Vec<f32>,
    r_vec: Vec<f32>,
    w_decay: Vec<f32>,
    k_vec: Vec<f32>,
    v_vec: Vec<f32>,
    v_first: Vec<f32>,
    a_vec: Vec<f32>,
    b_vec: Vec<f32>,
    g_vec: Vec<f32>,
    k_neg_kk: Vec<f32>,
    k_kk_a: Vec<f32>,
    wkv_out: Vec<f32>,
    ln_tmp: Vec<f32>,
    tm_out: Vec<f32>,
    cm_k: Vec<f32>,
    cm_v: Vec<f32>,
    lora_tmp: Vec<f32>,
    lora_out: Vec<f32>,
    norm_final: Vec<f32>,
    slot_buf: Vec<f32>,
    prequant: PrequantizedInput,
}

impl RwkvScratch {
    fn resize(&mut self, hidden_dim: usize, ffn_dim: usize, vec_dim: usize) {
        self.hidden.resize(hidden_dim, 0.0);
        self.x_norm.resize(hidden_dim, 0.0);
        self.shifted.resize(hidden_dim, 0.0);
        self.shifted_w.resize(hidden_dim, 0.0);
        self.shifted_k.resize(hidden_dim, 0.0);
        self.shifted_v.resize(hidden_dim, 0.0);
        self.shifted_a.resize(hidden_dim, 0.0);
        self.shifted_g.resize(hidden_dim, 0.0);
        self.shifted_r.resize(hidden_dim, 0.0);
        self.r_vec.resize(vec_dim, 0.0);
        self.w_decay.resize(vec_dim, 0.0);
        self.k_vec.resize(vec_dim, 0.0);
        self.v_vec.resize(vec_dim, 0.0);
        self.v_first.resize(vec_dim, 0.0);
        self.a_vec.resize(vec_dim, 0.0);
        self.b_vec.resize(vec_dim, 0.0);
        self.g_vec.resize(vec_dim, 1.0);
        self.k_neg_kk.resize(vec_dim, 0.0);
        self.k_kk_a.resize(vec_dim, 0.0);
        self.wkv_out.resize(vec_dim, 0.0);
        self.ln_tmp.resize(vec_dim.max(hidden_dim), 0.0);
        self.tm_out.resize(hidden_dim, 0.0);
        self.cm_k.resize(ffn_dim, 0.0);
        self.cm_v.resize(hidden_dim, 0.0);
        self.norm_final.resize(hidden_dim, 0.0);
    }

    fn resize_prefill(
        &mut self,
        seq_len: usize,
        hidden_dim: usize,
        ffn_dim: usize,
        vec_dim: usize,
    ) {
        self.resize(hidden_dim, ffn_dim, vec_dim);
        self.hidden_batch.resize(seq_len * hidden_dim, 0.0);
        self.x_norm_batch.resize(seq_len * hidden_dim, 0.0);
        self.shifted_batch.resize(seq_len * hidden_dim, 0.0);
        self.cm_k.resize(seq_len * ffn_dim, 0.0);
        self.cm_v.resize(seq_len * hidden_dim, 0.0);
    }
}

struct RwkvLerpSet {
    receptance: Arc<[f32]>,
    decay: Arc<[f32]>,
    key: Arc<[f32]>,
    value: Arc<[f32]>,
    iclr: Arc<[f32]>,
    gate: Arc<[f32]>,
}

struct RwkvCmParams {
    norm_w: Arc<[f32]>,
    norm_b: Option<Arc<[f32]>>,
    lerp_chan: Arc<[f32]>,
}

/// Execution recipe for `RWKV-6` (`Finch`) and `RWKV-7` (`Goose`) linear-RNN architectures.
///
/// Combines causal token-shift interpolation (`rwkv_token_shift_lerp_f32`), matrix-valued delta-rule
/// WKV state updates (`rwkv7_wkv_delta_rule_step_f32`), channel-mix feed-forward blocks, and
/// double-buffered ping-pong `wkv_state` slots (`O(1)` in `n_ctx`).
#[derive(Debug, Clone)]
pub struct Rwkv7Recipe {
    /// Architecture identifier (`"rwkv7"` or `"rwkv6"`).
    pub architecture: &'static str,
    /// Number of recurrent blocks.
    pub num_layers: usize,
    /// Model embedding dimension.
    pub hidden_dim: usize,
    /// Channel-mixing feed-forward dimension.
    pub ffn_dim: usize,
    /// Per-head WKV state matrix dimension (`head_size`).
    pub head_size: usize,
    /// Number of WKV heads (`hidden_dim / head_size`).
    pub n_heads: usize,
    /// Vocabulary size for final LM-head projection.
    pub vocab_size: usize,
    /// Layer/RMSNorm epsilon.
    pub rms_eps: f32,
}

impl Default for Rwkv7Recipe {
    fn default() -> Self {
        Self::new()
    }
}

impl Rwkv7Recipe {
    /// Creates an `RWKV-7` (`Goose`) recipe matching 1.5B-scale geometry.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            architecture: "rwkv7",
            num_layers: 24,
            hidden_dim: 2048,
            ffn_dim: 7168,
            head_size: 64,
            n_heads: 32,
            vocab_size: 65_536,
            rms_eps: 1e-5,
        }
    }

    /// Creates an `RWKV-6` (`Finch`) recipe targeting `"rwkv6"`.
    #[must_use]
    pub const fn new_rwkv6() -> Self {
        Self {
            architecture: "rwkv6",
            num_layers: 24,
            hidden_dim: 2048,
            ffn_dim: 7168,
            head_size: 64,
            n_heads: 32,
            vocab_size: 65_536,
            rms_eps: 1e-5,
        }
    }

    fn effective_dims(&self) -> (usize, usize, usize, usize) {
        let hidden_dim = self.hidden_dim.max(2);
        let ffn_dim = self.ffn_dim.max(hidden_dim);
        let head_size = self.head_size.clamp(1, hidden_dim);
        let mut heads = self.n_heads.clamp(1, hidden_dim);
        while heads * head_size != hidden_dim && heads > 1 {
            heads -= 1;
        }
        let eff_head_size = if heads * head_size == hidden_dim {
            head_size
        } else {
            hidden_dim / heads.max(1)
        }
        .max(1);
        (hidden_dim, ffn_dim, heads, eff_head_size)
    }

    fn apply_embd_ln0(
        &self,
        cache: Option<&CachedModelState>,
        weights: &dyn ModelWeights,
        hidden: &mut [f32],
        tmp: &mut [f32],
    ) -> Result<(), K3Error> {
        let hidden_dim = hidden.len();
        let w_cands = [
            "token_embd_norm.weight",
            "blk.0.ln0.weight",
            "rwkv.blocks.0.ln0.weight",
        ];
        if let Some(ln0_w) = cached_optional_f32_with(cache, weights, &w_cands, hidden_dim)? {
            let b_cands = [
                "token_embd_norm.bias",
                "blk.0.ln0.bias",
                "rwkv.blocks.0.ln0.bias",
            ];
            let ln0_b = cached_optional_f32_with(cache, weights, &b_cands, hidden_dim)?;
            layernorm_optional_bias(
                &mut tmp[..hidden_dim],
                hidden,
                Some(&ln0_w),
                ln0_b.as_deref(),
                self.rms_eps,
            )?;
            hidden.copy_from_slice(&tmp[..hidden_dim]);
        }
        Ok(())
    }

    fn resolve_lerp_vectors(
        cache: Option<&CachedModelState>,
        layer: usize,
        hidden_dim: usize,
        weights: &dyn ModelWeights,
    ) -> Result<RwkvLerpSet, K3Error> {
        let fused_gguf = format!("blk.{layer}.time_mix_lerp_fused.weight");
        let fused_hf = format!("rwkv.blocks.{layer}.att.lerp_fused.weight");
        if let Some(fused_view) = resolve_optional_tensor(weights, &[&fused_gguf, &fused_hf])? {
            let elems = fused_view.num_elements();
            if elems == 6 * hidden_dim || elems == 5 * hidden_dim {
                let fused =
                    cached_required_f32_with(cache, weights, &[&fused_gguf, &fused_hf], elems)?;
                // `convert_hf_to_gguf.py` stacks `[w, k, v, r, g (, a)]` row-wise.
                let slice_row = |row: usize| -> Arc<[f32]> {
                    Arc::from(&fused[row * hidden_dim..(row + 1) * hidden_dim])
                };
                let decay = slice_row(0);
                let key = slice_row(1);
                let value = slice_row(2);
                let receptance = slice_row(3);
                let gate = slice_row(4);
                let iclr = if elems == 6 * hidden_dim {
                    slice_row(5)
                } else {
                    Arc::clone(&decay)
                };
                return Ok(RwkvLerpSet {
                    receptance,
                    decay,
                    key,
                    value,
                    iclr,
                    gate,
                });
            }
            return Err(tensor_bounds_err(
                &fused_view,
                format!(
                    "time_mix_lerp_fused elements {elems} != 5*hidden_dim or 6*hidden_dim ({hidden_dim})"
                ),
            ));
        }

        let load_axis = |gguf_suffix: &str,
                         hf_suffix: &str,
                         fallback: Option<&Arc<[f32]>>|
         -> Result<Arc<[f32]>, K3Error> {
            let g_name = format!("blk.{layer}.{gguf_suffix}");
            let hf_name = format!("rwkv.blocks.{layer}.{hf_suffix}");
            let lerp_name = format!(
                "blk.{layer}.time_mix_lerp_{}.weight",
                gguf_suffix.trim_start_matches("time_mix_x_")
            );
            if let Some(vec) = cached_optional_f32_with(
                cache,
                weights,
                &[&g_name, &hf_name, &lerp_name],
                hidden_dim,
            )? {
                return Ok(vec);
            }
            if let Some(fb) = fallback {
                return Ok(Arc::clone(fb));
            }
            cached_required_f32_with(cache, weights, &[&g_name, &hf_name], hidden_dim)
        };

        let receptance = load_axis("time_mix_x_r", "att.x_r", None)?;
        let decay = load_axis("time_mix_x_w", "att.x_w", Some(&receptance))?;
        let key = load_axis("time_mix_x_k", "att.x_k", Some(&receptance))?;
        let value = load_axis("time_mix_x_v", "att.x_v", Some(&receptance))?;
        let iclr = load_axis("time_mix_x_a", "att.x_a", Some(&receptance))?;
        let gate = load_axis("time_mix_x_g", "att.x_g", Some(&receptance))?;
        Ok(RwkvLerpSet {
            receptance,
            decay,
            key,
            value,
            iclr,
            gate,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "authoritative RWKV-6/7 LoRA projection resolves rank dynamically from checkpoint view"
    )]
    fn project_two_stage_lora(
        weights: &dyn ModelWeights,
        input: &[f32],
        w1_cands: &[&str],
        w2_cands: &[&str],
        bias_cands: Option<&[&str]>,
        cache: Option<&CachedModelState>,
        use_tanh_mid: bool,
        use_sigmoid_mid: bool,
        lora_tmp: &mut Vec<f32>,
        out: &mut [f32],
    ) -> Result<bool, K3Error> {
        let Some(w1_view) = resolve_optional_tensor(weights, w1_cands)? else {
            return Ok(false);
        };
        let rank = lora_rank_for_w1(&w1_view, input.len())?;
        lora_tmp.resize(rank, 0.0);
        project_linear_into(weights, w1_cands, input, &mut lora_tmp[..rank])?;
        if use_tanh_mid {
            for val in &mut lora_tmp[..rank] {
                *val = val.tanh();
            }
        } else if use_sigmoid_mid {
            for val in &mut lora_tmp[..rank] {
                *val = sigmoid_f32(*val);
            }
        }
        project_linear_into(weights, w2_cands, &lora_tmp[..rank], out)?;
        if let Some(bias_names) = bias_cands {
            add_bias_if_present_strict(cache, out, weights, bias_names)?;
        }
        Ok(true)
    }

    fn project_vec_with_optional_bias(
        cache: Option<&CachedModelState>,
        weights: &dyn ModelWeights,
        weight_cands: &[&str],
        bias_cands: &[&str],
        input: &[f32],
        out: &mut [f32],
    ) -> Result<(), K3Error> {
        project_linear_into(weights, weight_cands, input, out)?;
        add_bias_if_present_strict(cache, out, weights, bias_cands)
    }

    fn normalize_hidden_block(
        cache: Option<&CachedModelState>,
        weights: &dyn ModelWeights,
        weight_cands: &[&str],
        bias_cands: Option<&[&str]>,
        input: &[f32],
        output: &mut [f32],
        eps: f32,
    ) -> Result<(), K3Error> {
        let dim = input.len();
        let norm_w = cached_required_f32_with(cache, weights, weight_cands, dim)?;
        if let Some(b_cands) = bias_cands {
            let norm_b = cached_optional_f32_with(cache, weights, b_cands, dim)?;
            layernorm_optional_bias(output, input, Some(&norm_w), norm_b.as_deref(), eps)
        } else {
            rmsnorm_standard(output, input, &norm_w, eps)
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "authoritative RWKV-7 ln1/lerp/rkv stage computes 6 shifts, R/K/V with biases, and v_first gate"
    )]
    fn apply_authoritative_lerp_and_rkv(
        &self,
        cache: Option<&CachedModelState>,
        layer: usize,
        vec_dim: usize,
        weights: &dyn ModelWeights,
        prev_time_shift: &mut [f32],
        scratch: &mut RwkvScratch,
    ) -> Result<(), K3Error> {
        let hidden_dim = scratch.hidden.len();
        Self::normalize_hidden_block(
            cache,
            weights,
            &[
                &format!("blk.{layer}.attn_norm.weight"),
                &format!("blk.{layer}.ln1.weight"),
                &format!("rwkv.blocks.{layer}.ln1.weight"),
            ],
            Some(&[
                &format!("blk.{layer}.attn_norm.bias"),
                &format!("blk.{layer}.ln1.bias"),
                &format!("rwkv.blocks.{layer}.ln1.bias"),
            ]),
            &scratch.hidden[..hidden_dim],
            &mut scratch.x_norm[..hidden_dim],
            self.rms_eps,
        )?;

        let lerps = Self::resolve_lerp_vectors(cache, layer, hidden_dim, weights)?;
        let x_norm = &scratch.x_norm[..hidden_dim];
        rwkv_token_shift_lerp_f32(
            prev_time_shift,
            x_norm,
            &lerps.receptance,
            &mut scratch.shifted_r[..hidden_dim],
        )?;
        rwkv_token_shift_lerp_f32(
            prev_time_shift,
            x_norm,
            &lerps.decay,
            &mut scratch.shifted_w[..hidden_dim],
        )?;
        rwkv_token_shift_lerp_f32(
            prev_time_shift,
            x_norm,
            &lerps.key,
            &mut scratch.shifted_k[..hidden_dim],
        )?;
        rwkv_token_shift_lerp_f32(
            prev_time_shift,
            x_norm,
            &lerps.value,
            &mut scratch.shifted_v[..hidden_dim],
        )?;
        rwkv_token_shift_lerp_f32(
            prev_time_shift,
            x_norm,
            &lerps.iclr,
            &mut scratch.shifted_a[..hidden_dim],
        )?;
        rwkv_token_shift_lerp_f32(
            prev_time_shift,
            x_norm,
            &lerps.gate,
            &mut scratch.shifted_g[..hidden_dim],
        )?;
        prev_time_shift.copy_from_slice(x_norm);

        Self::project_vec_with_optional_bias(
            cache,
            weights,
            &[
                &format!("blk.{layer}.time_mix_receptance.weight"),
                &format!("blk.{layer}.time_mix_r.weight"),
                &format!("rwkv.blocks.{layer}.att.receptance.weight"),
            ],
            &[
                &format!("blk.{layer}.time_mix_receptance.bias"),
                &format!("blk.{layer}.time_mix_r.bias"),
                &format!("rwkv.blocks.{layer}.att.receptance.bias"),
            ],
            &scratch.shifted_r[..hidden_dim],
            &mut scratch.r_vec[..vec_dim],
        )?;
        Self::project_vec_with_optional_bias(
            cache,
            weights,
            &[
                &format!("blk.{layer}.time_mix_key.weight"),
                &format!("blk.{layer}.time_mix_k.weight"),
                &format!("rwkv.blocks.{layer}.att.key.weight"),
            ],
            &[
                &format!("blk.{layer}.time_mix_key.bias"),
                &format!("blk.{layer}.time_mix_k.bias"),
                &format!("rwkv.blocks.{layer}.att.key.bias"),
            ],
            &scratch.shifted_k[..hidden_dim],
            &mut scratch.k_vec[..vec_dim],
        )?;
        Self::project_vec_with_optional_bias(
            cache,
            weights,
            &[
                &format!("blk.{layer}.time_mix_value.weight"),
                &format!("blk.{layer}.time_mix_v.weight"),
                &format!("rwkv.blocks.{layer}.att.value.weight"),
            ],
            &[
                &format!("blk.{layer}.time_mix_value.bias"),
                &format!("blk.{layer}.time_mix_v.bias"),
                &format!("rwkv.blocks.{layer}.att.value.bias"),
            ],
            &scratch.shifted_v[..hidden_dim],
            &mut scratch.v_vec[..vec_dim],
        )?;

        if layer == 0 {
            scratch.v_first[..vec_dim].copy_from_slice(&scratch.v_vec[..vec_dim]);
        } else {
            scratch.lora_out.resize(vec_dim, 0.0);
            if Self::project_two_stage_lora(
                weights,
                &scratch.shifted_v[..hidden_dim],
                &[
                    &format!("blk.{layer}.time_mix_v1.weight"),
                    &format!("rwkv.blocks.{layer}.att.v1"),
                ],
                &[
                    &format!("blk.{layer}.time_mix_v2.weight"),
                    &format!("rwkv.blocks.{layer}.att.v2"),
                ],
                Some(&[
                    &format!("blk.{layer}.time_mix_v0"),
                    &format!("blk.{layer}.time_mix_v0.weight"),
                    &format!("rwkv.blocks.{layer}.att.v0"),
                ]),
                cache,
                false,
                false,
                &mut scratch.lora_tmp,
                &mut scratch.lora_out[..vec_dim],
            )? {
                for ((val, &v_first_elem), &nu) in scratch.v_vec[..vec_dim]
                    .iter_mut()
                    .zip(scratch.v_first[..vec_dim].iter())
                    .zip(scratch.lora_out[..vec_dim].iter())
                {
                    *val += (v_first_elem - *val) * sigmoid_f32(nu);
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "computes RWKV-7 LoRA decay w, in-context rate a, and output gate g with fallback paths"
    )]
    fn compute_authoritative_w_a_g(
        cache: Option<&CachedModelState>,
        layer: usize,
        hidden_dim: usize,
        vec_dim: usize,
        weights: &dyn ModelWeights,
        scratch: &mut RwkvScratch,
    ) -> Result<(), K3Error> {
        if Self::project_two_stage_lora(
            weights,
            &scratch.shifted_w[..hidden_dim],
            &[
                &format!("blk.{layer}.time_mix_w1.weight"),
                &format!("rwkv.blocks.{layer}.att.w1"),
            ],
            &[
                &format!("blk.{layer}.time_mix_w2.weight"),
                &format!("rwkv.blocks.{layer}.att.w2"),
            ],
            Some(&[
                &format!("blk.{layer}.time_mix_w0"),
                &format!("blk.{layer}.time_mix_w0.weight"),
                &format!("rwkv.blocks.{layer}.att.w0"),
            ]),
            cache,
            true,
            false,
            &mut scratch.lora_tmp,
            &mut scratch.w_decay[..vec_dim],
        )? {
            for decay in &mut scratch.w_decay[..vec_dim] {
                *decay = (RWKV7_DECAY_SCALE * sigmoid_f32(*decay))
                    .exp()
                    .clamp(0.0, 0.9999);
            }
        } else {
            project_linear_into(
                weights,
                &[
                    &format!("blk.{layer}.time_mix_w.weight"),
                    &format!("rwkv.blocks.{layer}.att.w.weight"),
                ],
                &scratch.shifted_w[..hidden_dim],
                &mut scratch.w_decay[..vec_dim],
            )?;
            for decay in &mut scratch.w_decay[..vec_dim] {
                *decay = (-softplus_f32(decay.clamp(-8.0, 8.0)))
                    .exp()
                    .clamp(0.0, 0.9999);
            }
        }

        if Self::project_two_stage_lora(
            weights,
            &scratch.shifted_a[..hidden_dim],
            &[
                &format!("blk.{layer}.time_mix_a1.weight"),
                &format!("rwkv.blocks.{layer}.att.a1"),
            ],
            &[
                &format!("blk.{layer}.time_mix_a2.weight"),
                &format!("rwkv.blocks.{layer}.att.a2"),
            ],
            Some(&[
                &format!("blk.{layer}.time_mix_a0"),
                &format!("blk.{layer}.time_mix_a0.weight"),
                &format!("rwkv.blocks.{layer}.att.a0"),
            ]),
            cache,
            false,
            false,
            &mut scratch.lora_tmp,
            &mut scratch.a_vec[..vec_dim],
        )? {
            for iclr in &mut scratch.a_vec[..vec_dim] {
                *iclr = sigmoid_f32(*iclr);
            }
        } else {
            scratch.a_vec[..vec_dim].fill(1.0);
        }

        if !Self::project_two_stage_lora(
            weights,
            &scratch.shifted_g[..hidden_dim],
            &[
                &format!("blk.{layer}.time_mix_g1.weight"),
                &format!("rwkv.blocks.{layer}.att.g1"),
            ],
            &[
                &format!("blk.{layer}.time_mix_g2.weight"),
                &format!("rwkv.blocks.{layer}.att.g2"),
            ],
            None,
            cache,
            false,
            true,
            &mut scratch.lora_tmp,
            &mut scratch.g_vec[..vec_dim],
        )? {
            let g_cands = [
                format!("blk.{layer}.time_mix_g.weight"),
                format!("rwkv.blocks.{layer}.att.gate.weight"),
            ];
            if resolve_optional_tensor(weights, &[&g_cands[0], &g_cands[1]])?.is_some() {
                project_linear_into(
                    weights,
                    &[&g_cands[0], &g_cands[1]],
                    &scratch.shifted_g[..hidden_dim],
                    &mut scratch.g_vec[..vec_dim],
                )?;
                for gate in &mut scratch.g_vec[..vec_dim] {
                    *gate = sigmoid_f32(*gate);
                }
            } else {
                scratch.g_vec[..vec_dim].fill(1.0);
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "applies k_k/k_a key normalization, delta-rule WKV step, per-head GroupNorm, r_k bonus, and output projection"
    )]
    fn apply_authoritative_delta_and_out(
        cache: Option<&CachedModelState>,
        layer: usize,
        n_heads: usize,
        head_size: usize,
        weights: &dyn ModelWeights,
        wkv_state: &mut [f32],
        scratch: &mut RwkvScratch,
    ) -> Result<(), K3Error> {
        let hidden_dim = scratch.hidden.len();
        let vec_dim = n_heads * head_size;
        let k_k = cached_optional_f32_with(
            cache,
            weights,
            &[
                &format!("blk.{layer}.time_mix_k_k"),
                &format!("blk.{layer}.time_mix_k_k.weight"),
                &format!("rwkv.blocks.{layer}.att.k_k"),
            ],
            vec_dim,
        )?;
        let k_a = cached_optional_f32_with(
            cache,
            weights,
            &[
                &format!("blk.{layer}.time_mix_k_a"),
                &format!("blk.{layer}.time_mix_k_a.weight"),
                &format!("rwkv.blocks.{layer}.att.k_a"),
            ],
            vec_dim,
        )?;

        if let Some(k_k) = k_k.as_deref() {
            for head_idx in 0..n_heads {
                let range = head_idx * head_size..(head_idx + 1) * head_size;
                let mut sq_sum = 0.0_f32;
                for (&k_val, &kk_val) in scratch.k_vec[range.clone()]
                    .iter()
                    .zip(k_k[range.clone()].iter())
                {
                    let prod = k_val * kk_val;
                    sq_sum += prod * prod;
                }
                let inv_norm = 1.0_f32 / (sq_sum.sqrt().max(1e-12_f32));
                for ((dst_neg, dst_pos), ((&k_val, &kk_val), &a_val)) in scratch.k_neg_kk
                    [range.clone()]
                .iter_mut()
                .zip(scratch.k_kk_a[range.clone()].iter_mut())
                .zip(
                    scratch.k_vec[range.clone()]
                        .iter()
                        .zip(k_k[range.clone()].iter())
                        .zip(scratch.a_vec[range.clone()].iter()),
                ) {
                    let kk = k_val * kk_val * inv_norm;
                    *dst_neg = -kk;
                    *dst_pos = kk * a_val;
                }
            }
        } else {
            for ((dst_neg, dst_pos), (&k_val, &a_val)) in scratch.k_neg_kk[..vec_dim]
                .iter_mut()
                .zip(scratch.k_kk_a[..vec_dim].iter_mut())
                .zip(
                    scratch.k_vec[..vec_dim]
                        .iter()
                        .zip(scratch.a_vec[..vec_dim].iter()),
                )
            {
                *dst_neg = -k_val;
                *dst_pos = k_val * a_val;
            }
        }

        if let Some(k_a) = k_a.as_deref() {
            for ((k_val, &a_val), &ka_val) in scratch.k_vec[..vec_dim]
                .iter_mut()
                .zip(scratch.a_vec[..vec_dim].iter())
                .zip(k_a.iter())
            {
                *k_val *= 1.0_f32 + (a_val - 1.0_f32) * ka_val;
            }
        }

        rwkv7_wkv_delta_rule_step_f32(
            wkv_state,
            &mut scratch.wkv_out[..vec_dim],
            &scratch.r_vec[..vec_dim],
            &scratch.w_decay[..vec_dim],
            &scratch.k_vec[..vec_dim],
            &scratch.v_vec[..vec_dim],
            &scratch.k_neg_kk[..vec_dim],
            &scratch.k_kk_a[..vec_dim],
            n_heads,
            head_size,
        )?;

        if let Some(gn_w) = cached_optional_f32_with(
            cache,
            weights,
            &[
                &format!("blk.{layer}.time_mix_ln.weight"),
                &format!("rwkv.blocks.{layer}.att.ln_x.weight"),
            ],
            vec_dim,
        )? {
            let gn_b = cached_optional_f32_with(
                cache,
                weights,
                &[
                    &format!("blk.{layer}.time_mix_ln.bias"),
                    &format!("rwkv.blocks.{layer}.att.ln_x.bias"),
                ],
                vec_dim,
            )?;
            for head_idx in 0..n_heads {
                let range = head_idx * head_size..(head_idx + 1) * head_size;
                let bias_slice = gn_b.as_deref().map(|b| &b[range.clone()]);
                layernorm_optional_bias(
                    &mut scratch.ln_tmp[range.clone()],
                    &scratch.wkv_out[range.clone()],
                    Some(&gn_w[range.clone()]),
                    bias_slice,
                    RWKV7_GROUP_NORM_EPS,
                )?;
                scratch.wkv_out[range.clone()].copy_from_slice(&scratch.ln_tmp[range]);
            }
        }

        if let Some(r_k) = cached_optional_f32_with(
            cache,
            weights,
            &[
                &format!("blk.{layer}.time_mix_r_k"),
                &format!("blk.{layer}.time_mix_r_k.weight"),
                &format!("rwkv.blocks.{layer}.att.r_k"),
            ],
            vec_dim,
        )? {
            for head_idx in 0..n_heads {
                let range = head_idx * head_size..(head_idx + 1) * head_size;
                let mut bonus = 0.0_f32;
                for ((&r_val, &k_val), &rk_val) in scratch.r_vec[range.clone()]
                    .iter()
                    .zip(scratch.k_vec[range.clone()].iter())
                    .zip(r_k[range.clone()].iter())
                {
                    bonus += r_val * k_val * rk_val;
                }
                for (dst, &v_val) in scratch.wkv_out[range.clone()]
                    .iter_mut()
                    .zip(scratch.v_vec[range].iter())
                {
                    *dst += bonus * v_val;
                }
            }
        }

        for (dst, &gate) in scratch.wkv_out[..vec_dim]
            .iter_mut()
            .zip(scratch.g_vec[..vec_dim].iter())
        {
            *dst *= gate;
        }

        Self::project_vec_with_optional_bias(
            cache,
            weights,
            &[
                &format!("blk.{layer}.time_mix_output.weight"),
                &format!("rwkv.blocks.{layer}.att.output.weight"),
            ],
            &[
                &format!("blk.{layer}.time_mix_output.bias"),
                &format!("rwkv.blocks.{layer}.att.output.bias"),
            ],
            &scratch.wkv_out[..vec_dim],
            &mut scratch.tm_out[..hidden_dim],
        )?;
        for (h, &o) in scratch.hidden[..hidden_dim]
            .iter_mut()
            .zip(scratch.tm_out[..hidden_dim].iter())
        {
            *h += o;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "authoritative RWKV-7 time-mix orchestrates ln1/lerp/rkv, LoRA w/a/g, and delta-rule step"
    )]
    fn execute_time_mix_authoritative(
        &self,
        cache: Option<&CachedModelState>,
        layer: usize,
        n_heads: usize,
        head_size: usize,
        weights: &dyn ModelWeights,
        prev_time_shift: &mut [f32],
        wkv_state: &mut [f32],
        scratch: &mut RwkvScratch,
    ) -> Result<(), K3Error> {
        let hidden_dim = scratch.hidden.len();
        let vec_dim = n_heads * head_size;
        self.apply_authoritative_lerp_and_rkv(
            cache,
            layer,
            vec_dim,
            weights,
            prev_time_shift,
            scratch,
        )?;
        Self::compute_authoritative_w_a_g(cache, layer, hidden_dim, vec_dim, weights, scratch)?;
        Self::apply_authoritative_delta_and_out(
            cache, layer, n_heads, head_size, weights, wkv_state, scratch,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "compat RWKV-7 time-mix path preserves synthetic fixture semantics with pre-quantized Q8 reuse"
    )]
    fn execute_time_mix_compat(
        &self,
        cache: Option<&CachedModelState>,
        layer: usize,
        n_heads: usize,
        head_size: usize,
        weights: &dyn ModelWeights,
        prev_time_shift: &mut [f32],
        wkv_state: &mut [f32],
        scratch: &mut RwkvScratch,
    ) -> Result<(), K3Error> {
        let hidden_dim = scratch.hidden.len();
        let vec_dim = n_heads * head_size;
        let ln_g = format!("blk.{layer}.attn_norm.weight");
        let ln_alt = format!("blk.{layer}.ln1.weight");
        let ln_hf = format!("rwkv.blocks.{layer}.ln1.weight");
        Self::normalize_hidden_block(
            cache,
            weights,
            &[&ln_g, &ln_alt, &ln_hf],
            None,
            &scratch.hidden[..hidden_dim],
            &mut scratch.x_norm[..hidden_dim],
            self.rms_eps,
        )?;

        let lerp_g = format!("blk.{layer}.time_mix_x_r");
        let lerp_hf = format!("rwkv.blocks.{layer}.att.x_r");
        let lerp_time = cached_required_f32_with(cache, weights, &[&lerp_g, &lerp_hf], hidden_dim)?;
        rwkv_token_shift_lerp_f32(
            prev_time_shift,
            &scratch.x_norm[..hidden_dim],
            &lerp_time,
            &mut scratch.shifted[..hidden_dim],
        )?;
        prev_time_shift.copy_from_slice(&scratch.x_norm[..hidden_dim]);

        scratch.prequant.reset();
        let shifted = &scratch.shifted[..hidden_dim];
        let mut projections = [
            (
                "time_mix_receptance.weight",
                "time_mix_r.weight",
                "att.receptance.weight",
                &mut scratch.r_vec[..vec_dim],
            ),
            (
                "time_mix_w.weight",
                "time_mix_w.weight",
                "att.w.weight",
                &mut scratch.w_decay[..vec_dim],
            ),
            (
                "time_mix_key.weight",
                "time_mix_k.weight",
                "att.key.weight",
                &mut scratch.k_vec[..vec_dim],
            ),
            (
                "time_mix_value.weight",
                "time_mix_v.weight",
                "att.value.weight",
                &mut scratch.v_vec[..vec_dim],
            ),
            (
                "time_mix_a.weight",
                "time_mix_a.weight",
                "att.a.weight",
                &mut scratch.a_vec[..vec_dim],
            ),
            (
                "time_mix_g.weight",
                "time_mix_g.weight",
                "att.gate.weight",
                &mut scratch.b_vec[..vec_dim],
            ),
        ];
        for (gguf_long, gguf_short, hf_tail, dst) in &mut projections {
            project_linear_into_with_prequant(
                weights,
                &[
                    &format!("blk.{layer}.{gguf_long}"),
                    &format!("blk.{layer}.{gguf_short}"),
                    &format!("rwkv.blocks.{layer}.{hf_tail}"),
                ],
                shifted,
                &mut scratch.prequant,
                dst,
            )?;
        }
        for w in &mut scratch.w_decay[..vec_dim] {
            *w = (-softplus_f32(w.clamp(-8.0, 8.0))).exp().clamp(0.0, 0.999);
        }
        for b in &mut scratch.b_vec[..vec_dim] {
            *b = -b.tanh() * 0.25;
        }

        rwkv7_wkv_delta_rule_step_f32(
            wkv_state,
            &mut scratch.wkv_out[..vec_dim],
            &scratch.r_vec[..vec_dim],
            &scratch.w_decay[..vec_dim],
            &scratch.k_vec[..vec_dim],
            &scratch.v_vec[..vec_dim],
            &scratch.a_vec[..vec_dim],
            &scratch.b_vec[..vec_dim],
            n_heads,
            head_size,
        )?;

        let out_g = format!("blk.{layer}.time_mix_output.weight");
        let out_hf = format!("rwkv.blocks.{layer}.att.output.weight");
        scratch.prequant.reset();
        project_linear_into_with_prequant(
            weights,
            &[&out_g, &out_hf],
            &scratch.wkv_out[..vec_dim],
            &mut scratch.prequant,
            &mut scratch.tm_out[..hidden_dim],
        )?;
        for (h, &o) in scratch.hidden[..hidden_dim]
            .iter_mut()
            .zip(scratch.tm_out[..hidden_dim].iter())
        {
            *h += o;
        }
        Ok(())
    }

    fn resolve_cm_norm_and_lerp(
        cache: Option<&CachedModelState>,
        authoritative: bool,
        layer: usize,
        hidden_dim: usize,
        weights: &dyn ModelWeights,
    ) -> Result<RwkvCmParams, K3Error> {
        let norm_w = cached_required_f32_with(
            cache,
            weights,
            &[
                &format!("blk.{layer}.attn_norm_2.weight"),
                &format!("blk.{layer}.ffn_norm.weight"),
                &format!("blk.{layer}.ln2.weight"),
                &format!("rwkv.blocks.{layer}.ln2.weight"),
            ],
            hidden_dim,
        )?;
        let norm_b = if authoritative {
            cached_optional_f32_with(
                cache,
                weights,
                &[
                    &format!("blk.{layer}.attn_norm_2.bias"),
                    &format!("blk.{layer}.ffn_norm.bias"),
                    &format!("blk.{layer}.ln2.bias"),
                    &format!("rwkv.blocks.{layer}.ln2.bias"),
                ],
                hidden_dim,
            )?
        } else {
            None
        };
        let lerp_raw = format!("blk.{layer}.channel_mix_lerp_k");
        let lerp_wt = format!("blk.{layer}.channel_mix_lerp_k.weight");
        let lerp_hf = format!("rwkv.blocks.{layer}.ffn.x_k");
        let lerp_chan =
            cached_required_f32_with(cache, weights, &[&lerp_raw, &lerp_wt, &lerp_hf], hidden_dim)?;
        Ok(RwkvCmParams {
            norm_w,
            norm_b,
            lerp_chan,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "channel-mix executes single-token decode cleanly for both RWKV-7 LayerNorm and compat RMSNorm checkpoints"
    )]
    fn execute_channel_mix_single(
        &self,
        cache: Option<&CachedModelState>,
        authoritative: bool,
        layer: usize,
        ffn_dim: usize,
        weights: &dyn ModelWeights,
        prev_chan_shift: &mut [f32],
        scratch: &mut RwkvScratch,
    ) -> Result<(), K3Error> {
        let hidden_dim = scratch.hidden.len();
        let cm = Self::resolve_cm_norm_and_lerp(cache, authoritative, layer, hidden_dim, weights)?;
        if authoritative {
            layernorm_optional_bias(
                &mut scratch.x_norm[..hidden_dim],
                &scratch.hidden[..hidden_dim],
                Some(&cm.norm_w),
                cm.norm_b.as_deref(),
                self.rms_eps,
            )?;
        } else {
            rmsnorm_standard(
                &mut scratch.x_norm[..hidden_dim],
                &scratch.hidden[..hidden_dim],
                &cm.norm_w,
                self.rms_eps,
            )?;
        }

        rwkv_token_shift_lerp_f32(
            prev_chan_shift,
            &scratch.x_norm[..hidden_dim],
            &cm.lerp_chan,
            &mut scratch.shifted[..hidden_dim],
        )?;
        prev_chan_shift.copy_from_slice(&scratch.x_norm[..hidden_dim]);

        let cm_names = cached_rwkv_cm_names_with(cache, layer, || {
            let key_g1 = format!("blk.{layer}.channel_mix_key.weight");
            let key_g2 = format!("blk.{layer}.ffn_key.weight");
            let key_hf = format!("rwkv.blocks.{layer}.ffn.key.weight");
            let key_name = resolve_required_tensor(weights, &[&key_g1, &key_g2, &key_hf])?
                .name()
                .to_owned();
            let val_g1 = format!("blk.{layer}.channel_mix_value.weight");
            let val_g2 = format!("blk.{layer}.ffn_value.weight");
            let val_hf = format!("rwkv.blocks.{layer}.ffn.value.weight");
            let value_name = resolve_required_tensor(weights, &[&val_g1, &val_g2, &val_hf])?
                .name()
                .to_owned();
            let rec_name = if authoritative {
                let rec_g = format!("blk.{layer}.channel_mix_receptance.weight");
                let rec_hf = format!("rwkv.blocks.{layer}.ffn.receptance.weight");
                resolve_optional_tensor(weights, &[&rec_g, &rec_hf])?.map(|v| v.name().to_owned())
            } else {
                None
            };
            Ok(Arc::new(RwkvCmLayerNames {
                key: key_name,
                value: value_name,
                rec: rec_name,
            }))
        })?;

        scratch.prequant.reset();
        project_named_into_with_prequant(
            weights,
            &cm_names.key,
            &scratch.shifted[..hidden_dim],
            &mut scratch.prequant,
            &mut scratch.cm_k[..ffn_dim],
        )?;
        if let Some(ref rec_name) = cm_names.rec {
            project_named_into_with_prequant(
                weights,
                rec_name,
                &scratch.shifted[..hidden_dim],
                &mut scratch.prequant,
                &mut scratch.tm_out[..hidden_dim],
            )?;
        }
        for k in &mut scratch.cm_k[..ffn_dim] {
            let r = k.max(0.0);
            *k = r * r;
        }
        scratch.prequant.reset();
        project_named_into_with_prequant(
            weights,
            &cm_names.value,
            &scratch.cm_k[..ffn_dim],
            &mut scratch.prequant,
            &mut scratch.cm_v[..hidden_dim],
        )?;

        if cm_names.rec.is_some() {
            for (val, &r_val) in scratch.cm_v[..hidden_dim]
                .iter_mut()
                .zip(scratch.tm_out[..hidden_dim].iter())
            {
                *val *= sigmoid_f32(r_val);
            }
        }

        for (h, &v) in scratch.hidden[..hidden_dim]
            .iter_mut()
            .zip(scratch.cm_v[..hidden_dim].iter())
        {
            *h += v;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "batched channel-mix prefill dispatches matmul_quant_parallel over [M, hidden] -> [M, ffn] -> [M, hidden]"
    )]
    fn execute_channel_mix_prefill(
        &self,
        cache: Option<&CachedModelState>,
        authoritative: bool,
        layer: usize,
        seq_len: usize,
        hidden_dim: usize,
        ffn_dim: usize,
        weights: &dyn ModelWeights,
        prev_chan_shift: &mut [f32],
        scratch: &mut RwkvScratch,
    ) -> Result<(), K3Error> {
        let cm = Self::resolve_cm_norm_and_lerp(cache, authoritative, layer, hidden_dim, weights)?;

        for tok in 0..seq_len {
            let range = tok * hidden_dim..(tok + 1) * hidden_dim;
            if authoritative {
                layernorm_optional_bias(
                    &mut scratch.x_norm_batch[range.clone()],
                    &scratch.hidden_batch[range.clone()],
                    Some(&cm.norm_w),
                    cm.norm_b.as_deref(),
                    self.rms_eps,
                )?;
            } else {
                rmsnorm_standard(
                    &mut scratch.x_norm_batch[range.clone()],
                    &scratch.hidden_batch[range.clone()],
                    &cm.norm_w,
                    self.rms_eps,
                )?;
            }
            let prev_slice = if tok == 0 {
                &*prev_chan_shift
            } else {
                &scratch.x_norm_batch[(tok - 1) * hidden_dim..tok * hidden_dim]
            };
            rwkv_token_shift_lerp_f32(
                prev_slice,
                &scratch.x_norm_batch[range.clone()],
                &cm.lerp_chan,
                &mut scratch.shifted_batch[range],
            )?;
        }
        prev_chan_shift.copy_from_slice(
            &scratch.x_norm_batch[(seq_len - 1) * hidden_dim..seq_len * hidden_dim],
        );

        let cm_names = cached_rwkv_cm_names_with(cache, layer, || {
            let key_g1 = format!("blk.{layer}.channel_mix_key.weight");
            let key_g2 = format!("blk.{layer}.ffn_key.weight");
            let key_hf = format!("rwkv.blocks.{layer}.ffn.key.weight");
            let key_name = resolve_required_tensor(weights, &[&key_g1, &key_g2, &key_hf])?
                .name()
                .to_owned();
            let val_g1 = format!("blk.{layer}.channel_mix_value.weight");
            let val_g2 = format!("blk.{layer}.ffn_value.weight");
            let val_hf = format!("rwkv.blocks.{layer}.ffn.value.weight");
            let value_name = resolve_required_tensor(weights, &[&val_g1, &val_g2, &val_hf])?
                .name()
                .to_owned();
            let rec_name = if authoritative {
                let rec_g = format!("blk.{layer}.channel_mix_receptance.weight");
                let rec_hf = format!("rwkv.blocks.{layer}.ffn.receptance.weight");
                resolve_optional_tensor(weights, &[&rec_g, &rec_hf])?.map(|v| v.name().to_owned())
            } else {
                None
            };
            Ok(Arc::new(RwkvCmLayerNames {
                key: key_name,
                value: value_name,
                rec: rec_name,
            }))
        })?;

        scratch.prequant.reset();
        matmul_linear_batch_strict_with_prequant(
            weights,
            &[&cm_names.key],
            &scratch.shifted_batch[..seq_len * hidden_dim],
            seq_len,
            hidden_dim,
            ffn_dim,
            &mut scratch.prequant,
            &mut scratch.cm_k[..seq_len * ffn_dim],
        )?;
        if let Some(ref rec_name) = cm_names.rec {
            matmul_linear_batch_strict_with_prequant(
                weights,
                &[rec_name],
                &scratch.shifted_batch[..seq_len * hidden_dim],
                seq_len,
                hidden_dim,
                hidden_dim,
                &mut scratch.prequant,
                &mut scratch.x_norm_batch[..seq_len * hidden_dim],
            )?;
        }
        for k in &mut scratch.cm_k[..seq_len * ffn_dim] {
            let r = k.max(0.0);
            *k = r * r;
        }
        scratch.prequant.reset();
        matmul_linear_batch_strict_with_prequant(
            weights,
            &[&cm_names.value],
            &scratch.cm_k[..seq_len * ffn_dim],
            seq_len,
            ffn_dim,
            hidden_dim,
            &mut scratch.prequant,
            &mut scratch.cm_v[..seq_len * hidden_dim],
        )?;

        if cm_names.rec.is_some() {
            for (val, &r_val) in scratch.cm_v[..seq_len * hidden_dim]
                .iter_mut()
                .zip(scratch.x_norm_batch[..seq_len * hidden_dim].iter())
            {
                *val *= sigmoid_f32(r_val);
            }
        }

        for (h, &v) in scratch.hidden_batch[..seq_len * hidden_dim]
            .iter_mut()
            .zip(scratch.cm_v[..seq_len * hidden_dim].iter())
        {
            *h += v;
        }
        Ok(())
    }

    fn execute_single_token(
        &self,
        tok: u32,
        pos: usize,
        logits: &mut [f32],
        kv_cache: &mut [f32],
        weights: &dyn ModelWeights,
        scratch: &mut RwkvScratch,
    ) -> Result<(), K3Error> {
        let (hidden_dim, ffn_dim, n_heads, head_size) = self.effective_dims();
        let vec_dim = n_heads * head_size;
        let slot_floats = 2 * hidden_dim + vec_dim * head_size;
        let num_layers = self.num_layers.max(1);
        let cache_arc = model_cache_for(weights);
        let cache = cache_arc.as_deref();
        let authoritative = cached_is_rwkv7_authoritative_with(cache, || {
            has_any_tensor(weights, AUTHORITATIVE_PROBE_NAMES)
        });

        scratch.resize(hidden_dim, ffn_dim, vec_dim);
        embed_token_into(tok, hidden_dim, weights, &mut scratch.hidden[..hidden_dim])?;
        if authoritative {
            self.apply_embd_ln0(
                cache,
                weights,
                &mut scratch.hidden[..hidden_dim],
                &mut scratch.x_norm[..hidden_dim],
            )?;
        }

        scratch.slot_buf.resize(slot_floats, 0.0);
        let mut slot_buf = std::mem::take(&mut scratch.slot_buf);
        let mut arena = PingPongRecurrentArena::open(kv_cache, num_layers, slot_floats);
        if pos == 0 {
            arena.reset();
        }
        let loop_res: Result<(), K3Error> = (|| {
            for layer in 0..num_layers {
                arena.read_slot(layer, &mut slot_buf[..slot_floats]);
                let (prev_both, wkv_state) = slot_buf[..slot_floats].split_at_mut(2 * hidden_dim);
                let (prev_time_shift, prev_chan_shift) = prev_both.split_at_mut(hidden_dim);

                if authoritative {
                    self.execute_time_mix_authoritative(
                        cache,
                        layer,
                        n_heads,
                        head_size,
                        weights,
                        prev_time_shift,
                        wkv_state,
                        scratch,
                    )?;
                } else {
                    self.execute_time_mix_compat(
                        cache,
                        layer,
                        n_heads,
                        head_size,
                        weights,
                        prev_time_shift,
                        wkv_state,
                        scratch,
                    )?;
                }
                self.execute_channel_mix_single(
                    cache,
                    authoritative,
                    layer,
                    ffn_dim,
                    weights,
                    prev_chan_shift,
                    scratch,
                )?;
                arena.write_staging_slot(layer, &slot_buf[..slot_floats]);
            }
            Ok(())
        })();
        scratch.slot_buf = slot_buf;
        loop_res?;

        if !logits.is_empty() {
            finalize_scaled_logits_with_prequant(
                cache,
                &scratch.hidden[..hidden_dim],
                self.rms_eps,
                1.0,
                authoritative,
                logits,
                weights,
                &mut scratch.norm_final[..hidden_dim],
                &mut scratch.prequant,
            )?;
        }

        let step_num = u32::try_from(pos + 1).unwrap_or(u32::MAX);
        arena.commit(step_num);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "batched RWKV-7 authoritative time-mix prefill unlocks M=seq_len GEMM/IME on r, k, v, and output"
    )]
    fn execute_time_mix_authoritative_prefill(
        &self,
        cache: Option<&CachedModelState>,
        layer: usize,
        seq_len: usize,
        n_heads: usize,
        head_size: usize,
        weights: &dyn ModelWeights,
        v_first_batch: &mut [f32],
        prev_time_shift: &mut [f32],
        wkv_state: &mut [f32],
        scratch: &mut RwkvScratch,
    ) -> Result<(), K3Error> {
        let hidden_dim = scratch.hidden.len();
        let vec_dim = n_heads * head_size;
        let norm_weight_cands = [
            format!("blk.{layer}.attn_norm.weight"),
            format!("blk.{layer}.ln1.weight"),
            format!("rwkv.blocks.{layer}.ln1.weight"),
        ];
        let norm_bias_cands = [
            format!("blk.{layer}.attn_norm.bias"),
            format!("blk.{layer}.ln1.bias"),
            format!("rwkv.blocks.{layer}.ln1.bias"),
        ];
        scratch.x_norm_batch.resize(seq_len * hidden_dim, 0.0);
        for tok_idx in 0..seq_len {
            let range = tok_idx * hidden_dim..(tok_idx + 1) * hidden_dim;
            Self::normalize_hidden_block(
                cache,
                weights,
                &[
                    &norm_weight_cands[0],
                    &norm_weight_cands[1],
                    &norm_weight_cands[2],
                ],
                Some(&[
                    &norm_bias_cands[0],
                    &norm_bias_cands[1],
                    &norm_bias_cands[2],
                ]),
                &scratch.hidden_batch[range.clone()],
                &mut scratch.x_norm_batch[range],
                self.rms_eps,
            )?;
        }

        let lerps = Self::resolve_lerp_vectors(cache, layer, hidden_dim, weights)?;
        let total_h = seq_len * hidden_dim;
        let total_v = seq_len * vec_dim;
        let mut sh_r = vec![0.0_f32; total_h];
        let mut sh_w = vec![0.0_f32; total_h];
        let mut sh_k = vec![0.0_f32; total_h];
        let mut sh_v = vec![0.0_f32; total_h];
        let mut sh_a = vec![0.0_f32; total_h];
        let mut sh_g = vec![0.0_f32; total_h];
        for tok_idx in 0..seq_len {
            let range = tok_idx * hidden_dim..(tok_idx + 1) * hidden_dim;
            let prev = if tok_idx == 0 {
                &*prev_time_shift
            } else {
                &scratch.x_norm_batch[(tok_idx - 1) * hidden_dim..tok_idx * hidden_dim]
            };
            let cur = &scratch.x_norm_batch[range.clone()];
            rwkv_token_shift_lerp_f32(prev, cur, &lerps.receptance, &mut sh_r[range.clone()])?;
            rwkv_token_shift_lerp_f32(prev, cur, &lerps.decay, &mut sh_w[range.clone()])?;
            rwkv_token_shift_lerp_f32(prev, cur, &lerps.key, &mut sh_k[range.clone()])?;
            rwkv_token_shift_lerp_f32(prev, cur, &lerps.value, &mut sh_v[range.clone()])?;
            rwkv_token_shift_lerp_f32(prev, cur, &lerps.iclr, &mut sh_a[range.clone()])?;
            rwkv_token_shift_lerp_f32(prev, cur, &lerps.gate, &mut sh_g[range])?;
        }
        prev_time_shift.copy_from_slice(&scratch.x_norm_batch[(seq_len - 1) * hidden_dim..total_h]);

        let mut r_batch = vec![0.0_f32; total_v];
        let mut k_batch = vec![0.0_f32; total_v];
        let mut v_batch = vec![0.0_f32; total_v];
        let r_w = [
            format!("blk.{layer}.time_mix_receptance.weight"),
            format!("blk.{layer}.time_mix_r.weight"),
            format!("rwkv.blocks.{layer}.att.receptance.weight"),
        ];
        let r_b = [
            format!("blk.{layer}.time_mix_receptance.bias"),
            format!("blk.{layer}.time_mix_r.bias"),
            format!("rwkv.blocks.{layer}.att.receptance.bias"),
        ];
        let k_w = [
            format!("blk.{layer}.time_mix_key.weight"),
            format!("blk.{layer}.time_mix_k.weight"),
            format!("rwkv.blocks.{layer}.att.key.weight"),
        ];
        let k_b = [
            format!("blk.{layer}.time_mix_key.bias"),
            format!("blk.{layer}.time_mix_k.bias"),
            format!("rwkv.blocks.{layer}.att.key.bias"),
        ];
        let v_w = [
            format!("blk.{layer}.time_mix_value.weight"),
            format!("blk.{layer}.time_mix_v.weight"),
            format!("rwkv.blocks.{layer}.att.value.weight"),
        ];
        let v_b = [
            format!("blk.{layer}.time_mix_value.bias"),
            format!("blk.{layer}.time_mix_v.bias"),
            format!("rwkv.blocks.{layer}.att.value.bias"),
        ];
        scratch.prequant.reset();
        matmul_linear_batch_strict_with_prequant(
            weights,
            &[&r_w[0], &r_w[1], &r_w[2]],
            &sh_r,
            seq_len,
            hidden_dim,
            vec_dim,
            &mut scratch.prequant,
            &mut r_batch,
        )?;
        add_optional_bias_batch(
            cache,
            &mut r_batch,
            seq_len,
            vec_dim,
            weights,
            &[&r_b[0], &r_b[1], &r_b[2]],
        )?;
        scratch.prequant.reset();
        matmul_linear_batch_strict_with_prequant(
            weights,
            &[&k_w[0], &k_w[1], &k_w[2]],
            &sh_k,
            seq_len,
            hidden_dim,
            vec_dim,
            &mut scratch.prequant,
            &mut k_batch,
        )?;
        add_optional_bias_batch(
            cache,
            &mut k_batch,
            seq_len,
            vec_dim,
            weights,
            &[&k_b[0], &k_b[1], &k_b[2]],
        )?;
        scratch.prequant.reset();
        matmul_linear_batch_strict_with_prequant(
            weights,
            &[&v_w[0], &v_w[1], &v_w[2]],
            &sh_v,
            seq_len,
            hidden_dim,
            vec_dim,
            &mut scratch.prequant,
            &mut v_batch,
        )?;
        add_optional_bias_batch(
            cache,
            &mut v_batch,
            seq_len,
            vec_dim,
            weights,
            &[&v_b[0], &v_b[1], &v_b[2]],
        )?;

        let k_k = cached_optional_f32_with(
            cache,
            weights,
            &[
                &format!("blk.{layer}.time_mix_k_k"),
                &format!("blk.{layer}.time_mix_k_k.weight"),
                &format!("rwkv.blocks.{layer}.att.k_k"),
            ],
            vec_dim,
        )?;
        let k_a = cached_optional_f32_with(
            cache,
            weights,
            &[
                &format!("blk.{layer}.time_mix_k_a"),
                &format!("blk.{layer}.time_mix_k_a.weight"),
                &format!("rwkv.blocks.{layer}.att.k_a"),
            ],
            vec_dim,
        )?;
        let gn_w = cached_optional_f32_with(
            cache,
            weights,
            &[
                &format!("blk.{layer}.time_mix_ln.weight"),
                &format!("rwkv.blocks.{layer}.att.ln_x.weight"),
            ],
            vec_dim,
        )?;
        let gn_b = if gn_w.is_some() {
            cached_optional_f32_with(
                cache,
                weights,
                &[
                    &format!("blk.{layer}.time_mix_ln.bias"),
                    &format!("rwkv.blocks.{layer}.att.ln_x.bias"),
                ],
                vec_dim,
            )?
        } else {
            None
        };
        let r_k = cached_optional_f32_with(
            cache,
            weights,
            &[
                &format!("blk.{layer}.time_mix_r_k"),
                &format!("blk.{layer}.time_mix_r_k.weight"),
                &format!("rwkv.blocks.{layer}.att.r_k"),
            ],
            vec_dim,
        )?;

        let mut wkv_out_batch = vec![0.0_f32; total_v];
        for tok_idx in 0..seq_len {
            let h_range = tok_idx * hidden_dim..(tok_idx + 1) * hidden_dim;
            let v_range = tok_idx * vec_dim..(tok_idx + 1) * vec_dim;
            scratch.r_vec[..vec_dim].copy_from_slice(&r_batch[v_range.clone()]);
            scratch.k_vec[..vec_dim].copy_from_slice(&k_batch[v_range.clone()]);
            scratch.v_vec[..vec_dim].copy_from_slice(&v_batch[v_range.clone()]);
            scratch.shifted_w[..hidden_dim].copy_from_slice(&sh_w[h_range.clone()]);
            scratch.shifted_v[..hidden_dim].copy_from_slice(&sh_v[h_range.clone()]);
            scratch.shifted_a[..hidden_dim].copy_from_slice(&sh_a[h_range.clone()]);
            scratch.shifted_g[..hidden_dim].copy_from_slice(&sh_g[h_range]);

            if layer == 0 {
                scratch.v_first[..vec_dim].copy_from_slice(&scratch.v_vec[..vec_dim]);
                v_first_batch[v_range.clone()].copy_from_slice(&scratch.v_first[..vec_dim]);
            } else {
                scratch.v_first[..vec_dim].copy_from_slice(&v_first_batch[v_range.clone()]);
                scratch.lora_out.resize(vec_dim, 0.0);
                if Self::project_two_stage_lora(
                    weights,
                    &scratch.shifted_v[..hidden_dim],
                    &[
                        &format!("blk.{layer}.time_mix_v1.weight"),
                        &format!("rwkv.blocks.{layer}.att.v1"),
                    ],
                    &[
                        &format!("blk.{layer}.time_mix_v2.weight"),
                        &format!("rwkv.blocks.{layer}.att.v2"),
                    ],
                    Some(&[
                        &format!("blk.{layer}.time_mix_v0"),
                        &format!("blk.{layer}.time_mix_v0.weight"),
                        &format!("rwkv.blocks.{layer}.att.v0"),
                    ]),
                    cache,
                    false,
                    false,
                    &mut scratch.lora_tmp,
                    &mut scratch.lora_out[..vec_dim],
                )? {
                    for ((val, &v_first_elem), &nu) in scratch.v_vec[..vec_dim]
                        .iter_mut()
                        .zip(scratch.v_first[..vec_dim].iter())
                        .zip(scratch.lora_out[..vec_dim].iter())
                    {
                        *val += (v_first_elem - *val) * sigmoid_f32(nu);
                    }
                }
            }

            Self::compute_authoritative_w_a_g(cache, layer, hidden_dim, vec_dim, weights, scratch)?;

            if let Some(kk_slice) = k_k.as_deref() {
                for head_idx in 0..n_heads {
                    let range = head_idx * head_size..(head_idx + 1) * head_size;
                    let mut sq_sum = 0.0_f32;
                    for (&k_val, &kk_val) in scratch.k_vec[range.clone()]
                        .iter()
                        .zip(kk_slice[range.clone()].iter())
                    {
                        let prod = k_val * kk_val;
                        sq_sum += prod * prod;
                    }
                    let inv_norm = 1.0_f32 / (sq_sum.sqrt().max(1e-12_f32));
                    for ((dst_neg, dst_pos), ((&k_val, &kk_val), &a_val)) in scratch.k_neg_kk
                        [range.clone()]
                    .iter_mut()
                    .zip(scratch.k_kk_a[range.clone()].iter_mut())
                    .zip(
                        scratch.k_vec[range.clone()]
                            .iter()
                            .zip(kk_slice[range.clone()].iter())
                            .zip(scratch.a_vec[range.clone()].iter()),
                    ) {
                        let kk = k_val * kk_val * inv_norm;
                        *dst_neg = -kk;
                        *dst_pos = kk * a_val;
                    }
                }
            } else {
                for ((dst_neg, dst_pos), (&k_val, &a_val)) in scratch.k_neg_kk[..vec_dim]
                    .iter_mut()
                    .zip(scratch.k_kk_a[..vec_dim].iter_mut())
                    .zip(
                        scratch.k_vec[..vec_dim]
                            .iter()
                            .zip(scratch.a_vec[..vec_dim].iter()),
                    )
                {
                    *dst_neg = -k_val;
                    *dst_pos = k_val * a_val;
                }
            }
            if let Some(ka_slice) = k_a.as_deref() {
                for ((k_val, &a_val), &ka_val) in scratch.k_vec[..vec_dim]
                    .iter_mut()
                    .zip(scratch.a_vec[..vec_dim].iter())
                    .zip(ka_slice.iter())
                {
                    *k_val *= 1.0_f32 + (a_val - 1.0_f32) * ka_val;
                }
            }

            rwkv7_wkv_delta_rule_step_f32(
                wkv_state,
                &mut scratch.wkv_out[..vec_dim],
                &scratch.r_vec[..vec_dim],
                &scratch.w_decay[..vec_dim],
                &scratch.k_vec[..vec_dim],
                &scratch.v_vec[..vec_dim],
                &scratch.k_neg_kk[..vec_dim],
                &scratch.k_kk_a[..vec_dim],
                n_heads,
                head_size,
            )?;

            if let Some(gw) = gn_w.as_deref() {
                for head_idx in 0..n_heads {
                    let range = head_idx * head_size..(head_idx + 1) * head_size;
                    let bias_slice = gn_b.as_deref().map(|b| &b[range.clone()]);
                    layernorm_optional_bias(
                        &mut scratch.ln_tmp[range.clone()],
                        &scratch.wkv_out[range.clone()],
                        Some(&gw[range.clone()]),
                        bias_slice,
                        RWKV7_GROUP_NORM_EPS,
                    )?;
                    scratch.wkv_out[range.clone()].copy_from_slice(&scratch.ln_tmp[range]);
                }
            }
            if let Some(rk_slice) = r_k.as_deref() {
                for head_idx in 0..n_heads {
                    let range = head_idx * head_size..(head_idx + 1) * head_size;
                    let mut bonus = 0.0_f32;
                    for ((&r_val, &k_val), &rk_val) in scratch.r_vec[range.clone()]
                        .iter()
                        .zip(scratch.k_vec[range.clone()].iter())
                        .zip(rk_slice[range.clone()].iter())
                    {
                        bonus += r_val * k_val * rk_val;
                    }
                    for (dst, &v_val) in scratch.wkv_out[range.clone()]
                        .iter_mut()
                        .zip(scratch.v_vec[range].iter())
                    {
                        *dst += bonus * v_val;
                    }
                }
            }
            for (dst, &gate) in scratch.wkv_out[..vec_dim]
                .iter_mut()
                .zip(scratch.g_vec[..vec_dim].iter())
            {
                *dst *= gate;
            }
            wkv_out_batch[v_range].copy_from_slice(&scratch.wkv_out[..vec_dim]);
        }

        let mut tm_out_batch = vec![0.0_f32; total_h];
        let out_w = [
            format!("blk.{layer}.time_mix_output.weight"),
            format!("rwkv.blocks.{layer}.att.output.weight"),
        ];
        let out_b = [
            format!("blk.{layer}.time_mix_output.bias"),
            format!("rwkv.blocks.{layer}.att.output.bias"),
        ];
        scratch.prequant.reset();
        matmul_linear_batch_strict_with_prequant(
            weights,
            &[&out_w[0], &out_w[1]],
            &wkv_out_batch,
            seq_len,
            vec_dim,
            hidden_dim,
            &mut scratch.prequant,
            &mut tm_out_batch,
        )?;
        add_optional_bias_batch(
            cache,
            &mut tm_out_batch,
            seq_len,
            hidden_dim,
            weights,
            &[&out_b[0], &out_b[1]],
        )?;
        for (h, &o) in scratch.hidden_batch[..total_h]
            .iter_mut()
            .zip(tm_out_batch.iter())
        {
            *h += o;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "batched RWKV prefill layer executes batched/sequential time-mix then batched CMix GEMM"
    )]
    fn execute_prefill_layer(
        &self,
        cache: Option<&CachedModelState>,
        authoritative: bool,
        layer: usize,
        seq_len: usize,
        weights: &dyn ModelWeights,
        v_first_batch: &mut [f32],
        slot_buf: &mut [f32],
        scratch: &mut RwkvScratch,
    ) -> Result<(), K3Error> {
        let (hidden_dim, ffn_dim, n_heads, head_size) = self.effective_dims();
        let (prev_both, wkv_state) = slot_buf.split_at_mut(2 * hidden_dim);
        let (prev_time_shift, prev_chan_shift) = prev_both.split_at_mut(hidden_dim);

        if authoritative {
            self.execute_time_mix_authoritative_prefill(
                cache,
                layer,
                seq_len,
                n_heads,
                head_size,
                weights,
                v_first_batch,
                prev_time_shift,
                wkv_state,
                scratch,
            )?;
        } else {
            for tok_idx in 0..seq_len {
                let h_range = tok_idx * hidden_dim..(tok_idx + 1) * hidden_dim;
                scratch.hidden[..hidden_dim]
                    .copy_from_slice(&scratch.hidden_batch[h_range.clone()]);
                self.execute_time_mix_compat(
                    cache,
                    layer,
                    n_heads,
                    head_size,
                    weights,
                    prev_time_shift,
                    wkv_state,
                    scratch,
                )?;
                scratch.hidden_batch[h_range].copy_from_slice(&scratch.hidden[..hidden_dim]);
            }
        }

        self.execute_channel_mix_prefill(
            cache,
            authoritative,
            layer,
            seq_len,
            hidden_dim,
            ffn_dim,
            weights,
            prev_chan_shift,
            scratch,
        )
    }
}

fn lora_rank_for_w1(view: &jero_core::TensorView<'_>, in_dim: usize) -> Result<usize, K3Error> {
    let shape = view.shape();
    if shape.len() == 2 {
        if shape[0] == in_dim && shape[1] > 0 {
            return Ok(shape[1]);
        }
        if shape[1] == in_dim && shape[0] > 0 {
            return Ok(shape[0]);
        }
    }
    let elems = view.num_elements();
    if elems > 0 && elems % in_dim == 0 {
        return Ok(elems / in_dim);
    }
    Err(tensor_bounds_err(
        view,
        format!("cannot infer RWKV LoRA rank from shape {shape:?} and in_dim {in_dim}"),
    ))
}

impl ArchRecipe for Rwkv7Recipe {
    fn architecture_id(&self) -> &'static str {
        self.architecture
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        is_supported_quant(quant)
    }

    fn prefill_step(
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
                architecture: self.architecture.to_owned(),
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

        let (hidden_dim, ffn_dim, n_heads, head_size) = self.effective_dims();
        let vec_dim = n_heads * head_size;
        let slot_floats = 2 * hidden_dim + vec_dim * head_size;
        let num_layers = self.num_layers.max(1);
        let cache_arc = model_cache_for(weights);
        let cache = cache_arc.as_deref();
        let authoritative = cached_is_rwkv7_authoritative_with(cache, || {
            has_any_tensor(weights, AUTHORITATIVE_PROBE_NAMES)
        });
        let compute_logits = ctx.compute_logits();
        let mut scratch = RwkvScratch::default();

        if seq_len == 1 {
            let (logits_buf, kv_cache, _) = ctx.buffers_and_scratch_mut();
            let step_logits = if compute_logits { logits_buf } else { &mut [] };
            self.execute_single_token(
                prompt[0],
                start_pos,
                step_logits,
                kv_cache,
                weights,
                &mut scratch,
            )?;
            let _ = ctx.advance_position(1)?;
            return Ok(());
        }

        scratch.resize_prefill(seq_len, hidden_dim, ffn_dim, vec_dim);
        for (tok_idx, &tok) in prompt.iter().enumerate() {
            let dst = &mut scratch.hidden_batch[tok_idx * hidden_dim..(tok_idx + 1) * hidden_dim];
            embed_token_into(tok, hidden_dim, weights, dst)?;
            if authoritative {
                self.apply_embd_ln0(cache, weights, dst, &mut scratch.x_norm[..hidden_dim])?;
            }
        }

        let mut slot_buf = vec![0.0_f32; slot_floats];
        let mut v_first_batch = vec![0.0_f32; if authoritative { seq_len * vec_dim } else { 0 }];
        let (final_logits, kv_cache, _) = ctx.buffers_and_scratch_mut();
        let logits_len = final_logits.len();
        let mut arena = PingPongRecurrentArena::open(kv_cache, num_layers, slot_floats);
        if start_pos == 0 {
            arena.reset();
        }
        for layer in 0..num_layers {
            arena.read_slot(layer, &mut slot_buf[..slot_floats]);
            self.execute_prefill_layer(
                cache,
                authoritative,
                layer,
                seq_len,
                weights,
                &mut v_first_batch,
                &mut slot_buf[..slot_floats],
                &mut scratch,
            )?;
            arena.write_staging_slot(layer, &slot_buf[..slot_floats]);
        }

        let step_num = u32::try_from(end_pos).unwrap_or(u32::MAX);
        if compute_logits && logits_len > 0 {
            let last_range = (seq_len - 1) * hidden_dim..seq_len * hidden_dim;
            finalize_scaled_logits_with_prequant(
                cache,
                &scratch.hidden_batch[last_range],
                self.rms_eps,
                1.0,
                authoritative,
                final_logits,
                weights,
                &mut scratch.norm_final[..hidden_dim],
                &mut scratch.prequant,
            )?;
        }
        arena.commit(step_num);

        let _ = ctx.advance_position(seq_len)?;
        Ok(())
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        with_tls_scratch(&RWKV_DECODE_SCRATCH, |scratch| {
            run_decode_with(ctx, self.architecture, |tok, pos, kv, logits| {
                self.execute_single_token(tok, pos, logits, kv, weights, scratch)
            })
        })
    }
}

std::thread_local! {
    static RWKV_DECODE_SCRATCH: std::cell::RefCell<Option<RwkvScratch>> =
        const { std::cell::RefCell::new(None) };
}
