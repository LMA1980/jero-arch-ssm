//! `Mamba-1` and `Mamba-2` selective state-space recipes, cached layer params, and batched prefill.

use std::sync::Arc;

use jero_core::{ArchRecipe, ExecutionContext, K3Error, ModelWeights, QuantType};
use jero_kernels_rvv::{
    mamba2_conv1d_silu_chunk_f32, mamba2_conv1d_silu_step, mamba2_ssd_chunk_scan_f32,
    mamba2_ssd_state_step_f32, silu_scalar_f32, softplus_f32,
};
#[cfg(not(miri))]
use rayon::prelude::*;

use crate::arena::PingPongRecurrentArena;
use crate::cache::{
    CachedModelState, cached_is_mamba1_with, cached_mamba_a_neg_with, cached_mamba1_layer_with,
    cached_mamba2_layer_with, cached_mamba2_max_conv_channels_with, cached_optional_f32_with,
    cached_required_f32_with, cached_ssm_input_norm_with, model_cache_for,
};
use crate::dense::{finalize_scaled_logits, rmsnorm_standard, run_decode_with};
use crate::weights::{
    PrequantizedInput, embed_token_into, has_any_tensor, is_supported_quant,
    matmul_linear_batch_strict_with_prequant, project_linear_into_with_prequant,
    project_named_into_with_prequant, resolve_required_tensor, tensor_bounds_err,
};

#[inline]
pub(crate) fn resolve_divisible_ssm_geometry(
    d_inner: usize,
    requested_heads: usize,
    requested_groups: usize,
) -> (usize, usize, usize) {
    let inner = d_inner.max(1);
    let mut n_heads = requested_heads.clamp(1, inner);
    while n_heads > 1 && inner % n_heads != 0 {
        n_heads -= 1;
    }
    let head_dim = (inner / n_heads).max(1);
    let mut n_groups = requested_groups.clamp(1, n_heads);
    while n_groups > 1 && n_heads % n_groups != 0 {
        n_groups -= 1;
    }
    (n_heads, head_dim, n_groups)
}

#[derive(Debug)]
pub(crate) struct Mamba2LayerParams {
    pub(crate) conv_channels: usize,
    pub(crate) conv_is_xbc: bool,
    pub(crate) conv_weight: Arc<[f32]>,
    pub(crate) conv_bias: Option<Arc<[f32]>>,
    pub(crate) dt_bias: Option<Arc<[f32]>>,
    pub(crate) a_neg: Arc<[f32]>,
    pub(crate) d_skip: Arc<[f32]>,
    pub(crate) ssm_norm: Option<Arc<[f32]>>,
}

#[derive(Debug)]
pub(crate) struct Mamba1LayerParams {
    pub(crate) dt_rank: usize,
    pub(crate) conv_weight: Arc<[f32]>,
    pub(crate) conv_bias: Option<Arc<[f32]>>,
    pub(crate) dt_bias: Option<Arc<[f32]>>,
    pub(crate) a_neg: Arc<[f32]>,
    pub(crate) d_skip: Arc<[f32]>,
    pub(crate) in_proj_name: String,
    pub(crate) x_proj_name: String,
    pub(crate) dt_proj_name: String,
    pub(crate) out_proj_name: String,
}

pub(crate) fn read_ssm_input_norm(
    cache: Option<&CachedModelState>,
    weights: &dyn ModelWeights,
    layer: usize,
    hidden_dim: usize,
) -> Result<Arc<[f32]>, K3Error> {
    cached_ssm_input_norm_with(cache, layer, || {
        let n_attn = format!("blk.{layer}.attn_norm.weight");
        let n_op = format!("blk.{layer}.operator_norm.weight");
        let n_ssm = format!("blk.{layer}.ssm_norm.weight");
        let n_b = format!("backbone.layers.{layer}.norm.weight");
        let n_hf = format!("model.layers.{layer}.input_layernorm.weight");
        cached_required_f32_with(
            cache,
            weights,
            &[&n_attn, &n_op, &n_ssm, &n_b, &n_hf],
            hidden_dim,
        )
    })
}

pub(crate) fn probe_ssm_conv_channels(
    weights: &dyn ModelWeights,
    layer: usize,
    d_inner: usize,
    d_conv: usize,
    n_groups: usize,
    d_state: usize,
) -> Result<(usize, bool), K3Error> {
    let cw_g = format!("blk.{layer}.ssm_conv1d.weight");
    let cw_b = format!("backbone.layers.{layer}.mixer.conv1d.weight");
    let cw_h = format!("model.layers.{layer}.mamba.conv1d.weight");
    let view = resolve_required_tensor(weights, &[&cw_g, &cw_b, &cw_h])?;
    let elems = view.num_elements();
    let xbc_channels = d_inner + 2 * n_groups * d_state;
    if elems == xbc_channels * d_conv {
        Ok((xbc_channels, true))
    } else if elems == d_inner * d_conv {
        Ok((d_inner, false))
    } else {
        Err(tensor_bounds_err(
            &view,
            format!(
                "ssm_conv1d elements {elems} match neither d_inner*d_conv ({}) nor xBC*d_conv ({})",
                d_inner * d_conv,
                xbc_channels * d_conv
            ),
        ))
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "loads and caches Mamba-2 layer conv, dt, A, D, and optional gated RMSNorm weights"
)]
pub(crate) fn load_mamba2_layer_params(
    cache: Option<&CachedModelState>,
    weights: &dyn ModelWeights,
    layer: usize,
    d_inner: usize,
    d_conv: usize,
    d_state: usize,
    n_heads: usize,
    n_groups: usize,
) -> Result<Arc<Mamba2LayerParams>, K3Error> {
    cached_mamba2_layer_with(
        cache,
        (layer, d_inner, d_conv, d_state, n_heads, n_groups),
        || {
            let (conv_channels, conv_is_xbc) =
                probe_ssm_conv_channels(weights, layer, d_inner, d_conv, n_groups, d_state)?;

            let conv_weight_gguf = format!("blk.{layer}.ssm_conv1d.weight");
            let conv_weight_bb = format!("backbone.layers.{layer}.mixer.conv1d.weight");
            let conv_weight_hf = format!("model.layers.{layer}.mamba.conv1d.weight");
            let conv_weight = cached_required_f32_with(
                cache,
                weights,
                &[&conv_weight_gguf, &conv_weight_bb, &conv_weight_hf],
                conv_channels * d_conv,
            )?;

            let conv_bias_gguf = format!("blk.{layer}.ssm_conv1d.bias");
            let conv_bias_bb = format!("backbone.layers.{layer}.mixer.conv1d.bias");
            let conv_bias_hf = format!("model.layers.{layer}.mamba.conv1d.bias");
            let conv_bias = cached_optional_f32_with(
                cache,
                weights,
                &[&conv_bias_gguf, &conv_bias_bb, &conv_bias_hf],
                conv_channels,
            )?;

            let dt_bias_gguf = format!("blk.{layer}.ssm_dt.bias");
            let dt_bias_bb = format!("backbone.layers.{layer}.mixer.dt_bias");
            let dt_bias_hf = format!("model.layers.{layer}.mamba.dt_bias");
            let dt_bias = cached_optional_f32_with(
                cache,
                weights,
                &[&dt_bias_gguf, &dt_bias_bb, &dt_bias_hf],
                n_heads,
            )?;

            let a_log_gguf = format!("blk.{layer}.ssm_a");
            let a_log_bb = format!("backbone.layers.{layer}.mixer.A_log");
            let a_log_hf = format!("model.layers.{layer}.mamba.A_log");
            let a_neg = cached_mamba_a_neg_with(
                cache,
                weights,
                &[&a_log_gguf, &a_log_bb, &a_log_hf],
                n_heads,
            )?;

            let skip_d_gguf = format!("blk.{layer}.ssm_d");
            let skip_d_bb = format!("backbone.layers.{layer}.mixer.D");
            let skip_d_hf = format!("model.layers.{layer}.mamba.D");
            let d_skip = cached_required_f32_with(
                cache,
                weights,
                &[&skip_d_gguf, &skip_d_bb, &skip_d_hf],
                n_heads,
            )?;

            let n_attn = format!("blk.{layer}.attn_norm.weight");
            let n_op = format!("blk.{layer}.operator_norm.weight");
            let n_b = format!("backbone.layers.{layer}.norm.weight");
            let n_hf = format!("model.layers.{layer}.input_layernorm.weight");
            let has_separate_in_norm = has_any_tensor(weights, &[&n_attn, &n_op, &n_b, &n_hf]);
            let ssm_norm = if has_separate_in_norm {
                let sn_g = format!("blk.{layer}.ssm_norm.weight");
                let sn_b = format!("backbone.layers.{layer}.mixer.norm.weight");
                let sn_h = format!("model.layers.{layer}.mamba.norm.weight");
                cached_optional_f32_with(cache, weights, &[&sn_g, &sn_b, &sn_h], d_inner)?
            } else {
                let sn_b = format!("backbone.layers.{layer}.mixer.norm.weight");
                let sn_h = format!("model.layers.{layer}.mamba.norm.weight");
                cached_optional_f32_with(cache, weights, &[&sn_b, &sn_h], d_inner)?
            };

            Ok(Arc::new(Mamba2LayerParams {
                conv_channels,
                conv_is_xbc,
                conv_weight,
                conv_bias,
                dt_bias,
                a_neg,
                d_skip,
                ssm_norm,
            }))
        },
    )
}

fn load_mamba1_layer_params(
    cache: Option<&CachedModelState>,
    weights: &dyn ModelWeights,
    layer: usize,
    d_inner: usize,
    d_conv: usize,
    d_state: usize,
) -> Result<Arc<Mamba1LayerParams>, K3Error> {
    cached_mamba1_layer_with(cache, (layer, d_inner, d_conv, d_state), || {
        let dt_rank = resolve_mamba1_dt_rank(weights, layer, d_inner, d_state)?;
        let cw_g = format!("blk.{layer}.ssm_conv1d.weight");
        let cw_b = format!("backbone.layers.{layer}.mixer.conv1d.weight");
        let cw_m = format!("model.layers.{layer}.mamba.conv1d.weight");
        let conv_weight =
            cached_required_f32_with(cache, weights, &[&cw_g, &cw_b, &cw_m], d_inner * d_conv)?;

        let conv_bias_gguf = format!("blk.{layer}.ssm_conv1d.bias");
        let conv_bias_bb = format!("backbone.layers.{layer}.mixer.conv1d.bias");
        let conv_bias_hf = format!("model.layers.{layer}.mamba.conv1d.bias");
        let conv_bias = cached_optional_f32_with(
            cache,
            weights,
            &[&conv_bias_gguf, &conv_bias_bb, &conv_bias_hf],
            d_inner,
        )?;

        let dt_bias_gguf = format!("blk.{layer}.ssm_dt.bias");
        let dt_bias_bb = format!("backbone.layers.{layer}.mixer.dt_proj.bias");
        let dt_bias_hf = format!("model.layers.{layer}.mamba.dt_proj.bias");
        let dt_bias = cached_optional_f32_with(
            cache,
            weights,
            &[&dt_bias_gguf, &dt_bias_bb, &dt_bias_hf],
            d_inner,
        )?;

        let a_g = format!("blk.{layer}.ssm_a");
        let a_b = format!("backbone.layers.{layer}.mixer.A_log");
        let a_m = format!("model.layers.{layer}.mamba.A_log");
        let a_neg =
            cached_mamba_a_neg_with(cache, weights, &[&a_g, &a_b, &a_m], d_inner * d_state)?;

        let skip_d_gguf = format!("blk.{layer}.ssm_d");
        let skip_d_bb = format!("backbone.layers.{layer}.mixer.D");
        let skip_d_hf = format!("model.layers.{layer}.mamba.D");
        let d_skip = cached_required_f32_with(
            cache,
            weights,
            &[&skip_d_gguf, &skip_d_bb, &skip_d_hf],
            d_inner,
        )?;

        let in_g = format!("blk.{layer}.ssm_in.weight");
        let in_b = format!("backbone.layers.{layer}.mixer.in_proj.weight");
        let in_m = format!("model.layers.{layer}.mamba.in_proj.weight");
        let in_proj_name = resolve_required_tensor(weights, &[&in_g, &in_b, &in_m])?
            .name()
            .to_owned();
        let x_g = format!("blk.{layer}.ssm_x.weight");
        let x_b = format!("backbone.layers.{layer}.mixer.x_proj.weight");
        let x_m = format!("model.layers.{layer}.mamba.x_proj.weight");
        let x_proj_name = resolve_required_tensor(weights, &[&x_g, &x_b, &x_m])?
            .name()
            .to_owned();
        let dt_g = format!("blk.{layer}.ssm_dt.weight");
        let dt_b = format!("backbone.layers.{layer}.mixer.dt_proj.weight");
        let dt_m = format!("model.layers.{layer}.mamba.dt_proj.weight");
        let dt_proj_name = resolve_required_tensor(weights, &[&dt_g, &dt_b, &dt_m])?
            .name()
            .to_owned();
        let out_g = format!("blk.{layer}.ssm_out.weight");
        let out_b = format!("backbone.layers.{layer}.mixer.out_proj.weight");
        let out_m = format!("model.layers.{layer}.mamba.out_proj.weight");
        let out_proj_name = resolve_required_tensor(weights, &[&out_g, &out_b, &out_m])?
            .name()
            .to_owned();

        Ok(Arc::new(Mamba1LayerParams {
            dt_rank,
            conv_weight,
            conv_bias,
            dt_bias,
            a_neg,
            d_skip,
            in_proj_name,
            x_proj_name,
            dt_proj_name,
            out_proj_name,
        }))
    })
}

pub(crate) fn apply_grouped_ssm_norm(
    y: &mut [f32],
    weight: &[f32],
    n_groups: usize,
    rms_eps: f32,
    tmp: &mut [f32],
) -> Result<(), K3Error> {
    let d_inner = y.len();
    let groups = n_groups.max(1);
    let group_dim = d_inner / groups;
    if d_inner == 0 || weight.len() != d_inner || d_inner % groups != 0 || tmp.len() < group_dim {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "ssm_norm.weight".to_owned(),
            offset: 0,
            byte_len: size_of_val(y),
            buffer_len: size_of_val(weight),
            reason: format!(
                "invalid Mamba-2 ssm_norm geometry: d_inner={d_inner}, weight={}, groups={groups}",
                weight.len()
            ),
        });
    }
    let scratch = &mut tmp[..group_dim];
    for g in 0..groups {
        let off = g * group_dim;
        let slice = &mut y[off..off + group_dim];
        rmsnorm_standard(scratch, slice, &weight[off..off + group_dim], rms_eps)?;
        slice.copy_from_slice(scratch);
    }
    Ok(())
}

/// Reusable scratch buffers for Mamba-1 and Mamba-2 single-token and batched execution.
#[derive(Debug, Default)]
pub(crate) struct MambaScratch {
    pub(crate) hidden: Vec<f32>,
    pub(crate) normed: Vec<f32>,
    pub(crate) in_proj: Vec<f32>,
    pub(crate) z_seq: Vec<f32>,
    pub(crate) xbc_seq: Vec<f32>,
    pub(crate) dt_seq: Vec<f32>,
    pub(crate) x_proj_seq: Vec<f32>,
    pub(crate) conv_out: Vec<f32>,
    pub(crate) ssm_y: Vec<f32>,
    pub(crate) out_proj: Vec<f32>,
    pub(crate) norm_tmp: Vec<f32>,
    pub(crate) slot_buf: Vec<f32>,
    pub(crate) prequant: PrequantizedInput,
}

/// Runs batched multi-token Mamba-2 SSD prefill from pre-normalized `norm_seq` (`[seq_len, hidden_dim]`),
/// updating `slot_buf` (`conv_state` + `ssm_state`) and writing `[seq_len, hidden_dim]` output into
/// `scratch.out_proj`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "shared Mamba-2 batched prefill helper reused across Mamba2, Hybrid, and Nemotron-H recipes"
)]
pub(crate) fn run_mamba2_layer_prefill_into(
    cache: Option<&CachedModelState>,
    layer: usize,
    seq_len: usize,
    hidden_dim: usize,
    norm_seq: &[f32],
    d_inner: usize,
    d_conv: usize,
    d_state: usize,
    n_heads: usize,
    head_dim: usize,
    n_groups: usize,
    rms_eps: f32,
    conv_state: &mut [f32],
    ssm_state: &mut [f32],
    weights: &dyn ModelWeights,
    scratch: &mut MambaScratch,
) -> Result<(), K3Error> {
    let bc_dim = n_groups * d_state;
    let proj_dim = 2 * d_inner + 2 * bc_dim + n_heads;

    scratch.in_proj.resize(seq_len * proj_dim, 0.0);
    let in_g = format!("blk.{layer}.ssm_in.weight");
    let in_b = format!("backbone.layers.{layer}.mixer.in_proj.weight");
    let in_m = format!("model.layers.{layer}.mamba.in_proj.weight");
    scratch.prequant.reset();
    matmul_linear_batch_strict_with_prequant(
        weights,
        &[&in_g, &in_b, &in_m],
        norm_seq,
        seq_len,
        hidden_dim,
        proj_dim,
        &mut scratch.prequant,
        &mut scratch.in_proj[..seq_len * proj_dim],
    )?;

    let params = load_mamba2_layer_params(
        cache, weights, layer, d_inner, d_conv, d_state, n_heads, n_groups,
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
        scratch.x_proj_seq.resize(seq_len * bc_dim, 0.0);
        scratch.norm_tmp.resize(seq_len * bc_dim, 0.0);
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
    let out_b = format!("backbone.layers.{layer}.mixer.out_proj.weight");
    let out_m = format!("model.layers.{layer}.mamba.out_proj.weight");
    scratch.prequant.reset();
    matmul_linear_batch_strict_with_prequant(
        weights,
        &[&out_g, &out_b, &out_m],
        &scratch.ssm_y[..seq_len * d_inner],
        seq_len,
        d_inner,
        hidden_dim,
        &mut scratch.prequant,
        &mut scratch.out_proj[..seq_len * hidden_dim],
    )
}

/// Runs one Mamba-2 SSD layer step (`z, x, B, C, dt`, optional `xBC` conv1d, optional gated `ssm_norm`).
#[expect(
    clippy::too_many_arguments,
    reason = "shared Mamba2 single-step SSM update reads/writes ping-pong recurrent slices"
)]
pub(crate) fn run_mamba2_layer_step(
    cache: Option<&CachedModelState>,
    layer: usize,
    x_norm: &[f32],
    hidden: &mut [f32],
    conv_state: &mut [f32],
    ssm_state: &mut [f32],
    d_inner: usize,
    d_conv: usize,
    d_state: usize,
    n_heads: usize,
    head_dim: usize,
    n_groups: usize,
    rms_eps: f32,
    weights: &dyn ModelWeights,
    scratch: &mut MambaScratch,
) -> Result<(), K3Error> {
    let hidden_dim = hidden.len();
    let bc_dim = n_groups * d_state;
    let proj_dim = 2 * d_inner + 2 * bc_dim + n_heads;
    scratch.in_proj.resize(proj_dim, 0.0);

    let in_g = format!("blk.{layer}.ssm_in.weight");
    let in_b = format!("backbone.layers.{layer}.mixer.in_proj.weight");
    let in_m = format!("model.layers.{layer}.mamba.in_proj.weight");
    scratch.prequant.reset();
    project_linear_into_with_prequant(
        weights,
        &[&in_g, &in_b, &in_m],
        x_norm,
        &mut scratch.prequant,
        &mut scratch.in_proj[..proj_dim],
    )?;

    let params = load_mamba2_layer_params(
        cache, weights, layer, d_inner, d_conv, d_state, n_heads, n_groups,
    )?;

    let z_gate = &scratch.in_proj[0..d_inner];
    let xbc_in = &scratch.in_proj[d_inner..d_inner + params.conv_channels];
    let b_off = 2 * d_inner;
    let c_off = b_off + bc_dim;
    let dt_off = c_off + bc_dim;
    let dt_raw = &scratch.in_proj[dt_off..dt_off + n_heads];

    scratch.conv_out.resize(params.conv_channels, 0.0);
    let conv_state_len = params.conv_channels * (d_conv - 1);
    mamba2_conv1d_silu_step(
        &mut conv_state[..conv_state_len],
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
    let out_b = format!("backbone.layers.{layer}.mixer.out_proj.weight");
    let out_m = format!("model.layers.{layer}.mamba.out_proj.weight");
    scratch.prequant.reset();
    project_linear_into_with_prequant(
        weights,
        &[&out_g, &out_b, &out_m],
        &scratch.ssm_y[..d_inner],
        &mut scratch.prequant,
        &mut scratch.out_proj[..hidden_dim],
    )?;
    for (h, &o) in hidden.iter_mut().zip(scratch.out_proj[..hidden_dim].iter()) {
        *h += o;
    }
    Ok(())
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "single-channel Mamba-1 diagonal state update shared by sequential and parallel scans"
)]
fn mamba1_update_channel(
    s_row: &mut [f32],
    a_row: &[f32],
    x_val: f32,
    dt_raw: f32,
    dt_bias: f32,
    b_vec: &[f32],
    c_vec: &[f32],
    d_skip: f32,
    z_val: f32,
) -> f32 {
    let dt = softplus_f32(dt_raw + dt_bias);
    let dx = dt * x_val;
    let mut y = d_skip * x_val;
    for ((s, &a), (&b, &c)) in s_row
        .iter_mut()
        .zip(a_row.iter())
        .zip(b_vec.iter().zip(c_vec.iter()))
    {
        let decay = (dt * a).exp();
        let s_new = *s * decay + dx * b;
        *s = s_new;
        y += s_new * c;
    }
    y * silu_scalar_f32(z_val)
}

#[cfg(not(miri))]
#[derive(Clone, Copy)]
struct DisjointSsmYOut {
    ptr: usize,
    seq_len: usize,
    d_inner: usize,
}

/// Runs one Mamba-1 layer step (`in_proj` `[x, z]`, `conv1d`, `ssm_x` -> `[dt_low, B, C]`, `ssm_dt`,
/// `[d_inner, d_state]` diagonal scan, `ssm_out`).
#[expect(
    clippy::too_many_arguments,
    reason = "Mamba-1 selective scan updates conv_state and diagonal [d_inner, d_state] ssm_state"
)]
fn mamba1_state_step_f32(
    ssm_state: &mut [f32],
    out: &mut [f32],
    x_conv: &[f32],
    dt_raw: &[f32],
    dt_bias: Option<&[f32]>,
    a_neg: &[f32],
    b_vec: &[f32],
    c_vec: &[f32],
    d_skip: &[f32],
    z_gate: &[f32],
    d_inner: usize,
    d_state: usize,
) {
    #[cfg(not(miri))]
    {
        // Only fan out across rayon workers when the diagonal state scan is large enough to
        // amortize per-layer barrier overhead (`mamba-2.8b-hf` has 81,920 floats/layer).
        const CHANNELS_PER_TASK: usize = 256;
        if d_inner.saturating_mul(d_state) >= 524_288 && rayon::current_num_threads() > 1 {
            ssm_state
                .par_chunks_mut(CHANNELS_PER_TASK * d_state)
                .zip(out.par_chunks_mut(CHANNELS_PER_TASK))
                .enumerate()
                .for_each(|(chunk_idx, (s_chunk, out_chunk))| {
                    let p_base = chunk_idx * CHANNELS_PER_TASK;
                    for (local_p, out_slot) in out_chunk.iter_mut().enumerate() {
                        let p = p_base + local_p;
                        let s_row = &mut s_chunk[local_p * d_state..(local_p + 1) * d_state];
                        let a_row = &a_neg[p * d_state..(p + 1) * d_state];
                        *out_slot = mamba1_update_channel(
                            s_row,
                            a_row,
                            x_conv[p],
                            dt_raw[p],
                            dt_bias.map_or(0.0_f32, |b| b[p]),
                            b_vec,
                            c_vec,
                            d_skip[p],
                            z_gate[p],
                        );
                    }
                });
            return;
        }
    }

    for (p, out_slot) in out.iter_mut().enumerate().take(d_inner) {
        let s_row = &mut ssm_state[p * d_state..(p + 1) * d_state];
        let a_row = &a_neg[p * d_state..(p + 1) * d_state];
        *out_slot = mamba1_update_channel(
            s_row,
            a_row,
            x_conv[p],
            dt_raw[p],
            dt_bias.map_or(0.0_f32, |b| b[p]),
            b_vec,
            c_vec,
            d_skip[p],
            z_gate[p],
        );
    }
}

fn resolve_mamba1_dt_rank(
    weights: &dyn ModelWeights,
    layer: usize,
    d_inner: usize,
    d_state: usize,
) -> Result<usize, K3Error> {
    let x_g = format!("blk.{layer}.ssm_x.weight");
    let x_b = format!("backbone.layers.{layer}.mixer.x_proj.weight");
    let x_m = format!("model.layers.{layer}.mamba.x_proj.weight");
    let view = resolve_required_tensor(weights, &[&x_g, &x_b, &x_m])?;
    let elems = view.num_elements();
    if d_inner == 0 || elems % d_inner != 0 {
        return Err(tensor_bounds_err(
            &view,
            format!("Mamba-1 ssm_x elements {elems} not divisible by d_inner {d_inner}"),
        ));
    }
    let out_cols = elems / d_inner;
    let bc_cols = 2 * d_state;
    if out_cols <= bc_cols {
        return Err(tensor_bounds_err(
            &view,
            format!("Mamba-1 ssm_x projection width {out_cols} <= 2*d_state ({bc_cols})"),
        ));
    }
    Ok(out_cols - bc_cols)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Mamba-1 single-token step executes in_proj, conv1d, ssm_x, ssm_dt, scan, and out_proj"
)]
fn run_mamba1_layer_step(
    cache: Option<&CachedModelState>,
    layer: usize,
    x_norm: &[f32],
    hidden: &mut [f32],
    conv_state: &mut [f32],
    ssm_state: &mut [f32],
    d_inner: usize,
    d_conv: usize,
    d_state: usize,
    weights: &dyn ModelWeights,
    scratch: &mut MambaScratch,
) -> Result<(), K3Error> {
    let hidden_dim = hidden.len();
    let params = load_mamba1_layer_params(cache, weights, layer, d_inner, d_conv, d_state)?;

    scratch.in_proj.resize(2 * d_inner, 0.0);
    scratch.prequant.reset();
    project_named_into_with_prequant(
        weights,
        &params.in_proj_name,
        x_norm,
        &mut scratch.prequant,
        &mut scratch.in_proj[..2 * d_inner],
    )?;
    let (x_in, z_gate) = scratch.in_proj[..2 * d_inner].split_at(d_inner);

    scratch.conv_out.resize(d_inner, 0.0);
    mamba2_conv1d_silu_step(
        conv_state,
        x_in,
        &params.conv_weight,
        params.conv_bias.as_deref(),
        &mut scratch.conv_out[..d_inner],
        d_inner,
        d_conv,
    )?;

    let dt_rank = params.dt_rank;
    let x_proj_dim = dt_rank + 2 * d_state;
    scratch.x_proj_seq.resize(x_proj_dim, 0.0);
    scratch.prequant.reset();
    project_named_into_with_prequant(
        weights,
        &params.x_proj_name,
        &scratch.conv_out[..d_inner],
        &mut scratch.prequant,
        &mut scratch.x_proj_seq[..x_proj_dim],
    )?;
    let dt_low = &scratch.x_proj_seq[0..dt_rank];
    let b_vec = &scratch.x_proj_seq[dt_rank..dt_rank + d_state];
    let c_vec = &scratch.x_proj_seq[dt_rank + d_state..x_proj_dim];

    scratch.dt_seq.resize(d_inner, 0.0);
    scratch.prequant.reset();
    project_named_into_with_prequant(
        weights,
        &params.dt_proj_name,
        dt_low,
        &mut scratch.prequant,
        &mut scratch.dt_seq[..d_inner],
    )?;

    scratch.ssm_y.resize(d_inner, 0.0);
    mamba1_state_step_f32(
        ssm_state,
        &mut scratch.ssm_y[..d_inner],
        &scratch.conv_out[..d_inner],
        &scratch.dt_seq[..d_inner],
        params.dt_bias.as_deref(),
        &params.a_neg,
        b_vec,
        c_vec,
        &params.d_skip,
        z_gate,
        d_inner,
        d_state,
    );

    scratch.out_proj.resize(hidden_dim, 0.0);
    scratch.prequant.reset();
    project_named_into_with_prequant(
        weights,
        &params.out_proj_name,
        &scratch.ssm_y[..d_inner],
        &mut scratch.prequant,
        &mut scratch.out_proj[..hidden_dim],
    )?;
    for (h, &o) in hidden.iter_mut().zip(scratch.out_proj[..hidden_dim].iter()) {
        *h += o;
    }
    Ok(())
}

/// Execution recipe for pure Selective State-Space (`Mamba-1` and `Mamba-2`) checkpoints.
///
/// Uses chunked `conv1d + SiLU` and `SSD` scans during multi-token prefill (plus batched
/// `matmul_quant_parallel` projections), single-step kernels during autoregressive decode, and
/// double-buffered ping-pong (`slot_0` / `slot_1`) `O(1)` recurrent state banks independent of `n_ctx`.
#[derive(Debug, Clone)]
pub struct Mamba2Recipe {
    /// Architecture identifier (`"mamba2"` or `"mamba"`).
    pub architecture: &'static str,
    /// Number of recurrent SSM layers.
    pub num_layers: usize,
    /// Model embedding and hidden dimension.
    pub hidden_dim: usize,
    /// Expanded inner SSM channel dimension (`d_inner`, defaults to `2 * hidden_dim` when 0).
    pub d_inner: usize,
    /// Causal depthwise conv kernel width (`d_conv`).
    pub d_conv: usize,
    /// Recurrent SSD state dimension per head (`d_state`).
    pub d_state: usize,
    /// Number of SSD heads (`n_heads`, divides `d_inner`).
    pub n_heads: usize,
    /// Number of B/C parameter groups (`n_groups`, divides `n_heads`).
    pub n_groups: usize,
    /// Vocabulary size for final LM-head logit projection.
    pub vocab_size: usize,
    /// `RMSNorm` epsilon.
    pub rms_eps: f32,
}

impl Default for Mamba2Recipe {
    fn default() -> Self {
        Self::new()
    }
}

impl Mamba2Recipe {
    /// Creates a `Mamba-2` recipe with defaults matching 2.7B production geometry.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            architecture: "mamba2",
            num_layers: 64,
            hidden_dim: 2560,
            d_inner: 5120,
            d_conv: 4,
            d_state: 128,
            n_heads: 80,
            n_groups: 1,
            vocab_size: 50_288,
            rms_eps: 1e-5,
        }
    }

    /// Creates a `Mamba-1` compatibility recipe targeting `"mamba"`.
    #[must_use]
    pub const fn new_mamba() -> Self {
        Self {
            architecture: "mamba",
            num_layers: 48,
            hidden_dim: 2048,
            d_inner: 4096,
            d_conv: 4,
            d_state: 16,
            n_heads: 64,
            n_groups: 1,
            vocab_size: 50_280,
            rms_eps: 1e-5,
        }
    }

    fn effective_dims(&self) -> (usize, usize, usize, usize, usize, usize, usize) {
        let hidden_dim = self.hidden_dim.max(2);
        let d_inner = if self.d_inner == 0 {
            hidden_dim.saturating_mul(2)
        } else {
            self.d_inner
        }
        .max(1);
        let d_conv = self.d_conv.max(2);
        let d_state = self.d_state.max(1);
        let (n_heads, head_dim, n_groups) =
            resolve_divisible_ssm_geometry(d_inner, self.n_heads, self.n_groups);
        (
            hidden_dim, d_inner, d_conv, d_state, n_heads, head_dim, n_groups,
        )
    }

    fn detect_mamba1(&self, cache: Option<&CachedModelState>, weights: &dyn ModelWeights) -> bool {
        cached_is_mamba1_with(cache, || {
            self.architecture == "mamba"
                || has_any_tensor(
                    weights,
                    &[
                        "blk.0.ssm_x.weight",
                        "backbone.layers.0.mixer.x_proj.weight",
                        "model.layers.0.mamba.x_proj.weight",
                    ],
                )
        })
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "batched Mamba-2 prefill executes GEMM in_proj, chunked conv1d+SSD, ssm_norm, and GEMM out_proj"
    )]
    fn run_mamba2_prefill_layer(
        &self,
        cache: Option<&CachedModelState>,
        layer: usize,
        seq_len: usize,
        h_seq: &mut [f32],
        norm_seq: &mut [f32],
        scratch: &mut MambaScratch,
        arena: &mut PingPongRecurrentArena<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let (hidden_dim, d_inner, d_conv, d_state, n_heads, head_dim, n_groups) =
            self.effective_dims();
        let bc_dim = n_groups * d_state;
        let proj_dim = 2 * d_inner + 2 * bc_dim + n_heads;

        let norm_w = read_ssm_input_norm(cache, weights, layer, hidden_dim)?;
        for t in 0..seq_len {
            rmsnorm_standard(
                &mut norm_seq[t * hidden_dim..(t + 1) * hidden_dim],
                &h_seq[t * hidden_dim..(t + 1) * hidden_dim],
                &norm_w,
                self.rms_eps,
            )?;
        }

        scratch.in_proj.resize(seq_len * proj_dim, 0.0);
        let in_g = format!("blk.{layer}.ssm_in.weight");
        let in_b = format!("backbone.layers.{layer}.mixer.in_proj.weight");
        let in_m = format!("model.layers.{layer}.mamba.in_proj.weight");
        scratch.prequant.reset();
        matmul_linear_batch_strict_with_prequant(
            weights,
            &[&in_g, &in_b, &in_m],
            norm_seq,
            seq_len,
            hidden_dim,
            proj_dim,
            &mut scratch.prequant,
            &mut scratch.in_proj[..seq_len * proj_dim],
        )?;

        let params = load_mamba2_layer_params(
            cache, weights, layer, d_inner, d_conv, d_state, n_heads, n_groups,
        )?;
        scratch.z_seq.resize(seq_len * d_inner, 0.0);
        scratch.xbc_seq.resize(seq_len * params.conv_channels, 0.0);
        scratch.dt_seq.resize(seq_len * n_heads, 0.0);
        scratch.x_proj_seq.resize(seq_len * bc_dim, 0.0); // B_seq when !conv_is_xbc
        scratch.norm_tmp.resize(seq_len * bc_dim, 0.0); // C_seq when !conv_is_xbc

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

        let conv_state_elems = params.conv_channels * (d_conv - 1);
        let needed_slot = conv_state_elems.saturating_add(d_inner.saturating_mul(d_state));
        if scratch.slot_buf.len() < needed_slot {
            return Err(K3Error::TensorBoundsError {
                tensor_name: format!("blk.{layer}.ssm_conv1d.weight"),
                offset: 0,
                byte_len: needed_slot,
                buffer_len: scratch.slot_buf.len(),
                reason: format!(
                    "mamba2 slot buffer ({}) smaller than required {needed_slot}",
                    scratch.slot_buf.len()
                ),
            });
        }
        arena.read_slot(layer, &mut scratch.slot_buf);
        let (conv_state, ssm_rest) = scratch.slot_buf.split_at_mut(conv_state_elems);
        let ssm_state = &mut ssm_rest[..d_inner * d_state];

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
            scratch.x_proj_seq.resize(seq_len * bc_dim, 0.0);
            scratch.norm_tmp.resize(seq_len * bc_dim, 0.0);
            scratch.ssm_y.resize(seq_len * d_inner, 0.0);
            for t in 0..seq_len {
                let c_row =
                    &scratch.conv_out[t * params.conv_channels..(t + 1) * params.conv_channels];
                scratch.ssm_y[t * d_inner..(t + 1) * d_inner].copy_from_slice(&c_row[..d_inner]);
                scratch.x_proj_seq[t * bc_dim..(t + 1) * bc_dim]
                    .copy_from_slice(&c_row[d_inner..d_inner + bc_dim]);
                scratch.norm_tmp[t * bc_dim..(t + 1) * bc_dim]
                    .copy_from_slice(&c_row[d_inner + bc_dim..d_inner + 2 * bc_dim]);
            }
            scratch.conv_out[..seq_len * d_inner]
                .copy_from_slice(&scratch.ssm_y[..seq_len * d_inner]);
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
                    self.rms_eps,
                    &mut scratch.norm_tmp,
                )?;
            }
        }

        scratch.out_proj.resize(seq_len * hidden_dim, 0.0);
        let out_g = format!("blk.{layer}.ssm_out.weight");
        let out_b = format!("backbone.layers.{layer}.mixer.out_proj.weight");
        let out_m = format!("model.layers.{layer}.mamba.out_proj.weight");
        scratch.prequant.reset();
        matmul_linear_batch_strict_with_prequant(
            weights,
            &[&out_g, &out_b, &out_m],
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
        arena.write_staging_slot(layer, &scratch.slot_buf);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "batched Mamba-1 prefill runs GEMM in_proj, chunked conv1d, GEMM ssm_x/ssm_dt, diagonal scan, and GEMM out_proj"
    )]
    fn run_mamba1_prefill_layer(
        &self,
        cache: Option<&CachedModelState>,
        layer: usize,
        seq_len: usize,
        h_seq: &mut [f32],
        norm_seq: &mut [f32],
        scratch: &mut MambaScratch,
        arena: &mut PingPongRecurrentArena<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let (hidden_dim, d_inner, d_conv, d_state, _n_heads, _head_dim, _n_groups) =
            self.effective_dims();
        let params = load_mamba1_layer_params(cache, weights, layer, d_inner, d_conv, d_state)?;
        let norm_w = read_ssm_input_norm(cache, weights, layer, hidden_dim)?;
        for t in 0..seq_len {
            rmsnorm_standard(
                &mut norm_seq[t * hidden_dim..(t + 1) * hidden_dim],
                &h_seq[t * hidden_dim..(t + 1) * hidden_dim],
                &norm_w,
                self.rms_eps,
            )?;
        }

        scratch.in_proj.resize(seq_len * 2 * d_inner, 0.0);
        let in_g = format!("blk.{layer}.ssm_in.weight");
        let in_b = format!("backbone.layers.{layer}.mixer.in_proj.weight");
        let in_m = format!("model.layers.{layer}.mamba.in_proj.weight");
        scratch.prequant.reset();
        matmul_linear_batch_strict_with_prequant(
            weights,
            &[&in_g, &in_b, &in_m],
            norm_seq,
            seq_len,
            hidden_dim,
            2 * d_inner,
            &mut scratch.prequant,
            &mut scratch.in_proj[..seq_len * 2 * d_inner],
        )?;

        scratch.xbc_seq.resize(seq_len * d_inner, 0.0);
        scratch.z_seq.resize(seq_len * d_inner, 0.0);
        for t in 0..seq_len {
            let p = &scratch.in_proj[t * 2 * d_inner..(t + 1) * 2 * d_inner];
            scratch.xbc_seq[t * d_inner..(t + 1) * d_inner].copy_from_slice(&p[..d_inner]);
            scratch.z_seq[t * d_inner..(t + 1) * d_inner].copy_from_slice(&p[d_inner..]);
        }

        let conv_state_elems = d_inner * (d_conv - 1);
        arena.read_slot(layer, &mut scratch.slot_buf);
        let (conv_state, ssm_rest) = scratch.slot_buf.split_at_mut(conv_state_elems);
        let ssm_state = &mut ssm_rest[..d_inner * d_state];

        scratch.conv_out.resize(seq_len * d_inner, 0.0);
        mamba2_conv1d_silu_chunk_f32(
            conv_state,
            &scratch.xbc_seq[..seq_len * d_inner],
            &params.conv_weight,
            params.conv_bias.as_deref(),
            &mut scratch.conv_out[..seq_len * d_inner],
            seq_len,
            d_inner,
            d_conv,
        )?;

        let dt_rank = params.dt_rank;
        let x_proj_dim = dt_rank + 2 * d_state;
        scratch.x_proj_seq.resize(seq_len * x_proj_dim, 0.0);
        let x_g = format!("blk.{layer}.ssm_x.weight");
        let x_b = format!("backbone.layers.{layer}.mixer.x_proj.weight");
        let x_m = format!("model.layers.{layer}.mamba.x_proj.weight");
        scratch.prequant.reset();
        matmul_linear_batch_strict_with_prequant(
            weights,
            &[&x_g, &x_b, &x_m],
            &scratch.conv_out[..seq_len * d_inner],
            seq_len,
            d_inner,
            x_proj_dim,
            &mut scratch.prequant,
            &mut scratch.x_proj_seq[..seq_len * x_proj_dim],
        )?;

        // Pack dt_low rows contiguously in scratch.norm_tmp for batched ssm_dt projection.
        scratch.norm_tmp.resize(seq_len * dt_rank, 0.0);
        for t in 0..seq_len {
            scratch.norm_tmp[t * dt_rank..(t + 1) * dt_rank]
                .copy_from_slice(&scratch.x_proj_seq[t * x_proj_dim..t * x_proj_dim + dt_rank]);
        }
        scratch.dt_seq.resize(seq_len * d_inner, 0.0);
        let dt_g = format!("blk.{layer}.ssm_dt.weight");
        let dt_b = format!("backbone.layers.{layer}.mixer.dt_proj.weight");
        let dt_m = format!("model.layers.{layer}.mamba.dt_proj.weight");
        scratch.prequant.reset();
        matmul_linear_batch_strict_with_prequant(
            weights,
            &[&dt_g, &dt_b, &dt_m],
            &scratch.norm_tmp[..seq_len * dt_rank],
            seq_len,
            dt_rank,
            d_inner,
            &mut scratch.prequant,
            &mut scratch.dt_seq[..seq_len * d_inner],
        )?;

        scratch.ssm_y.resize(seq_len * d_inner, 0.0);
        #[cfg(not(miri))]
        let ran_parallel_scan = if d_inner >= 256 && rayon::current_num_threads() > 1 {
            const CHANNELS_PER_TASK: usize = 64;
            let y_out = DisjointSsmYOut {
                ptr: scratch.ssm_y.as_mut_ptr() as usize,
                seq_len,
                d_inner,
            };
            let dt_bias = params.dt_bias.as_deref();
            let a_neg = &params.a_neg;
            let d_skip = &params.d_skip;
            let conv_out = &scratch.conv_out[..seq_len * d_inner];
            let dt_seq = &scratch.dt_seq[..seq_len * d_inner];
            let x_proj_seq = &scratch.x_proj_seq[..seq_len * x_proj_dim];
            let z_seq = &scratch.z_seq[..seq_len * d_inner];
            ssm_state
                .par_chunks_mut(CHANNELS_PER_TASK * d_state)
                .enumerate()
                .for_each(|(chunk_idx, s_chunk)| {
                    let desc = y_out;
                    let p_base = chunk_idx * CHANNELS_PER_TASK;
                    let chunk_channels = s_chunk.len() / d_state;
                    let y_base = desc.ptr as *mut f32;
                    for t in 0..desc.seq_len {
                        let xp = &x_proj_seq[t * x_proj_dim..(t + 1) * x_proj_dim];
                        let b_vec = &xp[dt_rank..dt_rank + d_state];
                        let c_vec = &xp[dt_rank + d_state..x_proj_dim];
                        let t_off = t * desc.d_inner;
                        for local_p in 0..chunk_channels {
                            let p = p_base + local_p;
                            let s_row = &mut s_chunk[local_p * d_state..(local_p + 1) * d_state];
                            let a_row = &a_neg[p * d_state..(p + 1) * d_state];
                            let y_val = mamba1_update_channel(
                                s_row,
                                a_row,
                                conv_out[t_off + p],
                                dt_seq[t_off + p],
                                dt_bias.map_or(0.0_f32, |b| b[p]),
                                b_vec,
                                c_vec,
                                d_skip[p],
                                z_seq[t_off + p],
                            );
                            // SAFETY: Each `p = p_base + local_p` in `0..d_inner` is owned exclusively
                            // by this Rayon worker across all `0..desc.seq_len` steps, and
                            // `t * d_inner + p < seq_len * d_inner` is strictly in bounds of `scratch.ssm_y`.
                            unsafe {
                                *y_base.add(t_off + p) = y_val;
                            }
                        }
                    }
                });
            true
        } else {
            false
        };
        #[cfg(miri)]
        let ran_parallel_scan = false;

        if !ran_parallel_scan {
            for t in 0..seq_len {
                let xp = &scratch.x_proj_seq[t * x_proj_dim..(t + 1) * x_proj_dim];
                mamba1_state_step_f32(
                    ssm_state,
                    &mut scratch.ssm_y[t * d_inner..(t + 1) * d_inner],
                    &scratch.conv_out[t * d_inner..(t + 1) * d_inner],
                    &scratch.dt_seq[t * d_inner..(t + 1) * d_inner],
                    params.dt_bias.as_deref(),
                    &params.a_neg,
                    &xp[dt_rank..dt_rank + d_state],
                    &xp[dt_rank + d_state..x_proj_dim],
                    &params.d_skip,
                    &scratch.z_seq[t * d_inner..(t + 1) * d_inner],
                    d_inner,
                    d_state,
                );
            }
        }

        scratch.out_proj.resize(seq_len * hidden_dim, 0.0);
        let out_g = format!("blk.{layer}.ssm_out.weight");
        let out_b = format!("backbone.layers.{layer}.mixer.out_proj.weight");
        let out_m = format!("model.layers.{layer}.mamba.out_proj.weight");
        scratch.prequant.reset();
        matmul_linear_batch_strict_with_prequant(
            weights,
            &[&out_g, &out_b, &out_m],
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
        arena.write_staging_slot(layer, &scratch.slot_buf);
        Ok(())
    }

    fn run_chunked_prefill(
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
        let start_pos = ctx.position();
        let seq_len = prompt.len();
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
        let mut scratch = MambaScratch::default();
        if seq_len == 1 {
            return self.run_single_token_prefill(
                cache,
                prompt[0],
                start_pos,
                ctx,
                weights,
                &mut scratch,
            );
        }
        self.run_multi_token_prefill(cache, &prompt, end_pos, ctx, weights, &mut scratch)
    }

    fn run_single_token_prefill(
        &self,
        cache: Option<&CachedModelState>,
        tok: u32,
        start_pos: usize,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
        scratch: &mut MambaScratch,
    ) -> Result<(), K3Error> {
        let compute_logits = ctx.compute_logits();
        let (logits_buf, kv_cache, _) = ctx.buffers_and_scratch_mut();
        let step_logits = if compute_logits { logits_buf } else { &mut [] };
        self.execute_single_token(
            cache,
            (tok, start_pos),
            step_logits,
            kv_cache,
            weights,
            scratch,
        )?;
        let _ = ctx.advance_position(1)?;
        Ok(())
    }

    fn run_multi_token_prefill(
        &self,
        cache: Option<&CachedModelState>,
        prompt: &[u32],
        end_pos: usize,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
        scratch: &mut MambaScratch,
    ) -> Result<(), K3Error> {
        let seq_len = prompt.len();
        let (hidden_dim, d_inner, d_conv, d_state, _n_heads, _head_dim, n_groups) =
            self.effective_dims();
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

        let is_mamba1 = self.detect_mamba1(cache, weights);
        let conv_channels_max = if is_mamba1 {
            d_inner
        } else {
            (0..num_layers)
                .map(|l| {
                    probe_ssm_conv_channels(weights, l, d_inner, d_conv, n_groups, d_state)
                        .map_or(d_inner, |(c, _)| c)
                })
                .max()
                .unwrap_or(d_inner)
        };
        let slot_floats = conv_channels_max * (d_conv - 1) + d_inner * d_state;
        scratch.slot_buf.resize(slot_floats, 0.0);
        let compute_logits = ctx.compute_logits();
        let (final_logits, kv_cache, _) = ctx.buffers_and_scratch_mut();
        let logits_len = final_logits.len();
        let mut norm_seq = vec![0.0_f32; seq_len * hidden_dim];
        let mut arena = PingPongRecurrentArena::open(kv_cache, num_layers, slot_floats);
        arena.reset();

        for layer in 0..num_layers {
            if is_mamba1 {
                self.run_mamba1_prefill_layer(
                    cache,
                    layer,
                    seq_len,
                    &mut h_seq,
                    &mut norm_seq,
                    scratch,
                    &mut arena,
                    weights,
                )?;
            } else {
                self.run_mamba2_prefill_layer(
                    cache,
                    layer,
                    seq_len,
                    &mut h_seq,
                    &mut norm_seq,
                    scratch,
                    &mut arena,
                    weights,
                )?;
            }
        }

        let step_num = u32::try_from(end_pos).unwrap_or(u32::MAX);
        if compute_logits && logits_len > 0 {
            let last_hidden = &h_seq[(seq_len - 1) * hidden_dim..];
            finalize_scaled_logits(
                cache,
                last_hidden,
                self.rms_eps,
                1.0,
                false,
                final_logits,
                weights,
                &mut norm_seq[..hidden_dim],
            )?;
        }
        arena.commit(step_num);
        let _ = ctx.advance_position(seq_len)?;
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "single-token recurrent layer loop shared with take/restore scratch guard"
    )]
    fn run_single_token_layers(
        &self,
        cache: Option<&CachedModelState>,
        num_layers: usize,
        is_mamba1: bool,
        hidden: &mut [f32],
        normed: &mut [f32],
        slot_buf: &mut [f32],
        logits: &mut [f32],
        arena: &mut PingPongRecurrentArena<'_>,
        weights: &dyn ModelWeights,
        scratch: &mut MambaScratch,
    ) -> Result<(), K3Error> {
        let (hidden_dim, d_inner, d_conv, d_state, n_heads, head_dim, n_groups) =
            self.effective_dims();
        for layer in 0..num_layers {
            let norm_w = read_ssm_input_norm(cache, weights, layer, hidden_dim)?;
            rmsnorm_standard(normed, hidden, &norm_w, self.rms_eps)?;
            arena.read_slot(layer, slot_buf);
            if is_mamba1 {
                let conv_elems = d_inner * (d_conv - 1);
                let (conv_state, ssm_rest) = slot_buf.split_at_mut(conv_elems);
                let ssm_state = &mut ssm_rest[..d_inner * d_state];
                run_mamba1_layer_step(
                    cache, layer, normed, hidden, conv_state, ssm_state, d_inner, d_conv, d_state,
                    weights, scratch,
                )?;
            } else {
                let p = load_mamba2_layer_params(
                    cache, weights, layer, d_inner, d_conv, d_state, n_heads, n_groups,
                )?;
                let conv_elems = p.conv_channels * (d_conv - 1);
                let needed_slot = conv_elems.saturating_add(d_inner.saturating_mul(d_state));
                if slot_buf.len() < needed_slot {
                    return Err(K3Error::TensorBoundsError {
                        tensor_name: format!("blk.{layer}.ssm_conv1d.weight"),
                        offset: 0,
                        byte_len: needed_slot,
                        buffer_len: slot_buf.len(),
                        reason: format!(
                            "mamba2 slot buffer ({}) smaller than required {needed_slot}",
                            slot_buf.len()
                        ),
                    });
                }
                let (conv_state, ssm_rest) = slot_buf.split_at_mut(conv_elems);
                let ssm_state = &mut ssm_rest[..d_inner * d_state];
                run_mamba2_layer_step(
                    cache,
                    layer,
                    normed,
                    hidden,
                    conv_state,
                    ssm_state,
                    d_inner,
                    d_conv,
                    d_state,
                    n_heads,
                    head_dim,
                    n_groups,
                    self.rms_eps,
                    weights,
                    scratch,
                )?;
            }
            arena.write_staging_slot(layer, slot_buf);
        }
        if !logits.is_empty() {
            finalize_scaled_logits(
                cache,
                hidden,
                self.rms_eps,
                1.0,
                false,
                logits,
                weights,
                normed,
            )?;
        }
        Ok(())
    }

    fn execute_single_token(
        &self,
        cache: Option<&CachedModelState>,
        step: (u32, usize),
        logits: &mut [f32],
        kv_cache: &mut [f32],
        weights: &dyn ModelWeights,
        scratch: &mut MambaScratch,
    ) -> Result<(), K3Error> {
        let (tok, pos) = step;
        let (hidden_dim, d_inner, d_conv, d_state, n_heads, _head_dim, n_groups) =
            self.effective_dims();
        let num_layers = self.num_layers.max(1);
        let is_mamba1 = self.detect_mamba1(cache, weights);
        let conv_channels_max = if is_mamba1 {
            d_inner
        } else {
            cached_mamba2_max_conv_channels_with(cache, || {
                (0..num_layers)
                    .map(|l| {
                        load_mamba2_layer_params(
                            cache, weights, l, d_inner, d_conv, d_state, n_heads, n_groups,
                        )
                        .map_or(d_inner, |p| p.conv_channels)
                    })
                    .max()
                    .unwrap_or(d_inner)
            })
        };
        let slot_floats = conv_channels_max * (d_conv - 1) + d_inner * d_state;

        scratch.hidden.resize(hidden_dim, 0.0);
        let mut hidden = std::mem::take(&mut scratch.hidden);
        if let Err(err) = embed_token_into(tok, hidden_dim, weights, &mut hidden) {
            scratch.hidden = hidden;
            return Err(err);
        }
        scratch.slot_buf.resize(slot_floats, 0.0);
        let mut slot_buf = std::mem::take(&mut scratch.slot_buf);
        let mut arena = PingPongRecurrentArena::open(kv_cache, num_layers, slot_floats);
        if pos == 0 {
            arena.reset();
        }
        scratch.normed.resize(hidden_dim, 0.0);
        let mut normed = std::mem::take(&mut scratch.normed);

        let res = self.run_single_token_layers(
            cache,
            num_layers,
            is_mamba1,
            &mut hidden,
            &mut normed,
            &mut slot_buf,
            logits,
            &mut arena,
            weights,
            scratch,
        );
        scratch.hidden = hidden;
        scratch.slot_buf = slot_buf;
        scratch.normed = normed;
        res?;

        let step_num = u32::try_from(pos + 1).unwrap_or(u32::MAX);
        arena.commit(step_num);
        Ok(())
    }
}

std::thread_local! {
    static MAMBA_DECODE_SCRATCH: std::cell::RefCell<Option<MambaScratch>> =
        const { std::cell::RefCell::new(None) };
}

impl ArchRecipe for Mamba2Recipe {
    fn architecture_id(&self) -> &'static str {
        self.architecture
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
        self.run_chunked_prefill(ctx, weights)
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let cache_arc = model_cache_for(weights);
        let cache = cache_arc.as_deref();
        let mut scratch = MAMBA_DECODE_SCRATCH
            .with(|cell| cell.borrow_mut().take())
            .unwrap_or_default();
        let res = run_decode_with(ctx, self.architecture, |tok, pos, kv, logits| {
            self.execute_single_token(cache, (tok, pos), logits, kv, weights, &mut scratch)
        });
        MAMBA_DECODE_SCRATCH.with(|cell| {
            let mut slot = cell.borrow_mut();
            if slot.is_none() {
                *slot = Some(scratch);
            }
        });
        res
    }
}
