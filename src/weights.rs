//! Fail-closed weight lookup, quantized matrix-vector/matrix-matrix projection, shared
//! pre-quantized activation buffers, and `SafeTensors`/GGUF tensor resolution.

use jero_core::{K3Error, ModelWeights, QuantType, TensorDescriptor, TensorView};
use jero_kernels_rvv::{
    BaselineKernel, PreQuantizedInput, VectorKernel, bf16_to_f32_finite_fast, dequantize_token_row,
    f16_to_f32_finite_fast, matmul_prequant_q8_parallel, matmul_quant_parallel,
};
#[cfg(not(miri))]
use rayon::prelude::*;

use crate::cache::{CachedModelState, cached_optional_f32_with};

/// Returns `true` when `quant` is supported across SSM and hybrid recipe projections.
#[must_use]
pub(crate) const fn is_supported_quant(quant: QuantType) -> bool {
    matches!(
        quant,
        QuantType::F32
            | QuantType::F16
            | QuantType::BF16
            | QuantType::Q4_0
            | QuantType::Q4_1
            | QuantType::Q5_0
            | QuantType::Q5_1
            | QuantType::Q2_K
            | QuantType::Q3_K
            | QuantType::Q4_K_M
            | QuantType::Q5_K
            | QuantType::Q6_K
            | QuantType::Q8_0
            | QuantType::IQ4_NL
            | QuantType::IQ2_XXS
            | QuantType::IQ2_XS
            | QuantType::IQ2_S
            | QuantType::IQ1_S
            | QuantType::IQ1_M
            | QuantType::IQ3_XXS
            | QuantType::IQ3_S
            | QuantType::IQ4_XS
    )
}

#[inline]
pub(crate) fn tensor_bounds_err(view: &TensorView<'_>, reason: impl Into<String>) -> K3Error {
    K3Error::TensorBoundsError {
        tensor_name: view.name().to_owned(),
        offset: view.offset(),
        byte_len: view.byte_len(),
        buffer_len: view.as_bytes().len(),
        reason: reason.into(),
    }
}

/// Returns `true` if any tensor name in `candidates` is present in `weights`.
#[must_use]
pub(crate) fn has_any_tensor(weights: &dyn ModelWeights, candidates: &[&str]) -> bool {
    candidates.iter().any(|name| weights.contains_tensor(name))
}

/// Resolves a required tensor across GGUF and `SafeTensors` candidate names, failing closed with
/// [`K3Error::TensorBoundsError`] when absent or invalid.
pub(crate) fn resolve_required_tensor<'a>(
    weights: &'a dyn ModelWeights,
    candidates: &[&str],
) -> Result<TensorView<'a>, K3Error> {
    for &name in candidates {
        if weights.contains_tensor(name) {
            return weights.tensor(name);
        }
    }
    let primary = candidates.first().copied().unwrap_or("<unnamed>");
    weights.tensor(primary)
}

/// Resolves an optional tensor across GGUF and `SafeTensors` candidate names, returning `Ok(None)`
/// only when none of the candidate keys exist, while propagating bounds errors on corrupt entries.
pub(crate) fn resolve_optional_tensor<'a>(
    weights: &'a dyn ModelWeights,
    candidates: &[&str],
) -> Result<Option<TensorView<'a>>, K3Error> {
    for &name in candidates {
        if weights.contains_tensor(name) {
            return weights.tensor(name).map(Some);
        }
    }
    Ok(None)
}

fn validate_f32_matvec_shape(
    weights: &TensorView<'_>,
    rows: usize,
    cols: usize,
) -> Result<(), K3Error> {
    let shape = weights.shape();
    if shape.len() == 2 {
        let matches =
            (shape[0] == rows && shape[1] == cols) || (shape[0] == cols && shape[1] == rows);
        if !matches {
            return Err(tensor_bounds_err(
                weights,
                format!(
                    "F32 matrix shape [{}, {}] does not match expected [{rows}, {cols}]",
                    shape[0], shape[1]
                ),
            ));
        }
    }
    let expected_elems = rows
        .checked_mul(cols)
        .ok_or_else(|| tensor_bounds_err(weights, "F32 matvec dimension overflowed usize"))?;
    if weights.num_elements() != expected_elems {
        return Err(tensor_bounds_err(
            weights,
            format!(
                "F32 tensor elements {} != out({rows}) * in({cols})",
                weights.num_elements()
            ),
        ));
    }
    Ok(())
}

#[cfg(not(miri))]
fn validated_f32_cache()
-> &'static std::sync::RwLock<std::collections::HashSet<(usize, usize, u64)>> {
    use std::collections::HashSet;
    use std::sync::{OnceLock, RwLock};
    static VALIDATED_F32: OnceLock<RwLock<HashSet<(usize, usize, u64)>>> = OnceLock::new();
    VALIDATED_F32.get_or_init(|| RwLock::new(HashSet::new()))
}

#[cfg(not(miri))]
fn f32_raw_cache_key(raw: &[u8]) -> (usize, usize, u64) {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64 ^ (raw.len() as u64);
    let step = (raw.len() / 256).max(1);
    for idx in (0..raw.len()).step_by(step) {
        hash ^= u64::from(raw[idx]);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    let tail_start = raw.len().saturating_sub(64);
    for &b in &raw[tail_start..] {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    (raw.as_ptr() as usize, raw.len(), hash)
}

#[expect(
    clippy::too_many_lines,
    reason = "matvec_f32 handles validated F32 rows with SIMD and scalar fallbacks"
)]
fn matvec_f32(out: &mut [f32], weights: &TensorView<'_>, input: &[f32]) -> Result<(), K3Error> {
    const CHUNK: usize = 256;
    let rows = out.len();
    let cols = input.len();
    validate_f32_matvec_shape(weights, rows, cols)?;
    let expected_elems = rows * cols;
    let raw = weights.as_bytes();
    let required_bytes = expected_elems
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| tensor_bounds_err(weights, "F32 required bytes overflowed usize"))?;
    if raw.len() < required_bytes {
        return Err(tensor_bounds_err(
            weights,
            format!(
                "F32 buffer length {} < required {required_bytes}",
                raw.len()
            ),
        ));
    }

    let kernel = BaselineKernel::new();
    #[cfg(all(target_endian = "little", not(miri)))]
    if raw.as_ptr() as usize % align_of::<f32>() == 0 {
        // SAFETY: Little-endian layout, alignment, and byte length verified above.
        #[allow(clippy::cast_ptr_alignment)]
        let w_slice =
            unsafe { core::slice::from_raw_parts(raw.as_ptr().cast::<f32>(), expected_elems) };
        let key = (required_bytes >= 4_096).then(|| f32_raw_cache_key(&raw[..required_bytes]));
        let already_ok =
            key.is_some_and(|k| validated_f32_cache().read().is_ok_and(|g| g.contains(&k)));
        if !already_ok {
            if !jero_kernels_rvv::is_f32_slice_finite_fast(w_slice) {
                return Err(tensor_bounds_err(
                    weights,
                    "non-finite F32 weight value in tensor",
                ));
            }
            if let Some(k) = key
                && let Ok(mut g) = validated_f32_cache().write()
            {
                if g.len() >= 2048 {
                    g.clear();
                }
                g.insert(k);
            }
        }
        let eval_rows = |dst: &mut [f32], row_start: usize| -> Result<(), K3Error> {
            for (local_r, out_slot) in dst.iter_mut().enumerate() {
                let r = row_start + local_r;
                let w_row = &w_slice[r * cols..(r + 1) * cols];
                let dot = kernel.dot_product_f32(w_row, input);
                if !dot.is_finite() {
                    return Err(tensor_bounds_err(
                        weights,
                        format!("non-finite F32 matvec output at row {r}"),
                    ));
                }
                *out_slot = dot;
            }
            Ok(())
        };
        if expected_elems >= 131_072 && rows >= 64 && rayon::current_num_threads() > 1 {
            let chunk_rows = rows
                .div_ceil(rayon::current_num_threads() * 4)
                .clamp(32, 256);
            let num_tiles = rows.div_ceil(chunk_rows);
            let out_addr = out.as_mut_ptr() as usize;
            let err_flag = core::sync::atomic::AtomicBool::new(false);
            let first_err: std::sync::Mutex<Option<K3Error>> = std::sync::Mutex::new(None);
            let dispatched = jero_kernels_rvv::try_parallel_for_m5(num_tiles, |tile| {
                if err_flag.load(core::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                let r_start = tile * chunk_rows;
                let r_len = (rows - r_start).min(chunk_rows);
                // SAFETY: Tiles `[r_start..r_start + r_len]` are disjoint within `out`.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut((out_addr as *mut f32).add(r_start), r_len)
                };
                if let Err(e) = eval_rows(dst, r_start) {
                    err_flag.store(true, core::sync::atomic::Ordering::Release);
                    let mut g = first_err
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if g.is_none() {
                        *g = Some(e);
                    }
                }
            });
            if dispatched {
                if err_flag.load(core::sync::atomic::Ordering::Acquire)
                    && let Some(e) = first_err
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take()
                {
                    return Err(e);
                }
                return Ok(());
            }
        }
        return eval_rows(out, 0);
    }

    let mut chunk_buf = [0.0_f32; CHUNK];
    for (r, out_slot) in out.iter_mut().enumerate() {
        let row_byte_base = r * cols * 4;
        let mut dot = 0.0_f32;
        let mut c = 0_usize;
        while c < cols {
            let n = (cols - c).min(CHUNK);
            for (i, slot) in chunk_buf[..n].iter_mut().enumerate() {
                let off = row_byte_base + (c + i) * 4;
                let val = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                if !val.is_finite() {
                    return Err(tensor_bounds_err(
                        weights,
                        format!("non-finite F32 weight at row {r}, col {}", c + i),
                    ));
                }
                *slot = val;
            }
            dot += kernel.dot_product_f32(&chunk_buf[..n], &input[c..c + n]);
            c += n;
        }
        if !dot.is_finite() {
            return Err(tensor_bounds_err(
                weights,
                format!("non-finite F32 matvec output at row {r}"),
            ));
        }
        *out_slot = dot;
    }
    Ok(())
}

fn matvec_f32_parallel(
    out: &mut [f32],
    weights: &TensorView<'_>,
    input: &[f32],
) -> Result<(), K3Error> {
    #[cfg(not(miri))]
    if out.len().saturating_mul(input.len()) >= 131_072
        && out.len() >= 64
        && weights.shape().len() == 2
        && weights.shape()[1] == out.len()
        && weights.shape()[0] == input.len()
        && rayon::current_num_threads() > 1
        && (weights.as_bytes().as_ptr() as usize % align_of::<f32>() != 0)
    {
        let n_threads = rayon::current_num_threads();
        let chunk_rows = out.len().div_ceil(n_threads).clamp(16, 2048);
        out.par_chunks_mut(chunk_rows)
            .enumerate()
            .try_for_each(|(chunk_idx, out_chunk)| {
                let row_start = chunk_idx * chunk_rows;
                let chunk_view = weights.slice_rows(row_start, out_chunk.len())?;
                matvec_f32(out_chunk, &chunk_view, input)
            })?;
        return Ok(());
    }
    matvec_f32(out, weights, input)
}

fn ensure_matvec_quant_supported(weights: &TensorView<'_>) -> Result<(), K3Error> {
    let quant = weights.quant();
    if is_supported_quant(quant) || quant == QuantType::I2_S {
        Ok(())
    } else {
        Err(K3Error::CapabilityMismatch {
            architecture: "ssm".to_owned(),
            reason: format!(
                "unsupported weight quantization {quant:?} for tensor '{}'",
                weights.name()
            ),
        })
    }
}

/// Dispatches matrix-vector multiplication across all quantization formats supported by SSM and
/// hybrid recipes, fanning out independent output row chunks across Rayon worker threads when
/// available outside Miri.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if slices are empty, inputs contain non-finite scalars,
/// or tensor dimensions/bounds fail validation, and [`K3Error::CapabilityMismatch`] on unsupported
/// quantization formats.
pub fn matvec_any(out: &mut [f32], weights: &TensorView<'_>, input: &[f32]) -> Result<(), K3Error> {
    if out.is_empty() || input.is_empty() {
        return Err(tensor_bounds_err(
            weights,
            "matvec output and input slices cannot be empty",
        ));
    }
    if !jero_kernels_rvv::is_f32_slice_finite_fast(input) {
        return Err(tensor_bounds_err(
            weights,
            "matvec input activation contains non-finite scalar",
        ));
    }
    ensure_matvec_quant_supported(weights)?;
    if weights.quant() == QuantType::F32 {
        matvec_f32_parallel(out, weights, input)
    } else {
        matmul_quant_parallel(out, weights, input, 1)
    }
}

/// Reusable pre-quantized activation buffer shared across multiple projections from the same input
/// batch or vector (`Q`/`K`/`V`, `gate`/`up`, `r`/`k`/`v`), avoiding redundant `f32 -> Q8_K` /
/// `Q8_0` / `IME` quantization scans across both decode (`M = 1`) and prefill (`M >= 2`).
#[derive(Debug, Default)]
pub(crate) struct PrequantizedInput {
    inner: PreQuantizedInput,
    validated_batch: bool,
}

impl PrequantizedInput {
    pub(crate) fn reset(&mut self) {
        self.inner.begin_batch(0, 0);
        self.validated_batch = false;
    }

    fn ensure_finite_inputs(
        &mut self,
        weights: &TensorView<'_>,
        inputs: &[f32],
    ) -> Result<(), K3Error> {
        if !self.validated_batch {
            if !jero_kernels_rvv::is_f32_slice_finite_fast(inputs) {
                return Err(tensor_bounds_err(
                    weights,
                    "matvec input activation contains non-finite scalar",
                ));
            }
            self.validated_batch = true;
        }
        Ok(())
    }

    pub(crate) fn matvec(
        &mut self,
        out: &mut [f32],
        weights: &TensorView<'_>,
        input: &[f32],
    ) -> Result<(), K3Error> {
        if out.is_empty() || input.is_empty() {
            return Err(tensor_bounds_err(
                weights,
                "matvec output and input slices cannot be empty",
            ));
        }
        self.ensure_finite_inputs(weights, input)?;
        ensure_matvec_quant_supported(weights)?;
        if weights.quant() == QuantType::F32 {
            #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
            if weights.shape().len() == 2
                && (weights.as_bytes().as_ptr() as usize) % align_of::<f32>() == 0
            {
                let req_bytes = out
                    .len()
                    .saturating_mul(input.len())
                    .saturating_mul(size_of::<f32>());
                if weights.as_bytes().len() >= req_bytes {
                    return matmul_prequant_q8_parallel(out, weights, input, &mut self.inner, 1);
                }
            }
            matvec_f32_parallel(out, weights, input)
        } else {
            matmul_prequant_q8_parallel(out, weights, input, &mut self.inner, 1)
        }
    }

    pub(crate) fn matmul_batch(
        &mut self,
        out: &mut [f32],
        weights: &TensorView<'_>,
        inputs: &[f32],
        m: usize,
    ) -> Result<(), K3Error> {
        ensure_matvec_quant_supported(weights)?;
        if m == 1 {
            return self.matvec(out, weights, inputs);
        }
        if out.is_empty() || inputs.is_empty() {
            return Err(tensor_bounds_err(
                weights,
                "matmul_batch output and input slices cannot be empty",
            ));
        }
        self.ensure_finite_inputs(weights, inputs)?;
        if weights.shape().len() == 2 && weights.quant() != QuantType::F32 {
            matmul_prequant_q8_parallel(out, weights, inputs, &mut self.inner, m)
        } else if weights.shape().len() == 2 && weights.quant() == QuantType::F32 {
            let in_len = inputs.len() / m;
            let out_len = out.len() / m;
            let raw = weights.as_bytes();
            let req_bytes = out_len * in_len * size_of::<f32>();
            if raw.len() < req_bytes {
                return Err(tensor_bounds_err(
                    weights,
                    format!("F32 buffer length {} < required {req_bytes}", raw.len()),
                ));
            }
            matmul_prequant_q8_parallel(out, weights, inputs, &mut self.inner, m)
        } else {
            let in_len = inputs.len() / m;
            let out_len = out.len() / m;
            for tok in 0..m {
                matvec_any(
                    &mut out[tok * out_len..(tok + 1) * out_len],
                    weights,
                    &inputs[tok * in_len..(tok + 1) * in_len],
                )?;
            }
            Ok(())
        }
    }
}

fn decode_half_tensor(
    view: &TensorView<'_>,
    expected_len: usize,
    raw: &[u8],
    out: &mut [f32],
    decode_bits: fn(u16) -> f32,
) -> Result<(), K3Error> {
    let needed = expected_len * 2;
    if raw.len() < needed {
        return Err(tensor_bounds_err(
            view,
            format!(
                "{} payload length {} < required {needed}",
                view.quant().as_str(),
                raw.len()
            ),
        ));
    }
    for (i, slot) in out.iter_mut().enumerate() {
        let off = i * 2;
        let val = decode_bits(u16::from_le_bytes([raw[off], raw[off + 1]]));
        if !val.is_finite() {
            return Err(tensor_bounds_err(
                view,
                format!("non-finite {} scalar at element {i}", view.quant().as_str()),
            ));
        }
        *slot = val;
    }
    Ok(())
}

/// Decodes a tensor (`F32`, `F16`, `BF16`, or block-quantized) into `expected_len` finite `f32`
/// scalars, failing closed on element-count mismatch, truncation, or non-finite values.
pub(crate) fn decode_tensor_f32(
    view: &TensorView<'_>,
    expected_len: usize,
) -> Result<Vec<f32>, K3Error> {
    if expected_len == 0 {
        return Err(tensor_bounds_err(
            view,
            "expected_len must be greater than zero",
        ));
    }
    if view.num_elements() != expected_len {
        return Err(tensor_bounds_err(
            view,
            format!(
                "tensor '{}' element count {} != expected {expected_len}",
                view.name(),
                view.num_elements()
            ),
        ));
    }

    let raw = view.as_bytes();
    let mut out = vec![0.0_f32; expected_len];
    match view.quant() {
        QuantType::F32 => {
            let needed = expected_len * size_of::<f32>();
            if raw.len() < needed {
                return Err(tensor_bounds_err(
                    view,
                    format!("F32 payload length {} < required {needed}", raw.len()),
                ));
            }
            for (i, slot) in out.iter_mut().enumerate() {
                let off = i * 4;
                let val = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                if !val.is_finite() {
                    return Err(tensor_bounds_err(
                        view,
                        format!("non-finite F32 scalar at element {i}"),
                    ));
                }
                *slot = val;
            }
        }
        QuantType::F16 => {
            decode_half_tensor(view, expected_len, raw, &mut out, f16_to_f32_finite_fast)?;
        }
        QuantType::BF16 => {
            decode_half_tensor(view, expected_len, raw, &mut out, bf16_to_f32_finite_fast)?;
        }
        _ => {
            let shape = view.shape();
            if shape.len() == 2 {
                let cols = shape[0];
                let rows = shape[1];
                if rows.checked_mul(cols) != Some(expected_len) {
                    return Err(tensor_bounds_err(
                        view,
                        format!("2D shape [{cols}, {rows}] != expected {expected_len}"),
                    ));
                }
                for r in 0..rows {
                    dequantize_token_row(view, r, &mut out[r * cols..(r + 1) * cols])?;
                }
            } else {
                dequantize_token_row(view, 0, &mut out)?;
            }
            if let Some((idx, _)) = out.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(tensor_bounds_err(
                    view,
                    format!("non-finite dequantized scalar at element {idx}"),
                ));
            }
        }
    }
    Ok(out)
}

pub(crate) fn validate_projection_view(
    view: &TensorView<'_>,
    out_len: usize,
    in_len: usize,
) -> Result<(), K3Error> {
    let expected_elems = out_len
        .checked_mul(in_len)
        .ok_or_else(|| tensor_bounds_err(view, "linear projection element count overflowed"))?;
    let shape = view.shape();
    if shape.len() == 2 {
        let matches = (shape[0] == out_len && shape[1] == in_len)
            || (shape[0] == in_len && shape[1] == out_len);
        if !matches {
            return Err(tensor_bounds_err(
                view,
                format!(
                    "projection shape [{}, {}] does not match expected [{out_len}, {in_len}]",
                    shape[0], shape[1]
                ),
            ));
        }
    } else if view.num_elements() != expected_elems {
        return Err(tensor_bounds_err(
            view,
            format!(
                "projection elements {} != expected {expected_elems}",
                view.num_elements()
            ),
        ));
    }
    Ok(())
}

/// Strictly projects `input` into a caller-owned `out` buffer using a pre-resolved tensor name
/// and shared [`PrequantizedInput`], avoiding per-token `contains_tensor` probes.
pub(crate) fn project_named_into_with_prequant(
    weights: &dyn ModelWeights,
    tensor_name: &str,
    input: &[f32],
    prequant: &mut PrequantizedInput,
    out: &mut [f32],
) -> Result<(), K3Error> {
    let out_len = out.len();
    if out_len == 0 || input.is_empty() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: tensor_name.to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: format!(
                "linear projection requires non-zero dimensions (out_len={out_len}, in_len={})",
                input.len()
            ),
        });
    }
    let view = weights.tensor(tensor_name)?;
    validate_projection_view(&view, out_len, input.len())?;
    prequant.matvec(out, &view, input)?;
    if !jero_kernels_rvv::is_f32_slice_finite_fast(out) {
        let idx = out.iter().position(|v| !v.is_finite()).unwrap_or(0);
        return Err(tensor_bounds_err(
            &view,
            format!("linear projection produced non-finite output at index {idx}"),
        ));
    }
    Ok(())
}

/// Strictly projects `input` into a caller-owned `out` buffer using a shared [`PrequantizedInput`].
pub(crate) fn project_linear_into_with_prequant(
    weights: &dyn ModelWeights,
    candidates: &[&str],
    input: &[f32],
    prequant: &mut PrequantizedInput,
    out: &mut [f32],
) -> Result<(), K3Error> {
    let out_len = out.len();
    if out_len == 0 || input.is_empty() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: candidates.first().copied().unwrap_or("linear").to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: format!(
                "linear projection requires non-zero dimensions (out_len={out_len}, in_len={})",
                input.len()
            ),
        });
    }
    let view = resolve_required_tensor(weights, candidates)?;
    validate_projection_view(&view, out_len, input.len())?;
    prequant.matvec(out, &view, input)?;
    if !jero_kernels_rvv::is_f32_slice_finite_fast(out) {
        let idx = out.iter().position(|v| !v.is_finite()).unwrap_or(0);
        return Err(tensor_bounds_err(
            &view,
            format!("linear projection produced non-finite output at index {idx}"),
        ));
    }
    Ok(())
}

/// Strictly projects `input` into a caller-owned `out` buffer without allocating.
#[allow(dead_code)]
pub(crate) fn project_linear_into(
    weights: &dyn ModelWeights,
    candidates: &[&str],
    input: &[f32],
    out: &mut [f32],
) -> Result<(), K3Error> {
    let out_len = out.len();
    if out_len == 0 || input.is_empty() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: candidates.first().copied().unwrap_or("linear").to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: format!(
                "linear projection requires non-zero dimensions (out_len={out_len}, in_len={})",
                input.len()
            ),
        });
    }
    let view = resolve_required_tensor(weights, candidates)?;
    validate_projection_view(&view, out_len, input.len())?;
    matvec_any(out, &view, input)?;
    if let Some((idx, _)) = out.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(tensor_bounds_err(
            &view,
            format!("linear projection produced non-finite output at index {idx}"),
        ));
    }
    Ok(())
}

/// Batched prefill linear projection `[M, in_len] x [out_len, in_len]^T -> [M, out_len]`
/// sharing a caller-owned [`PrequantizedInput`] across sibling projections.
#[expect(
    clippy::too_many_arguments,
    reason = "batched projection accepts weights, candidate names, inputs, dims, prequant cache, and output"
)]
pub(crate) fn matmul_linear_batch_strict_with_prequant(
    weights: &dyn ModelWeights,
    candidates: &[&str],
    inputs: &[f32],
    m: usize,
    in_len: usize,
    out_len: usize,
    prequant: &mut PrequantizedInput,
    out: &mut [f32],
) -> Result<(), K3Error> {
    if m == 0 || in_len == 0 || out_len == 0 {
        return Err(K3Error::TensorBoundsError {
            tensor_name: candidates.first().copied().unwrap_or("linear").to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: format!(
                "batched linear requires positive dims (m={m}, out_len={out_len}, in_len={in_len})"
            ),
        });
    }
    if inputs.len() != m * in_len || out.len() != m * out_len {
        return Err(K3Error::TensorBoundsError {
            tensor_name: candidates.first().copied().unwrap_or("linear").to_owned(),
            offset: 0,
            byte_len: size_of_val(out),
            buffer_len: size_of_val(inputs),
            reason: format!(
                "batched linear buffer length mismatch: m={m}, in_len={in_len}, out_len={out_len}"
            ),
        });
    }

    let view = resolve_required_tensor(weights, candidates)?;
    validate_projection_view(&view, out_len, in_len)?;
    prequant.matmul_batch(out, &view, inputs, m)?;

    if !jero_kernels_rvv::is_f32_slice_finite_fast(out) {
        let idx = out.iter().position(|v| !v.is_finite()).unwrap_or(0);
        return Err(tensor_bounds_err(
            &view,
            format!("batched linear produced non-finite output at index {idx}"),
        ));
    }
    Ok(())
}

/// Batched prefill linear projection `[M, in_len] x [out_len, in_len]^T -> [M, out_len]`.
///
/// Uses [`matmul_prequant_q8_parallel`] across all supported formats when `m > 1`, falling back to
/// single-token `matvec_any` when `m == 1` or for non-2D synthetic tensor shapes.
#[cfg(test)]
pub(crate) fn matmul_linear_batch_strict(
    weights: &dyn ModelWeights,
    candidates: &[&str],
    inputs: &[f32],
    m: usize,
    in_len: usize,
    out_len: usize,
    out: &mut [f32],
) -> Result<(), K3Error> {
    let mut prequant = PrequantizedInput::default();
    matmul_linear_batch_strict_with_prequant(
        weights,
        candidates,
        inputs,
        m,
        in_len,
        out_len,
        &mut prequant,
        out,
    )
}

/// Adds an optional cached bias vector across `M` rows `[M, len]` in place.
pub(crate) fn add_optional_bias_batch(
    cache: Option<&CachedModelState>,
    target: &mut [f32],
    m: usize,
    row_len: usize,
    weights: &dyn ModelWeights,
    candidates: &[&str],
) -> Result<(), K3Error> {
    if let Some(bias) = cached_optional_f32_with(cache, weights, candidates, row_len)? {
        for tok in 0..m {
            let dst_row = &mut target[tok * row_len..(tok + 1) * row_len];
            for (dst, &b) in dst_row.iter_mut().zip(bias.iter()) {
                *dst += b;
            }
        }
    }
    Ok(())
}

/// Strictly adds an optional cached bias tensor to `target` when present in `weights`.
pub(crate) fn add_bias_if_present_strict(
    cache: Option<&CachedModelState>,
    target: &mut [f32],
    weights: &dyn ModelWeights,
    candidates: &[&str],
) -> Result<(), K3Error> {
    if let Some(bias) = cached_optional_f32_with(cache, weights, candidates, target.len())? {
        for (dst, &b) in target.iter_mut().zip(bias.iter()) {
            *dst += b;
        }
    }
    Ok(())
}

/// Candidate tensor names for the token embedding table across GGUF and `SafeTensors`.
pub(crate) const EMBED_CANDIDATES: &[&str] = &[
    "token_embd.weight",
    "model.embed_tokens.weight",
    "backbone.embeddings.weight",
    "backbone.embedding.weight",
    "rwkv.embeddings.weight",
    "embeddings.weight",
    "embed_tokens.weight",
];

/// Candidate tensor names for the final output normalization weight across GGUF and `SafeTensors`.
pub(crate) const OUTPUT_NORM_CANDIDATES: &[&str] = &[
    "output_norm.weight",
    "model.norm.weight",
    "backbone.norm_f.weight",
    "rwkv.ln_out.weight",
    "norm.weight",
    "ln_f.weight",
    "token_embd_norm.weight",
    "model.embedding_norm.weight",
];

/// Candidate tensor names for optional final output normalization bias (`RWKV-6`/`RWKV-7`).
pub(crate) const OUTPUT_NORM_BIAS_CANDIDATES: &[&str] =
    &["output_norm.bias", "rwkv.ln_out.bias", "ln_f.bias"];

/// Candidate tensor names for untied or tied LM head weights across GGUF and `SafeTensors`.
pub(crate) const LM_HEAD_CANDIDATES: &[&str] = &[
    "output.weight",
    "lm_head.weight",
    "head.weight",
    "token_embd.weight",
    "model.embed_tokens.weight",
    "backbone.embeddings.weight",
    "backbone.embedding.weight",
    "rwkv.embeddings.weight",
    "embeddings.weight",
    "embed_tokens.weight",
];

/// Looks up and dequantizes a token embedding row directly into `dst`, failing closed when the
/// embedding table is missing, mismatched, or `token_id` exceeds vocabulary row bounds.
pub(crate) fn embed_token_into(
    token_id: u32,
    hidden_dim: usize,
    weights: &dyn ModelWeights,
    dst: &mut [f32],
) -> Result<(), K3Error> {
    let embd = resolve_required_tensor(weights, EMBED_CANDIDATES)?;
    if dst.len() != hidden_dim {
        return Err(tensor_bounds_err(
            &embd,
            format!(
                "embedding destination length {} != hidden_dim {hidden_dim}",
                dst.len()
            ),
        ));
    }
    let token_idx = usize::try_from(token_id).map_err(|_| tensor_bounds_err(&embd, "bad token"))?;
    let row_count = embd
        .num_elements()
        .checked_div(hidden_dim)
        .filter(|&rows| rows > 0 && embd.num_elements() % hidden_dim == 0)
        .ok_or_else(|| {
            tensor_bounds_err(
                &embd,
                format!(
                    "embedding element count {} is not divisible by hidden_dim {hidden_dim}",
                    embd.num_elements()
                ),
            )
        })?;
    if token_idx >= row_count {
        return Err(tensor_bounds_err(
            &embd,
            format!("token_id {token_idx} out of bounds for embedding row count {row_count}"),
        ));
    }
    dequantize_token_row(&embd, token_idx, dst)?;
    if let Some((idx, _)) = dst.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(tensor_bounds_err(
            &embd,
            format!("non-finite embedding element at index {idx} for token_id {token_idx}"),
        ));
    }
    Ok(())
}

/// Projects `normed_final` through the LM head using a caller-owned [`PrequantizedInput`].
pub(crate) fn project_lm_head_strict_with_prequant(
    weights: &dyn ModelWeights,
    normed_final: &[f32],
    prequant: &mut PrequantizedInput,
    logits: &mut [f32],
) -> Result<(), K3Error> {
    if logits.is_empty() {
        return Ok(());
    }
    let hidden_dim = normed_final.len();
    let view = resolve_required_tensor(weights, LM_HEAD_CANDIDATES)?;
    let shape = view.shape();
    if shape.len() == 2 {
        if shape[0] == hidden_dim && shape[1] > 0 {
            let weight_rows = shape[1];
            if logits.len() > weight_rows {
                return Err(tensor_bounds_err(
                    &view,
                    format!(
                        "logits buffer length {} exceeds LM head row count {weight_rows}",
                        logits.len()
                    ),
                ));
            }
            if logits.len() < weight_rows {
                let sub_view = view.slice_rows(0, logits.len())?;
                prequant.matvec(logits, &sub_view, normed_final)?;
            } else {
                prequant.matvec(logits, &view, normed_final)?;
            }
            return Ok(());
        }
        if shape[1] == hidden_dim && shape[0] > 0 {
            let weight_rows = shape[0];
            if logits.len() > weight_rows {
                return Err(tensor_bounds_err(
                    &view,
                    format!(
                        "logits buffer length {} exceeds LM head row count {weight_rows}",
                        logits.len()
                    ),
                ));
            }
            if logits.len() < weight_rows {
                let quant = view.quant();
                let block_elems = quant.block_elements();
                if hidden_dim % block_elems != 0 {
                    return Err(tensor_bounds_err(
                        &view,
                        format!(
                            "hidden_dim {hidden_dim} not divisible by {} block size {block_elems}",
                            quant.as_str()
                        ),
                    ));
                }
                let row_bytes = (hidden_dim / block_elems) * quant.block_bytes();
                let sub_bytes = logits.len() * row_bytes + quant.scale_trailer_bytes();
                if sub_bytes > view.as_bytes().len() {
                    return Err(tensor_bounds_err(
                        &view,
                        "row-major LM head slice exceeds tensor payload bounds",
                    ));
                }
                let sub_shape = [logits.len(), hidden_dim];
                let sub_view = TensorView::from_bytes(
                    view.name(),
                    quant,
                    &sub_shape,
                    0,
                    &view.as_bytes()[..sub_bytes],
                )?;
                prequant.matvec(logits, &sub_view, normed_final)?;
            } else {
                prequant.matvec(logits, &view, normed_final)?;
            }
            return Ok(());
        }
        return Err(tensor_bounds_err(
            &view,
            format!(
                "LM head shape [{}, {}] incompatible with hidden_dim={hidden_dim}, vocab={}",
                shape[0],
                shape[1],
                logits.len()
            ),
        ));
    }

    let expected_elems = logits
        .len()
        .checked_mul(hidden_dim)
        .ok_or_else(|| tensor_bounds_err(&view, "LM head element count overflowed"))?;
    if view.num_elements() == expected_elems {
        prequant.matvec(logits, &view, normed_final)?;
        return Ok(());
    }

    Err(tensor_bounds_err(
        &view,
        format!(
            "LM head elements {} != logits({}) * hidden_dim({hidden_dim})",
            view.num_elements(),
            logits.len()
        ),
    ))
}

/// Infers dense FFN intermediate width from `blk.{l}.ffn_gate.weight` (preferred) or
/// `blk.{l}.ffn_up.weight` tensor descriptors, prioritizing `[hidden, ffn_dim]` (`shape[1]`).
#[must_use]
pub(crate) fn infer_dense_ffn_dim_from_descriptors(
    descriptors: &[TensorDescriptor],
    hidden_dim: usize,
    layer_count: usize,
) -> Option<usize> {
    if hidden_dim == 0 || descriptors.is_empty() {
        return None;
    }
    let check_shape = |shape: &[usize]| -> Option<usize> {
        if shape.len() != 2 {
            return None;
        }
        if shape[0] == hidden_dim && shape[1] > 0 {
            Some(shape[1])
        } else if shape[1] == hidden_dim && shape[0] > 0 {
            Some(shape[0])
        } else {
            None
        }
    };
    let check_layer = |layer: usize| -> Option<usize> {
        for suffix in ["ffn_gate.weight", "ffn_up.weight"] {
            let name = format!("blk.{layer}.{suffix}");
            if let Some(desc) = descriptors.iter().find(|t| t.name() == name)
                && let Some(ffn) = check_shape(desc.shape())
            {
                return Some(ffn);
            }
        }
        None
    };

    if let Some(ffn) = check_layer(0) {
        return Some(ffn);
    }
    for layer in 1..layer_count.max(1) {
        if let Some(ffn) = check_layer(layer) {
            return Some(ffn);
        }
    }
    None
}

/// Infers dense FFN intermediate width directly from loaded [`ModelWeights`] (`blk.0.ffn_gate.weight`
/// or `blk.{l}.ffn_gate.weight` / `blk.{l}.ffn_up.weight`).
#[must_use]
pub(crate) fn infer_dense_ffn_dim_from_weights(
    weights: &dyn ModelWeights,
    hidden_dim: usize,
    layer_count: usize,
) -> Option<usize> {
    if hidden_dim == 0 || weights.tensor_count() == 0 {
        return None;
    }
    for layer in 0..layer_count.max(1) {
        for suffix in ["ffn_gate.weight", "ffn_up.weight"] {
            let name = format!("blk.{layer}.{suffix}");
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

/// Resolves a single-expert 2D matrix from either a 3D stacked `MoE` tensor or a per-expert tensor.
pub(crate) fn resolve_expert_matrix_strict<'a>(
    weights: &'a dyn ModelWeights,
    stacked_candidates: &[&str],
    indexed_candidates: &[&str],
    expert_idx: usize,
    num_experts: usize,
) -> Result<TensorView<'a>, K3Error> {
    for &stacked_name in stacked_candidates {
        if weights.contains_tensor(stacked_name) {
            let stacked = weights.tensor(stacked_name)?;
            if stacked.shape().len() == 3 {
                return stacked.slice_expert(expert_idx, num_experts);
            }
            return Err(tensor_bounds_err(
                &stacked,
                format!(
                    "expected 3D stacked MoE tensor, found shape {:?}",
                    stacked.shape()
                ),
            ));
        }
    }
    resolve_required_tensor(weights, indexed_candidates)
}
