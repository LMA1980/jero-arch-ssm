//! Thread-safe `Arc` model parameter cache keyed by `ModelWeights` identity and content fingerprint.
//!
//! Acquired once per `prefill_step` / `decode_step` to eliminate per-token heap allocations and
//! repeated byte-decoding/validation of 1D normalization weights, biases, convolution filters, and
//! SSM/RWKV scalar vectors across layer loops.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use jero_core::{K3Error, ModelWeights, TensorView};

use crate::mamba2::{Mamba1LayerParams, Mamba2LayerParams};
use crate::weights::{decode_tensor_f32, resolve_optional_tensor, resolve_required_tensor};

const MAX_CACHED_MODELS: usize = 8;

const ANCHOR_PROBE_NAMES: &[&str] = &[
    "token_embd.weight",
    "model.embed_tokens.weight",
    "backbone.embeddings.weight",
    "rwkv.embeddings.weight",
    "output_norm.weight",
    "token_embd_norm.weight",
    "model.norm.weight",
    "blk.0.attn_norm.weight",
    "blk.0.operator_norm.weight",
    "blk.0.ssm_a",
    "blk.0.ssm_d",
    "blk.0.ssm_in.weight",
    "blk.0.attn_q.weight",
    "blk.0.shortconv.conv.weight",
    "blk.0.time_mix_receptance.weight",
    "blk.0.time_mix_r.weight",
    "blk.0.time_mix_lerp_fused.weight",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ModelFingerprint {
    ptr_addr: usize,
    tensor_count: usize,
    total_weight_bytes: usize,
    anchor_hash: u64,
}

fn fnv1a_mix(acc: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *acc ^= u64::from(b);
        *acc = acc.wrapping_mul(0x0100_0000_01b3);
    }
}

fn hash_tensor_sample(acc: &mut u64, view: &TensorView<'_>) {
    fnv1a_mix(acc, view.name().as_bytes());
    fnv1a_mix(acc, &view.quant().ggml_type_id().to_le_bytes());
    fnv1a_mix(acc, &view.offset().to_le_bytes());
    fnv1a_mix(acc, &view.byte_len().to_le_bytes());
    for &dim in view.shape() {
        fnv1a_mix(acc, &dim.to_le_bytes());
    }
    let raw = view.as_bytes();
    fnv1a_mix(acc, &(raw.as_ptr() as usize).to_le_bytes());
    fnv1a_mix(acc, &raw.len().to_le_bytes());
    if raw.len() <= 192 {
        fnv1a_mix(acc, raw);
    } else {
        fnv1a_mix(acc, &raw[..64]);
        let mid = raw.len() / 2 - 32;
        fnv1a_mix(acc, &raw[mid..mid + 64]);
        fnv1a_mix(acc, &raw[raw.len() - 64..]);
    }
}

fn fingerprint_weights(weights: &dyn ModelWeights) -> Option<ModelFingerprint> {
    let tensor_count = weights.tensor_count();
    if tensor_count == 0 {
        return None;
    }
    let total_weight_bytes = weights.total_weight_bytes();
    let ptr_addr = std::ptr::from_ref(weights).cast::<()>() as usize;
    let mut anchor_hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut presence_mask = 0_u64;
    let mut hashed_primary = false;
    for (idx, &name) in ANCHOR_PROBE_NAMES.iter().enumerate() {
        if let Ok(view) = weights.tensor(name) {
            presence_mask |= 1_u64 << idx;
            if !hashed_primary || name.starts_with("blk.0.") {
                fnv1a_mix(
                    &mut anchor_hash,
                    &(view.as_bytes().as_ptr() as usize).to_le_bytes(),
                );
                fnv1a_mix(&mut anchor_hash, &view.byte_len().to_le_bytes());
                if !hashed_primary {
                    hash_tensor_sample(&mut anchor_hash, &view);
                    hashed_primary = true;
                }
            }
        }
    }
    fnv1a_mix(&mut anchor_hash, &presence_mask.to_le_bytes());
    fnv1a_mix(&mut anchor_hash, &tensor_count.to_le_bytes());
    fnv1a_mix(&mut anchor_hash, &total_weight_bytes.to_le_bytes());
    Some(ModelFingerprint {
        ptr_addr,
        tensor_count,
        total_weight_bytes,
        anchor_hash,
    })
}

/// Cached per-layer boolean/geometry hints probed once per model checkpoint, packed as bitflags.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CachedLayerFlags {
    bits: u8,
}

impl CachedLayerFlags {
    const QK_NORM: u8 = 1 << 0;
    const QKV_BIAS: u8 = 1 << 1;
    const O_BIAS: u8 = 1 << 2;
    const ATTN_GATE: u8 = 1 << 3;
    const FFN_DOWN_BIAS: u8 = 1 << 4;
    const POST_ATTN_NORM: u8 = 1 << 5;
    const POST_FFN_NORM: u8 = 1 << 6;

    const fn with_flag(mut self, mask: u8, enabled: bool) -> Self {
        if enabled {
            self.bits |= mask;
        } else {
            self.bits &= !mask;
        }
        self
    }

    #[must_use]
    pub(crate) const fn with_qk_norm(self, enabled: bool) -> Self {
        self.with_flag(Self::QK_NORM, enabled)
    }

    #[must_use]
    pub(crate) const fn with_qkv_bias(self, enabled: bool) -> Self {
        self.with_flag(Self::QKV_BIAS, enabled)
    }

    #[must_use]
    pub(crate) const fn with_o_bias(self, enabled: bool) -> Self {
        self.with_flag(Self::O_BIAS, enabled)
    }

    #[must_use]
    pub(crate) const fn with_attn_gate(self, enabled: bool) -> Self {
        self.with_flag(Self::ATTN_GATE, enabled)
    }

    #[must_use]
    pub(crate) const fn with_ffn_down_bias(self, enabled: bool) -> Self {
        self.with_flag(Self::FFN_DOWN_BIAS, enabled)
    }

    #[must_use]
    pub(crate) const fn with_post_attn_norm(self, enabled: bool) -> Self {
        self.with_flag(Self::POST_ATTN_NORM, enabled)
    }

    #[must_use]
    pub(crate) const fn with_post_ffn_norm(self, enabled: bool) -> Self {
        self.with_flag(Self::POST_FFN_NORM, enabled)
    }

    pub(crate) const fn use_qk_norm(self) -> bool {
        (self.bits & Self::QK_NORM) != 0
    }

    pub(crate) const fn use_qkv_bias(self) -> bool {
        (self.bits & Self::QKV_BIAS) != 0
    }

    pub(crate) const fn has_o_bias(self) -> bool {
        (self.bits & Self::O_BIAS) != 0
    }

    pub(crate) const fn has_attn_gate(self) -> bool {
        (self.bits & Self::ATTN_GATE) != 0
    }

    pub(crate) const fn has_ffn_down_bias(self) -> bool {
        (self.bits & Self::FFN_DOWN_BIAS) != 0
    }

    pub(crate) const fn has_post_attn_norm(self) -> bool {
        (self.bits & Self::POST_ATTN_NORM) != 0
    }

    pub(crate) const fn has_post_ffn_norm(self) -> bool {
        (self.bits & Self::POST_FFN_NORM) != 0
    }
}

type Mamba1CacheKey = (usize, usize, usize, usize);
type Mamba2CacheKey = (usize, usize, usize, usize, usize, usize);
type ShortConvCacheKey = (usize, usize, usize);

#[derive(Debug)]
pub(crate) struct ShortConvLayerParams {
    pub(crate) norm_w: Arc<[f32]>,
    pub(crate) conv_weight: Arc<[f32]>,
    pub(crate) conv_bias: Option<Arc<[f32]>>,
    pub(crate) in_proj_name: String,
    pub(crate) out_proj_name: String,
}

#[derive(Debug)]
pub(crate) struct RwkvCmLayerNames {
    pub(crate) key: String,
    pub(crate) value: String,
    pub(crate) rec: Option<String>,
}

#[derive(Debug)]
pub(crate) struct Rwkv7LayerNames {
    pub(crate) attn_norm_w: [String; 3],
    pub(crate) attn_norm_b: [String; 3],
    pub(crate) lerp_fused: [String; 2],
    pub(crate) r_w: [String; 3],
    pub(crate) r_b: [String; 3],
    pub(crate) k_w: [String; 3],
    pub(crate) k_b: [String; 3],
    pub(crate) v_w: [String; 3],
    pub(crate) v_b: [String; 3],
    pub(crate) v1: [String; 2],
    pub(crate) v2: [String; 2],
    pub(crate) v0: [String; 3],
    pub(crate) w1: [String; 2],
    pub(crate) w2: [String; 2],
    pub(crate) w0: [String; 3],
    pub(crate) w_fb: [String; 2],
    pub(crate) a1: [String; 2],
    pub(crate) a2: [String; 2],
    pub(crate) a0: [String; 3],
    pub(crate) g1: [String; 2],
    pub(crate) g2: [String; 2],
    pub(crate) g_fb: [String; 2],
    pub(crate) k_k: [String; 3],
    pub(crate) k_a: [String; 3],
    pub(crate) ln_x_w: [String; 2],
    pub(crate) ln_x_b: [String; 2],
    pub(crate) r_k: [String; 3],
    pub(crate) out_w: [String; 2],
    pub(crate) out_b: [String; 2],
    pub(crate) x_r: [String; 3],
    pub(crate) x_w: [String; 3],
    pub(crate) x_k: [String; 3],
    pub(crate) x_v: [String; 3],
    pub(crate) x_a: [String; 3],
    pub(crate) x_g: [String; 3],
}

impl Rwkv7LayerNames {
    #[expect(
        clippy::too_many_lines,
        reason = "constructs all candidate GGUF/HF tensor keys for an RWKV-7 layer"
    )]
    fn for_layer(layer: usize) -> Self {
        Self {
            attn_norm_w: [
                format!("blk.{layer}.attn_norm.weight"),
                format!("blk.{layer}.ln1.weight"),
                format!("rwkv.blocks.{layer}.ln1.weight"),
            ],
            attn_norm_b: [
                format!("blk.{layer}.attn_norm.bias"),
                format!("blk.{layer}.ln1.bias"),
                format!("rwkv.blocks.{layer}.ln1.bias"),
            ],
            lerp_fused: [
                format!("blk.{layer}.time_mix_lerp_fused.weight"),
                format!("rwkv.blocks.{layer}.att.lerp_fused.weight"),
            ],
            r_w: [
                format!("blk.{layer}.time_mix_receptance.weight"),
                format!("blk.{layer}.time_mix_r.weight"),
                format!("rwkv.blocks.{layer}.att.receptance.weight"),
            ],
            r_b: [
                format!("blk.{layer}.time_mix_receptance.bias"),
                format!("blk.{layer}.time_mix_r.bias"),
                format!("rwkv.blocks.{layer}.att.receptance.bias"),
            ],
            k_w: [
                format!("blk.{layer}.time_mix_key.weight"),
                format!("blk.{layer}.time_mix_k.weight"),
                format!("rwkv.blocks.{layer}.att.key.weight"),
            ],
            k_b: [
                format!("blk.{layer}.time_mix_key.bias"),
                format!("blk.{layer}.time_mix_k.bias"),
                format!("rwkv.blocks.{layer}.att.key.bias"),
            ],
            v_w: [
                format!("blk.{layer}.time_mix_value.weight"),
                format!("blk.{layer}.time_mix_v.weight"),
                format!("rwkv.blocks.{layer}.att.value.weight"),
            ],
            v_b: [
                format!("blk.{layer}.time_mix_value.bias"),
                format!("blk.{layer}.time_mix_v.bias"),
                format!("rwkv.blocks.{layer}.att.value.bias"),
            ],
            v1: [
                format!("blk.{layer}.time_mix_v1.weight"),
                format!("rwkv.blocks.{layer}.att.v1"),
            ],
            v2: [
                format!("blk.{layer}.time_mix_v2.weight"),
                format!("rwkv.blocks.{layer}.att.v2"),
            ],
            v0: [
                format!("blk.{layer}.time_mix_v0"),
                format!("blk.{layer}.time_mix_v0.weight"),
                format!("rwkv.blocks.{layer}.att.v0"),
            ],
            w1: [
                format!("blk.{layer}.time_mix_w1.weight"),
                format!("rwkv.blocks.{layer}.att.w1"),
            ],
            w2: [
                format!("blk.{layer}.time_mix_w2.weight"),
                format!("rwkv.blocks.{layer}.att.w2"),
            ],
            w0: [
                format!("blk.{layer}.time_mix_w0"),
                format!("blk.{layer}.time_mix_w0.weight"),
                format!("rwkv.blocks.{layer}.att.w0"),
            ],
            w_fb: [
                format!("blk.{layer}.time_mix_w.weight"),
                format!("rwkv.blocks.{layer}.att.w.weight"),
            ],
            a1: [
                format!("blk.{layer}.time_mix_a1.weight"),
                format!("rwkv.blocks.{layer}.att.a1"),
            ],
            a2: [
                format!("blk.{layer}.time_mix_a2.weight"),
                format!("rwkv.blocks.{layer}.att.a2"),
            ],
            a0: [
                format!("blk.{layer}.time_mix_a0"),
                format!("blk.{layer}.time_mix_a0.weight"),
                format!("rwkv.blocks.{layer}.att.a0"),
            ],
            g1: [
                format!("blk.{layer}.time_mix_g1.weight"),
                format!("rwkv.blocks.{layer}.att.g1"),
            ],
            g2: [
                format!("blk.{layer}.time_mix_g2.weight"),
                format!("rwkv.blocks.{layer}.att.g2"),
            ],
            g_fb: [
                format!("blk.{layer}.time_mix_g.weight"),
                format!("rwkv.blocks.{layer}.att.gate.weight"),
            ],
            k_k: [
                format!("blk.{layer}.time_mix_k_k"),
                format!("blk.{layer}.time_mix_k_k.weight"),
                format!("rwkv.blocks.{layer}.att.k_k"),
            ],
            k_a: [
                format!("blk.{layer}.time_mix_k_a"),
                format!("blk.{layer}.time_mix_k_a.weight"),
                format!("rwkv.blocks.{layer}.att.k_a"),
            ],
            ln_x_w: [
                format!("blk.{layer}.time_mix_ln.weight"),
                format!("rwkv.blocks.{layer}.att.ln_x.weight"),
            ],
            ln_x_b: [
                format!("blk.{layer}.time_mix_ln.bias"),
                format!("rwkv.blocks.{layer}.att.ln_x.bias"),
            ],
            r_k: [
                format!("blk.{layer}.time_mix_r_k"),
                format!("blk.{layer}.time_mix_r_k.weight"),
                format!("rwkv.blocks.{layer}.att.r_k"),
            ],
            out_w: [
                format!("blk.{layer}.time_mix_output.weight"),
                format!("rwkv.blocks.{layer}.att.output.weight"),
            ],
            out_b: [
                format!("blk.{layer}.time_mix_output.bias"),
                format!("rwkv.blocks.{layer}.att.output.bias"),
            ],
            x_r: [
                format!("blk.{layer}.time_mix_x_r"),
                format!("rwkv.blocks.{layer}.att.x_r"),
                format!("blk.{layer}.time_mix_lerp_r.weight"),
            ],
            x_w: [
                format!("blk.{layer}.time_mix_x_w"),
                format!("rwkv.blocks.{layer}.att.x_w"),
                format!("blk.{layer}.time_mix_lerp_w.weight"),
            ],
            x_k: [
                format!("blk.{layer}.time_mix_x_k"),
                format!("rwkv.blocks.{layer}.att.x_k"),
                format!("blk.{layer}.time_mix_lerp_k.weight"),
            ],
            x_v: [
                format!("blk.{layer}.time_mix_x_v"),
                format!("rwkv.blocks.{layer}.att.x_v"),
                format!("blk.{layer}.time_mix_lerp_v.weight"),
            ],
            x_a: [
                format!("blk.{layer}.time_mix_x_a"),
                format!("rwkv.blocks.{layer}.att.x_a"),
                format!("blk.{layer}.time_mix_lerp_a.weight"),
            ],
            x_g: [
                format!("blk.{layer}.time_mix_x_g"),
                format!("rwkv.blocks.{layer}.att.x_g"),
                format!("blk.{layer}.time_mix_lerp_g.weight"),
            ],
        }
    }
}

#[derive(Debug)]
pub(crate) struct DenseAttnLayerNames {
    pub(crate) norm_w: Arc<[f32]>,
    pub(crate) q: String,
    pub(crate) k: String,
    pub(crate) v: String,
    pub(crate) o: String,
}

#[derive(Debug)]
pub(crate) struct DenseFfnLayerNames {
    pub(crate) gate: String,
    pub(crate) up: String,
    pub(crate) down: String,
}

#[derive(Debug, Default)]
pub(crate) struct CachedModelState {
    vectors_f32: RwLock<HashMap<String, Option<Arc<[f32]>>>>,
    mamba_a_neg: RwLock<HashMap<String, Arc<[f32]>>>,
    layer_flags: RwLock<HashMap<usize, CachedLayerFlags>>,
    ssm_input_norms: RwLock<HashMap<usize, Arc<[f32]>>>,
    ffn_norms: RwLock<HashMap<usize, Arc<[f32]>>>,
    dense_attn_layers: RwLock<HashMap<usize, Arc<DenseAttnLayerNames>>>,
    dense_ffn_layers: RwLock<HashMap<usize, Arc<DenseFfnLayerNames>>>,
    shortconv_layers: RwLock<HashMap<ShortConvCacheKey, Arc<ShortConvLayerParams>>>,
    mamba1_layers: RwLock<HashMap<Mamba1CacheKey, Arc<Mamba1LayerParams>>>,
    mamba2_layers: RwLock<HashMap<Mamba2CacheKey, Arc<Mamba2LayerParams>>>,
    mamba2_max_conv_channels: RwLock<Option<usize>>,
    rwkv_cm_names: RwLock<HashMap<usize, Arc<RwkvCmLayerNames>>>,
    rwkv7_names: RwLock<HashMap<usize, Arc<Rwkv7LayerNames>>>,
    ssm_heads_hint: RwLock<Option<usize>>,
    is_mamba1: RwLock<Option<bool>>,
    is_rwkv7_authoritative: RwLock<Option<bool>>,
}

#[derive(Default)]
struct ActiveModelRegistry {
    entries: Vec<(ModelFingerprint, Arc<CachedModelState>)>,
}

static MODEL_CACHE: OnceLock<RwLock<ActiveModelRegistry>> = OnceLock::new();

fn registry() -> &'static RwLock<ActiveModelRegistry> {
    MODEL_CACHE.get_or_init(|| RwLock::new(ActiveModelRegistry::default()))
}

pub(crate) fn model_cache_for(weights: &dyn ModelWeights) -> Option<Arc<CachedModelState>> {
    let fp = fingerprint_weights(weights)?;
    if let Ok(guard) = registry().read()
        && let Some((_, state)) = guard.entries.iter().find(|(k, _)| *k == fp)
    {
        return Some(Arc::clone(state));
    }
    if let Ok(mut guard) = registry().write() {
        if let Some((_, state)) = guard.entries.iter().find(|(k, _)| *k == fp) {
            return Some(Arc::clone(state));
        }
        if guard.entries.len() >= MAX_CACHED_MODELS {
            guard.entries.remove(0);
        }
        let state = Arc::new(CachedModelState::default());
        guard.entries.push((fp, Arc::clone(&state)));
        return Some(state);
    }
    None
}

fn cache_key(candidates: &[&str], expected_len: usize) -> String {
    format!(
        "{}#{expected_len}",
        candidates.first().copied().unwrap_or("")
    )
}

/// Resolves, decodes, validates finiteness, and caches a mandatory 1D `f32` vector as `Arc<[f32]>`.
pub(crate) fn cached_required_f32_with(
    cache: Option<&CachedModelState>,
    weights: &dyn ModelWeights,
    candidates: &[&str],
    expected_len: usize,
) -> Result<Arc<[f32]>, K3Error> {
    let Some(state) = cache else {
        let view = resolve_required_tensor(weights, candidates)?;
        return Ok(Arc::from(decode_tensor_f32(&view, expected_len)?));
    };

    let key = cache_key(candidates, expected_len);
    if let Ok(guard) = state.vectors_f32.read()
        && let Some(Some(cached)) = guard.get(&key)
    {
        return Ok(Arc::clone(cached));
    }

    let view = resolve_required_tensor(weights, candidates)?;
    let decoded: Arc<[f32]> = Arc::from(decode_tensor_f32(&view, expected_len)?);
    if let Ok(mut guard) = state.vectors_f32.write() {
        guard.insert(key, Some(Arc::clone(&decoded)));
    }
    Ok(decoded)
}

/// Resolves, decodes, validates finiteness, and caches an optional 1D `f32` vector as `Option<Arc<[f32]>>`.
pub(crate) fn cached_optional_f32_with(
    cache: Option<&CachedModelState>,
    weights: &dyn ModelWeights,
    candidates: &[&str],
    expected_len: usize,
) -> Result<Option<Arc<[f32]>>, K3Error> {
    let Some(state) = cache else {
        let Some(view) = resolve_optional_tensor(weights, candidates)? else {
            return Ok(None);
        };
        return Ok(Some(Arc::from(decode_tensor_f32(&view, expected_len)?)));
    };

    let key = cache_key(candidates, expected_len);
    if let Ok(guard) = state.vectors_f32.read()
        && let Some(cached) = guard.get(&key)
    {
        return Ok(cached.as_ref().map(Arc::clone));
    }

    let resolved = resolve_optional_tensor(weights, candidates)?;
    let decoded: Option<Arc<[f32]>> = match resolved {
        Some(view) => Some(Arc::from(decode_tensor_f32(&view, expected_len)?)),
        None => None,
    };
    if let Ok(mut guard) = state.vectors_f32.write() {
        guard.insert(key, decoded.as_ref().map(Arc::clone));
    }
    Ok(decoded)
}

/// Resolves and normalizes Mamba `ssm_a` (`-exp(A_log)` in GGUF) or `A_log` (log-space in HF `SafeTensors`)
/// into strictly negative continuous decay rates `a_neg`, caching the result once per model.
pub(crate) fn cached_mamba_a_neg_with(
    cache: Option<&CachedModelState>,
    weights: &dyn ModelWeights,
    candidates: &[&str],
    expected_len: usize,
) -> Result<Arc<[f32]>, K3Error> {
    let convert = |view: &TensorView<'_>| -> Result<Arc<[f32]>, K3Error> {
        let mut vals = decode_tensor_f32(view, expected_len)?;
        let is_a_log = view.name().ends_with("A_log");
        for v in &mut vals {
            *v = if is_a_log { -v.exp() } else { -v.abs() };
            if !v.is_finite() {
                return Err(crate::weights::tensor_bounds_err(
                    view,
                    "Mamba A decay overflowed f32 during exp() conversion",
                ));
            }
        }
        Ok(Arc::from(vals))
    };

    let Some(state) = cache else {
        let view = resolve_required_tensor(weights, candidates)?;
        return convert(&view);
    };

    let key = cache_key(candidates, expected_len);
    if let Ok(guard) = state.mamba_a_neg.read()
        && let Some(cached) = guard.get(&key)
    {
        return Ok(Arc::clone(cached));
    }

    let view = resolve_required_tensor(weights, candidates)?;
    let converted = convert(&view)?;
    if let Ok(mut guard) = state.mamba_a_neg.write() {
        guard.insert(key, Arc::clone(&converted));
    }
    Ok(converted)
}

pub(crate) fn cached_layer_flags_with(
    cache: Option<&CachedModelState>,
    layer: usize,
    compute: impl FnOnce() -> CachedLayerFlags,
) -> CachedLayerFlags {
    let Some(state) = cache else {
        return compute();
    };
    if let Ok(guard) = state.layer_flags.read()
        && let Some(&flags) = guard.get(&layer)
    {
        return flags;
    }
    let flags = compute();
    if let Ok(mut guard) = state.layer_flags.write() {
        guard.insert(layer, flags);
    }
    flags
}

pub(crate) fn cached_ssm_heads_hint_with(
    cache: Option<&CachedModelState>,
    compute: impl FnOnce() -> Option<usize>,
) -> Option<usize> {
    let Some(state) = cache else {
        return compute();
    };
    if let Ok(guard) = state.ssm_heads_hint.read()
        && let Some(hint) = *guard
    {
        return Some(hint);
    }
    let computed = compute();
    if let Some(hint) = computed
        && let Ok(mut guard) = state.ssm_heads_hint.write()
    {
        *guard = Some(hint);
    }
    computed
}

pub(crate) fn cached_is_mamba1_with(
    cache: Option<&CachedModelState>,
    compute: impl FnOnce() -> bool,
) -> bool {
    let Some(state) = cache else {
        return compute();
    };
    if let Ok(guard) = state.is_mamba1.read()
        && let Some(val) = *guard
    {
        return val;
    }
    let val = compute();
    if let Ok(mut guard) = state.is_mamba1.write() {
        *guard = Some(val);
    }
    val
}

pub(crate) fn cached_ssm_input_norm_with(
    cache: Option<&CachedModelState>,
    layer: usize,
    compute: impl FnOnce() -> Result<Arc<[f32]>, K3Error>,
) -> Result<Arc<[f32]>, K3Error> {
    let Some(state) = cache else {
        return compute();
    };
    if let Ok(guard) = state.ssm_input_norms.read()
        && let Some(norm) = guard.get(&layer)
    {
        return Ok(Arc::clone(norm));
    }
    let norm = compute()?;
    if let Ok(mut guard) = state.ssm_input_norms.write() {
        guard.insert(layer, Arc::clone(&norm));
    }
    Ok(norm)
}

pub(crate) fn cached_mamba1_layer_with(
    cache: Option<&CachedModelState>,
    key: (usize, usize, usize, usize),
    compute: impl FnOnce() -> Result<Arc<Mamba1LayerParams>, K3Error>,
) -> Result<Arc<Mamba1LayerParams>, K3Error> {
    let Some(state) = cache else {
        return compute();
    };
    if let Ok(guard) = state.mamba1_layers.read()
        && let Some(params) = guard.get(&key)
    {
        return Ok(Arc::clone(params));
    }
    let params = compute()?;
    if let Ok(mut guard) = state.mamba1_layers.write() {
        guard.insert(key, Arc::clone(&params));
    }
    Ok(params)
}

pub(crate) fn cached_mamba2_layer_with(
    cache: Option<&CachedModelState>,
    key: (usize, usize, usize, usize, usize, usize),
    compute: impl FnOnce() -> Result<Arc<Mamba2LayerParams>, K3Error>,
) -> Result<Arc<Mamba2LayerParams>, K3Error> {
    let Some(state) = cache else {
        return compute();
    };
    if let Ok(guard) = state.mamba2_layers.read()
        && let Some(params) = guard.get(&key)
    {
        return Ok(Arc::clone(params));
    }
    let params = compute()?;
    if let Ok(mut guard) = state.mamba2_layers.write() {
        guard.insert(key, Arc::clone(&params));
    }
    Ok(params)
}

pub(crate) fn cached_is_rwkv7_authoritative_with(
    cache: Option<&CachedModelState>,
    compute: impl FnOnce() -> bool,
) -> bool {
    let Some(state) = cache else {
        return compute();
    };
    if let Ok(guard) = state.is_rwkv7_authoritative.read()
        && let Some(val) = *guard
    {
        return val;
    }
    let val = compute();
    if let Ok(mut guard) = state.is_rwkv7_authoritative.write() {
        *guard = Some(val);
    }
    val
}

pub(crate) fn cached_ffn_norm_with(
    cache: Option<&CachedModelState>,
    layer: usize,
    compute: impl FnOnce() -> Result<Arc<[f32]>, K3Error>,
) -> Result<Arc<[f32]>, K3Error> {
    let Some(state) = cache else {
        return compute();
    };
    if let Ok(guard) = state.ffn_norms.read()
        && let Some(norm) = guard.get(&layer)
    {
        return Ok(Arc::clone(norm));
    }
    let norm = compute()?;
    if let Ok(mut guard) = state.ffn_norms.write() {
        guard.insert(layer, Arc::clone(&norm));
    }
    Ok(norm)
}

pub(crate) fn cached_shortconv_layer_with(
    cache: Option<&CachedModelState>,
    key: ShortConvCacheKey,
    compute: impl FnOnce() -> Result<Arc<ShortConvLayerParams>, K3Error>,
) -> Result<Arc<ShortConvLayerParams>, K3Error> {
    let Some(state) = cache else {
        return compute();
    };
    if let Ok(guard) = state.shortconv_layers.read()
        && let Some(params) = guard.get(&key)
    {
        return Ok(Arc::clone(params));
    }
    let params = compute()?;
    if let Ok(mut guard) = state.shortconv_layers.write() {
        guard.insert(key, Arc::clone(&params));
    }
    Ok(params)
}

pub(crate) fn cached_mamba2_max_conv_channels_with(
    cache: Option<&CachedModelState>,
    compute: impl FnOnce() -> usize,
) -> usize {
    let Some(state) = cache else {
        return compute();
    };
    if let Ok(guard) = state.mamba2_max_conv_channels.read()
        && let Some(val) = *guard
    {
        return val;
    }
    let val = compute();
    if let Ok(mut guard) = state.mamba2_max_conv_channels.write() {
        *guard = Some(val);
    }
    val
}

pub(crate) fn cached_rwkv_cm_names_with(
    cache: Option<&CachedModelState>,
    layer: usize,
    compute: impl FnOnce() -> Result<Arc<RwkvCmLayerNames>, K3Error>,
) -> Result<Arc<RwkvCmLayerNames>, K3Error> {
    let Some(state) = cache else {
        return compute();
    };
    if let Ok(guard) = state.rwkv_cm_names.read()
        && let Some(names) = guard.get(&layer)
    {
        return Ok(Arc::clone(names));
    }
    let names = compute()?;
    if let Ok(mut guard) = state.rwkv_cm_names.write() {
        guard.insert(layer, Arc::clone(&names));
    }
    Ok(names)
}

pub(crate) fn cached_rwkv7_names_with(
    cache: Option<&CachedModelState>,
    layer: usize,
) -> Arc<Rwkv7LayerNames> {
    if let Some(state) = cache
        && let Ok(guard) = state.rwkv7_names.read()
        && let Some(names) = guard.get(&layer)
    {
        return Arc::clone(names);
    }
    let names = Arc::new(Rwkv7LayerNames::for_layer(layer));
    if let Some(state) = cache
        && let Ok(mut guard) = state.rwkv7_names.write()
    {
        guard.insert(layer, Arc::clone(&names));
    }
    names
}

pub(crate) fn cached_dense_attn_layer_with(
    cache: Option<&CachedModelState>,
    layer: usize,
    compute: impl FnOnce() -> Result<Arc<DenseAttnLayerNames>, K3Error>,
) -> Result<Arc<DenseAttnLayerNames>, K3Error> {
    let Some(state) = cache else {
        return compute();
    };
    if let Ok(guard) = state.dense_attn_layers.read()
        && let Some(names) = guard.get(&layer)
    {
        return Ok(Arc::clone(names));
    }
    let names = compute()?;
    if let Ok(mut guard) = state.dense_attn_layers.write() {
        guard.insert(layer, Arc::clone(&names));
    }
    Ok(names)
}

pub(crate) fn cached_dense_ffn_layer_with(
    cache: Option<&CachedModelState>,
    layer: usize,
    compute: impl FnOnce() -> Result<Arc<DenseFfnLayerNames>, K3Error>,
) -> Result<Arc<DenseFfnLayerNames>, K3Error> {
    let Some(state) = cache else {
        return compute();
    };
    if let Ok(guard) = state.dense_ffn_layers.read()
        && let Some(names) = guard.get(&layer)
    {
        return Ok(Arc::clone(names));
    }
    let names = compute()?;
    if let Ok(mut guard) = state.dense_ffn_layers.write() {
        guard.insert(layer, Arc::clone(&names));
    }
    Ok(names)
}

pub(crate) fn with_tls_scratch<S: Default, R>(
    cell_key: &'static std::thread::LocalKey<std::cell::RefCell<Option<S>>>,
    f: impl FnOnce(&mut S) -> R,
) -> R {
    let mut scratch = cell_key
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_default();
    let res = f(&mut scratch);
    cell_key.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(scratch);
        }
    });
    res
}
