use std::collections::BTreeMap;

use jero_core::safetensors::test_helpers::create_synthetic_safetensors;
use jero_core::test_helpers::create_synthetic_gguf_v3_with_kvs;
use jero_core::{
    ArchRecipe, ExecutionContext, GgufArray, GgufFile, GgufValue, K3Error, ModelWeights, QuantType,
    SafeTensorsFile, TensorView,
};

use crate::arena::RECURRENT_HEADER_FLOATS;
use crate::dense::select_top_k_experts_sigmoid;
use crate::weights::{PrequantizedInput, matvec_any};
use crate::{
    CRATE_LICENSE, CRATE_NAME, GraniteRecipe, HybridLayerKind, HybridSsmTransformerRecipe,
    KV_BLOCK_SIZE, Lfm2MoeRecipe, Lfm2Recipe, Lfm3Recipe, Mamba2Recipe, NemotronHLayerKind,
    NemotronHRecipe, Rwkv7Recipe, count_hybrid_schedule_layers, crate_description,
    estimate_hybrid_recurrent_bytes_per_layer, estimate_hybrid_ssm_arena_bytes,
    hybrid_recurrent_slot_floats, inspect_ping_pong_header, lfm2_shortconv_step,
    resolve_hybrid_layer_schedule, resolve_hybrid_layer_schedule_for_metadata,
    resolve_hybrid_layer_schedule_with_metadata, select_top_k_experts,
};

struct EmptyMockWeights;

impl ModelWeights for EmptyMockWeights {
    fn tensor(&self, name: &str) -> Result<TensorView<'_>, K3Error> {
        Err(K3Error::TensorBoundsError {
            tensor_name: name.to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: "empty mock weights".to_owned(),
        })
    }

    fn tensor_count(&self) -> usize {
        0
    }

    fn total_weight_bytes(&self) -> usize {
        0
    }
}

struct DeterministicWeights {
    tensors: BTreeMap<String, (QuantType, Vec<usize>, Vec<u8>)>,
    total_bytes: usize,
}

impl DeterministicWeights {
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

    fn remove(&mut self, name: &str) {
        if let Some((_, _, old)) = self.tensors.remove(name) {
            self.total_bytes = self.total_bytes.saturating_sub(old.len());
        }
    }

    fn fill_pattern(&mut self, name: &str, shape: &[usize], base: f32, step: f32) {
        let len: usize = shape.iter().product();
        let vals: Vec<f32> = (0..len)
            .map(|i| {
                let centered = f32::from(u16::try_from(i % 19).unwrap_or(0)) - 9.0;
                base + centered * step
            })
            .collect();
        self.insert_f32(name, shape, &vals);
    }

    fn fill_ones(&mut self, name: &str, len: usize) {
        self.insert_f32(name, &[len], &vec![1.0_f32; len]);
    }

    fn to_safetensors_bytes(&self, meta: &[(&str, &str)]) -> Vec<u8> {
        let refs: Vec<(&str, QuantType, &[usize], &[u8])> = self
            .tensors
            .iter()
            .map(|(name, (q, shape, bytes))| {
                (name.as_str(), *q, shape.as_slice(), bytes.as_slice())
            })
            .collect();
        create_synthetic_safetensors(meta, &refs)
    }

    fn to_populated_gguf_bytes(&self, arch: &str, extra_kvs: &[(&str, GgufValue<'_>)]) -> Vec<u8> {
        let specs: Vec<(&str, QuantType, &[usize])> = self
            .tensors
            .iter()
            .map(|(name, (q, shape, _))| (name.as_str(), *q, shape.as_slice()))
            .collect();
        let mut buf = create_synthetic_gguf_v3_with_kvs(arch, 32, extra_kvs, &specs);
        let offsets: Vec<(usize, usize)> = {
            let parsed = GgufFile::parse(&buf).expect("parse scaffold gguf");
            self.tensors
                .keys()
                .map(|name| {
                    let view = parsed.tensor(name).expect("tensor present in scaffold");
                    (view.offset(), view.byte_len())
                })
                .collect()
        };
        for ((_, _, raw), (off, len)) in self.tensors.values().zip(offsets) {
            assert_eq!(raw.len(), len);
            buf[off..off + len].copy_from_slice(raw);
        }
        buf
    }
}

impl ModelWeights for DeterministicWeights {
    fn tensor(&self, name: &str) -> Result<TensorView<'_>, K3Error> {
        let (resolved_name, (quant, shape, bytes)) =
            self.tensors
                .get_key_value(name)
                .ok_or_else(|| K3Error::TensorBoundsError {
                    tensor_name: name.to_owned(),
                    offset: 0,
                    byte_len: 0,
                    buffer_len: self.total_bytes,
                    reason: format!("missing tensor {name}"),
                })?;
        TensorView::from_bytes(resolved_name.as_str(), *quant, shape, 0, bytes)
    }

    fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    fn total_weight_bytes(&self) -> usize {
        self.total_bytes
    }
}

#[derive(Clone, Copy)]
struct Mamba2TestDims {
    num_layers: usize,
    hidden: usize,
    d_inner: usize,
    d_conv: usize,
    d_state: usize,
    n_heads: usize,
    n_groups: usize,
    vocab: usize,
}

fn build_mamba2_weights(d: Mamba2TestDims) -> DeterministicWeights {
    let mut w = DeterministicWeights::new();
    w.fill_pattern("token_embd.weight", &[d.vocab, d.hidden], 0.2, 0.03);
    w.fill_ones("output_norm.weight", d.hidden);
    w.fill_pattern("output.weight", &[d.vocab, d.hidden], 0.1, 0.02);
    let proj_dim = 2 * d.d_inner + 2 * d.n_groups * d.d_state + d.n_heads;
    for layer in 0..d.num_layers {
        let scale = 0.02 * f32::from(u8::try_from(layer + 1).unwrap_or(1));
        w.fill_ones(&format!("blk.{layer}.attn_norm.weight"), d.hidden);
        w.fill_pattern(
            &format!("blk.{layer}.ssm_in.weight"),
            &[proj_dim, d.hidden],
            0.05,
            scale,
        );
        w.fill_pattern(
            &format!("blk.{layer}.ssm_conv1d.weight"),
            &[d.d_conv, d.d_inner],
            0.1,
            0.01,
        );
        w.insert_f32(
            &format!("blk.{layer}.ssm_conv1d.bias"),
            &[d.d_inner],
            &vec![0.02_f32; d.d_inner],
        );
        w.insert_f32(
            &format!("blk.{layer}.ssm_dt.bias"),
            &[d.n_heads],
            &vec![0.1_f32; d.n_heads],
        );
        w.insert_f32(
            &format!("blk.{layer}.ssm_a"),
            &[d.n_heads],
            &vec![-0.4_f32; d.n_heads],
        );
        w.insert_f32(
            &format!("blk.{layer}.ssm_d"),
            &[d.n_heads],
            &vec![0.75_f32; d.n_heads],
        );
        w.fill_pattern(
            &format!("blk.{layer}.ssm_out.weight"),
            &[d.hidden, d.d_inner],
            0.04,
            scale,
        );
    }
    w
}

fn build_rwkv7_weights(
    num_layers: usize,
    hidden: usize,
    ffn_dim: usize,
    n_heads: usize,
    head_size: usize,
    vocab: usize,
) -> DeterministicWeights {
    let mut w = DeterministicWeights::new();
    let vec_dim = n_heads * head_size;
    w.fill_pattern("token_embd.weight", &[vocab, hidden], 0.15, 0.02);
    w.fill_ones("output_norm.weight", hidden);
    w.fill_pattern("output.weight", &[vocab, hidden], 0.08, 0.02);
    for layer in 0..num_layers {
        let scale = 0.015 * f32::from(u8::try_from(layer + 1).unwrap_or(1));
        w.fill_ones(&format!("blk.{layer}.attn_norm.weight"), hidden);
        w.fill_ones(&format!("blk.{layer}.ffn_norm.weight"), hidden);
        w.insert_f32(
            &format!("blk.{layer}.time_mix_x_r"),
            &[hidden],
            &vec![0.5_f32; hidden],
        );
        w.insert_f32(
            &format!("blk.{layer}.channel_mix_lerp_k"),
            &[hidden],
            &vec![0.5_f32; hidden],
        );
        for suffix in [
            "time_mix_r.weight",
            "time_mix_w.weight",
            "time_mix_k.weight",
            "time_mix_v.weight",
            "time_mix_a.weight",
            "time_mix_g.weight",
        ] {
            w.fill_pattern(
                &format!("blk.{layer}.{suffix}"),
                &[vec_dim, hidden],
                0.03,
                scale,
            );
        }
        w.fill_pattern(
            &format!("blk.{layer}.time_mix_output.weight"),
            &[hidden, vec_dim],
            0.04,
            scale,
        );
        w.fill_pattern(
            &format!("blk.{layer}.channel_mix_key.weight"),
            &[ffn_dim, hidden],
            0.03,
            scale,
        );
        w.fill_pattern(
            &format!("blk.{layer}.channel_mix_value.weight"),
            &[hidden, ffn_dim],
            0.03,
            scale,
        );
    }
    w
}

#[derive(Clone, Copy)]
struct HybridTestDims {
    hidden: usize,
    ffn_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    d_inner: usize,
    d_conv: usize,
    d_state: usize,
    ssm_heads: usize,
    ssm_groups: usize,
    l_cache: usize,
    vocab: usize,
    moe_layers: Option<(usize, usize, usize)>,
}

impl HybridTestDims {
    const fn compact(moe_layers: Option<(usize, usize, usize)>) -> Self {
        Self {
            hidden: 4,
            ffn_dim: 8,
            q_dim: 4,
            kv_dim: 2,
            d_inner: 4,
            d_conv: 2,
            d_state: 2,
            ssm_heads: 2,
            ssm_groups: 1,
            l_cache: 3,
            vocab: 8,
            moe_layers,
        }
    }
}

fn populate_hybrid_ffn(w: &mut DeterministicWeights, layer: usize, d: HybridTestDims, scale: f32) {
    w.fill_ones(&format!("blk.{layer}.ffn_norm.weight"), d.hidden);
    if let Some((num_dense, num_experts, expert_ffn_dim)) = d.moe_layers
        && layer >= num_dense
    {
        w.fill_pattern(
            &format!("blk.{layer}.ffn_gate_inp.weight"),
            &[num_experts, d.hidden],
            0.05,
            scale,
        );
        for exp in 0..num_experts {
            let exp_bias = 0.03 + 0.005 * f32::from(u8::try_from(exp).unwrap_or(0));
            w.fill_pattern(
                &format!("blk.{layer}.ffn_gate_exps.{exp}.weight"),
                &[expert_ffn_dim, d.hidden],
                exp_bias,
                scale,
            );
            w.fill_pattern(
                &format!("blk.{layer}.ffn_up_exps.{exp}.weight"),
                &[expert_ffn_dim, d.hidden],
                exp_bias,
                scale,
            );
            w.fill_pattern(
                &format!("blk.{layer}.ffn_down_exps.{exp}.weight"),
                &[d.hidden, expert_ffn_dim],
                exp_bias,
                scale,
            );
        }
    } else {
        w.fill_pattern(
            &format!("blk.{layer}.ffn_gate.weight"),
            &[d.ffn_dim, d.hidden],
            0.04,
            scale,
        );
        w.fill_pattern(
            &format!("blk.{layer}.ffn_up.weight"),
            &[d.ffn_dim, d.hidden],
            0.05,
            scale,
        );
        w.fill_pattern(
            &format!("blk.{layer}.ffn_down.weight"),
            &[d.hidden, d.ffn_dim],
            0.03,
            scale,
        );
    }
}

fn build_hybrid_weights(schedule: &[HybridLayerKind], d: HybridTestDims) -> DeterministicWeights {
    let mut w = DeterministicWeights::new();
    w.fill_pattern("token_embd.weight", &[d.vocab, d.hidden], 0.15, 0.03);
    w.fill_ones("output_norm.weight", d.hidden);
    w.fill_pattern("output.weight", &[d.vocab, d.hidden], 0.1, 0.02);

    let proj_dim = 2 * d.d_inner + 2 * d.ssm_groups * d.d_state + d.ssm_heads;
    for (layer, &kind) in schedule.iter().enumerate() {
        let scale = 0.015 * f32::from(u8::try_from(layer + 1).unwrap_or(1));
        match kind {
            HybridLayerKind::GqaAttention { .. } => {
                w.fill_ones(&format!("blk.{layer}.attn_norm.weight"), d.hidden);
                w.fill_pattern(
                    &format!("blk.{layer}.attn_q.weight"),
                    &[d.q_dim, d.hidden],
                    0.05,
                    scale,
                );
                w.fill_pattern(
                    &format!("blk.{layer}.attn_k.weight"),
                    &[d.kv_dim, d.hidden],
                    0.04,
                    scale,
                );
                w.fill_pattern(
                    &format!("blk.{layer}.attn_v.weight"),
                    &[d.kv_dim, d.hidden],
                    0.06,
                    scale,
                );
                w.fill_pattern(
                    &format!("blk.{layer}.attn_output.weight"),
                    &[d.hidden, d.q_dim],
                    0.04,
                    scale,
                );
            }
            HybridLayerKind::Mamba2Ssd { .. } => {
                w.fill_ones(&format!("blk.{layer}.attn_norm.weight"), d.hidden);
                w.fill_pattern(
                    &format!("blk.{layer}.ssm_in.weight"),
                    &[proj_dim, d.hidden],
                    0.05,
                    scale,
                );
                w.fill_pattern(
                    &format!("blk.{layer}.ssm_conv1d.weight"),
                    &[d.d_conv, d.d_inner],
                    0.1,
                    0.01,
                );
                w.insert_f32(
                    &format!("blk.{layer}.ssm_a"),
                    &[d.ssm_heads],
                    &vec![-0.4_f32; d.ssm_heads],
                );
                w.insert_f32(
                    &format!("blk.{layer}.ssm_d"),
                    &[d.ssm_heads],
                    &vec![0.8_f32; d.ssm_heads],
                );
                w.fill_pattern(
                    &format!("blk.{layer}.ssm_out.weight"),
                    &[d.hidden, d.d_inner],
                    0.04,
                    scale,
                );
            }
            HybridLayerKind::Lfm2ShortConv { .. } => {
                w.fill_ones(&format!("blk.{layer}.operator_norm.weight"), d.hidden);
                w.fill_pattern(
                    &format!("blk.{layer}.shortconv.in_proj.weight"),
                    &[3 * d.hidden, d.hidden],
                    0.04,
                    scale,
                );
                w.fill_pattern(
                    &format!("blk.{layer}.shortconv.conv.weight"),
                    &[d.l_cache, d.hidden],
                    0.12,
                    0.01,
                );
                w.fill_pattern(
                    &format!("blk.{layer}.shortconv.out_proj.weight"),
                    &[d.hidden, d.hidden],
                    0.04,
                    scale,
                );
            }
        }
        populate_hybrid_ffn(&mut w, layer, d, scale);
    }
    w
}

/// Asserts exact bit-identity natively (allowing 1-ULP `Accelerate`/`NEON` FMA rounding on macOS
/// `aarch64`) and tight ULP parity under Miri float-jitter testing.
fn assert_parity_slices(lhs: &[f32], rhs: &[f32]) {
    #[cfg(all(not(miri), not(all(target_os = "macos", target_arch = "aarch64"))))]
    {
        assert_eq!(lhs, rhs);
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    {
        assert_eq!(lhs.len(), rhs.len());
        for (idx, (&a, &b)) in lhs.iter().zip(rhs.iter()).enumerate() {
            let tol = a.abs().max(b.abs()).max(1.0) * 1e-6;
            assert!(
                (a - b).abs() <= tol,
                "parity mismatch at index {idx}: lhs={a} rhs={b} (tol={tol})"
            );
        }
    }
    #[cfg(miri)]
    {
        assert_eq!(lhs.len(), rhs.len());
        for (idx, (&a, &b)) in lhs.iter().zip(rhs.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5,
                "parity mismatch at index {idx}: lhs={a} rhs={b}"
            );
        }
    }
}

#[test]
fn crate_metadata_and_constants() {
    assert_eq!(CRATE_NAME, "jero-arch-ssm");
    assert_eq!(
        CRATE_LICENSE,
        "LGPL-3.0-only WITH LGPL-3.0-linking-exception"
    );
    assert_ne!(crate_description(), "");
    assert_eq!(KV_BLOCK_SIZE, 16);
    assert_eq!(RECURRENT_HEADER_FLOATS, 16);
}

#[test]
fn test_mamba2_recipe_forward_and_ping_pong_arena() {
    let mut recipe = Mamba2Recipe::new();
    recipe.num_layers = 2;
    recipe.hidden_dim = 4;
    recipe.d_inner = 8;
    recipe.d_conv = 3;
    recipe.d_state = 2;
    recipe.n_heads = 2;
    recipe.n_groups = 1;
    recipe.vocab_size = 8;
    assert_eq!(recipe.architecture_id(), "mamba2");
    assert_eq!(recipe.target_layouts(), &["native", "ime_tile_8x16"]);
    assert!(recipe.supports_quant(QuantType::Q4_K_M));
    assert!(recipe.supports_quant(QuantType::Q8_0));
    assert_eq!(Mamba2Recipe::new_mamba().architecture_id(), "mamba");

    let weights = build_mamba2_weights(Mamba2TestDims {
        num_layers: 2,
        hidden: 4,
        d_inner: 8,
        d_conv: 3,
        d_state: 2,
        n_heads: 2,
        n_groups: 1,
        vocab: 8,
    });
    let mut kv_arena = vec![0.0_f32; RECURRENT_HEADER_FLOATS + 2 * 2 * 32];
    let mut logits_prefill = vec![0.0_f32; 8];
    {
        let mut ctx =
            ExecutionContext::new(&[1_u32, 3], 64, &mut logits_prefill, &mut kv_arena).unwrap();
        recipe
            .prefill_step(&mut ctx, &weights)
            .expect("Mamba2Recipe chunked prefill succeeds");
        assert_eq!(ctx.position(), 2);
        assert!(ctx.logits().iter().all(|v| v.is_finite()));
    }
    assert!(logits_prefill.iter().any(|&v| v.abs() > 1e-6));
    assert_eq!(inspect_ping_pong_header(&kv_arena), Some((1, 2)));

    let mut logits_decode = vec![0.0_f32; 8];
    {
        let mut ctx_dec = ExecutionContext::new_prefill_chunk(
            &[5_u32],
            64,
            2,
            true,
            &mut logits_decode,
            &mut kv_arena,
        )
        .unwrap();
        ctx_dec.prepare_decode(5).unwrap();
        recipe
            .decode_step(&mut ctx_dec, &weights)
            .expect("Mamba2Recipe decode step succeeds");
        assert_eq!(ctx_dec.position(), 3);
        assert!(ctx_dec.logits().iter().all(|v| v.is_finite()));
    }
    assert_eq!(inspect_ping_pong_header(&kv_arena), Some((0, 3)));
    assert_ne!(logits_prefill, logits_decode);
}

#[test]
fn test_rwkv7_recipe_forward_and_hf_safetensors_aliases() {
    let mut recipe = Rwkv7Recipe::new();
    recipe.num_layers = 2;
    recipe.hidden_dim = 4;
    recipe.ffn_dim = 8;
    recipe.head_size = 2;
    recipe.n_heads = 2;
    recipe.vocab_size = 8;
    assert_eq!(recipe.architecture_id(), "rwkv7");
    assert!(recipe.supports_quant(QuantType::Q8_0));
    assert_eq!(Rwkv7Recipe::new_rwkv6().architecture_id(), "rwkv6");

    let weights = build_rwkv7_weights(2, 4, 8, 2, 2, 8);
    let slot_floats = 2 * 4 + 2 * 2 * 2;
    let mut kv_gguf = vec![0.0_f32; RECURRENT_HEADER_FLOATS + 2 * 2 * slot_floats];
    let mut logits_gguf = vec![0.0_f32; 8];
    {
        let mut ctx =
            ExecutionContext::new(&[2_u32, 4], 64, &mut logits_gguf, &mut kv_gguf).unwrap();
        recipe.prefill_step(&mut ctx, &weights).unwrap();
        assert_eq!(ctx.position(), 2);
    }
    assert_eq!(inspect_ping_pong_header(&kv_gguf), Some((1, 2)));
    {
        let mut ctx = ExecutionContext::new_prefill_chunk(
            &[6_u32],
            64,
            2,
            true,
            &mut logits_gguf,
            &mut kv_gguf,
        )
        .unwrap();
        ctx.prepare_decode(6).unwrap();
        recipe.decode_step(&mut ctx, &weights).unwrap();
        assert_eq!(ctx.position(), 3);
    }
    assert_eq!(inspect_ping_pong_header(&kv_gguf), Some((0, 3)));
    assert!(logits_gguf.iter().all(|v| v.is_finite()));

    // Verify SafeTensorsFile with HF `rwkv.blocks.*` names yields identical output.
    let mut hf_weights = DeterministicWeights::new();
    for (name, (q, shape, bytes)) in &weights.tensors {
        let mapped = match name.as_str() {
            "token_embd.weight" => "rwkv.embeddings.weight".to_owned(),
            "output_norm.weight" => "rwkv.ln_out.weight".to_owned(),
            "output.weight" => "head.weight".to_owned(),
            other => other
                .replace("blk.", "rwkv.blocks.")
                .replace(".attn_norm.weight", ".ln1.weight")
                .replace(".ffn_norm.weight", ".ln2.weight")
                .replace(".time_mix_x_r", ".att.x_r")
                .replace(".time_mix_r.weight", ".att.receptance.weight")
                .replace(".time_mix_w.weight", ".att.w.weight")
                .replace(".time_mix_k.weight", ".att.key.weight")
                .replace(".time_mix_v.weight", ".att.value.weight")
                .replace(".time_mix_a.weight", ".att.a.weight")
                .replace(".time_mix_g.weight", ".att.gate.weight")
                .replace(".time_mix_output.weight", ".att.output.weight")
                .replace(".channel_mix_lerp_k", ".ffn.x_k")
                .replace(".channel_mix_key.weight", ".ffn.key.weight")
                .replace(".channel_mix_value.weight", ".ffn.value.weight"),
        };
        hf_weights.insert_raw(&mapped, *q, shape, bytes.clone());
    }
    let st_bytes = hf_weights.to_safetensors_bytes(&[("general.architecture", "rwkv7")]);
    let st = SafeTensorsFile::from_bytes(&st_bytes).expect("parse rwkv7 safetensors");
    let mut kv_st = vec![0.0_f32; RECURRENT_HEADER_FLOATS + 2 * 2 * slot_floats];
    let mut logits_st = vec![0.0_f32; 8];
    {
        let mut ctx = ExecutionContext::new(&[2_u32, 4], 64, &mut logits_st, &mut kv_st).unwrap();
        recipe.prefill_step(&mut ctx, &st).unwrap();
        ctx.prepare_decode(6).unwrap();
        recipe.decode_step(&mut ctx, &st).unwrap();
    }
    assert_parity_slices(&logits_gguf, &logits_st);
    assert_parity_slices(&kv_gguf, &kv_st);
}

#[test]
fn test_hybrid_ssm_lfm2_granitehybrid_and_lfm2_shortconv_step() {
    for arch in ["jamba", "zamba2", "granitehybrid", "lfm2"] {
        let schedule = if arch == "lfm2" {
            vec![
                HybridLayerKind::Lfm2ShortConv {
                    recurrent_layer_slot: 0,
                },
                HybridLayerKind::GqaAttention { kv_layer_slot: 0 },
            ]
        } else {
            vec![
                HybridLayerKind::Mamba2Ssd {
                    recurrent_layer_slot: 0,
                },
                HybridLayerKind::GqaAttention { kv_layer_slot: 0 },
            ]
        };
        let mut recipe = HybridSsmTransformerRecipe::from_schedule(arch, schedule.clone());
        recipe.hidden_dim = 4;
        recipe.ffn_dim = 8;
        recipe.n_heads_q = 2;
        recipe.n_heads_kv = 1;
        recipe.head_dim = 2;
        recipe.d_inner = 4;
        recipe.d_conv = 2;
        recipe.d_state = 2;
        recipe.shortconv_l_cache = 3;
        recipe.vocab_size = 8;

        let weights = build_hybrid_weights(&schedule, HybridTestDims::compact(None));
        let mut kv_arena = vec![0.0_f32; 256];
        let mut logits = vec![0.0_f32; 8];
        let mut ctx = ExecutionContext::new(&[1_u32, 2], 64, &mut logits, &mut kv_arena).unwrap();
        recipe.prefill_step(&mut ctx, &weights).unwrap();
        assert_eq!(ctx.position(), 2);
        ctx.prepare_decode(3).unwrap();
        recipe.decode_step(&mut ctx, &weights).unwrap();
        assert_eq!(ctx.position(), 3);
        assert!(ctx.logits().iter().all(|v| v.is_finite()));
    }

    // Direct lfm2_shortconv_step helper check.
    let mut conv_state = [0.0_f32; 4]; // dim=2, l_cache=3 -> hist=2
    let b_gate = [1.0_f32, 0.5];
    let c_gate = [0.5_f32, 1.0];
    let x_proj = [2.0_f32, -1.0];
    let conv_weight = [0.1_f32, 0.2, 0.5, 0.1, 0.2, 0.5];
    let mut out = [0.0_f32; 2];
    lfm2_shortconv_step(
        &mut conv_state,
        &b_gate,
        &c_gate,
        &x_proj,
        &conv_weight,
        Some(&[0.1, -0.1]),
        &mut out,
        2,
        3,
    )
    .expect("lfm2_shortconv_step succeeds");
    assert!(out.iter().all(|v| v.is_finite()));
    assert_eq!(conv_state, [0.0, 2.0, 0.0, -0.5]);
}

#[test]
fn test_lfm2moe_recipe_per_expert_and_3d_stacked() {
    let schedule = vec![
        HybridLayerKind::Lfm2ShortConv {
            recurrent_layer_slot: 0,
        },
        HybridLayerKind::GqaAttention { kv_layer_slot: 0 },
    ];
    let mut recipe = Lfm2MoeRecipe::new();
    recipe.base.layer_schedule = schedule.clone();
    recipe.base.hidden_dim = 4;
    recipe.base.ffn_dim = 8;
    recipe.base.n_heads_q = 2;
    recipe.base.n_heads_kv = 1;
    recipe.base.head_dim = 2;
    recipe.base.shortconv_l_cache = 3;
    recipe.base.vocab_size = 8;
    recipe.num_experts = 4;
    recipe.num_experts_per_tok = 2;
    recipe.expert_ffn_dim = 8;
    recipe.num_dense_layers = 1;

    assert_eq!(recipe.architecture_id(), "lfm2moe");
    let weights = build_hybrid_weights(&schedule, HybridTestDims::compact(Some((1, 4, 8))));
    let mut kv_arena = vec![0.0_f32; 256];
    let mut logits = vec![0.0_f32; 8];
    let mut ctx = ExecutionContext::new(&[1_u32, 3], 64, &mut logits, &mut kv_arena).unwrap();
    recipe.prefill_step(&mut ctx, &weights).unwrap();
    ctx.prepare_decode(2).unwrap();
    recipe.decode_step(&mut ctx, &weights).unwrap();
    assert_eq!(ctx.position(), 3);
    assert!(ctx.logits().iter().all(|v| v.is_finite()));

    let top = select_top_k_experts(&[0.2, 1.5, 1.5, -0.3], 2, true);
    assert_eq!(top.len(), 2);
    assert_eq!(top[0].0, 1);
    assert_eq!(top[1].0, 2);
}

#[test]
fn test_granite_recipe_multipliers_and_gguf_safetensors_parity() {
    let mut base = GraniteRecipe::new();
    base.num_layers = 2;
    base.hidden_dim = 4;
    base.ffn_dim = 8;
    base.n_heads_q = 2;
    base.n_heads_kv = 1;
    base.head_dim = 2;
    base.vocab_size = 8;

    let schedule = vec![
        HybridLayerKind::GqaAttention { kv_layer_slot: 0 },
        HybridLayerKind::GqaAttention { kv_layer_slot: 1 },
    ];
    let mut weights = build_hybrid_weights(&schedule, HybridTestDims::compact(None));
    weights.insert_f32("blk.0.attn_q.bias", &[4], &[0.05, -0.05, 0.02, -0.02]);
    weights.insert_f32("blk.0.ffn_down.bias", &[4], &[0.01, -0.02, 0.03, -0.01]);

    let mut scaled = base.clone();
    scaled.embedding_scale = 2.0;
    scaled.residual_scale = 0.5;
    scaled.attention_scale = Some(0.25);
    scaled.logit_scale = 4.0;

    let mut kv_a = vec![0.0_f32; 256];
    let mut kv_b = vec![0.0_f32; 256];
    let mut logits_a = vec![0.0_f32; 8];
    let mut logits_b = vec![0.0_f32; 8];
    {
        let mut ctx_a = ExecutionContext::new(&[1_u32, 2], 64, &mut logits_a, &mut kv_a).unwrap();
        let mut ctx_b = ExecutionContext::new(&[1_u32, 2], 64, &mut logits_b, &mut kv_b).unwrap();
        base.prefill_step(&mut ctx_a, &weights).unwrap();
        scaled.prefill_step(&mut ctx_b, &weights).unwrap();
        ctx_a.prepare_decode(3).unwrap();
        ctx_b.prepare_decode(3).unwrap();
        base.decode_step(&mut ctx_a, &weights).unwrap();
        scaled.decode_step(&mut ctx_b, &weights).unwrap();
    }
    assert_ne!(logits_a, logits_b);
    assert!(logits_b.iter().all(|v| v.is_finite()));

    // Verify causal dependence on preserved KV prefix.
    let mut kv_alt = vec![0.0_f32; 256];
    let mut logits_alt = vec![0.0_f32; 8];
    {
        let mut ctx_alt =
            ExecutionContext::new(&[6_u32, 2], 64, &mut logits_alt, &mut kv_alt).unwrap();
        base.prefill_step(&mut ctx_alt, &weights).unwrap();
        ctx_alt.prepare_decode(3).unwrap();
        base.decode_step(&mut ctx_alt, &weights).unwrap();
    }
    assert_ne!(logits_a, logits_alt);

    // Verify GGUF vs SafeTensors bit-identical parity on GraniteRecipe.
    let gguf_bytes = weights.to_populated_gguf_bytes(
        "granite",
        &[
            ("granite.block_count", GgufValue::Uint32(2)),
            ("granite.embedding_length", GgufValue::Uint32(4)),
            ("granite.feed_forward_length", GgufValue::Uint32(8)),
            ("granite.attention.head_count", GgufValue::Uint32(2)),
            ("granite.attention.head_count_kv", GgufValue::Uint32(1)),
        ],
    );
    let st_bytes = weights.to_safetensors_bytes(&[("general.architecture", "granite")]);
    let gguf = GgufFile::parse(&gguf_bytes).unwrap();
    let st = SafeTensorsFile::from_bytes(&st_bytes).unwrap();

    let mut kv_g = vec![0.0_f32; 256];
    let mut kv_s = vec![0.0_f32; 256];
    let mut logits_g = vec![0.0_f32; 8];
    let mut logits_s = vec![0.0_f32; 8];
    {
        let mut ctx_g = ExecutionContext::new(&[1_u32, 2], 64, &mut logits_g, &mut kv_g).unwrap();
        let mut ctx_s = ExecutionContext::new(&[1_u32, 2], 64, &mut logits_s, &mut kv_s).unwrap();
        base.prefill_step(&mut ctx_g, &gguf).unwrap();
        base.prefill_step(&mut ctx_s, &st).unwrap();
        ctx_g.prepare_decode(3).unwrap();
        ctx_s.prepare_decode(3).unwrap();
        base.decode_step(&mut ctx_g, &gguf).unwrap();
        base.decode_step(&mut ctx_s, &st).unwrap();
    }
    assert_parity_slices(&logits_g, &logits_s);
    assert_parity_slices(&kv_g, &kv_s);
}

#[test]
fn test_resolve_hybrid_layer_schedule_gguf_and_safetensors() {
    let kvs = [
        ("lfm2.block_count", GgufValue::Uint32(4)),
        ("lfm2.embedding_length", GgufValue::Uint32(4)),
        ("lfm2.attention.head_count", GgufValue::Uint32(2)),
        ("lfm2.attention.head_count_kv", GgufValue::Uint32(1)),
        ("lfm2.context_length", GgufValue::Uint32(64)),
    ];
    let specs = [
        ("token_embd.weight", QuantType::F32, &[4_usize, 8][..]),
        ("blk.0.shortconv.conv.weight", QuantType::F32, &[4, 3][..]),
        ("blk.1.ssm_in.weight", QuantType::F32, &[4, 8][..]),
        ("blk.2.attn_q.weight", QuantType::F32, &[4, 4][..]),
        (
            "blk.3.shortconv.in_proj.weight",
            QuantType::F32,
            &[4, 12][..],
        ),
    ];
    let bytes = create_synthetic_gguf_v3_with_kvs("lfm2", 64, &kvs, &specs);
    let gguf = GgufFile::parse(&bytes).expect("parse hybrid schedule gguf");
    let expected = vec![
        HybridLayerKind::Lfm2ShortConv {
            recurrent_layer_slot: 0,
        },
        HybridLayerKind::Mamba2Ssd {
            recurrent_layer_slot: 1,
        },
        HybridLayerKind::GqaAttention { kv_layer_slot: 0 },
        HybridLayerKind::Lfm2ShortConv {
            recurrent_layer_slot: 2,
        },
    ];
    assert_eq!(resolve_hybrid_layer_schedule(4, &gguf), expected);

    let st_bytes = create_synthetic_safetensors(
        &[("general.architecture", "lfm2")],
        &[
            (
                "model.embed_tokens.weight",
                QuantType::F32,
                &[8, 4],
                &[0; 128],
            ),
            (
                "model.layers.0.conv.conv.weight",
                QuantType::F32,
                &[4, 3],
                &[0; 48],
            ),
            (
                "model.layers.1.mamba.in_proj.weight",
                QuantType::F32,
                &[8, 4],
                &[0; 128],
            ),
            (
                "model.layers.2.self_attn.q_proj.weight",
                QuantType::F32,
                &[4, 4],
                &[0; 64],
            ),
            (
                "model.layers.3.conv.in_proj.weight",
                QuantType::F32,
                &[12, 4],
                &[0; 192],
            ),
        ],
    );
    let st = SafeTensorsFile::from_bytes(&st_bytes).expect("parse hybrid schedule safetensors");
    assert_eq!(resolve_hybrid_layer_schedule(4, &st), expected);
}

#[test]
fn test_resolve_hybrid_layer_schedule_metadata_and_budgeting() {
    let meta_kvs = [
        (
            "granitehybrid.attention.head_count_kv",
            GgufValue::Array(GgufArray::Uint32(vec![0, 2, 0, 0])),
        ),
        ("granitehybrid.block_count", GgufValue::Uint32(4)),
        ("granitehybrid.embedding_length", GgufValue::Uint32(16)),
        ("granitehybrid.attention.head_count", GgufValue::Uint32(4)),
        ("granitehybrid.ssm.inner_size", GgufValue::Uint32(16)),
        ("granitehybrid.ssm.conv_kernel", GgufValue::Uint32(4)),
        ("granitehybrid.ssm.state_size", GgufValue::Uint32(4)),
        ("granitehybrid.context_length", GgufValue::Uint32(1024)),
    ];
    let m_bytes = create_synthetic_gguf_v3_with_kvs("granitehybrid", 1024, &meta_kvs, &[]);
    let m_gguf = GgufFile::parse(&m_bytes).unwrap();
    let sched = resolve_hybrid_layer_schedule_with_metadata(
        "granitehybrid",
        4,
        Some(m_gguf.metadata()),
        &m_gguf,
    );
    assert_eq!(
        sched,
        vec![
            HybridLayerKind::Mamba2Ssd {
                recurrent_layer_slot: 0
            },
            HybridLayerKind::GqaAttention { kv_layer_slot: 0 },
            HybridLayerKind::Mamba2Ssd {
                recurrent_layer_slot: 1
            },
            HybridLayerKind::Mamba2Ssd {
                recurrent_layer_slot: 2
            },
        ]
    );
    assert_eq!(count_hybrid_schedule_layers(m_gguf.metadata()), (1, 3));
    assert_eq!(
        hybrid_recurrent_slot_floats("granitehybrid", 16, 16, 4, 4, 3),
        Some(16 * (3 + 4))
    );
    assert_eq!(
        estimate_hybrid_recurrent_bytes_per_layer(m_gguf.metadata()).unwrap(),
        16 * 7 * 4
    );
    assert!(estimate_hybrid_ssm_arena_bytes(&sched, 64, 1024, 16 * 7 * 4).unwrap() > 1024);
    assert!(matches!(
        estimate_hybrid_ssm_arena_bytes(&sched, 0, 1024, 128),
        Err(K3Error::CapabilityMismatch { .. })
    ));
    assert_eq!(
        resolve_hybrid_layer_schedule_for_metadata("lfm2", 4, None).len(),
        4
    );
}

#[test]
fn negative_empty_weights_fail_closed_across_all_five_recipes() {
    let mamba = {
        let mut r = Mamba2Recipe::new();
        r.num_layers = 1;
        r.hidden_dim = 4;
        r.d_inner = 4;
        r.d_conv = 2;
        r.d_state = 2;
        r.n_heads = 2;
        r.vocab_size = 8;
        r
    };
    let rwkv = {
        let mut r = Rwkv7Recipe::new();
        r.num_layers = 1;
        r.hidden_dim = 4;
        r.ffn_dim = 8;
        r.head_size = 2;
        r.n_heads = 2;
        r.vocab_size = 8;
        r
    };
    let hybrid = {
        let mut r = HybridSsmTransformerRecipe::from_schedule(
            "lfm2",
            vec![HybridLayerKind::Lfm2ShortConv {
                recurrent_layer_slot: 0,
            }],
        );
        r.hidden_dim = 4;
        r.ffn_dim = 8;
        r.vocab_size = 8;
        r
    };
    let moe = {
        let mut r = Lfm2MoeRecipe::new();
        r.base.layer_schedule = vec![HybridLayerKind::GqaAttention { kv_layer_slot: 0 }];
        r.base.hidden_dim = 4;
        r.base.ffn_dim = 8;
        r.base.n_heads_q = 2;
        r.base.n_heads_kv = 1;
        r.base.head_dim = 2;
        r.base.vocab_size = 8;
        r.num_dense_layers = 0;
        r
    };
    let granite = {
        let mut r = GraniteRecipe::new();
        r.num_layers = 1;
        r.hidden_dim = 4;
        r.ffn_dim = 8;
        r.n_heads_q = 2;
        r.n_heads_kv = 1;
        r.head_dim = 2;
        r.vocab_size = 8;
        r
    };

    let recipes: [&dyn ArchRecipe; 5] = [&mamba, &rwkv, &hybrid, &moe, &granite];
    for recipe in recipes {
        let mut logits = vec![0.0_f32; 8];
        let mut kv = vec![0.0_f32; 256];
        {
            let mut ctx = ExecutionContext::new(&[0_u32, 1], 64, &mut logits, &mut kv).unwrap();
            let prefill_err = recipe
                .prefill_step(&mut ctx, &EmptyMockWeights)
                .expect_err("empty weights must fail prefill");
            assert!(
                matches!(prefill_err, K3Error::TensorBoundsError { .. }),
                "{}: expected TensorBoundsError, got {prefill_err:?}",
                recipe.architecture_id()
            );
            assert_eq!(ctx.position(), 0);
        }
        assert_eq!(inspect_ping_pong_header(&kv), None);

        let mut ctx = ExecutionContext::new(&[0_u32, 1], 64, &mut logits, &mut kv).unwrap();
        ctx.prepare_decode(2).unwrap();
        let decode_err = recipe
            .decode_step(&mut ctx, &EmptyMockWeights)
            .expect_err("empty weights must fail decode");
        assert!(
            matches!(decode_err, K3Error::TensorBoundsError { .. }),
            "{}: expected TensorBoundsError, got {decode_err:?}",
            recipe.architecture_id()
        );
    }
}

#[test]
fn negative_missing_mandatory_mamba2_and_rwkv7_tensors_fail_closed() {
    let mut mamba = Mamba2Recipe::new();
    mamba.num_layers = 1;
    mamba.hidden_dim = 4;
    mamba.d_inner = 4;
    mamba.d_conv = 2;
    mamba.d_state = 2;
    mamba.n_heads = 2;
    mamba.n_groups = 1;
    mamba.vocab_size = 8;

    let mamba_dims = Mamba2TestDims {
        num_layers: 1,
        hidden: 4,
        d_inner: 4,
        d_conv: 2,
        d_state: 2,
        n_heads: 2,
        n_groups: 1,
        vocab: 8,
    };
    for missing in [
        "token_embd.weight",
        "blk.0.attn_norm.weight",
        "blk.0.ssm_in.weight",
        "blk.0.ssm_conv1d.weight",
        "blk.0.ssm_a",
        "blk.0.ssm_d",
        "blk.0.ssm_out.weight",
        "output_norm.weight",
    ] {
        let mut w = build_mamba2_weights(mamba_dims);
        w.remove(missing);
        let mut kv = vec![0.0_f32; RECURRENT_HEADER_FLOATS + 2 * 16];
        let mut logits = vec![0.0_f32; 8];
        let mut ctx = ExecutionContext::new(&[0_u32, 1], 64, &mut logits, &mut kv).unwrap();
        let err = mamba
            .prefill_step(&mut ctx, &w)
            .expect_err("missing Mamba2 tensor must fail closed");
        assert!(
            matches!(err, K3Error::TensorBoundsError { .. }),
            "missing '{missing}' returned {err:?}"
        );
        assert_eq!(inspect_ping_pong_header(&kv), None);
    }

    let mut rwkv = Rwkv7Recipe::new();
    rwkv.num_layers = 1;
    rwkv.hidden_dim = 4;
    rwkv.ffn_dim = 8;
    rwkv.head_size = 2;
    rwkv.n_heads = 2;
    rwkv.vocab_size = 8;
    for missing in [
        "blk.0.attn_norm.weight",
        "blk.0.time_mix_x_r",
        "blk.0.time_mix_r.weight",
        "blk.0.time_mix_w.weight",
        "blk.0.time_mix_a.weight",
        "blk.0.time_mix_output.weight",
        "blk.0.ffn_norm.weight",
        "blk.0.channel_mix_lerp_k",
        "blk.0.channel_mix_key.weight",
        "blk.0.channel_mix_value.weight",
        "output_norm.weight",
    ] {
        let mut w = build_rwkv7_weights(1, 4, 8, 2, 2, 8);
        w.remove(missing);
        let mut kv = vec![0.0_f32; 128];
        let mut logits = vec![0.0_f32; 8];
        let mut ctx = ExecutionContext::new(&[0_u32], 64, &mut logits, &mut kv).unwrap();
        let err = rwkv
            .prefill_step(&mut ctx, &w)
            .expect_err("missing RWKV7 tensor must fail closed");
        assert!(matches!(err, K3Error::TensorBoundsError { .. }));
    }
}

#[test]
fn negative_missing_mandatory_hybrid_lfm2moe_and_granite_tensors_fail_closed() {
    let schedule = vec![
        HybridLayerKind::Lfm2ShortConv {
            recurrent_layer_slot: 0,
        },
        HybridLayerKind::GqaAttention { kv_layer_slot: 0 },
    ];
    let mut moe = Lfm2MoeRecipe::new();
    moe.base.layer_schedule = schedule.clone();
    moe.base.hidden_dim = 4;
    moe.base.ffn_dim = 8;
    moe.base.n_heads_q = 2;
    moe.base.n_heads_kv = 1;
    moe.base.head_dim = 2;
    moe.base.shortconv_l_cache = 3;
    moe.base.vocab_size = 8;
    moe.num_experts = 2;
    moe.num_experts_per_tok = 2;
    moe.expert_ffn_dim = 8;
    moe.num_dense_layers = 1;

    for missing in [
        "blk.0.operator_norm.weight",
        "blk.0.shortconv.in_proj.weight",
        "blk.0.shortconv.conv.weight",
        "blk.0.shortconv.out_proj.weight",
        "blk.1.attn_norm.weight",
        "blk.1.attn_q.weight",
        "blk.1.ffn_gate_inp.weight",
        "blk.1.ffn_gate_exps.0.weight",
    ] {
        let mut w = build_hybrid_weights(&schedule, HybridTestDims::compact(Some((1, 2, 8))));
        w.remove(missing);
        let mut kv = vec![0.0_f32; 256];
        let mut logits = vec![0.0_f32; 8];
        let mut ctx = ExecutionContext::new(&[0_u32], 64, &mut logits, &mut kv).unwrap();
        let err = moe
            .prefill_step(&mut ctx, &w)
            .expect_err("missing Lfm2Moe tensor must fail closed");
        assert!(
            matches!(err, K3Error::TensorBoundsError { .. }),
            "missing '{missing}' returned {err:?}"
        );
    }

    let mut granite = GraniteRecipe::new();
    granite.num_layers = 1;
    granite.hidden_dim = 4;
    granite.ffn_dim = 8;
    granite.n_heads_q = 2;
    granite.n_heads_kv = 1;
    granite.head_dim = 2;
    granite.vocab_size = 8;
    let g_sched = vec![HybridLayerKind::GqaAttention { kv_layer_slot: 0 }];

    for missing in [
        "blk.0.attn_norm.weight",
        "blk.0.attn_q.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_norm.weight",
        "blk.0.ffn_gate.weight",
        "output_norm.weight",
    ] {
        let mut w = build_hybrid_weights(&g_sched, HybridTestDims::compact(None));
        w.remove(missing);
        let mut kv = vec![0.0_f32; 128];
        let mut logits = vec![0.0_f32; 8];
        let mut ctx = ExecutionContext::new(&[0_u32], 64, &mut logits, &mut kv).unwrap();
        assert!(matches!(
            granite.prefill_step(&mut ctx, &w),
            Err(K3Error::TensorBoundsError { .. })
        ));
    }
}

#[test]
fn negative_corrupted_shapes_and_nan_weights_fail_closed() {
    let mut granite = GraniteRecipe::new();
    granite.num_layers = 1;
    granite.hidden_dim = 4;
    granite.ffn_dim = 8;
    granite.n_heads_q = 2;
    granite.n_heads_kv = 1;
    granite.head_dim = 2;
    granite.vocab_size = 8;
    let g_sched = vec![HybridLayerKind::GqaAttention { kv_layer_slot: 0 }];

    let mut bad_shape = build_hybrid_weights(&g_sched, HybridTestDims::compact(None));
    bad_shape.fill_pattern("blk.0.attn_q.weight", &[2, 2], 0.1, 0.01);
    let mut kv = vec![0.0_f32; 128];
    let mut logits = vec![0.0_f32; 8];
    let mut ctx = ExecutionContext::new(&[0_u32], 64, &mut logits, &mut kv).unwrap();
    assert!(matches!(
        granite.prefill_step(&mut ctx, &bad_shape),
        Err(K3Error::TensorBoundsError { .. })
    ));

    let mut nan_w = build_hybrid_weights(&g_sched, HybridTestDims::compact(None));
    nan_w.insert_f32("blk.0.attn_norm.weight", &[4], &[1.0, f32::NAN, 1.0, 1.0]);
    let mut ctx_nan = ExecutionContext::new(&[0_u32], 64, &mut logits, &mut kv).unwrap();
    assert!(matches!(
        granite.prefill_step(&mut ctx_nan, &nan_w),
        Err(K3Error::TensorBoundsError { .. })
    ));
}

#[test]
fn negative_out_of_bounds_token_logits_and_matvec_validation() {
    let mut mamba = Mamba2Recipe::new();
    mamba.num_layers = 1;
    mamba.hidden_dim = 4;
    mamba.d_inner = 4;
    mamba.d_conv = 2;
    mamba.d_state = 2;
    mamba.n_heads = 2;
    mamba.n_groups = 1;
    mamba.vocab_size = 8;

    let weights = build_mamba2_weights(Mamba2TestDims {
        num_layers: 1,
        hidden: 4,
        d_inner: 4,
        d_conv: 2,
        d_state: 2,
        n_heads: 2,
        n_groups: 1,
        vocab: 8,
    });
    let mut kv = vec![0.0_f32; RECURRENT_HEADER_FLOATS + 2 * 16];

    // Token ID >= vocab rows must fail closed.
    let mut logits_ok = vec![0.0_f32; 8];
    let mut ctx_bad_tok = ExecutionContext::new(&[99_u32], 64, &mut logits_ok, &mut kv).unwrap();
    assert!(matches!(
        mamba.prefill_step(&mut ctx_bad_tok, &weights),
        Err(K3Error::TensorBoundsError { .. })
    ));

    // Logits slice > vocab rows must fail closed.
    let mut logits_too_big = vec![0.0_f32; 16];
    let mut ctx_bad_logits =
        ExecutionContext::new(&[0_u32], 64, &mut logits_too_big, &mut kv).unwrap();
    assert!(matches!(
        mamba.prefill_step(&mut ctx_bad_logits, &weights),
        Err(K3Error::TensorBoundsError { .. })
    ));

    // Direct matvec_any rejects empty and non-finite inputs.
    let mat_bytes = vec![0_u8; 4 * 4 * 4];
    let mat_view = TensorView::from_bytes("w", QuantType::F32, &[4, 4], 0, &mat_bytes).unwrap();
    assert!(matches!(
        matvec_any(&mut [], &mat_view, &[1.0; 4]),
        Err(K3Error::TensorBoundsError { .. })
    ));
    let mut out = [0.0_f32; 4];
    assert!(matches!(
        matvec_any(&mut out, &mat_view, &[1.0, f32::INFINITY, 0.0, 0.0]),
        Err(K3Error::TensorBoundsError { .. })
    ));
}

#[test]
fn stage1_lfm2_token_embd_norm_qknorm_shortconv_tied_and_batched_parity() {
    let schedule = vec![
        HybridLayerKind::Lfm2ShortConv {
            recurrent_layer_slot: 0,
        },
        HybridLayerKind::GqaAttention { kv_layer_slot: 0 },
    ];
    let dims = HybridTestDims::compact(None);
    let mut gguf_w = build_hybrid_weights(&schedule, dims);
    // Upstream LFM2-350M-Q8_0 uses `token_embd_norm.weight` (no `output_norm.weight`) and tied `token_embd.weight`.
    let norm_vec = gguf_w.tensors.remove("output_norm.weight").unwrap();
    gguf_w.insert_raw(
        "token_embd_norm.weight",
        norm_vec.0,
        &norm_vec.1,
        norm_vec.2,
    );
    gguf_w.tensors.remove("output.weight");
    // Layer 1 GQA with optional QK-norm weights.
    gguf_w.fill_ones("blk.1.attn_q_norm.weight", 2);
    gguf_w.fill_ones("blk.1.attn_k_norm.weight", 2);

    let mut recipe = HybridSsmTransformerRecipe::from_schedule("lfm2", schedule);
    recipe.hidden_dim = dims.hidden;
    recipe.ffn_dim = dims.ffn_dim;
    recipe.n_heads_q = 2;
    recipe.n_heads_kv = 1;
    recipe.head_dim = 2;
    recipe.shortconv_l_cache = dims.l_cache;
    recipe.vocab_size = dims.vocab;

    let arena_floats = 1024;
    let mut kv_batched = vec![0.0_f32; arena_floats];
    let mut logits_batched = vec![0.0_f32; dims.vocab];
    {
        let mut ctx =
            ExecutionContext::new(&[1_u32, 3, 5], 64, &mut logits_batched, &mut kv_batched)
                .unwrap();
        recipe.prefill_step(&mut ctx, &gguf_w).unwrap();
        assert_eq!(ctx.position(), 3);
    }

    // Verify token-by-token prefill matches batched prefill closely.
    let mut kv_seq = vec![0.0_f32; arena_floats];
    let mut logits_seq = vec![0.0_f32; dims.vocab];
    for (pos, &tok) in [1_u32, 3, 5].iter().enumerate() {
        let prompt_tok = [tok];
        let mut ctx = ExecutionContext::new_prefill_chunk(
            &prompt_tok,
            64,
            pos,
            pos == 2,
            &mut logits_seq,
            &mut kv_seq,
        )
        .unwrap();
        recipe.prefill_step(&mut ctx, &gguf_w).unwrap();
    }
    assert_parity_slices(&logits_batched, &logits_seq);

    // Verify HF `model.embedding_norm.weight` alias on SafeTensorsFile matches GGUF.
    let mut hf_w = DeterministicWeights::new();
    for (name, (q, shape, bytes)) in &gguf_w.tensors {
        let mapped = match name.as_str() {
            "token_embd.weight" => "model.embed_tokens.weight".to_owned(),
            "token_embd_norm.weight" => "model.embedding_norm.weight".to_owned(),
            other => other
                .replace("blk.", "model.layers.")
                .replace(".attn_norm.weight", ".input_layernorm.weight")
                .replace(".attn_q.weight", ".self_attn.q_proj.weight")
                .replace(".attn_k.weight", ".self_attn.k_proj.weight")
                .replace(".attn_v.weight", ".self_attn.v_proj.weight")
                .replace(".attn_output.weight", ".self_attn.o_proj.weight")
                .replace(".attn_q_norm.weight", ".self_attn.q_layernorm.weight")
                .replace(".attn_k_norm.weight", ".self_attn.k_layernorm.weight")
                .replace(".shortconv.in_proj.weight", ".conv.in_proj.weight")
                .replace(".shortconv.conv.weight", ".conv.conv.weight")
                .replace(".shortconv.conv.bias", ".conv.conv.bias")
                .replace(".shortconv.out_proj.weight", ".conv.out_proj.weight")
                .replace(".ffn_norm.weight", ".post_attention_layernorm.weight")
                .replace(".ffn_gate.weight", ".mlp.gate_proj.weight")
                .replace(".ffn_up.weight", ".mlp.up_proj.weight")
                .replace(".ffn_down.weight", ".mlp.down_proj.weight"),
        };
        hf_w.insert_raw(&mapped, *q, shape, bytes.clone());
    }
    let st_bytes = hf_w.to_safetensors_bytes(&[("general.architecture", "lfm2")]);
    let st = SafeTensorsFile::from_bytes(&st_bytes).expect("parse LFM2 safetensors");
    let mut kv_st = vec![0.0_f32; arena_floats];
    let mut logits_st = vec![0.0_f32; dims.vocab];
    {
        let mut ctx =
            ExecutionContext::new(&[1_u32, 3, 5], 64, &mut logits_st, &mut kv_st).unwrap();
        recipe.prefill_step(&mut ctx, &st).unwrap();
    }
    assert_parity_slices(&logits_batched, &logits_st);
}

#[test]
fn stage1_granite_and_granitehybrid_xbc_nope_scaling_and_ssm_heads() {
    // 1) Dense Granite: `logit_scale` must divide final logits (4.0 -> exact 0.25x scaling).
    let g_sched = vec![HybridLayerKind::GqaAttention { kv_layer_slot: 0 }];
    let g_dims = HybridTestDims::compact(None);
    let g_weights = build_hybrid_weights(&g_sched, g_dims);
    let mut granite_unit = GraniteRecipe::new();
    granite_unit.num_layers = 1;
    granite_unit.hidden_dim = g_dims.hidden;
    granite_unit.ffn_dim = g_dims.ffn_dim;
    granite_unit.n_heads_q = 2;
    granite_unit.n_heads_kv = 1;
    granite_unit.head_dim = 2;
    granite_unit.vocab_size = g_dims.vocab;
    granite_unit.embedding_scale = 2.5;
    granite_unit.residual_scale = 0.22;
    granite_unit.attention_scale = Some(0.125);
    granite_unit.logit_scale = 1.0;

    let mut granite_div4 = granite_unit.clone();
    granite_div4.logit_scale = 4.0;

    let mut kv_u = vec![0.0_f32; 512];
    let mut logits_u = vec![0.0_f32; g_dims.vocab];
    {
        let mut ctx = ExecutionContext::new(&[0_u32, 2, 4], 64, &mut logits_u, &mut kv_u).unwrap();
        granite_unit.prefill_step(&mut ctx, &g_weights).unwrap();
    }
    let mut kv_d = vec![0.0_f32; 512];
    let mut logits_d = vec![0.0_f32; g_dims.vocab];
    {
        let mut ctx = ExecutionContext::new(&[0_u32, 2, 4], 64, &mut logits_d, &mut kv_d).unwrap();
        granite_div4.prefill_step(&mut ctx, &g_weights).unwrap();
    }
    let scaled_expected: Vec<f32> = logits_u.iter().map(|&v| v * 0.25).collect();
    assert_parity_slices(&scaled_expected, &logits_d);

    // 2) Granite-4 hybrid: NoPE (`use_rope=false`), auto-inferred `ssm_heads=4` != `n_heads_q=2`,
    //    `xBC` conv1d (`d_inner + 2*n_groups*d_state`), `ssm_norm.weight`, and `pre_ff_layernorm`.
    let hybrid_sched = vec![
        HybridLayerKind::Mamba2Ssd {
            recurrent_layer_slot: 0,
        },
        HybridLayerKind::GqaAttention { kv_layer_slot: 0 },
    ];
    let mut hybrid_dims = HybridTestDims::compact(None);
    hybrid_dims.hidden = 4;
    hybrid_dims.d_inner = 8;
    hybrid_dims.ssm_heads = 4;
    hybrid_dims.ssm_groups = 1;
    hybrid_dims.d_state = 2;
    hybrid_dims.d_conv = 2;
    let mut hybrid_w = build_hybrid_weights(&hybrid_sched, hybrid_dims);
    // Replace layer-0 conv1d with full xBC channels (8 + 2*1*2 = 12), add `ssm_norm`, and test `pre_ff_layernorm`.
    let conv_xbc = hybrid_dims.d_inner + 2 * hybrid_dims.ssm_groups * hybrid_dims.d_state;
    hybrid_w.fill_pattern(
        "blk.0.ssm_conv1d.weight",
        &[hybrid_dims.d_conv, conv_xbc],
        0.08,
        0.01,
    );
    hybrid_w.insert_f32(
        "blk.0.ssm_conv1d.bias",
        &[conv_xbc],
        &vec![0.02_f32; conv_xbc],
    );
    hybrid_w.fill_ones("blk.0.ssm_norm.weight", hybrid_dims.d_inner);
    let ffn_n = hybrid_w.tensors.remove("blk.0.ffn_norm.weight").unwrap();
    hybrid_w.insert_raw("blk.0.pre_ff_layernorm.weight", ffn_n.0, &ffn_n.1, ffn_n.2);

    let mut hybrid_recipe =
        HybridSsmTransformerRecipe::from_schedule("granitehybrid", hybrid_sched);
    hybrid_recipe.hidden_dim = hybrid_dims.hidden;
    hybrid_recipe.ffn_dim = hybrid_dims.ffn_dim;
    hybrid_recipe.n_heads_q = 2;
    hybrid_recipe.n_heads_kv = 1;
    hybrid_recipe.head_dim = 2;
    hybrid_recipe.d_inner = hybrid_dims.d_inner;
    hybrid_recipe.d_conv = hybrid_dims.d_conv;
    hybrid_recipe.d_state = hybrid_dims.d_state;
    hybrid_recipe.ssm_heads = 0; // Verify automatic inference from `blk.0.ssm_a` (`len=4` != `n_heads_q=2`).
    hybrid_recipe.n_groups = hybrid_dims.ssm_groups;
    hybrid_recipe.vocab_size = hybrid_dims.vocab;

    let mut kv_batched = vec![0.0_f32; 2048];
    let mut logits_batched = vec![0.0_f32; hybrid_dims.vocab];
    {
        let mut ctx =
            ExecutionContext::new(&[1_u32, 4], 64, &mut logits_batched, &mut kv_batched).unwrap();
        hybrid_recipe.prefill_step(&mut ctx, &hybrid_w).unwrap();
        assert_eq!(ctx.position(), 2);
    }
    let mut kv_seq = vec![0.0_f32; 2048];
    let mut logits_seq = vec![0.0_f32; hybrid_dims.vocab];
    for (pos, &tok) in [1_u32, 4].iter().enumerate() {
        let prompt_tok = [tok];
        let mut ctx = ExecutionContext::new_prefill_chunk(
            &prompt_tok,
            64,
            pos,
            pos == 1,
            &mut logits_seq,
            &mut kv_seq,
        )
        .unwrap();
        hybrid_recipe.prefill_step(&mut ctx, &hybrid_w).unwrap();
    }
    assert_parity_slices(&logits_batched, &logits_seq);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "builds full 2-layer authoritative RWKV-7 Goose checkpoint and checks batched vs decode parity"
)]
fn stage1_rwkv7_authoritative_goose_lerp_fused_lora_vfirst_groupnorm_and_prefill_parity() {
    const HIDDEN: usize = 4;
    let hidden = HIDDEN;
    let ffn = 8_usize;
    let n_heads = 2_usize;
    let head_size = 2_usize;
    let vocab = 8_usize;
    let rank = 2_usize;

    let mut w = DeterministicWeights::new();
    w.fill_pattern("token_embd.weight", &[vocab, hidden], 0.15, 0.02);
    w.fill_ones("token_embd_norm.weight", hidden);
    w.insert_f32("token_embd_norm.bias", &[hidden], &[0.01; HIDDEN]);
    w.fill_ones("output_norm.weight", hidden);
    w.insert_f32("output_norm.bias", &[hidden], &[0.02; HIDDEN]);
    w.fill_pattern("output.weight", &[vocab, hidden], 0.1, 0.015);

    for layer in 0..2 {
        let sc = 0.02 * f32::from(u8::try_from(layer + 1).unwrap_or(1));
        w.fill_ones(&format!("blk.{layer}.attn_norm.weight"), hidden);
        w.insert_f32(
            &format!("blk.{layer}.attn_norm.bias"),
            &[hidden],
            &[0.01; HIDDEN],
        );
        w.fill_ones(&format!("blk.{layer}.attn_norm_2.weight"), hidden);
        w.insert_f32(
            &format!("blk.{layer}.attn_norm_2.bias"),
            &[hidden],
            &[-0.01; HIDDEN],
        );

        // 6 stacked lerp vectors `[w, k, v, r, g, a]`.
        w.fill_pattern(
            &format!("blk.{layer}.time_mix_lerp_fused.weight"),
            &[hidden, 1, 1, 6],
            0.2,
            0.03,
        );
        for name in ["time_mix_r", "time_mix_k", "time_mix_v", "time_mix_output"] {
            w.fill_pattern(
                &format!("blk.{layer}.{name}.weight"),
                &[hidden, hidden],
                0.05,
                sc,
            );
            w.insert_f32(
                &format!("blk.{layer}.{name}.bias"),
                &[hidden],
                &[0.01; HIDDEN],
            );
        }
        w.insert_f32(
            &format!("blk.{layer}.time_mix_w0"),
            &[hidden],
            &[-0.2; HIDDEN],
        );
        w.fill_pattern(
            &format!("blk.{layer}.time_mix_w1.weight"),
            &[rank, hidden],
            0.05,
            sc,
        );
        w.fill_pattern(
            &format!("blk.{layer}.time_mix_w2.weight"),
            &[hidden, rank],
            0.04,
            sc,
        );
        w.insert_f32(
            &format!("blk.{layer}.time_mix_a0"),
            &[hidden],
            &[0.1; HIDDEN],
        );
        w.fill_pattern(
            &format!("blk.{layer}.time_mix_a1.weight"),
            &[rank, hidden],
            0.03,
            sc,
        );
        w.fill_pattern(
            &format!("blk.{layer}.time_mix_a2.weight"),
            &[hidden, rank],
            0.04,
            sc,
        );
        if layer > 0 {
            w.insert_f32(
                &format!("blk.{layer}.time_mix_v0"),
                &[hidden],
                &[0.15; HIDDEN],
            );
            w.fill_pattern(
                &format!("blk.{layer}.time_mix_v1.weight"),
                &[rank, hidden],
                0.03,
                sc,
            );
            w.fill_pattern(
                &format!("blk.{layer}.time_mix_v2.weight"),
                &[hidden, rank],
                0.02,
                sc,
            );
        }
        w.fill_pattern(
            &format!("blk.{layer}.time_mix_g1.weight"),
            &[rank, hidden],
            0.04,
            sc,
        );
        w.fill_pattern(
            &format!("blk.{layer}.time_mix_g2.weight"),
            &[hidden, rank],
            0.05,
            sc,
        );
        w.insert_f32(
            &format!("blk.{layer}.time_mix_k_k"),
            &[hidden],
            &[0.5; HIDDEN],
        );
        w.insert_f32(
            &format!("blk.{layer}.time_mix_k_a"),
            &[hidden],
            &[0.25; HIDDEN],
        );
        w.insert_f32(
            &format!("blk.{layer}.time_mix_r_k"),
            &[head_size, n_heads],
            &[0.15; HIDDEN],
        );
        w.fill_ones(&format!("blk.{layer}.time_mix_ln.weight"), hidden);
        w.insert_f32(
            &format!("blk.{layer}.time_mix_ln.bias"),
            &[hidden],
            &[0.02; HIDDEN],
        );
        w.insert_f32(
            &format!("blk.{layer}.channel_mix_lerp_k"),
            &[hidden],
            &[0.4; HIDDEN],
        );
        w.fill_pattern(
            &format!("blk.{layer}.channel_mix_key.weight"),
            &[ffn, hidden],
            0.04,
            sc,
        );
        w.fill_pattern(
            &format!("blk.{layer}.channel_mix_value.weight"),
            &[hidden, ffn],
            0.03,
            sc,
        );
    }

    let mut recipe = Rwkv7Recipe::new();
    recipe.num_layers = 2;
    recipe.hidden_dim = hidden;
    recipe.ffn_dim = ffn;
    recipe.n_heads = n_heads;
    recipe.head_size = head_size;
    recipe.vocab_size = vocab;

    let slot_floats = 2 * hidden + n_heads * head_size * head_size;
    let arena_len = RECURRENT_HEADER_FLOATS + 2 * 2 * slot_floats;

    let mut kv_batched = vec![0.0_f32; arena_len];
    let mut logits_batched = vec![0.0_f32; vocab];
    {
        let mut ctx =
            ExecutionContext::new(&[1_u32, 3, 5], 64, &mut logits_batched, &mut kv_batched)
                .unwrap();
        recipe.prefill_step(&mut ctx, &w).unwrap();
        assert_eq!(ctx.position(), 3);
    }
    assert!(logits_batched.iter().all(|v| v.is_finite()));
    assert!(logits_batched.iter().any(|&v| v.abs() > 1e-6));

    // Sequential 1-token prefill steps (which cannot skip `v_first`) match batched 3-token prefill!
    let mut kv_seq = vec![0.0_f32; arena_len];
    let mut logits_seq = vec![0.0_f32; vocab];
    for (pos, &tok) in [1_u32, 3, 5].iter().enumerate() {
        let prompt_tok = [tok];
        let mut ctx = ExecutionContext::new_prefill_chunk(
            &prompt_tok,
            64,
            pos,
            pos == 2,
            &mut logits_seq,
            &mut kv_seq,
        )
        .unwrap();
        recipe.prefill_step(&mut ctx, &w).unwrap();
    }
    assert_parity_slices(&logits_batched, &logits_seq);

    // Next decode token advances from position 3 cleanly on both paths.
    let mut logits_dec_b = vec![0.0_f32; vocab];
    let mut logits_dec_s = vec![0.0_f32; vocab];
    {
        let mut ctx = ExecutionContext::new_prefill_chunk(
            &[2_u32],
            64,
            3,
            true,
            &mut logits_dec_b,
            &mut kv_batched,
        )
        .unwrap();
        ctx.prepare_decode(2).unwrap();
        recipe.decode_step(&mut ctx, &w).unwrap();
    }
    {
        let mut ctx = ExecutionContext::new_prefill_chunk(
            &[2_u32],
            64,
            3,
            true,
            &mut logits_dec_s,
            &mut kv_seq,
        )
        .unwrap();
        ctx.prepare_decode(2).unwrap();
        recipe.decode_step(&mut ctx, &w).unwrap();
    }
    assert_parity_slices(&logits_dec_b, &logits_dec_s);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Mamba-1 GGUF/HF A_log parity, sequential/batched parity, and Mamba-2 xBC/ssm_norm"
)]
fn stage1_mamba1_and_mamba2_alog_sign_and_xbc_ssm_norm_parity() {
    const D_INNER: usize = 6;
    let hidden = 4_usize;
    let d_inner = D_INNER;
    let d_conv = 3_usize;
    let d_state = 2_usize;
    let dt_rank = 2_usize;
    let vocab = 8_usize;

    let mut m1_gguf = DeterministicWeights::new();
    m1_gguf.fill_pattern("token_embd.weight", &[vocab, hidden], 0.2, 0.03);
    m1_gguf.fill_ones("output_norm.weight", hidden);
    m1_gguf.fill_pattern("output.weight", &[vocab, hidden], 0.1, 0.02);
    m1_gguf.fill_ones("blk.0.attn_norm.weight", hidden);
    m1_gguf.fill_pattern("blk.0.ssm_in.weight", &[2 * d_inner, hidden], 0.05, 0.01);
    m1_gguf.fill_pattern("blk.0.ssm_conv1d.weight", &[d_conv, d_inner], 0.1, 0.02);
    m1_gguf.insert_f32("blk.0.ssm_conv1d.bias", &[d_inner], &[0.02; D_INNER]);
    m1_gguf.fill_pattern(
        "blk.0.ssm_x.weight",
        &[dt_rank + 2 * d_state, d_inner],
        0.06,
        0.01,
    );
    m1_gguf.fill_pattern("blk.0.ssm_dt.weight", &[d_inner, dt_rank], 0.07, 0.01);
    m1_gguf.insert_f32("blk.0.ssm_dt.bias", &[d_inner], &[0.1; D_INNER]);
    // GGUF stores negative `-exp(A_log)` directly; HF SafeTensors stores positive `A_log`.
    let a_log = 0.5_f32;
    let a_neg = -a_log.exp();
    m1_gguf.insert_f32(
        "blk.0.ssm_a",
        &[d_inner, d_state],
        &vec![a_neg; d_inner * d_state],
    );
    m1_gguf.insert_f32("blk.0.ssm_d", &[d_inner], &[0.75; D_INNER]);
    m1_gguf.fill_pattern("blk.0.ssm_out.weight", &[hidden, d_inner], 0.04, 0.02);

    let mut m1_hf = DeterministicWeights::new();
    for (name, (q, shape, bytes)) in &m1_gguf.tensors {
        let mapped = match name.as_str() {
            "token_embd.weight" => "backbone.embeddings.weight".to_owned(),
            "output_norm.weight" => "backbone.norm_f.weight".to_owned(),
            "output.weight" => "lm_head.weight".to_owned(),
            "blk.0.ssm_a" => {
                m1_hf.insert_f32(
                    "backbone.layers.0.mixer.A_log",
                    shape,
                    &vec![a_log; d_inner * d_state],
                );
                continue;
            }
            other => other
                .replace("blk.0.", "backbone.layers.0.")
                .replace(".attn_norm.weight", ".norm.weight")
                .replace(".ssm_in.weight", ".mixer.in_proj.weight")
                .replace(".ssm_conv1d.", ".mixer.conv1d.")
                .replace(".ssm_x.weight", ".mixer.x_proj.weight")
                .replace(".ssm_dt.", ".mixer.dt_proj.")
                .replace(".ssm_d", ".mixer.D")
                .replace(".ssm_out.weight", ".mixer.out_proj.weight"),
        };
        m1_hf.insert_raw(&mapped, *q, shape, bytes.clone());
    }
    let st_bytes = m1_hf.to_safetensors_bytes(&[("general.architecture", "mamba")]);
    let st = SafeTensorsFile::from_bytes(&st_bytes).expect("parse Mamba-1 safetensors");

    let mut m1 = Mamba2Recipe::new_mamba();
    m1.num_layers = 1;
    m1.hidden_dim = hidden;
    m1.d_inner = d_inner;
    m1.d_conv = d_conv;
    m1.d_state = d_state;
    m1.vocab_size = vocab;

    let slot_floats = d_inner * (d_conv - 1) + d_inner * d_state;
    let mut kv_g = vec![0.0_f32; RECURRENT_HEADER_FLOATS + 2 * slot_floats];
    let mut logits_g = vec![0.0_f32; vocab];
    {
        let mut ctx = ExecutionContext::new(&[1_u32, 3, 6], 64, &mut logits_g, &mut kv_g).unwrap();
        m1.prefill_step(&mut ctx, &m1_gguf).unwrap();
    }
    let mut kv_st = vec![0.0_f32; RECURRENT_HEADER_FLOATS + 2 * slot_floats];
    let mut logits_st = vec![0.0_f32; vocab];
    {
        let mut ctx =
            ExecutionContext::new(&[1_u32, 3, 6], 64, &mut logits_st, &mut kv_st).unwrap();
        m1.prefill_step(&mut ctx, &st).unwrap();
    }
    assert_parity_slices(&logits_g, &logits_st);
    assert_parity_slices(&kv_g, &kv_st);

    // Mamba-1 sequential prefill vs batched prefill parity.
    let mut kv_seq = vec![0.0_f32; RECURRENT_HEADER_FLOATS + 2 * slot_floats];
    let mut logits_seq = vec![0.0_f32; vocab];
    for (pos, &tok) in [1_u32, 3, 6].iter().enumerate() {
        let prompt_tok = [tok];
        let mut ctx = ExecutionContext::new_prefill_chunk(
            &prompt_tok,
            64,
            pos,
            pos == 2,
            &mut logits_seq,
            &mut kv_seq,
        )
        .unwrap();
        m1.prefill_step(&mut ctx, &m1_gguf).unwrap();
    }
    assert_parity_slices(&logits_g, &logits_seq);

    // Mamba-2 `xBC` + `ssm_norm` + `A_log` sign check.
    let m2_dims = Mamba2TestDims {
        num_layers: 1,
        hidden: 4,
        d_inner: 8,
        d_conv: 3,
        d_state: 2,
        n_heads: 2,
        n_groups: 1,
        vocab: 8,
    };
    let mut m2_w = build_mamba2_weights(m2_dims);
    let xbc = m2_dims.d_inner + 2 * m2_dims.n_groups * m2_dims.d_state;
    m2_w.fill_pattern(
        "blk.0.ssm_conv1d.weight",
        &[m2_dims.d_conv, xbc],
        0.08,
        0.01,
    );
    m2_w.insert_f32("blk.0.ssm_conv1d.bias", &[xbc], &vec![0.02_f32; xbc]);
    m2_w.fill_ones("blk.0.ssm_norm.weight", m2_dims.d_inner);
    m2_w.insert_f32("blk.0.ssm_a", &[m2_dims.n_heads], &[-a_log.exp(); 2]);

    let mut m2 = Mamba2Recipe::new();
    m2.num_layers = 1;
    m2.hidden_dim = m2_dims.hidden;
    m2.d_inner = m2_dims.d_inner;
    m2.d_conv = m2_dims.d_conv;
    m2.d_state = m2_dims.d_state;
    m2.n_heads = m2_dims.n_heads;
    m2.n_groups = m2_dims.n_groups;
    m2.vocab_size = m2_dims.vocab;

    let mut kv_m2 = vec![0.0_f32; RECURRENT_HEADER_FLOATS + 2 * 64];
    let mut logits_m2 = vec![0.0_f32; m2_dims.vocab];
    {
        let mut ctx = ExecutionContext::new(&[0_u32, 2], 64, &mut logits_m2, &mut kv_m2).unwrap();
        m2.prefill_step(&mut ctx, &m2_w).unwrap();
    }
    assert!(logits_m2.iter().all(|v| v.is_finite()));
}

#[test]
fn stage2_arc_cache_hits_and_prequantized_q8_gemv_gemm_parity() {
    use crate::cache::model_cache_for;
    use crate::weights::{PrequantizedInput, matmul_linear_batch_strict};
    use std::sync::Arc;

    let dims = HybridTestDims::compact(None);
    let sched = vec![HybridLayerKind::GqaAttention { kv_layer_slot: 0 }];
    let weights = build_hybrid_weights(&sched, dims);
    let c1 = model_cache_for(&weights).expect("cache resolves");
    let c2 = model_cache_for(&weights).expect("cache hits on repeated acquisition");
    assert!(Arc::ptr_eq(&c1, &c2));

    // Verify Q8_0 pre-quantized GEMV and batched `matmul_linear_batch_strict` match `matvec_any`.
    let cols = 64_usize;
    let rows = 8_usize;
    let q8_row_bytes = 34_usize;
    let blocks_per_row = cols / 32;
    let mut q8_bytes = vec![0_u8; rows * blocks_per_row * q8_row_bytes];
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let off = (r * blocks_per_row + b) * q8_row_bytes;
            // scale f16 = 0.25 (`0x3400`), alternating signed i8 payload.
            q8_bytes[off..off + 2].copy_from_slice(&0x3400_u16.to_le_bytes());
            for j in 0..32 {
                #[expect(clippy::cast_possible_truncation)]
                let val = (((r + j) % 7) as i8) - 3;
                q8_bytes[off + 2 + j] = val.to_ne_bytes()[0];
            }
        }
    }
    let mut w = DeterministicWeights::new();
    w.insert_raw(
        "blk.0.test.weight",
        QuantType::Q8_0,
        &[rows, cols],
        q8_bytes,
    );
    let view = w.tensor("blk.0.test.weight").unwrap();

    let inp0: Vec<f32> = (0..cols)
        .map(|i| f32::from(u8::try_from((i % 11) + 1).unwrap_or(1)) * 0.1)
        .collect();
    let inp1: Vec<f32> = (0..cols)
        .map(|i| f32::from(u8::try_from((i % 9) + 2).unwrap_or(2)) * -0.05)
        .collect();

    let mut ref0 = vec![0.0_f32; rows];
    let mut ref1 = vec![0.0_f32; rows];
    matvec_any(&mut ref0, &view, &inp0).unwrap();
    matvec_any(&mut ref1, &view, &inp1).unwrap();

    let mut pq_out = vec![0.0_f32; rows];
    let mut prequant = PrequantizedInput::default();
    prequant.matvec(&mut pq_out, &view, &inp0).unwrap();
    for (a, b) in ref0.iter().zip(pq_out.iter()) {
        assert!((a - b).abs() < 1e-2, "prequant Q8_0 mismatch: {a} vs {b}");
    }

    let mut batch_in = Vec::with_capacity(2 * cols);
    batch_in.extend_from_slice(&inp0);
    batch_in.extend_from_slice(&inp1);
    let mut batch_out = vec![0.0_f32; 2 * rows];
    matmul_linear_batch_strict(
        &w,
        &["blk.0.test.weight"],
        &batch_in,
        2,
        cols,
        rows,
        &mut batch_out,
    )
    .unwrap();
    for (a, b) in ref0.iter().chain(ref1.iter()).zip(batch_out.iter()) {
        assert!(
            (a - b).abs() < 1e-2,
            "batched GEMM Q8_0 mismatch: {a} vs {b}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "builds canonical GGUF RWKV-7 checkpoint with full word tensor names and checks GgufFile parse + parity"
)]
fn bug35_rwkv7_canonical_gguf_time_mix_receptance_key_value_aliases() {
    const HIDDEN: usize = 4;
    let ffn = 8_usize;
    let n_heads = 2_usize;
    let head_size = 2_usize;
    let vocab = 8_usize;
    let rank = 2_usize;

    let mut w = DeterministicWeights::new();
    w.fill_pattern("token_embd.weight", &[vocab, HIDDEN], 0.15, 0.02);
    w.fill_ones("token_embd_norm.weight", HIDDEN);
    w.insert_f32("token_embd_norm.bias", &[HIDDEN], &[0.01; HIDDEN]);
    w.fill_ones("output_norm.weight", HIDDEN);
    w.insert_f32("output_norm.bias", &[HIDDEN], &[0.02; HIDDEN]);
    w.fill_pattern("output.weight", &[vocab, HIDDEN], 0.1, 0.015);

    for layer in 0..2 {
        let sc = 0.02 * f32::from(u8::try_from(layer + 1).unwrap_or(1));
        w.fill_ones(&format!("blk.{layer}.attn_norm.weight"), HIDDEN);
        w.insert_f32(
            &format!("blk.{layer}.attn_norm.bias"),
            &[HIDDEN],
            &[0.01; HIDDEN],
        );
        w.fill_ones(&format!("blk.{layer}.attn_norm_2.weight"), HIDDEN);
        w.insert_f32(
            &format!("blk.{layer}.attn_norm_2.bias"),
            &[HIDDEN],
            &[-0.01; HIDDEN],
        );
        w.fill_pattern(
            &format!("blk.{layer}.time_mix_lerp_fused.weight"),
            &[HIDDEN, 1, 1, 6],
            0.2,
            0.03,
        );
        for name in [
            "time_mix_receptance",
            "time_mix_key",
            "time_mix_value",
            "time_mix_output",
        ] {
            w.fill_pattern(
                &format!("blk.{layer}.{name}.weight"),
                &[HIDDEN, HIDDEN],
                0.05,
                sc,
            );
        }
        w.insert_f32(
            &format!("blk.{layer}.time_mix_w0.weight"),
            &[HIDDEN],
            &[-0.2; HIDDEN],
        );
        w.fill_pattern(
            &format!("blk.{layer}.time_mix_w1.weight"),
            &[HIDDEN, rank],
            0.05,
            sc,
        );
        w.fill_pattern(
            &format!("blk.{layer}.time_mix_w2.weight"),
            &[rank, HIDDEN],
            0.04,
            sc,
        );
        w.insert_f32(
            &format!("blk.{layer}.time_mix_a0.weight"),
            &[HIDDEN],
            &[0.1; HIDDEN],
        );
        w.fill_pattern(
            &format!("blk.{layer}.time_mix_a1.weight"),
            &[HIDDEN, rank],
            0.03,
            sc,
        );
        w.fill_pattern(
            &format!("blk.{layer}.time_mix_a2.weight"),
            &[rank, HIDDEN],
            0.04,
            sc,
        );
        w.insert_f32(
            &format!("blk.{layer}.time_mix_v0.weight"),
            &[HIDDEN],
            &[0.15; HIDDEN],
        );
        w.fill_pattern(
            &format!("blk.{layer}.time_mix_v1.weight"),
            &[HIDDEN, rank],
            0.03,
            sc,
        );
        w.fill_pattern(
            &format!("blk.{layer}.time_mix_v2.weight"),
            &[rank, HIDDEN],
            0.02,
            sc,
        );
        w.fill_pattern(
            &format!("blk.{layer}.time_mix_g1.weight"),
            &[HIDDEN, rank],
            0.04,
            sc,
        );
        w.fill_pattern(
            &format!("blk.{layer}.time_mix_g2.weight"),
            &[rank, HIDDEN],
            0.05,
            sc,
        );
        w.insert_f32(
            &format!("blk.{layer}.time_mix_k_k.weight"),
            &[HIDDEN],
            &[0.5; HIDDEN],
        );
        w.insert_f32(
            &format!("blk.{layer}.time_mix_k_a.weight"),
            &[HIDDEN],
            &[0.25; HIDDEN],
        );
        w.insert_f32(
            &format!("blk.{layer}.time_mix_r_k.weight"),
            &[head_size, n_heads],
            &[0.15; HIDDEN],
        );
        w.fill_ones(&format!("blk.{layer}.time_mix_ln.weight"), HIDDEN);
        w.insert_f32(
            &format!("blk.{layer}.time_mix_ln.bias"),
            &[HIDDEN],
            &[0.02; HIDDEN],
        );
        w.insert_f32(
            &format!("blk.{layer}.channel_mix_lerp_k.weight"),
            &[HIDDEN],
            &[0.4; HIDDEN],
        );
        w.fill_pattern(
            &format!("blk.{layer}.channel_mix_key.weight"),
            &[HIDDEN, ffn],
            0.04,
            sc,
        );
        w.fill_pattern(
            &format!("blk.{layer}.channel_mix_value.weight"),
            &[ffn, HIDDEN],
            0.03,
            sc,
        );
    }

    let gguf_bytes = w.to_populated_gguf_bytes("rwkv7", &[]);
    let gguf = GgufFile::parse(&gguf_bytes).expect("parse canonical rwkv7 gguf");

    let mut recipe = Rwkv7Recipe::new();
    recipe.num_layers = 2;
    recipe.hidden_dim = HIDDEN;
    recipe.ffn_dim = ffn;
    recipe.n_heads = n_heads;
    recipe.head_size = head_size;
    recipe.vocab_size = vocab;

    let slot_floats = 2 * HIDDEN + n_heads * head_size * head_size;
    let arena_len = RECURRENT_HEADER_FLOATS + 2 * 2 * slot_floats;

    let mut kv_batched = vec![0.0_f32; arena_len];
    let mut logits_batched = vec![0.0_f32; vocab];
    {
        let mut ctx =
            ExecutionContext::new(&[1_u32, 3, 5], 64, &mut logits_batched, &mut kv_batched)
                .unwrap();
        recipe.prefill_step(&mut ctx, &gguf).unwrap();
        assert_eq!(ctx.position(), 3);
    }
    assert!(logits_batched.iter().all(|v| v.is_finite()));
    assert!(logits_batched.iter().any(|&v| v.abs() > 1e-6));

    let mut kv_seq = vec![0.0_f32; arena_len];
    let mut logits_seq = vec![0.0_f32; vocab];
    for (pos, &tok) in [1_u32, 3, 5].iter().enumerate() {
        let prompt_tok = [tok];
        let mut ctx = ExecutionContext::new_prefill_chunk(
            &prompt_tok,
            64,
            pos,
            pos == 2,
            &mut logits_seq,
            &mut kv_seq,
        )
        .unwrap();
        recipe.prefill_step(&mut ctx, &gguf).unwrap();
    }
    assert_parity_slices(&logits_batched, &logits_seq);

    let mut logits_dec = vec![0.0_f32; vocab];
    {
        let mut ctx = ExecutionContext::new_prefill_chunk(
            &[2_u32],
            64,
            3,
            true,
            &mut logits_dec,
            &mut kv_seq,
        )
        .unwrap();
        ctx.prepare_decode(2).unwrap();
        recipe.decode_step(&mut ctx, &gguf).unwrap();
    }
    assert!(logits_dec.iter().all(|v| v.is_finite()));
}

#[test]
fn m11_lfm2_prefers_ffn_gate_shape_over_raw_feed_forward_length() {
    // Regression for lfm2.5-thinking where `lfm2.feed_forward_length` is 12288 while
    // `blk.0.ffn_gate.weight` has GGUF shape `[2048, 8192]`.
    let (emb, ffn, raw_ffn) = if cfg!(miri) {
        (256_usize, 384_usize, 512_u32)
    } else {
        (2048_usize, 8192_usize, 12288_u32)
    };
    let kvs_2048 = [
        ("lfm2.block_count", GgufValue::Uint32(1)),
        (
            "lfm2.embedding_length",
            GgufValue::Uint32(u32::try_from(emb).unwrap()),
        ),
        ("lfm2.feed_forward_length", GgufValue::Uint32(raw_ffn)),
        ("lfm2.attention.head_count", GgufValue::Uint32(32)),
        ("lfm2.attention.head_count_kv", GgufValue::Uint32(8)),
        ("lfm2.context_length", GgufValue::Uint32(64)),
    ];
    let gate_shape = [emb, ffn];
    let specs_2048 = [("blk.0.ffn_gate.weight", QuantType::IQ2_XXS, &gate_shape[..])];
    let bytes_2048 = create_synthetic_gguf_v3_with_kvs("lfm2", 64, &kvs_2048, &specs_2048);
    let gguf_2048 = GgufFile::parse(&bytes_2048).expect("parse lfm2.5-thinking metadata gguf");
    assert_eq!(Lfm2Recipe::from_metadata(gguf_2048.metadata()).ffn_dim, ffn);
    assert_eq!(
        Lfm2Recipe::from_gguf(&gguf_2048)
            .expect("from_gguf")
            .ffn_dim,
        ffn
    );

    // Compact forward verification (hidden=4, ffn_dim=8 vs stale metadata 12288).
    let schedule = vec![
        HybridLayerKind::Lfm2ShortConv {
            recurrent_layer_slot: 0,
        },
        HybridLayerKind::GqaAttention { kv_layer_slot: 0 },
    ];
    let dims = HybridTestDims::compact(None);
    let weights = build_hybrid_weights(&schedule, dims);
    let gguf_bytes = weights.to_populated_gguf_bytes(
        "lfm2",
        &[
            ("lfm2.block_count", GgufValue::Uint32(2)),
            (
                "lfm2.embedding_length",
                GgufValue::Uint32(u32::try_from(dims.hidden).unwrap()),
            ),
            ("lfm2.feed_forward_length", GgufValue::Uint32(12288)),
            ("lfm2.attention.head_count", GgufValue::Uint32(2)),
            (
                "lfm2.attention.head_count_kv",
                GgufValue::Array(GgufArray::Uint32(vec![0, 1])),
            ),
            ("lfm2.shortconv.l_cache", GgufValue::Uint32(3)),
            ("lfm2.context_length", GgufValue::Uint32(64)),
        ],
    );
    let gguf = GgufFile::parse(&gguf_bytes).expect("parse compact lfm2 gguf");
    let recipe = Lfm2Recipe::from_gguf(&gguf).expect("hydrate lfm2 recipe");
    assert_eq!(recipe.ffn_dim, dims.ffn_dim);
    let mut kv = vec![0.0_f32; 512];
    let mut logits = vec![0.0_f32; dims.vocab];
    let mut ctx = ExecutionContext::new(&[1_u32, 2], 64, &mut logits, &mut kv).unwrap();
    recipe.prefill_step(&mut ctx, &gguf).unwrap();
    ctx.prepare_decode(3).unwrap();
    recipe.decode_step(&mut ctx, &gguf).unwrap();
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests LFM3 routing, ShortConv, Q/K norm, SWA, sigmoid attn_gate, sandwich post-norms, and MoE parity"
)]
fn m11_lfm3_routing_gated_swa_sandwich_norms_and_moe_forward_parity() {
    let hidden = 8_usize;
    let ffn_dim = 12_usize;
    let n_heads_q = 4_usize;
    let n_heads_kv = 2_usize;
    let head_dim = 2_usize;
    let q_dim = n_heads_q * head_dim;
    let kv_dim = n_heads_kv * head_dim;
    let l_cache = 3_usize;
    let vocab = 8_usize;
    let n_experts = 4_usize;
    let top_k = 2_usize;
    let exp_ffn = 6_usize;

    let mut w = DeterministicWeights::new();
    w.fill_pattern("token_embd.weight", &[hidden, vocab], 0.15, 0.02);
    w.fill_ones("output_norm.weight", hidden);
    w.fill_pattern("output.weight", &[hidden, vocab], 0.1, 0.015);

    // Layer 0: ShortConv + post_attention_norm + post_ffw_norm + dense SwiGLU
    w.fill_ones("blk.0.attn_norm.weight", hidden);
    w.fill_pattern(
        "blk.0.shortconv.in_proj.weight",
        &[hidden, 3 * hidden],
        0.04,
        0.01,
    );
    w.fill_pattern(
        "blk.0.shortconv.conv.weight",
        &[l_cache, hidden],
        0.12,
        0.01,
    );
    w.fill_pattern(
        "blk.0.shortconv.out_proj.weight",
        &[hidden, hidden],
        0.05,
        0.01,
    );
    w.fill_ones("blk.0.post_attention_norm.weight", hidden);
    w.fill_ones("blk.0.ffn_norm.weight", hidden);
    w.fill_pattern("blk.0.ffn_gate.weight", &[hidden, ffn_dim], 0.03, 0.01);
    w.fill_pattern("blk.0.ffn_up.weight", &[hidden, ffn_dim], 0.04, 0.01);
    w.fill_pattern("blk.0.ffn_down.weight", &[ffn_dim, hidden], 0.05, 0.01);
    w.fill_ones("blk.0.post_ffw_norm.weight", hidden);

    // Layer 1: SWA GQA + Q/K norm + per-head sigmoid attn_gate + post norms + MoE (exp_probs_b)
    w.fill_ones("blk.1.attn_norm.weight", hidden);
    w.fill_pattern("blk.1.attn_q.weight", &[hidden, q_dim], 0.05, 0.01);
    w.fill_pattern("blk.1.attn_k.weight", &[hidden, kv_dim], 0.04, 0.01);
    w.fill_pattern("blk.1.attn_v.weight", &[hidden, kv_dim], 0.03, 0.01);
    w.fill_ones("blk.1.attn_q_norm.weight", head_dim);
    w.fill_ones("blk.1.attn_k_norm.weight", head_dim);
    w.fill_pattern("blk.1.attn_gate.weight", &[hidden, n_heads_q], 0.06, 0.02);
    w.fill_pattern("blk.1.attn_output.weight", &[q_dim, hidden], 0.05, 0.01);
    w.fill_ones("blk.1.post_attention_norm.weight", hidden);
    w.fill_ones("blk.1.ffn_norm.weight", hidden);
    w.fill_pattern(
        "blk.1.ffn_gate_inp.weight",
        &[hidden, n_experts],
        0.08,
        0.02,
    );
    w.insert_f32(
        "blk.1.exp_probs_b.bias",
        &[n_experts],
        &[0.1, -0.1, 0.05, -0.05],
    );
    w.fill_pattern(
        "blk.1.ffn_gate_exps.weight",
        &[hidden, exp_ffn, n_experts],
        0.03,
        0.01,
    );
    w.fill_pattern(
        "blk.1.ffn_up_exps.weight",
        &[hidden, exp_ffn, n_experts],
        0.04,
        0.01,
    );
    w.fill_pattern(
        "blk.1.ffn_down_exps.weight",
        &[exp_ffn, hidden, n_experts],
        0.05,
        0.01,
    );
    w.fill_ones("blk.1.post_ffw_norm.weight", hidden);

    // Layer 2: Full GQA + rope_freqs + Q/K norm + attn_gate + dense SwiGLU
    w.fill_ones("blk.2.attn_norm.weight", hidden);
    w.fill_pattern("blk.2.attn_q.weight", &[hidden, q_dim], 0.04, 0.01);
    w.fill_pattern("blk.2.attn_k.weight", &[hidden, kv_dim], 0.05, 0.01);
    w.fill_pattern("blk.2.attn_v.weight", &[hidden, kv_dim], 0.03, 0.01);
    w.fill_ones("blk.2.attn_q_norm.weight", head_dim);
    w.fill_ones("blk.2.attn_k_norm.weight", head_dim);
    w.fill_pattern("blk.2.attn_gate.weight", &[hidden, n_heads_q], 0.05, 0.015);
    w.fill_pattern("blk.2.attn_output.weight", &[q_dim, hidden], 0.04, 0.01);
    w.fill_ones("blk.2.rope_freqs.weight", head_dim / 2);
    w.fill_ones("blk.2.post_attention_norm.weight", hidden);
    w.fill_ones("blk.2.ffn_norm.weight", hidden);
    w.fill_pattern("blk.2.ffn_gate.weight", &[hidden, ffn_dim], 0.04, 0.01);
    w.fill_pattern("blk.2.ffn_up.weight", &[hidden, ffn_dim], 0.03, 0.01);
    w.fill_pattern("blk.2.ffn_down.weight", &[ffn_dim, hidden], 0.05, 0.01);
    w.fill_ones("blk.2.post_ffw_norm.weight", hidden);

    let gguf_bytes = w.to_populated_gguf_bytes(
        "lfm3",
        &[
            ("lfm3.block_count", GgufValue::Uint32(3)),
            (
                "lfm3.embedding_length",
                GgufValue::Uint32(u32::try_from(hidden).unwrap()),
            ),
            ("lfm3.feed_forward_length", GgufValue::Uint32(9999)),
            (
                "lfm3.attention.head_count",
                GgufValue::Uint32(u32::try_from(n_heads_q).unwrap()),
            ),
            (
                "lfm3.attention.head_count_kv",
                GgufValue::Array(GgufArray::Uint32(vec![0, 2, 2])),
            ),
            (
                "lfm3.attention.key_length",
                GgufValue::Uint32(u32::try_from(head_dim).unwrap()),
            ),
            (
                "lfm3.attention.sliding_window_pattern",
                GgufValue::Array(GgufArray::Bool(vec![false, true, false])),
            ),
            ("lfm3.attention.sliding_window", GgufValue::Uint32(2)),
            ("lfm3.rope.freq_base", GgufValue::Float32(1_000_000.0)),
            ("lfm3.rope.freq_base_swa", GgufValue::Float32(10_000.0)),
            (
                "lfm3.shortconv.l_cache",
                GgufValue::Uint32(u32::try_from(l_cache).unwrap()),
            ),
            (
                "lfm3.expert_count",
                GgufValue::Uint32(u32::try_from(n_experts).unwrap()),
            ),
            (
                "lfm3.expert_used_count",
                GgufValue::Uint32(u32::try_from(top_k).unwrap()),
            ),
            (
                "lfm3.expert_feed_forward_length",
                GgufValue::Uint32(u32::try_from(exp_ffn).unwrap()),
            ),
            ("lfm3.leading_dense_block_count", GgufValue::Uint32(1)),
            ("lfm3.context_length", GgufValue::Uint32(64)),
        ],
    );
    let gguf = GgufFile::parse(&gguf_bytes).expect("parse lfm3 gguf");
    let recipe = Lfm3Recipe::from_gguf(&gguf).expect("hydrate lfm3 recipe");
    assert_eq!(recipe.architecture_id(), "lfm3");
    assert_eq!(recipe.base.ffn_dim, ffn_dim);
    assert_eq!(recipe.sliding_window, 2);
    assert_eq!(recipe.rope_theta_swa, Some(10_000.0));
    assert_eq!(recipe.swa_layers, vec![false, true, false]);
    assert_eq!(
        recipe.base.layer_schedule,
        vec![
            HybridLayerKind::Lfm2ShortConv {
                recurrent_layer_slot: 0
            },
            HybridLayerKind::GqaAttention { kv_layer_slot: 0 },
            HybridLayerKind::GqaAttention { kv_layer_slot: 1 },
        ]
    );

    // Metadata-only `head_count_kv[i] == 0` routing without tensors.
    let meta_only_bytes = create_synthetic_gguf_v3_with_kvs(
        "lfm3",
        64,
        &[
            ("lfm3.block_count", GgufValue::Uint32(3)),
            ("lfm3.embedding_length", GgufValue::Uint32(8)),
            ("lfm3.attention.head_count", GgufValue::Uint32(4)),
            (
                "lfm3.attention.head_count_kv",
                GgufValue::Array(GgufArray::Uint32(vec![0, 2, 0])),
            ),
        ],
        &[],
    );
    let meta_only = GgufFile::parse(&meta_only_bytes).unwrap();
    let meta_recipe = Lfm3Recipe::from_metadata(meta_only.metadata());
    assert_eq!(
        meta_recipe.base.layer_schedule,
        vec![
            HybridLayerKind::Lfm2ShortConv {
                recurrent_layer_slot: 0
            },
            HybridLayerKind::GqaAttention { kv_layer_slot: 0 },
            HybridLayerKind::Lfm2ShortConv {
                recurrent_layer_slot: 1
            },
        ]
    );

    // Batched 4-token prefill vs sequential 1-token prefill parity (exercises SWA window=2).
    let mut kv_batched = vec![0.0_f32; 2048];
    let mut logits_batched = vec![0.0_f32; vocab];
    {
        let mut ctx =
            ExecutionContext::new(&[1_u32, 3, 5, 2], 64, &mut logits_batched, &mut kv_batched)
                .unwrap();
        recipe.prefill_step(&mut ctx, &gguf).unwrap();
        assert_eq!(ctx.position(), 4);
    }
    assert!(logits_batched.iter().all(|v| v.is_finite()));

    let mut kv_seq = vec![0.0_f32; 2048];
    let mut logits_seq = vec![0.0_f32; vocab];
    for (pos, &tok) in [1_u32, 3, 5, 2].iter().enumerate() {
        let tok_slice = [tok];
        let mut ctx = ExecutionContext::new_prefill_chunk(
            &tok_slice,
            64,
            pos,
            pos == 3,
            &mut logits_seq,
            &mut kv_seq,
        )
        .unwrap();
        recipe.prefill_step(&mut ctx, &gguf).unwrap();
    }
    assert_parity_slices(&logits_batched, &logits_seq);

    let mut logits_dec = vec![0.0_f32; vocab];
    let mut ctx_dec =
        ExecutionContext::new_prefill_chunk(&[4_u32], 64, 4, true, &mut logits_dec, &mut kv_seq)
            .unwrap();
    ctx_dec.prepare_decode(4).unwrap();
    recipe.decode_step(&mut ctx_dec, &gguf).unwrap();
    assert!(logits_dec.iter().all(|v| v.is_finite()));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests Nemotron-H heterogeneous Mamba2+NoPE GQA+ReLU^2/SwiGLU MLP and Nemotron-H MoE forward parity"
)]
fn m11_nemotron_h_and_nemotron_3_5_lightning_moe_routing_and_forward() {
    let hidden = 8_usize;
    let d_inner = 8_usize;
    let d_conv = 2_usize;
    let d_state = 2_usize;
    let ssm_heads = 2_usize;
    let n_groups = 1_usize;
    let n_heads_q = 4_usize;
    let n_heads_kv = 2_usize;
    let head_dim = 2_usize;
    let q_dim = n_heads_q * head_dim;
    let kv_dim = n_heads_kv * head_dim;
    let ffn_dim = 12_usize;
    let vocab = 8_usize;

    // 1) Dense Nemotron-H: [Mamba-2, NoPE GQA, ReLU^2 MLP, SwiGLU MLP]
    let mut w_dense = DeterministicWeights::new();
    w_dense.fill_pattern("token_embd.weight", &[hidden, vocab], 0.15, 0.02);
    w_dense.fill_ones("output_norm.weight", hidden);
    w_dense.fill_pattern("output.weight", &[hidden, vocab], 0.1, 0.015);

    // Layer 0: Mamba-2
    let proj_dim = 2 * d_inner + 2 * n_groups * d_state + ssm_heads;
    let xbc_ch = d_inner + 2 * n_groups * d_state;
    w_dense.fill_ones("blk.0.attn_norm.weight", hidden);
    w_dense.fill_pattern("blk.0.ssm_in.weight", &[hidden, proj_dim], 0.04, 0.01);
    w_dense.fill_pattern("blk.0.ssm_conv1d.weight", &[d_conv, xbc_ch], 0.1, 0.01);
    w_dense.insert_f32("blk.0.ssm_dt.bias", &[ssm_heads], &vec![0.1; ssm_heads]);
    w_dense.insert_f32("blk.0.ssm_a", &[ssm_heads], &vec![-0.4; ssm_heads]);
    w_dense.insert_f32("blk.0.ssm_d", &[ssm_heads], &vec![0.75; ssm_heads]);
    w_dense.fill_ones("blk.0.ssm_norm.weight", d_inner);
    w_dense.fill_pattern("blk.0.ssm_out.weight", &[d_inner, hidden], 0.05, 0.01);

    // Layer 1: NoPE GQA with Q/K/V/O biases
    w_dense.fill_ones("blk.1.attn_norm.weight", hidden);
    w_dense.fill_pattern("blk.1.attn_q.weight", &[hidden, q_dim], 0.05, 0.01);
    w_dense.fill_pattern("blk.1.attn_k.weight", &[hidden, kv_dim], 0.04, 0.01);
    w_dense.fill_pattern("blk.1.attn_v.weight", &[hidden, kv_dim], 0.03, 0.01);
    w_dense.fill_pattern("blk.1.attn_output.weight", &[q_dim, hidden], 0.05, 0.01);
    w_dense.insert_f32("blk.1.attn_output.bias", &[hidden], &vec![0.01; hidden]);

    // Layer 2: Dense ReLU^2 MLP (no ffn_gate)
    w_dense.fill_ones("blk.2.attn_norm.weight", hidden);
    w_dense.fill_pattern("blk.2.ffn_up.weight", &[hidden, ffn_dim], 0.04, 0.01);
    w_dense.insert_f32("blk.2.ffn_up.bias", &[ffn_dim], &vec![0.02; ffn_dim]);
    w_dense.fill_pattern("blk.2.ffn_down.weight", &[ffn_dim, hidden], 0.03, 0.01);
    w_dense.insert_f32("blk.2.ffn_down.bias", &[hidden], &vec![-0.01; hidden]);

    // Layer 3: Dense SwiGLU MLP (has ffn_gate)
    w_dense.fill_ones("blk.3.attn_norm.weight", hidden);
    w_dense.fill_pattern("blk.3.ffn_gate.weight", &[hidden, ffn_dim], 0.03, 0.01);
    w_dense.fill_pattern("blk.3.ffn_up.weight", &[hidden, ffn_dim], 0.04, 0.01);
    w_dense.fill_pattern("blk.3.ffn_down.weight", &[ffn_dim, hidden], 0.05, 0.01);

    let dense_bytes = w_dense.to_populated_gguf_bytes(
        "nemotron_h",
        &[
            ("nemotron_h.block_count", GgufValue::Uint32(4)),
            (
                "nemotron_h.embedding_length",
                GgufValue::Uint32(u32::try_from(hidden).unwrap()),
            ),
            (
                "nemotron_h.feed_forward_length",
                GgufValue::Uint32(u32::try_from(ffn_dim).unwrap()),
            ),
            (
                "nemotron_h.attention.head_count",
                GgufValue::Uint32(u32::try_from(n_heads_q).unwrap()),
            ),
            (
                "nemotron_h.attention.head_count_kv",
                GgufValue::Array(GgufArray::Uint32(vec![0, 2, 0, 0])),
            ),
            (
                "nemotron_h.attention.key_length",
                GgufValue::Uint32(u32::try_from(head_dim).unwrap()),
            ),
            (
                "nemotron_h.ssm.inner_size",
                GgufValue::Uint32(u32::try_from(d_inner).unwrap()),
            ),
            (
                "nemotron_h.ssm.conv_kernel",
                GgufValue::Uint32(u32::try_from(d_conv).unwrap()),
            ),
            (
                "nemotron_h.ssm.state_size",
                GgufValue::Uint32(u32::try_from(d_state).unwrap()),
            ),
            (
                "nemotron_h.ssm.time_step_rank",
                GgufValue::Uint32(u32::try_from(ssm_heads).unwrap()),
            ),
            (
                "nemotron_h.ssm.group_count",
                GgufValue::Uint32(u32::try_from(n_groups).unwrap()),
            ),
            ("nemotron_h.context_length", GgufValue::Uint32(64)),
        ],
    );
    let gguf_dense = GgufFile::parse(&dense_bytes).expect("parse nemotron_h gguf");
    let recipe_dense = NemotronHRecipe::from_gguf(&gguf_dense).expect("hydrate nemotron_h");
    assert_eq!(recipe_dense.architecture_id(), "nemotron_h");
    assert_eq!(
        recipe_dense.layer_schedule,
        vec![
            NemotronHLayerKind::Mamba2Ssd {
                recurrent_layer_slot: 0
            },
            NemotronHLayerKind::NopeGqaAttention { kv_layer_slot: 0 },
            NemotronHLayerKind::DenseMlp,
            NemotronHLayerKind::DenseMlp,
        ]
    );

    let mut kv_dense_batch = vec![0.0_f32; 2048];
    let mut logits_dense_batch = vec![0.0_f32; vocab];
    {
        let mut ctx = ExecutionContext::new(
            &[1_u32, 3, 5],
            64,
            &mut logits_dense_batch,
            &mut kv_dense_batch,
        )
        .unwrap();
        recipe_dense.prefill_step(&mut ctx, &gguf_dense).unwrap();
        assert_eq!(ctx.position(), 3);
    }
    let mut kv_dense_seq = vec![0.0_f32; 2048];
    let mut logits_dense_seq = vec![0.0_f32; vocab];
    for (pos, &tok) in [1_u32, 3, 5].iter().enumerate() {
        let tok_slice = [tok];
        let mut ctx = ExecutionContext::new_prefill_chunk(
            &tok_slice,
            64,
            pos,
            pos == 2,
            &mut logits_dense_seq,
            &mut kv_dense_seq,
        )
        .unwrap();
        recipe_dense.prefill_step(&mut ctx, &gguf_dense).unwrap();
    }
    assert_parity_slices(&logits_dense_batch, &logits_dense_seq);

    // 2) Nemotron-3.5-Lightning-30B-A3B (`nemotron_h_moe`) with latent projections + ReLU^2 MoE + shared experts + routed_scaling_factor
    let n_experts = 4_usize;
    let top_k = 2_usize;
    let latent_dim = 4_usize;
    let exp_ffn = 6_usize;
    let shexp_ffn = 8_usize;

    let mut w_moe = DeterministicWeights::new();
    w_moe.fill_pattern("token_embd.weight", &[hidden, vocab], 0.15, 0.02);
    w_moe.fill_ones("output_norm.weight", hidden);
    w_moe.fill_pattern("output.weight", &[hidden, vocab], 0.1, 0.015);
    // Layer 0: Mamba-2
    w_moe.fill_ones("blk.0.attn_norm.weight", hidden);
    w_moe.fill_pattern("blk.0.ssm_in.weight", &[hidden, proj_dim], 0.04, 0.01);
    w_moe.fill_pattern("blk.0.ssm_conv1d.weight", &[d_conv, xbc_ch], 0.1, 0.01);
    w_moe.insert_f32("blk.0.ssm_dt.bias", &[ssm_heads], &vec![0.1; ssm_heads]);
    w_moe.insert_f32("blk.0.ssm_a", &[ssm_heads], &vec![-0.4; ssm_heads]);
    w_moe.insert_f32("blk.0.ssm_d", &[ssm_heads], &vec![0.75; ssm_heads]);
    w_moe.fill_ones("blk.0.ssm_norm.weight", d_inner);
    w_moe.fill_pattern("blk.0.ssm_out.weight", &[d_inner, hidden], 0.05, 0.01);
    // Layer 1: NoPE GQA
    w_moe.fill_ones("blk.1.attn_norm.weight", hidden);
    w_moe.fill_pattern("blk.1.attn_q.weight", &[hidden, q_dim], 0.05, 0.01);
    w_moe.fill_pattern("blk.1.attn_k.weight", &[hidden, kv_dim], 0.04, 0.01);
    w_moe.fill_pattern("blk.1.attn_v.weight", &[hidden, kv_dim], 0.03, 0.01);
    w_moe.fill_pattern("blk.1.attn_output.weight", &[q_dim, hidden], 0.05, 0.01);
    // Layer 2: Nemotron-H MoE (ReLU^2 routed experts with latent down/up + SwiGLU shared expert)
    w_moe.fill_ones("blk.2.attn_norm.weight", hidden);
    w_moe.fill_pattern(
        "blk.2.ffn_gate_inp.weight",
        &[hidden, n_experts],
        0.07,
        0.02,
    );
    w_moe.insert_f32(
        "blk.2.exp_probs_b.bias",
        &[n_experts],
        &[0.2, -0.2, 0.1, -0.1],
    );
    w_moe.fill_pattern(
        "blk.2.ffn_latent_down.weight",
        &[hidden, latent_dim],
        0.06,
        0.01,
    );
    w_moe.fill_pattern(
        "blk.2.ffn_latent_up.weight",
        &[latent_dim, hidden],
        0.05,
        0.01,
    );
    w_moe.fill_pattern(
        "blk.2.ffn_up_exps.weight",
        &[latent_dim, exp_ffn, n_experts],
        0.04,
        0.01,
    );
    w_moe.fill_pattern(
        "blk.2.ffn_down_exps.weight",
        &[exp_ffn, latent_dim, n_experts],
        0.05,
        0.01,
    );
    w_moe.fill_pattern(
        "blk.2.ffn_up_shexp.weight",
        &[hidden, shexp_ffn],
        0.04,
        0.01,
    );
    w_moe.fill_pattern(
        "blk.2.ffn_gate_shexp.weight",
        &[hidden, shexp_ffn],
        0.03,
        0.01,
    );
    w_moe.fill_pattern(
        "blk.2.ffn_down_shexp.weight",
        &[shexp_ffn, hidden],
        0.05,
        0.01,
    );

    let moe_bytes = w_moe.to_populated_gguf_bytes(
        "nemotron_h_moe",
        &[
            ("nemotron_h_moe.block_count", GgufValue::Uint32(3)),
            (
                "nemotron_h_moe.embedding_length",
                GgufValue::Uint32(u32::try_from(hidden).unwrap()),
            ),
            (
                "nemotron_h_moe.attention.head_count",
                GgufValue::Uint32(u32::try_from(n_heads_q).unwrap()),
            ),
            (
                "nemotron_h_moe.attention.head_count_kv",
                GgufValue::Array(GgufArray::Uint32(vec![0, 2, 0])),
            ),
            (
                "nemotron_h_moe.attention.key_length",
                GgufValue::Uint32(u32::try_from(head_dim).unwrap()),
            ),
            (
                "nemotron_h_moe.ssm.inner_size",
                GgufValue::Uint32(u32::try_from(d_inner).unwrap()),
            ),
            (
                "nemotron_h_moe.ssm.conv_kernel",
                GgufValue::Uint32(u32::try_from(d_conv).unwrap()),
            ),
            (
                "nemotron_h_moe.ssm.state_size",
                GgufValue::Uint32(u32::try_from(d_state).unwrap()),
            ),
            (
                "nemotron_h_moe.ssm.time_step_rank",
                GgufValue::Uint32(u32::try_from(ssm_heads).unwrap()),
            ),
            (
                "nemotron_h_moe.ssm.group_count",
                GgufValue::Uint32(u32::try_from(n_groups).unwrap()),
            ),
            (
                "nemotron_h_moe.expert_count",
                GgufValue::Uint32(u32::try_from(n_experts).unwrap()),
            ),
            (
                "nemotron_h_moe.expert_used_count",
                GgufValue::Uint32(u32::try_from(top_k).unwrap()),
            ),
            (
                "nemotron_h_moe.expert_feed_forward_length",
                GgufValue::Uint32(u32::try_from(exp_ffn).unwrap()),
            ),
            (
                "nemotron_h_moe.expert_shared_feed_forward_length",
                GgufValue::Uint32(u32::try_from(shexp_ffn).unwrap()),
            ),
            (
                "nemotron_h_moe.moe_latent_size",
                GgufValue::Uint32(u32::try_from(latent_dim).unwrap()),
            ),
            ("nemotron_h_moe.expert_weights_norm", GgufValue::Bool(true)),
            (
                "nemotron_h_moe.expert_weights_scale",
                GgufValue::Float32(2.5),
            ),
            ("nemotron_h_moe.context_length", GgufValue::Uint32(64)),
        ],
    );
    let gguf_moe = GgufFile::parse(&moe_bytes).expect("parse nemotron_h_moe gguf");
    let recipe_moe = NemotronHRecipe::from_gguf(&gguf_moe).expect("hydrate nemotron_h_moe");
    assert_eq!(recipe_moe.architecture_id(), "nemotron_h_moe");
    assert_eq!(recipe_moe.moe_latent_size, Some(latent_dim));
    assert!((recipe_moe.routed_scaling_factor - 2.5).abs() < 1e-6);
    assert_eq!(
        recipe_moe.layer_schedule,
        vec![
            NemotronHLayerKind::Mamba2Ssd {
                recurrent_layer_slot: 0
            },
            NemotronHLayerKind::NopeGqaAttention { kv_layer_slot: 0 },
            NemotronHLayerKind::MoeFfn,
        ]
    );

    let mut kv_moe_batch = vec![0.0_f32; 2048];
    let mut logits_moe_batch = vec![0.0_f32; vocab];
    {
        let mut ctx =
            ExecutionContext::new(&[0_u32, 2, 4], 64, &mut logits_moe_batch, &mut kv_moe_batch)
                .unwrap();
        recipe_moe.prefill_step(&mut ctx, &gguf_moe).unwrap();
    }
    let mut kv_moe_seq = vec![0.0_f32; 2048];
    let mut logits_moe_seq = vec![0.0_f32; vocab];
    for (pos, &tok) in [0_u32, 2, 4].iter().enumerate() {
        let tok_slice = [tok];
        let mut ctx = ExecutionContext::new_prefill_chunk(
            &tok_slice,
            64,
            pos,
            pos == 2,
            &mut logits_moe_seq,
            &mut kv_moe_seq,
        )
        .unwrap();
        recipe_moe.prefill_step(&mut ctx, &gguf_moe).unwrap();
    }
    assert_parity_slices(&logits_moe_batch, &logits_moe_seq);

    let mut logits_dec = vec![0.0_f32; vocab];
    let mut ctx_dec = ExecutionContext::new_prefill_chunk(
        &[6_u32],
        64,
        3,
        true,
        &mut logits_dec,
        &mut kv_moe_seq,
    )
    .unwrap();
    ctx_dec.prepare_decode(6).unwrap();
    recipe_moe.decode_step(&mut ctx_dec, &gguf_moe).unwrap();
    assert!(logits_dec.iter().all(|v| v.is_finite()));

    // Verify sigmoid router selection with `exp_probs_b` and `routed_scaling_factor`.
    let sel = select_top_k_experts_sigmoid(
        &[0.0, 0.0, 0.0, 0.0],
        Some(&[0.0, 0.5, 0.25, -0.5]),
        2,
        true,
        2.5,
    );
    assert_eq!(sel.len(), 2);
    assert_eq!(sel[0].0, 1);
    assert_eq!(sel[1].0, 2);
    let weight_sum: f32 = sel.iter().map(|&(_, w)| w).sum();
    assert!((weight_sum - 2.5).abs() < 1e-5);
}

#[test]
fn m11_all_eight_iq_quants_admitted_across_ssm_recipes_and_matvec() {
    let iq_quants = [
        QuantType::IQ2_XXS,
        QuantType::IQ2_XS,
        QuantType::IQ2_S,
        QuantType::IQ1_S,
        QuantType::IQ1_M,
        QuantType::IQ3_XXS,
        QuantType::IQ3_S,
        QuantType::IQ4_XS,
    ];
    let mamba = Mamba2Recipe::new();
    let rwkv = Rwkv7Recipe::new();
    let granite = GraniteRecipe::new();
    let lfm2 = Lfm2Recipe::new_lfm2();
    let lfm2moe = Lfm2MoeRecipe::new();
    let lfm3 = Lfm3Recipe::new();
    let nemotron = NemotronHRecipe::new();
    let nemotron_moe = NemotronHRecipe::new_moe();
    let recipes: [&dyn ArchRecipe; 8] = [
        &mamba,
        &rwkv,
        &granite,
        &lfm2,
        &lfm2moe,
        &lfm3,
        &nemotron,
        &nemotron_moe,
    ];
    for recipe in recipes {
        for q in iq_quants {
            assert!(
                recipe.supports_quant(q),
                "{} must admit {q:?}",
                recipe.architecture_id()
            );
        }
    }

    // Exercise matvec_any and PrequantizedInput across IQ2_XXS and IQ4_XS blocks (cols=256, rows=4).
    for q in [QuantType::IQ2_XXS, QuantType::IQ4_XS] {
        let rows = 4_usize;
        let cols = 256_usize;
        let mut raw = vec![0_u8; rows * q.block_bytes()];
        for r in 0..rows {
            let off = r * q.block_bytes();
            // f16 d = 1.0 (0x3C00), deterministic non-zero payload bytes.
            raw[off..off + 2].copy_from_slice(&0x3C00_u16.to_le_bytes());
            for b in 2..q.block_bytes() {
                raw[off + b] = u8::try_from((r * 13 + b) & 0xff).unwrap_or(0);
            }
        }
        let iq_shape = [cols, rows];
        let view = TensorView::from_bytes("iq_test", q, &iq_shape, 0, &raw).unwrap();
        let input: Vec<f32> = (0..cols)
            .map(|i| f32::from(u8::try_from((i % 7) + 1).unwrap_or(1)) * 0.1)
            .collect();
        let mut out_any = vec![0.0_f32; rows];
        matvec_any(&mut out_any, &view, &input).unwrap();
        assert!(out_any.iter().all(|v| v.is_finite()));

        let mut out_pq = vec![0.0_f32; rows];
        let mut pq = PrequantizedInput::default();
        pq.reset();
        pq.matvec(&mut out_pq, &view, &input).unwrap();
        assert_parity_slices(&out_any, &out_pq);
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end non-latent nemotron_h_moe regression fixture and parity assertions"
)]
fn nemotron_h_moe_non_latent_prefill_and_decode_no_panic() {
    let hidden = 8_usize;
    let vocab = 12_usize;
    let n_experts = 4_usize;
    let top_k = 2_usize;
    let exp_ffn = 6_usize;
    let shexp_ffn = 8_usize;

    let mut w_moe = DeterministicWeights::new();
    w_moe.fill_pattern("token_embd.weight", &[hidden, vocab], 0.15, 0.02);
    w_moe.fill_ones("output_norm.weight", hidden);
    w_moe.fill_pattern("output.weight", &[hidden, vocab], 0.1, 0.015);
    // Single non-latent MoE layer (no ffn_latent_down / ffn_latent_up tensors).
    w_moe.fill_ones("blk.0.attn_norm.weight", hidden);
    w_moe.fill_pattern(
        "blk.0.ffn_gate_inp.weight",
        &[hidden, n_experts],
        0.07,
        0.02,
    );
    w_moe.insert_f32(
        "blk.0.exp_probs_b.bias",
        &[n_experts],
        &[0.2, -0.2, 0.1, -0.1],
    );
    w_moe.fill_pattern(
        "blk.0.ffn_up_exps.weight",
        &[hidden, exp_ffn, n_experts],
        0.04,
        0.01,
    );
    w_moe.fill_pattern(
        "blk.0.ffn_down_exps.weight",
        &[exp_ffn, hidden, n_experts],
        0.05,
        0.01,
    );
    w_moe.fill_pattern(
        "blk.0.ffn_up_shexp.weight",
        &[hidden, shexp_ffn],
        0.04,
        0.01,
    );
    w_moe.fill_pattern(
        "blk.0.ffn_gate_shexp.weight",
        &[hidden, shexp_ffn],
        0.03,
        0.01,
    );
    w_moe.fill_pattern(
        "blk.0.ffn_down_shexp.weight",
        &[shexp_ffn, hidden],
        0.05,
        0.01,
    );

    let moe_bytes = w_moe.to_populated_gguf_bytes(
        "nemotron_h_moe",
        &[
            ("nemotron_h_moe.block_count", GgufValue::Uint32(1)),
            (
                "nemotron_h_moe.embedding_length",
                GgufValue::Uint32(u32::try_from(hidden).unwrap()),
            ),
            (
                "nemotron_h_moe.expert_count",
                GgufValue::Uint32(u32::try_from(n_experts).unwrap()),
            ),
            (
                "nemotron_h_moe.expert_used_count",
                GgufValue::Uint32(u32::try_from(top_k).unwrap()),
            ),
            (
                "nemotron_h_moe.expert_feed_forward_length",
                GgufValue::Uint32(u32::try_from(exp_ffn).unwrap()),
            ),
            (
                "nemotron_h_moe.expert_shared_feed_forward_length",
                GgufValue::Uint32(u32::try_from(shexp_ffn).unwrap()),
            ),
            ("nemotron_h_moe.expert_weights_norm", GgufValue::Bool(true)),
            (
                "nemotron_h_moe.expert_weights_scale",
                GgufValue::Float32(2.5),
            ),
            ("nemotron_h_moe.context_length", GgufValue::Uint32(64)),
        ],
    );
    let gguf = GgufFile::parse(&moe_bytes).expect("parse non-latent nemotron_h_moe gguf");
    let recipe = NemotronHRecipe::from_gguf(&gguf).expect("hydrate non-latent nemotron_h_moe");
    assert_eq!(recipe.moe_latent_size, None);

    let mut kv_batch = vec![0.0_f32; 512];
    let mut logits_batch = vec![0.0_f32; vocab];
    {
        let mut ctx =
            ExecutionContext::new(&[0_u32, 2, 4], 64, &mut logits_batch, &mut kv_batch).unwrap();
        recipe
            .prefill_step(&mut ctx, &gguf)
            .expect("non-latent nemotron_h_moe prefill must not panic");
    }
    assert!(logits_batch.iter().all(|v| v.is_finite()));

    let mut kv_seq = vec![0.0_f32; 512];
    let mut logits_seq = vec![0.0_f32; vocab];
    for (pos, &tok) in [0_u32, 2, 4].iter().enumerate() {
        let tok_slice = [tok];
        let mut ctx = ExecutionContext::new_prefill_chunk(
            &tok_slice,
            64,
            pos,
            pos == 2,
            &mut logits_seq,
            &mut kv_seq,
        )
        .unwrap();
        recipe.prefill_step(&mut ctx, &gguf).unwrap();
    }
    assert_parity_slices(&logits_batch, &logits_seq);

    let mut logits_dec = vec![0.0_f32; vocab];
    let mut ctx_dec =
        ExecutionContext::new_prefill_chunk(&[6_u32], 64, 3, true, &mut logits_dec, &mut kv_seq)
            .unwrap();
    ctx_dec.prepare_decode(6).unwrap();
    recipe
        .decode_step(&mut ctx_dec, &gguf)
        .expect("non-latent nemotron_h_moe decode must not panic");
    assert!(logits_dec.iter().all(|v| v.is_finite()));
}
