#!/usr/bin/env python3
"""Convert Qwen4 / Qwen3.8-Flash-Next HF safetensors (ModelOpt NVFP4 or BF16/FP16) to QwenEdge NVFP4 GGUF.

Supports two modes:
  - repack   (auto when hf_quant_config.json specifies NVFP4): lossless bit-exact repack of
             ModelOpt / RadixArk / nv-community NVFP4 MoE experts (U8 E2M1 + F8_E4M3 scales + F32 scale2).
  - quantize (for BF16/FP16 checkpoints): direct vectorized NVFP4 quantization of MoE experts
             (group_size=16, UE4M3 block scales, per-expert F32 scale2).

Dense projections are quantized to Q8_0 (and lm_head to Q6_K or Q8_0) for high-throughput
CUDA execution and compact VRAM footprint (so 35B-NVFP4 + 1M K8V4 KV fits 100% All-GPU on 32 GiB).
"""
import argparse
import gc
import json
import mmap
import os
import struct
import sys
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Fast vectorized quantizers (Q8_0, Q6_K fallback via gguf, and NVFP4)
# ---------------------------------------------------------------------------

def quantize_q8_0_fast(w: np.ndarray) -> np.ndarray:
    """Vectorized exact GGML Q8_0 quantization: 34 bytes per 32 floats (f16 scale + 32 int8)."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    orig_shape = w.shape
    assert orig_shape[-1] % 32 == 0, f"Q8_0 requires cols % 32 == 0, got {orig_shape}"
    blocks = w.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d = amax / np.float32(127.0)
    inv_d = np.where(d != 0, np.float32(1.0) / d, np.float32(0.0))
    # Round half away from zero to match ggml
    q = np.clip(np.rint(blocks * inv_d[:, None]), -127, 127).astype(np.int8)
    d_f16 = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d_f16
    out[:, 2:] = q.view(np.uint8)
    new_shape = list(orig_shape[:-1]) + [orig_shape[-1] // 32 * 34]
    return out.reshape(new_shape)


_E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
_E2M1_THRESH = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)


def _float_to_e4m3_uint8(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert non-negative float32 array in [0, 448] to UE4M3 (F8_E4M3 positive) uint8 & decoded float32."""
    x = np.clip(x.astype(np.float32), 0.0, 448.0)
    # Use IEEE float32 bit manipulation for fast vectorized round-to-nearest E4M3 (bias=7, 3 mantissa bits)
    u32 = x.view(np.uint32)
    exp_f32 = ((u32 >> 23) & 0xFF).astype(np.int32) - 127
    man_f32 = (u32 & 0x7FFFFF).astype(np.int32)
    out = np.zeros(x.shape, dtype=np.uint8)
    # Normal E4M3: exp in [-6, 8] -> biased exp in [1, 15]
    normal = exp_f32 >= -6
    e_norm = np.clip(exp_f32 + 7, 1, 15)
    # Round 23-bit mantissa to 3 bits (round-to-nearest-even)
    m_round = (man_f32 + (1 << 19) - 1 + ((man_f32 >> 20) & 1)) >> 20
    carry = m_round >= 8
    e_norm = np.where(carry, e_norm + 1, e_norm)
    m_round = np.where(carry, 0, m_round)
    # Clamp max finite E4M3 = 0x7E (exp=15, man=6 -> 448.0); 0x7F is NaN
    overflow = (e_norm > 15) | ((e_norm == 15) & (m_round > 6))
    e_norm = np.where(overflow, 15, e_norm)
    m_round = np.where(overflow, 6, m_round)
    out_norm = ((e_norm << 3) | m_round).astype(np.uint8)
    # Subnormal E4M3: value = man * 2^-9 -> man = round(x * 512) in [0..7]
    sub_m = np.clip(np.rint(x * np.float32(512.0)), 0, 7).astype(np.uint8)
    out = np.where(normal, out_norm, sub_m)
    # Decode back to exact float32
    e_dec = (out >> 3) & 0xF
    m_dec = (out & 0x7).astype(np.float32)
    dec = np.where(
        e_dec == 0,
        (m_dec / np.float32(8.0)) * np.float32(2.0 ** -6),
        (np.float32(1.0) + m_dec / np.float32(8.0)) * np.ldexp(np.ones_like(m_dec), e_dec.astype(np.int32) - 7),
    ).astype(np.float32)
    return out, dec


def quantize_nvfp4_matrix(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Quantize a 2D float32 weight matrix [N, K] to NVFP4 (group_size=16).
    Returns (nibbles[N, K//2] uint8, scales[N, K//16] uint8 F8_E4M3, scale2 float32).
    """
    N, K = w.shape
    assert K % 64 == 0, f"NVFP4 requires K % 64 == 0, got {K}"
    wf = np.ascontiguousarray(w, dtype=np.float32)
    t_amax = float(np.max(np.abs(wf)))
    if t_amax == 0.0:
        return np.zeros((N, K // 2), dtype=np.uint8), np.zeros((N, K // 16), dtype=np.uint8), 1.0
    # scale2 maps tensor max to 6.0 * 448.0 (use 400.0 for rounding safety margin)
    scale2 = np.float32(t_amax / (6.0 * 400.0))
    groups = wf.reshape(N, K // 16, 16)
    g_amax = np.max(np.abs(groups), axis=2)
    g_scale_raw = (g_amax / np.float32(6.0)) / scale2
    sc_u8, sc_f32 = _float_to_e4m3_uint8(g_scale_raw)
    eff_scale = sc_f32 * scale2
    inv_eff = np.where(eff_scale > 0, np.float32(1.0) / eff_scale, np.float32(0.0))
    scaled = groups * inv_eff[:, :, None]
    sign = (scaled < 0).astype(np.uint8) << 3
    ax = np.abs(scaled)
    # Nearest E2M1 magnitude index 0..7
    mag = np.searchsorted(_E2M1_THRESH, ax).astype(np.uint8)
    nib = (sign | mag).reshape(N, K // 2, 2)
    packed = (nib[:, :, 0] | (nib[:, :, 1] << 4)).astype(np.uint8)
    return packed, sc_u8, float(scale2)


def pack_nvfp4_expert_planar(nibbles: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Pack [N, K//2] uint8 nibbles and [N, K//16] uint8 scales into [N, K//2 + K//16] int8 planar slice."""
    N, K2 = nibbles.shape
    assert scales.shape == (N, K2 // 8)
    total_row = K2 + K2 // 8
    buf = np.empty(N * total_row, dtype=np.uint8)
    buf[: N * K2] = nibbles.reshape(-1)
    buf[N * K2 :] = scales.reshape(-1)
    return buf.reshape(N, total_row).view(np.int8)


def _build_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 0:
            lut[b] = sign * (man / 8.0) * (2.0 ** -6)
        elif exp == 15 and man == 7:
            lut[b] = 0.0
        else:
            lut[b] = sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return lut


_E4M3_LUT = _build_e4m3_lut()


# ---------------------------------------------------------------------------
# Fast mmap safetensors reader
# ---------------------------------------------------------------------------

class ShardedSafetensors:
    def __init__(self, model_dir: Path):
        self.dir = model_dir
        idx_file = model_dir / "model.safetensors.index.json"
        if idx_file.exists():
            self.wmap = json.loads(idx_file.read_text())["weight_map"]
        else:
            single = model_dir / "model.safetensors"
            with single.open("rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            self.wmap = {k: "model.safetensors" for k in hdr if k != "__metadata__"}
        self._headers = {}
        self._mmaps = {}
        self._files = {}

    def _open_shard(self, shard_name: str):
        if shard_name not in self._mmaps:
            # Keep at most 4 shards open at a time to stay light on virtual memory
            if len(self._mmaps) >= 4:
                old = next(iter(self._mmaps))
                self._mmaps.pop(old).close()
                self._files.pop(old).close()
            f = (self.dir / shard_name).open("rb")
            hlen = struct.unpack("<Q", f.read(8))[0]
            if shard_name not in self._headers:
                self._headers[shard_name] = (hlen, json.loads(f.read(hlen)))
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._files[shard_name] = f
            self._mmaps[shard_name] = mm
        return self._headers[shard_name][0], self._headers[shard_name][1], self._mmaps[shard_name]

    def has(self, key: str) -> bool:
        return key in self.wmap

    def read_raw(self, key: str) -> tuple[str, list[int], np.ndarray]:
        shard = self.wmap[key]
        hlen, hdr, mm = self._open_shard(shard)
        meta = hdr[key]
        b0, b1 = meta["data_offsets"]
        off = 8 + hlen + b0
        dt = meta["dtype"]
        shape = meta["shape"]
        if dt == "U8" or dt == "F8_E4M3":
            arr = np.frombuffer(mm, dtype=np.uint8, count=b1 - b0, offset=off).reshape(shape).copy()
        elif dt == "BF16":
            arr = np.frombuffer(mm, dtype=np.uint16, count=(b1 - b0) // 2, offset=off).reshape(shape).copy()
        elif dt == "F16":
            arr = np.frombuffer(mm, dtype=np.float16, count=(b1 - b0) // 2, offset=off).reshape(shape).copy()
        elif dt == "F32":
            arr = np.frombuffer(mm, dtype=np.float32, count=(b1 - b0) // 4, offset=off).reshape(shape).copy()
        elif dt == "I64":
            arr = np.frombuffer(mm, dtype=np.int64, count=(b1 - b0) // 8, offset=off).reshape(shape).copy()
        else:
            raise ValueError(f"Unsupported dtype {dt} for {key}")
        return dt, shape, arr

    def read_f32(self, key: str) -> np.ndarray:
        dt, shape, arr = self.read_raw(key)
        if dt == "F32":
            return arr
        if dt == "BF16":
            return (arr.astype(np.uint32) << 16).view(np.float32)
        if dt == "F16":
            return arr.astype(np.float32)
        if dt == "F8_E4M3":
            return _E4M3_LUT[arr]
        raise ValueError(f"Cannot convert {dt} to f32 for {key}")

    def read_bf16_u16(self, key: str) -> np.ndarray:
        dt, shape, arr = self.read_raw(key)
        if dt == "BF16":
            return arr
        f = self.read_f32(key)
        u = f.view(np.uint32)
        return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)

    def close(self):
        for mm in self._mmaps.values():
            mm.close()
        for f in self._files.values():
            f.close()
        self._mmaps.clear()
        self._files.clear()


# ---------------------------------------------------------------------------
# GDN head reordering helpers (verified against Qwen4/Qwen3.8 GGUF)
# ---------------------------------------------------------------------------

def reorder_v_heads_axis0(x: np.ndarray, hk: int, hv: int) -> np.ndarray:
    """Permute leading axis of size hv (or hv*d) from [hk, hv//hk, ...] to [hv//hk, hk, ...]."""
    assert hv % hk == 0
    r = hv // hk
    if x.shape[0] == hv:
        return np.ascontiguousarray(x.reshape((hk, r) + x.shape[1:]).swapaxes(0, 1).reshape(x.shape))
    assert x.shape[0] % hv == 0
    d = x.shape[0] // hv
    return np.ascontiguousarray(x.reshape((hk, r, d) + x.shape[1:]).swapaxes(0, 1).reshape(x.shape))


def reorder_v_heads_axis1(x: np.ndarray, hk: int, hv: int) -> np.ndarray:
    """Permute column axis 1 of size hv*d from [M, hk, hv//hk, d] to [M, hv//hk, hk, d]."""
    assert hv % hk == 0 and x.shape[1] % hv == 0
    r = hv // hk
    d = x.shape[1] // hv
    return np.ascontiguousarray(x.reshape(x.shape[0], hk, r, d).transpose(0, 2, 1, 3).reshape(x.shape))


def copy_tokenizer_from_gguf(writer, ref_gguf_path: Path, gguf_mod):
    """Copy exact tokenizer.* metadata fields from a reference Qwen4/Qwen3.8 GGUF."""
    r = gguf_mod.GGUFReader(str(ref_gguf_path))
    for k, field in r.fields.items():
        if not k.startswith("tokenizer."):
            continue
        val = field.contents()
        ft = field.types[0]
        if ft == gguf_mod.GGUFValueType.STRING:
            writer.add_string(k, val)
        elif ft == gguf_mod.GGUFValueType.UINT32:
            writer.add_uint32(k, int(val))
        elif ft == gguf_mod.GGUFValueType.INT32:
            writer.add_int32(k, int(val))
        elif ft == gguf_mod.GGUFValueType.BOOL:
            writer.add_bool(k, bool(val))
        elif ft == gguf_mod.GGUFValueType.ARRAY:
            sub = field.types[1]
            if sub == gguf_mod.GGUFValueType.STRING:
                writer.add_array(k, [str(x) for x in val])
            elif sub == gguf_mod.GGUFValueType.INT32:
                writer.add_array(k, [int(x) for x in val])
            elif sub == gguf_mod.GGUFValueType.FLOAT32:
                writer.add_array(k, [float(x) for x in val])
            else:
                writer.add_array(k, list(val))


def load_tokenizer_from_hf(writer, model_dir: Path):
    """Fallback standalone tokenizer loader directly from HF tokenizer.json + tokenizer_config.json."""
    tok_json = json.loads((model_dir / "tokenizer.json").read_text())
    tcfg = json.loads((model_dir / "tokenizer_config.json").read_text()) if (model_dir / "tokenizer_config.json").exists() else {}
    vocab = tok_json["model"]["vocab"]
    added = {a["id"]: a for a in tok_json.get("added_tokens", [])}
    max_id = max(max(vocab.values()), max(added.keys(), default=0))
    cfg = json.loads((model_dir / "config.json").read_text())
    t_cfg = cfg.get("text_config", cfg)
    n_vocab = max(int(t_cfg.get("vocab_size", max_id + 1)), max_id + 1)
    tokens = [""] * n_vocab
    token_types = [1] * n_vocab  # NORMAL=1
    for tok, tid in vocab.items():
        tokens[tid] = tok
    for tid, a in added.items():
        tokens[tid] = a["content"]
        token_types[tid] = 3 if a.get("special", False) else 4
    merges = tok_json["model"].get("merges", [])
    if merges and isinstance(merges[0], list):
        merges = [f"{a} {b}" for a, b in merges]
    writer.add_string("tokenizer.ggml.model", "gpt2")
    writer.add_string("tokenizer.ggml.pre", "qwen4")
    writer.add_array("tokenizer.ggml.tokens", tokens)
    writer.add_array("tokenizer.ggml.token_type", token_types)
    writer.add_array("tokenizer.ggml.merges", merges)
    writer.add_uint32("tokenizer.ggml.eos_token_id", int(t_cfg.get("eos_token_id", 248046) if not isinstance(t_cfg.get("eos_token_id"), list) else t_cfg["eos_token_id"][0]))
    writer.add_uint32("tokenizer.ggml.padding_token_id", int(t_cfg.get("pad_token_id", 248044) or 248044))
    writer.add_bool("tokenizer.ggml.add_bos_token", False)
    writer.add_bool("tokenizer.ggml.add_eos_token", False)
    chat_tmpl = tcfg.get("chat_template")
    if not chat_tmpl and (model_dir / "chat_template.jinja").exists():
        chat_tmpl = (model_dir / "chat_template.jinja").read_text()
    if chat_tmpl:
        writer.add_string("tokenizer.chat_template", chat_tmpl)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path, help="HF safetensors directory (RadixArk NVFP4 or BF16)")
    p.add_argument("output_prefix", type=Path, help="Output GGUF prefix (emits <prefix>-00001-of-00002.gguf)")
    p.add_argument("--gguf-python", type=Path,
                   default=Path(__file__).resolve().parent.parent / "build/_deps/qwenedge_kernels-src/gguf-py")
    p.add_argument("--mode", choices=["auto", "repack", "quantize"], default="auto")
    p.add_argument("--dense-quant", choices=["q8_0", "bf16"], default="q8_0",
                   help="Quantization for dense attention/SSM/HC/shared projections (default: q8_0)")
    p.add_argument("--lm-head-quant", choices=["q6_k", "q8_0", "bf16"], default="q8_0",
                   help="Quantization for output.weight (default: q8_0)")
    p.add_argument("--embed-quant", choices=["q8_0", "bf16"], default=None,
                   help="Quantization for token_embd.weight (default: matches --dense-quant)")
    p.add_argument("--tokenizer-gguf", type=Path, default=None,
                   help="Optional reference GGUF to copy exact tokenizer/chat_template fields from")
    p.add_argument("--reuse-ple-shard", type=Path, default=None,
                   help="Optional existing PLE shard GGUF to symlink as shard 2 (saves time & disk)")
    p.add_argument("--mtp-only", action="store_true",
                   help="Export only the native MTP head (blk.<n_layers>.*) as a standalone single-file GGUF")
    p.add_argument("--no-mtp", action="store_true",
                   help="Do not embed native mtp.* tensors even when present in the HF checkpoint")
    p.add_argument("--force", action="store_true", help="Overwrite existing output files")
    a = p.parse_args()

    sys.path.insert(0, str(a.gguf_python))
    import gguf

    cfg = json.loads((a.checkpoint / "config.json").read_text())
    tcfg = cfg.get("text_config", cfg)
    hqc_path = a.checkpoint / "hf_quant_config.json"
    is_nvfp4_src = False
    if hqc_path.exists():
        hqc_txt = hqc_path.read_text()
        if '"NVFP4"' in hqc_txt:
            is_nvfp4_src = True
    mode = ("repack" if is_nvfp4_src else "quantize") if a.mode == "auto" else a.mode
    print(f"[convert_to_nvfp4] checkpoint={a.checkpoint} mode={mode} dense={a.dense_quant} lm_head={a.lm_head_quant}", flush=True)

    st = ShardedSafetensors(a.checkpoint)
    # Detect prefix (model.language_model. vs model.)
    prefix = "model.language_model." if st.has("model.language_model.embed_tokens.weight") else "model."

    n_layers = int(tcfg["num_hidden_layers"])
    hidden = int(tcfg["hidden_size"])
    n_heads = int(tcfg["num_attention_heads"])
    n_kv_heads = int(tcfg["num_key_value_heads"])
    head_dim = int(tcfg.get("head_dim", 256))
    n_experts = int(tcfg["num_experts"])
    n_used = int(tcfg["num_experts_per_tok"])
    moe_inter = int(tcfg["moe_intermediate_size"])
    shared_inter = int(tcfg["shared_expert_intermediate_size"])
    ssm_state = int(tcfg.get("linear_key_head_dim", 128))
    ssm_hk = int(tcfg.get("linear_num_key_heads", 16))
    ssm_hv = int(tcfg.get("linear_num_value_heads", 32))
    ssm_conv = int(tcfg.get("linear_conv_kernel_dim", 4))
    ssm_inner = ssm_hv * ssm_state
    full_attn_interval = int(tcfg.get("full_attention_interval", 4))
    hc_count = int(tcfg.get("hyper_connection_count", tcfg.get("hc_count", 4)))
    hc_low_rank = int(tcfg.get("hyper_connection_low_rank", tcfg.get("hc_low_rank", hidden // 8)))
    rope_theta = float(tcfg.get("rope_theta", tcfg.get("rope_parameters", {}).get("rope_theta", 10000000.0)))
    rms_eps = float(tcfg.get("rms_norm_eps", 1e-6))
    ctx_len = int(tcfg.get("max_position_embeddings", 1048576))

    # Detect exact per-layer recurrent pattern and PLE layer
    recurrent_layers = []
    compress_ratios = []
    ple_layers = []
    for i in range(n_layers):
        is_rec = st.has(f"{prefix}layers.{i}.linear_attn.in_proj_qkv.weight")
        recurrent_layers.append(is_rec)
        compress_ratios.append(0 if is_rec else 4)
        if st.has(f"{prefix}layers.{i}.ple.key_proj.weight"):
            ple_layers.append(i)
    assert len(ple_layers) == 1, f"Expected 1 PLE layer, found {ple_layers}"
    ple_layer = ple_layers[0]
    ple_multipliers = st.read_raw(f"{prefix}layers.{ple_layer}.ple.ple_embedding.layer_multipliers")[2].tolist()
    ple_offsets = st.read_raw(f"{prefix}layers.{ple_layer}.ple.ple_embedding.ngram_heads_offsets")[2].tolist()
    ple_vocab_sizes = st.read_raw(f"{prefix}layers.{ple_layer}.ple.ple_embedding.ngram_heads_vocab_sizes")[2].tolist()
    ple_emb_dim = int(st.read_raw(f"{prefix}layers.{ple_layer}.ple.ple_embedding.ngram_embedding.shard_0.weight")[1][1])
    # Detect hc_low_rank from actual tensor shape
    hc_low_rank = int(st.read_raw(f"{prefix}layers.0.attn_hyper_connection.input_mix_weight_down.weight")[1][0])

    # Count shard-1 tensors beforehand so split.tensors.count is exact
    # Non-layer tensors: token_embd, output, output_hc_norm, output_hc_down, output_hc_up = 5
    # Per recurrent layer: hc_attn_{norm,down_inject,up} (3) + hc_ffn_{norm,down_inject,up} (3)
    #   + attn_qkv_gate, ssm_out, ssm_beta_alpha, ssm_conv1d, ssm_a, ssm_dt.bias, ssm_norm (7)
    #   + ffn_gate_inp, ffn_gate_inp_shexp, ffn_{gate,up,down}_shexp (5)
    #   + ffn_{gate,up,down}_exps.{weight,scale2} (6) = 24
    # Per full-attn layer: hc (6) + attn_{q,k,v,output,q_norm,k_norm} (6)
    #   + indexer.{q_proj,k_proj,q_norm,k_norm} (4) + ffn_shexp/gate (5) + ffn_exps (6) = 27
    # Plus PLE layer extra: ple_{conv1d,key,value,norm_conv,norm_key,norm_query} (6)
    has_mtp = st.has("mtp.layers.0.mlp.gate.weight") and st.has("mtp.fc_embedding.weight")
    include_mtp = has_mtp and not a.no_mtp
    if a.mtp_only and not has_mtp:
        raise RuntimeError(f"--mtp-only requested, but checkpoint {a.checkpoint} has no mtp.* tensors")
    if a.mtp_only:
        include_mtp = True

    # MTP block adds 33 tensors:
    #   nextn.{enorm,hnorm,eh_proj,hc_head_norm,hc_head_down,hc_head_up} (6)
    #   + full-attn QSA layer: hc (6) + attn (6) + indexer (4) + router/shared (5) + NVFP4 experts (6) = 27
    mtp_tensors = 33 if include_mtp else 0
    out_block_count = n_layers + (1 if include_mtp else 0)
    if include_mtp:
        recurrent_layers.append(False)
        compress_ratios.append(4)

    n_rec = sum(recurrent_layers[:n_layers])
    n_full = n_layers - n_rec
    shard1_tensors = mtp_tensors if a.mtp_only else (5 + n_rec * 24 + n_full * 27 + 6 + mtp_tensors)
    total_tensors = shard1_tensors if a.mtp_only else (shard1_tensors + 1)

    if a.mtp_only:
        out1 = Path(f"{a.output_prefix}.gguf") if not str(a.output_prefix).endswith(".gguf") else a.output_prefix
        out2 = None
        out1.parent.mkdir(parents=True, exist_ok=True)
        if out1.exists() and not a.force:
            raise FileExistsError(f"Output exists ({out1}); pass --force to overwrite")
    else:
        out1 = Path(f"{a.output_prefix}-00001-of-00002.gguf")
        out2 = Path(f"{a.output_prefix}-00002-of-00002.gguf")
        out1.parent.mkdir(parents=True, exist_ok=True)
        if (out1.exists() or out2.exists()) and not a.force:
            raise FileExistsError(f"Output exists ({out1} or {out2}); pass --force to overwrite")

    tmp1 = out1.with_name(out1.name + ".partial")
    if tmp1.exists():
        tmp1.unlink()

    arch = "qwen4exp"
    w = gguf.GGUFWriter(str(tmp1), arch, use_temp_file=False)
    w.add_custom_alignment(128)
    w.add_string("general.name", a.checkpoint.name + ("-MTP" if a.mtp_only else ""))
    w.add_string("general.type", "model")
    w.add_uint32("qwenedge.nvfp4.version", 1)
    w.add_uint32("qwenedge.nvfp4.group_size", 16)
    if not a.mtp_only:
        w.add_uint16("split.no", 0)
        w.add_uint16("split.count", 2)
        w.add_uint32("split.tensors.count", total_tensors)

    w.add_uint32(f"{arch}.block_count", out_block_count)
    if include_mtp:
        w.add_uint32(f"{arch}.nextn_predict_layers", 1)
    w.add_uint32(f"{arch}.context_length", ctx_len)
    w.add_uint32(f"{arch}.embedding_length", hidden)
    w.add_uint32(f"{arch}.attention.head_count", n_heads)
    w.add_uint32(f"{arch}.attention.head_count_kv", n_kv_heads)
    w.add_uint32(f"{arch}.attention.key_length", head_dim)
    w.add_uint32(f"{arch}.attention.value_length", head_dim)
    w.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", rms_eps)
    w.add_float32(f"{arch}.rope.freq_base", rope_theta)
    w.add_uint32(f"{arch}.rope.dimension_count", 64)
    w.add_array(f"{arch}.rope.dimension_sections", [11, 11, 10, 0])
    w.add_uint32(f"{arch}.expert_count", n_experts)
    w.add_uint32(f"{arch}.expert_used_count", n_used)
    w.add_uint32(f"{arch}.expert_feed_forward_length", moe_inter)
    w.add_uint32(f"{arch}.expert_shared_feed_forward_length", shared_inter)
    w.add_uint32(f"{arch}.ssm.conv_kernel", ssm_conv)
    w.add_uint32(f"{arch}.ssm.state_size", ssm_state)
    w.add_uint32(f"{arch}.ssm.group_count", ssm_hk)
    w.add_uint32(f"{arch}.ssm.time_step_rank", ssm_hv)
    w.add_uint32(f"{arch}.ssm.inner_size", ssm_inner)
    w.add_array(f"{arch}.attention.recurrent_layers", recurrent_layers)
    w.add_uint32(f"{arch}.full_attention_interval", full_attn_interval)
    w.add_uint32(f"{arch}.hyper_connection.count", hc_count)
    w.add_uint32(f"{arch}.hyper_connection.low_rank", hc_low_rank)
    w.add_uint32(f"{arch}.attention.indexer.head_count", 4)
    w.add_uint32(f"{arch}.attention.indexer.key_length", 128)
    w.add_uint32(f"{arch}.attention.indexer.top_k", 2048)
    w.add_array(f"{arch}.attention.compress_ratios", compress_ratios)
    w.add_array(f"{arch}.ple.layers", [ple_layer])
    w.add_uint32(f"{arch}.ple.ngram_size", len(ple_multipliers))
    w.add_uint32(f"{arch}.ple.heads_per_ngram", len(ple_offsets) // (len(ple_multipliers) - 1))
    w.add_uint32(f"{arch}.ple.conv_kernel", 4)
    w.add_uint32(f"{arch}.ple.eos_token_id", 248044)
    w.add_uint32(f"{arch}.ple.image_token_id", 248056)
    w.add_uint32(f"{arch}.embedding_length_per_layer_input", ple_emb_dim)
    w.add_key_value(f"{arch}.ple.layer_multipliers", [int(x) for x in ple_multipliers], gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT64)
    w.add_key_value(f"{arch}.ple.head_offsets", [int(x) for x in ple_offsets], gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT64)
    w.add_key_value(f"{arch}.ple.head_vocab_sizes", [int(x) for x in ple_vocab_sizes], gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT64)

    if not a.mtp_only:
        if a.tokenizer_gguf:
            print(f"[convert_to_nvfp4] copying tokenizer from {a.tokenizer_gguf}", flush=True)
            copy_tokenizer_from_gguf(w, a.tokenizer_gguf, gguf)
        else:
            print("[convert_to_nvfp4] loading tokenizer from HF checkpoint", flush=True)
            load_tokenizer_from_hf(w, a.checkpoint)

    # Stream tensors into GGUF without holding entire model in RAM!
    # We register metadata first via add_tensor with shape/dtype, or build a streaming writer:
    # Since gguf.GGUFWriter holds tensor arrays in memory until write_tensors_to_file, we have
    # 756 GiB RAM on 5090 — 18 GiB (35B) / 68 GiB (Flash-Next) easily fits in RAM!
    added_count = 0

    _NVFP4_DENSE_SUFFIXES = (
        "attn_qkv_gate.weight", "ssm_out.weight",
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
        "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
    )
    def add_dense(dst_name: str, arr_f32: np.ndarray, quant: str = None):
        nonlocal added_count
        q = quant or a.dense_quant
        if q == "nvfp4" and dst_name.endswith(_NVFP4_DENSE_SUFFIXES) and (arr_f32.shape[1] % 128 == 0):
            nib, sc, sc2 = quantize_nvfp4_matrix(arr_f32)
            packed = pack_nvfp4_expert_planar(nib, sc)
            w.add_tensor(dst_name, packed)
            w.add_tensor(dst_name[:-7] + ".scale2", np.array([sc2], dtype=np.float32))
            added_count += 2
            return
        if q == "nvfp4":
            q = "q8_0"
        if q == "q8_0":
            qdata = quantize_q8_0_fast(arr_f32)
            w.add_tensor(dst_name, qdata, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        elif q == "q6_k":
            qdata = gguf.quants.quantize(np.ascontiguousarray(arr_f32, dtype=np.float32), gguf.GGMLQuantizationType.Q6_K)
            w.add_tensor(dst_name, qdata, raw_dtype=gguf.GGMLQuantizationType.Q6_K)
        elif q == "bf16":
            u = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
            b16 = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
            w.add_tensor(dst_name, b16, raw_dtype=gguf.GGMLQuantizationType.BF16)
        else:
            raise ValueError(q)
        added_count += 1

    def add_f32(dst_name: str, arr: np.ndarray):
        nonlocal added_count
        w.add_tensor(dst_name, np.ascontiguousarray(arr, dtype=np.float32))
        added_count += 1

    def add_f16(dst_name: str, arr: np.ndarray):
        nonlocal added_count
        w.add_tensor(dst_name, np.ascontiguousarray(arr, dtype=np.float16))
        added_count += 1

    def add_bf16_raw(dst_name: str, u16: np.ndarray):
        nonlocal added_count
        w.add_tensor(dst_name, np.ascontiguousarray(u16, dtype=np.uint16), raw_dtype=gguf.GGMLQuantizationType.BF16)
        added_count += 1

    def add_nvfp4_experts(layer_idx: int, proj: str, gguf_base: str, out_dim: int, in_dim: int):
        nonlocal added_count
        row_bytes = in_dim // 2 + in_dim // 16
        packed_all = np.empty((n_experts, out_dim, row_bytes), dtype=np.int8)
        scale2_all = np.empty((n_experts,), dtype=np.float32)
        for e in range(n_experts):
            k_base = f"{prefix}layers.{layer_idx}.mlp.experts.{e}.{proj}"
            if mode == "repack":
                _, _, nib = st.read_raw(f"{k_base}.weight")
                _, _, sc = st.read_raw(f"{k_base}.weight_scale")
                _, _, sc2 = st.read_raw(f"{k_base}.weight_scale_2")
                packed_all[e] = pack_nvfp4_expert_planar(nib, sc)
                scale2_all[e] = float(sc2.reshape(-1)[0])
            else:
                wf = st.read_f32(f"{k_base}.weight")
                nib, sc, sc2 = quantize_nvfp4_matrix(wf)
                packed_all[e] = pack_nvfp4_expert_planar(nib, sc)
                scale2_all[e] = sc2
        w.add_tensor(f"blk.{layer_idx}.{gguf_base}.weight", packed_all)
        w.add_tensor(f"blk.{layer_idx}.{gguf_base}.scale2", scale2_all)
        added_count += 2

    def add_mtp_block(layer_idx: int):
        nonlocal added_count
        print(f"[convert_to_nvfp4] packing native MTP head -> blk.{layer_idx}.* (NVFP4 experts + {a.dense_quant} dense) ...", flush=True)
        gp = f"blk.{layer_idx}."
        lp = "mtp.layers.0."
        # Input fusion (GemmaRMSNorm +1.0 offset; eh_proj = [fc_embedding | fc_hidden] along col dim)
        add_f32(f"{gp}nextn.enorm.weight", st.read_f32("mtp.pre_fc_norm_embedding.weight") + 1.0)
        add_f32(f"{gp}nextn.hnorm.weight", st.read_f32("mtp.pre_fc_norm_hidden.weight") + 1.0)
        fc_emb = st.read_f32("mtp.fc_embedding.weight")
        fc_hid = st.read_f32("mtp.fc_hidden.weight")
        add_dense(f"{gp}nextn.eh_proj.weight", np.concatenate([fc_emb, fc_hid], axis=1))
        # Output HC mixer head
        add_f32(f"{gp}nextn.hc_head_norm.weight", st.read_f32("mtp.hyper_connection_mixer.hc_norm.weight") + 1.0)
        add_dense(f"{gp}nextn.hc_head_down.weight", st.read_f32("mtp.hyper_connection_mixer.input_mix_weight_down.weight"))
        add_dense(f"{gp}nextn.hc_head_up.weight", st.read_f32("mtp.hyper_connection_mixer.input_mix_weight_up.weight"))
        # Hyper connections
        for hc_hf, hc_gg in [("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")]:
            add_f32(f"{gp}{hc_gg}_norm.weight", st.read_f32(f"{lp}{hc_hf}.hc_norm.weight") + 1.0)
            down = st.read_f32(f"{lp}{hc_hf}.input_mix_weight_down.weight")
            inj = st.read_f32(f"{lp}{hc_hf}.block_inject_weight.weight")
            add_dense(f"{gp}{hc_gg}_down_inject.weight", np.concatenate([down, inj], axis=0))
            add_dense(f"{gp}{hc_gg}_up.weight", st.read_f32(f"{lp}{hc_hf}.input_mix_weight_up.weight"))
        # Full QSA attention + indexer
        add_dense(f"{gp}attn_q.weight", st.read_f32(f"{lp}self_attn.q_proj.weight"))
        add_dense(f"{gp}attn_k.weight", st.read_f32(f"{lp}self_attn.k_proj.weight"))
        add_dense(f"{gp}attn_v.weight", st.read_f32(f"{lp}self_attn.v_proj.weight"))
        add_dense(f"{gp}attn_output.weight", st.read_f32(f"{lp}self_attn.o_proj.weight"))
        add_f32(f"{gp}attn_q_norm.weight", st.read_f32(f"{lp}self_attn.q_norm.weight") + 1.0)
        add_f32(f"{gp}attn_k_norm.weight", st.read_f32(f"{lp}self_attn.k_norm.weight") + 1.0)
        iqk = st.read_bf16_u16(f"{lp}self_attn.indexer.index_qk_proj.weight")
        add_bf16_raw(f"{gp}indexer.q_proj.weight", iqk[:512])
        add_bf16_raw(f"{gp}indexer.k_proj.weight", iqk[512:])
        add_f32(f"{gp}indexer.q_norm.weight", st.read_f32(f"{lp}self_attn.indexer.q_layernorm.weight") + 1.0)
        add_f32(f"{gp}indexer.k_norm.weight", st.read_f32(f"{lp}self_attn.indexer.k_layernorm.weight") + 1.0)
        # Router & shared expert
        add_f32(f"{gp}ffn_gate_inp.weight", st.read_f32(f"{lp}mlp.gate.weight"))
        add_f32(f"{gp}ffn_gate_inp_shexp.weight", st.read_f32(f"{lp}mlp.shared_expert_gate.weight").reshape(-1))
        add_dense(f"{gp}ffn_gate_shexp.weight", st.read_f32(f"{lp}mlp.shared_expert.gate_proj.weight"))
        add_dense(f"{gp}ffn_up_shexp.weight", st.read_f32(f"{lp}mlp.shared_expert.up_proj.weight"))
        add_dense(f"{gp}ffn_down_shexp.weight", st.read_f32(f"{lp}mlp.shared_expert.down_proj.weight"))
        # Routed MoE experts -> NVFP4 (handle fused BF16 gate_up_proj/down_proj OR per-expert keys)
        row_bytes_gu = hidden // 2 + hidden // 16
        row_bytes_dn = moe_inter // 2 + moe_inter // 16
        g_packed = np.empty((n_experts, moe_inter, row_bytes_gu), dtype=np.int8)
        u_packed = np.empty((n_experts, moe_inter, row_bytes_gu), dtype=np.int8)
        d_packed = np.empty((n_experts, hidden, row_bytes_dn), dtype=np.int8)
        g_sc2 = np.empty((n_experts,), dtype=np.float32)
        u_sc2 = np.empty((n_experts,), dtype=np.float32)
        d_sc2 = np.empty((n_experts,), dtype=np.float32)
        if st.has(f"{lp}mlp.experts.gate_up_proj"):
            gu_all = st.read_f32(f"{lp}mlp.experts.gate_up_proj")  # [n_experts, 2*moe_inter, hidden]
            dn_all = st.read_f32(f"{lp}mlp.experts.down_proj")     # [n_experts, hidden, moe_inter]
            assert gu_all.shape == (n_experts, 2 * moe_inter, hidden), f"Unexpected MTP gate_up shape {gu_all.shape}"
            assert dn_all.shape == (n_experts, hidden, moe_inter), f"Unexpected MTP down shape {dn_all.shape}"
            for e in range(n_experts):
                nib, sc, sc2 = quantize_nvfp4_matrix(gu_all[e, :moe_inter, :])
                g_packed[e] = pack_nvfp4_expert_planar(nib, sc)
                g_sc2[e] = sc2
                nib, sc, sc2 = quantize_nvfp4_matrix(gu_all[e, moe_inter:, :])
                u_packed[e] = pack_nvfp4_expert_planar(nib, sc)
                u_sc2[e] = sc2
                nib, sc, sc2 = quantize_nvfp4_matrix(dn_all[e])
                d_packed[e] = pack_nvfp4_expert_planar(nib, sc)
                d_sc2[e] = sc2
            del gu_all, dn_all
        else:
            for e in range(n_experts):
                for proj, packed_arr, sc2_arr in [
                    ("gate_proj", g_packed, g_sc2),
                    ("up_proj", u_packed, u_sc2),
                    ("down_proj", d_packed, d_sc2),
                ]:
                    k_base = f"{lp}mlp.experts.{e}.{proj}"
                    if st.has(f"{k_base}.weight_scale"):
                        _, _, nib = st.read_raw(f"{k_base}.weight")
                        _, _, sc = st.read_raw(f"{k_base}.weight_scale")
                        _, _, sc2 = st.read_raw(f"{k_base}.weight_scale_2")
                        packed_arr[e] = pack_nvfp4_expert_planar(nib, sc)
                        sc2_arr[e] = float(sc2.reshape(-1)[0])
                    else:
                        wf = st.read_f32(f"{k_base}.weight")
                        nib, sc, sc2 = quantize_nvfp4_matrix(wf)
                        packed_arr[e] = pack_nvfp4_expert_planar(nib, sc)
                        sc2_arr[e] = sc2
        w.add_tensor(f"{gp}ffn_gate_exps.weight", g_packed)
        w.add_tensor(f"{gp}ffn_gate_exps.scale2", g_sc2)
        w.add_tensor(f"{gp}ffn_up_exps.weight", u_packed)
        w.add_tensor(f"{gp}ffn_up_exps.scale2", u_sc2)
        w.add_tensor(f"{gp}ffn_down_exps.weight", d_packed)
        w.add_tensor(f"{gp}ffn_down_exps.scale2", d_sc2)
        added_count += 6

    if not a.mtp_only:
        # 1. Global tensors
        print("[convert_to_nvfp4] processing embeddings & output_hc ...", flush=True)
        add_dense("token_embd.weight", st.read_f32(f"{prefix}embed_tokens.weight"), quant=(a.embed_quant or a.dense_quant))
        lm_head_key = "lm_head.weight" if st.has("lm_head.weight") else f"{prefix}embed_tokens.weight"
        add_dense("output.weight", st.read_f32(lm_head_key), quant=a.lm_head_quant)
        add_f32("output_hc_norm.weight", st.read_f32(f"{prefix}hyper_connection_mixer.hc_norm.weight") + 1.0)
        add_dense("output_hc_down.weight", st.read_f32(f"{prefix}hyper_connection_mixer.input_mix_weight_down.weight"))
        add_dense("output_hc_up.weight", st.read_f32(f"{prefix}hyper_connection_mixer.input_mix_weight_up.weight"))

        # 2. Layers
        for i in range(n_layers):
            lp = f"{prefix}layers.{i}."
            gp = f"blk.{i}."
            # Hyper connections
            for hc_hf, hc_gg in [("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")]:
                add_f32(f"{gp}{hc_gg}_norm.weight", st.read_f32(f"{lp}{hc_hf}.hc_norm.weight") + 1.0)
                down = st.read_f32(f"{lp}{hc_hf}.input_mix_weight_down.weight")
                inj = st.read_f32(f"{lp}{hc_hf}.block_inject_weight.weight")
                add_dense(f"{gp}{hc_gg}_down_inject.weight", np.concatenate([down, inj], axis=0))
                add_dense(f"{gp}{hc_gg}_up.weight", st.read_f32(f"{lp}{hc_hf}.input_mix_weight_up.weight"))

            # Attention or GDN
            if recurrent_layers[i]:
                qkv = st.read_f32(f"{lp}linear_attn.in_proj_qkv.weight")
                qk_dim = ssm_hk * ssm_state
                q_w, k_w, v_w = qkv[:qk_dim], qkv[qk_dim : 2 * qk_dim], qkv[2 * qk_dim :]
                v_w = reorder_v_heads_axis0(v_w, ssm_hk, ssm_hv)
                z_w = reorder_v_heads_axis0(st.read_f32(f"{lp}linear_attn.in_proj_z.weight"), ssm_hk, ssm_hv)
                add_dense(f"{gp}attn_qkv_gate.weight", np.concatenate([q_w, k_w, v_w, z_w], axis=0))

                out_w = reorder_v_heads_axis1(st.read_f32(f"{lp}linear_attn.out_proj.weight"), ssm_hk, ssm_hv)
                add_dense(f"{gp}ssm_out.weight", out_w)

                b_w = reorder_v_heads_axis0(st.read_f32(f"{lp}linear_attn.in_proj_b.weight"), ssm_hk, ssm_hv)
                a_w = reorder_v_heads_axis0(st.read_f32(f"{lp}linear_attn.in_proj_a.weight"), ssm_hk, ssm_hv)
                add_dense(f"{gp}ssm_beta_alpha.weight", np.concatenate([b_w, a_w], axis=0))

                conv = st.read_f32(f"{lp}linear_attn.conv1d.weight").reshape(-1, ssm_conv)
                c_q, c_k, c_v = conv[:qk_dim], conv[qk_dim : 2 * qk_dim], conv[2 * qk_dim :]
                c_v = reorder_v_heads_axis0(c_v, ssm_hk, ssm_hv)
                add_f32(f"{gp}ssm_conv1d.weight", np.concatenate([c_q, c_k, c_v], axis=0))

                a_log = reorder_v_heads_axis0(st.read_f32(f"{lp}linear_attn.A_log"), ssm_hk, ssm_hv)
                add_f32(f"{gp}ssm_a", -np.exp(a_log))
                add_f32(f"{gp}ssm_dt.bias", reorder_v_heads_axis0(st.read_f32(f"{lp}linear_attn.dt_bias"), ssm_hk, ssm_hv))
                add_f32(f"{gp}ssm_norm.weight", st.read_f32(f"{lp}linear_attn.norm.weight"))
            else:
                add_dense(f"{gp}attn_q.weight", st.read_f32(f"{lp}self_attn.q_proj.weight"))
                add_dense(f"{gp}attn_k.weight", st.read_f32(f"{lp}self_attn.k_proj.weight"))
                add_dense(f"{gp}attn_v.weight", st.read_f32(f"{lp}self_attn.v_proj.weight"))
                add_dense(f"{gp}attn_output.weight", st.read_f32(f"{lp}self_attn.o_proj.weight"))
                add_f32(f"{gp}attn_q_norm.weight", st.read_f32(f"{lp}self_attn.q_norm.weight") + 1.0)
                add_f32(f"{gp}attn_k_norm.weight", st.read_f32(f"{lp}self_attn.k_norm.weight") + 1.0)
                iqk = st.read_bf16_u16(f"{lp}self_attn.indexer.index_qk_proj.weight")
                add_bf16_raw(f"{gp}indexer.q_proj.weight", iqk[:512])
                add_bf16_raw(f"{gp}indexer.k_proj.weight", iqk[512:])
                add_f32(f"{gp}indexer.q_norm.weight", st.read_f32(f"{lp}self_attn.indexer.q_layernorm.weight") + 1.0)
                add_f32(f"{gp}indexer.k_norm.weight", st.read_f32(f"{lp}self_attn.indexer.k_layernorm.weight") + 1.0)

            # PLE layer dense weights
            if i == ple_layer:
                add_f16(f"{gp}ple_conv1d.weight", st.read_f32(f"{lp}ple.conv1d.weight").reshape(-1, 4))
                add_bf16_raw(f"{gp}ple_key.weight", st.read_bf16_u16(f"{lp}ple.key_proj.weight"))
                add_bf16_raw(f"{gp}ple_value.weight", st.read_bf16_u16(f"{lp}ple.value_proj.weight"))
                add_f32(f"{gp}ple_norm_conv.weight", st.read_f32(f"{lp}ple.norm_conv.weight") + 1.0)
                add_f32(f"{gp}ple_norm_key.weight", st.read_f32(f"{lp}ple.norm_key.weight") + 1.0)
                add_f32(f"{gp}ple_norm_query.weight", st.read_f32(f"{lp}ple.norm_query.weight") + 1.0)

            # Router & shared expert
            add_f32(f"{gp}ffn_gate_inp.weight", st.read_f32(f"{lp}mlp.gate.weight"))
            add_f32(f"{gp}ffn_gate_inp_shexp.weight", st.read_f32(f"{lp}mlp.shared_expert_gate.weight").reshape(-1))
            add_dense(f"{gp}ffn_gate_shexp.weight", st.read_f32(f"{lp}mlp.shared_expert.gate_proj.weight"))
            add_dense(f"{gp}ffn_up_shexp.weight", st.read_f32(f"{lp}mlp.shared_expert.up_proj.weight"))
            add_dense(f"{gp}ffn_down_shexp.weight", st.read_f32(f"{lp}mlp.shared_expert.down_proj.weight"))

            # Routed MoE experts (NVFP4!)
            add_nvfp4_experts(i, "gate_proj", "ffn_gate_exps", moe_inter, hidden)
            add_nvfp4_experts(i, "up_proj", "ffn_up_exps", moe_inter, hidden)
            add_nvfp4_experts(i, "down_proj", "ffn_down_exps", hidden, moe_inter)

            if (i + 1) % 8 == 0 or i == n_layers - 1:
                print(f"[convert_to_nvfp4] layer {i + 1}/{n_layers} packed ({added_count}/{shard1_tensors} tensors)", flush=True)


    if include_mtp:
        add_mtp_block(n_layers)

    assert added_count == shard1_tensors, f"Tensor count mismatch: {added_count} != {shard1_tensors}"
    print(f"[convert_to_nvfp4] writing shard 1 -> {out1} ...", flush=True)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    tmp1.rename(out1)
    gc.collect()

    # 3. Shard 2: PLE embedding table
    if a.mtp_only:
        pass
    elif a.reuse_ple_shard:
        if out2.exists() or out2.is_symlink():
            out2.unlink()
        os.symlink(str(a.reuse_ple_shard.resolve()), str(out2))
        print(f"[convert_to_nvfp4] symlinked shard 2 PLE -> {a.reuse_ple_shard}", flush=True)
    else:
        print(f"[convert_to_nvfp4] converting FP8 PLE shards -> Q8_0 shard 2 ({out2}) ...", flush=True)
        ple_scale = float(st.read_f32(f"{prefix}layers.{ple_layer}.ple.ple_embedding.ngram_embedding.weight_scale").reshape(-1)[0])
        # Find all shard_k keys
        shard_ids = sorted(
            int(k.split(".shard_")[1].split(".")[0])
            for k in st.wmap
            if f"{prefix}layers.{ple_layer}.ple.ple_embedding.ngram_embedding.shard_" in k
        )
        total_rows = 0
        for sid in shard_ids:
            _, sh, _ = st.read_raw(f"{prefix}layers.{ple_layer}.ple.ple_embedding.ngram_embedding.shard_{sid}.weight")
            total_rows += sh[0]
        row_q8_bytes = (ple_emb_dim // 32) * 34
        tmp2 = out2.with_name(out2.name + ".partial")
        if tmp2.exists():
            tmp2.unlink()
        w2 = gguf.GGUFWriter(str(tmp2), arch, use_temp_file=False)
        w2.add_custom_alignment(128)
        w2.add_uint16("split.no", 1)
        w2.add_uint16("split.count", 2)
        w2.add_uint32("split.tensors.count", total_tensors)
        # Allocate mmap-backed output tensor directly for streaming write
        ple_q8 = np.empty((total_rows, row_q8_bytes), dtype=np.uint8)
        cursor = 0
        for idx_s, sid in enumerate(shard_ids):
            _, sh, raw_u8 = st.read_raw(f"{prefix}layers.{ple_layer}.ple.ple_embedding.ngram_embedding.shard_{sid}.weight")
            f32 = _E4M3_LUT[raw_u8] * np.float32(ple_scale)
            ple_q8[cursor : cursor + sh[0]] = quantize_q8_0_fast(f32)
            cursor += sh[0]
            if (idx_s + 1) % 32 == 0 or idx_s == len(shard_ids) - 1:
                print(f"  PLE shard {idx_s + 1}/{len(shard_ids)} quantized", flush=True)
        w2.add_tensor("per_layer_token_embd.weight", ple_q8, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        w2.write_header_to_file()
        w2.write_kv_data_to_file()
        w2.write_tensors_to_file(progress=False)
        w2.close()
        tmp2.rename(out2)

    st.close()
    print(f"[convert_to_nvfp4] DONE: {out1} ({out1.stat().st_size / (1024**3):.2f} GiB)", flush=True)


if __name__ == "__main__":
    main()
