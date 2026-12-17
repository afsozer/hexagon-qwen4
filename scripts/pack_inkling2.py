#!/usr/bin/env python3
"""
pack_inkling2.py — Pack Zero-Cool-Mini (Inkling2Loop NVFP4/MXFP8 safetensors) into
compact ARM64 + Hexagon v79 binary format for Honor Magic7 Pro & macOS.

Uses MLX (Apple Silicon GPU) when available for ~15-second dequantize + Q4_g64 pack.

Outputs inside <out_dir>:
  - inkling2_tok.bin        (Q4TOK001 BPE tokenizer, ~3.4 MB)
  - inkling2_embed_bf16.bin (201024 x 2304 BF16 disk-paged embeddings, 883 MiB)
  - inkling2_dense_q4.bin   (Q4DENSE1 container: Q4_g64 attn + Q4_g64 lm_head + BF16/F32 smalls, ~800 MiB)
  - inkling2_experts.bin    (24 x 128 = 3072 experts, Q4_g64 gate/up/down, 4096B-aligned stride 4481024 B, 12.82 GiB)

MIT License.
"""

import base64
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import mlx.core as mx

NVFP4_DENOM = 448.0 * 6.0
H = 2304
INTER = 1152
N_LAYERS = 24
N_EXPERTS = 128
VOCAB = 201024
GS = 64

# Per-expert Q4_g64 sizes:
# gate [1152, 2304]: w=1327104, s=82944, b=82944 -> 1492992 B
# up   [1152, 2304]: 1492992 B
# down [2304, 1152]: 1492992 B
# Total = 4478976 B + 2048 B pad = 4481024 B (exact 1094 * 4096 for O_DIRECT)
EXP_PROJ_W = 1327104
EXP_PROJ_S = 82944
EXP_PROJ_B = 82944
EXP_ONE = EXP_PROJ_W + EXP_PROJ_S + EXP_PROJ_B
EXP_STRIDE = 4481024
EXP_PAD = EXP_STRIDE - 3 * EXP_ONE
assert EXP_STRIDE % 4096 == 0 and EXP_PAD == 2048


def pack_tokenizer(model_dir: Path, out_path: Path):
    toks = {}
    tik_path = model_dir / "tiktoken" / "tokenizer.model"
    if not tik_path.exists():
        tik_path = model_dir / "tiktoken.model"
    with open(tik_path, "rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            b64, rank = line.split()
            toks[int(rank)] = base64.b64decode(b64)
    tc = json.load(open(model_dir / "tokenizer_config.json"))
    for k, v in tc.get("added_tokens_decoder", {}).items():
        toks[int(k)] = v["content"].encode("utf-8")
    max_id = max(toks.keys()) + 1
    with open(out_path, "wb") as f:
        f.write(b"Q4TOK001")
        f.write(struct.pack("<II", max_id, len(toks)))
        for tid in sorted(toks.keys()):
            b = toks[tid]
            f.write(struct.pack("<IH", tid, len(b)))
            f.write(b)
    print(f"[tok] Packed {len(toks)} tokens (max_id={max_id}) -> {out_path} ({out_path.stat().st_size/1e6:.2f} MB)")


def to_bf16_u16(arr: mx.array) -> np.ndarray:
    a = arr.astype(mx.bfloat16)
    mx.eval(a)
    return np.asarray(a.view(mx.uint16), dtype=np.uint16)


def to_f32_np(arr: mx.array) -> np.ndarray:
    a = arr.astype(mx.float32)
    mx.eval(a)
    return np.asarray(a, dtype=np.float32)


def quant_q4_g64(w: mx.array):
    """Quantize 2D [M, K] (K%64==0) into MLX affine Q4_g64 (u32 w, bf16 s, bf16 b)."""
    wq, sc, bi = mx.quantize(w.astype(mx.bfloat16), group_size=GS, bits=4, mode="affine")
    mx.eval(wq, sc, bi)
    return (
        np.asarray(wq, dtype=np.uint32),
        np.asarray(sc.astype(mx.bfloat16).view(mx.uint16), dtype=np.uint16),
        np.asarray(bi.astype(mx.bfloat16).view(mx.uint16), dtype=np.uint16),
    )


class SafetensorsReader:
    def __init__(self, path: Path):
        self.path = path
        self.f = open(path, "rb")
        hlen = struct.unpack("<Q", self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(hlen))
        self.hdr.pop("__metadata__", None)
        self.data_off = 8 + hlen

    def has(self, name: str) -> bool:
        return name in self.hdr

    def read_mx(self, name: str) -> mx.array:
        meta = self.hdr[name]
        s0, s1 = meta["data_offsets"]
        self.f.seek(self.data_off + s0)
        raw = self.f.read(s1 - s0)
        dt = meta["dtype"]
        sh = meta["shape"]
        if dt == "BF16":
            u = np.frombuffer(raw, dtype=np.uint16).reshape(sh)
            return mx.array(u).view(mx.bfloat16)
        elif dt == "F32":
            return mx.array(np.frombuffer(raw, dtype=np.float32).reshape(sh))
        elif dt == "U8":
            return mx.array(np.frombuffer(raw, dtype=np.uint8).reshape(sh))
        elif dt == "F8_E4M3":
            # Read raw bytes as uint8 (MLX nvfp4/mxfp8 dequantize expects uint8 carrier!)
            return mx.array(np.frombuffer(raw, dtype=np.uint8).reshape(sh))
        else:
            raise ValueError(f"Unsupported dtype {dt} for {name}")

    def close(self):
        self.f.close()


def dequant_expert_batch(w_u8: mx.array, sc_u8: mx.array, amax: mx.array | None, denom: mx.array | None) -> mx.array:
    """Dequantize a chunk of experts [E_sub, M, ...] from NVFP4 or MXFP8 -> BF16 [E_sub, M, K]."""
    w_u32 = w_u8.view(mx.uint32)
    if amax is not None:
        # NVFP4: group_size=16, bits=4, plus per-expert tensor scale = amax / denom
        f = mx.dequantize(w_u32, sc_u8, group_size=16, bits=4, mode="nvfp4", dtype=mx.float32)
        tscale = (amax.astype(mx.float32) / denom.astype(mx.float32)).reshape(-1, 1, 1)
        return (f * tscale).astype(mx.bfloat16)
    else:
        # MXFP8: group_size=32, bits=8
        return mx.dequantize(w_u32, sc_u8, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)


def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <Zero-Cool-Mini_dir> <out_dir> [--skip-experts]")
        sys.exit(1)
    model_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    skip_experts = "--skip-experts" in sys.argv
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    cfg = json.load(open(model_dir / "config.json"))
    tc = cfg["text_config"]
    local_ids = set(tc["local_layer_ids"])
    core_start = tc["loop_config"]["core_start"]
    core_end = tc["loop_config"]["core_end"]

    # 1. Tokenizer
    pack_tokenizer(model_dir, out_dir / "inkling2_tok.bin")

    st = SafetensorsReader(model_dir / "model-00001-of-00001.safetensors")

    # 2. Disk-paged BF16 embeddings
    emb_path = out_dir / "inkling2_embed_bf16.bin"
    print(f"[embed] Writing {emb_path} ...")
    emb = to_bf16_u16(st.read_mx("model.llm.embed.weight"))
    assert emb.shape == (VOCAB, H), f"embed shape {emb.shape}"
    emb.tofile(emb_path)
    del emb
    print(f"[embed] Done ({emb_path.stat().st_size / (1024**2):.1f} MiB)")

    # 3. Dense container (Q4DENSE1)
    dense_tensors = []  # list of (name, bytes_obj, shape, dtype_str)

    def add_raw(name: str, np_arr: np.ndarray, dtype_str: str):
        arr = np.ascontiguousarray(np_arr)
        dense_tensors.append((name, arr.tobytes(), list(arr.shape), dtype_str))

    def add_q4(prefix: str, w_mx: mx.array):
        wq, sc, bi = quant_q4_g64(w_mx)
        add_raw(prefix + ".weight", wq, "U32")
        add_raw(prefix + ".scales", sc, "BF16")
        add_raw(prefix + ".biases", bi, "BF16")

    print("[dense] Packing norms, attn_res, loop queries, and 24 layers...")
    add_raw("embed_norm.weight", to_f32_np(st.read_mx("model.llm.embed_norm.weight")), "F32")
    add_raw("norm.weight", to_f32_np(st.read_mx("model.llm.norm.weight")), "F32")
    add_raw("attn_res.output_query", to_f32_np(st.read_mx("model.llm.attn_res.output_query")).reshape(H), "F32")

    # Loop message queries [12 core layers x 4 x H]
    lq = to_f32_np(st.read_mx("model.llm.middle_cycle_cross_pass_queries"))     # [24, H]
    lkv = to_f32_np(st.read_mx("model.llm.middle_cycle_cross_pass_kv_queries")) # [24, H]

    for l in range(N_LAYERS):
        p = f"model.llm.layers.{l}."
        is_swa = l in local_ids
        if l > 0:
            aq = to_f32_np(st.read_mx(f"model.llm.attn_res.attn_queries.{l - 1}")).reshape(-1, H)
            add_raw(f"L{l}.attn_res_q", aq, "F32")
        mq = to_f32_np(st.read_mx(f"model.llm.attn_res.mlp_queries.{l}")).reshape(H)
        add_raw(f"L{l}.mlp_res_q", mq, "F32")

        if core_start <= l < core_end:
            ci = l - core_start
            # order: attn(q), k, v, mlp
            m_q = np.stack([lq[2 * ci], lkv[2 * ci], lkv[2 * ci + 1], lq[2 * ci + 1]], axis=0)
            add_raw(f"L{l}.loop_msg_q", m_q, "F32")
            # Loop controllers: 4 inputs (attn, k, v, mlp)
            # Store down [4, 64, 4608] (F16 or BF16), gain [4, 2304, 64] (BF16), forget [4, 2304, 64] (BF16)
            downs, gains, forgets = [], [], []
            for nm in ("attn", "k", "v", "mlp"):
                downs.append(to_bf16_u16(st.read_mx(f"{p}controllers.{nm}.down_weight")))
                gains.append(to_bf16_u16(st.read_mx(f"{p}controllers.{nm}.gain_weight")))
                forgets.append(to_bf16_u16(st.read_mx(f"{p}controllers.{nm}.forget_weight")))
            add_raw(f"L{l}.loop_down", np.stack(downs, axis=0), "BF16")
            add_raw(f"L{l}.loop_gain", np.stack(gains, axis=0), "BF16")
            add_raw(f"L{l}.loop_forget", np.stack(forgets, axis=0), "BF16")

        # Attention Q4 projections (every row dim % 32 == 0, in_dim % 64 == 0!)
        # Keep sink [24, 2304] and dynamic conv weight_proj [32, 2304] in BF16 (tiny, exact)
        add_q4(f"L{l}.wq", st.read_mx(f"{p}attn.wq_du.weight"))           # [3072, 2304]
        add_q4(f"L{l}.wk", st.read_mx(f"{p}attn.wk_dv.weight"))           # [1024, 2304]
        add_q4(f"L{l}.wv", st.read_mx(f"{p}attn.wv_dv.weight"))           # [1024, 2304]
        add_q4(f"L{l}.wr", st.read_mx(f"{p}attn.wr_du.weight"))           # [384, 2304]
        add_q4(f"L{l}.wgate", st.read_mx(f"{p}attn.gate_attn.weight"))    # [3072, 2304]
        add_q4(f"L{l}.wo", st.read_mx(f"{p}attn.wo_ud.weight"))           # [2304, 3072]
        add_raw(f"L{l}.wsink", to_bf16_u16(st.read_mx(f"{p}attn.attn_sink_proj.weight")), "BF16")

        if is_swa:
            add_raw(f"L{l}.attn_norm", to_f32_np(st.read_mx(f"{p}attn_norm.weight")), "F32")
            add_raw(f"L{l}.k_conv", to_f32_np(st.read_mx(f"{p}attn.k_sconv.weight")).reshape(1024, 4), "F32")
            add_raw(f"L{l}.v_conv", to_f32_np(st.read_mx(f"{p}attn.v_sconv.weight")).reshape(1024, 4), "F32")
        else:
            for nm in ("q", "k", "v"):
                add_raw(f"L{l}.{nm}_norm", to_f32_np(st.read_mx(f"{p}{nm}_input_norm.weight")), "F32")
            add_raw(f"L{l}.k_dconv_w", to_bf16_u16(st.read_mx(f"{p}attn.k_sconv.weight_proj")), "BF16")
            add_raw(f"L{l}.v_dconv_w", to_bf16_u16(st.read_mx(f"{p}attn.v_sconv.weight_proj")), "BF16")
            add_raw(f"L{l}.k_static", to_f32_np(st.read_mx(f"{p}attn.k_sconv.static_w")), "F32")
            add_raw(f"L{l}.v_static", to_f32_np(st.read_mx(f"{p}attn.v_sconv.static_w")), "F32")

        add_raw(f"L{l}.q_scale", to_f32_np(st.read_mx(f"{p}attn.q_l2_clip.scale")), "F32")
        add_raw(f"L{l}.r_scale", to_f32_np(st.read_mx(f"{p}attn.rel_l2_clip.scale")), "F32")
        add_raw(f"L{l}.rel_proj", to_f32_np(st.read_mx(f"{p}attn.rel_logits_proj.proj")), "F32")
        add_raw(f"L{l}.attn_conv", to_f32_np(st.read_mx(f"{p}attn_sconv.weight")).reshape(H, 4), "F32")
        add_raw(f"L{l}.mlp_conv", to_f32_np(st.read_mx(f"{p}mlp_sconv.weight")).reshape(H, 4), "F32")
        add_raw(f"L{l}.mlp_norm", to_f32_np(st.read_mx(f"{p}mlp_norm.weight")), "F32")
        add_raw(f"L{l}.router_w", to_bf16_u16(st.read_mx(f"{p}mlp.gate.weight")), "BF16")
        add_raw(f"L{l}.router_b", to_f32_np(st.read_mx(f"{p}mlp.gate.bias")), "F32")

    print("[dense] Quantizing lm_head [201024, 2304] -> Q4_g64...")
    add_q4("lm_head", st.read_mx("model.llm.unembed.weight"))

    # Write Q4DENSE1 binary with 64-byte aligned tensor offsets
    dense_path = out_dir / "inkling2_dense_q4.bin"
    meta_list = []
    cur = 0
    for name, raw, shape, dt in dense_tensors:
        cur = (cur + 63) & ~63
        meta_list.append({"name": name, "offset": cur, "size": len(raw), "shape": shape, "dtype": dt})
        cur += len(raw)
    js_bytes = json.dumps(meta_list, separators=(",", ":")).encode("utf-8")
    # Pad header so data starts at 4096-byte boundary
    data_start = (16 + len(js_bytes) + 4095) & ~4095
    pad_hdr = data_start - (16 + len(js_bytes))
    js_padded = js_bytes + (b" " * pad_hdr)
    # Shift offsets to be absolute file offsets (same convention as Q4DENSE1!)
    meta_abs = []
    cur = data_start
    for name, raw, shape, dt in dense_tensors:
        cur = (cur + 63) & ~63
        meta_abs.append({"name": name, "offset": cur, "size": len(raw), "shape": shape, "dtype": dt})
        cur += len(raw)
    js_final = json.dumps(meta_abs, separators=(",", ":")).encode("utf-8")
    data_start = (16 + len(js_final) + 4095) & ~4095
    # Recompute exact absolute offsets with final data_start
    meta_abs = []
    cur = data_start
    for name, raw, shape, dt in dense_tensors:
        cur = (cur + 63) & ~63
        meta_abs.append({"name": name, "offset": cur, "size": len(raw), "shape": shape, "dtype": dt})
        cur += len(raw)
    js_final = json.dumps(meta_abs, separators=(",", ":")).encode("utf-8")
    assert 16 + len(js_final) <= data_start
    js_final = js_final + b" " * (data_start - 16 - len(js_final))

    with open(dense_path, "wb") as f:
        f.write(b"Q4DENSE1")
        f.write(struct.pack("<Q", len(js_final)))
        f.write(js_final)
        for (_, raw, _, _), m in zip(dense_tensors, meta_abs):
            pos = f.tell()
            if pos < m["offset"]:
                f.write(b"\x00" * (m["offset"] - pos))
            f.write(raw)
    print(f"[dense] Wrote {len(dense_tensors)} tensors -> {dense_path} ({dense_path.stat().st_size / (1024**2):.1f} MiB)")

    if not skip_experts:
        exp_path = out_dir / "inkling2_experts.bin"
        print(f"[experts] Packing {N_LAYERS} x {N_EXPERTS} = {N_LAYERS*N_EXPERTS} experts -> {exp_path} (12.82 GiB)...")
        zero_pad = b"\x00" * EXP_PAD
        with open(exp_path, "wb") as ef:
            for l in range(N_LAYERS):
                tl0 = time.perf_counter()
                p = f"model.llm.layers.{l}.mlp.experts."
                is_nvfp4 = st.has(p + "w13_weight_amax")
                w13_raw = st.read_mx(p + "w13_weight")
                s13_raw = st.read_mx(p + "w13_weight_scale")
                a13 = st.read_mx(p + "w13_weight_amax") if is_nvfp4 else None
                d13 = st.read_mx(p + "w13_weight_outer_scale_denominator") if is_nvfp4 else None

                w2_raw = st.read_mx(p + "w2_weight")
                s2_raw = st.read_mx(p + "w2_weight_scale")
                a2 = st.read_mx(p + "w2_weight_amax") if is_nvfp4 else None
                d2 = st.read_mx(p + "w2_weight_outer_scale_denominator") if is_nvfp4 else None

                # Process in chunks of 32 experts to keep GPU memory tight (<1.5 GB)
                for e0 in range(0, N_EXPERTS, 32):
                    e1 = min(e0 + 32, N_EXPERTS)
                    w13_f = dequant_expert_batch(
                        w13_raw[e0:e1], s13_raw[e0:e1],
                        a13[e0:e1] if a13 is not None else None, d13
                    )  # [C, 2304, 2304], interleaved [gate0, up0, gate1, up1, ...]
                    w2_f = dequant_expert_batch(
                        w2_raw[e0:e1], s2_raw[e0:e1],
                        a2[e0:e1] if a2 is not None else None, d2
                    )  # [C, 2304, 1152]

                    wg_f = w13_f[:, 0::2, :]  # [C, 1152, 2304]
                    wu_f = w13_f[:, 1::2, :]  # [C, 1152, 2304]

                    wg_q, wg_s, wg_b = mx.quantize(wg_f, group_size=GS, bits=4, mode="affine")
                    wu_q, wu_s, wu_b = mx.quantize(wu_f, group_size=GS, bits=4, mode="affine")
                    wd_q, wd_s, wd_b = mx.quantize(w2_f, group_size=GS, bits=4, mode="affine")
                    mx.eval(wg_q, wg_s, wg_b, wu_q, wu_s, wu_b, wd_q, wd_s, wd_b)

                    wg_qn = np.asarray(wg_q, dtype=np.uint32)
                    wg_sn = np.asarray(wg_s.astype(mx.bfloat16).view(mx.uint16), dtype=np.uint16)
                    wg_bn = np.asarray(wg_b.astype(mx.bfloat16).view(mx.uint16), dtype=np.uint16)
                    wu_qn = np.asarray(wu_q, dtype=np.uint32)
                    wu_sn = np.asarray(wu_s.astype(mx.bfloat16).view(mx.uint16), dtype=np.uint16)
                    wu_bn = np.asarray(wu_b.astype(mx.bfloat16).view(mx.uint16), dtype=np.uint16)
                    wd_qn = np.asarray(wd_q, dtype=np.uint32)
                    wd_sn = np.asarray(wd_s.astype(mx.bfloat16).view(mx.uint16), dtype=np.uint16)
                    wd_bn = np.asarray(wd_b.astype(mx.bfloat16).view(mx.uint16), dtype=np.uint16)

                    for ci in range(e1 - e0):
                        ef.write(wg_qn[ci].tobytes()); ef.write(wg_sn[ci].tobytes()); ef.write(wg_bn[ci].tobytes())
                        ef.write(wu_qn[ci].tobytes()); ef.write(wu_sn[ci].tobytes()); ef.write(wu_bn[ci].tobytes())
                        ef.write(wd_qn[ci].tobytes()); ef.write(wd_sn[ci].tobytes()); ef.write(wd_bn[ci].tobytes())
                        ef.write(zero_pad)

                print(f"  layer {l:2d}/23 ({'NVFP4' if is_nvfp4 else 'MXFP8'}) packed in {time.perf_counter()-tl0:.2f}s")

    st.close()
    print(f"[pack_inkling2] ALL DONE in {time.perf_counter()-t_start:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
