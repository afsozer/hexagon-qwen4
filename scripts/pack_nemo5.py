#!/usr/bin/env python3
"""
pack_nemo5.py — Pack Mistral 5 Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview)
into bare-metal ARM64 + Hexagon v79 Tile32 DMA binary format (zero PyTorch/MLX deps).

Outputs inside <out_dir>:
  - nemo5_tok.bin        (Q4TOK001 Tekken v15 tokenizer, 262,144 vocab)
  - nemo5_embed_bf16.bin (262,144 x 3,072 BF16 disk-paged embeddings, 1.50 GiB)
  - nemo5_dense_q4.bin   (Q4DENSE1 container: Q4_g64 Tile32-ready dense backbone +
                          Q8_g64 768-dim latent down/up + BF16 router/decay_beta/indexer +
                          Q4_g64 262K lm_head + F32 norms/wide_residual scalars, ~2.25 GiB)
  - nemo5_exp_map.bin    (compact descriptor table consumed by pack_nemo5_experts C tool
                          to build 44.625 GiB bit-exact W1 + column-major W2_col experts)

MIT License.
"""
import argparse
import base64
import concurrent.futures
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
DIM = 3072
FFN_DIM = 12288
LATENT_DIM = 768
EXP_HIDDEN = 4096
N_EXPERTS = 512
VOCAB = 262144
GS = 64

# 40 fused blocks parsed from the 72-char hybrid_layer_pattern:
# Each entry: (block_idx, mixer_sublayer, mixer_kind 'M'|'*', ffn_sublayer_or_-1, ffn_kind ' '|'-'|'E')
def parse_blocks():
    blocks = []
    i = 0
    bidx = 0
    n = len(PATTERN)
    while i < n:
        ch = PATTERN[i]
        assert ch in ("M", "*"), f"Unexpected pattern char {ch} at {i}"
        mixer_sub = i
        i += 1
        ffn_sub = -1
        ffn_kind = " "
        if i < n and PATTERN[i] in ("-", "E"):
            ffn_kind = PATTERN[i]
            # Note: for 'E', all MoE tensors live under layers.{mixer_sub}.*; layers.{i}.* is empty!
            # For '-', dense FFN tensors live under layers.{i}.ffn.ffn.*
            ffn_sub = i if ffn_kind == "-" else mixer_sub
            i += 1
        blocks.append((bidx, mixer_sub, ch, ffn_sub, ffn_kind))
        bidx += 1
    assert len(blocks) == 40
    assert sum(1 for b in blocks if b[2] == "M") == 32
    assert sum(1 for b in blocks if b[2] == "*") == 8
    assert sum(1 for b in blocks if b[4] == "-") == 4
    assert sum(1 for b in blocks if b[4] == "E") == 28
    return blocks


class MultiSafetensors:
    def __init__(self, raw_dir: Path):
        self.raw_dir = raw_dir
        idx = json.loads((raw_dir / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))
        self.weight_map = idx["weight_map"]
        self.shards = {}
        self.shard_list = sorted(set(self.weight_map.values()))
        self.shard_to_id = {s: i for i, s in enumerate(self.shard_list)}
        for s in self.shard_list:
            p = raw_dir / s
            if not p.is_file():
                raise FileNotFoundError(f"Missing shard: {p}")
            f = open(p, "rb")
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            hdr.pop("__metadata__", None)
            self.shards[s] = (f, 8 + hlen, hdr)

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def meta(self, name: str):
        s = self.weight_map[name]
        _, data_off, hdr = self.shards[s]
        m = hdr[name]
        s0, s1 = m["data_offsets"]
        return s, self.shard_to_id[s], data_off + s0, s1 - s0, m["dtype"], m["shape"]

    def read_raw(self, name: str):
        s = self.weight_map[name]
        f, data_off, hdr = self.shards[s]
        m = hdr[name]
        s0, s1 = m["data_offsets"]
        f.seek(data_off + s0)
        return f.read(s1 - s0), m["dtype"], m["shape"]

    def read_f32(self, name: str) -> np.ndarray:
        raw, dt, sh = self.read_raw(name)
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(sh).copy()
        elif dt == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(sh)
            u32 = u16.astype(np.uint32) << 16
            return u32.view(np.float32)
        elif dt == "F16":
            return np.frombuffer(raw, dtype=np.float16).reshape(sh).astype(np.float32)
        else:
            raise ValueError(f"Unexpected dtype {dt} for {name}")

    def read_bf16_u16(self, name: str) -> np.ndarray:
        raw, dt, sh = self.read_raw(name)
        if dt == "BF16":
            return np.frombuffer(raw, dtype=np.uint16).reshape(sh).copy()
        f = self.read_f32(name)
        return f32_to_bf16_u16(f)

    def close(self):
        for f, _, _ in self.shards.values():
            f.close()


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    u = u + 0x7FFF + ((u >> 16) & 1)
    return (u >> 16).astype(np.uint16)


def quant_q4_g64_np(w_f32: np.ndarray):
    """Exact affine Q4_g64 packing matching hexagon-qwen4 / Q4_Tile32:
       w_q: uint32 [M, K/8] (8 nibbles/u32, low nibble first),
       s: uint16 BF16 [M, K/64], b: uint16 BF16 [M, K/64].
    """
    M, K = w_f32.shape
    assert K % GS == 0, f"K={K} not divisible by {GS}"
    ng = K // GS
    x = w_f32.reshape(M, ng, GS)
    xmin = x.min(axis=2, keepdims=True)
    xmax = x.max(axis=2, keepdims=True)
    scale = (xmax - xmin) / 15.0
    inv = np.where(scale > 1e-12, 1.0 / np.where(scale > 1e-12, scale, 1.0), 0.0)
    q = np.rint((x - xmin) * inv).clip(0, 15).astype(np.uint8)
    # Pack 8 consecutive nibbles into little-endian uint32
    q8 = q.reshape(M, K // 8, 8).astype(np.uint32)
    w_u32 = (
        q8[:, :, 0]
        | (q8[:, :, 1] << 4)
        | (q8[:, :, 2] << 8)
        | (q8[:, :, 3] << 12)
        | (q8[:, :, 4] << 16)
        | (q8[:, :, 5] << 20)
        | (q8[:, :, 6] << 24)
        | (q8[:, :, 7] << 28)
    )
    s_bf16 = f32_to_bf16_u16(scale[:, :, 0])
    b_bf16 = f32_to_bf16_u16(xmin[:, :, 0])
    return np.ascontiguousarray(w_u32, dtype=np.uint32), np.ascontiguousarray(s_bf16), np.ascontiguousarray(b_bf16)


def quant_q8_g64_np(w_f32: np.ndarray):
    """Symmetric signed INT8 g64 packing for 768-dim latent bottleneck (zero-bias, high precision):
       w_q: int8 [M, K], s: uint16 BF16 [M, K/64].
    """
    M, K = w_f32.shape
    assert K % GS == 0
    ng = K // GS
    x = w_f32.reshape(M, ng, GS)
    amax = np.max(np.abs(x), axis=2, keepdims=True)
    scale = amax / 127.0
    inv = np.where(scale > 1e-12, 1.0 / np.where(scale > 1e-12, scale, 1.0), 0.0)
    q = np.rint(x * inv).clip(-127, 127).astype(np.int8).reshape(M, K)
    s_bf16 = f32_to_bf16_u16(scale[:, :, 0])
    return np.ascontiguousarray(q, dtype=np.int8), np.ascontiguousarray(s_bf16, dtype=np.uint16)


def quant_q4_chunked(w_f32: np.ndarray, chunk_rows: int = 4096):
    M, K = w_f32.shape
    ng = K // GS
    w_out = np.empty((M, K // 8), dtype=np.uint32)
    s_out = np.empty((M, ng), dtype=np.uint16)
    b_out = np.empty((M, ng), dtype=np.uint16)

    def _work(r0):
        r1 = min(M, r0 + chunk_rows)
        wq, sb, bb = quant_q4_g64_np(w_f32[r0:r1])
        w_out[r0:r1] = wq
        s_out[r0:r1] = sb
        b_out[r0:r1] = bb

    starts = list(range(0, M, chunk_rows))
    if len(starts) == 1:
        _work(0)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(starts))) as ex:
            list(ex.map(_work, starts))
    return w_out, s_out, b_out


def pack_tokenizer(raw_dir: Path, out_path: Path):
    t0 = time.monotonic()
    tk = json.loads((raw_dir / "tekken.json").read_text(encoding="utf-8"))
    cfg = tk["config"]
    n_special = int(cfg["default_num_special_tokens"])
    vocab_size = int(cfg["default_vocab_size"])
    assert vocab_size == VOCAB and n_special == 1000

    toks = {}
    for st in tk["special_tokens"]:
        r = int(st["rank"])
        toks[r] = st["token_str"].encode("utf-8")
    for item in tk["vocab"]:
        r = int(item["rank"])
        tid = n_special + r
        if tid < vocab_size:
            toks[tid] = base64.b64decode(item["token_bytes"])

    with open(out_path, "wb") as f:
        f.write(b"Q4TOK001")
        f.write(struct.pack("<II", vocab_size, len(toks)))
        for tid in range(vocab_size):
            b = toks.get(tid, b"")
            f.write(struct.pack("<IH", tid, len(b)))
            if b:
                f.write(b)
    print(f"[tok] Packed {len(toks)}/{vocab_size} Tekken v15 tokens -> {out_path.name} ({out_path.stat().st_size/1e6:.2f} MB, {time.monotonic()-t0:.1f}s)", flush=True)


def write_q4dense_container(entries: list, out_path: Path):
    """Write Q4DENSE1 container matching hexagon-qwen4 / inkling2_engine.c:
       Header: magic[8]="Q4DENSE1", uint32 count, uint32 pad
       Table:  count x (char name[96], uint64 offset, uint64 size) — each payload 64-byte aligned
    """
    count = len(entries)
    hdr_bytes = 16 + count * (96 + 16)
    cur = (hdr_bytes + 63) & ~63
    offsets = []
    for name, data in entries:
        nbytes = data.nbytes
        offsets.append((name, cur, nbytes, data))
        cur = (cur + nbytes + 63) & ~63

    with open(out_path, "wb") as f:
        f.write(b"Q4DENSE1")
        f.write(struct.pack("<II", count, 0))
        for name, off, sz, _ in offsets:
            nb = name.encode("utf-8")
            assert len(nb) < 96, f"Tensor name too long: {name}"
            f.write(nb + b"\x00" * (96 - len(nb)))
            f.write(struct.pack("<QQ", off, sz))
        pos = f.tell()
        for name, off, sz, data in offsets:
            if off > pos:
                f.write(b"\x00" * (off - pos))
            raw = data.tobytes()
            f.write(raw)
            pos = off + len(raw)
    print(f"[dense] Wrote {count} tensors -> {out_path.name} ({out_path.stat().st_size/(1024**3):.3f} GiB)", flush=True)


def write_expert_map(st: MultiSafetensors, blocks: list, out_path: Path):
    """Write binary map of (shard_id, w1_off, w1s_off, w2_off, w2s_off) for all 28 x 512 = 14,336 experts."""
    moe_blocks = [b for b in blocks if b[4] == "E"]
    assert len(moe_blocks) == 28
    with open(out_path, "wb") as f:
        f.write(b"N5EXMAP1")
        f.write(struct.pack("<III", len(moe_blocks), N_EXPERTS, len(st.shard_list)))
        for s in st.shard_list:
            sb = s.encode("utf-8")
            f.write(struct.pack("<H", len(sb)) + sb)
        for mi, (bidx, msub, mkind, fsub, fkind) in enumerate(moe_blocks):
            for e in range(N_EXPERTS):
                base = f"layers.{msub}.experts.{e}"
                _, s_w1, o_w1, sz_w1, dt_w1, sh_w1 = st.meta(f"{base}.w1.weight")
                _, s_w1s, o_w1s, sz_w1s, dt_w1s, sh_w1s = st.meta(f"{base}.w1.weight_scale")
                _, s_w2, o_w2, sz_w2, dt_w2, sh_w2 = st.meta(f"{base}.w2.weight")
                _, s_w2s, o_w2s, sz_w2s, dt_w2s, sh_w2s = st.meta(f"{base}.w2.weight_scale")
                assert sz_w1 == 4096 * 384 and sz_w1s == 4096 * 24, f"Bad w1 shape {sh_w1}/{sh_w1s}"
                assert sz_w2 == 768 * 2048 and sz_w2s == 768 * 128, f"Bad w2 shape {sh_w2}/{sh_w2s}"
                assert dt_w1 == "U8" and dt_w1s == "U8" and dt_w2 == "U8" and dt_w2s == "U8"
                f.write(struct.pack("<IIIIQQQQ", s_w1, s_w1s, s_w2, s_w2s, o_w1, o_w1s, o_w2, o_w2s))
    print(f"[expmap] Wrote 28 x 512 = 14,336 expert descriptors -> {out_path.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="Directory with NemoChonk raw safetensors + tekken.json")
    ap.add_argument("--out", required=True, help="Output directory for packed nemo5 files")
    ap.add_argument("--tok-only", action="store_true")
    ap.add_argument("--skip-embed", action="store_true")
    ap.add_argument("--skip-dense", action="store_true")
    args = ap.parse_args()

    raw_dir = Path(args.raw)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    pack_tokenizer(raw_dir, out_dir / "nemo5_tok.bin")
    if args.tok_only:
        return

    blocks = parse_blocks()
    st = MultiSafetensors(raw_dir)
    try:
        # 1. Expert descriptor map (for C ultra-fast packer)
        write_expert_map(st, blocks, out_dir / "nemo5_exp_map.bin")

        # 2. Disk-paged BF16 embeddings (1.50 GiB, zero RAM)
        emb_path = out_dir / "nemo5_embed_bf16.bin"
        if not args.skip_embed:
            t0 = time.monotonic()
            raw, dt, sh = st.read_raw("tok_embeddings.weight")
            assert dt == "BF16" and sh == [VOCAB, DIM], f"Unexpected embed: {dt} {sh}"
            emb_path.write_bytes(raw)
            print(f"[embed] Wrote {sh} BF16 -> {emb_path.name} ({len(raw)/(1024**3):.3f} GiB, {time.monotonic()-t0:.1f}s)", flush=True)

        if args.skip_dense:
            return

        # 3. Dense backbone + lm_head into Q4DENSE1
        t0 = time.monotonic()
        entries = []

        def add_q4(prefix: str, mat_f32: np.ndarray):
            wq, s, b = quant_q4_chunked(mat_f32)
            entries.append((f"{prefix}.w", wq))
            entries.append((f"{prefix}.s", s))
            entries.append((f"{prefix}.b", b))

        def add_q8(prefix: str, mat_f32: np.ndarray):
            wq, s = quant_q8_g64_np(mat_f32)
            entries.append((f"{prefix}.w", wq))
            entries.append((f"{prefix}.s", s))

        def add_f32(name: str, arr: np.ndarray):
            entries.append((name, np.ascontiguousarray(arr, dtype=np.float32)))

        def add_bf16(name: str, arr_u16: np.ndarray):
            entries.append((name, np.ascontiguousarray(arr_u16, dtype=np.uint16)))

        for bidx, msub, mkind, fsub, fkind in blocks:
            bt0 = time.monotonic()
            # Wide residual attention connection + norm
            add_f32(f"b{bidx}.att_r", st.read_f32(f"layers.{msub}.attention_connection.reader.read_logit"))
            add_f32(f"b{bidx}.att_w", st.read_f32(f"layers.{msub}.attention_connection.writer.write_logit"))
            add_f32(f"b{bidx}.att_ret", st.read_f32(f"layers.{msub}.attention_connection.writer.discount.retention_logit"))
            add_f32(f"b{bidx}.att_norm", st.read_f32(f"layers.{msub}.attention_norm.weight"))

            if mkind == "M":
                # 32x GDP: fused wqkv_gate [18432, 3072] + wo [3072, 1536]
                wq = st.read_f32(f"layers.{msub}.attention.wq.weight")
                wk = st.read_f32(f"layers.{msub}.attention.wk.weight")
                wv = st.read_f32(f"layers.{msub}.attention.wv.weight")
                wg = st.read_f32(f"layers.{msub}.attention.wo_gate.weight")
                wqkvg = np.concatenate([wq, wk, wv, wg], axis=0)
                assert wqkvg.shape == (18432, DIM)
                add_q4(f"b{bidx}.gdp_qkvg", wqkvg)
                del wq, wk, wv, wg, wqkvg

                wo = st.read_f32(f"layers.{msub}.attention.wo.weight")
                assert wo.shape == (DIM, 1536)
                add_q4(f"b{bidx}.gdp_wo", wo)
                del wo

                # Small GDP params stay exact (BF16 / F32)
                wd = st.read_bf16_u16(f"layers.{msub}.attention.w_decay.weight")
                wb = st.read_bf16_u16(f"layers.{msub}.attention.w_beta.weight")
                wdb = np.concatenate([wd, wb], axis=0)
                assert wdb.shape == (96, DIM)
                add_bf16(f"b{bidx}.gdp_db", wdb)

                qc = st.read_f32(f"layers.{msub}.attention.q_conv1d.weight").reshape(3072, 4)
                kc = st.read_f32(f"layers.{msub}.attention.k_conv1d.weight").reshape(9216, 4)
                vc = st.read_f32(f"layers.{msub}.attention.v_conv1d.weight").reshape(4608, 4)
                add_f32(f"b{bidx}.gdp_conv", np.concatenate([qc, kc, vc], axis=0))
                add_f32(f"b{bidx}.gdp_alog", st.read_f32(f"layers.{msub}.attention.decay.A_log"))
                add_f32(f"b{bidx}.gdp_dtbias", st.read_f32(f"layers.{msub}.attention.decay.dt_bias"))
                add_f32(f"b{bidx}.gdp_onorm", st.read_f32(f"layers.{msub}.attention.o_norm.weight"))
            else:
                # 8x Sparse MQA + DSA Indexer
                wq = st.read_f32(f"layers.{msub}.attention.wq.weight")
                wk = st.read_f32(f"layers.{msub}.attention.wk.weight")
                wv = st.read_f32(f"layers.{msub}.attention.wv.weight")
                wqkv = np.concatenate([wq, wk, wv], axis=0)
                assert wqkv.shape == (4608, DIM)
                add_q4(f"b{bidx}.dsa_qkv", wqkv)
                del wq, wk, wv, wqkv

                wo = st.read_f32(f"layers.{msub}.attention.wo.weight")
                assert wo.shape == (DIM, 4096)
                add_q4(f"b{bidx}.dsa_wo", wo)
                del wo

                # DSA Lightning Indexer (tiny: ~3.9 MiB/layer in BF16 -> keep exact BF16/F32!)
                add_f32(f"b{bidx}.idx_qn_w", st.read_f32(f"layers.{msub}.attention.indexer.q_input_norm.weight"))
                add_f32(f"b{bidx}.idx_qn_b", st.read_f32(f"layers.{msub}.attention.indexer.q_input_norm.bias"))
                add_bf16(f"b{bidx}.idx_wqb", st.read_bf16_u16(f"layers.{msub}.attention.indexer.wq_b.weight"))
                iwk = st.read_bf16_u16(f"layers.{msub}.attention.indexer.wk.weight")
                iwp = st.read_bf16_u16(f"layers.{msub}.attention.indexer.weights_proj.weight")
                add_bf16(f"b{bidx}.idx_wkw", np.concatenate([iwk, iwp], axis=0))
                add_f32(f"b{bidx}.idx_kn_w", st.read_f32(f"layers.{msub}.attention.indexer.k_norm.weight"))
                add_f32(f"b{bidx}.idx_kn_b", st.read_f32(f"layers.{msub}.attention.indexer.k_norm.bias"))

            if fkind == "-":
                add_f32(f"b{bidx}.ffn_r", st.read_f32(f"layers.{fsub}.ffn_connection.reader.read_logit"))
                add_f32(f"b{bidx}.ffn_w", st.read_f32(f"layers.{fsub}.ffn_connection.writer.write_logit"))
                add_f32(f"b{bidx}.ffn_ret", st.read_f32(f"layers.{fsub}.ffn_connection.writer.discount.retention_logit"))
                add_f32(f"b{bidx}.ffn_norm", st.read_f32(f"layers.{fsub}.ffn_norm.weight"))
                w1 = st.read_f32(f"layers.{fsub}.ffn.ffn.w1.weight")
                w2 = st.read_f32(f"layers.{fsub}.ffn.ffn.w2.weight")
                assert w1.shape == (FFN_DIM, DIM) and w2.shape == (DIM, FFN_DIM)
                add_q4(f"b{bidx}.ffn_w1", w1)
                # Split w2 [3072, 12288] into two K=6144 halves so Tile32 DMA (K<=8192) runs natively!
                add_q4(f"b{bidx}.ffn_w2a", np.ascontiguousarray(w2[:, :6144]))
                add_q4(f"b{bidx}.ffn_w2b", np.ascontiguousarray(w2[:, 6144:]))
                del w1, w2
            elif fkind == "E":
                add_f32(f"b{bidx}.ffn_r", st.read_f32(f"layers.{msub}.ffn_connection.reader.read_logit"))
                add_f32(f"b{bidx}.ffn_w", st.read_f32(f"layers.{msub}.ffn_connection.writer.write_logit"))
                add_f32(f"b{bidx}.ffn_ret", st.read_f32(f"layers.{msub}.ffn_connection.writer.discount.retention_logit"))
                add_f32(f"b{bidx}.ffn_norm", st.read_f32(f"layers.{msub}.ffn_norm.weight"))

                add_f32(f"b{bidx}.sc_r", st.read_f32(f"layers.{msub}.shortcut_moe_reader.read_logit"))
                add_f32(f"b{bidx}.sc_norm", st.read_f32(f"layers.{msub}.shortcut_moe_pre_norm.weight"))
                add_bf16(f"b{bidx}.gate", st.read_bf16_u16(f"layers.{msub}.gate.weight"))
                add_f32(f"b{bidx}.rbias", st.read_f32(f"layers.{msub}.router_biases"))

                # Protect 768-dim latent bottleneck with symmetric Q8_g64 (only 66 MiB across all 28 layers!)
                add_q8(f"b{bidx}.down", st.read_f32(f"layers.{msub}.routed_expert_down_proj.weight"))
                add_f32(f"b{bidx}.rnorm", st.read_f32(f"layers.{msub}.routed_expert_norm.weight"))
                add_q8(f"b{bidx}.up", st.read_f32(f"layers.{msub}.routed_expert_up_proj.weight"))

                sw1 = st.read_f32(f"layers.{msub}.shared_experts.w1.weight")
                sw2 = st.read_f32(f"layers.{msub}.shared_experts.w2.weight")
                assert sw1.shape == (EXP_HIDDEN, DIM) and sw2.shape == (DIM, EXP_HIDDEN)
                add_q4(f"b{bidx}.sh_w1", sw1)
                add_q4(f"b{bidx}.sh_w2", sw2)
                del sw1, sw2

            if (bidx + 1) % 8 == 0 or bidx == 39:
                print(f"  packed block {bidx+1}/40 ({mkind}{fkind}) in {time.monotonic()-bt0:.2f}s", flush=True)

        # Final readout + norm + 262K lm_head
        add_f32("final_r", st.read_f32("wide_residual_readout.read_logit"))
        add_f32("final_norm", st.read_f32("norm.weight"))
        print("[lm_head] Quantizing output.weight [262144, 3072] -> Q4_g64...", flush=True)
        lt0 = time.monotonic()
        lm = st.read_f32("output.weight")
        assert lm.shape == (VOCAB, DIM)
        add_q4("lm_head", lm)
        del lm
        print(f"[lm_head] Done in {time.monotonic()-lt0:.1f}s", flush=True)

        write_q4dense_container(entries, out_dir / "nemo5_dense_q4.bin")
        print(f"[ALL DENSE DONE] Total {time.monotonic()-t0:.1f}s", flush=True)
    finally:
        st.close()


if __name__ == "__main__":
    main()
