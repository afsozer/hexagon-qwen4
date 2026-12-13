#!/usr/bin/env python3
"""
Packs Qwen4-35B-A3B-OBLITERATED vision_tower (333 BF16 tensors) into a compact,
64-byte aligned, mmap-friendly binary (packed/qwen4_vision.bin, ~480 MB) using:
  - patch_embed.proj.weight: BF16 [1152, 1536] + FP32 bias [1152]
  - pos_embed.weight:        BF16 [2304, 1152]
  - 27 ViT blocks:           FP32 LayerNorms + FP32 biases + Q8 g64 linear weights
                             (fc2 in_dim 4304 zero-padded to 4352 = 68*64 for i8mm g64!)
  - PatchMerger:             FP32 LayerNorm + FP32 biases + Q8 g64 fc1/fc2
Matches hexagon-qwen4 unsigned affine Q8 g64 convention: w_real = q * s + b.
"""
import json
import os
import struct
import subprocess
import sys
import time
try:
    import numpy as np
except ImportError:
    np = None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("QWEN4_MODEL_DIR", "./model")
OUT_PATH  = sys.argv[2] if len(sys.argv) > 2 else os.path.join(REPO_ROOT, "packed", "qwen4_vision.bin")

Q4VS_MAGIC = 0x53563451  # 'Q4VS'
Q4VS_VER   = 1

# Vision config constants (verified against config.json)
DEPTH      = 27
HIDDEN     = 1152
HEADS      = 16
INTER      = 4304
INTER_PAD  = 4352  # 68 * 64, 48 zero columns for exact g64 i8mm alignment
OUT_HIDDEN = 2048
POS_N      = 2304  # 48 * 48
PATCH_DIM  = 1536  # 2 * 16 * 16 * 3
MERGER_DIM = 4608  # 1152 * 4
GS         = 64


def bf16_to_f32(raw_u16):
    u32 = raw_u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def f32_to_bf16(arr):
    u32 = arr.astype(np.float32).view(np.uint32)
    # Round-to-nearest-even BF16
    rounding = ((u32 >> 16) & 1) + 0x7FFF
    return ((u32 + rounding) >> 16).astype(np.uint16)


def quantize_q8_g64(w_f32, pad_k: int = 0):
    """Quantize [M, K] FP32 -> uint8 w[M, K_pad], uint16 bf16 s[M, ng], b[M, ng]."""
    M, K = w_f32.shape
    if pad_k > K:
        w_pad = np.zeros((M, pad_k), dtype=np.float32)
        w_pad[:, :K] = w_f32
        w_f32 = w_pad
        K = pad_k
    assert K % GS == 0, f"K={K} not divisible by {GS}"
    ng = K // GS
    wg = w_f32.reshape(M, ng, GS)
    wmin = wg.min(axis=2)
    wmax = wg.max(axis=2)
    span = wmax - wmin
    scale = np.where(span > 1e-12, span / 255.0, 1.0).astype(np.float32)
    inv_s = np.where(span > 1e-12, 255.0 / span, 0.0).astype(np.float32)
    # Use rounded BF16 scale & bias so quantized values match exact runtime dequant
    s_bf16 = f32_to_bf16(scale)
    b_bf16 = f32_to_bf16(wmin)
    s_rt = bf16_to_f32(s_bf16)
    b_rt = bf16_to_f32(b_bf16)
    inv_rt = np.where(span > 1e-12, 1.0 / np.maximum(s_rt, 1e-30), 0.0).astype(np.float32)
    q = np.rint((wg - b_rt[:, :, None]) * inv_rt[:, :, None])
    q = np.clip(q, 0, 255).astype(np.uint8).reshape(M, K)
    # Ensure padded tail columns are strictly zeroed if span == 0
    return q, s_bf16, b_bf16


class SafetensorsReader:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))
        self.wmap = idx["weight_map"]
        self.headers = {}
        self.fds = {}

    def _open(self, fname: str):
        if fname not in self.fds:
            fp = os.path.join(self.model_dir, fname)
            f = open(fp, "rb")
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            self.headers[fname] = (8 + hlen, hdr)
            self.fds[fname] = f
        return self.fds[fname], self.headers[fname]

    def get_bf16_u16(self, key: str):
        fname = self.wmap[key]
        f, (base, hdr) = self._open(fname)
        info = hdr[key]
        assert info["dtype"] == "BF16", f"{key} dtype={info['dtype']}"
        s, e = info["data_offsets"]
        f.seek(base + s)
        buf = f.read(e - s)
        return np.frombuffer(buf, dtype=np.uint16).reshape(info["shape"]).copy()

    def get_meta(self, key: str):
        fname = self.wmap[key]
        _, (base, hdr) = self._open(fname)
        info = hdr[key]
        assert info["dtype"] == "BF16", f"{key} dtype={info['dtype']}"
        s, _ = info["data_offsets"]
        return os.path.join(self.model_dir, fname), base + s, info["shape"]

    def get_f32(self, key: str):
        return bf16_to_f32(self.get_bf16_u16(key))

    def close(self):
        for f in self.fds.values():
            f.close()


def align64(f):
    pos = f.tell()
    rem = pos & 63
    if rem:
        f.write(b"\x00" * (64 - rem))


def write_arr(f, arr) -> int:
    align64(f)
    off = f.tell()
    f.write(np.ascontiguousarray(arr).tobytes())
    return off


def write_q8_mat(f, w_f32, pad_k: int = 0):
    q, s, b = quantize_q8_g64(w_f32, pad_k=pad_k)
    off_w = write_arr(f, q)
    off_s = write_arr(f, s)
    off_b = write_arr(f, b)
    return (off_w, off_s, off_b)


def pack_via_c_helper(rdr: SafetensorsReader, c_bin: str, out_path: str):
    lines = []

    def add(kind: str, key: str, pad_k: int = 0):
        fp, off, shape = rdr.get_meta(key)
        if len(shape) == 1:
            M, K = 1, shape[0]
        elif len(shape) == 2:
            M, K = shape[0], shape[1]
        else:
            M = shape[0]
            K = 1
            for d in shape[1:]:
                K *= d
        lines.append(f"{kind}\t{fp}\t{off}\t{M}\t{K}\t{pad_k}\n")

    add("R", "vision_tower.patch_embed.proj.weight")
    add("F", "vision_tower.patch_embed.proj.bias")
    add("R", "vision_tower.pos_embed.weight")
    for l in range(DEPTH):
        p = f"vision_tower.blocks.{l}"
        add("F", f"{p}.norm1.weight")
        add("F", f"{p}.norm1.bias")
        add("F", f"{p}.norm2.weight")
        add("F", f"{p}.norm2.bias")
        add("Q", f"{p}.attn.qkv.weight")
        add("F", f"{p}.attn.qkv.bias")
        add("Q", f"{p}.attn.proj.weight")
        add("F", f"{p}.attn.proj.bias")
        add("Q", f"{p}.mlp.linear_fc1.weight")
        add("F", f"{p}.mlp.linear_fc1.bias")
        add("Q", f"{p}.mlp.linear_fc2.weight", pad_k=INTER_PAD)
        add("F", f"{p}.mlp.linear_fc2.bias")
    add("F", "vision_tower.merger.norm.weight")
    add("F", "vision_tower.merger.norm.bias")
    add("Q", "vision_tower.merger.linear_fc1.weight")
    add("F", "vision_tower.merger.linear_fc1.bias")
    add("Q", "vision_tower.merger.linear_fc2.weight")
    add("F", "vision_tower.merger.linear_fc2.bias")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    subprocess.run([c_bin, out_path], input="".join(lines).encode("utf-8"), check=True)


def main():
    t0 = time.time()
    rdr = SafetensorsReader(MODEL_DIR)
    c_candidates = [
        os.environ.get("PACK_VISION_BIN", ""),
        os.path.join(REPO_ROOT, "build", "pack_vision_fast"),
        os.path.join(REPO_ROOT, "scripts", "pack_vision_fast"),
        os.path.join(REPO_ROOT, "pack_vision_fast"),
    ]
    c_bin = next((p for p in c_candidates if p and os.path.isfile(p) and os.access(p, os.X_OK)), None)
    if c_bin:
        pack_via_c_helper(rdr, c_bin, OUT_PATH)
        rdr.close()
        return
    if np is None:
        raise SystemExit("ERROR: numpy not installed and PACK_VISION_BIN not found.")
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    # Reserve a 16 KB header (plenty for metadata + offset table for 27 blocks + patch/pos/merger)
    HEADER_BYTES = 16384
    with open(OUT_PATH, "wb") as f:
        f.write(b"\x00" * HEADER_BYTES)

        # 1. patch_embed & pos_embed (BF16 weights, FP32 bias)
        pe_w = rdr.get_bf16_u16("vision_tower.patch_embed.proj.weight")
        assert pe_w.shape == (HIDDEN, 2, 16, 16, 3), f"Unexpected patch_embed shape: {pe_w.shape}"
        off_pe_w = write_arr(f, pe_w.reshape(HIDDEN, PATCH_DIM))
        off_pe_b = write_arr(f, rdr.get_f32("vision_tower.patch_embed.proj.bias"))
        pos_w = rdr.get_bf16_u16("vision_tower.pos_embed.weight")
        assert pos_w.shape == (POS_N, HIDDEN)
        off_pos_w = write_arr(f, pos_w)

        # 2. 27 ViT blocks
        blk_offs = []
        for l in range(DEPTH):
            p = f"vision_tower.blocks.{l}"
            o_n1w = write_arr(f, rdr.get_f32(f"{p}.norm1.weight"))
            o_n1b = write_arr(f, rdr.get_f32(f"{p}.norm1.bias"))
            o_n2w = write_arr(f, rdr.get_f32(f"{p}.norm2.weight"))
            o_n2b = write_arr(f, rdr.get_f32(f"{p}.norm2.bias"))

            o_qkvw, o_qkvs, o_qkvb_q = write_q8_mat(f, rdr.get_f32(f"{p}.attn.qkv.weight"))
            o_qkv_bias = write_arr(f, rdr.get_f32(f"{p}.attn.qkv.bias"))

            o_prjw, o_prjs, o_prjb_q = write_q8_mat(f, rdr.get_f32(f"{p}.attn.proj.weight"))
            o_prj_bias = write_arr(f, rdr.get_f32(f"{p}.attn.proj.bias"))

            o_fc1w, o_fc1s, o_fc1b_q = write_q8_mat(f, rdr.get_f32(f"{p}.mlp.linear_fc1.weight"))
            o_fc1_bias = write_arr(f, rdr.get_f32(f"{p}.mlp.linear_fc1.bias"))

            o_fc2w, o_fc2s, o_fc2b_q = write_q8_mat(f, rdr.get_f32(f"{p}.mlp.linear_fc2.weight"), pad_k=INTER_PAD)
            o_fc2_bias = write_arr(f, rdr.get_f32(f"{p}.mlp.linear_fc2.bias"))

            blk_offs.append((
                o_n1w, o_n1b, o_n2w, o_n2b,
                o_qkvw, o_qkvs, o_qkvb_q, o_qkv_bias,
                o_prjw, o_prjs, o_prjb_q, o_prj_bias,
                o_fc1w, o_fc1s, o_fc1b_q, o_fc1_bias,
                o_fc2w, o_fc2s, o_fc2b_q, o_fc2_bias,
            ))
            if (l + 1) % 9 == 0:
                print(f"  packed block {l+1}/{DEPTH} ({f.tell()/1e6:.1f} MB)...", flush=True)

        # 3. PatchMerger
        o_mnw = write_arr(f, rdr.get_f32("vision_tower.merger.norm.weight"))
        o_mnb = write_arr(f, rdr.get_f32("vision_tower.merger.norm.bias"))
        o_m1w, o_m1s, o_m1b_q = write_q8_mat(f, rdr.get_f32("vision_tower.merger.linear_fc1.weight"))
        o_m1_bias = write_arr(f, rdr.get_f32("vision_tower.merger.linear_fc1.bias"))
        o_m2w, o_m2s, o_m2b_q = write_q8_mat(f, rdr.get_f32("vision_tower.merger.linear_fc2.weight"))
        o_m2_bias = write_arr(f, rdr.get_f32("vision_tower.merger.linear_fc2.bias"))

        align64(f)
        total_bytes = f.tell()

        # Write binary header at offset 0 (fixed uint32/uint64 layout for zero-parse C mmap!)
        hdr = bytearray()
        hdr += struct.pack(
            "<12I",
            Q4VS_MAGIC, Q4VS_VER, DEPTH, HIDDEN, HEADS, INTER, INTER_PAD,
            OUT_HIDDEN, POS_N, PATCH_DIM, MERGER_DIM, GS,
        )
        hdr += struct.pack("<3Q", off_pe_w, off_pe_b, off_pos_w)
        hdr += struct.pack("<10Q", o_mnw, o_mnb, o_m1w, o_m1s, o_m1b_q, o_m1_bias, o_m2w, o_m2s, o_m2b_q, o_m2_bias)
        for bo in blk_offs:
            hdr += struct.pack("<20Q", *bo)
        assert len(hdr) <= HEADER_BYTES
        f.seek(0)
        f.write(hdr)

    rdr.close()
    print(f"Done! Wrote {OUT_PATH}: {total_bytes/1e6:.1f} MB in {time.time()-t0:.2f}s (hdr={len(hdr)} B)")


if __name__ == "__main__":
    main()
