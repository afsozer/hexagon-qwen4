#!/usr/bin/env python3
"""
Pack a HuggingFace DFlash-2 BF16 safetensors adapter (e.g. Qwen4-35B-A3B-Dflash2)
into hexagon-qwen4's zero-copy mmap DF2P v2 binary (TileQ4_0_4r + FP32 norms/kernels).

Zero external dependencies beyond NumPy (reads safetensors directly). MIT License.
"""
import argparse
import json
import os
import struct
import sys
import time
import numpy as np


def read_safetensors_header(path):
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return hdr, 8 + hlen


def load_tensor_f32(fp, base_off, info):
    s0, s1 = info["data_offsets"]
    dtype = info["dtype"]
    shape = info["shape"]
    fp.seek(base_off + s0)
    raw = fp.read(s1 - s0)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        arr = (u16.astype(np.uint32) << 16).view(np.float32)
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    elif dtype == "F32":
        arr = np.frombuffer(raw, dtype=np.float32).copy()
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return arr.reshape(shape)


def quantize_tile_q4_0_4r(mat_f32):
    """Quantize [M, K] float32 matrix (M%4==0, K%32==0) into TileQ4_0_4r bytes.
    Each tile covers 4 rows x 32 cols:
      uint16_t d[4] (FP16 scales) + uint8_t qs[64] (4 rows x 16B split lo/hi Q4_0).
    """
    M, K = mat_f32.shape
    assert M % 4 == 0 and K % 32 == 0, f"Shape {mat_f32.shape} not multiple of (4, 32)"
    n_rg = M // 4
    nb_k = K // 32

    # Reshape to [n_rg, 4, nb_k, 32] -> transpose to [n_rg, nb_k, 4, 32]
    x = mat_f32.reshape(n_rg, 4, nb_k, 32).transpose(0, 2, 1, 3)

    # Signed max-abs GGML Q4_0: d = max_signed / -8.0, or symmetric amax / 7.5
    amax = np.max(np.abs(x), axis=-1)  # [n_rg, nb_k, 4]
    d = np.where(amax > 0.0, amax / 7.5, 0.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, 1.0 / d_f32, 0.0)[..., None]

    q = np.rint(x * inv_d).astype(np.int32)
    q = np.clip(q, -8, 7) + 8  # [0..15], uint8
    q_u8 = q.astype(np.uint8)

    # Split lo/hi: cols 0..15 in low nibble, cols 16..31 in high nibble
    packed = (q_u8[..., :16] | (q_u8[..., 16:] << 4)).reshape(n_rg, nb_k, 64)
    d_bytes = np.ascontiguousarray(d).view(np.uint8).reshape(n_rg, nb_k, 8)
    tiles = np.concatenate([d_bytes, packed], axis=-1)  # [n_rg, nb_k, 72]
    return np.ascontiguousarray(tiles).tobytes()


def main():
    ap = argparse.ArgumentParser(description="Pack DFlash-2 adapter into DF2P v2 binary")
    ap.add_argument("--src", required=True, help="Directory with config.json and model.safetensors")
    ap.add_argument("--out", required=True, help="Output .bin path (e.g. qwen4_dflash2.bin)")
    args = ap.parse_args()

    t0 = time.time()
    cfg_path = os.path.join(args.src, "config.json")
    st_path = os.path.join(args.src, "model.safetensors")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    dcfg = cfg.get("dflash_config", {})

    hidden = int(cfg["hidden_size"])
    layers = int(cfg["num_hidden_layers"])
    heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    inter = int(cfg["intermediate_size"])
    window = int(cfg.get("sliding_window", 2048))
    block = int(dcfg.get("block_size", cfg.get("block_size", 8)))
    conv_group = int(dcfg.get("conv_group_size", 16))
    mask_token = int(dcfg.get("mask_token_id", 248077))
    taps = [int(x) for x in dcfg["target_layer_ids"]]
    rope_theta = float(cfg.get("rope_theta", 10000000.0))
    eps = float(cfg.get("rms_norm_eps", 1e-6))

    hdr, base_off = read_safetensors_header(st_path)

    # Ordered list of tensors to pack into DF2P v2
    q4_names = ["fc.weight"]
    f32_names = ["hidden_norm.weight", "norm.weight"]
    for l in range(layers):
        p = f"layers.{l}"
        f32_names.extend([
            f"{p}.input_layernorm.weight",
            f"{p}.post_attention_layernorm.weight",
            f"{p}.attention_conv.base_kernel",
            f"{p}.mlp_conv.base_kernel",
            f"{p}.self_attn.q_norm.weight",
            f"{p}.self_attn.k_norm.weight",
        ])
        q4_names.extend([
            f"{p}.attention_conv.kernel_projection.weight",
            f"{p}.mlp_conv.kernel_projection.weight",
            f"{p}.self_attn.q_proj.weight",
            f"{p}.self_attn.k_proj.weight",
            f"{p}.self_attn.v_proj.weight",
            f"{p}.self_attn.o_proj.weight",
            f"{p}.mlp.gate_proj.weight",
            f"{p}.mlp.up_proj.weight",
            f"{p}.mlp.down_proj.weight",
        ])

    idx_lines = [
        f"cfg hidden {hidden}",
        f"cfg layers {layers}",
        f"cfg heads {heads}",
        f"cfg kv_heads {kv_heads}",
        f"cfg head_dim {head_dim}",
        f"cfg inter {inter}",
        f"cfg window {window}",
        f"cfg block {block}",
        f"cfg conv_group {conv_group}",
        f"cfg mask_token {mask_token}",
        f"cfg rope_theta {rope_theta:.1f}",
        f"cfg eps {eps:g}",
        "cfg taps " + ",".join(str(x) for x in taps),
    ]

    blobs = []
    cur_off = 0

    def add_blob(name, dt, rows, cols, raw_bytes):
        nonlocal cur_off
        pad = (64 - (cur_off & 63)) & 63
        if pad:
            blobs.append(b"\x00" * pad)
            cur_off += pad
        nb = len(raw_bytes)
        idx_lines.append(f"t {name} {dt} {rows} {cols} {cur_off} {nb}")
        blobs.append(raw_bytes)
        cur_off += nb

    with open(st_path, "rb") as fp:
        for name in f32_names:
            arr = load_tensor_f32(fp, base_off, hdr[name])
            flat = np.ascontiguousarray(arr, dtype=np.float32)
            rows = 1 if flat.ndim == 1 else int(np.prod(flat.shape[:-1]))
            cols = int(flat.shape[-1])
            add_blob(name, "F32", rows, cols, flat.tobytes())

        for name in q4_names:
            arr = load_tensor_f32(fp, base_off, hdr[name])
            rows, cols = arr.shape
            qbytes = quantize_tile_q4_0_4r(arr)
            add_blob(name, "Q4_0_4R", rows, cols, qbytes)

    idx_bytes = ("\n".join(idx_lines) + "\n").encode("utf-8")
    # Pad index so data_base (12 + idx_len) is 64-byte aligned!
    idx_pad = (64 - ((12 + len(idx_bytes)) & 63)) & 63
    if idx_pad:
        idx_bytes += b"\n" * idx_pad

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as out_f:
        out_f.write(b"DF2P")
        out_f.write(struct.pack("<II", 2, len(idx_bytes)))
        out_f.write(idx_bytes)
        for b in blobs:
            out_f.write(b)

    tot_mb = os.path.getsize(args.out) / (1024.0 * 1024.0)
    print(f"[pack_dflash2] Wrote {args.out}: {tot_mb:.2f} MiB ({len(f32_names)} F32 + {len(q4_names)} Q4_0_4R) in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
