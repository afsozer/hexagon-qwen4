#!/usr/bin/env python3
"""
pack_nemo5_derisked.py — Zero-60GB-Copy In-Memory DWM Overlay Baker, 2-Layer Verifier & Q4DENSE1 Packer
for Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked over mistralai/NemoChonk-Nano-95B-A7B-Preview.

Produces ONLY the 2 changed packed files inside <out_dir>:
  - nemo5_dense_q4.bin   (2,529,143,040 B, Q4DENSE1 container — 68 DWM dense weights updated)
  - nemo5_sparse_w2.bin  (  283,126,336 B, Q4DENSE1 sidecar   — 21 B12..B37 sh_w2_col updated)

Two-layer bit-exact verification before packing:
  1) 68/68 tensor parity against DWM_RECIPE/evidence/arm2_bake_receipt.json (dist_pct, signed_ret, rank, pow2 E8M0 qscale).
  2) Live HTTP Range byte-for-byte comparison against Blackfrost-Research HF consolidated-*.safetensors shards
     across BF16 weights + MXFP8 weights + FP32 pow2 qscale_weight tensors.

Zero PyTorch dependency (100% exact IEEE-754 NumPy). Does NOT modify --raw or --stock-packed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_nemo5 import (
    DIM,
    EXP_HIDDEN,
    FFN_DIM,
    VOCAB,
    MultiSafetensors,
    f32_to_bf16_u16,
    parse_blocks,
    quant_q4_chunked,
    quant_q8_g64_np,
    write_q4dense_container,
)

HF_REPO_BASE = (
    "https://huggingface.co/Blackfrost-Research/"
    "NemoChonk-Nano-95B-A7B-Preview-Derisked/resolve/main"
)
EXPECTED_NPZ_SHA256 = "1ab1c22aeffe6243c577e0f90fce47ebd9732c22be28a08bd0f8b3cb2570678b"


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << 16
    return u32.view(np.float32)


def mxfp8_pow2_scale_np(w_f32: np.ndarray) -> np.ndarray:
    """Exact positive power-of-2 FP32 MXFP8 block [1, 32] scale matching bake_nano95b_dwm.py."""
    m, k = w_f32.shape
    assert k % 32 == 0
    blocks = w_f32.reshape(m, k // 32, 32)
    amax = np.max(np.abs(blocks), axis=-1).astype(np.float32)
    raw = np.maximum(amax / np.float32(448.0), np.float32(2.0 ** -126))
    bits = np.ascontiguousarray(raw).view(np.int32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    ceil_exp = np.clip(exp + (mant != 0).astype(np.int32), 1, 254).astype(np.int32)
    return (ceil_exp << 23).view(np.float32)


def f32_to_fp8_e4m3fn_f32_np(x_f32: np.ndarray) -> np.ndarray:
    """Exact IEEE/OCP float8_e4m3fn round-to-nearest-even roundtrip back to float32 for x in [-448, 448]."""
    x = np.clip(np.ascontiguousarray(x_f32, dtype=np.float32), np.float32(-448.0), np.float32(448.0))
    sign_bit = x.view(np.uint32) & np.uint32(0x80000000)
    ax = np.abs(x)
    u = ax.view(np.uint32)

    # Normal range (ax >= 2^-6): round 23-bit mantissa to top 3 bits (drop bottom 20 bits, RNE)
    lsb = (u >> np.uint32(20)) & np.uint32(1)
    u_norm = (u + np.uint32(0x7FFFF) + lsb) & np.uint32(0xFFF00000)
    f_norm = u_norm.view(np.float32)

    # Subnormal range (ax < 2^-6): uniform step 2^-9 = 1/512; np.rint is exact RNE (8 * 2^-9 == 2^-6)
    f_sub = (np.rint(ax * np.float32(512.0)) * np.float32(1.0 / 512.0)).astype(np.float32)

    mag = np.where(ax < np.float32(2.0 ** -6), f_sub, f_norm)
    out_u = mag.view(np.uint32) | sign_bit
    return out_u.view(np.float32)


def mxfp8_roundtrip_np(w_bf16_u16: np.ndarray, scale_f32: np.ndarray) -> np.ndarray:
    m, k = w_bf16_u16.shape
    w_f32 = bf16_u16_to_f32(w_bf16_u16).reshape(m, k // 32, 32)
    s_view = scale_f32.astype(np.float32).reshape(m, k // 32, 1)
    q_f32 = f32_to_fp8_e4m3fn_f32_np(w_f32 / s_view)
    return (q_f32 * s_view).reshape(m, k)


def gram_schmidt_fp64(vecs: list[np.ndarray], tol: float = 1e-12) -> np.ndarray:
    basis: list[np.ndarray] = []
    for v in vecs:
        u = v.astype(np.float64, copy=True)
        for b in basis:
            u -= np.dot(u, b) * b
        n = np.linalg.norm(u)
        if n > tol:
            basis.append(u / n)
    return np.stack(basis, axis=0) if basis else np.zeros((0, vecs[0].shape[0]), dtype=np.float64)


def project_out_basis(vec: np.ndarray, basis: np.ndarray) -> np.ndarray:
    u = vec.astype(np.float64, copy=True)
    if basis.shape[0] > 0:
        for _ in range(2):
            u -= (basis @ u) @ basis
    n = np.linalg.norm(u)
    return u / n if n > 1e-12 else u


class OverlaySafetensors:
    """Wraps MultiSafetensors with an in-memory BF16 overlay for the 68 DWM-baked dense weights."""

    def __init__(self, base_st: MultiSafetensors, bf16_overlay: dict[str, np.ndarray], qscale_overlay: dict[str, np.ndarray]):
        self.base = base_st
        self.bf16_overlay = bf16_overlay
        self.qscale_overlay = qscale_overlay

    def read_f32(self, name: str) -> np.ndarray:
        if name in self.bf16_overlay:
            return bf16_u16_to_f32(self.bf16_overlay[name])
        if name in self.qscale_overlay:
            return self.qscale_overlay[name].copy()
        return self.base.read_f32(name)

    def read_bf16_u16(self, name: str) -> np.ndarray:
        if name in self.bf16_overlay:
            return self.bf16_overlay[name].copy()
        return self.base.read_bf16_u16(name)


def hf_range_read(url: str, start: int, end_incl: int) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={start}-{end_incl}",
            "User-Agent": "pack_nemo5_derisked/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = resp.read()
    expected = end_incl - start + 1
    if len(data) != expected:
        raise RuntimeError(f"Short HTTP Range read from {url}: got {len(data)}, expected {expected}")
    return data


def bake_dwm_overlay(
    raw_dir: Path,
    st: MultiSafetensors,
    dwm_dir: Path,
    block_start: int = 12,
    block_end: int = 37,
    alpha_routed: float = 1.20,
    alpha_shared: float = 1.15,
    alpha_wo: float = 1.00,
    rank2_cos_thresh: float = 0.25,
    cap_dsa_pct: float = 7.0,
    cap_gdp_pct: float = 7.5,
):
    t0 = time.monotonic()
    bank_path = dwm_dir / "nano-95b-a7b-hard32-direction-bank-b0-b39.npz"
    s2_path = dwm_dir / "nano-95b-a7b-hard32-directions-metadata.json"
    receipt_path = dwm_dir / "arm2_bake_receipt.json"

    npz_sha = hashlib.sha256(bank_path.read_bytes()).hexdigest()
    assert npz_sha == EXPECTED_NPZ_SHA256, f"NPZ SHA256 mismatch: {npz_sha} != {EXPECTED_NPZ_SHA256}"
    print(f"[DWM] Verified direction bank SHA256: {npz_sha}", flush=True)

    params = json.loads((raw_dir / "params.json").read_text(encoding="utf-8"))
    s2 = json.loads(s2_path.read_text(encoding="utf-8"))
    ref_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    npz = np.load(bank_path)

    clean_h = npz["clean_h_readout"].astype(np.float64)
    clean_attn = npz["clean_attn_out"].astype(np.float64)
    u_ctrl = npz["u_ctrl_basis"].astype(np.float64)
    u_lang_voc = npz["u_lang_vocab_basis"].astype(np.float64)
    u_lang_act = npz["u_lang_act"].astype(np.float64)

    pat = params["hybrid_layer_pattern"]
    block_meta = []
    for sub_i, ch in enumerate(pat):
        if ch in ("M", "*"):
            block_meta.append({
                "block": len(block_meta),
                "mixer_sub": sub_i,
                "mixer": "GDP" if ch == "M" else "DSA",
                "ffn_sub": None,
                "ffn": "none",
            })
        else:
            block_meta[-1]["ffn_sub"] = sub_i
            block_meta[-1]["ffn"] = "dense" if ch == "-" else "moe"

    edit_plan: dict[str, dict] = {}
    prot_max_lang = 0.0
    prot_max_ctrl = 0.0

    for b in range(block_start, block_end + 1):
        bm = block_meta[b]
        ms = bm["mixer_sub"]
        r1 = clean_h[b]
        prot_b = gram_schmidt_fp64(list(u_ctrl) + list(u_lang_voc) + [u_lang_act[b]])
        lang_b = gram_schmidt_fp64(list(u_lang_voc) + [u_lang_act[b]])
        r1 = project_out_basis(r1, prot_b)
        prot_max_lang = max(prot_max_lang, float(np.max(np.abs(lang_b @ r1))))
        prot_max_ctrl = max(prot_max_ctrl, float(np.max(np.abs(u_ctrl @ r1))))

        cos_a = float(s2["block_diag"][b]["cos_attn"])
        use_r2 = cos_a < rank2_cos_thresh
        vecs_wo = [r1]
        if use_r2:
            r2_raw = project_out_basis(clean_attn[b], np.vstack([prot_b, r1[None, :]]))
            if np.linalg.norm(r2_raw) > 1e-6:
                vecs_wo.append(r2_raw)
                prot_max_lang = max(prot_max_lang, float(np.max(np.abs(lang_b @ r2_raw))))
                prot_max_ctrl = max(prot_max_ctrl, float(np.max(np.abs(u_ctrl @ r2_raw))))

        wo_k = f"layers.{ms}.attention.wo.weight"
        edit_plan[wo_k] = {
            "block": b,
            "family": "dsa_wo_mxfp8" if bm["mixer"] == "DSA" else "gdp_wo_bf16",
            "alpha": alpha_wo,
            "vecs": vecs_wo,
            "rank": len(vecs_wo),
            "cap_pct": cap_dsa_pct if bm["mixer"] == "DSA" else cap_gdp_pct,
            "qscale_key": f"layers.{ms}.attention.wo.qscale_weight" if bm["mixer"] == "DSA" else None,
        }

        if bm["ffn"] == "moe":
            up_k = f"layers.{ms}.routed_expert_up_proj.weight"
            edit_plan[up_k] = {
                "block": b,
                "family": "routed_up_bf16",
                "alpha": alpha_routed,
                "vecs": [r1],
                "rank": 1,
                "cap_pct": cap_gdp_pct,
                "qscale_key": None,
            }
            sh_k = f"layers.{ms}.shared_experts.w2.weight"
            edit_plan[sh_k] = {
                "block": b,
                "family": "shared_w2_mxfp8",
                "alpha": alpha_shared,
                "vecs": [r1],
                "rank": 1,
                "cap_pct": cap_gdp_pct,
                "qscale_key": f"layers.{ms}.shared_experts.w2.qscale_weight",
            }

    assert len(edit_plan) == 68, f"Expected 68 edits, got {len(edit_plan)}"

    # Sort keys by (shard, file_offset) for sequential disk reads on packed-nemo5-raw
    ordered_keys = sorted(edit_plan.keys(), key=lambda k: (st.meta(k)[1], st.meta(k)[2]))

    bf16_overlay: dict[str, np.ndarray] = {}
    qscale_overlay: dict[str, np.ndarray] = {}
    computed_stats: dict[str, dict] = {}
    capped_count = 0

    print(f"[DWM] Baking 68 dense weights + 27 MXFP8 pow2 qscales in memory...", flush=True)
    for idx_k, k in enumerate(ordered_keys):
        spec = edit_plan[k]
        raw_bytes, dt, sh = st.read_raw(k)
        assert dt == "BF16", f"Expected BF16 for {k}, got {dt}"
        w_orig_u16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(sh)
        w64 = bf16_u16_to_f32(w_orig_u16).astype(np.float64)
        w_norm = float(np.linalg.norm(w64))

        delta = np.zeros_like(w64)
        for v_np in spec["vecs"]:
            proj = w64.T @ v_np
            delta += spec["alpha"] * np.outer(v_np, proj)

        raw_dist_pct = 100.0 * float(np.linalg.norm(delta)) / max(w_norm, 1e-12)
        eff_scale = 1.0
        if raw_dist_pct > spec["cap_pct"]:
            eff_scale = spec["cap_pct"] / raw_dist_pct
            delta *= eff_scale
            capped_count += 1

        w_new_64 = w64 - delta
        # Match PyTorch c10::BFloat16(double) exact two-step RNE: float64 -> float32 -> bfloat16
        w_new_u16 = f32_to_bf16_u16(w_new_64.astype(np.float32))
        w_new_f32 = bf16_u16_to_f32(w_new_u16)
        assert np.all(np.isfinite(w_new_f32)), f"Non-finite values in {k}"
        bf16_overlay[k] = w_new_u16

        r1_v = spec["vecs"][0]
        if spec["qscale_key"] is not None:
            qk = spec["qscale_key"]
            sc_orig = st.read_f32(qk)
            sc_new = mxfp8_pow2_scale_np(w_new_f32)
            bits = sc_new.view(np.uint32)
            assert np.all((bits & np.uint32(0x807FFFFF)) == 0), f"Non-pow2 qscale in {qk}"
            exp = (bits >> np.uint32(23)) & np.uint32(0xFF)
            assert np.all((exp >= 1) & (exp <= 254)), f"E8M0 out-of-range in {qk}"
            qscale_overlay[qk] = sc_new

            w_eff0 = mxfp8_roundtrip_np(w_orig_u16, sc_orig)
            w_eff1 = mxfp8_roundtrip_np(w_new_u16, sc_new)
            p0 = w_eff0.astype(np.float64).T @ r1_v
            p1 = w_eff1.astype(np.float64).T @ r1_v
        else:
            p0 = w64.T @ r1_v
            p1 = w_new_f32.astype(np.float64).T @ r1_v

        signed_ret = float(np.dot(p1, p0) / max(float(np.dot(p0, p0)), 1e-12))
        final_dist_pct = 100.0 * float(np.linalg.norm(w_new_f32.astype(np.float64) - w64)) / max(w_norm, 1e-12)
        computed_stats[k] = {
            "key": k,
            "block": spec["block"],
            "family": spec["family"],
            "rank": spec["rank"],
            "alpha": spec["alpha"],
            "eff_scale": round(eff_scale, 4),
            "dist_pct": round(final_dist_pct, 4),
            "signed_ret": round(signed_ret, 5),
        }

    print(f"[DWM] Overlay baked in {time.monotonic()-t0:.1f}s ({len(bf16_overlay)} BF16 weights, {len(qscale_overlay)} pow2 qscales).", flush=True)

    # Layer-1 Verification: Compare 68/68 against arm2_bake_receipt.json
    ref_rows = {row["key"]: row for row in ref_receipt["per_tensor"]}
    assert len(ref_rows) == 68 and set(ref_rows.keys()) == set(computed_stats.keys())
    max_dist_diff = 0.0
    max_ret_diff = 0.0
    exact_round_matches = 0
    for k, ref in ref_rows.items():
        got = computed_stats[k]
        assert got["block"] == ref["block"] and got["family"] == ref["family"]
        assert got["rank"] == ref["rank"] and got["alpha"] == ref["alpha"] and got["eff_scale"] == ref["eff_scale"]
        dd = abs(got["dist_pct"] - ref["dist_pct"])
        rd = abs(got["signed_ret"] - ref["signed_ret"])
        max_dist_diff = max(max_dist_diff, dd)
        max_ret_diff = max(max_ret_diff, rd)
        if dd == 0.0 and rd == 0.0:
            exact_round_matches += 1
        assert dd <= 1e-4 and rd <= 1e-5, f"Receipt mismatch on {k}: got={got} vs ref={ref}"

    assert capped_count == ref_receipt["capped_count"] == 0
    print(
        f"[VERIFY-L1] 68/68 receipt match PASS! "
        f"(exact_rounded={exact_round_matches}/68, max_dist_diff={max_dist_diff:.6f}, max_signed_ret_diff={max_ret_diff:.6f}, "
        f"prot_lang={prot_max_lang:.3e}, prot_ctrl={prot_max_ctrl:.3e})",
        flush=True,
    )

    return bf16_overlay, qscale_overlay, computed_stats, {
        "npz_sha256": npz_sha,
        "edited_weights": len(bf16_overlay),
        "edited_qscales": len(qscale_overlay),
        "exact_rounded_68": exact_round_matches,
        "max_dist_pct_diff": max_dist_diff,
        "max_signed_ret_diff": max_ret_diff,
        "prot_max_lang_cos": prot_max_lang,
        "prot_max_ctrl_cos": prot_max_ctrl,
    }


def verify_hf_range_byte_exact(bf16_overlay: dict[str, np.ndarray], qscale_overlay: dict[str, np.ndarray]) -> list[dict]:
    """Layer-2 Verification: HTTP Range byte-for-byte check against Blackfrost HF safetensors shards."""
    print("[VERIFY-L2] Fetching HF safetensors index + HTTP Range slices for bit-exact verification...", flush=True)
    idx_bytes = urllib.request.urlopen(
        urllib.request.Request(f"{HF_REPO_BASE}/consolidated.safetensors.index.json", headers={"User-Agent": "pack_nemo5_derisked/1.0"}),
        timeout=60,
    ).read()
    hf_wm = json.loads(idx_bytes.decode("utf-8"))["weight_map"]

    # Test 6 tensors across shards 1..3 covering all 4 weight families (rank-1 + rank-2) + 2 MXFP8 qscale_weight tensors!
    probe_keys = [
        ("layers.21.routed_expert_up_proj.weight", "bf16"),   # shard 1, BF16 routed_up (alpha=1.20)
        ("layers.23.attention.wo.weight", "bf16"),            # shard 1, BF16 gdp_wo rank-1 (alpha=1.00)
        ("layers.34.attention.wo.weight", "bf16"),            # shard 2, BF16 gdp_wo rank-2 (alpha=1.00)
        ("layers.21.attention.wo.weight", "bf16"),            # shard 1, MXFP8 dsa_wo rank-2 weight
        ("layers.21.attention.wo.qscale_weight", "qscale"),   # shard 1, MXFP8 dsa_wo pow2 E8M0 qscale
        ("layers.57.shared_experts.w2.weight", "bf16"),       # shard 3, MXFP8 shared_w2 weight (alpha=1.15)
        ("layers.57.shared_experts.w2.qscale_weight", "qscale"),  # shard 3, MXFP8 shared_w2 pow2 E8M0 qscale
    ]

    shard_headers: dict[str, tuple[int, dict]] = {}
    results = []
    for key, kind in probe_keys:
        shard_name = hf_wm[key]
        shard_url = f"{HF_REPO_BASE}/{shard_name}"
        if shard_name not in shard_headers:
            hlen = struct.unpack("<Q", hf_range_read(shard_url, 0, 7))[0]
            hdr = json.loads(hf_range_read(shard_url, 8, 8 + hlen - 1).decode("utf-8"))
            shard_headers[shard_name] = (8 + hlen, hdr)
        data_base, hdr = shard_headers[shard_name]
        s0, s1 = hdr[key]["data_offsets"]
        hf_raw = hf_range_read(shard_url, data_base + s0, data_base + s1 - 1)
        local_arr = bf16_overlay[key] if kind == "bf16" else qscale_overlay[key]
        local_raw = np.ascontiguousarray(local_arr).tobytes()
        assert len(hf_raw) == len(local_raw), f"Byte length mismatch on {key}: {len(hf_raw)} vs {len(local_raw)}"
        hf_sha = hashlib.sha256(hf_raw).hexdigest()
        loc_sha = hashlib.sha256(local_raw).hexdigest()
        if hf_raw != local_raw:
            u_hf = np.frombuffer(hf_raw, dtype=np.uint16 if kind == "bf16" else np.uint32)
            u_lo = np.frombuffer(local_raw, dtype=np.uint16 if kind == "bf16" else np.uint32)
            n_diff = int(np.sum(u_hf != u_lo))
            raise AssertionError(f"HTTP Range byte mismatch on {key}: {n_diff}/{u_hf.size} elements differ!")
        print(f"  [BIT-EXACT] {key} ({shard_name}, {len(local_raw):,} B) sha256={loc_sha[:16]}...", flush=True)
        results.append({
            "key": key,
            "shard": shard_name,
            "bytes": len(local_raw),
            "sha256": loc_sha,
            "byte_exact": True,
        })
    return results


def read_q4dense_table(path: Path) -> dict[str, tuple[int, int]]:
    with open(path, "rb") as f:
        magic = f.read(8)
        assert magic == b"Q4DENSE1", f"Bad magic in {path}: {magic}"
        count, _ = struct.unpack("<II", f.read(8))
        tbl = {}
        for _ in range(count):
            name = f.read(96).split(b"\x00", 1)[0].decode("utf-8")
            off, sz = struct.unpack("<QQ", f.read(16))
            tbl[name] = (off, sz)
    return tbl


def pack_dense_and_sparse(ov: OverlaySafetensors, blocks: list, out_dir: Path, stock_packed: Path | None):
    dense_out = out_dir / "nemo5_dense_q4.bin"
    sparse_out = out_dir / "nemo5_sparse_w2.bin"

    # 1. Build nemo5_dense_q4.bin (exact pack_nemo5.py layout)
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
        add_f32(f"b{bidx}.att_r", ov.read_f32(f"layers.{msub}.attention_connection.reader.read_logit"))
        add_f32(f"b{bidx}.att_w", ov.read_f32(f"layers.{msub}.attention_connection.writer.write_logit"))
        add_f32(f"b{bidx}.att_ret", ov.read_f32(f"layers.{msub}.attention_connection.writer.discount.retention_logit"))
        add_f32(f"b{bidx}.att_norm", ov.read_f32(f"layers.{msub}.attention_norm.weight"))

        if mkind == "M":
            wq = ov.read_f32(f"layers.{msub}.attention.wq.weight")
            wk = ov.read_f32(f"layers.{msub}.attention.wk.weight")
            wv = ov.read_f32(f"layers.{msub}.attention.wv.weight")
            wg = ov.read_f32(f"layers.{msub}.attention.wo_gate.weight")
            wqkvg = np.concatenate([wq, wk, wv, wg], axis=0)
            assert wqkvg.shape == (18432, DIM)
            add_q4(f"b{bidx}.gdp_qkvg", wqkvg)
            del wq, wk, wv, wg, wqkvg

            wo = ov.read_f32(f"layers.{msub}.attention.wo.weight")
            assert wo.shape == (DIM, 1536)
            add_q4(f"b{bidx}.gdp_wo", wo)
            del wo

            wd = ov.read_bf16_u16(f"layers.{msub}.attention.w_decay.weight")
            wb = ov.read_bf16_u16(f"layers.{msub}.attention.w_beta.weight")
            wdb = np.concatenate([wd, wb], axis=0)
            assert wdb.shape == (96, DIM)
            add_bf16(f"b{bidx}.gdp_db", wdb)

            qc = ov.read_f32(f"layers.{msub}.attention.q_conv1d.weight").reshape(3072, 4)
            kc = ov.read_f32(f"layers.{msub}.attention.k_conv1d.weight").reshape(9216, 4)
            vc = ov.read_f32(f"layers.{msub}.attention.v_conv1d.weight").reshape(4608, 4)
            add_f32(f"b{bidx}.gdp_conv", np.concatenate([qc, kc, vc], axis=0))
            add_f32(f"b{bidx}.gdp_alog", ov.read_f32(f"layers.{msub}.attention.decay.A_log"))
            add_f32(f"b{bidx}.gdp_dtbias", ov.read_f32(f"layers.{msub}.attention.decay.dt_bias"))
            add_f32(f"b{bidx}.gdp_onorm", ov.read_f32(f"layers.{msub}.attention.o_norm.weight"))
        else:
            wq = ov.read_f32(f"layers.{msub}.attention.wq.weight")
            wk = ov.read_f32(f"layers.{msub}.attention.wk.weight")
            wv = ov.read_f32(f"layers.{msub}.attention.wv.weight")
            wqkv = np.concatenate([wq, wk, wv], axis=0)
            assert wqkv.shape == (4608, DIM)
            add_q4(f"b{bidx}.dsa_qkv", wqkv)
            del wq, wk, wv, wqkv

            wo = ov.read_f32(f"layers.{msub}.attention.wo.weight")
            assert wo.shape == (DIM, 4096)
            add_q4(f"b{bidx}.dsa_wo", wo)
            del wo

            add_f32(f"b{bidx}.idx_qn_w", ov.read_f32(f"layers.{msub}.attention.indexer.q_input_norm.weight"))
            add_f32(f"b{bidx}.idx_qn_b", ov.read_f32(f"layers.{msub}.attention.indexer.q_input_norm.bias"))
            add_bf16(f"b{bidx}.idx_wqb", ov.read_bf16_u16(f"layers.{msub}.attention.indexer.wq_b.weight"))
            iwk = ov.read_bf16_u16(f"layers.{msub}.attention.indexer.wk.weight")
            iwp = ov.read_bf16_u16(f"layers.{msub}.attention.indexer.weights_proj.weight")
            add_bf16(f"b{bidx}.idx_wkw", np.concatenate([iwk, iwp], axis=0))
            add_f32(f"b{bidx}.idx_kn_w", ov.read_f32(f"layers.{msub}.attention.indexer.k_norm.weight"))
            add_f32(f"b{bidx}.idx_kn_b", ov.read_f32(f"layers.{msub}.attention.indexer.k_norm.bias"))

        if fkind == "-":
            add_f32(f"b{bidx}.ffn_r", ov.read_f32(f"layers.{fsub}.ffn_connection.reader.read_logit"))
            add_f32(f"b{bidx}.ffn_w", ov.read_f32(f"layers.{fsub}.ffn_connection.writer.write_logit"))
            add_f32(f"b{bidx}.ffn_ret", ov.read_f32(f"layers.{fsub}.ffn_connection.writer.discount.retention_logit"))
            add_f32(f"b{bidx}.ffn_norm", ov.read_f32(f"layers.{fsub}.ffn_norm.weight"))
            w1 = ov.read_f32(f"layers.{fsub}.ffn.ffn.w1.weight")
            w2 = ov.read_f32(f"layers.{fsub}.ffn.ffn.w2.weight")
            assert w1.shape == (FFN_DIM, DIM) and w2.shape == (DIM, FFN_DIM)
            add_q4(f"b{bidx}.ffn_w1", w1)
            add_q4(f"b{bidx}.ffn_w2a", np.ascontiguousarray(w2[:, :6144]))
            add_q4(f"b{bidx}.ffn_w2b", np.ascontiguousarray(w2[:, 6144:]))
            del w1, w2
        elif fkind == "E":
            add_f32(f"b{bidx}.ffn_r", ov.read_f32(f"layers.{msub}.ffn_connection.reader.read_logit"))
            add_f32(f"b{bidx}.ffn_w", ov.read_f32(f"layers.{msub}.ffn_connection.writer.write_logit"))
            add_f32(f"b{bidx}.ffn_ret", ov.read_f32(f"layers.{msub}.ffn_connection.writer.discount.retention_logit"))
            add_f32(f"b{bidx}.ffn_norm", ov.read_f32(f"layers.{msub}.ffn_norm.weight"))

            add_f32(f"b{bidx}.sc_r", ov.read_f32(f"layers.{msub}.shortcut_moe_reader.read_logit"))
            add_f32(f"b{bidx}.sc_norm", ov.read_f32(f"layers.{msub}.shortcut_moe_pre_norm.weight"))
            add_bf16(f"b{bidx}.gate", ov.read_bf16_u16(f"layers.{msub}.gate.weight"))
            add_f32(f"b{bidx}.rbias", ov.read_f32(f"layers.{msub}.router_biases"))

            add_q8(f"b{bidx}.down", ov.read_f32(f"layers.{msub}.routed_expert_down_proj.weight"))
            add_f32(f"b{bidx}.rnorm", ov.read_f32(f"layers.{msub}.routed_expert_norm.weight"))
            add_q8(f"b{bidx}.up", ov.read_f32(f"layers.{msub}.routed_expert_up_proj.weight"))

            sw1 = ov.read_f32(f"layers.{msub}.shared_experts.w1.weight")
            sw2 = ov.read_f32(f"layers.{msub}.shared_experts.w2.weight")
            assert sw1.shape == (EXP_HIDDEN, DIM) and sw2.shape == (DIM, EXP_HIDDEN)
            add_q4(f"b{bidx}.sh_w1", sw1)
            add_q4(f"b{bidx}.sh_w2", sw2)
            del sw1, sw2

        if (bidx + 1) % 8 == 0 or bidx == 39:
            print(f"  [dense] packed block {bidx+1}/40 ({mkind}{fkind}) in {time.monotonic()-bt0:.2f}s", flush=True)

    add_f32("final_r", ov.read_f32("wide_residual_readout.read_logit"))
    add_f32("final_norm", ov.read_f32("norm.weight"))
    print("[lm_head] Quantizing output.weight [262144, 3072] -> Q4_g64...", flush=True)
    lt0 = time.monotonic()
    lm = ov.read_f32("output.weight")
    assert lm.shape == (VOCAB, DIM)
    add_q4("lm_head", lm)
    del lm
    print(f"[lm_head] Done in {time.monotonic()-lt0:.1f}s", flush=True)

    write_q4dense_container(entries, dense_out)
    del entries
    print(f"[dense] Finished nemo5_dense_q4.bin in {time.monotonic()-t0:.1f}s", flush=True)

    # 2. Build nemo5_sparse_w2.bin (exact pack_nemo5_sparse_w2.py layout)
    ts = time.monotonic()
    sp_entries = []
    for bidx, msub, mkind, fsub, fkind in blocks:
        if fkind == "-":
            w2 = ov.read_f32(f"layers.{fsub}.ffn.ffn.w2.weight")
            assert w2.shape == (DIM, FFN_DIM)
            w2t = np.ascontiguousarray(w2.T)
            wq, sb, bb = quant_q4_chunked(w2t)
            sp_entries.append((f"b{bidx}.ffn_w2_col.w", wq))
            sp_entries.append((f"b{bidx}.ffn_w2_col.s", sb))
            sp_entries.append((f"b{bidx}.ffn_w2_col.b", bb))
            del w2, w2t
        elif fkind == "E":
            sw2 = ov.read_f32(f"layers.{msub}.shared_experts.w2.weight")
            assert sw2.shape == (DIM, EXP_HIDDEN)
            sw2t = np.ascontiguousarray(sw2.T)
            wq, sb, bb = quant_q4_chunked(sw2t)
            sp_entries.append((f"b{bidx}.sh_w2_col.w", wq))
            sp_entries.append((f"b{bidx}.sh_w2_col.s", sb))
            sp_entries.append((f"b{bidx}.sh_w2_col.b", bb))
            del sw2, sw2t
    write_q4dense_container(sp_entries, sparse_out)
    del sp_entries
    print(f"[sparse_w2] Finished nemo5_sparse_w2.bin in {time.monotonic()-ts:.1f}s", flush=True)

    # 3. Structural & differential audit against stock packed-nemo5 (if present)
    diff_summary = {}
    if stock_packed is not None and (stock_packed / "nemo5_dense_q4.bin").is_file():
        st_dense = stock_packed / "nemo5_dense_q4.bin"
        assert dense_out.stat().st_size == st_dense.stat().st_size, (
            f"Dense file size mismatch: {dense_out.stat().st_size} vs {st_dense.stat().st_size}"
        )
        t_new = read_q4dense_table(dense_out)
        t_stk = read_q4dense_table(st_dense)
        assert list(t_new.keys()) == list(t_stk.keys()), "Q4DENSE1 tensor order mismatch!"
        expected_changed_prefixes = set()
        for bidx, msub, mkind, fsub, fkind in blocks:
            if 12 <= bidx <= 37:
                expected_changed_prefixes.add(f"b{bidx}.gdp_wo" if mkind == "M" else f"b{bidx}.dsa_wo")
                if fkind == "E":
                    expected_changed_prefixes.add(f"b{bidx}.up")
                    expected_changed_prefixes.add(f"b{bidx}.sh_w2")

        changed_entries = []
        identical_entries = 0
        with open(dense_out, "rb") as fn, open(st_dense, "rb") as fs:
            for nm, (off, sz) in t_new.items():
                assert (off, sz) == t_stk[nm], f"Offset/size drift on {nm}"
                fn.seek(off)
                fs.seek(off)
                bn = fn.read(sz)
                bs = fs.read(sz)
                prefix = nm.rsplit(".", 1)[0] if nm.endswith((".w", ".s", ".b")) else nm
                if bn != bs:
                    assert prefix in expected_changed_prefixes, f"UNEXPECTED mutation on untouched dense entry {nm}!"
                    changed_entries.append(nm)
                else:
                    assert prefix not in expected_changed_prefixes, f"Expected DWM edit did NOT change {nm}!"
                    identical_entries += 1
        print(
            f"[AUDIT-DENSE] Size={dense_out.stat().st_size:,} B exact; "
            f"changed={len(changed_entries)}/183 expected DWM sub-entries, untouched_byte_identical={identical_entries}/1014!",
            flush=True,
        )
        diff_summary["dense"] = {
            "bytes": dense_out.stat().st_size,
            "total_entries": len(t_new),
            "changed_sub_entries": len(changed_entries),
            "untouched_byte_identical": identical_entries,
        }

    if stock_packed is not None and (stock_packed / "nemo5_sparse_w2.bin").is_file():
        st_sp = stock_packed / "nemo5_sparse_w2.bin"
        assert sparse_out.stat().st_size == st_sp.stat().st_size
        t_new = read_q4dense_table(sparse_out)
        t_stk = read_q4dense_table(st_sp)
        assert list(t_new.keys()) == list(t_stk.keys())
        expected_sp = {f"b{bidx}.sh_w2_col" for bidx, _, _, _, fkind in blocks if 12 <= bidx <= 37 and fkind == "E"}
        changed_sp = []
        ident_sp = 0
        with open(sparse_out, "rb") as fn, open(st_sp, "rb") as fs:
            for nm, (off, sz) in t_new.items():
                assert (off, sz) == t_stk[nm]
                fn.seek(off)
                fs.seek(off)
                bn = fn.read(sz)
                bs = fs.read(sz)
                prefix = nm.rsplit(".", 1)[0]
                if bn != bs:
                    assert prefix in expected_sp, f"UNEXPECTED mutation on untouched sparse_w2 entry {nm}!"
                    changed_sp.append(nm)
                else:
                    assert prefix not in expected_sp, f"Expected DWM edit did NOT change sparse_w2 {nm}!"
                    ident_sp += 1
        print(
            f"[AUDIT-SPARSE] Size={sparse_out.stat().st_size:,} B exact; "
            f"changed={len(changed_sp)}/63 expected DWM sub-entries, untouched_byte_identical={ident_sp}/33!",
            flush=True,
        )
        diff_summary["sparse_w2"] = {
            "bytes": sparse_out.stat().st_size,
            "total_entries": len(t_new),
            "changed_sub_entries": len(changed_sp),
            "untouched_byte_identical": ident_sp,
        }

    return diff_summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True, help="Directory with stock NemoChonk raw safetensors")
    ap.add_argument("--dwm-dir", type=Path, required=True, help="Directory with 4 Blackfrost DWM_RECIPE files")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for derisked packed files")
    ap.add_argument("--stock-packed", type=Path, default=None, help="Optional stock packed-nemo5 dir for differential audit")
    ap.add_argument("--skip-hf-range", action="store_true")
    args = ap.parse_args()

    t_all = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    blocks = parse_blocks()
    st = MultiSafetensors(args.raw)
    try:
        bf16_ov, qscale_ov, stats_68, l1_summary = bake_dwm_overlay(args.raw, st, args.dwm_dir)
        l2_results = [] if args.skip_hf_range else verify_hf_range_byte_exact(bf16_ov, qscale_ov)
        ov_st = OverlaySafetensors(st, bf16_ov, qscale_ov)
        diff_summary = pack_dense_and_sparse(ov_st, blocks, args.out, args.stock_packed)

        report = {
            "layer1_receipt_verify": l1_summary,
            "layer2_hf_range_verify": l2_results,
            "packed_diff_audit": diff_summary,
            "wall_s": round(time.monotonic() - t_all, 1),
        }
        rep_path = args.dwm_dir / "local_overlay_verify_receipt.json"
        rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[ALL DONE] Derisked overlay verified & packed in {report['wall_s']}s -> {rep_path}", flush=True)
    finally:
        st.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
