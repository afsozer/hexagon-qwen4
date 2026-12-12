#!/usr/bin/env python3
"""Pack a Qwen4-35B-A3B recurrent-depth loop sidecar (mlx_serve_looped_qwen4_exp_v1)
into a flat 128-byte-aligned Q4LP v1 binary for hexagon-qwen4.

Supports mlx_serve_looped_qwen4_exp_v1 sidecar exports (loop_adapter_mlx.safetensors + .json):
  - rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX (36 tensors, pre-folded *_tanh, commit_p1, Auto thresholds)
  - sliderforthewin/Looped-Qwen4-35B-A3B default_t3 (54 tensors, raw + *_tanh copies)

Enforces:
  1. Fail-closed rejection of any non-zero LoRA tensors (*.a_t, *.b_eff_t, *.lora_a, *.lora_b).
  2. Single-tanh folding: uses pre-folded *_tanh directly when present (never double-tanh);
     otherwise folds tanh() once in FP32 when delta_rms_match is true.
  3. Pre-folds (1.0 + norm.weight) in FP32 for all zero-centered sidecar norms.
  4. Transposes all 10 BF16 projection matrices to row-major [out_dim, in_dim] for bf16_gemv_par.
"""

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path

import numpy as np

Q4LP_MAGIC = b"Q4LP"
Q4LP_VERSION = 1

FLAG_DELTA_RMS_MATCH = 1 << 0
FLAG_S_HAT_MUL_REF = 1 << 1
FLAG_COMMIT_P1 = 1 << 2
FLAG_SYNDROME_AUTO = 1 << 3


def load_safetensors(path: Path) -> dict[str, tuple[str, list[int], bytes]]:
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        data_off = 8 + hdr_len
        out = {}
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            s, e = meta["data_offsets"]
            f.seek(data_off + s)
            out[k] = (meta["dtype"], meta["shape"], f.read(e - s))
        return out


def to_f32(entry: tuple[str, list[int], bytes]) -> np.ndarray:
    dtype, shape, raw = entry
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32).reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape).copy()
    raise ValueError(f"Unsupported tensor dtype: {dtype}")


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = a.view(np.uint32)
    # Round-to-nearest-even
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding_bias) >> 16).astype(np.uint16)


def to_bf16_u16(entry: tuple[str, list[int], bytes]) -> np.ndarray:
    dtype, shape, raw = entry
    if dtype == "BF16":
        return np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
    return f32_to_bf16_u16(to_f32(entry)).reshape(shape)


def check_fail_closed_loras(tensors: dict) -> None:
    for k, entry in tensors.items():
        if k.endswith((".a_t", ".b_eff_t", ".lora_a", ".lora_b")):
            arr = to_f32(entry)
            max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
            if max_abs > 0.0:
                raise SystemExit(f"ERROR: non-zero LoRA tensor {k!r} (max_abs={max_abs}); Q4LP only supports zero-LoRA pure recurrence.")


def pick_folded_gate(tensors: dict, tanh_key: str, raw_key: str, *, apply_tanh: bool, one_plus: bool) -> np.ndarray:
    """Return FP32 gate vector without double-applying tanh."""
    if apply_tanh and tanh_key in tensors:
        v = to_f32(tensors[tanh_key]).reshape(-1)
        if raw_key in tensors:
            raw = to_f32(tensors[raw_key]).reshape(-1)
            expected = (1.0 + np.tanh(raw - 1.0)) if one_plus else np.tanh(raw)
            diff = float(np.max(np.abs(v - expected)))
            if diff > 1e-4:
                raise SystemExit(f"ERROR: {tanh_key} vs folded {raw_key} mismatch (max_diff={diff})")
        return v.astype(np.float32)
    if raw_key in tensors:
        raw = to_f32(tensors[raw_key]).reshape(-1)
        if apply_tanh:
            return ((1.0 + np.tanh(raw - 1.0)) if one_plus else np.tanh(raw)).astype(np.float32)
        return raw.astype(np.float32)
    if tanh_key in tensors:
        return to_f32(tensors[tanh_key]).reshape(-1).astype(np.float32)
    raise KeyError(f"Neither {tanh_key!r} nor {raw_key!r} found in sidecar")


def pack_sidecar(src_dir_or_file: Path, out_path: Path) -> None:
    if src_dir_or_file.is_dir():
        st_path = src_dir_or_file / "loop_adapter_mlx.safetensors"
        js_path = src_dir_or_file / "loop_adapter_mlx.json"
    else:
        st_path = src_dir_or_file
        js_path = src_dir_or_file.with_suffix(".json")

    if not st_path.is_file() or not js_path.is_file():
        raise SystemExit(f"ERROR: missing sidecar pair ({st_path}, {js_path})")

    meta = json.loads(js_path.read_text(encoding="utf-8"))
    if "loop_config" in meta and "core_start" not in meta:
        meta = dict(meta["loop_config"])
    tensors = load_safetensors(st_path)
    check_fail_closed_loras(tensors)

    core_start = int(meta["core_start"])
    core_end = int(meta["core_end"])
    hc_count = int(meta["hc_count"])
    hidden_size = int(meta["hidden_size"])
    num_passes = int(meta["num_passes"])
    mixer_layers = sorted(int(x) for x in meta["mixer_layers"])
    mixer_source = str(meta.get("mixer_source", "core_exit"))
    s_hat_mode = str(meta.get("s_hat_mode", "rms_match"))
    delta_rms_match = bool(meta.get("delta_rms_match", True))
    sushi_compat = bool(meta.get("sushi_compat", False))
    loop_cd_omega = float(meta.get("loop_cd_omega", 0.0))
    cache_policy = str(meta.get("cache_policy", "per_pass"))
    syn_cfg = meta.get("syndrome_early_exit") or {}
    syn_enabled = bool(syn_cfg.get("enabled", False))
    tau_p1 = float(syn_cfg.get("tau_p1", 2.536153))
    tau_p2 = float(syn_cfg.get("tau_p2", 2.607781))

    if mixer_source != "core_exit":
        raise SystemExit(f"ERROR: unsupported mixer_source={mixer_source!r}")
    if hc_count != 4 or hidden_size != 2048:
        raise SystemExit(f"ERROR: expected hc_count=4, hidden_size=2048; got {hc_count}, {hidden_size}")
    if len(mixer_layers) > 8:
        raise SystemExit(f"ERROR: too many mixer layers ({len(mixer_layers)} > 8)")
    if num_passes < 2 or num_passes > 4:
        raise SystemExit(f"ERROR: unsupported num_passes={num_passes}")

    cd = hc_count * hidden_size
    apply_tanh = delta_rms_match and not sushi_compat

    # Verify whether keys are pre-folded mlx_serve_looped_qwen4_exp_v1 or raw PyTorch sidecar
    if "workspace_entry.entry_a_t" in tensors:
        ws_a_t = to_bf16_u16(tensors["workspace_entry.entry_a_t"])  # [2*CD, rank]
        ws_b_t = to_bf16_u16(tensors["workspace_entry.entry_b_t"])  # [rank, CD]
        rank = int(ws_a_t.shape[1])
        assert ws_a_t.shape == (2 * cd, rank) and ws_b_t.shape == (rank, cd)
        # Transpose to row-major [out_dim, in_dim] for bf16_gemv_par
        ws_a_rm = np.ascontiguousarray(ws_a_t.T)  # [rank, 2*CD]
        ws_b_rm = np.ascontiguousarray(ws_b_t.T)  # [CD, rank]
        ws_scale_s = (1.0 + to_f32(tensors["workspace_entry.norm_s.weight"]).reshape(-1)).astype(np.float32)
        ws_scale_a = (1.0 + to_f32(tensors["workspace_entry.norm_a.weight"]).reshape(-1)).astype(np.float32)

        ws_gs = []
        ws_gm = []
        for p in range(1, num_passes):
            gs = to_f32(tensors[f"pass.{p}.workspace_entry.gs_tanh"]).reshape(-1).astype(np.float32)
            gm = pick_folded_gate(
                tensors,
                f"pass.{p}.workspace_entry.gm_tanh",
                f"pass.{p}.workspace_entry.gm",
                apply_tanh=apply_tanh,
                one_plus=False,
            )
            ws_gs.append(gs)
            ws_gm.append(gm)

        mix_scales = []
        mix_a_rm = []
        mix_b_rm = []
        mix_dk = [[None] * len(mixer_layers) for _ in range(num_passes - 1)]
        mix_ga = [[None] * len(mixer_layers) for _ in range(num_passes - 1)]
        for mi, lid in enumerate(mixer_layers):
            mix_scales.append((1.0 + to_f32(tensors[f"mixer.{lid}.norm.weight"]).reshape(-1)).astype(np.float32))
            ma_t = to_bf16_u16(tensors[f"mixer.{lid}.mix_a_t"])  # [CD, rank]
            mb_t = to_bf16_u16(tensors[f"mixer.{lid}.mix_b_t"])  # [rank, CD]
            assert ma_t.shape == (cd, rank) and mb_t.shape == (rank, cd)
            mix_a_rm.append(np.ascontiguousarray(ma_t.T))  # [rank, CD]
            mix_b_rm.append(np.ascontiguousarray(mb_t.T))  # [CD, rank]
            for p in range(1, num_passes):
                dk = pick_folded_gate(
                    tensors,
                    f"pass.{p}.mixer.{lid}.one_plus_dkappa_tanh",
                    f"pass.{p}.mixer.{lid}.one_plus_dkappa",
                    apply_tanh=apply_tanh,
                    one_plus=True,
                )
                ga = pick_folded_gate(
                    tensors,
                    f"pass.{p}.mixer.{lid}.gamma_tanh",
                    f"pass.{p}.mixer.{lid}.gamma",
                    apply_tanh=apply_tanh,
                    one_plus=False,
                )
                mix_dk[p - 1][mi] = dk
                mix_ga[p - 1][mi] = ga
    else:
        raise SystemExit("ERROR: expected pre-folded mlx_serve_looped_qwen4_exp_v1 tensors (workspace_entry.entry_a_t).")

    flags = 0
    if delta_rms_match:
        flags |= FLAG_DELTA_RMS_MATCH
    if s_hat_mode == "mul_ref_rms":
        flags |= FLAG_S_HAT_MUL_REF
    if cache_policy == "commit_p1":
        flags |= FLAG_COMMIT_P1
    if syn_enabled:
        flags |= FLAG_SYNDROME_AUTO

    ml_padded = mixer_layers + [-1] * (8 - len(mixer_layers))
    header = struct.pack(
        "<4s9I8i3f16I",
        Q4LP_MAGIC,
        Q4LP_VERSION,
        core_start,
        core_end,
        hc_count,
        hidden_size,
        rank,
        num_passes,
        len(mixer_layers),
        flags,
        *ml_padded,
        tau_p1,
        tau_p2,
        loop_cd_omega,
        *([0] * 16),
    )
    assert len(header) == 148, f"unexpected header len {len(header)}"
    # Pad header to 256 bytes for clean cacheline alignment
    header_padded = header + b"\x00" * (256 - len(header))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header_padded)
        # FP32 vectors
        f.write(ws_scale_s.tobytes())
        f.write(ws_scale_a.tobytes())
        for p_idx in range(num_passes - 1):
            f.write(ws_gs[p_idx].tobytes())
            f.write(ws_gm[p_idx].tobytes())
        for mi in range(len(mixer_layers)):
            f.write(mix_scales[mi].tobytes())
            for p_idx in range(num_passes - 1):
                f.write(mix_dk[p_idx][mi].tobytes())
                f.write(mix_ga[p_idx][mi].tobytes())
        # BF16 row-major matrices
        f.write(ws_a_rm.tobytes())
        f.write(ws_b_rm.tobytes())
        for mi in range(len(mixer_layers)):
            f.write(mix_a_rm[mi].tobytes())
            f.write(mix_b_rm[mi].tobytes())

    size_b = out_path.stat().st_size
    print(
        f"Packed {st_path.name} -> {out_path} ({size_b:,} B = {size_b / (1024*1024):.2f} MiB) | "
        f"core=L{core_start}..{core_end-1} T={num_passes} rank={rank} mixers={mixer_layers} "
        f"policy={cache_policy} syn={syn_enabled} (tau={tau_p1:.6f}/{tau_p2:.6f}) "
        f"max|gs1|={float(np.max(np.abs(ws_gs[0]))):.4f} max|gm1|={float(np.max(np.abs(ws_gm[0]))):.4f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack Qwen4 loop sidecar to Q4LP v1 binary")
    ap.add_argument("src", type=Path, help="Sidecar directory or .safetensors path")
    ap.add_argument("-o", "--out", type=Path, default=Path("packed/qwen4_loop.bin"), help="Output .bin path")
    args = ap.parse_args()
    pack_sidecar(args.src, args.out)


if __name__ == "__main__":
    main()
