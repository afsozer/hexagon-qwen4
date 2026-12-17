#!/usr/bin/env python3
"""
mac_kv_cartridge.py — Cross-device Mac <-> Android `.q4pc` KV Cartridge Manager.

Inspects, compresses (zstd), and transfers Q4PC0001 prefix cache cartridges between
Apple Silicon macOS (`qwen4_mac`) and Android Snapdragon 8 Elite (`qwen4_android` / Hexa).

Because `q4_pc_hdr_t`, `kv_page_t`, `q4_state_f16_t`, and `q4_pc_model_fingerprint`
are 100% platform-agnostic across ARM64 macOS and ARM64 Android, a 4K-64K document
prefilled on Mac restores on phone in <150 ms with zero re-prefill.

Usage:
  # Inspect a local .q4pc cartridge
  python3 scripts/mac_kv_cartridge.py inspect path/to/file.q4pc

  # Prefill a document on Mac into a .q4pc cartridge
  python3 scripts/mac_kv_cartridge.py prefill --model-dir ./packed --file dossier.txt --out-dir ./kvcache

  # Push a .q4pc cartridge to Android phone (optional zstd wire compression)
  python3 scripts/mac_kv_cartridge.py push path/to/file.q4pc --phone-dir /data/local/tmp/qwen4/kvcache

MIT License.
"""

import argparse
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

HDR_FMT = "<8sIIQQIiIIqqiiiiiifII7I"
HDR_SIZE = struct.calcsize(HDR_FMT)
assert HDR_SIZE == 128, f"Expected 128B q4_pc_hdr_t, got {HDR_SIZE}"


def parse_header(path: Path) -> dict:
    with open(path, "rb") as f:
        raw = f.read(HDR_SIZE)
    if len(raw) != HDR_SIZE:
        raise ValueError(f"{path}: truncated header ({len(raw)} bytes)")
    vals = struct.unpack(HDR_FMT, raw)
    magic = vals[0].decode("ascii", errors="replace")
    if magic != "Q4PC0001":
        raise ValueError(f"{path}: bad magic {magic!r}")
    return {
        "magic": magic,
        "version": vals[1],
        "flags": vals[2],
        "model_fp": vals[3],
        "tokens_hash": vals[4],
        "n_tokens": vals[5],
        "rope_delta": vals[6],
        "n_fa_pages": vals[7],
        "n_qsa_blocks": vals[8],
        "ple_prev1": vals[9],
        "ple_prev2": vals[10],
        "mtp_pos": vals[11],
        "mtp_kv_base": vals[12],
        "mtp_kv_len": vals[13],
        "mtp_pages": vals[14],
        "mtp_has_seed": vals[15],
        "mtp_seed_tok": vals[16],
        "mtp_seed_margin": vals[17],
        "kv_page_bytes": vals[18],
        "ssm_elem_bytes": vals[19],
        "file_bytes": path.stat().st_size,
    }


def cmd_inspect(args):
    p = Path(args.path)
    h = parse_header(p)
    print(f"Cartridge : {p} ({h['file_bytes'] / (1024*1024):.2f} MiB)")
    print(f"Magic/Ver : {h['magic']} v{h['version']} | flags=0x{h['flags']:x} (has_mtp={h['flags'] & 1})")
    print(f"Model FP  : 0x{h['model_fp']:016x}")
    print(f"Tokens    : {h['n_tokens']} (hash=0x{h['tokens_hash']:016x}, rope_delta={h['rope_delta']})")
    print(f"Layout    : fa_pages={h['n_fa_pages']} ({h['kv_page_bytes']} B/page), qsa_blocks={h['n_qsa_blocks']}, ssm_elem={h['ssm_elem_bytes']} B")
    if h["flags"] & 1:
        print(f"MTP State : pos={h['mtp_pos']} kv_len={h['mtp_kv_len']} pages={h['mtp_pages']} seed_tok={h['mtp_seed_tok']}")


def cmd_prefill(args):
    repo_dir = Path(__file__).resolve().parent.parent
    engine = Path(args.engine) if args.engine else (repo_dir / "build" / "qwen4_mac")
    if not engine.exists():
        raise FileNotFoundError(f"Mac engine not found at {engine}. Build with clang -O3 first.")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(engine),
        "--dir", args.model_dir,
        "--dense", args.dense,
        "--prompt-file", args.file,
        "--kv-dir", str(out_dir),
        "--prefill-only",
        "--threads", str(args.threads),
        "--cache-mb", str(args.cache_mb),
    ]
    if args.chat:
        cmd.append("--chat")
    if args.mtp > 0:
        cmd += ["--mtp", str(args.mtp)]
    print(f"[mac_kv_cartridge] Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    newest = sorted(out_dir.glob("*.q4pc"), key=lambda x: x.stat().st_mtime, reverse=True)
    if newest:
        h = parse_header(newest[0])
        print(f"[mac_kv_cartridge] Ready: {newest[0]} ({h['n_tokens']} tok, {h['file_bytes']/(1024*1024):.2f} MiB, fp=0x{h['model_fp']:016x})")


def cmd_push(args):
    p = Path(args.path)
    h = parse_header(p)
    adb_cmd = args.adb_wrapper
    remote_dir = args.phone_dir.rstrip("/")
    remote_path = f"{remote_dir}/{p.name}"
    t0 = time.perf_counter()
    subprocess.run([adb_cmd, "shell", f"mkdir -p {remote_dir}"], check=True)

    zstd_bin = shutil.which("zstd")
    use_zstd = (not args.no_compress) and (zstd_bin is not None)
    if use_zstd:
        # Check if phone has zstd or gzip; fallback cleanly to raw adb push
        chk = subprocess.run([adb_cmd, "shell", "command -v zstd >/dev/null 2>&1 && echo YES || echo NO"],
                             capture_output=True, text=True)
        if "YES" not in chk.stdout:
            use_zstd = False

    if use_zstd:
        zpath = p.with_suffix(p.suffix + ".zst")
        subprocess.run([zstd_bin, "-3", "-f", str(p), "-o", str(zpath)], check=True)
        ratio = 100.0 * zpath.stat().st_size / p.stat().st_size
        print(f"[mac_kv_cartridge] Compressed {p.name}: {p.stat().st_size/1e6:.1f} MB -> {zpath.stat().st_size/1e6:.1f} MB ({ratio:.1f}%)")
        subprocess.run([adb_cmd, "push", str(zpath), f"{remote_path}.zst"], check=True)
        subprocess.run([adb_cmd, "shell", f"zstd -d -f {remote_path}.zst -o {remote_path}.tmp && mv {remote_path}.tmp {remote_path} && rm -f {remote_path}.zst"], check=True)
        zpath.unlink(missing_ok=True)
    else:
        subprocess.run([adb_cmd, "push", str(p), f"{remote_path}.tmp"], check=True)
        subprocess.run([adb_cmd, "shell", f"mv {remote_path}.tmp {remote_path}"], check=True)

    dt = time.perf_counter() - t0
    print(f"[mac_kv_cartridge] Pushed {p.name} ({h['n_tokens']} tok, fp=0x{h['model_fp']:016x}) to {remote_path} in {dt:.2f}s")


def main():
    ap = argparse.ArgumentParser(description="Mac <-> Phone .q4pc KV Cartridge tool")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_i = sub.add_parser("inspect", help="Inspect a .q4pc cartridge header")
    sp_i.add_argument("path")
    sp_i.set_defaults(func=cmd_inspect)

    sp_p = sub.add_parser("prefill", help="Prefill a document on Mac into a .q4pc cartridge")
    sp_p.add_argument("--model-dir", required=True)
    sp_p.add_argument("--dense", default="qwen4_dense_q4.bin")
    sp_p.add_argument("--file", required=True)
    sp_p.add_argument("--out-dir", default="./kvcache")
    sp_p.add_argument("--engine", default=None)
    sp_p.add_argument("--threads", type=int, default=8)
    sp_p.add_argument("--cache-mb", type=int, default=4096)
    sp_p.add_argument("--mtp", type=int, default=0)
    sp_p.add_argument("--chat", action="store_true")
    sp_p.set_defaults(func=cmd_prefill)

    sp_u = sub.add_parser("push", help="Push a .q4pc cartridge to Android device")
    sp_u.add_argument("path")
    sp_u.add_argument("--phone-dir", default="/data/local/tmp/qwen4/kvcache")
    sp_u.add_argument("--adb-wrapper", default="adb")
    sp_u.add_argument("--no-compress", action="store_true")
    sp_u.set_defaults(func=cmd_push)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
