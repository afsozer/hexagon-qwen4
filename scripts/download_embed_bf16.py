#!/usr/bin/env python3
"""
Stream the untouched 1.02 GB BF16 input token embedding table (248,320 x 2,048 x 2B)
directly from Qwen/Qwen4-35B-A3B on Hugging Face into `qwen4_embed_bf16.bin` via
HTTP Range requests -- zero temporary storage required.

Auto-detected by `qwen4_ventuno --embed qwen4_embed_bf16.bin` via exact file size
(1,017,118,720 bytes = 248,320 rows x 4,096 B/row).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import struct
import sys
import threading
import time
import urllib.request
from pathlib import Path

VOCAB = 248320
DIM = 2048
ROW_BYTES = DIM * 2
TOTAL_BYTES = VOCAB * ROW_BYTES  # 1,017,118,720 bytes
KEY_CANDIDATES = (
    "model.language_model.embed_tokens.weight",
    "language_model.model.embed_tokens.weight",
)


def hf_headers(extra=None):
    h = {"User-Agent": "hexagon-qwen4-v75/1.0"}
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    if extra:
        h.update(extra)
    return h


def http_get(url: str, start: int | None = None, end: int | None = None, timeout: int = 30) -> bytes:
    extra = {"Range": f"bytes={start}-{end}"} if (start is not None and end is not None) else None
    req = urllib.request.Request(url, headers=hf_headers(extra))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def resolve_embed_range(endpoint: str, repo: str, rev: str):
    base = f"{endpoint.rstrip('/')}/{repo}/resolve/{rev}"
    idx = json.loads(http_get(f"{base}/model.safetensors.index.json").decode("utf-8"))
    wm = idx["weight_map"]
    key = next((k for k in KEY_CANDIDATES if k in wm), None)
    if not key:
        raise RuntimeError(f"embed_tokens.weight not found in {repo}")
    url = f"{base}/{wm[key]}"
    hdr = http_get(url, 0, 131071)
    hlen = struct.unpack("<Q", hdr[:8])[0]
    if 8 + hlen > len(hdr):
        hdr = http_get(url, 0, 8 + hlen - 1)
    meta = json.loads(hdr[8 : 8 + hlen].decode("utf-8"))
    info = meta[key]
    if info.get("dtype") != "BF16" or info.get("shape") != [VOCAB, DIM]:
        raise RuntimeError(f"Unexpected tensor {key}: {info}")
    o0, o1 = info["data_offsets"]
    if (o1 - o0) != TOTAL_BYTES:
        raise RuntimeError(f"Unexpected size {o1 - o0} != {TOTAL_BYTES}")
    return url, 8 + hlen + o0, key


def verify_against_q8(bf16_path: Path, q8_path: Path) -> None:
    if not q8_path.is_file():
        return
    def bf16(u): return struct.unpack("<f", struct.pack("<I", u << 16))[0]
    dot = na = nb = err2 = 0.0
    with bf16_path.open("rb") as f16, q8_path.open("rb") as f8:
        for tok in (0, 100, 1000, 11751, 96328, 101850, 200000):
            f16.seek(tok * ROW_BYTES)
            f8.seek(tok * 2176)
            bfr = struct.unpack("<2048H", f16.read(ROW_BYTES))
            raw = f8.read(2176)
            w = raw[:2048]
            sc = struct.unpack("<32H", raw[2048:2112])
            bi = struct.unpack("<32H", raw[2112:2176])
            for g in range(32):
                fs, fb = bf16(sc[g]), bf16(bi[g])
                for i in range(64):
                    vq = w[g * 64 + i] * fs + fb
                    vb = bf16(bfr[g * 64 + i])
                    dot += vq * vb
                    na += vq * vq
                    nb += vb * vb
                    err2 += (vq - vb) ** 2
    cos = dot / (math.sqrt(na * nb) + 1e-12)
    rel = math.sqrt(err2 / (nb + 1e-12)) * 100.0
    print(f"[embed-bf16] Verified vs qwen4_embed.bin (Q8): cosine={cos:.6f}, Q8 rel_err={rel:.3f}%", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path, help="Output path, e.g. /path/to/qwen4-packed/qwen4_embed_bf16.bin")
    ap.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--rev", default="main")
    ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk-mb", type=int, default=8)
    args = ap.parse_args()

    out_path = args.output.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")

    if out_path.is_file() and out_path.stat().st_size == TOTAL_BYTES:
        print(f"[embed-bf16] Already complete: {out_path} ({TOTAL_BYTES / 1e9:.3f} GB)")
        verify_against_q8(out_path, out_path.parent / "qwen4_embed.bin")
        return 0

    url, src_off, key = resolve_embed_range(args.endpoint, args.repo, args.rev)
    print(f"[embed-bf16] Streaming {key} ({TOTAL_BYTES / 1e9:.3f} GB) -> {out_path}", flush=True)

    chunk = args.chunk_mb * 1024 * 1024
    ranges = []
    off = 0
    while off < TOTAL_BYTES:
        cur = min(chunk, TOTAL_BYTES - off)
        ranges.append((off, cur))
        off += cur

    fd = os.open(str(tmp_path), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    os.ftruncate(fd, TOTAL_BYTES)
    mu = threading.Lock()
    done_bytes = 0
    t0 = time.monotonic()
    last_log = t0

    def fetch_slice(dst_off: int, length: int) -> None:
        nonlocal done_bytes, last_log
        s0 = src_off + dst_off
        s1 = s0 + length - 1
        last_err = None
        for attempt in range(8):
            try:
                req = urllib.request.Request(url, headers=hf_headers({"Range": f"bytes={s0}-{s1}"}))
                with urllib.request.urlopen(req, timeout=45) as resp:
                    buf = bytearray()
                    while len(buf) < length:
                        part = resp.read(min(1048576, length - len(buf)))
                        if not part:
                            break
                        buf.extend(part)
                    if len(buf) != length:
                        raise IOError(f"Short read {len(buf)}/{length}")
                    mv = memoryview(buf)
                    wpos = 0
                    while wpos < length:
                        nw = os.pwrite(fd, mv[wpos:], dst_off + wpos)
                        if nw <= 0:
                            raise IOError("Short pwrite")
                        wpos += nw
                    with mu:
                        done_bytes += length
                        now = time.monotonic()
                        if now - last_log >= 5.0:
                            dt = max(now - t0, 1e-3)
                            print(
                                f"  [embed-bf16] {done_bytes / 1e9:.2f}/{TOTAL_BYTES / 1e9:.2f} GB "
                                f"({done_bytes / dt / 1e6:.1f} MB/s)",
                                flush=True,
                            )
                            last_log = now
                    return
            except Exception as e:
                last_err = e
                time.sleep(min(2.0 * (attempt + 1), 15.0))
        raise RuntimeError(f"Slice {dst_off} failed: {last_err}")

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(fetch_slice, o, n) for (o, n) in ranges]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
        os.fsync(fd)
    finally:
        os.close(fd)

    tmp_path.replace(out_path)
    dt = max(time.monotonic() - t0, 1e-3)
    print(f"[embed-bf16] COMPLETE! {out_path} ({TOTAL_BYTES / 1e9:.3f} GB) in {dt:.1f}s ({TOTAL_BYTES / dt / 1e6:.1f} MB/s)", flush=True)
    verify_against_q8(out_path, out_path.parent / "qwen4_embed.bin")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
