#!/usr/bin/env python3
"""
Stream the 128 BF16 Engram (PLE n-gram embedding) shards (~40.96 GB) directly from
Qwen/Qwen4-35B-A3B on Hugging Face into a single flat `qwen4_engram_bf16.bin` file
using HTTP Range requests and os.pwrite() -- zero temporary storage required and
fully resumable per shard.

Output layout:
  128 shards x 1,250,028 rows x 128 BF16 dims x 2 bytes = 40,960,917,504 bytes.
  Auto-detected by `qwen4_ventuno --engram qwen4_engram_bf16.bin` via exact file size.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

N_SHARDS = 128
ROWS_PER_SHARD = 1250028
HDIM = 128
SHARD_BYTES = ROWS_PER_SHARD * HDIM * 2  # 320,007,168 bytes
TOTAL_BYTES = N_SHARDS * SHARD_BYTES     # 40,960,917,504 bytes
KEY_FMT = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"


def hf_headers(extra: Dict[str, str] | None = None) -> Dict[str, str]:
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


def resolve_shard_ranges(endpoint: str, repo: str, rev: str) -> List[Tuple[int, str, int, int]]:
    base = f"{endpoint.rstrip('/')}/{repo}/resolve/{rev}"
    idx_url = f"{base}/model.safetensors.index.json"
    print(f"[engram-bf16] Fetching index: {idx_url}", flush=True)
    idx = json.loads(http_get(idx_url).decode("utf-8"))
    wm = idx["weight_map"]

    by_file: Dict[str, List[int]] = {}
    for i in range(N_SHARDS):
        k = KEY_FMT.format(i=i)
        if k not in wm:
            raise RuntimeError(f"Missing key {k} in {repo}")
        by_file.setdefault(wm[k], []).append(i)

    print(f"[engram-bf16] Reading safetensors headers across {len(by_file)} files...", flush=True)
    plan: List[Tuple[int, str, int, int]] = []
    for fname in sorted(by_file.keys()):
        url = f"{base}/{fname}"
        hdr = http_get(url, 0, 131071)
        hlen = struct.unpack("<Q", hdr[:8])[0]
        if 8 + hlen > len(hdr):
            hdr = http_get(url, 0, 8 + hlen - 1)
        meta = json.loads(hdr[8 : 8 + hlen].decode("utf-8"))
        for i in by_file[fname]:
            k = KEY_FMT.format(i=i)
            info = meta[k]
            if info.get("dtype") != "BF16" or info.get("shape") != [ROWS_PER_SHARD, HDIM]:
                raise RuntimeError(f"Unexpected tensor {k}: {info}")
            o0, o1 = info["data_offsets"]
            if (o1 - o0) != SHARD_BYTES:
                raise RuntimeError(f"Unexpected byte size for {k}: {o1 - o0} != {SHARD_BYTES}")
            plan.append((i, url, 8 + hlen + o0, SHARD_BYTES))

    plan.sort(key=lambda x: x[0])
    assert len(plan) == N_SHARDS
    return plan


def download_shard(
    fd: int,
    shard_id: int,
    url: str,
    src_off: int,
    length: int,
    chunk_mb: int,
    on_bytes,
) -> int:
    dst_base = shard_id * SHARD_BYTES
    chunk = chunk_mb * 1024 * 1024
    done = 0
    while done < length:
        cur = min(chunk, length - done)
        s0 = src_off + done
        s1 = s0 + cur - 1
        last_err = None
        for attempt in range(8):
            try:
                req = urllib.request.Request(url, headers=hf_headers({"Range": f"bytes={s0}-{s1}"}))
                with urllib.request.urlopen(req, timeout=45) as resp:
                    buf = bytearray()
                    while len(buf) < cur:
                        part = resp.read(min(1048576, cur - len(buf)))
                        if not part:
                            break
                        buf.extend(part)
                    if len(buf) != cur:
                        raise IOError(f"Short read {len(buf)}/{cur} on shard {shard_id}")
                    mv = memoryview(buf)
                    wpos = 0
                    while wpos < cur:
                        nw = os.pwrite(fd, mv[wpos:], dst_base + done + wpos)
                        if nw <= 0:
                            raise IOError("Short pwrite")
                        wpos += nw
                    on_bytes(cur)
                    last_err = None
                    break
            except Exception as e:
                last_err = e
                time.sleep(min(2.0 * (attempt + 1), 15.0))
        if last_err is not None:
            raise RuntimeError(f"Shard {shard_id} failed at offset {done}: {last_err}")
        done += cur
    return shard_id


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path, help="Output path, e.g. /path/to/qwen4-packed/qwen4_engram_bf16.bin")
    ap.add_argument("--repo", default="Qwen/Qwen4-35B-A3B", help="HF repo containing BF16 Engram shards")
    ap.add_argument("--rev", default="main", help="HF revision")
    ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    ap.add_argument("--workers", type=int, default=6, help="Parallel shard download threads (default: 6)")
    ap.add_argument("--chunk-mb", type=int, default=8, help="HTTP Range chunk size in MiB (default: 8)")
    args = ap.parse_args()

    out_path = args.output.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path.with_suffix(out_path.suffix + ".done.json")

    done_shards = set()
    if ckpt_path.is_file() and out_path.is_file() and out_path.stat().st_size == TOTAL_BYTES:
        try:
            done_shards = set(json.loads(ckpt_path.read_text()))
        except Exception:
            done_shards = set()

    if len(done_shards) == N_SHARDS:
        print(f"[engram-bf16] Already complete: {out_path} ({TOTAL_BYTES / 1e9:.3f} GB)")
        return 0

    plan = resolve_shard_ranges(args.endpoint, args.repo, args.rev)
    todo = [item for item in plan if item[0] not in done_shards]
    print(
        f"[engram-bf16] Output: {out_path} ({TOTAL_BYTES / 1e9:.3f} GB) | "
        f"done={len(done_shards)}/128 todo={len(todo)} workers={args.workers}",
        flush=True,
    )

    # Write checkpoint marker before pre-allocating so an early Ctrl-C during shard 0
    # never leaves a sparse 40.96 GB zero-filled file looking complete to the engine.
    ckpt_path.write_text(json.dumps(sorted(done_shards)))
    fd = os.open(str(out_path), os.O_RDWR | os.O_CREAT, 0o644)
    os.ftruncate(fd, TOTAL_BYTES)

    mu = threading.Lock()
    bytes_dl = 0
    t0 = time.monotonic()
    last_log = t0

    def on_bytes(n: int) -> None:
        nonlocal bytes_dl, last_log
        with mu:
            bytes_dl += n
            now = time.monotonic()
            if now - last_log >= 5.0:
                dt = max(now - t0, 1e-3)
                rate = bytes_dl / dt / 1e6
                tot_done = len(done_shards) * SHARD_BYTES + bytes_dl
                # Avoid double counting completed shards in progress display
                pct = min(100.0, 100.0 * (len(done_shards) * SHARD_BYTES + bytes_dl) / TOTAL_BYTES)
                print(
                    f"  [engram-bf16] shards={len(done_shards)}/128 | "
                    f"dl={bytes_dl / 1e9:.2f} GB ({rate:.1f} MB/s) | elapsed={dt:.0f}s",
                    flush=True,
                )
                last_log = now

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(download_shard, fd, sid, url, off, length, args.chunk_mb, on_bytes)
                for (sid, url, off, length) in todo
            ]
            for fut in concurrent.futures.as_completed(futs):
                sid = fut.result()
                with mu:
                    done_shards.add(sid)
                    tmp = ckpt_path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(sorted(done_shards)))
                    tmp.replace(ckpt_path)
    finally:
        os.fsync(fd)
        os.close(fd)

    if len(done_shards) == N_SHARDS:
        ckpt_path.unlink(missing_ok=True)
        dt = max(time.monotonic() - t0, 1e-3)
        print(
            f"[engram-bf16] COMPLETE! {out_path} ({TOTAL_BYTES / 1e9:.3f} GB) "
            f"in {dt:.1f}s ({bytes_dl / dt / 1e6:.1f} MB/s)",
            flush=True,
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
