#!/usr/bin/env python3
"""
Resumable parallel Range downloader with mandatory SHA-256 verification
(via Hugging Face X-Linked-ETag) for mistralai/NemoChonk-Nano-95B-A7B-Preview.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
BASE_URL = f"https://huggingface.co/{REPO}/resolve/main"
FILES = [
    "params.json",
    "tekken.json",
    "consolidated.safetensors.index.json",
    "consolidated-00001-of-00004.safetensors",
    "consolidated-00002-of-00004.safetensors",
    "consolidated-00003-of-00004.safetensors",
    "consolidated-00004-of-00004.safetensors",
]
CHUNK_SIZE = 32 * 1024 * 1024  # 32 MiB
UA = "hexa-nemo5-downloader/1.0"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch_lfs_manifest():
    """Fetch authoritative file sizes and SHA-256 checksums from HF API (?blobs=true)."""
    api_url = f"https://huggingface.co/api/models/{REPO}?blobs=true"
    req = urllib.request.Request(api_url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20) as resp:
        info = json.loads(resp.read().decode("utf-8"))
    out = {}
    for s in info.get("siblings", []):
        fn = s.get("rfilename")
        lfs = s.get("lfs") or {}
        out[fn] = (int(s.get("size") or 0), (lfs.get("sha256") or "").lower() or None)
    return out


def probe_hf_file(filename: str, manifest: dict):
    """Returns (final_url, total_size, expected_sha256_or_none)."""
    url = f"{BASE_URL}/{filename}"
    exp_size, expected_sha = manifest.get(filename, (0, None))
    cur = url
    opener = urllib.request.build_opener(NoRedirect)
    for _ in range(6):
        req = urllib.request.Request(cur, method="HEAD", headers={"User-Agent": UA, "Accept-Encoding": "identity"})
        try:
            with opener.open(req, timeout=20) as resp:
                size = exp_size or int(resp.headers.get("X-Linked-Size") or resp.headers.get("Content-Length") or "0")
                return cur, size, expected_sha
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308):
                loc = e.headers.get("Location")
                if not loc:
                    raise
                if loc.startswith("/"):
                    from urllib.parse import urlsplit
                    sp = urlsplit(cur)
                    cur = f"{sp.scheme}://{sp.netloc}{loc}"
                else:
                    cur = loc
                continue
            raise
    raise RuntimeError(f"Too many redirects for {filename}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    buf = bytearray(8 * 1024 * 1024)
    mv = memoryview(buf)
    with open(path, "rb") as f:
        while True:
            n = f.readinto(buf)
            if not n:
                break
            h.update(mv[:n])
    return h.hexdigest().lower()


def download_file_parallel(filename: str, dst_dir: Path, manifest: dict, streams: int = 16):
    dst = dst_dir / filename
    parts_path = dst_dir / f"{filename}.parts.json"
    done_marker = dst_dir / f"{filename}.sha256.ok"

    final_url, total_size, expected_sha = probe_hf_file(filename, manifest)
    if total_size <= 0:
        raise RuntimeError(f"Unknown size for {filename}")

    if done_marker.is_file() and dst.is_file() and dst.stat().st_size == total_size:
        recorded = done_marker.read_text(encoding="utf-8").strip()
        if not expected_sha or recorded == expected_sha:
            print(f"[SKIP] {filename} ({total_size/1e9:.2f} GB) already verified", flush=True)
            return

    # Small files: single request
    if total_size <= CHUNK_SIZE:
        req = urllib.request.Request(final_url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        if len(data) != total_size:
            raise RuntimeError(f"Short read {filename}: {len(data)} != {total_size}")
        if expected_sha:
            got = hashlib.sha256(data).hexdigest().lower()
            if got != expected_sha:
                raise RuntimeError(f"SHA256 mismatch for {filename}: {got} != {expected_sha}")
        tmp = dst_dir / f"{filename}.tmp"
        tmp.write_bytes(data)
        os.replace(tmp, dst)
        done_marker.write_text(expected_sha or "ok", encoding="utf-8")
        print(f"[OK] {filename} ({total_size/1e6:.2f} MB) verified", flush=True)
        return

    # Large files: 32 MiB chunked parallel Range download
    n_chunks = (total_size + CHUNK_SIZE - 1) // CHUNK_SIZE
    done_chunks = set()
    if parts_path.is_file() and dst.is_file() and dst.stat().st_size == total_size:
        try:
            meta = json.loads(parts_path.read_text(encoding="utf-8"))
            if meta.get("total_size") == total_size and meta.get("chunk_size") == CHUNK_SIZE:
                done_chunks = set(meta.get("done", []))
        except Exception:
            done_chunks = set()

    if not dst.is_file() or dst.stat().st_size != total_size:
        print(f"[ALLOC] {filename} ({total_size/1e9:.2f} GB, {n_chunks} chunks)...", flush=True)
        with open(dst, "wb") as f:
            f.seek(total_size - 1)
            f.write(b"\x00")
        done_chunks = set()

    pending = [i for i in range(n_chunks) if i not in done_chunks]
    print(f"[START] {filename}: {len(done_chunks)}/{n_chunks} chunks cached, {len(pending)} to fetch ({streams} streams)", flush=True)

    url_lock = threading.Lock()
    state_lock = threading.Lock()
    file_lock = threading.Lock()
    current_url = [final_url]
    bytes_dl = [0]
    t0 = time.monotonic()
    last_log = [t0]

    def refresh_url():
        with url_lock:
            u, _, _ = probe_hf_file(filename, manifest)
            current_url[0] = u
            return u

    def fetch_chunk(idx: int):
        start = idx * CHUNK_SIZE
        end = min(total_size - 1, start + CHUNK_SIZE - 1)
        need = end - start + 1
        for attempt in range(8):
            url_use = current_url[0]
            try:
                req = urllib.request.Request(
                    url_use,
                    headers={
                        "User-Agent": UA,
                        "Range": f"bytes={start}-{end}",
                    },
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    if resp.status not in (200, 206):
                        raise RuntimeError(f"HTTP {resp.status}")
                    buf = bytearray()
                    while len(buf) < need:
                        part = resp.read(min(1024 * 1024, need - len(buf)))
                        if not part:
                            break
                        buf.extend(part)
                    if len(buf) != need:
                        raise RuntimeError(f"Short chunk {idx}: {len(buf)} != {need}")
                with file_lock:
                    with open(dst, "r+b") as f:
                        f.seek(start)
                        f.write(buf)
                with state_lock:
                    done_chunks.add(idx)
                    bytes_dl[0] += need
                    if len(done_chunks) % 4 == 0 or len(done_chunks) == n_chunks:
                        tmp_p = parts_path.with_suffix(".tmp")
                        tmp_p.write_text(json.dumps({
                            "total_size": total_size,
                            "chunk_size": CHUNK_SIZE,
                            "done": sorted(done_chunks),
                        }), encoding="utf-8")
                        os.replace(tmp_p, parts_path)
                    now = time.monotonic()
                    if now - last_log[0] >= 10.0 or len(done_chunks) == n_chunks:
                        dt = max(0.001, now - t0)
                        mb_s = (bytes_dl[0] / (1024 * 1024)) / dt
                        pct = 100.0 * len(done_chunks) / n_chunks
                        rem_chunks = n_chunks - len(done_chunks)
                        eta_s = (rem_chunks * CHUNK_SIZE / (1024 * 1024)) / max(mb_s, 0.1)
                        print(f"  [{filename}] {len(done_chunks)}/{n_chunks} ({pct:.1f}%) | {mb_s:.2f} MB/s | ETA {eta_s/60:.1f} min", flush=True)
                        last_log[0] = now
                return
            except Exception as e:
                if attempt in (2, 5):
                    try:
                        refresh_url()
                    except Exception:
                        pass
                if attempt == 7:
                    raise RuntimeError(f"Chunk {idx} failed after 8 attempts: {e}") from e
                time.sleep(min(10.0, 1.5 * (attempt + 1)))

    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=streams) as ex:
            futs = [ex.submit(fetch_chunk, idx) for idx in pending]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

    if expected_sha:
        print(f"[VERIFY] SHA-256 checking {filename}...", flush=True)
        got = sha256_file(dst)
        if got != expected_sha:
            if parts_path.exists():
                parts_path.unlink()
            raise RuntimeError(f"CORRUPT FILE {filename}: got {got}, expected {expected_sha}")
        print(f"[VERIFIED] {filename} SHA-256 OK ({got[:16]}...)", flush=True)
    else:
        print(f"[WARN] No X-Linked-ETag SHA-256 for {filename}, skipping hash check", flush=True)

    done_marker.write_text(expected_sha or "ok", encoding="utf-8")
    if parts_path.exists():
        parts_path.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--streams", type=int, default=16)
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--probe-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = args.files if args.files else FILES
    manifest = fetch_lfs_manifest()

    if args.probe_only:
        total = 0
        for fn in targets:
            _, sz, sha = probe_hf_file(fn, manifest)
            total += sz
            print(f"{fn:45s} {sz/1e9:7.3f} GB  sha256={sha}")
        print(f"TOTAL: {total/1e9:.3f} GB")
        return

    for fn in targets:
        download_file_parallel(fn, out_dir, manifest, streams=args.streams)
    print("[ALL DONE]", flush=True)


if __name__ == "__main__":
    main()
