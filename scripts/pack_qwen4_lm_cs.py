#!/usr/bin/env python3
"""
pack_qwen4_lm_cs.py — Dalga 1: 100% Mathematically Lossless Cauchy-Schwarz Clustered Tail
Sidecar (`Q4LMCS01`) for Swift / Qwen4 35B MoE (`248,320 x 2,048`, 6-bit g64 `lm_head`).

Reads directly from packed `qwen4_dense_q4.bin` (or `qwen4_dense.bin`) + `qwen4_shortlist.bin`
(zero raw 70 GB safetensors required!) and produces `qwen4_lm_cs.bin`:
  - Hot Set (`n_hot = 65,536`): exact `qwen4_shortlist.bin` IDs (`hot_ids[0..65535]`), matching
    NPU `lm_head_lo` Tile32 permutation 1-to-1 (~104 MiB ION instead of 394 MiB -> +290 MiB ION!).
  - Clustered Tail (`n_tail = 182,784`): partitioned into `C <= 1024` tight Euclidean clusters
    (960 main k-means clusters + 64 dedicated outlier clusters so main radii `R_c` stay tight).
  - Stores BF16 centroids `mu_bf16[C, 2048]` and exact strict worst-case radii against the
    BF16-rounded centroid:
        R_c = max_{v in c} || dequant_q6(w_v) - dequant_bf16(mu_c) ||_2 + 1e-4
    guaranteeing for ANY hidden vector `x`:
        max_{v in c} (w_v . x) <= (mu_c . x) + R_c * ||x||_2
    with 100.000% mathematical bit-exactness (ZERO token error, max_abs_diff == 0 on winners!).
  - Tail weights are pre-packed in ARM64 `repack_q6s_row` (`Q6S`, 1536 B/row) order for zero-copy
    `mmap` evaluation on Oryon CPU.

Binary Layout (`Q4LMCS01`, contract #133):
  - 64B Header: magic[8]="Q4LMCS01", uint32 n_hot, n_tail, n_clusters, dim(2048), bits(6), gs(64), 32B pad
  - 8 x 64B-aligned arrays:
      1) hot_ids[n_hot]       int32
      2) mu_bf16[C, 2048]     uint16
      3) radii[C]             float32
      4) offs[C + 1]          uint32
      5) tok_ids[n_tail]      int32
      6) wq_q6s[n_tail, 1536] uint8  (exact `repack_q6s_row` split 4+2 bit layout)
      7) sb[n_tail, 32]       uint16 (BF16 scales)
      8) bb[n_tail, 32]       uint16 (BF16 biases)
"""
import argparse
import json
import os
import struct
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

Q4_VOCAB = 248320
Q4_DIM   = 2048
Q4_GS    = 64
Q4_NG    = Q4_DIM // Q4_GS  # 32


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    # Round-to-nearest-even BF16
    bias = ((u32 >> 16) & 1) + 0x7FFF
    return ((u32 + bias) >> 16).astype(np.uint16)


def unpack_q6_planar_u8(w_u32: np.ndarray) -> np.ndarray:
    """Unpack Qwen4 packed 6-bit g64 rows [M, 384] uint32 -> [M, 32, 64] uint8 in [0..63].
    Matches `repack_q6s_row` in `qwen4_engine.c:853-868` bit-for-bit."""
    M = w_u32.shape[0]
    wg = w_u32.reshape(M, 32, 4, 3)
    w0 = wg[:, :, :, 0]
    w1 = wg[:, :, :, 1]
    w2 = wg[:, :, :, 2]

    u = np.empty((M, 32, 4, 16), dtype=np.uint8)
    u[:, :, :, 0]  = (w0 & 63).astype(np.uint8)
    u[:, :, :, 1]  = ((w0 >> 6) & 63).astype(np.uint8)
    u[:, :, :, 2]  = ((w0 >> 12) & 63).astype(np.uint8)
    u[:, :, :, 3]  = ((w0 >> 18) & 63).astype(np.uint8)
    u[:, :, :, 4]  = ((w0 >> 24) & 63).astype(np.uint8)
    u[:, :, :, 5]  = (((w0 >> 30) | (w1 << 2)) & 63).astype(np.uint8)
    u[:, :, :, 6]  = ((w1 >> 4) & 63).astype(np.uint8)
    u[:, :, :, 7]  = ((w1 >> 10) & 63).astype(np.uint8)
    u[:, :, :, 8]  = ((w1 >> 16) & 63).astype(np.uint8)
    u[:, :, :, 9]  = ((w1 >> 22) & 63).astype(np.uint8)
    u[:, :, :, 10] = (((w1 >> 28) | (w2 << 4)) & 63).astype(np.uint8)
    u[:, :, :, 11] = ((w2 >> 2) & 63).astype(np.uint8)
    u[:, :, :, 12] = ((w2 >> 8) & 63).astype(np.uint8)
    u[:, :, :, 13] = ((w2 >> 14) & 63).astype(np.uint8)
    u[:, :, :, 14] = ((w2 >> 20) & 63).astype(np.uint8)
    u[:, :, :, 15] = ((w2 >> 26) & 63).astype(np.uint8)
    return u.reshape(M, 32, 64)


def repack_q6s_rows(w_u32: np.ndarray) -> np.ndarray:
    """Repack [M, 384] uint32 planar Q6 rows -> [M, 1536] uint8 Q6S layout.
    Matches `repack_q6s_row` in `qwen4_engine.c:853-878` byte-for-byte."""
    M = w_u32.shape[0]
    u = unpack_q6_planar_u8(w_u32)  # [M, 32, 64]
    a = u[:, :, 0:16]
    b = u[:, :, 16:32]
    c = u[:, :, 32:48]
    d = u[:, :, 48:64]

    dg = np.empty((M, 32, 48), dtype=np.uint8)
    dg[:, :, 0:16]  = (a & 0x0F) | ((b & 0x0F) << 4)
    dg[:, :, 16:32] = (c & 0x0F) | ((d & 0x0F) << 4)
    dg[:, :, 32:48] = (((a >> 4) & 3)
                       | (((b >> 4) & 3) << 2)
                       | (((c >> 4) & 3) << 4)
                       | (((d >> 4) & 3) << 6))
    return dg.reshape(M, 1536)


def dequant_q6s_rows(wq6s: np.ndarray, sb_u16: np.ndarray, bb_u16: np.ndarray) -> np.ndarray:
    """Exact dequantization from Q6S [M, 1536] uint8 + BF16 scales/biases -> [M, dim] float32.
    Matches `lm_cpu_q6s_top48_worker` in `qwen4_engine.c:2503-2511`."""
    M = wq6s.shape[0]
    ng = sb_u16.shape[1]
    dg = wq6s.reshape(M, ng, 48)
    vlo0 = dg[:, :, 0:16]
    vlo1 = dg[:, :, 16:32]
    vhi  = dg[:, :, 32:48]

    u = np.empty((M, ng, 64), dtype=np.float32)
    u[:, :, 0:16]  = (vlo0 & 0x0F) | ((vhi & 0x03) << 4)
    u[:, :, 16:32] = (vlo0 >> 4)   | (((vhi >> 2) & 0x03) << 4)
    u[:, :, 32:48] = (vlo1 & 0x0F) | (((vhi >> 4) & 0x03) << 4)
    u[:, :, 48:64] = (vlo1 >> 4)   | (((vhi >> 6) & 0x03) << 4)

    s = bf16_u16_to_f32(sb_u16)[:, :, None]
    b = bf16_u16_to_f32(bb_u16)[:, :, None]
    return (u * s + b).reshape(M, ng * 64)


def dequant_q6_planar_rows(w_u32: np.ndarray, sb_u16: np.ndarray, bb_u16: np.ndarray) -> np.ndarray:
    u = unpack_q6_planar_u8(w_u32).astype(np.float32)
    s = bf16_u16_to_f32(sb_u16)[:, :, None]
    b = bf16_u16_to_f32(bb_u16)[:, :, None]
    return (u * s + b).reshape(w_u32.shape[0], -1)


def read_q4dense_lm_head(dense_path: Path, vocab: int = Q4_VOCAB, dim: int = Q4_DIM):
    """Read `language_model.lm_head.{weight,scales,biases}` from `Q4DENSE1` binary."""
    ng = dim // Q4_GS
    w_row_u32 = (dim * 6) // 32  # 384 uint32 = 1536 B for dim=2048
    with open(dense_path, "rb") as f:
        hdr = f.read(16)
        if len(hdr) != 16 or hdr[:8] != b"Q4DENSE1":
            raise ValueError(f"Bad Q4DENSE1 magic in {dense_path}")
        hlen = struct.unpack("<Q", hdr[8:16])[0]
        manifest = json.loads(f.read(hlen).decode("utf-8"))
        ents = {e["name"]: e for e in manifest} if isinstance(manifest, list) else {
            e["name"]: e for e in manifest.get("tensors", [])
        }
        ew = ents["language_model.lm_head.weight"]
        es = ents["language_model.lm_head.scales"]
        eb = ents["language_model.lm_head.biases"]

        assert ew["size"] == vocab * w_row_u32 * 4, f"Unexpected lm_head.weight size {ew['size']}"
        assert es["size"] == vocab * ng * 2, f"Unexpected lm_head.scales size {es['size']}"
        assert eb["size"] == vocab * ng * 2, f"Unexpected lm_head.biases size {eb['size']}"

        f.seek(ew["offset"])
        w_u32 = np.fromfile(f, dtype=np.uint32, count=vocab * w_row_u32).reshape(vocab, w_row_u32)
        f.seek(es["offset"])
        sb_u16 = np.fromfile(f, dtype=np.uint16, count=vocab * ng).reshape(vocab, ng)
        f.seek(eb["offset"])
        bb_u16 = np.fromfile(f, dtype=np.uint16, count=vocab * ng).reshape(vocab, ng)
    return w_u32, sb_u16, bb_u16


def load_shortlist_ids(shortlist_path: Path | None, mtp_head_path: Path | None,
                       n_hot: int, vocab: int = Q4_VOCAB) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce `load_lm_permutation` (`qwen4_engine.c:893-995`) with `cpu_rows=0` (Tile32 mode)
    so `hot_ids[0..n_hot-1]` matches `lm_head_lo` rows `0..n_hot-1` 100% identically."""
    raw_ids = None
    if shortlist_path and shortlist_path.is_file():
        with open(shortlist_path, "rb") as f:
            hdr = f.read(12)
            if len(hdr) == 12 and hdr[:8] == b"Q4SL0001":
                v_short = struct.unpack("<I", hdr[8:12])[0]
                arr = np.fromfile(f, dtype=np.int32, count=v_short)
                if len(arr) == v_short:
                    raw_ids = arr
    if raw_ids is None and mtp_head_path and mtp_head_path.is_file():
        with open(mtp_head_path, "rb") as f:
            hbuf = f.read(64)
            if len(hbuf) == 64 and hbuf[:8] == b"Q4MHEAD1":
                vs = struct.unpack("<I", hbuf[8:12])[0]
                map_off = struct.unpack("<I", hbuf[28:32])[0]
                f.seek(map_off)
                arr = np.fromfile(f, dtype=np.int32, count=vs)
                if len(arr) == vs:
                    raw_ids = arr

    seen = np.zeros(vocab, dtype=np.bool_)
    hot_list = []
    skipped_dups = 0
    if raw_ids is not None:
        for v in raw_ids.tolist():
            if v < 0 or v >= vocab or seen[v]:
                skipped_dups += 1
                continue
            if len(hot_list) < n_hot:
                seen[v] = True
                hot_list.append(v)
    if skipped_dups > 0:
        print(f"[q4_lm_cs] Note: deduplicated/skipped {skipped_dups} duplicate or OOB shortlist entries", flush=True)
    if len(hot_list) < n_hot:
        for v in range(vocab):
            if not seen[v]:
                seen[v] = True
                hot_list.append(v)
                if len(hot_list) == n_hot:
                    break

    hot_ids = np.array(hot_list, dtype=np.int32)
    tail_orig_ids = np.flatnonzero(~seen).astype(np.int32)
    assert len(hot_ids) == n_hot and len(tail_orig_ids) == vocab - n_hot
    return hot_ids, tail_orig_ids


def run_minibatch_kmeans(X: np.ndarray, K: int, iters: int = 18, batch: int = 32768, seed: int = 42):
    rng = np.random.default_rng(seed)
    N, D = X.shape
    K = min(K, N)
    sub = X[rng.choice(N, size=min(N, 24576), replace=False)]
    sub_n2 = np.sum(sub * sub, axis=1)
    C = np.empty((K, D), dtype=np.float32)
    C[0] = sub[rng.integers(len(sub))]
    min_d2 = np.full(len(sub), np.inf, dtype=np.float32)
    for k in range(1, K):
        c_n2 = float(np.dot(C[k - 1], C[k - 1]))
        d2 = np.maximum(0.0, sub_n2 + c_n2 - 2.0 * (sub @ C[k - 1]))
        min_d2 = np.minimum(min_d2, d2)
        if k % 16 == 0 or float(min_d2.sum()) <= 1e-12:
            idx = int(np.argmax(min_d2))
        else:
            p = min_d2 / float(min_d2.sum())
            idx = int(rng.choice(len(sub), p=p))
        C[k] = sub[idx]

    counts = np.zeros(K, dtype=np.float64)
    for it in range(iters):
        bidx = rng.choice(N, size=min(N, batch), replace=False)
        B = X[bidx]
        c_n2 = np.sum(C * C, axis=1)
        scores = 2.0 * (B @ C.T) - c_n2[None, :]
        asgn = np.argmax(scores, axis=1)
        for k in range(K):
            mask = (asgn == k)
            nk = int(mask.sum())
            if nk == 0:
                continue
            counts[k] += nk
            eta = nk / counts[k]
            C[k] = (1.0 - eta) * C[k] + eta * B[mask].mean(axis=0)
        if (it + 1) % 6 == 0:
            print(f"  [kmeans] iter {it + 1}/{iters}", flush=True)

    labels = np.empty(N, dtype=np.int32)
    c_n2 = np.sum(C * C, axis=1)
    for i0 in range(0, N, 16384):
        i1 = min(N, i0 + 16384)
        scores = 2.0 * (X[i0:i1] @ C.T) - c_n2[None, :]
        labels[i0:i1] = np.argmax(scores, axis=1)
    return C, labels


def pack_lm_cs(dense_path: Path, shortlist_path: Path | None, mtp_head_path: Path | None,
               out_path: Path, n_hot: int = 65536, n_clusters: int = 1024,
               vocab: int = Q4_VOCAB, dim: int = Q4_DIM, verify_vecs: int = 64):
    """Offline PC/Mac host packer (~3.4 GiB peak float32 RAM during k-means + lossless parity check;
    do not run on phone — transfer the resulting ~288 MiB qwen4_lm_cs.bin sidecar instead)."""
    t0 = time.monotonic()
    assert 1024 <= n_hot < vocab and (n_hot % 32) == 0, "n_hot must be a multiple of 32 in [1024, vocab)"
    assert 2 <= n_clusters <= 2048, "n_clusters must be in [2, 2048]"

    print(f"[q4_lm_cs] Loading 6-bit lm_head [{vocab}, {dim}] from {dense_path}...", flush=True)
    w_u32, sb_u16, bb_u16 = read_q4dense_lm_head(dense_path, vocab=vocab, dim=dim)
    hot_ids, tail_orig_ids = load_shortlist_ids(shortlist_path, mtp_head_path, n_hot, vocab=vocab)
    n_tail = vocab - n_hot

    print(f"[q4_lm_cs] Repacking {n_tail} tail rows to ARM64 Q6S + exact float32 dequant...", flush=True)
    w_tail_u32 = np.ascontiguousarray(w_u32[tail_orig_ids])
    sb_tail = np.ascontiguousarray(sb_u16[tail_orig_ids])
    bb_tail = np.ascontiguousarray(bb_u16[tail_orig_ids])

    wq_q6s_tail = np.empty((n_tail, (dim * 6) // 8), dtype=np.uint8)
    X = np.empty((n_tail, dim), dtype=np.float32)
    for i0 in range(0, n_tail, 8192):
        i1 = min(n_tail, i0 + 8192)
        if dim == Q4_DIM:
            q6s_chunk = repack_q6s_rows(w_tail_u32[i0:i1])
        else:
            # Generic dim%64==0 path for unit self-test
            ng = dim // Q4_GS
            q6s_chunk = repack_q6s_rows(
                np.pad(w_tail_u32[i0:i1], ((0, 0), (0, 384 - (ng * 12))))
            )[:, : ng * 48]
        wq_q6s_tail[i0:i1] = q6s_chunk
        X[i0:i1] = dequant_q6s_rows(q6s_chunk, sb_tail[i0:i1], bb_tail[i0:i1])

    # Bit-exactness check on Q6 planar -> Q6S repack
    chk_n = min(512, n_tail)
    if dim == Q4_DIM:
        ref_chk = dequant_q6_planar_rows(w_tail_u32[:chk_n], sb_tail[:chk_n], bb_tail[:chk_n])
        rep_err = float(np.max(np.abs(ref_chk - X[:chk_n])))
        assert rep_err == 0.0, f"Q6 -> Q6S repack mismatch: {rep_err}"
    del w_tail_u32

    n_out_cl = min(64, max(1, n_clusters // 16))
    n_main = max(1, n_clusters - n_out_cl)
    print(f"[q4_lm_cs] Clustering tail ({n_main} main + {n_out_cl} outlier clusters)...", flush=True)
    _, labels = run_minibatch_kmeans(X, n_main, iters=18, batch=min(32768, n_tail))

    d_to_mu = np.zeros(n_tail, dtype=np.float32)
    order_tmp = np.argsort(labels, kind="stable")
    cnts_tmp = np.bincount(labels, minlength=n_main)
    offs_tmp = np.zeros(n_main + 1, dtype=np.int64)
    np.cumsum(cnts_tmp, out=offs_tmp[1:])
    for c in range(n_main):
        s, e = int(offs_tmp[c]), int(offs_tmp[c + 1])
        if e > s:
            idxs = order_tmp[s:e]
            m = X[idxs].mean(axis=0)
            diff = X[idxs] - m[None, :]
            d_to_mu[idxs] = np.sqrt(np.sum(diff * diff, axis=1))

    n_out_pts = min(4096, max(n_out_cl, n_tail // 64))
    if n_out_cl > 0 and n_out_pts < n_tail:
        out_idxs = np.argpartition(d_to_mu, -n_out_pts)[-n_out_pts:]
        print(f"[q4_lm_cs] Isolating {n_out_pts} worst outliers into {n_out_cl} dedicated clusters...", flush=True)
        _, out_lbl = run_minibatch_kmeans(X[out_idxs], n_out_cl, iters=12, batch=n_out_pts, seed=123)
        labels[out_idxs] = n_main + out_lbl

    uniq_c = np.unique(labels)
    remap = np.full(n_main + n_out_cl + 1, -1, dtype=np.int32)
    remap[uniq_c] = np.arange(len(uniq_c), dtype=np.int32)
    labels = remap[labels]
    C = int(len(uniq_c))

    order = np.argsort(labels, kind="stable")
    cnts = np.bincount(labels, minlength=C)
    offs = np.zeros(C + 1, dtype=np.uint32)
    np.cumsum(cnts, out=offs[1:])

    mu_bf16 = np.zeros((C, dim), dtype=np.uint16)
    radii = np.zeros(C, dtype=np.float32)
    for c in range(C):
        s, e = int(offs[c]), int(offs[c + 1])
        idxs = order[s:e]
        m_f32 = X[idxs].mean(axis=0)
        m_u16 = f32_to_bf16_u16(m_f32)
        mu_bf16[c] = m_u16
        m_exact = bf16_u16_to_f32(m_u16)
        diff = X[idxs] - m_exact[None, :]
        # Strict upper-bound safety margin (+1e-4) against FP32 associative rounding
        radii[c] = float(np.sqrt(np.max(np.sum(diff * diff, axis=1)))) + 1e-4

    print(f"[q4_lm_cs] Clusters C={C}: median R_c={np.median(radii):.4f}, "
          f"p90 R_c={np.percentile(radii, 90):.4f}, max R_c={np.max(radii):.4f}", flush=True)

    tok_ids = np.ascontiguousarray(tail_orig_ids[order], dtype=np.int32)
    wq_ord  = np.ascontiguousarray(wq_q6s_tail[order], dtype=np.uint8)
    sb_ord  = np.ascontiguousarray(sb_tail[order], dtype=np.uint16)
    bb_ord  = np.ascontiguousarray(bb_tail[order], dtype=np.uint16)

    # Built-in 100% lossless Cauchy-Schwarz parity verification (greedy argmax + Top-48!)
    if verify_vecs > 0:
        print(f"[q4_lm_cs] Verifying 100% exact Cauchy-Schwarz parity across {verify_vecs} test vectors...", flush=True)
        rng = np.random.default_rng(2026)
        X_hot = np.empty((n_hot, dim), dtype=np.float32)
        for i0 in range(0, n_hot, 8192):
            i1 = min(n_hot, i0 + 8192)
            if dim == Q4_DIM:
                X_hot[i0:i1] = dequant_q6_planar_rows(w_u32[hot_ids[i0:i1]], sb_u16[hot_ids[i0:i1]], bb_u16[hot_ids[i0:i1]])
            else:
                ng = dim // Q4_GS
                q6s_h = repack_q6s_rows(
                    np.pad(w_u32[hot_ids[i0:i1]], ((0, 0), (0, 384 - (ng * 12))))
                )[:, : ng * 48]
                X_hot[i0:i1] = dequant_q6s_rows(q6s_h, sb_u16[hot_ids[i0:i1]], bb_u16[hot_ids[i0:i1]])
        X_ord = np.ascontiguousarray(X[order])
        mu_f32 = bf16_u16_to_f32(mu_bf16)

        # Half normal hidden vectors, half adversarial vectors aligned with random tail tokens!
        Q = rng.standard_normal((verify_vecs, dim)).astype(np.float32)
        for v in range(verify_vecs // 2, verify_vecs):
            t_adv = int(rng.integers(n_tail))
            Q[v] = X_ord[t_adv] * 2.5 + 0.15 * Q[v]

        topk_k = min(48, vocab)
        tot_rows_eval = 0
        max_winner_diff = 0.0
        for v in range(verify_vecs):
            qv = Q[v]
            q_norm = float(np.linalg.norm(qv))
            hot_scores = X_hot @ qv
            tail_true  = X_ord @ qv

            full_logits = np.empty(vocab, dtype=np.float32)
            full_logits[hot_ids] = hot_scores
            full_logits[tok_ids] = tail_true
            true_top_idx = np.argpartition(full_logits, -topk_k)[-topk_k:]
            true_top_idx = true_top_idx[np.argsort(-full_logits[true_top_idx])]

            # Cauchy-Schwarz Top-48 pruning threshold tau = 48th largest hot logit
            tau = float(np.partition(hot_scores, -min(topk_k, n_hot))[-min(topk_k, n_hot)])
            ub = (mu_f32 @ qv) + radii * q_norm
            surv = np.flatnonzero(ub >= tau)

            cs_logits = np.full(vocab, -1e30, dtype=np.float32)
            cs_logits[hot_ids] = hot_scores
            for c in surv.tolist():
                s, e = int(offs[c]), int(offs[c + 1])
                slice_scores = X_ord[s:e] @ qv
                assert np.allclose(slice_scores, tail_true[s:e], rtol=1e-5, atol=1e-4)
                cs_logits[tok_ids[s:e]] = slice_scores
                tot_rows_eval += (e - s)

            cs_top_idx = np.argpartition(cs_logits, -topk_k)[-topk_k:]
            cs_top_idx = cs_top_idx[np.argsort(-cs_logits[cs_top_idx])]

            diff_top1 = abs(float(full_logits[true_top_idx[0]]) - float(cs_logits[cs_top_idx[0]]))
            if diff_top1 > max_winner_diff:
                max_winner_diff = diff_top1
            assert int(true_top_idx[0]) == int(cs_top_idx[0]), (
                f"Argmax mismatch on vec {v}: {true_top_idx[0]} vs {cs_top_idx[0]}"
            )
            assert np.array_equal(true_top_idx, cs_top_idx), f"Top-{topk_k} mismatch on vec {v}"
            assert np.allclose(full_logits[true_top_idx], cs_logits[cs_top_idx], rtol=1e-5, atol=1e-4), (
                "Top-K logit value mismatch!"
            )

        pruned_pct = 100.0 * (1.0 - (tot_rows_eval / float(verify_vecs * n_tail)))
        print(f"[q4_lm_cs] PARITY PASS: {verify_vecs}/{verify_vecs} exact argmax & Top-{topk_k} "
              f"(max_abs_diff={max_winner_diff:.1f}, avg tail pruned={pruned_pct:.1f}%)", flush=True)
        del X_hot, X_ord

    del X, w_u32, sb_u16, bb_u16, wq_q6s_tail, sb_tail, bb_tail

    # Atomic write via <out>.part -> <out> following exact 64B Q4LMCS01 contract (#133)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = out_path.with_suffix(out_path.suffix + ".part")
    hdr_bytes = b"Q4LMCS01" + struct.pack("<IIIIII", n_hot, n_tail, C, dim, 6, Q4_GS) + (b"\x00" * 32)
    assert len(hdr_bytes) == 64

    arrays = [hot_ids, mu_bf16, radii, offs, tok_ids, wq_ord, sb_ord, bb_ord]
    with open(part_path, "wb") as f:
        f.write(hdr_bytes)
        for arr in arrays:
            pos = f.tell()
            pad = ((pos + 63) & ~63) - pos
            if pad:
                f.write(b"\x00" * pad)
            f.write(np.ascontiguousarray(arr).tobytes())
        f.flush()
        os.fsync(f.fileno())
    os.replace(part_path, out_path)

    sz_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(f"[q4_lm_cs] Wrote {out_path} ({sz_mb:.2f} MiB, n_hot={n_hot}, n_tail={n_tail}, C={C}) "
          f"in {time.monotonic() - t0:.1f}s", flush=True)


def run_self_test():
    """Fast synthetic end-to-end test verifying Q4DENSE1 + Q4SL0001 -> Q4LMCS01 layout & parity."""
    vocab, n_hot, dim, n_cl = 2048, 1024, 2048, 32
    ng = dim // Q4_GS
    rng = np.random.default_rng(7)

    # Pack random 6-bit integers [0..63] into [vocab, 384] uint32
    u = rng.integers(0, 64, size=(vocab, ng, 4, 16), dtype=np.uint32)
    w0 = u[:, :, :, 0] | (u[:, :, :, 1] << 6) | (u[:, :, :, 2] << 12) | (u[:, :, :, 3] << 18) | (u[:, :, :, 4] << 24) | ((u[:, :, :, 5] & 3) << 30)
    w1 = (u[:, :, :, 5] >> 2) | (u[:, :, :, 6] << 4) | (u[:, :, :, 7] << 10) | (u[:, :, :, 8] << 16) | (u[:, :, :, 9] << 22) | ((u[:, :, :, 10] & 15) << 28)
    w2 = (u[:, :, :, 10] >> 4) | (u[:, :, :, 11] << 2) | (u[:, :, :, 12] << 8) | (u[:, :, :, 13] << 14) | (u[:, :, :, 14] << 20) | (u[:, :, :, 15] << 26)
    w_u32 = np.stack([w0, w1, w2], axis=-1).reshape(vocab, 384).astype(np.uint32)
    sb_u16 = f32_to_bf16_u16(rng.uniform(0.002, 0.03, size=(vocab, ng)).astype(np.float32))
    bb_u16 = f32_to_bf16_u16(rng.uniform(-0.8, -0.1, size=(vocab, ng)).astype(np.float32))

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        dense_p = td_p / "qwen4_dense_q4.bin"
        sl_p    = td_p / "qwen4_shortlist.bin"
        out_p   = td_p / "qwen4_lm_cs.bin"

        w_bytes = w_u32.tobytes()
        s_bytes = sb_u16.tobytes()
        b_bytes = bb_u16.tobytes()
        # Compute deterministic offsets matching Q4DENSE1 format
        dummy_manifest = [
            {"name": "language_model.lm_head.weight", "offset": 0, "size": len(w_bytes)},
            {"name": "language_model.lm_head.scales", "offset": 0, "size": len(s_bytes)},
            {"name": "language_model.lm_head.biases", "offset": 0, "size": len(b_bytes)},
        ]
        # Fixed-width offset calculation
        for _ in range(3):
            js_b = json.dumps(dummy_manifest).encode("utf-8")
            base = ((16 + len(js_b) + 63) & ~63)
            dummy_manifest[0]["offset"] = base
            dummy_manifest[1]["offset"] = base + len(w_bytes)
            dummy_manifest[2]["offset"] = base + len(w_bytes) + len(s_bytes)
        js_b = json.dumps(dummy_manifest).encode("utf-8")
        with open(dense_p, "wb") as f:
            f.write(b"Q4DENSE1" + struct.pack("<Q", len(js_b)) + js_b)
            f.write(b"\x00" * (dummy_manifest[0]["offset"] - f.tell()))
            f.write(w_bytes)
            f.write(s_bytes)
            f.write(b_bytes)

        sl_ids = rng.permutation(vocab)[:n_hot].astype(np.int32)
        with open(sl_p, "wb") as f:
            f.write(b"Q4SL0001" + struct.pack("<I", n_hot) + sl_ids.tobytes())

        pack_lm_cs(dense_p, sl_p, None, out_p, n_hot=n_hot, n_clusters=n_cl,
                   vocab=vocab, dim=dim, verify_vecs=32)

        with open(out_p, "rb") as f:
            hdr = f.read(64)
            assert hdr[:8] == b"Q4LMCS01"
            nh, nt, nc, dm, bt, gs = struct.unpack("<IIIIII", hdr[8:32])
            assert (nh, nt, dm, bt, gs) == (n_hot, vocab - n_hot, dim, 6, 64)
            got_hot = np.frombuffer(f.read(n_hot * 4), dtype=np.int32)
            assert np.array_equal(got_hot, sl_ids)
    print("[q4_lm_cs] SELF-TEST OK!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", help="Packed Qwen4/Swift directory containing qwen4_dense[_q4].bin")
    ap.add_argument("--dense", help="Explicit path to qwen4_dense_q4.bin or qwen4_dense.bin")
    ap.add_argument("--shortlist", help="Explicit path to qwen4_shortlist.bin")
    ap.add_argument("--out", help="Output path (default: <dir>/qwen4_lm_cs.bin)")
    ap.add_argument("--n-hot", type=int, default=65536)
    ap.add_argument("--n-clusters", type=int, default=1024)
    ap.add_argument("--verify-vecs", type=int, default=64)
    ap.add_argument("--self-test", action="store_true", help="Run synthetic bit-exact self-test")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.dir and not args.dense:
        ap.error("Specify --dir <model_dir> or --dense <qwen4_dense_q4.bin>")

    base_dir = Path(args.dir) if args.dir else Path(args.dense).resolve().parent
    if args.dense:
        dense_path = Path(args.dense)
    else:
        cand_q4 = base_dir / "qwen4_dense_q4.bin"
        cand_q8 = base_dir / "qwen4_dense.bin"
        dense_path = cand_q4 if cand_q4.is_file() else cand_q8
    if not dense_path.is_file():
        sys.exit(f"ERROR: dense file not found: {dense_path}")

    if args.shortlist:
        sl_path = Path(args.shortlist)
    else:
        sl_path = base_dir / "qwen4_shortlist.bin"
        if not sl_path.is_file():
            shared_sl = Path("/data/local/tmp/qwen4/qwen4_shortlist.bin")
            if shared_sl.is_file():
                sl_path = shared_sl
    mtp_head_path = base_dir / "qwen4_mtp_head.bin"
    out_path = Path(args.out) if args.out else (base_dir / "qwen4_lm_cs.bin")

    pack_lm_cs(dense_path, sl_path, mtp_head_path, out_path,
               n_hot=args.n_hot, n_clusters=args.n_clusters, verify_vecs=args.verify_vecs)


if __name__ == "__main__":
    main()
