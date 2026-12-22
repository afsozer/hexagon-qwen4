#!/usr/bin/env python3
"""
pack_nemo5_sparse_w2.py — Dalga 1A: 100% Lossless Column-Sparse W2 Sidecar for Mistral 5 Nano.

Packs transposed (column-major) Q4_g64 weights for every matrix preceded by ClampedReLU^2 (~88% exact zero!):
  - 28x b{i}.sh_w2_col.{w,s,b}:  [4096, 3072]  (6.5625 MiB each -> 183.75 MiB)
  -  4x b{i}.ffn_w2_col.{w,s,b}: [12288, 3072] (19.6875 MiB each ->  78.75 MiB)
Total sidecar size: ~262.5 MiB (mmap'd on demand, 0 B Hexagon ION RAM -> frees 262.5 MiB ION = +139 Host-RAM slots!).
"""
import argparse
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_nemo5 import MultiSafetensors, parse_blocks, quant_q4_chunked, write_q4dense_container, DIM, EXP_HIDDEN, FFN_DIM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True, help="Output file path (e.g. packed-nemo5/nemo5_sparse_w2.bin)")
    args = ap.parse_args()

    t0 = time.monotonic()
    blocks = parse_blocks()
    st = MultiSafetensors(Path(args.raw))
    entries = []
    try:
        for bidx, msub, mkind, fsub, fkind in blocks:
            if fkind == "-":
                w2 = st.read_f32(f"layers.{fsub}.ffn.ffn.w2.weight")
                assert w2.shape == (DIM, FFN_DIM), f"bad ffn w2 {w2.shape}"
                w2t = np.ascontiguousarray(w2.T)  # [12288, 3072]
                wq, sb, bb = quant_q4_chunked(w2t)
                entries.append((f"b{bidx}.ffn_w2_col.w", wq))
                entries.append((f"b{bidx}.ffn_w2_col.s", sb))
                entries.append((f"b{bidx}.ffn_w2_col.b", bb))
                del w2, w2t
            elif fkind == "E":
                sw2 = st.read_f32(f"layers.{msub}.shared_experts.w2.weight")
                assert sw2.shape == (DIM, EXP_HIDDEN), f"bad sh w2 {sw2.shape}"
                sw2t = np.ascontiguousarray(sw2.T)  # [4096, 3072]
                wq, sb, bb = quant_q4_chunked(sw2t)
                entries.append((f"b{bidx}.sh_w2_col.w", wq))
                entries.append((f"b{bidx}.sh_w2_col.s", sb))
                entries.append((f"b{bidx}.sh_w2_col.b", bb))
                del sw2, sw2t
        write_q4dense_container(entries, Path(args.out))
        print(f"[sparse_w2] Done in {time.monotonic()-t0:.1f}s", flush=True)
    finally:
        st.close()


if __name__ == "__main__":
    main()
