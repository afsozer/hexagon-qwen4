#!/usr/bin/env python3
"""
pack_nemo5_vision.py — Dalga 1C: Pack 30-Layer Native Pixtral Vision Encoder for Mistral 5 Nano.

Reads all 276 vision tensors from packed-nemo5-raw safetensors into Q4DENSE1 container `nemo5_vision_q4.bin` (~877 MiB):
  - patch_conv      [2048, 3, 14, 14] F32 (4.6 MiB)
  - ln_pre          [2048]            F32
  - v0..v29:
      att_norm      [2048]            F32
      qkv.{w,s,b}   [6144, 2048]      Q4_g64 (fused wq || wk || wv)
      wo.{w,s,b}    [2048, 2048]      Q4_g64
      ffn_norm      [2048]            F32
      w13.{w,s,b}   [12288, 2048]     Q4_g64 (fused w1 || w3 SwiGLU)
      w2.{w,s,b}    [2048, 6144]      Q4_g64
  - pre_mm_norm     [2048]            F32
  - merge.{w,s,b}   [2048, 8192]      Q4_g64 (2x2 spatial patch merger)
  - adp_in.{w,s,b}  [3072, 2048]      Q4_g64 (GELU-tanh projector in)
  - adp_out.{w,s,b} [3072, 3072]      Q4_g64 (GELU-tanh projector out)

At runtime on phone: mmap'd ONLY when an image is attached, then madvise(MADV_DONTNEED) immediately after -> 0 B permanent RAM!
"""
import argparse
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_nemo5 import MultiSafetensors, quant_q4_chunked, write_q4dense_container

V_LAYERS = 30
V_DIM = 2048
V_INTER = 6144
LM_DIM = 3072


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True, help="Output path (e.g. packed-nemo5/nemo5_vision_q4.bin)")
    args = ap.parse_args()

    t0 = time.monotonic()
    st = MultiSafetensors(Path(args.raw))
    entries = []

    def add_f32(name: str, arr: np.ndarray):
        entries.append((name, np.ascontiguousarray(arr, dtype=np.float32)))

    def add_q4(prefix: str, mat: np.ndarray):
        wq, sb, bb = quant_q4_chunked(mat, chunk_rows=2048)
        entries.append((f"{prefix}.w", wq))
        entries.append((f"{prefix}.s", sb))
        entries.append((f"{prefix}.b", bb))

    try:
        pc = st.read_f32("vision_encoder.patch_conv.weight")
        assert pc.shape == (V_DIM, 3, 14, 14), f"bad patch_conv {pc.shape}"
        add_f32("patch_conv", pc)
        add_f32("ln_pre", st.read_f32("vision_encoder.ln_pre.weight"))

        for l in range(V_LAYERS):
            lt0 = time.monotonic()
            p = f"vision_encoder.transformer.layers.{l}"
            add_f32(f"v{l}.att_norm", st.read_f32(f"{p}.attention_norm.weight"))
            wq = st.read_f32(f"{p}.attention.wq.weight")
            wk = st.read_f32(f"{p}.attention.wk.weight")
            wv = st.read_f32(f"{p}.attention.wv.weight")
            qkv = np.concatenate([wq, wk, wv], axis=0)
            assert qkv.shape == (3 * V_DIM, V_DIM)
            add_q4(f"v{l}.qkv", qkv)
            del wq, wk, wv, qkv

            wo = st.read_f32(f"{p}.attention.wo.weight")
            assert wo.shape == (V_DIM, V_DIM)
            add_q4(f"v{l}.wo", wo)
            del wo

            add_f32(f"v{l}.ffn_norm", st.read_f32(f"{p}.ffn_norm.weight"))
            w1 = st.read_f32(f"{p}.feed_forward.w1.weight")
            w3 = st.read_f32(f"{p}.feed_forward.w3.weight")
            w13 = np.concatenate([w1, w3], axis=0)
            assert w13.shape == (2 * V_INTER, V_DIM)
            add_q4(f"v{l}.w13", w13)
            del w1, w3, w13

            w2 = st.read_f32(f"{p}.feed_forward.w2.weight")
            assert w2.shape == (V_DIM, V_INTER)
            add_q4(f"v{l}.w2", w2)
            del w2

            if (l + 1) % 6 == 0 or l == V_LAYERS - 1:
                print(f"  [vision] packed layer {l+1}/{V_LAYERS} ({time.monotonic()-lt0:.2f}s)", flush=True)

        add_f32("pre_mm_norm", st.read_f32("pre_mm_projector_norm.weight"))
        pm = st.read_f32("patch_merger.merging_layer.weight")
        assert pm.shape == (V_DIM, 4 * V_DIM)
        add_q4("merge", pm)
        del pm

        ain = st.read_f32("vision_language_adapter.w_in.weight")
        aout = st.read_f32("vision_language_adapter.w_out.weight")
        assert ain.shape == (LM_DIM, V_DIM) and aout.shape == (LM_DIM, LM_DIM)
        add_q4("adp_in", ain)
        add_q4("adp_out", aout)
        del ain, aout

        write_q4dense_container(entries, Path(args.out))
        print(f"[vision] All 30 layers packed in {time.monotonic()-t0:.1f}s", flush=True)
    finally:
        st.close()


if __name__ == "__main__":
    main()
