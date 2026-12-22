#!/usr/bin/env python3
"""
pack_nemo5_mtp.py — Pack Mistral 5 Nano native mtp_layers.0 speculative draft head.

Outputs inside <out_dir>:
  - nemo5_mtp_dense_q4.bin   (Q4DENSE1 container, ~49.5 MiB: 38 MiB NPU Tile32 Q4 +
                              11.5 MiB CPU Q8/BF16/F32)
  - nemo5_mtp_exp_map.bin    (N5EXMAP1 for 1 x 512 mtp_layers.0 experts -> feed into
                              pack_nemo5_q233.exe for 968 MiB 0-UFS RAM-pinned experts!)
"""
import argparse
import struct
import time
from pathlib import Path
import numpy as np

from pack_nemo5 import (
    MultiSafetensors,
    quant_q4_chunked,
    quant_q8_g64_np,
    write_q4dense_container,
    DIM,
    LATENT_DIM,
    EXP_HIDDEN,
    N_EXPERTS,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    raw_dir = Path(args.raw)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    st = MultiSafetensors(raw_dir)
    try:
        # 1. Write 1 x 512 MTP expert descriptor map (N5EXMAP1)
        map_path = out_dir / "nemo5_mtp_exp_map.bin"
        with open(map_path, "wb") as f:
            f.write(b"N5EXMAP1")
            f.write(struct.pack("<III", 1, N_EXPERTS, len(st.shard_list)))
            for s in st.shard_list:
                sb = s.encode("utf-8")
                f.write(struct.pack("<H", len(sb)) + sb)
            for e in range(N_EXPERTS):
                base = f"mtp_layers.0.experts.{e}"
                _, s_w1, o_w1, sz_w1, dt_w1, _ = st.meta(f"{base}.w1.weight")
                _, s_w1s, o_w1s, sz_w1s, dt_w1s, _ = st.meta(f"{base}.w1.weight_scale")
                _, s_w2, o_w2, sz_w2, dt_w2, _ = st.meta(f"{base}.w2.weight")
                _, s_w2s, o_w2s, sz_w2s, dt_w2s, _ = st.meta(f"{base}.w2.weight_scale")
                assert sz_w1 == 4096 * 384 and sz_w1s == 4096 * 24
                assert sz_w2 == 768 * 2048 and sz_w2s == 768 * 128
                assert dt_w1 == "U8" and dt_w1s == "U8" and dt_w2 == "U8" and dt_w2s == "U8"
                f.write(struct.pack("<IIIIQQQQ", s_w1, s_w1s, s_w2, s_w2s, o_w1, o_w1s, o_w2, o_w2s))
        print(f"[mtp] Wrote 512 MTP expert descriptors -> {map_path.name}", flush=True)

        # 2. Pack all 24 non-expert MTP tensors into Q4DENSE1 (~49.5 MiB)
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

        add_f32("mtp.norm_e", st.read_f32("mtp_norm_e.weight"))
        add_f32("mtp.norm_h", st.read_f32("mtp_norm_h.weight"))
        add_f32("mtp.norm_out", st.read_f32("mtp_norm.weight"))

        lin = st.read_f32("mtp_linear.weight")
        assert lin.shape == (DIM, 2 * DIM)
        add_q4("mtp.linear", lin)
        del lin

        p = "mtp_layers.0"
        add_f32("mtp.att_norm", st.read_f32(f"{p}.attention_norm.weight"))
        wq = st.read_f32(f"{p}.attention.wq.weight")
        wk = st.read_f32(f"{p}.attention.wk.weight")
        wv = st.read_f32(f"{p}.attention.wv.weight")
        wqkv = np.concatenate([wq, wk, wv], axis=0)
        assert wqkv.shape == (4608, DIM)
        add_q4("mtp.dsa_qkv", wqkv)
        del wq, wk, wv, wqkv

        wo = st.read_f32(f"{p}.attention.wo.weight")
        assert wo.shape == (DIM, 4096)
        add_q4("mtp.dsa_wo", wo)
        del wo

        add_f32("mtp.idx_qn_w", st.read_f32(f"{p}.attention.indexer.q_input_norm.weight"))
        add_f32("mtp.idx_qn_b", st.read_f32(f"{p}.attention.indexer.q_input_norm.bias"))
        add_bf16("mtp.idx_wqb", st.read_bf16_u16(f"{p}.attention.indexer.wq_b.weight"))
        iwk = st.read_bf16_u16(f"{p}.attention.indexer.wk.weight")
        iwp = st.read_bf16_u16(f"{p}.attention.indexer.weights_proj.weight")
        add_bf16("mtp.idx_wkw", np.concatenate([iwk, iwp], axis=0))
        add_f32("mtp.idx_kn_w", st.read_f32(f"{p}.attention.indexer.k_norm.weight"))
        add_f32("mtp.idx_kn_b", st.read_f32(f"{p}.attention.indexer.k_norm.bias"))

        add_f32("mtp.ffn_norm", st.read_f32(f"{p}.ffn_norm.weight"))
        add_f32("mtp.sc_norm", st.read_f32(f"{p}.shortcut_moe_pre_norm.weight"))
        add_bf16("mtp.gate", st.read_bf16_u16(f"{p}.gate.weight"))
        add_f32("mtp.rbias", st.read_f32(f"{p}.router_biases"))
        add_q8("mtp.down", st.read_f32(f"{p}.routed_expert_down_proj.weight"))
        add_f32("mtp.rnorm", st.read_f32(f"{p}.routed_expert_norm.weight"))
        add_q8("mtp.up", st.read_f32(f"{p}.routed_expert_up_proj.weight"))

        sw1 = st.read_f32(f"{p}.shared_experts.w1.weight")
        sw2 = st.read_f32(f"{p}.shared_experts.w2.weight")
        assert sw1.shape == (EXP_HIDDEN, DIM) and sw2.shape == (DIM, EXP_HIDDEN)
        add_q4("mtp.sh_w1", sw1)
        add_q4("mtp.sh_w2", sw2)
        del sw1, sw2

        write_q4dense_container(entries, out_dir / "nemo5_mtp_dense_q4.bin")
        print(f"[mtp] Dense pack complete in {time.monotonic()-t0:.1f}s", flush=True)
    finally:
        st.close()


if __name__ == "__main__":
    main()
