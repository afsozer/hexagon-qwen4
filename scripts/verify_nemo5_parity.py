#!/usr/bin/env python3
"""
verify_nemo5_parity.py — Pure-NumPy raw BF16 + raw MXFP4 reference forward pass
for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview).

Compares block-by-block WideResidual streams and final 262,144 logits against
nemo5_host.exe (--dump-parity) and also measures GDP Q4 vs BF16 sensitivity.
"""
import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np

PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
DIM = 3072
LATENT_DIM = 768
EXP_HIDDEN = 4096
N_EXPERTS = 512
TOP_K = 10
ROUTED_SCALE = 3.16
CLAMP_SCALE = 16.0
RMS_EPS = 1e-5
IDX_EPS = 1e-6
MAX_FORGET = 0.1
VOCAB = 262144

E2M1_X2 = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32
)


def parse_blocks():
    blocks = []
    i = 0
    bidx = 0
    while i < len(PATTERN):
        mkind = PATTERN[i]
        msub = i
        i += 1
        fsub = -1
        fkind = " "
        if i < len(PATTERN) and PATTERN[i] in ("-", "E"):
            fkind = PATTERN[i]
            fsub = i if fkind == "-" else msub
            i += 1
        blocks.append((bidx, msub, mkind, fsub, fkind))
        bidx += 1
    return blocks


class RawCheckpoint:
    def __init__(self, raw_dir: Path):
        self.raw_dir = raw_dir
        idx = json.loads((raw_dir / "consolidated.safetensors.index.json").read_text("utf-8"))
        self.wm = idx["weight_map"]
        self.shards = {}
        for s in sorted(set(self.wm.values())):
            f = open(raw_dir / s, "rb")
            hl = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hl))
            hdr.pop("__metadata__", None)
            self.shards[s] = (f, 8 + hl, hdr)

    def read_raw(self, name: str):
        s = self.wm[name]
        f, base, hdr = self.shards[s]
        m = hdr[name]
        s0, s1 = m["data_offsets"]
        f.seek(base + s0)
        return f.read(s1 - s0), m["dtype"], m["shape"]

    def f32(self, name: str) -> np.ndarray:
        raw, dt, sh = self.read_raw(name)
        if dt == "F32":
            return np.frombuffer(raw, np.float32).reshape(sh).copy()
        if dt == "BF16":
            u16 = np.frombuffer(raw, np.uint16).reshape(sh)
            return (u16.astype(np.uint32) << 16).view(np.float32)
        if dt == "F16":
            return np.frombuffer(raw, np.float16).reshape(sh).astype(np.float32)
        raise ValueError(f"Unsupported dtype {dt} for {name}")

    def u8(self, name: str) -> np.ndarray:
        raw, dt, sh = self.read_raw(name)
        assert dt == "U8"
        return np.frombuffer(raw, np.uint8).reshape(sh).copy()

    def read_embed_row(self, tok_id: int) -> np.ndarray:
        s = self.wm["tok_embeddings.weight"]
        f, base, hdr = self.shards[s]
        m = hdr["tok_embeddings.weight"]
        f.seek(base + m["data_offsets"][0] + tok_id * DIM * 2)
        u16 = np.frombuffer(f.read(DIM * 2), np.uint16)
        return (u16.astype(np.uint32) << 16).view(np.float32)

    def close(self):
        for f, _, _ in self.shards.values():
            f.close()


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def silu(x):
    return x * sigmoid(x)


def rmsnorm(x, w, eps=RMS_EPS):
    v = np.mean(x * x, dtype=np.float64)
    return (x * float(1.0 / math.sqrt(v + eps))) * w


def layernorm(x, w, b, eps=IDX_EPS):
    mu = float(np.mean(x, dtype=np.float64))
    d = x - mu
    v = float(np.mean(d * d, dtype=np.float64))
    return (d * float(1.0 / math.sqrt(v + eps))) * w + b


def clamped_relu2(x):
    c = CLAMP_SCALE * np.tanh(x * (1.0 / CLAMP_SCALE))
    r = np.maximum(0.0, c)
    return r * r


def dequant_mxfp4(w_u8: np.ndarray, s_u8: np.ndarray) -> np.ndarray:
    """Exact MXFP4 E2M1 + UE8M0 dequantization -> FP32 [rows, cols]."""
    rows, half_cols = w_u8.shape
    lo = E2M1_X2[w_u8 & 0x0F]
    hi = E2M1_X2[w_u8 >> 4]
    vals = np.empty((rows, half_cols * 2), dtype=np.float32)
    vals[:, 0::2] = lo
    vals[:, 1::2] = hi
    # 0.5 * 2^(e - 127) (handle e == 0 -> 2^-128 or 0; check OCP MXFP4 spec!)
    e = s_u8.astype(np.int32)
    sc = np.where(e == 0, np.float32(2.0 ** -128), np.ldexp(np.float32(0.5), e - 127)).astype(np.float32)
    sc_full = np.repeat(sc, 32, axis=1)
    return vals * sc_full


def wide_read_norm(streams, read_logit, norm_w):
    f = sigmoid(read_logit)
    mix = f[0] * streams[0] + f[1] * streams[1] + f[2] * streams[2]
    return rmsnorm(mix, norm_w, RMS_EPS)


def wide_write(streams, write_logit, ret_logit, upd):
    for s in range(3):
        wr = float(sigmoid(write_logit[s]) * 2.0)
        ret = float(1.0 - MAX_FORGET * sigmoid(-ret_logit[s]))
        streams[s] = streams[s] * ret + upd * wr


def run_reference(raw_dir: Path, tokens: list, dump_dir: Path | None = None):
    ckpt = RawCheckpoint(raw_dir)
    blocks = parse_blocks()
    t0 = time.monotonic()

    n_gdp = 32
    n_dsa = 8
    conv_state = [np.zeros((3, 16896), dtype=np.float32) for _ in range(n_gdp)]
    gdp_S = [np.zeros((24, 64, 128), dtype=np.float32) for _ in range(n_gdp)]
    dsa_k = [[] for _ in range(n_dsa)]
    dsa_v = [[] for _ in range(n_dsa)]
    idx_k = [[] for _ in range(n_dsa)]

    last_block_streams = []
    logits = None

    for ti, tok in enumerate(tokens):
        emb = ckpt.read_embed_row(tok)
        streams = [emb.copy(), emb.copy(), emb.copy()]
        last_block_streams = []
        gi = 0
        di = 0
        for bidx, msub, mkind, fsub, fkind in blocks:
            att_r = ckpt.f32(f"layers.{msub}.attention_connection.reader.read_logit")
            att_w = ckpt.f32(f"layers.{msub}.attention_connection.writer.write_logit")
            att_ret = ckpt.f32(f"layers.{msub}.attention_connection.writer.discount.retention_logit")
            att_norm = ckpt.f32(f"layers.{msub}.attention_norm.weight")
            x_att = wide_read_norm(streams, att_r, att_norm)

            # Shortcut MoE BEFORE mixer (shortcut_moe_pos1 = true)
            routed_out = None
            if fkind == "E":
                sc_r = ckpt.f32(f"layers.{msub}.shortcut_moe_reader.read_logit")
                sc_norm = ckpt.f32(f"layers.{msub}.shortcut_moe_pre_norm.weight")
                x_sc = wide_read_norm(streams, sc_r, sc_norm)
                gate = ckpt.f32(f"layers.{msub}.gate.weight")
                rbias = ckpt.f32(f"layers.{msub}.router_biases")
                g_logits = gate @ x_sc
                scores = sigmoid(g_logits)
                keys = scores + rbias
                top_ids = np.argsort(-keys, kind="stable")[:TOP_K]
                top_w = scores[top_ids]
                top_w = top_w * (ROUTED_SCALE / float(np.sum(top_w)))

                down = ckpt.f32(f"layers.{msub}.routed_expert_down_proj.weight")
                z_in = down @ x_sc
                z_acc = np.zeros((LATENT_DIM,), dtype=np.float32)
                for k_idx in range(TOP_K):
                    eid = int(top_ids[k_idx])
                    base = f"layers.{msub}.experts.{eid}"
                    w1 = dequant_mxfp4(ckpt.u8(f"{base}.w1.weight"), ckpt.u8(f"{base}.w1.weight_scale"))
                    w2 = dequant_mxfp4(ckpt.u8(f"{base}.w2.weight"), ckpt.u8(f"{base}.w2.weight_scale"))
                    h = clamped_relu2(w1 @ z_in)
                    z_acc += float(top_w[k_idx]) * (w2 @ h)
                rnorm = ckpt.f32(f"layers.{msub}.routed_expert_norm.weight")
                up = ckpt.f32(f"layers.{msub}.routed_expert_up_proj.weight")
                routed_out = up @ rmsnorm(z_acc, rnorm, RMS_EPS)

            # Mixer
            if mkind == "M":
                q = ckpt.f32(f"layers.{msub}.attention.wq.weight") @ x_att
                k = ckpt.f32(f"layers.{msub}.attention.wk.weight") @ x_att
                v = ckpt.f32(f"layers.{msub}.attention.wv.weight") @ x_att
                gate_o = ckpt.f32(f"layers.{msub}.attention.wo_gate.weight") @ x_att
                dec = ckpt.f32(f"layers.{msub}.attention.w_decay.weight") @ x_att
                beta = ckpt.f32(f"layers.{msub}.attention.w_beta.weight") @ x_att

                qkv = np.concatenate([q, k, v])
                qc = ckpt.f32(f"layers.{msub}.attention.q_conv1d.weight").reshape(3072, 4)
                kc = ckpt.f32(f"layers.{msub}.attention.k_conv1d.weight").reshape(9216, 4)
                vc = ckpt.f32(f"layers.{msub}.attention.v_conv1d.weight").reshape(4608, 4)
                cw = np.concatenate([qc, kc, vc], axis=0)
                cs = conv_state[gi]
                conv_out = cw[:, 0] * cs[0] + cw[:, 1] * cs[1] + cw[:, 2] * cs[2] + cw[:, 3] * qkv
                cs[0] = cs[1]
                cs[1] = cs[2]
                cs[2] = qkv
                conv_out = silu(conv_out)

                alog = ckpt.f32(f"layers.{msub}.attention.decay.A_log")
                dtb = ckpt.f32(f"layers.{msub}.attention.decay.dt_bias")
                onorm = ckpt.f32(f"layers.{msub}.attention.o_norm.weight")
                q_c = conv_out[:3072].reshape(24, 128)
                k_c = conv_out[3072 : 3072 + 9216].reshape(24, 3, 128)
                v_c = conv_out[3072 + 9216 :].reshape(24, 3, 64)
                b_c = sigmoid(beta).reshape(24, 3)

                S = gdp_S[gi]
                y_gdp = np.zeros((24, 64), dtype=np.float32)
                for h in range(24):
                    dx = float(dec[h] + dtb[h])
                    sp = math.log(1.0 + math.exp(dx)) if dx <= 20.0 else dx
                    gamma = math.exp(-math.exp(float(alog[h])) * sp)
                    Sh = S[h] * gamma
                    for m in range(3):
                        km = k_c[h, m]
                        km = km / math.sqrt(float(np.dot(km, km)) + 1e-6)
                        pred = Sh @ km
                        d = float(b_c[h, m]) * (v_c[h, m] - pred)
                        Sh = Sh + np.outer(d, km)
                    S[h] = Sh
                    qh = q_c[h]
                    qh = qh * ((1.0 / math.sqrt(128.0)) / math.sqrt(float(np.dot(qh, qh)) + 1e-6))
                    yh = Sh @ qh
                    gh = gate_o[h * 64 : (h + 1) * 64]
                    yg = yh * silu(gh)
                    y_gdp[h] = rmsnorm(yg, onorm[h * 64 : (h + 1) * 64], RMS_EPS)
                mix_out = ckpt.f32(f"layers.{msub}.attention.wo.weight") @ y_gdp.reshape(-1)
                gi += 1
            else:
                q = (ckpt.f32(f"layers.{msub}.attention.wq.weight") @ x_att).reshape(16, 256)
                k = ckpt.f32(f"layers.{msub}.attention.wk.weight") @ x_att
                v = ckpt.f32(f"layers.{msub}.attention.wv.weight") @ x_att
                dsa_k[di].append(k)
                dsa_v[di].append(v)
                K_mat = np.stack(dsa_k[di], axis=0)
                V_mat = np.stack(dsa_v[di], axis=0)
                attn_o = np.zeros((16, 256), dtype=np.float32)
                for h in range(16):
                    sc = (K_mat @ q[h]) * (1.0 / 16.0)
                    sc = sc - np.max(sc)
                    p = np.exp(sc)
                    p = p / np.sum(p)
                    attn_o[h] = p @ V_mat
                mix_out = ckpt.f32(f"layers.{msub}.attention.wo.weight") @ attn_o.reshape(-1)
                di += 1

            wide_write(streams, att_w, att_ret, mix_out)

            # FFN / Shared+Routed
            if fkind == "-":
                ffn_r = ckpt.f32(f"layers.{fsub}.ffn_connection.reader.read_logit")
                ffn_w = ckpt.f32(f"layers.{fsub}.ffn_connection.writer.write_logit")
                ffn_ret = ckpt.f32(f"layers.{fsub}.ffn_connection.writer.discount.retention_logit")
                ffn_norm = ckpt.f32(f"layers.{fsub}.ffn_norm.weight")
                x_f = wide_read_norm(streams, ffn_r, ffn_norm)
                w1 = ckpt.f32(f"layers.{fsub}.ffn.ffn.w1.weight")
                w2 = ckpt.f32(f"layers.{fsub}.ffn.ffn.w2.weight")
                ffn_o = w2 @ clamped_relu2(w1 @ x_f)
                wide_write(streams, ffn_w, ffn_ret, ffn_o)
            elif fkind == "E":
                ffn_r = ckpt.f32(f"layers.{msub}.ffn_connection.reader.read_logit")
                ffn_w = ckpt.f32(f"layers.{msub}.ffn_connection.writer.write_logit")
                ffn_ret = ckpt.f32(f"layers.{msub}.ffn_connection.writer.discount.retention_logit")
                ffn_norm = ckpt.f32(f"layers.{msub}.ffn_norm.weight")
                x_f = wide_read_norm(streams, ffn_r, ffn_norm)
                sw1 = ckpt.f32(f"layers.{msub}.shared_experts.w1.weight")
                sw2 = ckpt.f32(f"layers.{msub}.shared_experts.w2.weight")
                sh_o = sw2 @ clamped_relu2(sw1 @ x_f)
                wide_write(streams, ffn_w, ffn_ret, sh_o + routed_out)

            st_cat = np.concatenate(streams)
            last_block_streams.append(st_cat.copy())
            if ti == len(tokens) - 1 and (bidx in (0, 1, 2, 3, 19, 39)):
                print(f"  [ref] tok={ti} b{bidx:02d} ({mkind}{fkind}) stream_l2={np.linalg.norm(st_cat):.4f}", flush=True)

        if ti == len(tokens) - 1:
            final_r = ckpt.f32("wide_residual_readout.read_logit")
            final_norm = ckpt.f32("norm.weight")
            x_fin = wide_read_norm(streams, final_r, final_norm)
            lm = ckpt.f32("output.weight")
            logits = lm @ x_fin

    ckpt.close()
    top20 = np.argsort(-logits)[:20]
    print(f"[ref] Done {len(tokens)} tok in {time.monotonic()-t0:.1f}s | top5 ids={top20[:5].tolist()} vals={np.round(logits[top20[:5]], 3).tolist()}")
    if dump_dir:
        dump_dir.mkdir(parents=True, exist_ok=True)
        np.stack(last_block_streams).astype(np.float32).tofile(dump_dir / "ref_streams.bin")
        logits.astype(np.float32).tofile(dump_dir / "ref_logits.bin")
    return last_block_streams, logits


def compare_dumps(dump_dir: Path):
    ref_s = np.fromfile(dump_dir / "ref_streams.bin", np.float32).reshape(40, 3 * DIM)
    eng_s = np.fromfile(dump_dir / "eng_streams.bin", np.float32).reshape(40, 3 * DIM)
    ref_l = np.fromfile(dump_dir / "ref_logits.bin", np.float32)
    eng_l = np.fromfile(dump_dir / "eng_logits.bin", np.float32)

    print("=== Block-by-block WideResidual Cosine Similarity (BF16+MXFP4 Ref vs C Engine) ===")
    for b in range(40):
        a, c = ref_s[b], eng_s[b]
        cos = float(np.dot(a, c) / (np.linalg.norm(a) * np.linalg.norm(c) + 1e-12))
        rel = float(np.linalg.norm(a - c) / (np.linalg.norm(a) + 1e-12))
        if b < 6 or b % 5 == 4 or b >= 37 or cos < 0.995:
            print(f"  b{b:02d}: cos={cos:.6f}  rel_l2={rel:.4f}  ref_norm={np.linalg.norm(a):.3f}  eng_norm={np.linalg.norm(c):.3f}")

    lcos = float(np.dot(ref_l, eng_l) / (np.linalg.norm(ref_l) * np.linalg.norm(eng_l) + 1e-12))
    r_top = np.argsort(-ref_l)[:20]
    e_top = np.argsort(-eng_l)[:20]
    overlap10 = len(set(r_top[:10].tolist()) & set(e_top[:10].tolist()))
    # KL(ref || eng) at temp=1.0
    rp = np.exp(ref_l - np.max(ref_l)); rp /= np.sum(rp)
    ep = np.exp(eng_l - np.max(eng_l)); ep /= np.sum(ep)
    kl = float(np.sum(rp * np.log((rp + 1e-12) / (ep + 1e-12))))
    print(f"\n=== FINAL LOGITS (262,144 vocab) ===")
    print(f"  cosine  = {lcos:.6f}")
    print(f"  KL(r|e) = {kl:.5f} nats")
    print(f"  top-1   = ref:{int(r_top[0])} ({ref_l[r_top[0]]:.3f}) vs eng:{int(e_top[0])} ({eng_l[e_top[0]]:.3f})  {'EXACT MATCH' if r_top[0]==e_top[0] else 'DIFF'}")
    print(f"  top-10 overlap = {overlap10}/10")
    print(f"  ref top-10: {r_top[:10].tolist()}")
    print(f"  eng top-10: {e_top[:10].tolist()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--tokens", default="1,3,19529,4")
    ap.add_argument("--dump-dir", default="parity_dump")
    ap.add_argument("--compare-only", action="store_true")
    args = ap.parse_args()
    dd = Path(args.dump_dir)
    if not args.compare_only:
        toks = [int(x) for x in args.tokens.split(",") if x.strip()]
        run_reference(Path(args.raw), toks, dd)
    if (dd / "eng_logits.bin").is_file() and (dd / "ref_logits.bin").is_file():
        compare_dumps(dd)


if __name__ == "__main__":
    main()
