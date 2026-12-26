#!/usr/bin/env python3
"""
pack_whisper.py — Pack OpenAI Whisper-Large-v3-Turbo (809M: 32L encoder + 4L decoder)
into a single Q4DENSE1 bare-metal binary (`whisper_v3_turbo_q4.bin`, ~555 MiB) for
Snapdragon 8 Elite Hexagon v79 HMX FP16 (`Q4_OP_HMX_FP16_GEMM`) + Oryon ARMv8.4 SDOT.

Everything is self-contained inside ONE mmap'd file (zero external tokenizer/mel files):
  - mel_filters     [128, 201]    F32 (exact Slaney filterbank matching HF WhisperFeatureExtractor)
  - tok_offsets     [51867]       U32 (byte offsets into tok_bytes for vocab 0..51865)
  - tok_bytes       [N_bytes]     U8  (raw UTF-8 token bytes decoded from GPT-2 byte-level BPE)
  - conv1.w / .b    [1280,128,3]  F32 + [1280] F32
  - conv2.w / .b    [1280,1280,3] F32 + [1280] F32
  - enc.pos         [1500, 1280]  F32
  - e0..e31:
      attn_ln.w/.b  [1280]        F32
      qkv.{w,s,b}   [3840, 1280]  Q4_g64 + qkv.bias [3840] F32 (k_bias zero-filled)
      out.{w,s,b}   [1280, 1280]  Q4_g64 + out.bias [1280] F32
      ffn_ln.w/.b   [1280]        F32
      fc1.{w,s,b}   [5120, 1280]  Q4_g64 + fc1.bias [5120] F32
      fc2.{w,s,b}   [1280, 5120]  Q4_g64 + fc2.bias [1280] F32
  - enc.ln.w / .b   [1280]        F32
  - dec.embed       [51866, 1280] BF16 (u16) — exact token embeddings & tied lm_head!
  - dec.pos         [448, 1280]   F32
  - d0..d3:
      self_ln.w/.b  [1280]        F32
      sqkv.{w,s,b}  [3840, 1280]  Q4_g64 + sqkv.bias [3840] F32
      sout.{w,s,b}  [1280, 1280]  Q4_g64 + sout.bias [1280] F32
      cross_ln.w/.b [1280]        F32
      cq.{w,s,b}    [1280, 1280]  Q4_g64 + cq.bias   [1280] F32
      ckv.{w,s,b}   [2560, 1280]  Q4_g64 + ckv.bias  [2560] F32 (fused cross K||V for 1-shot HMX!)
      cout.{w,s,b}  [1280, 1280]  Q4_g64 + cout.bias [1280] F32
      ffn_ln.w/.b   [1280]        F32
      fc1.{w,s,b}   [5120, 1280]  Q4_g64 + fc1.bias  [5120] F32
      fc2.{w,s,b}   [1280, 5120]  Q4_g64 + fc2.bias  [1280] F32
  - dec.ln.w / .b   [1280]        F32
"""
import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_nemo5 import quant_q4_chunked, write_q4dense_container

D_MODEL = 1280
FFN_DIM = 5120
ENC_LAYERS = 32
DEC_LAYERS = 4
VOCAB = 51866


def slaney_mel_filterbank(sr=16000, n_fft=400, n_mels=128, fmin=0.0, fmax=8000.0) -> np.ndarray:
    """Exact Slaney mel filterbank matching librosa / OpenAI Whisper / HF WhisperFeatureExtractor."""
    n_freqs = n_fft // 2 + 1
    all_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)

    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - 0.0) / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(hz):
        if hz >= min_log_hz:
            return min_log_mel + math.log(hz / min_log_hz) / logstep
        return hz / f_sp

    def mel_to_hz(m):
        m = np.asarray(m, dtype=np.float64)
        out = f_sp * m
        mask = m >= min_log_mel
        out[mask] = min_log_hz * np.exp(logstep * (m[mask] - min_log_mel))
        return out

    m_min = hz_to_mel(fmin)
    m_max = hz_to_mel(fmax)
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = mel_to_hz(m_pts)
    f_diff = np.diff(f_pts)

    slopes = f_pts[np.newaxis, :] - all_freqs[:, np.newaxis]  # [n_freqs, n_mels+2]
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))  # [n_freqs, n_mels]

    enorm = 2.0 / (f_pts[2:n_mels + 2] - f_pts[:n_mels])
    fb *= enorm[np.newaxis, :]
    return np.ascontiguousarray(fb.T, dtype=np.float32)  # [128, 201]


def gpt2_unicode_to_bytes():
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def build_vocab_blobs(tokenizer_json_path: Path):
    tok_data = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
    id_to_piece = {}
    for piece, tid in tok_data["model"]["vocab"].items():
        id_to_piece[int(tid)] = (piece, False)
    for item in tok_data.get("added_tokens", []):
        id_to_piece[int(item["id"])] = (item["content"], bool(item.get("special", True)))

    u2b = gpt2_unicode_to_bytes()
    offsets = np.zeros(VOCAB + 1, dtype=np.uint32)
    blob = bytearray()
    for tid in range(VOCAB):
        offsets[tid] = len(blob)
        entry = id_to_piece.get(tid)
        if entry is None:
            continue
        piece, is_special = entry
        if is_special or tid >= 50257:
            raw = piece.encode("utf-8")
        else:
            raw = bytes(u2b[ch] for ch in piece if ch in u2b)
        blob.extend(raw)
    offsets[VOCAB] = len(blob)
    return offsets, np.frombuffer(bytes(blob), dtype=np.uint8).copy()


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = a.view(np.uint32)
    # Round-to-nearest-even
    rounding = ((u32 >> 16) & np.uint32(1)) + np.uint32(0x7FFF)
    return ((u32 + rounding) >> 16).astype(np.uint16)


class SingleSafetensors:
    def __init__(self, path: Path):
        self.f = open(path, "rb")
        hlen = struct.unpack("<Q", self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(hlen))
        self.hdr.pop("__metadata__", None)
        self.data_off = 8 + hlen

    def read_f32(self, name: str) -> np.ndarray:
        m = self.hdr[name]
        s0, s1 = m["data_offsets"]
        self.f.seek(self.data_off + s0)
        raw = self.f.read(s1 - s0)
        dt = m["dtype"]
        sh = m["shape"]
        if dt == "F16":
            return np.frombuffer(raw, dtype=np.float16).reshape(sh).astype(np.float32)
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(sh).copy()
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(sh)
            return (u16.astype(np.uint32) << 16).view(np.float32)
        raise ValueError(f"Unsupported dtype {dt} for {name}")

    def close(self):
        self.f.close()


def quant_q8_affine_chunked(w_f32: np.ndarray, chunk_rows: int = 2048):
    """Exact affine unsigned Q8_g64 packing matching qwen4_hmx_fp16.h hmx_f16_pack_w_q8 & n5_whisper.h:
       w_q: uint8 [M, K] (0..255), s: uint16 BF16 [M, K/64], b: uint16 BF16 [M, K/64]."""
    M, K = w_f32.shape
    assert K % 64 == 0
    ng = K // 64
    wq = np.empty((M, K), dtype=np.uint8)
    sb = np.empty((M, ng), dtype=np.uint16)
    bb = np.empty((M, ng), dtype=np.uint16)
    for r0 in range(0, M, chunk_rows):
        r1 = min(M, r0 + chunk_rows)
        x = np.ascontiguousarray(w_f32[r0:r1], dtype=np.float32).reshape(r1 - r0, ng, 64)
        xmin = x.min(axis=2, keepdims=True)
        xmax = x.max(axis=2, keepdims=True)
        sc = (xmax - xmin) / 255.0
        inv = np.where(sc > 1e-12, 1.0 / np.where(sc > 1e-12, sc, 1.0), 0.0)
        wq[r0:r1] = np.rint((x - xmin) * inv).clip(0, 255).astype(np.uint8).reshape(r1 - r0, K)
        sb[r0:r1] = f32_to_bf16_u16(sc[:, :, 0])
        bb[r0:r1] = f32_to_bf16_u16(xmin[:, :, 0])
    return wq, sb, bb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="Directory with model.safetensors + tokenizer.json")
    ap.add_argument("--out", required=True, help="Output Q4DENSE1 path (e.g. whisper_v3_turbo_q4.bin)")
    ap.add_argument("--dec-q8", action="store_true", help="Pack 4-layer decoder weights in lossless affine Q8_g64 (+55 MiB)")
    args = ap.parse_args()

    t0 = time.monotonic()
    raw_dir = Path(args.raw)
    st = SingleSafetensors(raw_dir / "model.safetensors")
    entries = []

    def add_f32(name: str, arr: np.ndarray):
        entries.append((name, np.ascontiguousarray(arr, dtype=np.float32)))

    def add_q4(prefix: str, mat: np.ndarray):
        wq, sb, bb = quant_q4_chunked(mat, chunk_rows=2048)
        entries.append((f"{prefix}.w", wq))
        entries.append((f"{prefix}.s", sb))
        entries.append((f"{prefix}.b", bb))

    def add_dec_lin(prefix: str, mat: np.ndarray):
        if args.dec_q8:
            wq, sb, bb = quant_q8_affine_chunked(mat, chunk_rows=2048)
            entries.append((f"{prefix}.w", wq))
            entries.append((f"{prefix}.s", sb))
            entries.append((f"{prefix}.b", bb))
        else:
            add_q4(prefix, mat)

    try:
        # 1. Mel filterbank + embedded tokenizer vocab
        mel_fb = slaney_mel_filterbank()
        assert mel_fb.shape == (128, 201)
        add_f32("mel_filters", mel_fb)

        tok_off, tok_bytes = build_vocab_blobs(raw_dir / "tokenizer.json")
        entries.append(("tok_offsets", tok_off))
        entries.append(("tok_bytes", tok_bytes))
        print(f"[whisper] mel_filters (128x201) + vocab ({VOCAB} toks, {len(tok_bytes)/1024:.1f} KiB)", flush=True)

        # 2. Encoder stem + positions
        add_f32("conv1.w", st.read_f32("model.encoder.conv1.weight"))
        add_f32("conv1.b", st.read_f32("model.encoder.conv1.bias"))
        add_f32("conv2.w", st.read_f32("model.encoder.conv2.weight"))
        add_f32("conv2.b", st.read_f32("model.encoder.conv2.bias"))
        add_f32("enc.pos", st.read_f32("model.encoder.embed_positions.weight"))

        # 3. 32 Encoder layers
        zero_k = np.zeros(D_MODEL, dtype=np.float32)
        for l in range(ENC_LAYERS):
            p = f"model.encoder.layers.{l}"
            add_f32(f"e{l}.attn_ln.w", st.read_f32(f"{p}.self_attn_layer_norm.weight"))
            add_f32(f"e{l}.attn_ln.b", st.read_f32(f"{p}.self_attn_layer_norm.bias"))

            wq = st.read_f32(f"{p}.self_attn.q_proj.weight")
            wk = st.read_f32(f"{p}.self_attn.k_proj.weight")
            wv = st.read_f32(f"{p}.self_attn.v_proj.weight")
            add_q4(f"e{l}.qkv", np.concatenate([wq, wk, wv], axis=0))
            del wq, wk, wv
            qb = st.read_f32(f"{p}.self_attn.q_proj.bias")
            vb = st.read_f32(f"{p}.self_attn.v_proj.bias")
            add_f32(f"e{l}.qkv.bias", np.concatenate([qb, zero_k, vb], axis=0))

            add_q4(f"e{l}.out", st.read_f32(f"{p}.self_attn.out_proj.weight"))
            add_f32(f"e{l}.out.bias", st.read_f32(f"{p}.self_attn.out_proj.bias"))

            add_f32(f"e{l}.ffn_ln.w", st.read_f32(f"{p}.final_layer_norm.weight"))
            add_f32(f"e{l}.ffn_ln.b", st.read_f32(f"{p}.final_layer_norm.bias"))

            add_q4(f"e{l}.fc1", st.read_f32(f"{p}.fc1.weight"))
            add_f32(f"e{l}.fc1.bias", st.read_f32(f"{p}.fc1.bias"))
            add_q4(f"e{l}.fc2", st.read_f32(f"{p}.fc2.weight"))
            add_f32(f"e{l}.fc2.bias", st.read_f32(f"{p}.fc2.bias"))

            if (l + 1) % 8 == 0:
                print(f"  [whisper] packed encoder {l+1}/{ENC_LAYERS} ({time.monotonic()-t0:.1f}s)", flush=True)

        add_f32("enc.ln.w", st.read_f32("model.encoder.layer_norm.weight"))
        add_f32("enc.ln.b", st.read_f32("model.encoder.layer_norm.bias"))

        # 4. Decoder embeddings (BF16 tied with lm_head) + positions
        emb = st.read_f32("model.decoder.embed_tokens.weight")
        assert emb.shape == (VOCAB, D_MODEL)
        entries.append(("dec.embed", f32_to_bf16_u16(emb)))
        del emb
        add_f32("dec.pos", st.read_f32("model.decoder.embed_positions.weight"))

        # 5. 4 Decoder layers
        for l in range(DEC_LAYERS):
            p = f"model.decoder.layers.{l}"
            add_f32(f"d{l}.self_ln.w", st.read_f32(f"{p}.self_attn_layer_norm.weight"))
            add_f32(f"d{l}.self_ln.b", st.read_f32(f"{p}.self_attn_layer_norm.bias"))

            sq = st.read_f32(f"{p}.self_attn.q_proj.weight")
            sk = st.read_f32(f"{p}.self_attn.k_proj.weight")
            sv = st.read_f32(f"{p}.self_attn.v_proj.weight")
            add_dec_lin(f"d{l}.sqkv", np.concatenate([sq, sk, sv], axis=0))
            del sq, sk, sv
            sqb = st.read_f32(f"{p}.self_attn.q_proj.bias")
            svb = st.read_f32(f"{p}.self_attn.v_proj.bias")
            add_f32(f"d{l}.sqkv.bias", np.concatenate([sqb, zero_k, svb], axis=0))

            add_dec_lin(f"d{l}.sout", st.read_f32(f"{p}.self_attn.out_proj.weight"))
            add_f32(f"d{l}.sout.bias", st.read_f32(f"{p}.self_attn.out_proj.bias"))

            add_f32(f"d{l}.cross_ln.w", st.read_f32(f"{p}.encoder_attn_layer_norm.weight"))
            add_f32(f"d{l}.cross_ln.b", st.read_f32(f"{p}.encoder_attn_layer_norm.bias"))

            add_dec_lin(f"d{l}.cq", st.read_f32(f"{p}.encoder_attn.q_proj.weight"))
            add_f32(f"d{l}.cq.bias", st.read_f32(f"{p}.encoder_attn.q_proj.bias"))

            ck = st.read_f32(f"{p}.encoder_attn.k_proj.weight")
            cv = st.read_f32(f"{p}.encoder_attn.v_proj.weight")
            add_dec_lin(f"d{l}.ckv", np.concatenate([ck, cv], axis=0))
            del ck, cv
            cvb = st.read_f32(f"{p}.encoder_attn.v_proj.bias")
            add_f32(f"d{l}.ckv.bias", np.concatenate([zero_k, cvb], axis=0))

            add_dec_lin(f"d{l}.cout", st.read_f32(f"{p}.encoder_attn.out_proj.weight"))
            add_f32(f"d{l}.cout.bias", st.read_f32(f"{p}.encoder_attn.out_proj.bias"))

            add_f32(f"d{l}.ffn_ln.w", st.read_f32(f"{p}.final_layer_norm.weight"))
            add_f32(f"d{l}.ffn_ln.b", st.read_f32(f"{p}.final_layer_norm.bias"))

            add_dec_lin(f"d{l}.fc1", st.read_f32(f"{p}.fc1.weight"))
            add_f32(f"d{l}.fc1.bias", st.read_f32(f"{p}.fc1.bias"))
            add_dec_lin(f"d{l}.fc2", st.read_f32(f"{p}.fc2.weight"))
            add_f32(f"d{l}.fc2.bias", st.read_f32(f"{p}.fc2.bias"))

        add_f32("dec.ln.w", st.read_f32("model.decoder.layer_norm.weight"))
        add_f32("dec.ln.b", st.read_f32("model.decoder.layer_norm.bias"))

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        write_q4dense_container(entries, out_path)
        sz_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"[DONE] {out_path} ({sz_mb:.1f} MiB, {len(entries)} tensors) in {time.monotonic()-t0:.1f}s", flush=True)
    finally:
        st.close()


if __name__ == "__main__":
    main()
