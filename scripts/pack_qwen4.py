#!/usr/bin/env python3
"""
Pack Qwen4-35B-A3B-OBLITERATED-oQ4e-mtp safetensors into 4 bare-metal,
128B/4KB-aligned binary files for Honor Magic7 Pro (Hexagon v79 + UFS 4.0):

  1. qwen4_dense.bin   (~2.35 GB) - All non-expert dense weights + router + lm_head (128B aligned)
  2. qwen4_experts.bin (~18.12 GB) - 40*256 experts, each 1,769,472 bytes (exact 432*4096 = 4KB O_DIRECT aligned!)
  3. qwen4_engram.bin  (~12.80 GB) - 160,003,584 rows x 80 bytes (64B w + 8B s + 8B b), UFS streamed
  4. qwen4_embed.bin   (~0.54 GB)  - 248,320 rows x 2,176 bytes (2048B w + 64B s + 64B b), UFS streamed
"""
import glob, json, os, struct, sys, time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("QWEN4_MODEL_DIR", "./model"))
OUT_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(os.environ.get("QWEN4_PACKED_DIR", str(REPO_ROOT / "packed")))

EXPERT_PROJ_W = 512 * 256 * 4   # 524,288 B (gate/up weight U32 [512, 256], or down [2048, 64])
EXPERT_PROJ_S = 512 * 32 * 2    # 32,768 B (BF16 scales, or down [2048, 8])
EXPERT_PROJ_B = 512 * 32 * 2    # 32,768 B (BF16 biases)
EXPERT_ONE_PROJ = EXPERT_PROJ_W + EXPERT_PROJ_S + EXPERT_PROJ_B  # 589,824 B
EXPERT_STRIDE = 3 * EXPERT_ONE_PROJ  # 1,769,472 B = 432 * 4096 (exact 4KB multiple!)

assert EXPERT_STRIDE % 4096 == 0

class SafetensorsReader:
    def __init__(self, model_dir: Path):
        self.files = {}
        self.index = {}  # name -> (path, data_start, off0, off1, dtype, shape)
        for p in sorted(glob.glob(str(model_dir / "model-*.safetensors"))):
            f = open(p, "rb")
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            data_start = 8 + hlen
            self.files[p] = f
            for name, info in hdr.items():
                if name == "__metadata__":
                    continue
                off0, off1 = info["data_offsets"]
                self.index[name] = (p, data_start, off0, off1, info["dtype"], info["shape"])

    def read_bytes(self, name: str) -> bytes:
        p, ds, off0, off1, _, _ = self.index[name]
        f = self.files[p]
        f.seek(ds + off0)
        return f.read(off1 - off0)

    def read_slice(self, name: str, byte_off: int, byte_len: int) -> bytes:
        p, ds, off0, off1, _, _ = self.index[name]
        assert byte_off + byte_len <= (off1 - off0)
        f = self.files[p]
        f.seek(ds + off0 + byte_off)
        return f.read(byte_len)

    def close(self):
        for f in self.files.values():
            f.close()

def align_up(x, a):
    return (x + a - 1) & ~(a - 1)

def pack_embed(st: SafetensorsReader, out_path: Path):
    if out_path.exists() and out_path.stat().st_size == 248320 * 2176:
        print(f"[embed] Already exists ({out_path.stat().st_size/1e6:.1f} MB), skipping.")
        return
    t0 = time.time()
    print(f"[embed] Packing 248,320 rows x 2,176 B -> {out_path}...")
    w = st.read_bytes("language_model.model.embed_tokens.weight")
    s = st.read_bytes("language_model.model.embed_tokens.scales")
    b = st.read_bytes("language_model.model.embed_tokens.biases")
    assert len(w) == 248320 * 2048 and len(s) == 248320 * 64 and len(b) == 248320 * 64
    with open(out_path, "wb") as f:
        # Process in chunks of 4096 rows
        for r0 in range(0, 248320, 4096):
            r1 = min(248320, r0 + 4096)
            buf = bytearray((r1 - r0) * 2176)
            mv = memoryview(buf)
            for i, r in enumerate(range(r0, r1)):
                o = i * 2176
                mv[o:o+2048] = w[r*2048:(r+1)*2048]
                mv[o+2048:o+2112] = s[r*64:(r+1)*64]
                mv[o+2112:o+2176] = b[r*64:(r+1)*64]
            f.write(buf)
    print(f"[embed] Done in {time.time()-t0:.1f}s ({out_path.stat().st_size/1e6:.1f} MB)")

def pack_dense(st: SafetensorsReader, out_path: Path):
    t0 = time.time()
    print(f"[dense] Packing all non-expert dense weights + lm_head -> {out_path}...")
    # Collect all text tensors except vision, mtp, switch_mlp, embed_tokens, ngram_embedding.shards.*
    names = []
    for name in sorted(st.index.keys()):
        if name.startswith(("vision", "mtp.")):
            continue
        if ".switch_mlp." in name:
            continue
        if ".ngram_embedding.shards." in name:
            continue
        if name.startswith("language_model.model.embed_tokens."):
            continue
        names.append(name)

    # Binary format:
    #   magic[8] = b"Q4DENSE1"
    #   uint64 header_json_len (padded to 128B after magic+len+json)
    #   JSON array of {name, dtype, shape, offset, size}
    #   Payload (each tensor 128-byte aligned)
    entries = []
    cur = 0
    for name in names:
        _, _, off0, off1, dtype, shape = st.index[name]
        sz = off1 - off0
        entries.append({"name": name, "dtype": dtype, "shape": shape, "offset": cur, "size": sz})
        cur = align_up(cur + sz, 128)

    hdr_bytes = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    data_base = align_up(16 + len(hdr_bytes), 4096)
    # Rebase offsets to absolute file offsets
    for e in entries:
        e["offset"] += data_base
    hdr_bytes = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    assert 16 + len(hdr_bytes) <= data_base

    with open(out_path, "wb") as f:
        f.write(b"Q4DENSE1")
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(b"\x00" * (data_base - (16 + len(hdr_bytes))))
        pos = data_base
        for e in entries:
            if pos < e["offset"]:
                f.write(b"\x00" * (e["offset"] - pos))
                pos = e["offset"]
            raw = st.read_bytes(e["name"])
            f.write(raw)
            pos += len(raw)
        end_pad = align_up(pos, 128) - pos
        if end_pad:
            f.write(b"\x00" * end_pad)
    print(f"[dense] Done in {time.time()-t0:.1f}s ({len(entries)} tensors, {out_path.stat().st_size/1e9:.3f} GB)")

def pack_experts(st: SafetensorsReader, out_path: Path):
    expected_sz = 40 * 256 * EXPERT_STRIDE
    if out_path.exists() and out_path.stat().st_size == expected_sz:
        print(f"[experts] Already exists ({expected_sz/1e9:.3f} GB), skipping.")
        return
    t0 = time.time()
    print(f"[experts] Packing 40x256 experts x {EXPERT_STRIDE} B ({expected_sz/1e9:.3f} GB) -> {out_path}...")
    with open(out_path, "wb") as f:
        for l in range(40):
            pref = f"language_model.model.layers.{l}.mlp.switch_mlp"
            gw = st.read_bytes(f"{pref}.gate_proj.weight")
            gs = st.read_bytes(f"{pref}.gate_proj.scales")
            gb = st.read_bytes(f"{pref}.gate_proj.biases")
            uw = st.read_bytes(f"{pref}.up_proj.weight")
            us = st.read_bytes(f"{pref}.up_proj.scales")
            ub = st.read_bytes(f"{pref}.up_proj.biases")
            dw = st.read_bytes(f"{pref}.down_proj.weight")
            ds = st.read_bytes(f"{pref}.down_proj.scales")
            db = st.read_bytes(f"{pref}.down_proj.biases")
            for e in range(256):
                f.write(gw[e*EXPERT_PROJ_W:(e+1)*EXPERT_PROJ_W])
                f.write(gs[e*EXPERT_PROJ_S:(e+1)*EXPERT_PROJ_S])
                f.write(gb[e*EXPERT_PROJ_B:(e+1)*EXPERT_PROJ_B])
                f.write(uw[e*EXPERT_PROJ_W:(e+1)*EXPERT_PROJ_W])
                f.write(us[e*EXPERT_PROJ_S:(e+1)*EXPERT_PROJ_S])
                f.write(ub[e*EXPERT_PROJ_B:(e+1)*EXPERT_PROJ_B])
                f.write(dw[e*EXPERT_PROJ_W:(e+1)*EXPERT_PROJ_W])
                f.write(ds[e*EXPERT_PROJ_S:(e+1)*EXPERT_PROJ_S])
                f.write(db[e*EXPERT_PROJ_B:(e+1)*EXPERT_PROJ_B])
            if (l + 1) % 8 == 0 or l == 0:
                print(f"  layer {l+1}/40 ({time.time()-t0:.1f}s)")
    assert out_path.stat().st_size == expected_sz
    print(f"[experts] Done in {time.time()-t0:.1f}s ({expected_sz/1e9:.3f} GB)")

def pack_engram(st: SafetensorsReader, out_path: Path):
    rows_per_shard = 1250028
    expected_sz = 128 * rows_per_shard * 80
    if out_path.exists() and out_path.stat().st_size == expected_sz:
        print(f"[engram] Already exists ({expected_sz/1e9:.3f} GB), skipping.")
        return
    t0 = time.time()
    print(f"[engram] Packing 128 shards x {rows_per_shard} rows x 80 B ({expected_sz/1e9:.3f} GB) -> {out_path}...")
    c_candidates = [
        os.environ.get("PACK_ENGRAM_BIN", ""),
        str(REPO_ROOT / "build" / "pack_engram_fast"),
        str(REPO_ROOT / "scripts" / "pack_engram_fast"),
        str(REPO_ROOT / "pack_engram_fast"),
    ]
    c_bin = next((p for p in c_candidates if p and os.path.isfile(p) and os.access(p, os.X_OK)), None)
    if c_bin:
        import subprocess
        lines = []
        for sh in range(128):
            pref = f"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.{sh}"
            wp, wds, w0, w1, _, _ = st.index[f"{pref}.weight"]
            sp, sds, s0, s1, _, _ = st.index[f"{pref}.scales"]
            bp, bds, b0, b1, _, _ = st.index[f"{pref}.biases"]
            assert (w1 - w0) == rows_per_shard * 64
            assert (s1 - s0) == rows_per_shard * 8
            assert (b1 - b0) == rows_per_shard * 8
            lines.append(f"{wp}\t{wds + w0}\t{sp}\t{sds + s0}\t{bp}\t{bds + b0}\n")
        subprocess.run([c_bin, str(out_path)], input="".join(lines).encode("utf-8"), check=True)
    else:
        import numpy as np
        with open(out_path, "wb") as f:
            for sh in range(128):
                pref = f"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.{sh}"
                w = np.frombuffer(st.read_bytes(f"{pref}.weight"), dtype=np.uint8).reshape(rows_per_shard, 64)
                s = np.frombuffer(st.read_bytes(f"{pref}.scales"), dtype=np.uint8).reshape(rows_per_shard, 8)
                b = np.frombuffer(st.read_bytes(f"{pref}.biases"), dtype=np.uint8).reshape(rows_per_shard, 8)
                out = np.empty((rows_per_shard, 80), dtype=np.uint8)
                out[:, :64] = w
                out[:, 64:72] = s
                out[:, 72:80] = b
                f.write(out.tobytes())
                if (sh + 1) % 32 == 0 or sh == 0:
                    print(f"  shard {sh+1}/128 ({time.time()-t0:.1f}s)")
    assert out_path.stat().st_size == expected_sz
    print(f"[engram] Done in {time.time()-t0:.1f}s ({expected_sz/1e9:.3f} GB)")

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    st = SafetensorsReader(MODEL_DIR)
    try:
        if mode in ("all", "embed"):
            pack_embed(st, OUT_DIR / "qwen4_embed.bin")
        if mode in ("all", "dense"):
            pack_dense(st, OUT_DIR / "qwen4_dense.bin")
        if mode in ("all", "experts"):
            pack_experts(st, OUT_DIR / "qwen4_experts.bin")
        if mode in ("all", "engram"):
            pack_engram(st, OUT_DIR / "qwen4_engram.bin")
    finally:
        st.close()

if __name__ == "__main__":
    main()
