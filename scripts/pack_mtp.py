#!/usr/bin/env python3
"""
Pack Qwen4-35B-A3B-OBLITERATED-oQ4e-mtp's 76 native MTP (Multi-Token Prediction) tensors
into 2 bare-metal, 128B/4KB-aligned binary files matching qwen4_engine.c's exact formats:

  1. qwen4_mtp_dense.bin   (~53 MB)  - Q4DENSE1 container (all non-expert MTP tensors, full 8-bit/BF16)
  2. qwen4_mtp_experts.bin (432 MB)  - 256 experts x 1,769,472 B (exact 432*4096 B O_DIRECT layout)
"""
import glob, json, os, struct, sys, time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("QWEN4_MODEL_DIR", "./model"))
OUT_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(os.environ.get("QWEN4_PACKED_DIR", str(REPO_ROOT / "packed")))

EXPERT_PROJ_W = 512 * 256 * 4   # 524,288 B
EXPERT_PROJ_S = 512 * 32 * 2    # 32,768 B
EXPERT_PROJ_B = 512 * 32 * 2    # 32,768 B
EXPERT_ONE_PROJ = EXPERT_PROJ_W + EXPERT_PROJ_S + EXPERT_PROJ_B  # 589,824 B
EXPERT_STRIDE = 3 * EXPERT_ONE_PROJ  # 1,769,472 B = 432 * 4096

def align_up(x, a):
    return (x + a - 1) & ~(a - 1)

class SafetensorsReader:
    def __init__(self, model_dir: Path):
        self.files = {}
        self.index = {}
        for p in sorted(glob.glob(str(model_dir / "model-*.safetensors"))):
            f = open(p, "rb")
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            ds = 8 + hlen
            self.files[p] = f
            for name, info in hdr.items():
                if name == "__metadata__":
                    continue
                off0, off1 = info["data_offsets"]
                self.index[name] = (p, ds, off0, off1, info["dtype"], info["shape"])

    def read_bytes(self, name: str) -> bytes:
        p, ds, off0, off1, _, _ = self.index[name]
        f = self.files[p]
        f.seek(ds + off0)
        return f.read(off1 - off0)

    def close(self):
        for f in self.files.values():
            f.close()

def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    st = SafetensorsReader(MODEL_DIR)

    # 1. Pack MTP dense weights into Q4DENSE1 container (excluding switch_mlp & unused indexer)
    names = []
    for name in sorted(st.index.keys()):
        if not name.startswith("mtp."):
            continue
        if ".switch_mlp." in name or ".indexer." in name:
            continue
        names.append(name)

    entries = []
    cur = 0
    for name in names:
        _, _, off0, off1, dtype, shape = st.index[name]
        sz = off1 - off0
        entries.append({"name": name, "dtype": dtype, "shape": shape, "offset": cur, "size": sz})
        cur = align_up(cur + sz, 128)

    hdr_bytes = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    data_base = align_up(16 + len(hdr_bytes), 4096)
    for e in entries:
        e["offset"] += data_base
    hdr_bytes = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    assert 16 + len(hdr_bytes) <= data_base

    dense_out = OUT_DIR / "qwen4_mtp_dense.bin"
    with open(dense_out, "wb") as f:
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
    print(f"[mtp-dense] {len(entries)} tensors -> {dense_out} ({dense_out.stat().st_size/1e6:.2f} MB)")

    # 2. Pack MTP 256 experts into 4KB-aligned expert stride layout
    exp_out = OUT_DIR / "qwen4_mtp_experts.bin"
    pref = "mtp.layers.0.mlp.switch_mlp"
    gw = st.read_bytes(f"{pref}.gate_proj.weight")
    gs = st.read_bytes(f"{pref}.gate_proj.scales")
    gb = st.read_bytes(f"{pref}.gate_proj.biases")
    uw = st.read_bytes(f"{pref}.up_proj.weight")
    us = st.read_bytes(f"{pref}.up_proj.scales")
    ub = st.read_bytes(f"{pref}.up_proj.biases")
    dw = st.read_bytes(f"{pref}.down_proj.weight")
    ds = st.read_bytes(f"{pref}.down_proj.scales")
    db = st.read_bytes(f"{pref}.down_proj.biases")

    with open(exp_out, "wb") as f:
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
    assert exp_out.stat().st_size == 256 * EXPERT_STRIDE
    print(f"[mtp-experts] 256 experts -> {exp_out} ({exp_out.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.2f}s")
    st.close()

if __name__ == "__main__":
    main()
