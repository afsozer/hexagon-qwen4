#!/usr/bin/env python3
"""Pack tiktoken.model + Qwen4 special tokens into a compact binary for zero-dep C."""
import base64, json, os, struct, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("QWEN4_MODEL_DIR", "./model"))
OUT_PATH = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(os.environ.get("QWEN4_PACKED_DIR", str(REPO_ROOT / "packed"))) / "qwen4_tok.bin"

def main():
    toks = {}
    with open(MODEL_DIR / "tiktoken.model", "rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            b64, rank = line.split()
            toks[int(rank)] = base64.b64decode(b64)

    # Also read special tokens from tokenizer_config.json
    tc = json.load(open(MODEL_DIR / "tokenizer_config.json"))
    specials = {}
    for k, v in tc.get("added_tokens_decoder", {}).items():
        tid = int(k)
        content = v["content"].encode("utf-8")
        toks[tid] = content
        specials[v["content"]] = tid

    max_id = max(toks.keys()) + 1
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "wb") as f:
        f.write(b"Q4TOK001")
        f.write(struct.pack("<II", max_id, len(toks)))
        for tid in sorted(toks.keys()):
            b = toks[tid]
            f.write(struct.pack("<IH", tid, len(b)))
            f.write(b)
    print(f"Packed {len(toks)} tokens (max_id={max_id}) -> {OUT_PATH} ({OUT_PATH.stat().st_size/1e6:.2f} MB)")
    for k in ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"]:
        if k in specials:
            print(f"  special {k} = {specials[k]}")

if __name__ == "__main__":
    main()
