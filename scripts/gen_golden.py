import json, os, sys
from pathlib import Path
import mlx.core as mx

from omlx.patches.mlx_vlm_qwen4_exp_compat import (
    apply_mlx_vlm_qwen4_exp_compat_patch,
    configure_qwen4_exp_runtime,
)
import mlx_vlm
import mlx_vlm.utils as vlm_utils

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("QWEN4_MODEL_DIR", "./model"))
OUT_PATH = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO_ROOT / "build" / "golden_ref.json"

def load_simple_tiktoken(model_dir: Path):
    import base64
    ranks = {}
    with open(model_dir / "tiktoken.model", "rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            b64, rank = line.split()
            ranks[base64.b64decode(b64)] = int(rank)
    inv = {v: k for k, v in ranks.items()}
    # Greedy byte-pair encoder using tiktoken if installed, else simple fallback
    try:
        import tiktoken
        pat = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
        enc = tiktoken.Encoding(name="qwen4", pat_str=pat, mergeable_ranks=ranks, special_tokens={})
        return enc
    except Exception:
        class _MinTok:
            def encode(self, s, **_kw):
                # Simple BPE merge on UTF-8 bytes
                bs = [bytes([b]) for b in s.encode("utf-8")]
                while len(bs) > 1:
                    best = None
                    best_rank = 10**9
                    for i in range(len(bs) - 1):
                        pair = bs[i] + bs[i + 1]
                        r = ranks.get(pair)
                        if r is not None and r < best_rank:
                            best_rank = r
                            best = i
                    if best is None:
                        break
                    bs = bs[:best] + [bs[best] + bs[best + 1]] + bs[best + 2:]
                return [ranks[x] for x in bs]
            def decode(self, ids):
                return b"".join(inv.get(i, b"") for i in ids).decode("utf-8", errors="replace")
        return _MinTok()

def main():
    print("Loading model via patched mlx_vlm (PLE mmap mode)...")
    apply_mlx_vlm_qwen4_exp_compat_patch()
    configure_qwen4_exp_runtime(MODEL_DIR)
    vlm_utils.MODEL_REMAPPING["qwen4_moe"] = "qwen4_exp"
    model = vlm_utils.load_model(MODEL_DIR)
    tokenizer = load_simple_tiktoken(MODEL_DIR)

    lm = model.language_model
    inner = lm.model

    prompts = [
        "The capital of France is",
        "Merhaba, nasılsın?",
    ]
    results = {}

    for p in prompts:
        ids = tokenizer.encode(p)
        print(f"\nPrompt: {p!r} -> ids={ids}")

        # Trace first prompt layer-by-layer on greedy decode
        x_in = mx.array([ids], dtype=mx.int32)
        cache = lm.make_cache()

        # Run prefill
        res = lm(x_in, cache=cache)
        logits = res.logits if hasattr(res, "logits") else (res[0] if isinstance(res, tuple) else res)
        mx.eval(logits)
        last_logits = logits[0, -1].astype(mx.float32)
        top5_idx = mx.argsort(-last_logits)[:5].tolist()
        top5_val = [float(last_logits[i].item()) for i in top5_idx]
        print("  Prefill top5:", [(i, round(v, 4), tokenizer.decode([i])) for i, v in zip(top5_idx, top5_val)])

        gen_ids = [int(top5_idx[0])]
        for step in range(11):
            nxt = mx.array([[gen_ids[-1]]], dtype=mx.int32)
            res = lm(nxt, cache=cache)
            out = res.logits if hasattr(res, "logits") else (res[0] if isinstance(res, tuple) else res)
            mx.eval(out)
            tok = int(mx.argmax(out[0, -1]).item())
            gen_ids.append(tok)

        gen_text = tokenizer.decode(gen_ids)
        print(f"  Greedy 12 tokens: {gen_ids}")
        print(f"  Decoded: {gen_text!r}")

        results[p] = {
            "prompt_ids": ids,
            "prefill_top5_ids": top5_idx,
            "prefill_top5_logits": top5_val,
            "greedy_ids": gen_ids,
            "greedy_text": gen_text,
        }

    # Also dump layer-by-layer hidden state checkpoints for single token id=ids[0] of prompt 0
    ids0 = results[prompts[0]]["prompt_ids"]
    print(f"\nTracing single-step layers for prompt0={ids0}...")
    # Manual hook on layers 0, 1, 2, 3, 39
    traced = {}
    orig_calls = {}
    for li in [0, 1, 2, 3, 39]:
        layer = inner.layers[li]
        orig_cls_call = layer.__call__
        def make_hook(idx, fn):
            def hooked(*args, **kwargs):
                out = fn(*args, **kwargs)
                mx.eval(out)
                arr = out[0, -1, :16].astype(mx.float32).tolist()
                traced[f"layer_{idx}_last_tok_first16"] = arr
                return out
            return hooked
        # Capture via running inner manually if hook on instance doesn't fire
    # Actually run step-by-step directly through inner.layers!
    cache2 = lm.make_cache()
    h = inner.embed_tokens(mx.array([ids0], dtype=mx.int32))
    mx.eval(h)
    traced["embed_tok0_first8"] = h[0, 0, :8].astype(mx.float32).tolist()
    traced["embed_last_first8"] = h[0, -1, :8].astype(mx.float32).tolist()
    # Tile 4x
    h = mx.tile(h, (1, 1, 4))
    mask_fa = None
    mask_la = None
    input_ids_arr = mx.array([ids0], dtype=mx.int32)
    for li, layer in enumerate(inner.layers):
        c = cache2[li]
        # Try calling layer directly with minimal args matching language.py
        try:
            if getattr(layer, "ple", None) is not None:
                h = layer(h, mask=None, cache=c, input_ids=input_ids_arr)
            else:
                h = layer(h, mask=None, cache=c)
        except Exception as e:
            traced[f"trace_err_layer_{li}"] = str(e)
            break
        if li in (0, 1, 2, 3, 39):
            mx.eval(h)
            traced[f"layer_{li}_last_s0_first8"] = h[0, -1, :8].astype(mx.float32).tolist()
            traced[f"layer_{li}_last_s1_first8"] = h[0, -1, 2048:2056].astype(mx.float32).tolist()
    if "trace_err_layer_0" not in traced and f"layer_39_last_s0_first8" in traced:
        xf = inner.hyper_connection_mixer(h)
        mx.eval(xf)
        traced["x_final_last_first8"] = xf[0, -1, :8].astype(mx.float32).tolist()

    results["trace"] = traced
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved golden reference to {OUT_PATH}")
    if hasattr(model, "close"):
        model.close()

if __name__ == "__main__":
    main()
