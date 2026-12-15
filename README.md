# hexagon-qwen4

A bare-metal C and Qualcomm Hexagon v79 NPU inference engine with a standalone Android app (**Hexa**) for running **Qwen4-35B-A3B** (35B MoE + 20B Engram = 55B total parameters, 33.8 GB packed weights) offline on a 12 GB **Snapdragon 8 Elite (SM8750)** smartphone and Apple Silicon Macs.

No Qualcomm Hexagon SDK, no `llama.cpp`, no Gradle, and no root are required. The `697 KB` Android APK embeds both the ARM64 JNI engine (`libhexa_engine.so`) and the custom LLVM-compiled Hexagon v79 HVX-128B DSP skeleton (`libqwen4_skel.so`), opening a live Unsigned PD FastRPC session directly from app process space. Starting in `v1.1`, an optional `22.8 MiB` zero-LoRA recurrent-depth sidecar (`qwen4_loop.bin`) expands the model from 40 to up to **72 effective layers** in **1.00x KV RAM** (`0` extra KV bytes at 128K) with instant mid-chat `Off | Auto | 3x` switching.

> Turkish technical log and benchmark history: [docs/README.md](docs/README.md)

| **58.56 tok/s** | **9.22-11.60 tok/s** | **40 -> 72 Layers** | **128K Context** | **697 KB APK** |
| :---: | :---: | :---: | :---: | :---: |
| 2K Dual-Chip Prefill | Stock & Adaptive Loop MTP | `22.8 MiB` Sidecar, `1.00x` KV | `841 MiB` KV + `.kvswap` | Zero SDK, Zero Gradle |

---

## Architecture Overview

A 33.8 GB sparse MoE + Engram model cannot live entirely in 12 GB mobile RAM. `hexagon-qwen4` splits both compute and memory across every hardware unit on Snapdragon 8 Elite concurrently:

![hexagon-qwen4 Dual-Chip Snapdragon 8 Elite Architecture](docs/assets/arch-overview.png)

---

## Measured Benchmarks

Measured on **Honor Magic7 Pro** (Snapdragon 8 Elite SM8750, 12 GB LPDDR5X, UFS 4.0) and **MacBook Pro M5** (32 GB, CPU-only without Metal/GPU).

![Snapdragon 8 Elite Optimization Progression](docs/assets/benchmarks.png)

### Hardware Comparison

| Workload | Honor Magic7 Pro (NPU + CPU) | Honor Magic7 Pro (CPU only) | MacBook Pro M5 (CPU only) |
|---|---:|---:|---:|
| Model Load | 1.8-2.8 s | 0.02 s | 0.01 s |
| 2K Prefill (`2,048` tok) | **58.56 tok/s** (`34.97 s`) | 14.63 tok/s | 100+ tok/s |
| 4K Needle Retrieval (`4,096` tok) | **54.56 tok/s** (100% recall) | - | **99.2-116.2 tok/s** (100% recall) |
| 16K Needle Retrieval (`16,384` tok) | **37.25 tok/s** (100% recall, throttled) | - | **113.4 tok/s** (8K, 100% recall) |
| Chat Decode (140 tok, dynamic MTP) | **11.60 tok/s** cool / **10.06 tok/s** throttled | 4.16-6.21 tok/s | **15.89-18.36 tok/s** |
| Vision Encoder (`256x448`, 112 tok) | **1.07 s** warm / 1.20 s cold | 1.07 s | **0.54 s** |
| 64K / 128K KV Cache Footprint | **420.6 MiB** / **841.3 MiB** | 420.6 / 841.3 MiB | 420.6 / 841.3 MiB |

*Notes on thermal states: 2K and 4K NPU benchmarks ran with Prime cores at `1.96 GHz`. The 16K soak ran under sustained passive chassis throttling (`1.02 GHz` Prime / `1.36 GHz` Performance), where sparse attention held completely flat across chunks 6K through 16K (`11.69-12.43 s` per 2K chunk) and Hexagon v79 offloaded `1.94M` routed expert-tokens with `0.19-0.25 s` sync wait. An extended 28.6K `.kvswap` soak evicted `8,790` cold pages (`171.7 MiB`) onto `f2fs` while holding `1,014-1,283 MB` free RAM and left zero orphan files even across an abrupt connection drop.*

### Snapdragon 8 Elite Optimization Progression

| Stage | Key Changes | 2K Prefill | 4K Needle | Chat Decode |
|---|---|---:|---:|---:|
| CPU Baseline | 8-core Oryon `i8mm` + `bf16`, UFS `O_DIRECT` | 14.63 tok/s | - | 4.16 tok/s |
| NPU + Vision | Hexagon v79 backend, 3.78x faster ViT (`4.04 -> 1.07 s`), 4K MTP ring, QSA sink pinning | 28.20 tok/s | 22.86 tok/s | 6.95-9.40 tok/s |
| Tier-2 Cache + Split LM Head | Elastic Host-RAM Tier-2, 2-Hit W-TinyLFU, 50/50 Row-Split `lm_head`, shared 65K shortlist | 28.20 tok/s | 22.86 tok/s | 10.32 tok/s |
| Speculative Prefetch + NPU MTP | Contiguous `shared_expert` on NPU, NPU MTP drafter, speculative UFS prefetch, Lazy-Replay DeltaNet | 28.20 tok/s | 22.86 tok/s | **11.60 tok/s** |
| Dual-Chip Prefill + 128K KV | Zero-spill large-batch HVX GEMM, `20 KiB` Asymmetric `g64` KV pages, flat INT8 QSA, split checkpoints | 44.83 tok/s | 34.47 tok/s | 10.56 tok/s |
| Macro-MoE + WY DeltaNet | 4-query union-block `i8mm` sparse FlashAttention, VTCM Macro-MoE, Chunkwise WY DeltaNet (`C=64`) | 50.04 tok/s | 48.57 tok/s | 9.51 tok/s |
| Fused mHC + Adaptive Split | Layer-once quantized reuse, ping-pong Macro-MoE, 32-ch 2D-`l2fetch` fused mHC, auto-adaptive Dual-Chip split | **58.56 tok/s** | **54.56 tok/s** | **10.06 tok/s** |
| **v1.1 Adaptive Loop + Unified MoE** | `22.8 MiB Q4LP` sidecar (`40->72` layers, `1.00x` KV), unified `B=1..4` NPU MoE, `seen_in_step`, Loop-Aware MTP | **58.56 tok/s** | **54.56 tok/s** | **9.48-10.00 stock / 7.98-9.22 Auto** |
| **v1.3 Pure-HVX + Leviathan + Prewarm** | 32-row HVX reductions, `Q4_OP_SH_EXP` overlap (`sh_exp=0.0 ms`), dual-chip row-split + shortlist, Leviathan `temp>0` MTP, UFS prewarm, OpenAI API, Dual-BF16 tables | **58.56 tok/s** | **54.56 tok/s** | **10.97 tok/s** CLI / **11.28-12.61 tok/s** (`temp=0.6`) |

### Adaptive Recurrent Depth (`v1.1`, 40 -> 72 Effective Layers in 1.00x KV RAM)

Measured on **Honor Magic7 Pro** (`--dense qwen4_dense_q4.bin --npu --threads 8 --cache-mb 2048 --mtp 2 --spec-p 2 --chat --gen 100`, greedy, 4 s cool-down between runs, zero base-weight edits):

| Prompt / Mode | Avg Passes (`T_avg`) | Effective Layers | Decode Speed | MTP Accept | Expert Cache Hit | Notes |
|---|---:|---:|---:|---:|---:|---|
| Prose / Stock (`Off`) | `1.00x` | 40 | **9.48 tok/s** | 67.2% | 78.5% | `sh_exp = 0.0 ms`, unified `B=1..4` NPU MoE |
| Prose / Adaptive (`Auto`, Strict MTP) | `1.64x` | ~50 | **9.22 tok/s** | 71.2% | 84.8% | Only `-2.7%` vs Stock, `sidecar = 1.04 ms/tok` |
| Prose / Full (`3x`, Strict MTP) | `3.00x` | **72** | **7.01 tok/s** | 77.6% | 85.3% | `+7.5%` over stock MTP (`6.52 tok/s`), `verify -13.1%` |
| C11 Code / Stock (`Off`) | `1.00x` | 40 | **10.00 tok/s** | 75.8% | 70.2% | `100 ms/tok`, `moe_iow = 39.7 ms/tok` |
| C11 Code / Adaptive (`Auto`) | `1.84x` / `1.98x` | ~53-56 | **7.98 / 7.91 tok/s** | **87.5%** *(Strict)* | 73.4% | `+17.5%` over initial batched loop (`6.79 tok/s`) |
| C11 Code / Full (`3x`) | `3.00x` | **72** | **6.42 tok/s** | **91.5%** *(Strict)* | 77.8% | `+9.2%` over initial `3x` (`5.88 tok/s`), `-17.9%` UFS misses |

*Strict Loop-Aware MTP (`margin=0.80, k2=3.0/1.6`) activates automatically whenever `loop_mode != off` and verified **100% token-for-token identical** to `--mtp 0` on macOS (`--loop-mode auto`, 32 tokens).*

---

## Key Engineering Details

### Zero-SDK Hexagon v79 DSP Backend
The DSP library (`src/qwen4_skel.c`, `145 KB`) compiles directly with upstream LLVM (`--target=hexagon-unknown-none-elf -mcpu=hexagonv79 -mhvx -mhvx-length=128b -mhvx-ieee-fp`) and a custom QuRT linker script (`src/hexagon_skel.lds`). At startup, the host opens `libcdsprpc.so` via `dlopen`, votes Turbo+ clocks (`2,112 MHz` HVX, `37.1 GB/s` cold DDR), acquires `8.0 MB` VTCM, and launches a persistent 6-thread HVX pool over `dspqueue`. Every hot kernel is verified with `llvm-objdump` to have **zero HVX register spills**.

### Auto-Adaptive Dual-Chip Prefill
Rather than treating the NPU as a synchronous accelerator while 8 Oryon cores sit idle, prefill runs both chips in parallel across mHC collapse, DeltaNet projections, Full Attention projections, the shared expert, and routed MoE:
- **Fused mHC Collapse:** Computes `down -> SiLU -> up -> sigmoid collapse` inside VTCM in 32-channel tiles with hardware 2D strided `l2fetch`, eliminating `4x` of DRAM intermediate traffic.
- **Ping-Pong Macro-MoE:** Quantizes each layer's activations once into a shared DMA-BUF table so the NPU takes only `128 B` token index lists per expert batch, overlapping slab scatter and cold UFS reads behind Hexagon execution while CPU and NPU steal work from opposite ends of sorted queues.
- **Anti-Windup Adaptive Balance:** Tracks per-operator CPU, DSP, and sync-wait timings and shifts token shares automatically across cold (`4.32 GHz`) and thermally capped (`1.02-1.96 GHz`) CPU clocks, reducing dense sync wait to `0.19-0.34 s` per 2K chunk.

### 128K Context on 12 GB RAM

![128K Context and 33.8 GB Weights in 12 GB RAM](docs/assets/memory-kv-soak.png)

- **Asymmetric `g64` Paged KV:** Packs 32 tokens per `20 KiB` page using symmetric INT8 for rotary keys (`K_rot64`) and zero-shuffle half-split affine INT4 (`g64`) for `K_nope192` and `V256` (`Q*K` cosine `0.999509`, attention output cosine `0.996684`), cutting KV footprint `4.1x` vs INT8 (`420.6 MiB` at 64K, `841.3 MiB` at 128K).
- **Sparse QSA + Union-Block FlashAttention:** Uses flat contiguous INT8 block keys (`132 B/block`) to select top-512 blocks while always pinning the initial sink block and last 64 local tokens. Prefill groups 4 queries into union blocks and computes 2-head x 2-key ARMv8.4 `vmmlaq_s32` dot products with vectorized NEON `exp`.
- **Chunkwise WY DeltaNet (`C=64`):** Uses overflow-safe cumulative log-decay (`G[t] <= 0`) algebraic WY chunking with 4x4 NEON GEMM and register-resident forward substitution (`max_Y_err = 3.2e-7`, `max_S_err = 1.4e-6`), keeping FP16 state accurate across 16K+ tokens.
- **Crash-Safe `.kvswap`:** When Tier-2 RAM is exhausted under OS memory pressure, cold KV pages spill transparently to an immediately `unlink()`-ed temporary file on `f2fs` and read back lock-free via `pread()`, leaving zero orphan files even after an unexpected process kill.

### Lossless Speculative Decoding & Split Output Head
The native 4-bit Qwen4 MTP drafter (`29.7 MB` dense on NPU, 256/256 RAM-pinned experts, dedicated `4.1 MiB` lossless INT8 4K ring KV) shares a load-time permuted 65,536-token shortlist inside the main output head with zero extra `rpcmem`. Dynamic `K=0/1/2` gating skips multi-token verification when draft confidence is low, while full-vocabulary verification splits the `248,320` output rows 50/50 between Hexagon `Q4_OP_Q6_TOP48` (`<= 1.15 KB` DMA) and 8-core Oryon NEON split-plane `Q6S` (verified bit-exact, `48/48` IDs, `max_abs_err = 0.0`).

### Adaptive Recurrent Depth in 1.00x KV RAM (`src/qwen4_loop.h`)
Repeating the 16-layer core (`L12..L27`) up to `3x` normally inflates a 128K KV cache by `1.8x` and multiplies UFS expert I/O. `hexagon-qwen4 v1.1` avoids both penalties:
- **Zero-LoRA `22.8 MiB` `Q4LP` Sidecar:** Packs only the workspace entry and 4 core mixers (BF16 row-major projections, pre-folded single-`tanh` FP32 gates, and zero-centered RMSNorm weights) with fail-closed rejection of non-zero LoRA tensors, requiring zero edits to the 33.8 GB base weights and enabling instant mid-chat `Off | Auto | 3x` switching.
- **`commit_p1` 40-Slot Anchor KV (`0` Extra KV RAM):** Commits Pass 0 (`T=1`) DeltaNet and QSA KV states as the canonical 40-layer anchor (`100%` compatible with `Q4ST` v4 checkpoints) and runs extra passes (`p=1..2`) against a `5.2 KiB` stack snapshot and single-read L1 DeltaNet replay (`deltanet_loop_p1_batch_worker`), adding zero bytes to the 128K KV budget.
- **`Prompt-Split` Prefill & Unified `B=1..4` NPU MoE:** Prefill runs stock 40-layer Dual-Chip speed (`0%` prefill loss), while decode unifies `B=1` (`K=0` and `n_act=1` extra loop passes) with `B=2..4` into `Q4_OP_MOE_Q4_BATCH` (`sh_exp = 0.0 ms`), hides `B=1` `x_proxy` prefetch inside the NPU `attn_hc` shadow, and uses a `1.28 KB` `seen_in_step` bitmap so extra passes never inflate W-TinyLFU frequencies or evict prelude/coda experts.
- **Loop-Aware MTP (`Strict 0.80 / 3.0 / 1.6`):** Rejected drafts cost `2-3x` more inside recurrent loops. Automatically tightening the `K=0/1/2` margin gates when `loop_mode != off` prevents wrong-draft loop escalation, lifting code MTP acceptance from `71.0%` to `87.5%-91.5%`, cutting `3x` UFS misses by `17.9%`, and pushing full `3x` prose decode past `7.0 tok/s`.

### Offline Vision, Embedded Server & Reference Android App
- **On-Demand Multi-Image Vision (`src/qwen4_vision.h`):** Memory-maps the 27-layer Q8 `g64` Qwen4-VL ViT (`481 MB`) once per turn for up to 4 images (`images: [{w, h, b64}, ...]`) with exact cumulative 3D MRoPE + MTP seeding, then unmaps immediately (`0 MB` idle RAM, `0.9933` cosine vs MLX BF16 reference).
- **Embedded HTTP/1.1 + SSE Server (`src/qwen4_serve.h`):** Runs both as a CLI server (`--serve 8765`) and in-process over JNI (`127.0.0.1:8765`, `16 MB` request cap). Provides 128K context, split `Q4ST` v4 checkpoints (`.q4st` + append-only `.kvlog`), live `POST /v1/loop` + per-request `loop_ephemeral` overrides with `loop_t_avg` SSE telemetry, SELinux-safe atomic turn rewind (`POST /v1/state/rewind`, `~35 ms` on `f2fs`), `history_delta` KV injection, Qwen4 reasoning-effort control, native XML `<tool_call>` streaming, isolated `/v1/title` generation, and race-free state deletion (`POST /v1/state/delete`).
- **Standalone Reference Android App (`android/`):** Pure-Java, zero-Gradle `697 KB` offline client (`org.hexagonqwen4.hexa`) bundling `libhexa_engine.so` and `assets/libqwen4_skel.so`. Supports multi-session chat with instant checkpoint switching, streaming `<think>` blocks, on-device image and document (`.txt`, `.md`, `.pdf`) input, live `4-bit`/`8-bit` dense, MTP, and persistent `Loop: Off | Auto | 3x` controls with per-message depth telemetry (`· 1.7x`), a Markdown `system.md` / `skills/*.md` workspace, and optional local Web, Files, and Shizuku v13 shell tool calling with 1-tap approval for write/shell actions.

---

## Build & Run

![Zero-SDK LLVM Pipeline and 697 KB Standalone APK](docs/assets/zero-sdk-apk.png)

### Prerequisites

- **Hexagon DSP skeleton:** Upstream LLVM/Clang + `ld.lld` with Hexagon target support.
- **Android CLI & APK:** Android NDK r27 (`aarch64-linux-android35-clang`), Android SDK Build-Tools 36 (`aapt2`, `d8`, `zipalign`, `apksigner`), OpenJDK 21.
- **macOS CLI:** Apple Clang (Xcode Command Line Tools).

### 1. Build the Hexagon v79 DSP Skeleton

```bash
mkdir -p build
clang --target=hexagon-unknown-none-elf -mcpu=hexagonv79 -mhvx -mhvx-length=128b -mhvx-ieee-fp \
  -O3 -fPIC -ffreestanding -fno-builtin -Wall -Wextra \
  -c src/qwen4_skel.c -o build/qwen4_skel.o

ld.lld -shared -T src/hexagon_skel.lds -soname libqwen4_skel.so \
  -o build/libqwen4_skel.so build/qwen4_skel.o
```

### 2. Build the Android APK

```bash
cd android && zsh build_apk.sh
# Produces android/build/Hexa.apk (~697 KB, embedding libhexa_engine.so and libqwen4_skel.so)
adb install -r android/build/Hexa.apk
```

Override `ANDROID_HOME`, `ANDROID_NDK_HOME`, or `JAVA_HOME` if your toolchains live in non-default paths. A local debug keystore is generated automatically on first build.

### 3. Build CLI Binaries

```bash
# Android ARM64 (Snapdragon 8 Elite / ARMv8.4+ i8mm + bf16)
aarch64-linux-android35-clang -O3 -march=armv8.4-a+fp16+i8mm+dotprod+bf16 \
  -Wall -Wextra src/qwen4_engine.c -lm -ldl -o build/qwen4_android

# macOS Apple Silicon
clang -O3 -mcpu=apple-m4 -Wall -Wextra src/qwen4_engine.c -lm -lpthread -o build/qwen4_mac
```

### 4. Pack Model Weights

Convert a local Qwen4-35B-A3B safetensors directory into 128B/4KB-aligned runtime binaries:

```bash
export QWEN4_MODEL_DIR=/path/to/Qwen4-35B-A3B-oQ4e-mtp
export QWEN4_PACKED_DIR=./packed

python3 scripts/pack_tok.py
python3 scripts/pack_qwen4.py
python3 scripts/pack_mtp.py
python3 scripts/pack_vision.py
python3 scripts/pack_mtp_draft_head.py

clang -O3 src/requant_dense_q4.c -lm -o build/requant_dense_q4
./build/requant_dense_q4 packed/qwen4_dense.bin packed/qwen4_dense_q4.bin
./build/requant_dense_q4 packed/qwen4_mtp_dense.bin packed/qwen4_mtp_dense_q4.bin
```

Copy `packed/` to `/data/local/tmp/qwen4/` on your Android device.

#### Optional: Pack the Adaptive Recurrent-Depth Sidecar (`qwen4_loop.bin`, 22.8 MiB)

`scripts/pack_loop_sidecar.py` uses only standard Python and `numpy` (no `torch`, `mlx`, or `safetensors` package required). Download just the two sidecar files (`loop_adapter_mlx.safetensors` and `loop_adapter_mlx.json`, ~45 MB) from a compatible zero-LoRA recurrent-depth export:

- **Recommended (`commit_p1` + calibrated `Auto` thresholds):** `rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX` (Apache-2.0)
- **Experimental (`default_t3`, 72-slot trained):** `sliderforthewin/Looped-Qwen4-35B-A3B` (MIT)

```bash
python3 scripts/pack_loop_sidecar.py /path/to/sidecar_dir packed/qwen4_loop.bin
adb push packed/qwen4_loop.bin /data/local/tmp/qwen4/qwen4_loop.bin
```

Once `qwen4_loop.bin` is present in `/data/local/tmp/qwen4/`, the Hexa app automatically reveals the `Loop: Off | Auto | 3x` selector in Settings, and the CLI accepts `--loop /data/local/tmp/qwen4/qwen4_loop.bin --loop-mode auto` (or `t3`).

### 5. Run CLI Benchmarks on Device

> Do not set `LD_LIBRARY_PATH=/vendor/lib64` on Android 15/16, as it breaks system bionic linkage. Set `ADSP_LIBRARY_PATH` only.

```bash
adb push build/libqwen4_skel.so build/qwen4_android /data/local/tmp/
adb shell '
  ADSP_LIBRARY_PATH="/data/local/tmp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp" \
  /data/local/tmp/qwen4_android --dir /data/local/tmp/qwen4 \
    --dense qwen4_dense_q4.bin --npu --threads 8 --cache-mb 2048 \
    --mtp 2 --spec-p 2 --chat --gen 120 \
    --prompt "Explain how Hexagon HVX executes 4-bit groupwise matrix multiplication."
'
```

---

## Repository Layout

| Path | Description |
|---|---|
| `src/qwen4_engine.c` | Core runtime, FastRPC/rpcmem/dspqueue bridge, Asymmetric `g64` KV + `.kvswap`, W-TinyLFU expert cache, Row-Split `lm_head`, CLI |
| `src/qwen4_skel.c`, `src/q4_npu_cmd.h`, `src/hexagon_skel.lds` | Zero-SDK Hexagon v73/v75/v79 HVX-128B kernels (auto 4/6 HVX threads), 128-byte command protocol, QuRT ELF linker script |
| `src/qwen4_batch.h` | Auto-adaptive Dual-Chip prefill, union-block `i8mm` FlashAttention, Chunkwise WY DeltaNet, ping-pong Macro-MoE, speculative UFS prefetch |
| `src/qwen4_mtp.h` | Native 4-bit MTP drafter, 4K INT8 ring KV, dynamic `K=0/1/2` + Loop-Aware MTP gate, shared 65K shortlist verification |
| `src/qwen4_loop.h` | `22.8 MiB Q4LP` zero-LoRA recurrent-depth sidecar loader, `commit_p1` workspace entry, 4 core mixers, syndrome early-exit (`Auto`/`T2`/`T3`) |
| `src/qwen4_vision.h` | On-demand Q8 `g64` 27-layer Qwen4-VL ViT encoder |
| `src/qwen4_serve.h`, `src/qwen4_openai.h` | Embedded HTTP/1.1 + SSE server, JNI bridge, standard OpenAI `/v1/models` + `/v1/chat/completions` (`stream`, `tools[]` -> `tool_calls`, `reasoning_content`, auto KV prefix reuse), atomic split checkpoints, `/v1/loop` + `loop_ephemeral`, `history_delta` KV handoff |
| `src/qwen4_tok.h`, `src/requant_dense_q4.c` | Zero-dependency BPE tokenizer and 4-bit `g64` dense weight requantizer |
| `src/hello_*.c`, `src/npu_*.c`, `src/probe_cdsp.c`, `src/test_*.c`, `src/ufs_bench.c` | Standalone FastRPC, HVX Turbo+, VTCM, and UFS `O_DIRECT` hardware probes and microbenchmarks |
| `android/` | Standalone pure-Java offline reference Android app (`build_apk.sh`, embedded JNI + Hexagon v79 engine, Loop selector + depth badge, vision, multi-session checkpoints, local tool calling, Markdown workspace) |
| `scripts/` | Weight packing (`pack_*.py`, optional zero-numpy `pack_engram_fast.c` and `pack_vision_fast.c`, zero-dependency `pack_loop_sidecar.py`), lossless BF16 table downloaders (`download_embed_bf16.py`, `download_engram_bf16.py`), golden reference generator (`gen_golden.py`), optional headless ADB server script (`hexa-server.sh`) |
| `docs/` | Model architecture specification ([docs/qwen4-spec.md](docs/qwen4-spec.md)) and detailed Turkish engineering log ([docs/README.md](docs/README.md)) |

---

## Community Ports & Acknowledgments

- **[zenodante/hexagon-qwen4-v75](https://github.com/zenodante/hexagon-qwen4-v75)** by **@mingyeye** (MIT): Hexagon v75 (`4xHVX`) and Linux aarch64 port for the Arduino VENTUNO Q (QCS8275). The following upstream `v1.2` and `v1.3` improvements were ported from or inspired by this work:
  - `v1.2`: 4-thread HVX `y_acc` stack overflow fix (`Q4_MOE_DOWN_MAX_ROWS`, auto `N_HVX_THREADS` for v73/v75 vs v79, 32 KiB worker stacks), Linux FastRPC decoupling (`Q4_HAS_HEXAGON_NPU`, `-DQ4_LINUX_NPU`, `libcdsprpc.so.1`, `--skel-dir`, elastic 6 GiB Tier-2 via `--t2-mb`), ARMv8.2-A `dotprod` (`vdotq_s32`) fallback, zero-numpy C weight packers (`scripts/pack_engram_fast.c`, `scripts/pack_vision_fast.c`), and opt-in `--top-k` / `--eq4` / `--split-io` flags.
  - `v1.3`: Lossless Leviathan speculative rejection sampling for MTP (`temp > 0`), standard OpenAI `/v1/chat/completions` + `tools[]` -> `tool_calls` API (`--auto-think-tools`), zero-copy `spec_hit` -> Tier-2 swap with cancellable prefetch and Tier-1 admission hysteresis, per-model hot-expert Tier-1 pre-warming (`--prewarm` / `--save-hot`), deterministic rank-indexed MoE reduction, optional lossless Dual-BF16 Embed (`1.02 GB`) and Engram (`40.96 GB`) auto-detection, and pure-HVX/Oryon decode optimizations (32-row HVX reductions, `Q4_OP_SH_EXP` overlap, dual-chip row-split projections, dual-chip MTP shortlist split, parallel QSA block scoring).

---

## License

[MIT](LICENSE)
