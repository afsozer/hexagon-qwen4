#ifndef HEXWHISPER_API_H
#define HEXWHISPER_API_H

/*
 * hexwhisper_api.h — Clean standalone C API for Whisper-Large-v3-Turbo (`Q4DENSE1`)
 * on Snapdragon 8 Elite Hexagon v79 HMX FP16 (`libqwen4_skel.so`, full 8 MiB VTCM,
 * 8 ms non-stalling acquire) + 6-core Oryon ARMv8.4 FP16/BF16/SDOT fallback.
 *
 * Thread-safety & lifecycle guarantees:
 *   - UTF-8: `out_text` is strictly validated & sanitized UTF-8 (incomplete trailing BPE bytes
 *     dropped, interior invalid bytes replaced with U+FFFD). `hexwhisper_format_json` additionally
 *     encodes U+10000..U+10FFFF as ASCII `\uD8xx\uDCxx` surrogate escapes (100% CheckJNI NewStringUTF safe).
 *   - Abort: Both caller-owned per-request `abort_flag` AND race-free `request_id` cancellation
 *     (`hexwhisper_transcribe_id` + `hexwhisper_abort_id` with an 8-slot cancelled-ID ring) are supported,
 *     so cancelling BEFORE `transcribe` enters C is never lost and never poisons the next dictation.
 *   - Trim (`onTrimMemory`): `hexwhisper_trim(s)` uses `pthread_mutex_trylock` — if idle, releases
 *     CDSP/VTCM/ION and `MADV_DONTNEED`s pages immediately; if busy decoding, sets an atomic `trim_pending`
 *     flag and returns in <1 us without blocking the Android UI main thread (worker trims on exit).
 *   - LM-head precision: Default (`int8_lmhead = 0`) uses exact BF16 `dec.embed` (`vbfdotq_f32` on Oryon,
 *     0 quantization drift vs golden BF16 reference); `int8_lmhead = 1` enables opt-in INT8 SDOT cache.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HEXWHISPER_API_VERSION 1

/* Return / status codes */
#define HEXWHISPER_OK              0
#define HEXWHISPER_ERR_BAD_ARG    -1
#define HEXWHISPER_ERR_MMAP       -2
#define HEXWHISPER_ERR_FORMAT     -3
#define HEXWHISPER_ERR_OOM        -4
#define HEXWHISPER_ERR_TENSOR     -5
#define HEXWHISPER_ERR_DECODE     -6
#define HEXWHISPER_ERR_ABORTED   -10

typedef struct hexwhisper_session hexwhisper_session_t;

typedef struct {
    const char *model_path;  /* Required: path to Q4DENSE1 .bin (e.g. whisper_v3_turbo_q4.bin) */
    const char *skel_dir;    /* Directory containing libqwen4_skel.so (sets ADSP_LIBRARY_PATH, never LD_LIBRARY_PATH) */
    int         n_threads;   /* 0 = auto (6 fastest Oryon cores) */
    int         use_npu;     /* 1 = Hexagon v79 HMX FP16 (8 MiB VTCM, 8ms fast acquire) + Oryon fallback; 0 = CPU only */
    int         stage_ion;   /* 1 = pre-stage 341 MiB encoder+ckv Q4 weights in persistent ION; 0 = 16 MiB staging chunk */
    int         int8_lmhead; /* 0 = default exact BF16 lm_head (vbfdotq_f32); 1 = opt-in INT8 SDOT lm_head cache */
} hexwhisper_config_t;

typedef struct {
    int    rc;                 /* 0 = HEXWHISPER_OK, -10 = HEXWHISPER_ERR_ABORTED, <0 = error */
    int    hmx_hits;           /* Number of linear GEMMs accelerated on Hexagon v79 HMX */
    int    n_segments;         /* Number of <=29s segments decoded (1 for normal clips, 2..4 for 30..120s) */
    int    enc_T;              /* Total encoder frames processed across segments */
    int    n_gen;              /* Total generated text tokens */
    int    retried_no_prompt;  /* 1 if againWhy guard triggered a prompt-free decoder retry */
    float  no_speech_prob;     /* SOT P(<|nospeech|>) of first segment */
    float  avg_logprob;        /* Mean token log-probability */
    double total_ms;           /* End-to-end wall latency in ms */
    double mel_conv_ms;        /* Mel + Conv1/Conv2 latency in ms */
    double enc_hmx_ms;         /* Encoder + Cross-KV linear GEMM latency in ms */
    double enc_attn_ms;        /* Encoder 20-head self-attention latency in ms */
    double enc_other_ms;       /* Encoder LayerNorm/bias/residual latency in ms */
    double dec_ms;             /* 4-layer decoder latency in ms */
} hexwhisper_stats_t;

/* Populate cfg with recommended Honor Magic7 Pro IME defaults (n_threads=6, use_npu=1, stage_ion=0, int8_lmhead=0). */
void hexwhisper_default_config(hexwhisper_config_t *cfg);

/* Open a warm IME session (mmaps model, builds mel/conv/BPE caches & scratch buffers; when stage_ion==0 [default],
 * CDSP/VTCM/HMX is NOT held idle between dictations — it is acquired strictly during transcribe and released on return). */
hexwhisper_session_t *hexwhisper_open(const hexwhisper_config_t *cfg, int *out_err);

/* Transcribe 16 kHz mono PCM16LE audio with race-free request_id (request_id <= 0 disables ID matching). */
int hexwhisper_transcribe_id(hexwhisper_session_t *s, int64_t request_id,
                             const int16_t *pcm16, int n_samples,
                             const char *lang, const char *initial_prompt,
                             const volatile int *abort_flag,
                             char *out_text, size_t out_cap,
                             hexwhisper_stats_t *out_stats);

/* Convenience wrapper for hexwhisper_transcribe_id(s, 0, ...); relies on caller's per-request abort_flag
 * or an in-flight hexwhisper_abort(s). */
int hexwhisper_transcribe(hexwhisper_session_t *s,
                          const int16_t *pcm16, int n_samples,
                          const char *lang, const char *initial_prompt,
                          const volatile int *abort_flag,
                          char *out_text, size_t out_cap,
                          hexwhisper_stats_t *out_stats);

/* Race-free cancellation by request_id (>0 records in 8-slot ring so early cancel before transcribe_id
 * enters C is honoured without poisoning future requests; <=0 aborts only currently active call). */
void hexwhisper_abort_id(hexwhisper_session_t *s, int64_t request_id);

/* Abort any currently active hexwhisper_transcribe() call on session s (no-op if idle). */
void hexwhisper_abort(hexwhisper_session_t *s);

/* Non-blocking idle / Android onTrimMemory hook (never blocks UI thread if session is busy). */
void hexwhisper_trim(hexwhisper_session_t *s);

/* Permanently destroy session and free all thread-pool, mmap, cache, and NPU resources. */
void hexwhisper_close(hexwhisper_session_t *s);

/* Format text + stats into CheckJNI-safe RFC-8259 JSON matching Hexa EngineService output. */
int hexwhisper_format_json(const char *text, const hexwhisper_stats_t *st, char *out_json, size_t json_cap);

#ifdef __cplusplus
}
#endif

#endif /* HEXWHISPER_API_H */
