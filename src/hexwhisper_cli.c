/*
 * hexwhisper_cli.c — Standalone NDK arm64 / host evaluation CLI for Whisper-Large-v3-Turbo (`Q4DENSE1`)
 * built strictly on `hexwhisper_api.h` + `hexwhisper_engine.c` (zero dependency on `libhexa_engine.so`).
 *
 * Interface (#47):
 *   hexwhisper_cli [--cpu] [--stage-ion] [--int8-lm] <model.bin> <skel_dir> <lang> <prompt_file|-> <wav1> [wav2 ...]
 *   (Flags `--cpu`, `--stage-ion`, `--int8-lm` may appear anywhere before or between positional arguments.)
 *
 * Output contract:
 *   - Opens a single `hexwhisper_session_t` (`hexwhisper_open`), then transcribes each WAV sequentially
 *     via `hexwhisper_transcribe` (first WAV = cold measurement, subsequent WAVs = warm measurements).
 *   - Writes exactly one TSV line per WAV to `stdout`:
 *       <wav_path>\t<hexwhisper_format_json>\n
 *   - Diagnostics (`[HEXWHISPER-OPEN]`, `[WHISPER-PROF]`) go strictly to `stderr`.
 */

#include "hexwhisper_api.h"

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double cli_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* Load terms/prompt file (skips UTF-8 BOM, blank lines, and `#` comments; joins multi-line glossary with ", ") */
static int load_prompt_file(const char *arg, char *out, size_t cap) {
    out[0] = '\0';
    if (!arg || !arg[0] || strcmp(arg, "-") == 0) return 0;

    FILE *f = fopen(arg, "rb");
    if (!f) {
        fprintf(stderr, "[hexwhisper_cli] ERROR: cannot open prompt_file '%s'\n", arg);
        return -1;
    }
    char line[1024];
    size_t w = 0;
    int first_line = 1;
    while (fgets(line, sizeof(line), f)) {
        char *p = line;
        if (first_line) {
            if ((uint8_t)p[0] == 0xEFu && (uint8_t)p[1] == 0xBBu && (uint8_t)p[2] == 0xBFu) p += 3;
            first_line = 0;
        }
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (*p == '\0' || *p == '#') continue;
        size_t len = strlen(p);
        while (len > 0 && (p[len - 1] == ' ' || p[len - 1] == '\t' || p[len - 1] == '\r' || p[len - 1] == '\n')) {
            p[--len] = '\0';
        }
        if (len == 0) continue;
        if (w > 0) {
            char prev = out[w - 1];
            const char *sep = (prev == ',' || prev == ';' || prev == '.') ? " " : ", ";
            size_t sl = strlen(sep);
            if (w + sl + len + 1 >= cap) break;
            memcpy(out + w, sep, sl);
            w += sl;
        } else if (w + len + 1 >= cap) {
            break;
        }
        memcpy(out + w, p, len);
        w += len;
        out[w] = '\0';
    }
    fclose(f);
    return 0;
}

/* Load 16 kHz PCM16LE or IEEE-FP32 RIFF/WAVE (mono or stereo downmix; also handles raw PCM16LE fallback) */
static int load_wav_16k_mono(const char *path, int16_t **out_pcm, int *out_n) {
    *out_pcm = NULL;
    *out_n = 0;
    FILE *wf = fopen(path, "rb");
    if (!wf) {
        fprintf(stderr, "[hexwhisper_cli] ERROR: cannot open audio '%s'\n", path);
        return -1;
    }
    if (fseek(wf, 0, SEEK_END) != 0) { fclose(wf); return -1; }
    long fsz = ftell(wf);
    if (fsz <= 0) { fclose(wf); return -1; }
    rewind(wf);

    uint8_t *raw = (uint8_t *)malloc((size_t)fsz);
    if (!raw || (long)fread(raw, 1, (size_t)fsz, wf) != fsz) {
        free(raw);
        fclose(wf);
        return -1;
    }
    fclose(wf);

    if (fsz >= 44 && memcmp(raw, "RIFF", 4) == 0 && memcmp(raw + 8, "WAVE", 4) == 0) {
        uint16_t audio_fmt = 1, channels = 1, bits = 16;
        uint32_t sample_rate = 16000;
        const uint8_t *data_ptr = NULL;
        size_t data_bytes = 0;
        size_t off = 12;

        while (off + 8 <= (size_t)fsz) {
            uint32_t csz = 0;
            memcpy(&csz, raw + off + 4, 4);
            size_t body = off + 8;
            size_t avail = (size_t)fsz - body;
            size_t use_sz = (csz < avail) ? csz : avail;

            if (memcmp(raw + off, "fmt ", 4) == 0 && use_sz >= 16) {
                memcpy(&audio_fmt,   raw + body + 0,  2);
                memcpy(&channels,    raw + body + 2,  2);
                memcpy(&sample_rate, raw + body + 4,  4);
                memcpy(&bits,        raw + body + 14, 2);
                if (audio_fmt == 0xFFFEu && use_sz >= 40) {
                    memcpy(&audio_fmt, raw + body + 24, 2); /* WAVE_FORMAT_EXTENSIBLE subformat */
                }
            } else if (memcmp(raw + off, "data", 4) == 0) {
                data_ptr = raw + body;
                data_bytes = use_sz;
                break;
            }
            size_t step = 8u + (((size_t)csz + 1u) & ~1u);
            if (step == 0 || off + step > (size_t)fsz) break;
            off += step;
        }

        if (!data_ptr || channels == 0) {
            free(raw);
            fprintf(stderr, "[hexwhisper_cli] ERROR: malformed WAV '%s'\n", path);
            return -2;
        }
        if (sample_rate != 16000u) {
            fprintf(stderr, "[hexwhisper_cli] WARN: '%s' sample_rate=%u (expected 16000 Hz)\n",
                    path, (unsigned)sample_rate);
        }

        if (audio_fmt == 1 && bits == 16) {
            int n_frames = (int)(data_bytes / ((size_t)channels * 2u));
            int16_t *pcm = (int16_t *)malloc((size_t)(n_frames > 0 ? n_frames : 1) * sizeof(int16_t));
            if (!pcm) { free(raw); return -3; }
            if (channels == 1) {
                memcpy(pcm, data_ptr, (size_t)n_frames * sizeof(int16_t));
            } else {
                for (int i = 0; i < n_frames; i++) {
                    int acc = 0;
                    for (uint16_t c = 0; c < channels; c++) {
                        int16_t s = 0;
                        memcpy(&s, data_ptr + ((size_t)i * channels + c) * 2u, 2);
                        acc += (int)s;
                    }
                    pcm[i] = (int16_t)(acc / (int)channels);
                }
            }
            free(raw);
            *out_pcm = pcm;
            *out_n = n_frames;
            return 0;
        } else if (audio_fmt == 3 && bits == 32) {
            int n_frames = (int)(data_bytes / ((size_t)channels * 4u));
            int16_t *pcm = (int16_t *)malloc((size_t)(n_frames > 0 ? n_frames : 1) * sizeof(int16_t));
            if (!pcm) { free(raw); return -3; }
            for (int i = 0; i < n_frames; i++) {
                float acc = 0.0f;
                for (uint16_t c = 0; c < channels; c++) {
                    float vf = 0.0f;
                    memcpy(&vf, data_ptr + ((size_t)i * channels + c) * 4u, 4);
                    acc += vf;
                }
                float m = (acc / (float)channels) * 32768.0f;
                if (m > 32767.0f) m = 32767.0f;
                else if (m < -32768.0f) m = -32768.0f;
                pcm[i] = (int16_t)lrintf(m);
            }
            free(raw);
            *out_pcm = pcm;
            *out_n = n_frames;
            return 0;
        }

        free(raw);
        fprintf(stderr, "[hexwhisper_cli] ERROR: unsupported WAV format=%u bits=%u in '%s'\n",
                (unsigned)audio_fmt, (unsigned)bits, path);
        return -4;
    }

    /* Raw 16 kHz mono PCM16LE fallback */
    *out_n = (int)((size_t)fsz / 2u);
    *out_pcm = (int16_t *)raw;
    return 0;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);

    hexwhisper_config_t cfg;
    hexwhisper_default_config(&cfg);

    const char **pos = (const char **)malloc((size_t)argc * sizeof(char *));
    if (!pos) return 1;
    int n_pos = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--cpu") == 0) {
            cfg.use_npu = 0;
        } else if (strcmp(argv[i], "--stage-ion") == 0) {
            cfg.stage_ion = 1;
        } else if (strcmp(argv[i], "--int8-lm") == 0) {
            cfg.int8_lmhead = 1;
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            cfg.n_threads = atoi(argv[++i]);
        } else {
            pos[n_pos++] = argv[i];
        }
    }

    if (n_pos < 5) {
        fprintf(stderr,
                "Usage: %s [--cpu] [--stage-ion] [--int8-lm] <model.bin> <skel_dir> <lang> <prompt_file|-> <wav1> [wav2 ...]\n",
                argv[0]);
        free(pos);
        return 1;
    }

    cfg.model_path         = pos[0];
    cfg.skel_dir           = pos[1];
    const char *lang       = pos[2];
    const char *prompt_arg = pos[3];

    char prompt_buf[2048];
    if (load_prompt_file(prompt_arg, prompt_buf, sizeof(prompt_buf)) != 0) {
        free(pos);
        return 2;
    }

    double t_open0 = cli_now_ms();
    int open_err = 0;
    hexwhisper_session_t *sess = hexwhisper_open(&cfg, &open_err);
    if (!sess) {
        fprintf(stderr, "[hexwhisper_cli] ERROR: hexwhisper_open('%s') failed with err=%d\n",
                cfg.model_path, open_err);
        free(pos);
        return 3;
    }
    fprintf(stderr, "[HEXWHISPER-OPEN] ready in %.1f ms (npu=%d stage_ion=%d int8_lm=%d threads=%d prompt_bytes=%zu)\n",
            cli_now_ms() - t_open0, cfg.use_npu, cfg.stage_ion, cfg.int8_lmhead, cfg.n_threads, strlen(prompt_buf));

    int exit_rc = 0;
    char *txt_buf = (char *)malloc(16384);
    char *js_buf  = (char *)malloc(24576);
    if (!txt_buf || !js_buf) {
        free(txt_buf);
        free(js_buf);
        hexwhisper_close(sess);
        free(pos);
        return 4;
    }

    for (int wi = 4; wi < n_pos; wi++) {
        const char *wav_path = pos[wi];
        int16_t *pcm = NULL;
        int n_samp = 0;
        if (load_wav_16k_mono(wav_path, &pcm, &n_samp) != 0 || !pcm || n_samp <= 0) {
            free(pcm);
            printf("%s\t{\"ok\":false,\"text\":\"\",\"rc\":-20,\"error\":\"wav_load_failed\"}\n", wav_path);
            exit_rc = 5;
            continue;
        }

        hexwhisper_stats_t st;
        int rc = hexwhisper_transcribe(sess, pcm, n_samp, lang, prompt_buf, NULL,
                                       txt_buf, 16384, &st);
        if (rc != HEXWHISPER_OK) exit_rc = 6;
        hexwhisper_format_json(txt_buf, &st, js_buf, 24576);
        printf("%s\t%s\n", wav_path, js_buf);
        free(pcm);
    }

    free(txt_buf);
    free(js_buf);
    hexwhisper_close(sess);
    free(pos);
    return exit_rc;
}
