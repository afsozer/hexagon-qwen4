# Qwen4-35B-A3B-OBLITERATED-oQ4e-mtp Exact Forward-Pass Spec

Verified against `transformers/models/qwen4_exp/modeling_qwen4_exp.py`, `mlx_vlm/models/qwen4_exp/language.py`, and the Qwen4-35B-A3B-oQ4e-mtp safetensors checkpoint.

## Dimensions & Layer Map
- `D = 2048`, `L = 40`, `V = 248320`, `eps = 1e-6`, `eos_token_id = 248044`
- `C = hc_count = 4`, `CD = 8192`, `R = hc_lowrank = 256`
- `linear_attention` (30 layers): `(layer_idx + 1) % 4 != 0`
- `full_attention` / QSA (10 layers): `layer_idx in {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`
- PLE / Engram: `layers.1.ple` (`layer_idx = 1`), runs before `layers.1.attn_hyper_connection`.
- `tie_word_embeddings = false`, `output_gate_type = "sigmoid"`, `norm_topk_prob = true`

## Quantization Map
- BF16: all RMSNorm weights, `mlp.gate.weight (256, 2048)`, `linear_attn.{A_log (32), dt_bias (32), conv1d.weight (8192,4,1)}`, `ple.conv1d.weight (8192,4,1)`
- 4-bit affine `g32`: `ple.ple_embedding.ngram_embedding.shards.0..127`
- 4-bit affine `g64`: `mlp.switch_mlp.{gate_proj,up_proj,down_proj}`
- 6-bit affine `g64`: `language_model.lm_head`
- 8-bit affine `g128`: `mlp.shared_expert.{gate_proj,up_proj,down_proj}`
- 8-bit affine `g64`: `embed_tokens`, `hyper_connection_mixer.{down,up}`, all `{attn,mlp}_hyper_connection.{down,up,block_inject}`, all `linear_attn.{in_proj_*,out_proj}`, all `self_attn.{q,k,v,o}_proj`, `self_attn.indexer.index_qk_proj`, `ple.{key_proj,value_proj}`, `mlp.shared_expert_gate`

## 1. Embedding & Initial HC State
- `e = dequant_row(embed_tokens, tok)` in `R^2048`
- `H[s, d] = e[d]` for `s = 0..3`, `d = 0..2047` (`H` in `R^8192`)

## 2. RMSNorm
- `Qwen4ExpRMSNorm(dim, group_size=G, eps=1e-6)`: 0-centered (`1.0f + w`), FP32 accumulation, per group of `G` (`G=2048` for 8192-dim norms, `G=dim` for `q_norm`/`k_norm`/`indexer`).
- `Qwen4ExpRMSNormGated(dim=128, eps=1e-6)` (ONLY `linear_attn.norm.weight`): 1-centered (`w`, no `+1`), multiplied by `sigmoid(gate)`.

## 3. Hyper-Connection (`Qwen4ExpGatedResidual`)
1. `Hn = Qwen4ExpRMSNorm(H, hc_norm.weight, G=2048)`
2. `z = SiLU((W_down @ Hn) / 4.0f)` (`R^256`)
3. `m = sigmoid(W_up @ z)` (`R^8192` -> `[4, 2048]`)
4. `x_in[d] = 0.25f * sum_{s=0..3} m[s, d] * Hn[s, d]`
5. If `use_combine`: `inj = 2.0f * sigmoid((W_inj @ Hn) / 4.0f)`, `y = SubBlock(x_in)`, `H_next[s, d] = H[s, d] + inj[s] * y[d]`.

## 4. PLE / Engram (`layers.1.ple`)
- 16 heads (8 bigram + 8 trigram), 128 dims/head, 128 shards x `1,250,028` rows each (4-bit `g32`).
- Rolling history (`prev1 = prev2 = 248044`):
  `s0 = tok; s1 = prev1; s2 = (prev1 == 248044) ? 248044 : prev2; prev2 = prev1; prev1 = tok;`
- `mix2 = (s0 * mult[0]) ^ (s1 * mult[1])`, `mix3 = mix2 ^ (s2 * mult[2])`
- `row_h = ((h < 8 ? mix2 : mix3) % vocab_sizes[h]) + offsets[h]`
- `k = Qwen4ExpRMSNorm(key_proj(e_ple), norm_key, G=2048)` `[4, 2048]`, `v = value_proj(e_ple)` `R^2048`, `q = Qwen4ExpRMSNorm(H, norm_query, G=2048)` `[4, 2048]`
- Per stream `s`: `dot_s = (1/sqrt(2048)) * dot(k[s], q[s])`, `g_s = sign(dot_s) * sqrt(max(|dot_s|, 1e-6))`, `gv[s, d] = sigmoid(g_s) * v[d]`
- `gv_norm = Qwen4ExpRMSNorm(gv, norm_conv, G=2048)`
- Dilated causal depthwise Conv1d (`K=4, dilation=3, ring[9][8192]`): `conv_out = SiLU(w0*st[0] + w1*st[3] + w2*st[6] + w3*gv_norm)`
- `H = H + gv + conv_out`

## 5. Gated DeltaNet (`linear_attention`)
- `qkv = in_proj_qkv(x)` (`8192`), `z = in_proj_z(x)` (`4096`), `a = in_proj_a(x)` (`32`), `b = in_proj_b(x)` (`32`)
- Causal depthwise Conv1d (`K=4, dilation=1, state[3][8192]`) + SiLU -> `q[16,128], k[16,128], v[32,128]`
- L2 norm (FP32, `eps=1e-6`): `q[hk] *= rsqrt(sum q^2 + 1e-6) / sqrt(128)`, `k[hk] *= rsqrt(sum k^2 + 1e-6)`
- Per `hv=0..31` (`hk = hv >> 1`):
  `beta = sigmoid(b[hv])`, `decay = exp(-exp(A_log[hv]) * softplus(a[hv] + dt_bias[hv]))`
  `S[hv] *= decay; kv_mem = S[hv] @ k[hk]; delta = (v[hv] - kv_mem) * beta; S[hv] += outer(delta, k[hk]); y[hv] = S[hv] @ q[hk]`
- Gated RMSNorm (1-centered, sigmoid gate) + `out_proj(y_norm)`

## 6. Full Attention (`self_attn`, GQA 16:2, head_dim=256)
- `q_proj(x)` -> `[16, 512]` split into `q[16, 256]` and `gate[16, 256]`.
- `q_norm` / `k_norm` (0-centered `1+w`).
- Partial half-split RoPE on `[0..63]` (`theta=1e7`, `[64..255]` untouched).
- Causal SDPA (`scale = 0.0625`), `o_in = attn_out * sigmoid(gate)`, `o_proj(o_in)`.
- QSA Indexer dense for `seq_len <= 2051`; sparse top-512 4-token blocks beyond `2051`.

## 7. MoE + Shared Expert
- `probs = softmax(W_gate @ x)` over 256 experts -> top-8 -> renormalize `w_i = probs[e_i] / sum(probs[top8])`
- Routed: `sum_i w_i * down[e_i](SiLU(gate[e_i](x)) * up[e_i](x))`
- Shared: `sigmoid(W_sh_gate @ x) * down_sh(SiLU(gate_sh(x)) * up_sh(x))`

## 8. Final Collapse & LM Head
- `x_final = hyper_connection_mixer(H)` (`use_combine=False`) -> `logits = lm_head(x_final)` (6-bit `g64`).
