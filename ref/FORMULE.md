# Formule del forward Qwen4-35B-A3B (qwen4exp)

Fonte: `ref/qwen4exp.cpp` (llama.cpp master, scaricato oggi), `ref/delta-net-base.cpp`, kernel CPU del delta rule in
`ggml/src/ggml-cpu/ops.cpp` (`ggml_compute_forward_gated_delta_net_one_chunk`).
**[V]** = letto nel sorgente. **[I]** = dedotto, da confermare numericamente contro llama.cpp.
Layout: `ne0` e' la dimensione contigua. Una stream HC e' 2048 float contigui; il vettore "piatto" da 8192 e' stream-major.

## 1. Flusso del modello (decode, 1 token)
```
res[s] = emb(tok)                      per s = 0..3          (4 copie, token_embd dequantizzata)      [V]
per il = 0..39:
    se il == 1 (PLE): res = PLE(res, emb_ple)                                                      [V]
    (cur, inj) = HCmix(res, hc_attn_*)                         cur[2048], inj[4]
    cur = DeltaNet(cur) se is_recr[il] altrimenti FullAttn(cur)
    res[s] += 2*sigmoid(inj[s]) * cur                          (HCcombine)
    (cur, inj) = HCmix(res, hc_ffn_*)
    cur = MoE(cur) + shared(cur)
    res[s] += 2*sigmoid(inj[s]) * cur
h_nextn = res (8192, per l'MTP, prima del mixer finale)
cur = HCmix_head(res, output_hc_*)     (nessun inject)      <- fa da output_norm, NON esiste output_norm   [V]
logits = output.weight . cur           (output.weight Q6_K)
```
Tutte le norm usano `rms_eps = 1e-6`. I gamma delle norm HC sono gia' foldati a `(1+w)` dal converter: **usarli cosi' come stanno** [V, commento nel sorgente].

## 2. HCmix [V]
```
xn[s]      = rmsnorm(res[s]) * w_norm[s]              rmsnorm sui 2048 di OGNI stream, w_norm e' [2048, 4]
lo_inj     = W_down_inject . flat(xn) / 4             W: 8192 -> 260   (hc_*_down_inject, Q8_0)
lo, inj    = lo_inj[0:256], lo_inj[256:260]           (entrambi gia' divisi per hc)
lo         = silu(lo)
gate       = W_up . lo                                256 -> 8192      (hc_*_up)
mixed      = (1/4) * sum_s ( xn[s] * sigmoid(gate[s]) )               -> [2048]
```
Per il mixer finale (`output_hc_*`) non c'e' inject: `lo = (W_down . flat(xn)) / 4`, poi uguale.
Nota: `mixed` usa `xn` (dopo la norm), non `res`.

## 3. DeltaNet (is_recr = true) [V salvo dove indicato]
```
qkvz = attn_qkv_gate . cur            12288 = qkv[0:8192] | z[8192:12288]
       qkv = q[0:2048] | k[2048:4096] | v[4096:8192]
ba   = ssm_beta_alpha . cur           64 = beta[0:32] | alpha[32:64]
beta = sigmoid(beta)
g    = softplus(alpha + ssm_dt.bias) * ssm_a          (ssm_a usato com'e'; il commento dice -exp(A_log))   [I: segno da confermare]
conv: stato = ultimi 3 qkv PRIMA della conv (8192 canali); y[c,t] = sum_{i=0..3} w[i,c] * x[c, t-3+i]; poi silu
q, k  : l2norm per head (128):  x / sqrt(sum(x^2) + eps)
heads : 16 head k, 32 head v. La head v h usa q/k della head (h % 16)   <- modulo, non divisione
stato S[h] : 128x128 fp32, S[j][i] con j = dim v, i = dim k. Per token:
    S      *= exp(g[h])
    kv[j]   = sum_i S[j][i] * k[i]
    d[j]    = (v[j] - kv[j]) * beta[h]
    S[j][i] += d[j] * k[i]
    out[j]  = sum_i S[j][i] * q[i] / sqrt(128)
gated norm per head: rmsnorm(out, 128) * ssm_norm[128] * sigmoid(z_head)      <- sigmoid, NON silu
y = ssm_out . concat(heads)           4096 -> 2048
```

## 4. Full attention (10 layer: il = 3, 7, ..., 39) [V salvo dove indicato]
```
qf = attn_q . cur       8192 = per head (16): [q(256) | gate(256)] interleaved
q  = rmsnorm_head(q) * attn_q_norm[256]
k  = attn_k . cur (2 head x 256), rmsnorm_head * attn_k_norm ;  v = attn_v . cur
RoPE su q,k: IMRoPE, 64 dim ruotate, base 1e7, sezioni [11,11,10,0]
    [V] ggml-cpu ops.cpp: IMROPE ruota le coppie (i, i+32) come NEOX; con sezioni [11,11,10,0] e testo puro i settori usano solo t/h/w
        (tutti uguali), mai la posizione extra: coincide con RoPE NEOX su 64 dim, theta_i = pos * base^(-2i/64)
attn = softmax(q.k / sqrt(256)) v        GQA 16/2, causale
out  = attn * sigmoid(gate) ;  y = attn_output . out    4096 -> 2048
```
Indexer/QSA: a ogni layer full si calcola una selection di blocchi da `compress_ratio` = 4 token, al massimo
`top_k/kpool` = 512 blocchi + la coda incompleta. **Lae exacta threshold e' `n_sel = kpool*(top_k/kpool)+kpool-1`
= 2052, NO mai 2048**: siem `pos+1` under 2052 la selection copre every cell, so DENSE attention is equivalent
[V dal codice: `n_top_pool = min(n_pool, top_k/kpool)`; `n_sel = kpool*n_top_pool + kpool - 1`, `ref/qwen4exp.cpp`
`build_qsa_sel`]. Above 2052 serve l'indexer (`build_qsa_sel` + `build_attn_qsa`): IN SCOPE now, implemented as
QSA stage 4/5 (`k_idx_topk` / `k_sel_expand` / `k_attn_sparse(_q8)`), cost CONSTANT in ctx.

## 5. MoE [V]
```
logits = ffn_gate_inp . cur               2048 -> 256 (F32)
probs  = softmax(logits)                  su tutti i 256
idx    = top-8 di probs ; w = probs[idx]
w     /= max(sum(w), 6.1e-5)              (norm_w = true)
nessuno scale: expert_weights_scale = 0 nel default hparams e il GGUF non ha la chiave
esperto e: h = silu(gate_e . cur) * (up_e . cur) ;  o_e = down_e . h        (512 intermedio)
moe   = sum_e w_e * o_e
shared = down_sh . ( silu(gate_sh . cur) * (up_sh . cur) ) * sigmoid(ffn_gate_inp_shexp . cur)
y = moe + shared
```
Gli `idx` di `ffn_moe_topk` sono i dati da registrare per `expert_policy_sim.py` (`ids [T, 40, 8]`).

## 6. PLE / n-gram (solo blk.1) [V]
```
ctx[0] = tok ; ctx[1], ctx[2] = i due token precedenti.
   un predecessore mancante (inizio sequenza) o == ple.eos_token_id (248044) fa 'tagliare': quel posto e i successivi valgono eos
per n = 2, 3:
    mixed = (ctx[0]*m[0]) ^ (ctx[1]*m[1]) [^ (ctx[2]*m[2])]            uint64 con wraparound, m = ple.layer_multipliers
    per g = 0..7, h = (n-2)*8 + g:   riga = mixed % vocab[h] + offset[h]
emb = concat delle 16 righe da 128 (IQ4_NL dequantizzate) = 2048, ordine delle head 0..15
key   = ple_key . emb (2048 -> 8192) ; value = ple_value . emb (2048 -> 2048)
key[s]   = rmsnorm(key[s]) * ple_norm_key[s]          query[s] = rmsnorm(res[s]) * ple_norm_query[s]
sc[s]    = sum_d key[s][d]*query[s][d] / sqrt(2048)
gate[s]  = sigmoid( sign(sc) * sqrt(max(|sc|, 1e-6)) )
gated[s] = value * gate[s]                                      (value uguale per le 4 stream)
nrm      = grouped rmsnorm(gated) * ple_norm_conv               (8192)
conv     = depthwise causale, kernel 4, dilatazione 3 (= ngram_size) sui 8192 canali:
           c[ch,t] = sum_{k=0..3} w[k,ch] * nrm[ch, t-(3-k)*3] ;  poi silu   (storia: 9 token per canale)
res_out  = res + gated + conv
```
Nota: il blocco PLE gira prima dell'HCmix dell'attention del layer 1.

## 7. Ancora da verificare (non letto o non eseguito)
1. Segno e uso di `ssm_a` (grezzo o gia' -exp(A_log)).
2. RoPE: confronto numerico con llama.cpp sui primi layer full attention.
3. Dequant dei tipi (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL): da `ggml-quants.c`.
4. Pre-tokenizer `qwen4` (`llama-vocab.cpp`), chat template, i due id di EOS (248046 e 248044).
5. MTP (`graph_mtp`): formule lette in `qwen4exp.cpp` ma fuori scope per ora.
