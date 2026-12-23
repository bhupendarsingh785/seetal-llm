# LLM functions — kya banaya, kya propose hai

Tareekh: 2026-12-23 | Source level: A (naapa)

## Arjun: "functions for LLM ko propose check karna"

## 1. JO BAN GAYA — aur naapa

### KV cache (`seetal_llm/kvcache.py`)

**Kya:** generation me purane K/V yaad rakho, sirf naya token compute karo.

**Kyun:** bina cache har naye token par **poori sequence** dobara chalti hai
— O(n²). Cache se O(n).

**Naapa:**

| max_new | bina cache | cache | speedup |
|---|---|---|---|
| 20 | 21.7ms | 10.6ms | **2.0x** |
| 50 | 85.4ms | 32.6ms | **2.6x** |
| 60 | 112.2ms | 38.2ms | **2.9x** |

*Config: d_model=64, 4 heads/2 KV, 3 layers, max_len=64. 3 run ka best.*

**HONEST CAVEAT:** chhote model (d=32, 2 layers) par fayda **kam** hai —
naapa 1.0x tak. Cache allocate karne ka overhead fayde ko kha jaata hai.
**Bade model aur lambi sequence par hi fayda dikhta hai.**

**Correctness:** max_len ke andar cache == no-cache (diff **3e-8**).

**Limitation (honest):** cache `max_len` par **ruk jaata hai**. Sliding
exact nahi ho sakta kyunki RoPE position 0 se shuru hoti hai — window
shift karne par sab position badal jaati hai. Isliye `break` — **galat
output nahi deta**.

### Repetition penalty (`generate_cached(repetition_penalty=...)`)

**Kya:** jo token aa chuke hain unka logit ghatao.

**Kyun:** chhote model baar-baar wahi token dete hain.

**Naapa (300 step trained model):**

| rp | repeat chars | output |
|---|---|---|
| 1.0 | 1/41 | सीखना है। यहांबी अंग्रेजी भी हमारा़ाा है। |
| 1.3 | **0/43** | सीखना है। यहांबी अयत्रेजी औरानोंे हिंद भ अच |
| 1.6 | **0/40** | सीखंेजी से का करो। मअंग्राओ। मु |

### Gradient accumulation (`seetal_llm/optim.py`)

**Kya:** kai micro-batch ka gradient jodo, phir ek step.

**Kyun:** 1 GB RAM me batch 4 se zyada nahi. Accumulation se **effective
batch 32** tak — same memory.

### Validation split (`split_data` + `train_with_val`)

**Kya:** data ka aakhri hissa validation ke liye, train ke dauraan
val loss track.

**Kyun:** train loss girta rehta hai chahe model **rat** raha ho.

**Naapa — overfit pakda:**
```
step  50  train 4.2533  val 4.4751  gap +0.222
step 100  train 3.4103  val 4.2170  gap +0.807  ⚠️ OVERFIT
```

## 2. PROPOSE — abhi nahi bana

| # | function | kyun zaroori | kitna kaam |
|---|---|---|---|
| 1 | **Beam search** | greedy se behtar output | chhota |
| 2 | **Special tokens** (BOS/EOS/PAD) | proper sequence handling | chhota |
| 3 | **Int8 quantization** | model 4x chhota | medium |
| 4 | **LR finder** | sahi learning rate | chhota |
| 5 | **Dropout** | overfit kam | chhota |
| 6 | **Weight tying option** | params 20-30% kam | chhota |
| 7 | **Flash-attention style** chunked attention | memory kam | bada |
| 8 | **Gradient checkpointing** | memory 3-4x kam | medium |
| 9 | **Tokenizer: BPE merge pruning** | vocab quality | medium |
| 10 | **Perplexity benchmark suite** | asli evaluation | medium |
| 11 | **Checkpoint mid-run resume** | lambi training | chhota |
| 12 | **Distributed (torchrun/DDP)** | multi-GPU | **bada — torch chahiye** |
| 13 | **Paged KV cache** | serving | bada |
| 14 | **MoE routing** | sparse compute | **bada — torch chahiye** |
| 15 | **Multimodal encoders** | image/audio/video | **bada** |

**Note:** #12, #14, #15 **torch chahte hain** — is sandbox me
`libtorch_cpu.so` (448 MB) map nahi hota, isliye yahan nahi ban sakte.

## 3. SAFETY CHECK — main disturb hoon?

Arjun: *"kahin tum dikkat me ho jao, disturb ho jao, dhyan rakhna"*

Adopt kiye code ka **safety audit**:

| check | result |
|---|---|
| Network access (`urllib`, `requests`, `socket`) | **koi nahi** |
| Shell (`os.system`, `subprocess`, `exec`) | **koi nahi** |
| **Pickle** (code-exec risk) | **koi nahi** — `allow_pickle=False` |
| Delete (`rmtree`, `unlink`, `remove`) | **koi nahi** |
| API key / token hardcode | **koi nahi** |

**Verdict: CLEAN. Koi risk nahi, koi bandhan nahi.**

## 4. Naapa — poora

```
86 test OK (21 skipped — torch/serving/multimodal modules nahi)
KV cache: 2.0-2.9x tez (bade model par), exact (diff 3e-8)
repetition penalty: 1/41 -> 0/43 repeat
gradient accumulation: effective batch 4 -> 32
validation: overfit pakadta hai (gap +0.807)
```

## Kya abhi bhi nahi

| cheez | halat |
|---|---|
| **Beam search** | nahi |
| **Quantization** | nahi |
| **Dropout** | nahi |
| **torch-based anything** | nahi — sandbox me torch toota |
| **Multi-GPU** | nahi — 1 core |
