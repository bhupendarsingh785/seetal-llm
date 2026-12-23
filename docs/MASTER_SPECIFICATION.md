# SEETAL LLM — Master Specification

Version 1.0 | 23 December 2026 | Source level: A (audit se naapa)

> Yeh document **pehle** likha gaya hai, code se pehle. Prompt §4 kehta hai:
> audit karo, phir master architecture banao. Wahi kiya.

---

## 1. Audit — aaj kahan hain

**Naapa** (`scripts/audit_repo.py`, 40 file):

| cheez | number |
|---|---|
| Files | 40 (874 KB, 24,590 lines) |
| Functions | 189 |
| Classes | 28 |
| Doc-less functions | 137 (72%) |
| **Security findings** | **0** |
| Duplicate functions | 4 (2 asli, 2 legit) |
| Untested modules | 1 (`cli`) |

### External dependencies

| package | kyun | zaroori? |
|---|---|---|
| `numpy` | poora model | **HAAN** |
| `tokenizers` | BPE | optional (ScratchBPE fallback hai) |
| `torch` | `tests/test_scale_stack.py` | **optional** — skip hota hai |

**PROHIBITED AI APIs: 0.** Koi OpenAI/Gemini/Claude/DeepSeek call nahi.
Prompt §2 ka requirement **pehle se poora hai**.

### Jo hai

| component | file | halat |
|---|---|---|
| Tokenizer | `tokenizer.py` | BPE (HF + scratch fallback) |
| Model | `modern.py` | RMSNorm + RoPE + SwiGLU + GQA |
| Basic model | `model.py` | LayerNorm + GELU (purana, reference) |
| Training | `train.py` | Adam, clip, warmup+cosine |
| Optim | `optim.py` | gradient accumulation, validation split |
| Generation | `generate.py` + `kvcache.py` | KV cache, top-k, top-p, rep penalty |
| Checkpoint | `checkpoint.py` | NPZ + JSON, no pickle |
| Evaluation | `evaluate.py` | loss + perplexity |
| Data | `data.py` | JSONL pipeline |
| CLI | `cli.py` | train / gen / info |

### Jo nahi hai (saaf)

| cheez | halat |
|---|---|
| Instruction tuning | **nahi** |
| Preference optimization | **nahi** |
| Multimodal | **nahi** |
| Distributed training | **nahi** (torch chahiye) |
| MoE | **nahi** (torch chahiye) |
| Serving | **nahi** |
| Safety filters | **nahi** |
| Memory/retrieval | **nahi** |
| Agent orchestration | **nahi** |

---

## 2. Reality — kya sach hai

**Yeh sabse zaroori section hai.** Prompt §1 me "70B" ka zikr hai, par
Arjun ne khud kaha: *"ek hi baar me 70B model ya sabhi multimodal
kshamtayein banane ka daava sweekar mat karna."*

### Aaj ka model

```
778,080 params (largest trained)
551,000 chars corpus
loss 7.62 -> 4.29 (1200 steps, 76s, 1 CPU core)
```

### GPT-4 scale

```
~1.8 trillion params (estimate)
~13 trillion tokens
~millions of GPU-hours
```

**Farak: ~2.3 million x params.**

### Is sandbox me kya possible hai

| cheez | halat |
|---|---|
| CPU cores | **1** |
| RAM | **1.99 GB** (1.4 GB free) |
| GPU | **nahi** |
| `torch` | **is sandbox me toota** — `libtorch_cpu.so` (448 MB) map nahi hota. GitHub Actions/Kaggle par chalega |
| Practical model size **yahan** | ~5-10M params (RAM-bound) — **sthayi seema nahi**, hardware badle to badhega |

**Isliye:** 70B ka daava **nahi** karungi — **aaj, is hardware par**.
Par "kabhi nahi" bhi nahi kahungi. Hardware badlega, model badhega.

**Farak:**
- ❌ "CPU-only hai, isliye chhota model hi banega" — **sthayi seema**
- ✅ "aaj CPU par 5-10M, GPU milne par 100M+" — **aaj ki seema**

---

## 3. Unified architecture — ek hi rasta

```
DATA                    MODEL                   SERVE
────                    ─────                   ─────
JSONL/raw text   →   tokenizer.py   →   ids
                         ↓
                    modern.py (RMSNorm+RoPE+SwiGLU+GQA)
                         ↓
                    train.py / optim.py (Adam, accum, val)
                         ↓
                    checkpoint.py (NPZ, no pickle)
                         ↓
                    evaluate.py (loss, perplexity)
                         ↓
                    generate.py / kvcache.py
                         ↓
                    cli.py  →  output
```

**Ek hi model class** (`ModernTransformer`). `model.py` (purana) sirf
**reference** hai — comparison ke liye, production path me nahi.

**Duplicate jo fix karne hain:** `softmax` aur `causal_mask` dono files
me hain. `modern.py` wala canonical hai.

---

## 4. Phased plan — har phase verify hoga

### Phase 0 — AUDIT + SPEC ✅ (yeh document)

- [x] Automated audit (`scripts/audit_repo.py`)
- [x] Master specification (yeh file)
- [x] Backup (`backups/seetal-llm-before-v1-*`)
- [x] SHA256 snapshot
- **Gate:** audit chala, 0 security finding, backup hai

### Phase 1 — UNIFIED CORE (abhi)

**Kaam:** duplicate hatao, `cli` test karo, doc coverage badhao.

- [ ] `softmax`/`causal_mask` ek jagah (modern.py), model.py import kare
- [ ] `cli.py` ke test
- [ ] Public function docstrings (137 → kam)
- **Gate:** 86+ test pass, 0 duplicate, 0 untested module

### Phase 2 — EVALUATION HONESTY

**Kaam:** sirf loss se aage — asli benchmark.

- [ ] Held-out perplexity suite (document-level split)
- [ ] Repetition/diversity metrics
- [ ] Baseline comparison (uniform, unigram)
- **Gate:** numbers reproducible, script se

### Phase 3 — SCALE WITHIN LIMITS

**Kaam:** 5-10M params tak, RAM ke andar.

- [ ] Gradient checkpointing (memory 3-4x kam)
- [ ] Int8 quantization (inference 4x chhota)
- [ ] Larger corpus (legal/verified)
- **Gate:** loss curve naapa, memory < 1.5 GB

### Phase 4 — INSTRUCTION TUNING

**Kaam:** base model se "assistant" banao.

- [ ] SFT data format (prompt/response)
- [ ] Special tokens (BOS/EOS/PAD)
- [ ] Instruction-following eval
- **Gate:** before/after comparison, naapa

### Phase 5 — SAFETY

**Kaum:** apne model ke liye filter.

- [ ] Prompt-injection detection
- [ ] Output filter
- [ ] Refusal behavior
- **Gate:** test suite

### Phase 6 — SERVING

**Kaum:** model ko serve karo.

- [ ] HTTP server (stdlib only)
- [ ] Streaming generation
- [ ] Request queue
- **Gate:** load test

### Phase 7 — MULTIMODAL (torch ke bina jo ho sake)

**Kaum:** audio/image ke simple encoders numpy me.

- [ ] Log-mel features
- [ ] Image patch tokenizer
- **Gate:** feature extraction verify

### Phase 8 — DISTRIBUTED

**Abhi ki halat:** `torch` **is sandbox me** toota hai
(`libtorch_cpu.so` 448 MB map nahi hota). Isliye **yahan** DDP/FSDP
nahi chal sakta.

**PAR YEH PERMANENT LIMIT NAHI HAI.** (paste-1-26 ka niyam:
*"Distributed training ko bhavishya ke liye anishchitkaal blocked
feature mat banao"*)

Raaste — sab khule hain:

| raasta | kya chahiye | halat |
|---|---|---|
| **GitHub Actions** | runner me torch install | **aaj possible** |
| **Kaggle / Colab** | free GPU notebook | **aaj possible** |
| **Local GPU machine** | CUDA GPU | jab mile |
| **CPU + Gloo** | working torch, 2 process | sandbox me nahi, laptop par haan |

`requirements-scale.txt` me PyTorch **pehle se likha hai** — option
khula hai, band nahi.

**Sahi shabd:** "is sandbox me abhi nahi" — **"blocked forever" nahi.**

---

## 5. Non-negotiable rules

Prompt §2 se, aur Arjun ki baat se:

1. **Koi external AI API nahi** — core intelligence apni.
2. **Koi external weights nahi** — jo train kiya wahi apna.
3. **Backup ke bina overwrite nahi** — har phase se pehle.
4. **Test ke bina "done" nahi** — evidence chahiye.
5. **Naap ke bina claim nahi** — "lagta hai kaam karta hai" mana.
6. **70B ka jhootha daava nahi** — jo hai woh batao.
7. **Ek phase, ek gate** — sab ek saath nahi.

---

## 6. Kya kabhi nahi karunga

| cheez | kyun |
|---|---|
| "70B model ban gaya" | jhooth hoga |
| "Frontier model ready hai" | jhooth hoga |
| External API ko chhupa kar "apna" bolna | prompt §2 ka ullanghan |
| Test skip karke "pass" bolna | evidence ka ullanghan |
| Backup ke bina purana code mitana | Arjun ka niyam |

---

## 7. Naap — abhi ka sach

```
Files:              40
Lines:              24,590
Functions:          189
Params (trained):   778,080
Corpus:             551,000 chars
Loss:               7.62 -> 4.29
Tests:              86 pass, 21 skipped
Security findings:  0
Prohibited APIs:    0
Duplicate funcs:    4 (2 asli)
Untested modules:   1
```

**Yeh shuruaat hai.** Phase 1 se aage, har gate par naap ke saath.
