# Open-source training data — sources, license, attribution (24 Dec 2026)

Arjun: *"open source platform se ya GitHub main research karke hamain
trening karni hai apne system ki"*

## Data jo use kiya

| dataset | HuggingFace | license | kya | kitna |
|---|---|---|---|---|
| Hindi text corpus 24M (sample) | `mgks/hindi-text-corpus-24M-cleaned` | **CC BY-NC 4.0** | Hindi paragraphs | 8,029 docs · 1.69M chars |
| English → Hinglish | `findnitai/english-to-hinglish` | **Apache-2.0** | Hinglish sentences (`hi_ng`) | 60,000 (189k me se) · 2.66M chars |

**License note:**
- `CC BY-NC 4.0` = research / non-commercial. SEETAL research hai → theek.
  **Commercial use se pehle is part ko hatao ya badlo.**
- `Apache-2.0` = koi bhi use, attribution ke saath.

## Kaise banaya

`scripts/build_open_corpus.py`:
1. **download** — HF se (allowlisted), `data/open-raw/` me (gitignored)
2. **clean** — strip, min 20 chars, exact dedupe (md5)
3. **document-level split** — hash se 90/10, har doc poora train ya poora val me
4. `data/corpus-open.txt` (train) + `data/corpus-open-val.txt` (val)

Naapa:
```
hindi     8,027 docs   1,685,412 chars
hinglish 51,384 docs   2,662,054 chars
train 53,389 docs  ->  data/corpus-open.txt      6,263,930 B
val    6,022 docs  ->  data/corpus-open-val.txt    717,794 B
```

**Data git me NAHI jaata** — `data/*.txt` aur `data/open-raw/` gitignored
(DATA-RULE).

## Train

`scripts/train_open.py`:
1. BPE tokenizer train text par (vocab 2000)
2. `ModernTransformer` (RMSNorm + RoPE + SwiGLU + GQA) — numpy
3. `train()` — Adam, warmup + cosine, grad clip
4. **val loss + perplexity** — val set par (train se alag)
5. checkpoint + `reports/train-open.json`

## Doosre options jo research me mile (abhi use nahi kiye)

| dataset | license | kitna |
|---|---|---|
| `ai4bharat/sangraha` | — | 251B tokens, 22 languages (hin 34.5B) |
| `AdaMLLab/HinMix` | — | 76B tokens (minhash dedup) |
| `ashtok897/indic-hplt-v2` | CC0-1.0 | 34.6M docs, 25.5B tokens |
| `ViuAI/bharat-pretrain-50b` | upstream per-source | 50B tokens (Hindi + Hinglish + code + math) |

Ye bahut bade hain (GB–TB). Sandbox me 1 CPU / 2 GB RAM — isliye chhota
sample liya. Bade scale par inhi se jaana hoga.
