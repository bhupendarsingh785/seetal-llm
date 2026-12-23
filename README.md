# seetal-llm

**Independent Foundation Model — scratch se, numpy me.**

**v0.2.0** — modern architecture (RMSNorm + RoPE + SwiGLU + GQA)

## Kyun

Spec §0: *"Core workflows must not require GPT, Claude, Gemini, DeepSeek,
or any other external AI inference API."*

Aur yeh woh race hai — GPT, Claude, Gemini, DeepSeek, Kimi, Sarvam.
Yeh unse compete karne ke liye hai, **unke upar nahi**.

## Kya hai

Ek **poora LLM training pipeline**, zero dependency (sirf numpy):

| hissa | kya |
|---|---|
| **Tokenizer** | BPE — HuggingFace `tokenizers` (tez) ya scratch (fallback) |
| **Model** | Decoder-only transformer — attention, layernorm, GELU, FFN |
| **Training** | Adam, gradient clipping, warmup + cosine decay |
| **Generation** | temperature, top-k, nucleus (top-p) |
| **Backward** | **manual gradients** — koi autograd nahi |

## Chalao

```bash
pip install numpy tokenizers

# train
python3 -m seetal_llm.cli train --data data/corpus.txt --steps 600

# generate
python3 -m seetal_llm.cli gen "सीखना" --tokens 30

# info
python3 -m seetal_llm.cli info

# test
python3 -m unittest tests.test_llm -v
```

## Naapa — asli result (v0.2)

**Corpus:** 551,000 chars (424x bada v0.1 se) — 71,831 Devanagari chars

```
tokens: 248,417 · vocab: 2000
params: 778,080
step    0  loss 7.6243
step  200  loss 5.5539
step  400  loss 5.1113
step  600  loss 4.1413
step 1199  loss 4.8226  (avg 4.3186)
time: 76s (1 CPU core, 1 GB RAM)

loss 7.624 -> 4.286
```

**Generate:**
```
[सीखना]  सीखनाहिए। ताहिए। किस्धारे सुँन
[भारत]   भारतिस्हिया के लिसी और प्यक्या हो।
```

### v0.1 vs v0.2

| | v0.1 | v0.2 |
|---|---|---|
| architecture | LayerNorm+GELU (2017) | **RMSNorm+RoPE+SwiGLU+GQA** |
| corpus | 1,294 chars | **551,000 chars** |
| params | 204,608 | **778,080** |
| vocab | 400 | **2000** |
| loss | 6.21 → 0.83 (chhote data par) | 7.62 → **4.29** (asli data par) |

**v0.1 ka loss chhota dikhta tha kyunki data 1.3 KB tha — model rat gaya
tha, seekha nahi.** v0.2 ka 4.29 asli hai, 551 KB par.

## Architecture — v0.2 MODERN (LLaMA-style)

v0.1 me 2017 ka basic transformer tha. v0.2 me **aaj ke LLM ke chaar
components** — jo LLaMA 2/3, Mistral, Qwen, Gemma use karte hain:

| # | kya | kyun | paper |
|---|---|---|---|
| 1 | **RMSNorm** | LayerNorm se tez, mean-centering nahi | Zhang & Sennrich 2019 |
| 2 | **RoPE** | rotation se relative position — free | Su et al. 2021 |
| 3 | **SwiGLU** | GELU se behtar perplexity | Shazeer 2020 |
| 4 | **GQA** | KV heads kam — memory + speed | Ainslie et al. 2023 |

```
token embedding
  -> [RMSNorm -> RoPE Attention (GQA) -> +residual] x N
  -> [RMSNorm -> SwiGLU -> +residual] x N
  -> RMSNorm -> Linear -> logits
```

**Untied** output projection. (v0.1 me gradient check ne bug pakda tha:
`wout = tok_emb.copy()` par backward me tying likha tha — gradient galat.)

## Gradient check — sabse zaroori test

```python
# analytic vs numerical — 6/6 OK
L0.wq      num=-0.003658 ana=-0.003658 OK
L0.w1      num=+0.001013 ana=+0.001013 OK
lnf_g      num=+0.057731 ana=+0.057722 OK
tok_emb    num=+0.000000 ana=+0.000000 OK
wout       num=-0.097203 ana=-0.097203 OK
pos_emb    num=-0.056652 ana=-0.056652 OK
```

**Yeh check na hota to galat gradient se training kabhi kaam nahi karti.**

## Research

- Vaswani et al. 2017 — Attention Is All You Need
- Radford et al. 2019 — GPT-2
- Sennrich et al. 2016 — BPE
- Ba, Kiros, Hinton 2016 — Layer Normalization
- Hendrycks & Gimpel 2016 — GELU
- Kingma & Ba 2015 — Adam
- Pascanu et al. 2013 — gradient clipping
- Loshchilov & Hutter 2019 — warmup + cosine
- Holtzman et al. 2019 — nucleus sampling

## Kya abhi nahi

| cheez | halat |
|---|---|
| **Scale** | 778K params — GPT-4 ~1.8T. Bahut door |
| **Data** | 551 KB. Asli model ko **TB** chahiye |
| **GPU** | nahi — 1 CPU core, 1 GB RAM |
| **Hindi corpus** | 72K Devanagari chars — kam hai |
| **Tokenizer vocab** | 2000 — asli model 32K-128K |
| **MoE** | nahi — sirf dense |
| **Instruction tuning** | nahi — sirf pretraining |
| **Evaluation** | nahi — loss ke alawa (perplexity bhi nahi) |
| **Checkpoint resume** | nahi — har baar shuru se |

## Rasta aage

```
abhi:      200K params, 1.3 KB data, 1 CPU core
agle:      10M params, MB data, CPU (zyda der)
phir:      GPU chahiye — tabhi 100M+ ho sakta hai
```

**Yeh shuruaat hai, manzil nahi.** Par pipeline **poora** hai — data se
text tak, sab scratch se.

## License

Apache-2.0
