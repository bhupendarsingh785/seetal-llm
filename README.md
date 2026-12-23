# seetal-llm

**Independent Foundation Model — scratch se, numpy me.**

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

## Naapa — asli result

```
data: 1294 chars · tokens 878 · vocab 400
params: 204,608
step   0  loss 6.2054
step 100  loss 3.1970
step 300  loss 1.8968
step 599  loss 0.7984
time: 25.7s (1 CPU core, 1 GB RAM)

loss 6.205 -> 0.833
```

**Generate:**
```
[सच]    सच बोलो।
        भार मत बोलो। झूठ मत बोलो।

[भारत]  भारत मेश है।
        भा विषाषाए विश्मोई देश का मेश
```

Chhota model hai — 200K params. Par **asli seekh raha hai**.

## Architecture

```
token embedding + position embedding
  -> [LayerNorm -> CausalAttention -> +residual] x N
  -> [LayerNorm -> FFN(GELU) -> +residual] x N
  -> LayerNorm -> Linear -> logits
```

**Untied** output projection — `wout` alag parameter hai.
(Gradient check ne pakda: pehle tied likha tha par copy banaya tha —
gradient galat aa raha tha.)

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
| **Scale** | 200K params — GPT-4 ~1.8T. Bahut door |
| **Data** | 1.3 KB corpus. Asli model ko TB chahiye |
| **GPU** | nahi — 1 CPU core par train |
| **Hindi corpus** | chhota hai — badhana padega |
| **Tokenizer vocab** | 400 — asli model 32K-100K |
| **RoPE / GQA / MoE** | nahi — basic architecture |
| **Instruction tuning** | nahi — sirf pretraining |
| **Evaluation** | nahi — loss ke alawa |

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
