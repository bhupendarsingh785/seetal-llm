# web — model browser me chalta hai

**Koi Python server nahi, koi API nahi.** Model poora Chrome me chalta hai.

## Kyun yeh zaroori hai

Prompt §2: *"SEETAL must not depend on another company's hosted AI model
or AI inference API for its core intelligence."*

Yeh uska **sabse saaf proof** hai — model ke weights browser me load hote
hain aur inference wahi hota hai. Koi network call nahi.

## Chalao

```bash
# model export karo (ek baar)
python3 -m seetal_llm.cli train --steps 150 --d-model 64 --heads 4 --layers 3 --vocab 600
python3 scripts/export_web.py

# serve karo (file:// par fetch blocked hota hai)
python3 -m http.server 8080
# kholo: http://localhost:8080/web/index.html
```

## Test — asli Chromium

```bash
node web/test_browser.js
```

## Kya hai

| file | kya |
|---|---|
| `infer.js` | forward pass, pure JS — `modern.py` ka port |
| `index.html` | UI — prompt, tokens, temperature, output |
| `model.json` | weights (base64) + config + vocab |
| `test_browser.js` | Chromium test — 7 assertion |

## Naapa — Python se exact match

```
py argmax: 266  |  js argmax: 266  |  match: true
max logit diff: 0.000001  (float32 precision)
```

**Yeh parity test sabse zaroori hai.** Agar JS forward pass Python se
match na kare to browser ka output galat hoga — chahe UI kitna accha ho.

## 3 asli bug jo banate waqt mile

### 1. Sirf last token ka x update ho raha tha

```js
// GALAT: sirf x[tq] update
for (let i = 0; i < d; i++) x[tq][i] += ao[i];
```

Python **saare positions** ka x update karta hai. Agli layer ki K/V
saare positions se aati hai — unka x purana reh jaata tha.

**Naapa:** py argmax 266 vs js argmax 284, logit diff **4.23**

**Fix:** har layer me saare positions update karo.

### 2. `h @ W` vs `W @ h`

```js
// GALAT
matmulVec(w, rows, cols, h)   // = W @ h
```

Python `h @ wq` karta hai — **vector times matrix**, jo non-symmetric
matrix me `W @ h` se **alag** hai.

**Naapa:** q_pre_rope py `[-2.92, -0.65, ...]` vs js `[1.56, -1.42, ...]`

**Fix:** `vecMat(x, w, rows, cols)` — `out[j] = Σ_i x[i] * W[i][j]`

### 3. ByteLevel BPE vocab galat decode ho raha tha

HF tokenizer ka `get_vocab()` **ByteLevel** representation deta hai —
`Ġ` = space, `à¤¹` = UTF-8 bytes for `ह`. Direct `.encode('utf-8')` karne
se galat bytes milte hain.

**Naapa:** `decode([266])` = `"Ġà¤¹"` (garbage)

**Fix:** ByteLevel ka **inverse mapping** (GPT-2 ka `bytes_to_unicode`
ka ulta). Ab `decode([266])` = `" ह"`.

## Naapa — browser

```
model: 189,248 params · 0.97 MB
load:  ~200 ms
15 tokens: 177 ms  (85 tok/s)
output: सीखनाीन वी करता हाजी है। दो।
```

## Kya abhi bhi nahi

| cheez | halat |
|---|---|
| **KV cache browser me** | nahi — har token par poora recompute (isliye 177 ms) |
| **Web Worker** | nahi — main thread par (UI block hota hai) |
| **WebGPU** | nahi |
| **file:// support** | nahi — HTTP server chahiye (CORS) |
| **Streaming output** | nahi — ek saath aata hai |
