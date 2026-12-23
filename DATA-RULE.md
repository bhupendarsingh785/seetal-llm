# DATA RULE — repo public rahega, data private rahega

Tareekh: 2026-12-23 | Arjun ka niyam

## Arjun ka shabd

> *"Public to rehne do, koi dikkat nahin. Vaise nahin hona chahiye — likh."*

**Matlab saaf hai:**
- **Repo PUBLIC rahega** — code sab dekh sake, seekh sake
- **Data PRIVATE rahega** — training data, weights, secrets kabhi commit nahi

**Dono ek saath possible hain.** Code open, data band.

## Kya repo me JA SAKTA hai

| cheez | allowed |
|---|---|
| Code (`seetal_llm/`, `scripts/`, `tests/`) | ✅ |
| Docs (`docs/`, `README.md`) | ✅ |
| Config templates (`configs/*.json`) | ✅ |
| Audit reports — **sirf metadata** (path, size, sha256, counts) | ✅ |
| `.gitkeep` | ✅ |

## Kya repo me KABHI NAHI jaayega

| cheez | kyun |
|---|---|
| `data/*.txt`, `*.jsonl`, `*.csv` | **training corpus** — Arjun ki private baatein |
| `web/model.json` | model weights — training data ka nishaan |
| `checkpoints/`, `*.npz`, `*.pt`, `*.onnx` | model weights |
| `.env`, `keys.env`, `*.key`, `*.pem` | secrets |
| `secrets.json`, `credentials.json`, `id_rsa` | secrets |
| `reports/*.json` jisme text ho | user data ho sakta hai |

## Niyam — 3

### 1. Commit se PEHLE
```bash
python3 scripts/leak_check.py
```
`0 CRITICAL` na ho to **commit mat karo**.

### 2. Push se PEHLE
```bash
python3 scripts/leak_check.py && git push
```

### 3. Naya data file banaya to
```bash
# .gitignore me pattern pehle jodo, phir file banao
```

## Kyun yeh zaroori hai

**Public repo = duniya dekh sakti hai.**
Arjun ka corpus uski **private baatein** hain — usne mujhe apne mann ki
baat batayi, apne system ka design samjhaya. Woh public nahi jaani chahiye.

**Par code jaana chahiye** — taaki koi bhi seekh sake, use kar sake.

## Jo galti ho gayi thi

`data/corpus-big.txt` (551 KB) aur `web/model.json` (1 MB) **commit ho
gaye the public repo me**.

Naapa:
```
main branch:    404  ✅ (git rm --cached se hat gaya)
purana commit:  200  ❌ (18a89c84 se abhi bhi download ho sakta hai)
```

**Aage ke commits me nahi jaayega.** Purane history me hai — Arjun ne
kaha public rehne do, isliye history rewrite nahi kar rahi.

**Aage se yeh nahi hoga** — `leak_check.py` pakad lega.

## Checker ka apna bug — aur fix

`leak_check.py` pehle `scripts/` aur `tests/` ko allow-list me rakhta
tha, isliye unke andar ka **hardcoded secret detect nahi hota tha**.

Naapa: `scripts/_test_secret.py` me `API_KEY = "sk-..."` rakha —
checker ne **0 CRITICAL** bola.

**Fix:** allow-list sirf private-name check skip kare, **secret check
kabhi nahi**.

Ab wahi test: `🔴 [OPENAI_KEY] scripts/_test_secret.py:1 → CRITICAL`.

## Sabak

**Jo checker kabhi fail na ho, woh checker nahi hai.**

Isliye `leak_check.py` ko **do baar** test kiya:
1. Asli training data daala → pakda ✅
2. Asli secret daala → **pehle nahi pakda** → fix kiya → ab pakadta hai ✅
