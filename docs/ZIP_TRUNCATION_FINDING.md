# v0.4.0 ZIP — TRUNCATED tha (asli problem)

Tareekh: 2026-12-23 | Source level: A (byte-level naapa)

## Kya hua

Arjun: *"Check karna acchi se deep research kar lena, koi dikkat ya
problem nahi honi chahiye."*

**Problem mili — ZIP corrupt tha.**

## Byte-level diagnosis

```
size:            48,393 bytes
first 4 bytes:   504b0304        ← valid ZIP local header
EOCD (PK\x05\x06): -1            ← GAYAB
local headers:   28
```

**End-of-Central-Directory record hi nahi hai.** ZIP banate waqt
**beech me kat gaya** — central directory likhne se pehle.

## Recovery

Manual ZIP parser likha — local headers se data nikala:

```
entries found: 28 | recovered: 21 | bad: 7
```

7 "bad" = directory entries (asli loss nahi).

## Kya MISSING tha

| file | halat |
|---|---|
| `seetal_llm/cli.py` | **MISSING** |
| `seetal_llm/model.py` | **MISSING** |
| `seetal_llm/modern.py` | **MISSING** |
| `seetal_llm/train.py` | **MISSING** |
| `seetal_llm/generate.py` | **MISSING** |
| `seetal_llm/tokenizer.py` | **MISSING** |
| `seetal_llm/checkpoint.py` | **MISSING** |
| `seetal_llm/data.py` | **MISSING** |
| `seetal_llm/evaluate.py` | **MISSING** |
| `scripts/audit_corpus.py` | **MISSING** |
| `pyproject.toml` | **MISSING** |
| `.github/workflows/tests.yml` | **MISSING** |
| `data/corpus-big.txt` | **TRUNCATED (0 bytes)** |

**Poora `seetal_llm/` package hi nahi tha.**

## Docs kya kehti hain — par code nahi

`docs/SCALE_STACK_V0.4.md` me likha hai:
- `torch_model.py` — PyTorch native, MoE, linear attention
- `moe.py` — top-k routing
- `hybrid_attention.py` — global SDPA + linear
- `distributed/train.py` — DDP, FSDP2, BF16
- `serving/paged_kv.py` — KV cache
- `multimodal/` — image, audio, video

**Inme se ek bhi file ZIP me nahi thi.**

Docs **honest** hain ("not a trained frontier model, not a validated
multi-node production stack") — par **code gayab**.

## Doosra problem — torch is sandbox me chalta hi nahi

```
ImportError: libtorch_cpu.so: failed to map segment from shared object
```

`libtorch_cpu.so` = **448 MB**. Sandbox me 1.99 GB RAM, ~1.4 GB available.
Map nahi hota.

**Matlab:** v0.4 ka scale stack (jo PyTorch chahta hai) **yahan chal hi
nahi sakta** — ZIP sahi hota to bhi.

## Test guard me asli bug

```python
TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
```

`find_spec` **True** deta hai jab torch *installed* ho — chahe woh
*load* na ho. Is sandbox me torch installed hai par broken hai, isliye
guard pass ho jaata tha aur **21 test ERROR** dete the.

**Fix:** asli `import torch` try karo, sirf spec nahi.

Aur `find_spec('seetal_llm.serving.paged_kv')` **khud raise** karta hai
jab parent module na ho — usse bhi wrap kiya.

## Kya salvage hua (adopt kiya)

| cheez | kya |
|---|---|
| `docs/SCALE_STACK_V0.4.md` | scale plan — honest |
| `configs/*.json` (5) | model shapes — `EXPERIMENTAL_TEMPLATE_NOT_A_FRONTIER_RECIPE` |
| `requirements-scale.txt` | PyTorch deps |
| `reports/v0.4.0_validation.json` | 66 test passed (unke env me) |
| `tests/test_scale_stack.py` | guards ke saath |

## Nateeja

```
73 test: OK (21 skipped — modules ZIP me nahi the)
core training: chalta hai (loss 5.76 -> 4.14)
```

**v0.3.1 hi kaam karne wala base hai.** v0.4 ka code nahi mila.

## Sabak

**"ZIP aa gaya" ka matlab "code aa gaya" nahi.**

Byte-level check kiya — EOCD missing tha. Bina us check ke main sochti
ki v0.4 me bada upgrade hai, jabki **source hi nahi tha**.

**Aur: docs me likha hona proof nahi hai ki code hai.**
