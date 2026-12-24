# torch fix — `failed to map segment` ka asli karan (24 Dec 2026)

## Symptom

```python
import torch
# ImportError: libtorch_cpu.so: failed to map segment from shared object
```

## Asli karan — ulimit -v

```
ulimit -v   = 1536000 KB   (soft, 1.5 GB)
ulimit -Hv  = unlimited    (hard)
```

Torch ka **CUDA build** hai — libraries ~985 MB:
`libtorch_cuda.so` 496 MB · `libtorch_cpu.so` 428 MB · `libtorch_python.so` 33 MB

Virtual memory limit 1.5 GB → .so map nahi hota.

**Jo NAHI tha karan:**
- library kharab nahi — `ctypes.CDLL(libtorch_cpu.so)` = **OK**
- disk nahi — 23 GB free
- RAM nahi — 1.4 GB free

## Fix — Python ke shuru me limit raise

`sitecustomize.py` (user site-packages):

```python
import resource
soft, hard = resource.getrlimit(resource.RLIMIT_AS)
if hard == resource.RLIM_INFINITY or hard > soft:
    resource.setrlimit(resource.RLIMIT_AS, (hard, hard))
```

Ya shell me: `ulimit -v unlimited`

**Naapa:**
| | |
|---|---|
| pehle | ImportError |
| ab | `torch 2.15.0+cu132`, CUDA False (GPU nahi), tensor OK |
| nn.Linear + SGD 20 step | loss 0.0006 |
| threads | 1 |

## Torch on hone se kya khula

- **physics-intelligence v4**: 15/15 tests (pehle scipy map fail)
- **seetal-llm**: 3 module rebuild kiye —
  `torch_model.py` (GQA + SEETALForCausalLM), `moe.py` (TopKMoE),
  `hybrid_attention.py` (CausalLinearAttention + HybridAttention)
- 106 tests OK (skipped 12 — multimodal/distributed abhi nahi)

## Guards fix (test)

`TestMultimodal`, `TestDistributedTrainer`, `TestCausalTokenDataset` sirf
`TORCH_AVAILABLE` dekhte the. Torch on hote hi wo chale → ModuleNotFoundError.
Ab `MULTIMODAL_OK` / `DISTRIBUTED_OK` bhi chahiye.

---

## Upgrade — 2.15.0+cu132 -> 2.16.0+cpu (24 Dec 2026)

**Deep research:** PyPI ka Linux torch = CUDA build (~3 GB deps).
`torch.cuda.is_available()` False -> 2.4 GB CUDA bekaar.
CPU index wheel = 209 MB. `pip install torch --index-url https://download.pytorch.org/whl/cpu`

**Kiya:**
```
pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
pip uninstall -y nvidia-* triton cuda-*     # 4 GB free
```

| | pehle | ab |
|---|---|---|
| version | 2.15.0+cu132 | **2.16.0+cpu** |
| torch dir | 1.2 GB | **862 MB** |
| CUDA packages | 19 (4.0 GB) | **0** |
| import time | 4.65 s | **3.06 s** |
| disk free | 23 GB | **27 GB** |

**Tests:** seetal-llm 106 OK (skipped 12) · physics v4 15/15 · truth 12/12 SACH

## Upgrade — generate() me KV cache (5.9x)

Pehle `generate()` har token par POORA forward karta tha (O(T²)).
Ab `forward_with_cache` use karta hai.

| | |
|---|---|
| pehle (24 token) | 93.5 ms |
| ab (warmup ke baad) | 7.8–18.3 ms |
| speedup | **5.9x** |

## Jo upgrade NAHI hai (naapa)

- **SDPA** (`F.scaled_dot_product_attention`) — chhote tensor par **dheema**
  (61 ms vs manual 34 ms, 20x) → nahi lagaya.
- **torch.compile** — `InductorError: No working C++ compiler` → sandbox me nahi.
- **threads** — nproc=1, `get_num_threads()=1` sahi hai.

## Abhi bhi kami

- `seetal_llm.multimodal`, `seetal_llm.distributed`, `seetal_llm.serving`
  — v0.4 ZIP me khoye, abhi tak nahi bane (12 tests skipped).
- `global_every` param accept hota hai par torch_model me use nahi hota
  (sab layers GQA).
