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
