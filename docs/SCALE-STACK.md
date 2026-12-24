# Scale stack — v0.4 ke khoye modules rebuild (24 Dec 2026)

v0.4 ZIP truncation me 6 module khoye the. Tests me unka poora API likha
tha — usi se rebuild kiya. **Ab 106 tests OK, 0 skipped** (pehle 12 skip).

## Kya bana

| module | kya | tests |
|---|---|---|
| `torch_model.py` | GroupedQueryAttention, SEETALForCausalLM, KV cache | 5 |
| `moe.py` | TopKMoE (router + load-balance aux loss) | 2 |
| `hybrid_attention.py` | CausalLinearAttention, HybridAttention | 3 |
| `serving/paged_kv.py` | PagedKVBlockManager (blocks, prefix cache) | 3 |
| `multimodal/encoders.py` | Image/Audio/Video encoders, Projector, Adapter | 2 |
| `multimodal/audio_features.py` | LogMelFeatureExtractor | — |
| `multimodal/media_io.py` | decode_audio (TorchCodec error) | 1 |
| `distributed/train.py` | train_loop + checkpoint/resume | 2 |
| `distributed/factory.py` | CausalTokenDataset, build_from_env | 3 |

## global_every — ab SACH ME use hota hai

Pehle param accept hota tha par ignore. Ab:
`layer_idx % global_every == 0` → GroupedQueryAttention (global),
warna → CausalLinearAttention (linear).

`SEETALForCausalLM(..., global_every=2, layers=4)`:
```
0 GQA  GroupedQueryAttention
1 linear CausalLinearAttention
2 GQA  GroupedQueryAttention
3 linear CausalLinearAttention
```

Cache dono kaam karta hai: GQA ka (k,v), linear ka (S,z) state.
Test: incremental cache == full forward (atol 2e-5).

## Training smoke test

`SEETALForCausalLM(16, dim=16, layers=2, global_every=2, num_experts=2)`
+ `train_loop` 60 step:
- loss **0.181**
- checkpoint `step-30.pt`, `step-60.pt`
- resume se loss **0.129**

## Chromium test

- `web/test_pages.js web index.html` → **1/1 page pass**
- `web/test_connection.js` → **OK** (file:// load, fetch, memory 10 MB)

## Jo upgrade NAHI hai (naapa)

| | kyun |
|---|---|
| SDPA | chhote tensor par dheema (61 vs 34 ms, 20x) |
| torch.compile | `InductorError: No working C++ compiler` |
| threads | nproc=1, `get_num_threads()=1` sahi |
