# SEETAL LLM v0.4.0 — Scale stack implementation notes

## Scope and honesty boundary

This release adds a PyTorch-native reference model/trainer and runnable correctness paths. It is not a trained frontier model, not a validated multi-node production stack, and not an implementation of Qwen3-Next or DeepSeek-V3. The included hybrid linear attention is a causal positive-feature linear-attention baseline, not Gated DeltaNet. The included top-k MoE is a correctness-oriented Python dispatch implementation, not a fused expert-parallel kernel or DeepSeek's auxiliary-loss-free routing.

## Implemented components

- `seetal_llm/torch_model.py`: RMSNorm, RoPE, GQA global-attention layers, alternating causal-linear-attention layers, SwiGLU, optional top-k MoE, tied token/output embeddings, incremental decode cache, greedy/temperature generation.
- `seetal_llm/moe.py`: sparse top-k routing, expert-only token dispatch, load-balancing auxiliary loss.
- `seetal_llm/hybrid_attention.py`: global SDPA / causal linear attention building block, plus recurrent state cache for incremental decode.
- `seetal_llm/distributed/train.py`: `torchrun` entry point, DDP, FSDP2 `fully_shard`, CUDA BF16/FP16 autocast, AdamW, clipping, rank-reduced metrics, rank-safe checkpointing and resume. FSDP2 checkpoints use Distributed Checkpoint (all ranks participate); DDP writes rank-0 model state.
- `seetal_llm/distributed/factory.py`: config-driven token-ID dataset, next-token input/target pairing, distributed sampler and model factory from `.npy` token IDs.
- `seetal_llm/serving/paged_kv.py`: deterministic CPU reference block allocator with prefix-key/refcount/eviction tests. This is not the production GPU KV kernel.
- `seetal_llm/serving/vllm_server.py`: launcher for vLLM's OpenAI-compatible serving engine, which supplies production paged KV management for architectures it supports.
- `seetal_llm/multimodal/`: image patch encoder, audio log-mel feature extractor + audio token encoder, video frame/temporal encoder, modality-ID fusion adapter into the shared decoder, optional TorchCodec readers.

## Distributed training

Install a PyTorch build matching the target CUDA/ROCm/CPU runtime. See <https://pytorch.org/get-started/locally/>.

Single process CPU/GPU smoke:

```bash
python -m seetal_llm.distributed.train \
  --factory scripts.smoke_factory:build --steps 10 \
  --parallelism none --precision fp32
```

Two or more GPU processes (DDP):

```bash
torchrun --standalone --nproc_per_node=2 -m seetal_llm.distributed.train \
  --factory your_package.data_factory:build --steps 1000 \
  --parallelism ddp --precision bf16
```

FSDP2:

```bash
torchrun --standalone --nproc_per_node=4 -m seetal_llm.distributed.train \
  --factory your_package.data_factory:build --steps 1000 \
  --parallelism fsdp2 --precision bf16
```

Using the included token-ID dataset factory:

```bash
export SEETAL_TOKEN_IDS=/path/to/your/licensed_token_ids.npy
export SEETAL_CONFIG=configs/scale-training.json
# This template is large; reduce dimensions/batch size to fit your hardware.
torchrun --standalone --nproc_per_node=2 -m seetal_llm.distributed.train \
  --factory seetal_llm.distributed.factory:build_from_env --steps 1000 \
  --parallelism fsdp2 --precision bf16 --checkpoint-dir checkpoints
```

Resume DDP from `checkpoints/step-100.pt`, or FSDP2 from its `checkpoints/step-100/` distributed-checkpoint directory:

```bash
torchrun --standalone --nproc_per_node=2 -m seetal_llm.distributed.train \
  --factory seetal_llm.distributed.factory:build_from_env --steps 2000 \
  --parallelism fsdp2 --precision bf16 --resume-from checkpoints/step-100
```

The factory must return `(model, train_loader)`. Batches with explicit `labels` use already-shifted next-token targets of the same `[B,T]` shape; batches without labels use the input sequence shifted internally. `seetal_llm.distributed.factory:build_from_env` reads `SEETAL_TOKEN_IDS` (a `.npy` integer array) and optional `SEETAL_CONFIG`. For multi-rank training, the factory uses `DistributedSampler`; the trainer advances its epoch. The reference trainer does not yet expose tensor parallel, pipeline parallel, context parallel, expert parallel, activation checkpointing, optimizer offload, or an elastic multi-node recovery policy. Use TorchTitan as the next integration target for those dimensions rather than hand-rolling collectives.

## MoE / hybrid model

Example:

```python
from seetal_llm.torch_model import SEETALForCausalLM
model = SEETALForCausalLM(
    vocab_size=32000, dim=1024, layers=24,
    heads=16, kv_heads=4, hidden=2736,
    global_every=4, num_experts=8, top_k=2,
    max_seq_len=4096,
)
logits, router_aux_loss = model(input_ids)
loss = next_token_loss(logits, labels) + router_aux_loss
```

The model uses GQA for global-attention layers and causal linear attention for other layers. `global_every=4` makes every fourth layer global. The linear path currently uses a simple ELU+1 feature map and prefix sums; it is asymptotically linear in sequence length but still has a Python reference implementation and should not be considered optimized. Benchmark recall, long-context retrieval, perplexity, throughput, memory and training stability against a pure GQA baseline before selecting it.

## KV cache and serving

`SEETALForCausalLM.forward_with_cache()` and `.generate()` provide a native incremental cache: global layers retain K/V tensors; linear layers retain recurrent sufficient statistics. A regression test checks cached decode logits against a full-sequence forward pass.

`PagedKVBlockManager` is only a CPU reference allocator to test ownership and prefix eviction. Production GPU paged attention is delegated to vLLM:

```bash
python -m seetal_llm.serving.vllm_server \
  --model <compatible-model-path-or-id> \
  --tensor-parallel-size 2 --enable-prefix-caching
```

Important: vLLM can only load architectures it supports or that have a compatible Transformers/vLLM integration. This custom SEETAL model is not yet registered as a vLLM architecture. Until that adapter exists, use vLLM to serve supported open-weight baselines; use native SEETAL cache for research inference. Do not claim production vLLM support for the custom model yet.

## Multimodal pipeline

- Images: `[B,C,H,W]` -> patch tokens.
- Audio: waveform `[B,samples]` -> `LogMelFeatureExtractor` -> `[B,n_mels,frames]` -> `AudioTokenEncoder`.
- Video: decoded `[B,T,C,H,W]` -> frame patches -> temporal Transformer -> tokens.
- `media_io.py` uses TorchCodec 1.x `VideoDecoder` / `AudioDecoder` if installed. The reader returns tensors; resize, normalization, temporal sampling, channel policy and alignment must be configured for the target dataset.

`MultimodalInputAdapter` projects image/audio/video tokens and concatenates them with text embeddings; `SEETALForCausalLM.forward(inputs_embeds=...)` accepts the fused sequence. These are randomly initialized encoders. They have no pretrained weights, no contrastive/alignment training, no speech recognition/ASR decoder, no TTS decoder, no audio generation, no image generation and no video generation. They are an architectural starting point only.

## Validation completed in this environment

- Unit/integration suite: 66 tests passed (CPU, PyTorch 2.10.0+cpu).
- Two-process CPU Gloo DDP smoke: 2 training steps completed.
- Two-process CPU Gloo FSDP2 smoke: 2 training steps completed.
- Two-process CPU Gloo FSDP2 checkpoint smoke: 100 steps completed and a distributed checkpoint directory with per-rank shard files was written.
- Two-process CPU Gloo FSDP2 resume smoke: resumed at step 100 and completed step 101.
- Incremental cached decode compared against full-sequence logits within tolerance.
- No CUDA GPU was available here. NCCL, multi-node networking, GPU BF16/FP16 throughput, CUDA memory, vLLM runtime, TorchCodec media decode and production multimodal training were not tested.

## Release gates before claiming production readiness

1. Real licensed multi-domain dataset manifest and leakage/contamination audit.
2. Deterministic multi-GPU training parity; restart/resume across worker failure.
3. FSDP2 block-wise sharding and TorchTitan integration for TP/PP/CP/EP.
4. Fused MoE dispatch and expert load/overflow metrics.
5. Hybrid-vs-dense long-context benchmark, retrieval recall and stability.
6. CUDA paged KV, prefix cache correctness, eviction under load, preemption and concurrency tests.
7. Transformers and vLLM model registration for SEETAL architecture.
8. Image/audio/video alignment training, modality-specific benchmarks and safety tests.
9. Load tests: TTFT, inter-token latency, tokens/sec, p50/p95/p99, memory and failure recovery.
10. Independent reproducibility review before public model release.
