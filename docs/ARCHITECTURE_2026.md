# SEETAL LLM — Target Architecture (2026)

## 1. Design objective

Build an independently controlled foundation-model family that can be measured against strong open and closed models. "Compete" is an evaluation target, not a guarantee. Capability comes from the combined system: model weights, high-quality licensed data, post-training, inference, tools, product engineering and sustained evaluation.

## 2. Two-track model strategy

### Track A — independent SEETAL weights
- Own tokenizer, architecture/configuration, pretraining corpus manifests, training runs, checkpoints and release artifacts.
- Start with a small dense model to validate the complete lifecycle.
- Scale only after the smaller model demonstrates stable convergence, held-out generalization, reproducibility and acceptable inference cost.
- Keep base, instruct, reasoning and multimodal checkpoints separately versioned.

### Track B — capability and research baseline
- Evaluate legally usable open-weight models as baselines and, where licenses permit, as teachers or adapters.
- Never merge third-party weights into SEETAL's independent model lineage without recording provenance and license compatibility.
- Distillation is permitted only when the teacher's license/terms and dataset rights allow it.

The two tracks must have separate model cards, weights, manifests and evaluation results.

## 3. Recommended model evolution

### Stage 0 — repository baseline (current v0.3.0)
Small NumPy implementation: RMSNorm + RoPE + SwiGLU + GQA. Retain for education and numerical regression tests.

### Stage 1 — PyTorch dense decoder
Implement a separate scalable backend with:
- Pre-normalized decoder blocks; RMSNorm.
- RoPE with explicit long-context scaling policy.
- SwiGLU MLP.
- GQA/MQA where supported by target hardware.
- Tied/untied embedding decision backed by ablation.
- Configurable vocab, context, layer count, hidden width and precision.
- FlashAttention/FlexAttention backend selection with a correctness fallback.
- KV-cache inference and paged/continuous batching through a serving runtime.
- Activation checkpointing, fused kernels, BF16/FP8 where hardware supports and numerical validation passes.

Do not assume that using a modern component automatically improves quality; run controlled ablations.

### Stage 2 — long-context efficiency
Prototype hybrid sequence mixing rather than committing prematurely:
- Global attention layers preserve exact token retrieval.
- Gated DeltaNet/other recurrent or linear-attention layers reduce long-sequence cost.
- Sparse attention/indexing is an experimental option with retrieval-recall tests.
- Evaluate on needle retrieval, multi-hop document QA, long code and long video transcript tasks.
- Measure memory, prefill/decode latency and quality at multiple context lengths.

Qwen3-Next describes a Gated DeltaNet + gated-attention hybrid and multi-token prediction; Qwen's later architecture report explores hybrid GDN/global attention and sparse attention. These are research directions to reproduce/ablate, not copy-paste guarantees.

### Stage 3 — sparse expert scaling
After dense training is stable:
- Add top-k expert routing, shared expert, capacity factor, router diagnostics and expert-parallel dispatch.
- Track token balance, expert utilization, overflow/drop rate, router entropy and all-to-all communication.
- Test load-balancing objectives and auxiliary-loss-free alternatives.
- Keep a dense fallback and compare quality at matched active FLOPs and total training budget.
- Do not build MoE first: routing and distributed communication add substantial failure modes.

### Stage 4 — post-training
A separate pipeline:
1. Continued pretraining only when domain adaptation is justified.
2. Supervised fine-tuning (SFT) with curated instruction data.
3. Preference optimization (DPO/KTO or equivalent) with provenance and quality controls.
4. Verifiable-reward RL (e.g. GRPO) for math, code, tool use and tasks with reliable automatic verifiers.
5. Safety tuning, refusal calibration, prompt-injection and tool-permission tests.
6. Regression and benchmark gates after every stage.

Never train hidden chain-of-thought indiscriminately. Store concise rationales, verifiable intermediate states or task traces only when lawful, useful and safe.

### Stage 5 — multimodal family
Do not claim a text-only model is multimodal. Build modality-specific encoders/decoders and train aligned interfaces:
- Vision: image encoder, patch/crop handling, high-resolution strategy, OCR and visual grounding.
- Audio: speech encoder/decoder, ASR, TTS, speaker/turn alignment and audio-text tasks.
- Video: timestamped frame sampling, temporal encoder, audio-video synchronization and event grounding.
- Shared multimodal sequence interface with modality IDs, timestamps and explicit task markers.
- Evaluate perception and generation independently; a vision-language chat model is not automatically a video generator.

A unified next-token multimodal objective is a credible research direction (e.g. Emu3), but compare it against a compositional encoder/decoder design for each modality.

## 4. Training systems architecture

```text
source registry
  -> rights/provenance gate
  -> extraction + language/domain identification
  -> quality filters + exact/near dedup + PII/security filters
  -> contamination screening + mixture weighting
  -> document-level train/validation/test split
  -> tokenizer training / tokenization / packing
  -> distributed pretraining
  -> async fault-tolerant checkpoints
  -> validation + scaling-law analysis
  -> SFT / preference / verifier-RL
  -> benchmark and safety gates
  -> model registry + signed release artifacts
  -> serving runtime + observability
```

Recommended engineering base:
- PyTorch TorchTitan for a readable PyTorch-native pretraining/post-training path with composable FSDP2, tensor, pipeline, context and expert parallelism.
- NVIDIA Megatron Core when multi-node NVIDIA training and advanced TP/PP/EP/CP/FP8 optimizations are required.
- vLLM for high-throughput inference features such as PagedAttention, continuous batching, prefix caching, quantization and speculative decoding.
- Hugging Face TRL for SFT, DPO, GRPO and distillation experiments, with pinned versions and reproducible recipes.

These are components to integrate and validate, not proof that SEETAL already supports them.

## 5. Inference and deployment

Separate:
- `serve/`: API server, auth, quotas, streaming and request validation.
- `runtime/`: model loading, scheduler, KV cache, batching and decoding.
- `quantization/`: calibrated FP8/INT8/INT4 or hardware-supported formats.
- `edge/`: smaller quantized models for CPU/mobile; never imply that a 70B+ model will run comfortably on a typical phone.
- `tools/`: sandboxed tool adapters with explicit allowlists, timeouts and audit logs.
- `observability/`: latency, tokens/sec, queue depth, memory, errors, cache hit rate and safety events.

## 6. Core invariants

- Every dataset row has provenance and rights status.
- Every model checkpoint maps to an immutable config and dataset manifest.
- Every training run can resume after interruption.
- Every evaluation has a held-out split and fixed task versions.
- Every release has a model card, limitations, license and reproducible benchmark report.
- No agent may execute arbitrary shell/network/file actions without scoped permission and audit.
