# Research and Engineering References (checked 2026-12-23)

These references inform design choices. They do not mean the corresponding capability is already implemented in SEETAL.

## Model architectures
- Qwen3-Next, hybrid Gated DeltaNet + gated attention, sparse MoE and multi-token prediction: https://qwen.ai/blog?id=4074cca80393150c248e508aa62983f9cb7d27cd
- Qwen3.8-Next architecture report (2026): https://model-cards.github.io/cards/qwen/qwen3.8-next-architecture-report.pdf
- DeepSeek-V3 technical report: https://arxiv.org/abs/2412.19437
- DeepSeek-V3.2 technical report: https://arxiv.org/abs/2512.02556
- Qwen3 technical report: https://arxiv.org/abs/2505.09388
- Emu3, unified multimodal next-token prediction, Nature 2026: https://www.nature.com/articles/s41586-025-10041-x

## Training frameworks
- PyTorch TorchTitan: https://github.com/pytorch/torchtitan
- NVIDIA Megatron Core: https://docs.nvidia.com/megatron/overview
- Hugging Face TRL (SFT, DPO, GRPO, reward modeling and distillation): https://huggingface.co/docs/trl/index

## Data engineering
- Hugging Face DataTrove: https://github.com/huggingface/datatrove
- Hugging Face tokenizers: https://huggingface.co/docs/tokenizers/index

## Inference
- vLLM documentation: https://docs.vllm.ai/en/latest/

## Evaluation
- EleutherAI lm-evaluation-harness: https://github.com/EleutherAI/lm-evaluation-harness
- Stanford HELM: https://crfm-helm.readthedocs.io/en/latest/
- BharatGen BhashaBench: https://github.com/Bharatgen-Tech/BhashaBench

## Reading notes
- Qwen3-Next motivates hybrid sequence mixing, sparse experts and multi-token prediction to improve long-context efficiency.
- DeepSeek-V3 demonstrates the combined role of MoE, latent attention, high-quality multi-trillion-token data, FP8 and distributed systems.
- DeepSeek-V3.2 describes sparse attention and scaled RL/tool-use training.
- TorchTitan offers a PyTorch-native path composing FSDP2, tensor, pipeline, context and expert parallelism.
- Megatron Core is a GPU-optimized building-block library for large-scale distributed training.
- vLLM provides production serving features including PagedAttention, continuous batching, prefix caching, quantization and speculative decoding.
- DataTrove provides modular extraction/filtering/deduplication pipelines.
- TRL provides SFT, DPO, GRPO, reward and distillation trainers.
- Benchmarks must be broad and versioned; use multiple metrics, languages and task families.

## v0.4.0 scale-stack references (reviewed 2026-12-23)

- PyTorch FSDP2 `fully_shard`: https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html
- PyTorch distributed overview: https://docs.pytorch.org/tutorials/distributed.html
- TorchTitan distributed parallelism (FSDP2, TP, PP, CP, EP): https://github.com/pytorch/torchtitan
- Qwen3-Next hybrid Gated DeltaNet + gated attention and sparse MoE design: https://qwen.ai/blog?id=4074cca80393150c248e508aa62983f9cb7d27cd
- DeepSeek-V3 report (DeepSeekMoE, MLA, load balancing, multi-token prediction): https://arxiv.org/abs/2412.19437
- vLLM optimization and chunked prefill: https://docs.vllm.ai/en/latest/configuration/optimization/
- vLLM hybrid KV cache manager: https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/
- TorchCodec 1.0 media layer: https://pytorch.org/blog/torchcodec-1-0-the-media-layer-of-pytorch/
- TorchCodec VideoDecoder: https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.decoders.VideoDecoder.html
- TorchCodec AudioDecoder: https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.decoders.AudioDecoder.html
- Hugging Face multimodal generation overview: https://huggingface.co/docs/transformers/main/tasks/any_to_any

The project implementations are intentionally described as research baselines where they differ from the published systems. Do not infer architectural equivalence from shared terms such as MoE, hybrid attention or KV cache.
