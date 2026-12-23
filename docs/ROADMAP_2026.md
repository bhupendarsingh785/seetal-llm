# SEETAL LLM — Implementation Roadmap

Status vocabulary: `DONE` means code exists and the named tests pass; `PARTIAL` means a prototype exists; `PLANNED` means not implemented in this ZIP; `BLOCKED` means required compute/data/access is unavailable.

## Milestone 0 — audited baseline
- [x] Inspect ZIP structure and current code.
- [x] Run original tests: 39/39 passed in the audit environment.
- [x] Add deterministic validation-loss helper.
- [x] Add safe NPZ checkpoint including Adam moments and optimizer step.
- [x] Add corpus audit and license-aware JSONL exact-dedup helper.
- [ ] Validate historical README training metrics against a clean reproducible run.
- [ ] Record full environment lock and CI result on target GitHub runner.

## Milestone 1 — data foundation (PLANNED)
- [ ] Build a source registry: URL/DOI, publisher, owner, access date, license, terms, language, domain, checksum and allowed purpose.
- [ ] Separate raw, extracted, normalized, deduplicated, filtered, tokenized and packed data.
- [ ] Use exact and near-duplicate detection; deduplicate before document-level splitting.
- [ ] Detect benchmark contamination against held-out evaluation sets.
- [ ] PII, secrets, malware, prompt-injection and low-quality-content filters.
- [ ] Human review queue for ambiguous licenses and high-impact data.
- [ ] Hindi + English + other Indic language mixture with script/language tags and domain balancing.
- [ ] Dataset cards and token-count/quality dashboards.

Acceptance: 100% of admitted samples carry source and rights metadata; zero train/eval overlap under configured exact and near-dedup checks; sampled human audit passes the published threshold.

## Milestone 2 — scalable dense backend (PARTIAL)
- [x] New PyTorch backend separate from NumPy reference.
- [x] Tiny-model forward/backward and cache parity tests.
- [x] CPU FP32 tests; CUDA BF16/FP16 numerical tests remain unverified.
- [ ] FlashAttention/FlexAttention backend with correctness fallback.
- [x] DDP and FSDP2 `fully_shard` reference trainer.
- [ ] Block-wise FSDP2, TP/PP/CP/EP, activation checkpointing and GPU memory profiling.
- [x] DDP checkpoint and FSDP2 distributed checkpoint save/resume smoke tests.
- [x] Config-driven `.npy` token dataset with `DistributedSampler`.
- [ ] Packed sequences, deterministic worker state, validation during PyTorch training and fault-injection recovery.

Acceptance: NOT MET. Only CPU/Gloo two-process smoke was run; no multi-GPU or multi-node acceptance evidence.


## Milestone 3 — tokenizer and text pretraining (PLANNED)
- [ ] Benchmark byte-level BPE and Unigram/SentencePiece alternatives on Hindi/Indic/English/code.
- [ ] Measure fertility (tokens per byte/character), round-trip, Unicode safety and rare-script coverage.
- [ ] Freeze tokenizer before large-scale pretraining; version it immutably.
- [ ] Run small scaling experiments before committing to a large parameter count.
- [ ] Record tokens seen, unique tokens, data mixture, FLOPs estimate, throughput and validation curves.

Acceptance: no unexplained tokenizer corruption; held-out perplexity and downstream results improve over the prior baseline.

## Milestone 4 — instruction and reasoning (PLANNED)
- [ ] Chat template and strict role/message serialization.
- [ ] SFT data curation and exact prompt/answer masking.
- [ ] Tool-call schema and parser tests.
- [ ] DPO or KTO only with valid preference pairs.
- [ ] GRPO/RLVR only with reliable math/code/tool verifiers and reward-hacking tests.
- [ ] Separate reasoning budget and normal response mode.
- [ ] Refusal, jailbreak, privacy and prompt-injection evaluation.

Acceptance: instruction-following and tool-use gains on held-out tests without unacceptable regressions in factuality, safety or multilingual performance.

## Milestone 5 — serving (PARTIAL)
- [x] Native incremental GQA K/V + recurrent linear-attention cache with full-forward parity test.
- [x] vLLM OpenAI-compatible server launcher for architectures already supported by vLLM.
- [x] CPU paged-block allocator reference with prefix reuse/eviction tests.
- [ ] Register the custom SEETAL architecture with Transformers and vLLM.
- [ ] GPU paged attention, streaming, continuous batching, quantized variants and production load/latency/memory tests.
- [ ] API authentication, rate limiting, audit, monitoring and rollback.

Acceptance: NOT MET. vLLM runtime and GPU serving were not tested.

## Milestone 6 — MoE and hybrid long context (PARTIAL RESEARCH PROTOTYPES)
- [x] Small dense/hybrid baseline implementation retained.
- [x] Causal positive-feature linear-attention + GQA global-attention hybrid prototype.
- [x] Top-k MoE with router auxiliary loss and expert dispatch correctness tests.
- [ ] Reproduce/ablate Gated DeltaNet, auxiliary-loss-free balancing and expert-parallel dispatch.
- [ ] Sparse attention/indexer retrieval-recall ablation.
- [ ] Compare matched active FLOPs, total FLOPs, data, wall-clock and quality.
- [ ] Retain only changes with measurable, reproducible benefit.

Acceptance: NOT MET. No large-scale quality/performance comparison has been run.

## Milestone 7 — multimodal (PARTIAL UNTRAINED ENCODERS)
- [x] Image patch encoder, log-mel audio front-end/token encoder and video frame/temporal encoder.
- [x] TorchCodec 1.x optional media-reader adapter.
- [ ] Pretrained/finetuned encoders, OCR/grounding, ASR/TTS, audio generation and video understanding.
- [ ] Audio-video timestamp synchronization and aligned multimodal training.
- [ ] Multimodal data rights and voice/identity consent controls.
- [ ] Joint model vs modular expert architecture ablation.

Acceptance: NOT MET. Shape/gradient tests only; no real media benchmark or alignment training.

## Required release gate
A model is not `READY` because it trains or generates text. Release only after reproducible benchmark, safety, licensing, inference, model-card and rollback checks.
