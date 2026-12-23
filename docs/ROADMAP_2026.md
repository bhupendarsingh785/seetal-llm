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

## Milestone 2 — scalable dense backend (PLANNED)
- [ ] New PyTorch backend separate from NumPy reference.
- [ ] Forward/backward parity tests on tiny models.
- [ ] BF16 and FP32 numerical tests; FP8 only on supported hardware.
- [ ] FlashAttention/FlexAttention backend with fallback.
- [ ] FSDP2/DDP first; TP/PP/CP only when scale requires them.
- [ ] Activation checkpointing and memory profiling.
- [ ] Distributed checkpoint save/load and fault-injection resume test.
- [ ] Data loader with deterministic sharding, packing and worker seeding.
- [ ] Validation every N tokens; early stopping is not a substitute for scaling analysis.

Acceptance: loss convergence reproducible across at least two seeds; interrupted run resumes to numerically consistent state; no silent sample duplication or skipped shards.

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

## Milestone 5 — serving (PLANNED)
- [ ] vLLM integration for supported model architecture.
- [ ] KV cache, paged attention, batching, prefix caching and streaming.
- [ ] Quantized variants with quality/performance comparison.
- [ ] Load, latency, throughput and memory tests at concurrency levels.
- [ ] API authentication, rate limiting, audit, monitoring and rollback.

## Milestone 6 — MoE and hybrid long context (RESEARCH / PLANNED)
- [ ] Dense baseline first.
- [ ] Gated DeltaNet + attention hybrid ablation.
- [ ] Sparse attention/indexer retrieval-recall ablation.
- [ ] MoE routing and expert-parallel prototype.
- [ ] Compare matched active FLOPs, total FLOPs, data, wall-clock and quality.
- [ ] Retain only changes with measurable, reproducible benefit.

## Milestone 7 — multimodal (PLANNED)
- [ ] Vision encoder + OCR/grounding benchmarks.
- [ ] Audio perception/speech tasks.
- [ ] Video temporal and audio-video synchronization tasks.
- [ ] Multimodal alignment data rights and consent controls.
- [ ] Joint model vs modular expert architecture ablation.

## Required release gate
A model is not `READY` because it trains or generates text. Release only after reproducible benchmark, safety, licensing, inference, model-card and rollback checks.
