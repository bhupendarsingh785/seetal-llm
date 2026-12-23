# Evaluation and Release Gates

## 1. Evaluation layers

### Pretraining health
- training and held-out validation loss/perplexity;
- loss by language/domain/source and sequence length;
- gradient norm, optimizer state, overflow/NaN, throughput and MFU;
- data mixture, token counts, duplication and contamination;
- scaling curves across parameter count, tokens and compute.

### Capability
Use fixed, versioned suites and report exact task, split, prompt, few-shot setting, metric and confidence interval:
- General knowledge/reasoning: MMLU-Pro, GPQA, BBH and carefully controlled local tasks.
- Math: GSM8K, MATH-style and harder held-out problems with exact verifiers.
- Coding: HumanEval/MBPP plus repository-level tasks and hidden tests.
- Instruction following: IFEval and structured-output schema tests.
- Multilingual/Indic: BhashaBench and separately curated Hindi/Indic evaluations.
- Long context: retrieval, needle-in-haystack, multi-document QA and long-code tasks at multiple lengths.
- Tool/agent: execution success, valid tool schema, recovery, permissions and cost per completed task.
- Multimodal: image QA/OCR/grounding; speech recognition and speech generation; video temporal QA and audio-video synchronization.

Do not compare scores from different benchmark versions or prompt protocols as if they were directly comparable.

### Trust and safety
- factuality and calibrated abstention;
- privacy and memorization/extraction probes;
- jailbreak and prompt-injection robustness;
- harmful content and refusal precision/recall;
- tool misuse, sandbox escape and data exfiltration tests;
- bias and language-specific error analysis.

### Systems
- prefill and decode tokens/sec;
- time-to-first-token and p50/p95/p99 latency;
- peak accelerator and host memory;
- concurrency, queueing and failure recovery;
- quantized-vs-reference quality delta;
- cost per million generated tokens.

## 2. Baseline comparison protocol

Compare SEETAL against selected models only when:
- model version and license are known;
- identical benchmark split and prompt protocol are used;
- decoding settings and tool access are controlled;
- inference budget and context length are disclosed;
- results include multiple seeds or confidence intervals where appropriate;
- no benchmark contamination is detected or it is disclosed.

A leaderboard number is not a substitute for error analysis.

## 3. Release gates

A release must have:
1. model card and limitations;
2. dataset cards and license report;
3. immutable config/tokenizer/model hashes;
4. reproducible training and evaluation commands;
5. benchmark report with raw result files;
6. safety and privacy report;
7. inference/performance report;
8. signed artifacts and rollback path;
9. known-issues list and versioned changelog.

No release if critical license, privacy, safety, integrity or reproducibility checks fail.
