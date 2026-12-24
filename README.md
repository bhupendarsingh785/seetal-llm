# SEETAL LLM

**Version 0.3.0 — research baseline + scale-up engineering foundation**

SEETAL LLM is an independent model research project. This repository currently contains a small NumPy decoder-only Transformer for learning and validating core mechanics, plus a new data-audit, evaluation and resumable-checkpoint layer. It is **not yet a frontier-scale model** and it does not currently contain a trained large language model.

## What exists in this ZIP

| Area | Verified repository state |
|---|---|
| Basic decoder-only Transformer | NumPy implementation with manual gradients |
| Modern small-model variant | RMSNorm, RoPE, SwiGLU and GQA |
| Tokenizer | Hugging Face `tokenizers` BPE when installed; scratch byte-BPE fallback |
| Training | Single-process NumPy Adam loop, gradient clipping, warmup/cosine schedule |
| Generation | Temperature, top-k and top-p sampling; no KV cache |
| Tests | 39 original tests plus v0.3.0 infrastructure tests |
| New v0.3.0 | Validation-loss helper, safe NPZ checkpoint with Adam state, corpus audit and licensed-JSONL exact-dedup utility |
| Not present yet | Distributed GPU pretraining, MoE, long-context kernels, SFT/RL pipeline, production serving, vision/audio/video encoders |

## Quick start

```bash
python -m pip install numpy tokenizers
python -m unittest discover -s tests -v

# Inspect the bundled corpora before considering any training use.
python scripts/audit_corpus.py data/corpus.txt data/corpus-big.txt

# Existing small-model demo:
python -m seetal_llm.cli train --data data/corpus.txt --steps 100
python -m seetal_llm.cli gen "नमस्ते" --tokens 30
```

## v2 — seetal-llm-2

Isi project ka **v2** (PyTorch-native: RoPE + GQA + SwiGLU + KV cache):
https://github.com/bhupendarsingh785/seetal-llm-2

`seetal_llm_2/bridge.py` is v1 ke weights se v2 "grow" karta hai
(zero-padding, function-preserving) — dono ek hi tokenizer aur ek hi
corpus par hain. Dekho `seetal-llm-2/docs/LINEAGE.md`.

## Open-source data (24 Dec 2026)

Training on public datasets — sources + license in `docs/OPEN-DATA.md`.

```bash
python scripts/build_open_corpus.py     # HF se download -> clean -> split
python scripts/train_open.py --steps 3000
```

| dataset | license | kitna |
|---|---|---|
| `mgks/hindi-text-corpus-24M-cleaned` (sample) | CC BY-NC 4.0 | 8,029 docs |
| `findnitai/english-to-hinglish` | Apache-2.0 | 60,000 sentences |

`data/corpus-open.txt` (6.26 MB train) + `data/corpus-open-val.txt` (718 KB).
**Data git me nahi jaata** — `data/*.txt` + `data/open-raw/` gitignored.
CC BY-NC = research/non-commercial; commercial use se pehle hatana hoga.

The corpus audit writes a JSON report and explicitly marks files **UNVERIFIED** until source and license provenance are supplied. It does not download, publish or approve data.

## Important data finding

The ZIP contains:
- `data/corpus.txt`: 1,294 characters.
- `data/corpus-big.txt`: 550,994 characters.

The larger file is a mixed conversational/specification-style text corpus, not a documented, licensed, deduplicated foundation-model dataset. Its contents include assistant-style responses and project specifications. Do not treat the README's historical training metrics as reproduced by this ZIP. A falling training loss on this small corpus is not evidence of broad language competence.

## Architecture decision

Keep two code paths deliberately separate:

1. **NumPy research path** — readable implementation for numerical checks, tiny experiments and CPU-only education.
2. **Scale training path (next milestone)** — PyTorch-native training built on a maintained distributed stack such as PyTorch TorchTitan; use NVIDIA Megatron Core where the hardware and engineering team justify its complexity. Do not try to scale the manual NumPy backward pass into a multi-node trainer.

Do not replace the small research implementation until a parity suite proves the replacement correct.

## Roadmap and engineering requirements

Read these before implementing scale:
- `docs/ARCHITECTURE_2026.md`
- `docs/ROADMAP_2026.md`
- `docs/DATA_GOVERNANCE.md`
- `docs/EVALUATION_AND_RELEASE_GATES.md`
- `docs/COMPUTE_REALITY.md`
- `docs/RESEARCH_REFERENCES.md`

Configuration templates are in `configs/`. They are planning examples, not validated training recipes.

## Reproducibility

Every experiment must record:
- source commit and dirty-tree state;
- exact model/config/tokenizer revision;
- dataset manifest, license, hashes and filtering pipeline version;
- seed, software versions, hardware, precision and parallelism;
- training tokens, steps, throughput, validation loss/perplexity and checkpoint hashes;
- evaluation harness version, task versions, prompt templates and raw outputs.

## License and data

The source code is Apache-2.0. This license does **not** grant rights to third-party text, model weights, datasets, images, audio or video included or later downloaded. Track those rights separately.
