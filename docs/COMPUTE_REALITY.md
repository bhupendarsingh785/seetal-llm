# Compute Reality and Scale Planning

## 1. Reality check

The current ZIP has a 778K-parameter-scale experimental model in its historical README, a NumPy single-process trainer and roughly 551K characters in the larger bundled corpus. This is several orders of magnitude away from training a competitive frontier model.

A large model is not produced by creating folders or increasing `d_model`. It requires:
- many billions/trillions of quality-controlled training tokens;
- large accelerator clusters with high-bandwidth interconnect;
- distributed optimizer/activation state management;
- reliable data and checkpoint pipelines;
- extensive post-training and evaluation;
- production inference capacity.

As a reference point, DeepSeek-V3 reports 671B total / 37B active parameters, 14.8T pretraining tokens and millions of H800 GPU-hours. That is an illustration of scale, not a direct budget estimate for SEETAL.

## 2. What CPU can realistically do

CPU is useful for:
- repository engineering, data inspection and preprocessing;
- tokenizer experiments and small-model training;
- correctness tests and evaluation harness development;
- quantized small-model inference;
- orchestration and dataset manifests.

CPU-only hardware is not a realistic route to pretraining a frontier-scale 70B+ model from scratch in a practical timeframe.

## 3. Staged compute policy

| Stage | Model target | Compute policy | Decision gate |
|---|---|---|---|
| A | tiny debug model | CPU | correctness and tests |
| B | 10M–100M experiments | available CPU/GPU | data pipeline and convergence |
| C | 0.3B–1B dense | multi-GPU if available | held-out capability per compute |
| D | 3B–8B dense | multi-node GPU plan | scaling curves and funding |
| E | 14B+ or MoE | specialized distributed cluster | demonstrated ROI and operational team |
| F | frontier-scale | major sustained compute program | research, data, infrastructure and safety org |

These are engineering stages, not promised capability thresholds.

## 4. Before any expensive run

Estimate:
- model parameters and optimizer state memory;
- activation memory by sequence length and batch;
- global batch tokens and training token budget;
- total FLOPs and expected wall-clock;
- storage for datasets, checkpoints and replicas;
- network bandwidth and failure rate;
- inference cost for the intended serving traffic.

Run a short throughput/convergence pilot on the actual hardware. Never rent or buy infrastructure without explicit approval and a measured plan.
