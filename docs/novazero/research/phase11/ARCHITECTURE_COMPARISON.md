# Phase 11 architecture comparison

## Current foundation

NovaZero uses a sparse half-king feature transformer (`EmbeddingBag` over 41,601
features), clipped dense layers, a WDL head (optionally 2-4 phase/material experts
with optional gating), and a 1,858-action Lc0-compatible policy head. The exported
H32 Phase 5 model and H64 Phase 9/10 models are evaluated natively in C++.

Measured on this CPU host (16 cores, no CUDA):

| Model | Approx. evaluated schemas | 6000-node mean nps | 100-ms mean nps | Mean depth at 6000 nodes |
|---|---:|---:|---:|---:|
| Phase 5 H32 | release primary | 1.45M | 1.48M | 3.03 |
| gate_draw05 H64 | 2 experts, gate | 1.10M | 1.05M | 2.67 |
| T=0.5 H64 | 2 experts, gate | 1.13M | 1.09M | 2.70 |
| T=4.0 H64 | 2 experts, gate | 1.16M | 1.10M | 2.70 |

The H64/gated models deliver more capacity but reduce fixed-time nodes by ~25-30%.
At 100 ms Phase 5 reaches 147.8k nodes and depth 6.0; H64 reaches ~105-110k nodes
and depth 6.1-6.3. Any architecture change must be judged at fixed time, not only
fixed nodes.

## Families considered

| Family | Params / data | CPU inference | Incremental update | Search fit | Evidence / decision |
|---|---|---|---|---|---|
| Sparse NNUE-style half-king (current) | ~1.4M-5.6M params; 400k positions available | ~1-1.5M evals/s single thread | Excellent; additive feature updates feasible | Direct leaf eval, low latency | **Keep as primary CPU family**; matches Stockfish NNUE sparsity/latency principles |
| Residual / deeper MLP | 2x-10x params; needs more data | Moderate; dense layers slower | Partial (accumulator only first layer) | Good if latency budget allows | Candidate after width/data study; not justified by current CE alone |
| Convolutional board nets | 5M-30M; 100k+ games useful | Poor without batching; ~10-100x slower | No simple incremental update | Requires batched leaf eval or search redesign | **Reject for CPU search phase 11**; revisit with GPU batching/quantization |
| Transformer / attention board | 10M-100M; large GM corpus | Very poor at 1M evals/s | No | MCTS/root-only policy possible | **Reject as leaf evaluator now**; possible offline policy teacher/distillation source |
| Sparse embedding + MoE / phase experts | Base + experts; data per expert matters | Good if expert routing is cheap; hard experts do not pay full compute | Yes | Good; Phase 9 showed draw weighting dominated gating | Keep experts experimental; measure ablation before promotion |
| Multi-head policy/WDL/value/auxiliary | cheap extra heads | Good | Yes | Policy ordering + human style; auxiliary tactical/phase labels may help | **Recommended next engineering target**: isolated heads with separate metrics |
| Distillation large teacher -> sparse student | needs teacher outputs / GPU | Student same as NNUE | Same | Good | Promising CPU path once teacher supervision is permitted and available; must label as engine supervision, not human GM |

## Key technical observations

1. Stockfish NNUE documentation emphasizes three principles: sparse non-zero
   inputs (~0.1% order), small input deltas for incremental updates, and simple
   low-precision layers for CPU throughput (official Stockfish NNUE docs and
   `nnue_accumulator.h`). NovaZero's current embedding sum is a CPU-friendly
   analogue, but the Python/native feature pipeline is not yet using incremental
   accumulator updates during search; the C++ searcher recomputes the accumulator
   per leaf.
2. Phase 11 diagnostics show the calibration axis is separate from architecture:
   scaling WDL logits changes val CE from 1.4505 (T=0.5) to 1.0657 (T=4.0) without
   changing the policy head at all. Policy top-1 agreement stays identical across
   T=0.5/1.0/4.0 (0.1638 on gm_v3_test), confirming temperature only moves WDL
   confidence, not move preference.
3. The policy-head argmax is objectively weak without search (mean 414.8-782.4 cp
   loss vs Stockfish depth 10 on 32 frozen positions, while human-top moves lose
   9.3 cp). Architecture work should not claim playing strength from policy CE or
   human top-1 alone.
4. The H32/H64 speed difference is large enough to explain part of the 100 ms
   regression. A future H64 candidate must either improve fixed-time throughput or
   show a fixed-node quality gain large enough to offset the lost nodes.

## Recommended order of work

1. Keep SW-only/H32 or sparse H64 as the CPU baseline; add search-time incremental
   accumulator reuse and profile before widening.
2. Add separate auxiliary heads (tactical/phase/legality) only with controlled
   ablations and memory/latency budgets.
3. Build a small H64-vs-H32 matched-speed experiment (equal time and equal nodes)
   before promoting gated experts.
4. Treat transformer/conv/teacher-student architectures as future research: they
   need a stated compute budget and a distillation contract into a sparse student.

## References

- Stockfish NNUE documentation: https://official-stockfish.github.io/docs/nnue-pytorch-wiki/docs/nnue.html
- Stockfish accumulator source: https://github.com/official-stockfish/Stockfish/blob/master/src/nnue/nnue_accumulator.h
- Maia / Maia-2 human decision modeling: https://arxiv.org/abs/2006.01855 and https://arxiv.org/abs/2409.20553
