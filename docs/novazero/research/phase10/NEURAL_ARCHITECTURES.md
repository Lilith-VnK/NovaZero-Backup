# Phase 10 — Neural architecture research and evidence

Date: 2026-12-19.

## Current NovaZero models (verified from exports and Phase 9 tables)

| Model | Features | Trunk | Params (WDL evaluator) | Export | v4 top1 / CE / ECE | GM top1 / CE / ECE |
|---|---|---:|---:|---:|---|---|
| Phase 5 official (primary h32) | 41,601 | 32→64 | 1,452,384 | 5.82 MB | .5344/.9116/.0349 | .2938/1.3445/.2327 |
| Phase 5 secondary (h64) | 41,601 | 64→64 | 2,785,664 | 11.15 MB | — | — |
| Phase 7 candidate | 41,600 | 64→64 | 2,785,664 | 11.15 MB | .5467/.9096/.0362 | .3380/1.2840/.2239 |
| p9_shared | 41,600 | 64→64 | 2,785,664 | 11.15 MB | .5112/.9608/.0217 | .3819/1.1299/.1040 |
| p9_phase2 | 41,600 | 64→64 + 2 heads | 2,785,856 | 11.15 MB | .5068/.9620/.0341 | .4030/1.1156/.0613 |
| p9_piece4 | 41,600 | 64→64 + 4 heads | 2,786,240 | 11.16 MB | .5088/.9657/.0656 | .3919/1.1151/.0516 |
| p9_gate | 41,600 | 64→64 + 2 heads + soft gate | 2,785,856 | 11.15 MB | .5134/.9573/.0319 | .3856/1.1209/.0845 |
| p9_gate_draw05 | 41,600 | same, draw-weighted | 2,785,856 | 11.15 MB | .5398/.9163/.0481 | .3414/1.2769/.2156 |

Observations:

- Conditioning raised GM validation top-1 (p9_phase2 .4030, p9_gate .3856 vs p9_shared
  .3819) and lowered GM CE slightly, but did not translate into playing strength: in
  matched games at 100 ms `head_off` (shared vs gate) was +106.3 ± 75.0 Elo, and the
  Phase 9 best candidate failed its 100 ms confirmation.
- Draw labels are heavily under-predicted on GM positions: true draw rate .438, predicted
  .16–.29 across all models (`artifacts/phase9/neural_investigation*.json`). Temperature
  scaling improves CE/ECE but cannot fix missing draw mass; `T` was grid-capped at 2.50 in
  Phase 9's probe, while Phase 10's wider validation fit gives 1.02–4.77.
- Phase 9 stated endgame share was ≈0.9%; the audit shows union_v3 train is 9.09%
  endgame (material ≤22) and gm_broadcast_v3 is 14.6%. Endgame scarcity was overstated;
  the v4 slice (0.7%) is the endgame-poor source, not the union.
- Export-size cost is dominated by the wider hidden layer (Phase 5 5.8 MB → Phase 9
  11.15 MB), not the expert heads (a few hundred parameters). Latency microbenchmarks are
  noisy (~8% spread on identical architectures).

## Calibration / evaluation-scale experiment (E10-1)

Phase 7/8/9 reports showed validation-fitted-calibrated metrics, but the engine benchmarks
loaded raw exports; Phase 5 release weights have temperature baked in (h32 T=1.9127,
h64 T=2.0616). Phase 10 fits T on `union_v3` val through the deployment evaluator and
writes calibrated copies (`artifacts/phase10/calibration.json`, config
`configs/phase10_calibrate.yaml`):

| Model | union-val T | GM CE before → after | GM ECE before → after |
|---|---:|---|---|
| phase5_official | 4.7731 | 1.3445 → 1.1229 | .2327 → .0826 |
| phase7_candidate | 2.4993 | 1.2840 → 1.1221 | .2239 → .0937 |
| p9_shared | 1.2719 | 1.1299 → 1.1084 | .1040 → .0727 |
| p9_gate_draw05 | 2.5093 | 1.2769 → 1.1222 | .2156 → .0869 |

Matched-game result: calibrated `p9_gate_draw05` scored **−43.7 ± 37.1 Elo** at 6000
nodes versus Phase 5 (8-68-20), versus +58.5 ± 33.7 raw (20-72-4). Softening WDL hurt
playing strength at this budget; "uncalibrated exports" is not the explanation for
Phase 9's regression. Raw sharper evaluation is a candidate hypothesis for future scale
sweeps (below).

## External architecture evidence

- Stockfish's NNUE (nnue-pytorch README, https://github.com/official-stockfish/nnue-pytorch)
  is a sparse feature-transformer + small MLP trained with PyTorch and quantized for CPU
  SIMD; the full threats recipe requires 800+ GB storage, 16 GB RAM and 8 GB VRAM. NovaZero
  is 16-core CPU-only, 12 GB RAM, no GPU (`artifacts/phase10/audit.json`), so a 600-step
  CPU-scale model cannot compete with production-scale NNUE training by size alone.
- Lc0's transformer work (https://lczero.org/blog/2024/02/transformer-progress/) — the
  BT4 architecture accepted as Chessformer at ICLR 2026 — uses attention with policy/value
  MCTS and GPU self-play; adopting it requires GPU compute and a policy/value training
  loop NovaZero does not have.
- Maia-2 (https://arxiv.org/abs/2409.20553) uses skill-aware attention to model human play
  coherently across skill levels. This is relevant to Objective B (style/identity
  conditioning), not to replacing the strength evaluator.

## Decision for Phase 10

- Keep the sparse NNUE + native search for strength work. Do not add experts/MoE or
  enlarge the trunk without new data/evidence.
- Test evaluation-scale direction (sharpen vs soften) with controlled matched games before
  claiming gains; calibrating toward validation CE is not a strength intervention.
- Prioritize dataset quality/volume (GM v4 broadcast has 14.4% endgame and 267k train rows;
  union_v4 is not built yet) and training targets (draw calibration) over architecture size.
- For style, treat the style head as a separate skill-conditioned model; do not infer
  strength or GM identity from top-1 validation accuracy alone.
