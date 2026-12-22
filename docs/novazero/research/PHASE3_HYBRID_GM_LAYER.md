# Phase 3 — Hybrid search and adaptive GM-style decision layer

Measured on this workspace: 4 CPU cores, no GPU, 2026-12-17. Raw numbers are in
`artifacts/phase3/ablation_phase3.json`, `artifacts/phase3/style/metrics.json`, and
`artifacts/phase3/human_dataset_manifest.json`.

## Decision summary (search/ranking role)

- Engine choice / index schema: native C++17 PVS alpha-beta + NNUE (half-king 40960 features,
  Lc0 1858 policy index) with optional Gumbel/PUCT root search; style heads are a PyTorch/numpy
  NLU-style MLP (`emb` 40961x64, `w1` 64x64, type head 5, human policy head 1858). No external
  vector database or hosted search service is used. The human-position search index is SQLite
  (`novazero/position_index.py`, `artifacts/phase3/human_index.sqlite`, 2,875 games /
  184,131 positions): `positions(position_id PK, game_id, ply, type_label, move_idx)` with
  `indexed_games` for idempotent incremental updates and keyset-cursor ranked move search.
- Human dataset index schema (`artifacts/phase3/human_dataset.npz`): `feats` uint16 [N,32]
  (pad 40960), `fens` S120, `move_idx` int16, `legal_offsets` int32 [N+1], `legal_idx` int16,
  `type_label` int8, `game_id` int32, `ply` int16, `split_id` int8. Extraction is deterministic
  (seed 1234), split by game id, idempotent on re-run: 2,875 games / 184,131 positions in 15 s;
  style training (8 epochs, 120k positions, CPU) takes 39 s. Freshness is a static CC0 snapshot,
  so the full reindex cost is ~55 s and re-running is cheap; no incremental update is needed.
- Ranking formula and boosts: search move ordering `TT > captures/promotions > killers/history
  + 4000 * policy_prior`; style selection
  `combined = style_scale * style_weight * log P_human(move) - risk_scale * risk_aversion * risk_norm`
  within the hard objective margin, where `risk_norm` is candidate-min-max-normalised
  `0.2 * WDL_entropy + 0.8 * min(1, 10 * ensemble_disagreement)`.
- Relevance metric / threshold (pre-registered for this phase): held-out human-move
  recall@1/3/5 and nDCG@5 on a judged query set of 1,500 test-split human positions. Gate:
  style head must beat the objective policy on recall@5 and nDCG@5, and hybrid selection must
  have 0 margin violations. Both gates are met (below).

## Human data (license audited)

`pgnmentor.com` stayed blocked (proxy 403) and the network approval card timed out, so Phase 3
uses **Lichess/standard-chess-games** on Hugging Face, 2024-01 shards 0-2, **CC0-1.0**.
Filter: both players Elo >= 2400, at least one titled player, BOT accounts excluded.
Result: 2,875 games / 184,131 positions; train 2,300 games (147,316 positions), val 288 games
(19,206), test 287 games (17,609). Position-type classes (rule-based labels):
opening 52,001; middlegame_quiet 70,486; middlegame_tactical 37,378; endgame_quiet 20,792;
endgame_tactical 3,474.

## Implemented components

1. **Neural policy ordering and candidate pruning (`native/search.hpp`, `native/api.cpp`).**
   At nodes up to `policy_max_ply`, the native NNUE policy head produces a softmax prior over
   legal moves; ordering adds `4000 * prior` (below captures/promotions, above killers/history).
   Candidate pruning (`policy_topk > 0`, `depth >= policy_prune_min_depth`,
   `ply <= policy_prune_max_ply`, non-check nodes) keeps all captures, promotions, the TT move
   and the top-k quiet moves by prior. Root exact-score refinement and per-root-move score
   output are exposed through `nz_search_ex` / `NZSearchOutput`.
2. **Gumbel/PUCT hybrid experiment (`native/mcts.hpp`, `nz_gumbel_search`).**
   `mode=1`: Gumbel root sampling with top-k, Gumbel noise on log-priors and sequential halving
   over forced root simulations (score `g + logit + normalised Q`). `mode=0`: PUCT root baseline.
3. **Uncertainty-aware evaluation (`native/search.hpp`, `nz_uncertainty_fen`).**
   WDL entropy `H(p)/log 3` and ensemble disagreement (total variation between primary and second
   NNUE WDL, loaded via `nz_init_nnue_second`) are exposed per position. In search they drive
   selective leaf extensions (at most `uncertainty_max_ext` per path up to
   `uncertainty_max_ply`) and root verification: extra plies `verify_extra_depth` when root
   entropy or disagreement crosses the configured thresholds.
4. **Style/condition heads (`novazero/human_data.py`, `novazero/style.py`).**
   `StyleNet` has a shared half-king feature transformer and two heads: 5-class position-type
   classifier and 1858-way human-GM move distribution (masked softmax over legal moves).
   Test: human-move top-1 20.66%, top-3 40.83%, recall@5 52.09%, nDCG@5 0.3693,
   CE 2.822 vs uniform-over-legal 3.257; position-type accuracy 71.16%, macro-F1 0.602.
5. **Risk-aware move selection with objective margin (`novazero/hybrid.py`).**
   `HybridEngine` searches root candidates, keeps only moves within `objective_margin_cp` of the
   best score, scores them with style log-probability minus conditioned risk (type-conditioned
   style/risk scales: tactical positions 0.5x style, 1.5x risk), and verifies the chosen move's
   exact objective score with an independent child search; if the verified loss exceeds the
   margin it falls back to the best objective move. Every result carries a human-readable
   explanation and the candidate table.
6. **Ablation matrix (`novazero/phase3_ablation.py`).**
   Components on/off measured for strength (8-game match vs baseline with colour-swapped
   openings, Elo ± stderr), latency/nodes/depth, human-move relevance (recall@k, nDCG@5) and
   style metrics.

## Judged-set relevance before / after (n = 1,500 test-split human positions)

| ranker | recall@1 | recall@3 | recall@5 | MRR | nDCG@5 | CE (uniform = 3.257) |
|---|---:|---:|---:|---:|---:|---:|
| objective policy (before) | 0.1613 | 0.3567 | 0.4713 | 0.3162 | 0.3202 | 2.952 |
| style head (after) | **0.2107** | **0.4293** | **0.5360** | **0.3677** | **0.3800** | **2.795** |

## Search component ablation (depth 3, 60 judged positions, 8-game match vs baseline)

| variant | Elo vs base ± stderr | W/L/D | human hit@1 | ms/move | nodes/move | depth | verify extra |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.0 ± 122.8 | 0/0/8 | 0.000 | 14.1 | 12,114 | 3.0 | 0.00 |
| policy_ordering | 0.0 ± 122.8 | 0/0/8 | 0.000 | 16.9 | 13,886 | 3.0 | 0.00 |
| policy_pruning_top6 | 0.0 ± 122.8 | 1/1/6 | 0.067 | 13.6 | 11,732 | 3.0 | 0.00 |
| uncertainty_ext | +88.7 ± 126.9 | 2/0/6 | 0.000 | 33.2 | 28,777 | 3.0 | 0.00 |
| root_verification | +88.7 ± 126.9 | 2/0/6 | 0.100 | 158.2 | 166,262 | 5.0 | 1.98 |
| all_search_hybrid | +190.8 ± 141.8 | 4/0/4 | 0.050 | 144.1 | 113,528 | 5.0 | 1.98 |

## Gumbel vs PUCT root search (32 sims, top-k 6, 60 judged positions)

| mode | ms/move | human hit@1 | AB agreement | visit entropy (norm) | Q of chosen |
|---|---:|---:|---:|---:|---:|
| PUCT | 0.302 | 0.067 | 0.100 | 0.811 | 0.006 |
| Gumbel | 0.329 | 0.133 | 0.050 | 0.413 | 0.001 |

8-game match: Gumbel 0.375 score vs PUCT, -88.7 ± 126.9 Elo (0 wins, 2 losses, 6 draws).

## Style selection ablation (40 judged positions, depth 3, margin verification on)

| variant | margin | human hit@1 | mean / max objective loss (cp) | margin violations | mean chosen style prob | ms/move |
|---|---:|---:|---:|---:|---:|---:|
| objective_only | 40 | 0.075 | 0.00 / 0 | 0 | 0.043 | 95.0 |
| style_margin | 40 | 0.050 | 12.18 / 36 | 0 | 0.265 | 99.4 |
| style_risk_aware | 40 | 0.025 | 11.35 / 36 | 0 | 0.262 | 100.1 |
| style_risk_aware_strict_margin | 20 | 0.000 | 6.20 / 19 | 0 | 0.224 | 96.5 |

Risk normalisation changed 2 of 12 sample moves versus style-only; the 40-position
human-hit sample is small (1-3 moves) and not a strength claim.

## Verdict and retention

- **Policy ordering alone: rejected/off by default.** No measurable strength change, +20%
  latency and +15% nodes at this evaluator scale (weak policy head).
- **Candidate pruning: neutral trade-off, off by default.** Same 50% match score, slightly fewer
  nodes (11.7k vs 12.1k) and marginally lower latency (13.6 vs 14.1 ms); lossy pruning risk
  outweighs the tiny gain until a stronger policy net is trained.
- **Uncertainty extension: retained as optional positive signal (off by default).** +88.7 Elo
  (2-0-6, ±126.9 Elo, not statistically significant) at 2.3x nodes/latency.
- **Root verification: retained as optional positive signal.** +88.7 Elo with best human-hit
  (0.100) at ~11x nodes/latency (depth 5); expensive at 4-core CPU scale.
- **Combined search hybrid: best measured score** (+190.8 Elo, 4-0-4, ±141.8) at ~10x nodes.
  Simpler baseline remains eligible and is the default; flags enable the hybrid when latency
  budget allows.
- **Gumbel root search: justified trade-off, not a strength win.** Lower visit entropy (more
  decisive) and double human hit@1 at similar latency, but lost the tiny 8-game match (-88.7
  ± 126.9 Elo); keep PUCT baseline/optional Gumbel experiment.
- **Style heads: retained.** Clear relevance gain before→after (recall@5 +6.5 pp, nDCG@5 +0.060)
  on the judged set, and hybrid selection increases chosen human-GM probability (0.043→0.262)
  while keeping zero margin violations and bounded objective loss (mean 11.35 cp, max 36 cp for
  margin 40; mean 6.20, max 19 for margin 20). Risk-aware weighting adds a small effect;
  larger training scale and a stronger evaluator are needed before claiming strength gains.

## Configs / commands

- `python -m novazero.human_data --config configs/phase3_style.yaml` (dataset build)
- `python -m novazero.style --config configs/phase3_style.yaml` (style head training)
- `python -m novazero.phase3_ablation --config configs/phase3_ablation.yaml` (ablation matrix)
