# Phase 14 Readiness and Recommended Direction

## Current state

- Primary candidate: `exp_hyb_h128` (hybrid king-relative NNUE, expanded 734,709-row
  SF-distilled dataset, 12 epochs, best epoch 10). Matched results: beats dense
  kb1_h256_e12 at 6000 nodes (+137.4 Elo), 12000 nodes (+118.0) and 100 ms (+210.5);
  historical 48-game Phase 13 benchmarks beat the Phase 5 official objective (+544.7
  at 6000 nodes, +791.1 at 100 ms, old protocol) and nz12 (+544.7 / +791.1).
- Stockfish `UCI_Elo` anchors at 100 ms: +579.7 vs 1320, +235.1 vs 1600, +42.0 vs
  2000. Extrapolated playing strength is around the 2000-Elo anchor, not Grandmaster.
- Frozen Maia series (`phase13_candidate`, 100 games/level): 99.0% vs 1100,
  98.0% vs 1300, 94.0% vs 1500.
- Official release `release/NovaZero2_GMStyle/` remains untouched.
- Decision: `promote_recommended` for `exp_hyb_h128`, promotion pending user
  authorization. `gm_strength_gate_met = false`.

## What the completion experiments ruled out

- Dense kb1_h256 architecture is slower in search NPS (0.884M vs 1.152M at 6000
  nodes) and weaker in game play at matched data and epochs; keep the hybrid
  architecture.
- Endgame sample weighting (`exp_hyb_h128_ew3`) gave a small validation/endgame-paired
  gain but lost the 96-game match (-45.6 Elo, CI includes 0); do not ship.
- Policy head as root top-k restriction severely weakens search (k=4: 0-0-96;
  k=8: -409.4; k=16: -147.2; k=32: -8.5); policy move ordering alone is neutral
  (+21.2 Elo, CI includes 0). Keep policy as a research signal, not a search gate.
- Policy top-1 move quality remains far below searched evaluation (mean loss 230.1 cp
  vs 50.6 cp; blunder rate 25% vs 5.5%), so stronger supervision (more openings,
  deeper SF labels, larger model) is needed before policy guidance can help.

## Phase 14 priorities (ordered by expected strength gain)

1. **Tactical and defensive search**: weakest categories are defense
   (exp_hyb_h128 mean cp loss 299.6) and tactical_endgame (237.5); add targeted
   tactical data generation, deeper SF labels, and check/evasion extensions with
   tests for pruning errors and mate safety.
2. **NNUE scale-up**: hybrid features already win; scale hidden size / feature set
   (e.g. 256+, richer king-piece-square inputs) with matched data/epochs and compare
   against `exp_hyb_h128` using `match_v2.py` and the frozen Maia series.
3. **Search efficiency**: mean depth ~5.1 at 6000 nodes; improve move ordering, TT
   reuse and LMR/LMP tuned on a validation suite with SPRT gates.
4. **External benchmark expansion**: run the remaining Maia series (phase1/5/7) in
   the frozen protocol and add stronger independent anchors above SF 2200.
5. **Human Grandmaster style layer**: once objective strength improves, add separate
   style metrics and a style-conditioned value/policy experiment evaluated for both
   strength and recognisability, never conflated with strength.
6. **Engineering**: keep corrected protocol `phase13_corrected_v1`,
   `verify_completion.py` checks in CI/tests, and per-artifact manifests; no silent
   overwrites of official release or candidates.
