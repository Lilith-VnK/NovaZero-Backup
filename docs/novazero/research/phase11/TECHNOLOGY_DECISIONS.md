# Phase 11 technology decisions

Format: decision ID, decision, evidence, consequence.

## DDR-11-1: Keep Phase 5 official; no promotion

- Decision: `release/NovaZero2_GMStyle/` remains official; Phase 11 decision is
  `no_promotion`.
- Evidence: no Phase 11 arm has positive 95% Elo CI lower bound at both 12000
  nodes and 100 ms after 96-game paired-opening checks; preservation hashes match.
- Consequence: all Phase 11 candidates stay under `artifacts/phase11/` and
  `artifacts/phase10/models_scale_sweep/` as experimental.

## DDR-11-2: Treat style margin and WDL scale as coupled

- Decision: evaluate style-enabled and objective-only arms separately, and report
  `ObjectiveMarginCp` with every match; do not tune temperature without recording
  effective candidate width.
- Evidence: 120 frozen positions show mean candidates within 40 cp of 1.62
  (T=0.5), 2.11 (T=0.75), 2.71 (raw), 5.17 (Phase 5) and 20.38 (T=4.0). At 6000
  nodes style-on T=0.5 scored +88.7 vs +29.0 objective-only; at 12000 nodes +10.9
  style-on vs -73.5 objective-only; at 100 ms -58.5 style-on vs -36.3
  objective-only (T=0.75: -10.9 vs -29.0).
- Consequence: Phase 10 style-on temperature gains are not clean strength gains.
  Future candidates must pass both style-off and style-on confirmation.

## DDR-11-3: Separate calibration, search compatibility and playing strength

- Decision: report WDL CE/ECE, candidate-width/search diagnostics, GM-identity
  metrics, and match Elo separately; promotion requires match evidence at two
  budget types plus no material GM-identity regression.
- Evidence: T=4.0 has best val CE (1.0657) and gm_v3 WDL CE (1.1052), but default
  40 cp style width (20.38 candidates) and no confirmed match gain; T=0.5 has poor
  CE (1.4505) and objective-only 12000-node -73.5 Elo.
- Consequence: calibration alone never promotes; policy top-1 alone never promotes.

## DDR-11-4: Keep sparse NNUE H32/H64 as CPU search foundation

- Decision: do not replace the sparse half-king encoder with dense/transformer/
  convolutional networks in Phase 11.
- Evidence: H32 Phase 5 runs ~1.45M nps and reaches depth 6.0 at 100 ms; H64
 /gated runs ~1.05-1.16M nps and ~105-110k nodes at 100 ms. No GPU is available.
- Consequence: prioritize incremental accumulator reuse, profiling, and sparse
  auxiliary heads; transformer/conv solutions remain future GPU/distillation work.

## DDR-11-5: Separate GM-identity evaluation from objective search

- Decision: keep `novazero/phase11_gm_eval.py` as a standalone evaluation suite
  with frozen GM test sets and fixed Stockfish oracle for regret.
- Evidence: policy top-1 agreement 0.1374-0.1648 and Stockfish depth-10 regret
  414.8-782.4 cp for policy argmax vs 9.3 cp for human-top moves.
- Consequence: human style is modeled as a preference head constrained by a search
  margin; policy argmax is never used as objective move selection.

## DDR-11-6: Game-capped sampling is a controlled experimental axis

- Decision: keep derived `union_v3_cap32` isolated; do not overwrite `union_v3`.
- Evidence: cap32 retains all 7,372 games, reduces rows to 215,789 (median 32),
  keeps zero duplicate FENs and zero train/val game overlap; val CE rises from
  1.1317 to 1.1548. 6000-node screens give +43.7 +/- 37.1 style-on and
  +29.0 +/- 44.8 objective-only, below full-data shared_draw05 (+58.5) with no
  two-budget confirmation.
- Consequence: future data work needs more independent games and temporal splits,
  not only position caps.

## DDR-11-7: Preservation by hash

- Decision: every phase run freezes baseline hashes under
  `artifacts/phase11/preservation/` and verifies them in the final summary.
- Evidence: Phase 10 baseline verified, 58 Phase 11 baseline files hashed,
  official release manifest weights match.
- Consequence: historical checkpoints/configs/reports remain untouched; any
  discrepancy blocks promotion.
