# Hybrid Architecture Research

This document holds research hypotheses and their experiment designs. Nothing here is a claim of benefit until an
ablation in `artifacts/` shows it. Sources: `SOURCE_REGISTRY.md`.

## 1. Why hybrids are plausible (evidence)

- Stockfish already is a hybrid: handcrafted search heuristics + multi-feature-set NNUE (S01). PlentyChess adds
  threat inputs and self-distillation (S08). ShashChess applies position-type algorithms on top of Stockfish (S10).
- Lc0 shows search guided by a learned policy/value pair is viable at the top (S02).
- Maia shows human-move distributions are learnable and Elo-conditionable (S04).
- Therefore the interesting NovaZero question is not "alpha-beta or MCTS" but which specific combinations add
  measured value, at what compute cost, and whether they help style.

## 2. Hybrid hypotheses (ranked by expected information per experiment)

### H1. NNUE-style sparse evaluator inside alpha-beta (vs classical eval)
- **Hypothesis**: a half-king sparse embedding + MLP WDL evaluator, trained from S11, improves fixed-depth play and
  WDL accuracy over material+PST.
- **Design**: Phase 1 `evaluate.py`: (a) frozen-test WDL log-loss/Brier/accuracy vs constant prior and classical
  handcrafted evaluator's proxy; (b) fixed-depth match classical vs NNUE eval (same search), 2 games per opening,
  Elo estimate with error bar. Search depth kept ≤3-4 on CPU due to Python speed.
- **Status**: `under_test` in Phase 1.

### H2. Learned policy head as move ordering inside alpha-beta
- **Hypothesis**: sorting root/child moves by policy prior reduces nodes visited to reach a fixed depth, without
  changing leaf eval.
- **Design**: ablation: same NNUE eval, policy-ordering on vs off; metrics: nodes searched, depth reached in fixed
  node budget, and match result. If nodes do not drop enough to pay for the prior (already computed with eval in the
  same forward pass) -> reject.
- **Status**: `under_test` in Phase 1.

### H3. Multi-head trunk: WDL + policy (+ later style/uncertainty) sharing features
- **Hypothesis**: policy gradient info improves WDL calibration (or at least does not hurt it) at equal parameters.
- **Design**: WDL-only model vs joint WDL+policy model; compare frozen-test WDL log-loss/Brier and policy top-1.
- **Status**: `under_test` (ablation flag `train_policy: false`).

### H4. Uncertainty-gated verification
- **Hypothesis**: when WDL entropy is high (or ensemble disagrees), spend more search depth; when low, shallow search
  or fast policy move is enough. Positions with high entropy are "strategic"; low entropy "clear".
- **Design (Phase 3)**: correlate entropy with error (calibration by entropy bin) and with disagreement between
  policy top-1 and search best move. Only then test adaptive depth.
- **Status**: `deferred` (requires a calibration surface from Phase 1/2).

### H5. Alpha-beta search + PUCT over top-k policy candidates
- **Hypothesis**: PUCT with a learned value/policy picks strategic candidates better than static ordering, while
  alpha-beta shallow verification catches tactical blunders.
- **Design (Phase 3)**: compare pure alpha-beta, pure PUCT, and hybrid at equal wall-clock; also compare at equal
  node budget. Use tactical puzzle suite (accuracy) + quiet-position match.
- **Status**: `deferred`.

### H6. Position-type adaptive policy / style conditioning (Shashin-inspired, S10)
- **Hypothesis**: classifying positions into tactical/positional/prophylactic types and conditioning the policy
  (and time/depth allocation) on the type yields a coherent, human-recognisable style without weakening objective
  evaluation if gated by a strength floor.
- **Design (Phase 3)**: train a position-type classifier from features/targets (weak supervision: search eval
  volatility, material imbalance, attack indicators), then a type-conditioned policy trained on human GM games
  (needs human-move data; Maia datasets (S04) after license check). Gate: style-conditioned move may differ from
  objective best move only when objective eval loss < threshold (config `style_margin_cp`).
- **Status**: `deferred`.

### H7. Expert / specialist combination (multiple evaluators)
- **Hypothesis**: endgame-specialist evaluator (tablebase-informed or trained on low-material) + general evaluator
  selected by material count improves endgame accuracy.
- **Design (Phase 2/3)**: train small endgame head on low-material subset; route by phase; ablation.
- **Status**: `deferred`.

### H8. Human imitation + outcome RL hybrid for style
- **Hypothesis**: behaviour-cloning on human GM moves initialises a policy that is then refined by RL/preference
  updates so it stays human-coherent while becoming stronger (like Maia conditioned on Elo + self-play tuning).
- **Design (Phase 3/4)**: measure human-move agreement by rating band and objective strength separately.
- **Status**: `deferred`.

## 3. Engineered but explicitly NOT adopted yet
- Ensemble of evaluators (expensive, no evidence).
- Neural architecture search (no compute).
- Combining alpha-beta + MCTS in one search at Phase 1 (premature before a stable evaluator and native search).

## 4. Ablation reporting contract
Every hybrid experiment writes:
- `hypothesis`, `config diff`, `metric(s)`, `n`, `result`, `decision` (retain/improve/reject/defer), `artifacts` path.
- Negative results are kept in the record (`TECHNOLOGY_DECISION_RECORDS.md`).

## 5. Decisions already taken from evidence
- Phase 1 uses alpha-beta + sparse NNUE-style eval + policy ordering because these are the only pieces implementable
  and measurable at CPU smoke scale now. Everything else is queued behind them.
