# Human Grandmaster Playing Intelligence

Objective: NovaZero should play strong chess with an adaptive, coherent, recognisably human-GM strategic identity —
emerging from strong decisions, not from deliberate weakening.

## 1. What is documented

- **Maia-2 (S04)**: unified skill-aware model predicting human moves and outcomes across Elo levels (NeurIPS 2024);
  Maia-3 and Maia4All extend to individual players from a few games. Public README confirms Elo/skill conditioning
  and per-player adaptation. Human-move prediction is a *different objective* from choosing the strongest move.
- **Lc0 (S02)**: MCTS + value/policy nets; human-like qualities (prophylaxis, long-term plans) are emergent from
  search over a strong value function, not explicitly modelled.
- **Stockfish (S01)**: exact tactical search + NNUE; no style layer. Plays the best move it finds; style is a
  byproduct of eval/search, not controllable.
- **ShashChess (S10)**: explicitly encodes position-type algorithms inspired by Shashin's theory — Tal (attack),
  Capablanca (positional), Petrosian (prophylaxis), mixed — inside a Stockfish derivative. This is the closest
  existing precedent for an adaptive GM-style layer. No published ablation of its per-type algorithms was found in
  the README; treat as design inspiration, not proven benefit.

## 2. Capabilities to develop (mapped to concrete measurable components)

| Capability | What it means in engine terms | Candidate mechanism | Phase |
|---|---|---|---|
| Strategic planning | prefer moves improving long-term structure/king safety | NNUE/bigger value net; longer search horizon; PUCT value averaging | 1-3 |
| Prophylaxis | anticipate opponent threats; prevent opponent's plan | opponent-threat features; PUCT with value; candidate-move set including quiet preventive moves | 2-3 |
| Tactical calculation | accurate forced sequences | alpha-beta + quiescence + extensions; policy ordering | 1-2 |
| Positional understanding | piece activity, pawn structure, king safety | half-king features + threat inputs; classical terms in baseline | 1-2 |
| Long-term compensation | accept material loss for activity/initiative | calibrated WDL value (not just material); entropy-aware search | 2-3 |
| Risk assessment | choose solid when winning, complicate when losing | risk-adjusted selection using WDL distribution and variance; style layer | 3 |
| Practical decision-making | avoid only-move traps, keep play complex when opponent weaker | uncertainty-driven move choice; "difficulty" term in style policy | 3 |
| Endgame technique | precise conversion/defence | tablebases (Syzygy); endgame specialist head | 2-3 |
| Attacking intuition | sacrifice/king attack when sound | policy trained on attacking patterns; Tal-type conditioning | 3 |
| Defensive foresight | see opponent counterplay | threat features; search extension on forced defences | 2-3 |
| Dynamic play | choose sharpest sound continuation when appropriate | position-type-adaptive search/temperature | 3 |
| Position-dependent styles | adapt approach per position | classifier + condition vector (type, phase, material, eval swing) | 3 |

## 3. Design principles

1. **Style must never be purchased with strength.** Gate: a style-conditioned move may be chosen only if its
   objective evaluation is within `style_margin` of the best move (default small, e.g. 10-20 cp or equivalent
   WDL delta, configurable). Log every deviation and its cost.
2. **Two policy heads, two metrics.**
   - *Objective policy*: strong-engine move distribution (Phase 1 data S11). Metric: top-1 agreement with target
     argmax and match strength.
   - *Human-GM policy*: human move distribution conditioned on Elo/player (Maia-family data, S04; license check
     required). Metric: log-likelihood/top-1 on held-out human games by rating band. Never conflate the two.
3. **Position-dependent selection, not one imitation.** Train a position-type conditioning vector (phase: opening/
   middlegame/endgame; material balance; king safety tension; tactical volatility; initiative side) and condition
   both search allocation and policy temperature on it. Shashin's Tal/Capablanca/Petrosian trichotomy is the
   starting taxonomy (S10), to be refined empirically by clustering positions by eval volatility.
4. **Coherence over gimmicks.** A game should look like one consistent player: penalise style switches between
   consecutive moves (e.g. an attacking sacrifice followed by passive retreat without justification). Measured by a
   style-consistency score over games.
5. **No artificial blunders.** Never sample from a policy that includes moves below the strength floor. Human-like
   choice comes from preferring the human-typical move *among objectively sound moves*.

## 4. Metrics (to be implemented with the style layer)

- **Objective strength**: match Elo vs baseline/engine gauntlets; tactical suite accuracy.
- **Human-move agreement**: top-1 and top-3 match with human GM moves in the player's rating band, separated by phase
  and position type; compared to Maia-style baselines if reproducible.
- **Style profile**: distribution over position types played, aggression index (frequency of attacking pawn pushes,
  sacrifices), prophylactic-move rate (quiet moves preventing opponent threat), time/complexity choices.
- **Risk profile calibration**: when ahead, probability of choosing the lower-variance move; when behind, the
  variance-seeking move — should match GM empirical tendencies without exceeding the style margin.
- **Consistency**: style-switch penalty per move/game; variance across games.
- **No-harm check**: Elo loss of style layer vs objective engine at fixed time (must be ≤ configured threshold).

## 5. Immediate Phase 1 position

- Phase 1 does **not** claim human-like play. It delivers the objective WDL+policy evaluator and the measurement
  harness that Phase 3 style work will build on.
- Data gap: human-move datasets (Maia family, S04) are not downloaded in Phase 1; human data was noted as available
  through Maia/HF. License and format check is a Phase 3 prerequisite.
- A cheap precursor experiment in Phase 1: measure how often the engine's chosen move equals the human-typical move
  is not possible without human data, so it is deferred rather than approximated.

## 6. Explicit non-goals
- Imitating one specific player.
- Weakening play by adding noise to move selection.
- Claiming "human-like" from policy entropy alone without a human-move metric.
