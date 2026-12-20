# Search Algorithm Research

Status tags: `understood`, `under_test` (in Phase 1 engine), `deferred`. Sources: `SOURCE_REGISTRY.md`.

## 1. Alpha-beta family

### Negamax with alpha-beta
- Value of a node = max over children of `-search(child, -beta, -alpha)`. Pruning is exact under a fixed move order
  for the returned bound semantics; fail-soft returns the best value found.

### Principal Variation Search (PVS)
- First move searched with full window; others with a null window `(alpha, alpha+1)` and re-search if they beat alpha.
- Used by Stockfish (S01) and Ethereal/Berserk (S06/S07). `under_test`.

### Iterative deepening and aspiration windows
- Search depth 1, 2, ... reusing TT; each iteration improves move ordering for the next.
- Aspiration: search the new iteration with a narrow window around the previous score and widen on fail
  (S01 search.cpp lines ~396-428). `under_test` (aspiration `deferred` for the Python engine).

### Quiescence search
- At horizon, only search captures/promotions (and checks optionally) until quiet, to avoid the horizon effect.
- Stand-pat cutoff. `under_test`.

### Transposition table
- Zobrist hash -> (depth, score, flag EXACT/LOWER/UPPER, best move, generation). Different move history means the
  same board can have different values (repetition/50-move), which is a known correctness caveat; NovaZero stores
  `halfmove_clock` and repetition awareness in the engine layer. `under_test`.

### Move ordering
- TT move, then captures by MVV-LVA / SEE, promotions, killers (2 per ply), history heuristic, policy prior.
  Ordering quality directly controls alpha-beta tree size. `under_test` for TT/MVV-LVA/killers/history/policy.

### Pruning and reductions
- Null-move pruning (skip a turn; if still >= beta, cut) — not valid in check/pawn-ending zugzwang; guard conditions.
- Late move reductions (LMR): search late quiet moves with reduced depth; re-search on fail-high. Stockfish uses
  logarithmically precomputed reductions with history/`cutNode`/`ttPv` adjustments (S01).
- Futility pruning, reverse futility, late move pruning, SEE pruning, ProbCut, singular extensions, multi-cut:
  documented in Berserk (S07) and Stockfish (S01). `deferred` (Phase 2), except a simple futility/RFP test.
- Caution: each heuristic is an empirical trade-off; enabling them without SPRT/ablation risks silent strength loss.

### Singular extensions and correction history
- Singular extension: extend a move that is significantly better than all alternatives (search alternatives with a
  reduced window). Correction history: adjust static eval by the historical error of the position's pawn/king hash.
- Both are Stockfish strength contributors (S01); `deferred` to Phase 2 native engine where node counts justify them.

## 2. MCTS family

### PUCT / AlphaZero-style MCTS
- Each node keeps visit count N, action value Q, prior P. Selection maximises `Q + c_puct * P * sqrt(N_parent)/(1+N)`.
- lc0: `ComputeCpuct`, `edge.GetQ(fpu, draw_score) + edge.GetU(U_coeff)`, `ApplyDirichletNoise` at root (S02).
- FPU (first play urgency) supplies a value for unvisited children; virtual loss enables parallel search.
- **Strengths**: anytime, naturally uses a policy network, uncertainty-aware, strong strategic play with a good value net.
- **Weaknesses**: tactical horizons need many visits; GPU-bound; verification of exact lines is weaker than alpha-beta.
- `deferred` to Phase 2/3 as a hybrid experiment (policy + value from our model), not as Phase 1 foundation.

### Gumbel MuZero / Gumbel AlphaZero (research direction)
- Hypothesis: Gumbel-top-k sampling reduces the number of simulations needed for policy improvement. Not implemented;
  evaluate only after a working value/policy model and a native search exist.

### Alpha-beta + MCTS hybrid (research hypothesis)
- Hypothesis H-S1: use the policy/value net for root candidate selection and shallow PUCT to pick among top-k
  candidates, then verify the chosen line with alpha-beta. Measure: tactical test-suite accuracy, Elo at fixed time.
- Hypothesis H-S2: use WDL entropy to switch per position between deep alpha-beta (sharp/forced positions) and
  PUCT (strategic positions). Measure: strength per unit time and style consistency. Both are Phase 3.

## 3. Learned search guidance
- Policy head as first move ordering signal inside alpha-beta (replaces/augments static ordering). Cheap to test:
  compare nodes-to-depth with and without policy ordering (`evaluate.py` instrumentation). `under_test`.
- Adaptive search allocation: allocate more depth where eval uncertainty (WDL entropy) is high. `deferred`.

## 4. Phase 1 search specification (decided)

- Negamax fail-soft PVS, iterative deepening to `max_depth`, `time_limit` optional.
- Quiescence with captures/promotions, stand-pat, delta pruning off by default.
- TT (fixed-size dict, configurable), killers (2/ply), history table, MVV-LVA, optional policy prior weight.
- Null-move pruning behind a config flag (off for baseline comparisons; tested separately).
- Determinism: fixed depth + fixed TT clearing per move gives reproducible best moves for tests/matches.
- Reference baseline for correctness: fixed-depth minimax/alpha-beta without ordering on small positions should
  return the same root score as PVS (test).

## 5. What is NOT claimed
- No Elo claim from any search feature in Phase 1 (Python node rates are ~3-4 orders of magnitude below Stockfish).
- Hybrid search benefits are hypotheses pending Phase 3 ablation.
