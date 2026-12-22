# NovaZero Phase 15 — External Research and Technology Assessment

Scope: modern NNUE evaluation, training targets/schedules and alpha-beta search techniques,
assessed for applicability to NovaZero under its constraints (CPU-only, 2 vCPU sandbox, small
734k-row Stockfish-labeled corpus, existing C++17 alpha-beta engine).

## Sources inspected

| # | source | license | what was taken |
|---|---|---|---|
| 1 | Stockfish source `src/nnue/nnue_architecture.h` (master, fetched 2026-12-22) | GPL-3.0 | architecture facts only: feature sets `K32H3`, `FullThreats`, `PP_3Wide`; L1=1024 → L2=32 → L3=32; pairwise `ClippedReLU` + `SqrClippedReLU`; 192 layer stacks. No code copied. |
| 2 | Stockfish NNUE docs (`official-stockfish.github.io/docs/nnue-pytorch-wiki/docs/nnue.html`) | documentation | NNUE principles: sparse inputs, incremental accumulator updates, quantization-friendly design, clipped activations. No code copied. |
| 3 | Stockfish PR #1522 "Elo estimates of search features" (2018-03-30) | GPL-3.0 project, discussion public | Method and scale: disabling search features one at a time over 60,000 STC games (~1.8 Elo error) to rank feature impact. |
| 4 | Stockfish `src/search.cpp` (master, fetched) | GPL-3.0 | Search concepts present in modern engines (LMR lookup tables, correction history, continuation history, aspiration, SEE pruning). No code copied. |
| 5 | Brange (2021), *Evaluating Heuristic and Algorithmic Improvements for Alpha-Beta Search in a Chess Engine*, Lund University student paper | thesis, public | MVV-LVA ordering improved search time by 68.5% in its test engine; transposition table depth checks. |
| 6 | Uiterwijk (1992), "The Countermove Heuristic", ICCA Journal 15(1) (DOI 10.3233/icg-1992-15103) | journal | Countermove heuristic concept (as surfaced in search results via chessprogramming wiki). |

All external engines (Stockfish, Leela Chess Zero, Stockfish NNUE trainers) are GPL-3.0 or similar;
NovaZero uses **ideas and published design parameters only** and continues its own independent C++
implementation. No GPL code, weights or net files were copied into NovaZero.

## Techniques assessed

### A. NNUE architecture

1. **Horizontal mirroring / king-relative features (`HalfKAv2_hm`, Stockfish `K32H3`)** — *adopted (E3)*.
   Standard NNUE mirrors the board horizontally when the side-to-move king is on the e–h files and
   buckets the king position, so symmetric positions share weights. NovaZero's hybrid layout is
   perspective-flipped but not file-mirrored and splits white/black weights, so E3 mirrors all
   perspective squares when the perspective king (after vertical flip) is on file ≥ e; king bucket is
   already file-symmetric. Cost: small feature-function change in trainer and engine (layout 2).
   Risk: mirroring could mis-handle castling asymmetry, but evaluation is left-right symmetric so no
   information relevant to an evaluation function is lost.
2. **Shared colour weights** — *adopted (E2/E3)*. Current Phase 13/14 embedding has disjoint white and
   black tables (`persp*768`). Sharing halves embedding parameters (225k → ~113k at H128) and doubles
   effective data per parameter. Cost: low; engine supports layout 1.
3. **Clipped ReLU / SqrClippedReLU (SCReLU)** — *adopted for experiments (E4, E7)*. Stockfish uses
   pairwise `ClippedReLU` (clamp 0..1) and `SqrClippedReLU` (square of clamped), giving a free
   non-linearity and bounded activations (quantization-friendly, regularizing). Phase 15 implements
   scalar `crelu` (clamp 0..1) and `screlu` (clamp²) in float; pairwise concatenation is not
   implemented (kept as future work if SCReLU helps). Cost: negligible at inference.
4. **Threat features (`FullThreats`)** — *rejected for this phase*. They require attack-map computation
   per position and a large sparse index space; training data (734k rows) and CPU budget are small,
   and Phase 14's larger `hyb2` (14,016 inputs) overfit. Revisit only after shared/mirrored hybrid
   converges and more data is available.
5. **Larger L1 (256) and wider L2 (48)** — *experiment (E5)* only, not assumed. Phase 13/14 `hyb2`
   showed overfitting for a larger network; a moderate capacity increase with a longer schedule is
   tested independently on frozen test MAE and strength matches.
6. **Layer stacks (per-piece-count nets, 192 stacks in Stockfish)** — *rejected for now*: multiplies
   inference/parameter cost and overfits a 734k corpus; involves major engine/format changes.
7. **Quantized integer inference (QA/QB fixed point)** — *rejected*: current float AVX2 forward
   achieves ~0.93–0.96M NPS single-thread; quantization would save little at this NPS and add
   quantization error and implementation risk. Revisit if larger nets slow NPS.

### B. Training objectives, schedules and data

1. **Longer cosine schedule with warmup-free AdamW** — *adopted (all Phase 15 runs)*. Diagnosis showed
   every Phase 14 hybrid checkpoint peaked at final epoch 12/12 (undertrained). Cost: compute only
   (~6–12 min per 40-epoch run on 2 threads).
2. **Endgame phase re-weighting** — *experiment (E6)*. Endgame val MAE 192 cp vs opening 64 cp and
   endgame is 34.6% of train. Weight endgame samples 2× (mean-normalized) to test whether the gap is
   data weighting or capacity. Risk: degrades middlegame; measured on frozen tests and matches.
3. **WDL auxiliary loss (win/draw/loss cross-entropy)** — *already tested in Phase 14; not repeated
   as a main candidate*. Phase 14 clean WDL model had val/test MAE level with E1 and benchmark mean
   cp loss 91.69 vs 93.40 but lower exact match; no consistent offline gain. Kept supported in
   `train15.py` for future converged experiments, not claimed as validated.
4. **Stockfish-style data generation with deep labels / self-play** — *rejected within this phase's
   resources*. Stockfish gensfen-style labeling at depth 12+ for millions of positions is CPU-bound
   here (2 vCPU); existing 734,709 SF19 depth-12 labels are verified and split-clean. The diagnostic
   label-noise floor is ~35 cp (SF12 vs SF16), far below the current ~153 cp model error, so more
   labels would not address the dominant gap.
5. **Supervised policy distillation / move-policy head** — *not selected*: Phase 13 completed policy
   ordering experiments with no positive gain (`policy_order_vs_evalonly`, `policy_search_k*` series
   in `artifacts/phase13/completion/benchmarks`); the existing cp/WDL supervision is the bottleneck.
6. **Self-play reinforcement learning (AlphaZero/lc0-style)** — *rejected for this phase*: requires
   thousands of games at meaningful time controls plus replay-buffer training; with 2 vCPU a
   100-game 10+0 match is a multi-hour job. Recorded as the main future direction once a stronger
   supervised base exists.
7. **Label transform / Huber beta** — *kept at Phase 14 values* (cp/100, Huber β=2.0, clip ±2000) to
   isolate architecture/schedule effects; not claimed optimal.

### C. Search

1. **Countermove heuristic (Uiterwijk 1992)** — *fixed (bug fix)*. Phase 13/14 code never set
   `prev_move`, so the table was never populated. Phase 15 wires `prev_move` through root and internal
   nodes; UCI option `CounterMove=0/1` allows ablation and exact legacy parity. Expected effect: move
   ordering efficiency, small Elo (Stockfish ablation studies show single ordering heuristics are
   modest), measured by fixed-node and time-control matches.
2. **MVV-LVA / SEE capture ordering (Brange 2021; Stockfish)** — *already present*: `score_moves`
   orders captures by victim value and SEE; qsearch prunes SEE-negative captures (`q_see_min=0`).
3. **SEE-based quiet pruning, killer/history, LMR, LMP, futility, null move** — *already present and
   kept*; search parameters unchanged in this phase (no tuning corpus), verified by parity tests.
   Potential follow-up: LMR table tuning and TT bucket aging (not attempted: risk of overfitting to
   self-play noise without enough games).
4. **Time management** — *kept*: measured equal move times to Phase 13 opponent and 0 overruns; the
   single 10+0 forfeit does not justify changing allocation without match evidence.
5. **Multi-threading / batching** — *not applicable*: engine runs single-threaded per process; matches
   parallelize across processes on 2 vCPU. Batch inference is not used by alpha-beta leaf search.

## Adopted vs rejected summary

| decision | items |
|---|---|
| Adopt/implement | shared perspective weights (864 inputs), horizontal mirroring, crelu/screlu activations, 40-epoch cosine schedule, phase re-weighting experiment, fixed countermove heuristic, `NZ15NNU1` format with legacy model compatibility, exact parity tests |
| Experiment, decide by measurement | H256/H2=48 capacity, SCReLU vs CReLU vs ReLU, phase weights, search countermove effect |
| Reject for this phase | FullThreats / PP features, layer stacks, quantization, RL/self-play, deeper relabeling, policy head, search-parameter retuning |
