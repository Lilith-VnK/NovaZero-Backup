# NovaZero

NovaZero is a self-contained chess engine written in C++17 with a neural network
evaluation function (NNUE), alpha-beta search, and a Python toolchain for data
preparation, training, benchmarking, and release verification. It is the successor
project to earlier hybrid and native experiments preserved in this repository, and it
is developed around measurable playing strength, reproducible artifacts, and efficient
CPU inference.

- Repository: <https://github.com/Lilith-VnK/NovaZero-Backup>
- Current stable release: `release/NovaZero4_GMStyle/` (version `4.0.0`)
- Stable model: Phase 15 candidate `phase15_e3` (shared-mirror NNUE, ReLU, H128/H2=32,
  114,881 parameters, `NZ15NNU1`)
- Detailed docs: [`docs/novazero/ARCHITECTURE.md`](docs/novazero/ARCHITECTURE.md),
  [`docs/novazero/TRAINING.md`](docs/novazero/TRAINING.md),
  [`docs/novazero/BENCHMARKS.md`](docs/novazero/BENCHMARKS.md),
  [`docs/novazero/RELEASES.md`](docs/novazero/RELEASES.md),
  [`CHANGELOG.md`](CHANGELOG.md)

## Project overview

NovaZero plays chess by combining:

- A bitboard move generator and legal move rules (`experimental/phase15/engine/board.hpp`).
- A neural evaluation network with incremental accumulators updated during
  make/unmake (`experimental/phase15/engine/nnue.hpp`).
- An alpha-beta negamax search with Principal Variation Search, a transposition table,
  aspiration windows, pruning, reductions, and quiescence
  (`experimental/phase15/engine/search.hpp`).
- A UCI front end (`experimental/phase15/engine/uci.cpp`) and a stable launcher that
  verifies hashes before starting the engine.

The project emphasizes measurable results: every candidate model is evaluated on
frozen offline and benchmark sets, every matching experiment records W-D-L, score, and
profile-likelihood Elo confidence intervals, and stable releases are validated by an
independent verifier (`release/NovaZero4_GMStyle/tools/verify_release.py`). Model sizes
and inference speed matter: the stable model has 114,881 parameters, about 49% fewer
than the Phase 13 hybrid baseline (225,473), and the production binary is measured
against explicit NPS, depth, and movetime budgets.

No claim of grandmaster strength or human Elo rating is made; all Elo figures in this
repository are internal engine-to-engine estimates under fixed-node or short time
controls and are not human-calibrated.

## Current stable release

| Item | Value |
|---|---|
| Release | `NovaZero4_GMStyle` (version `4.0.0`) |
| Release directory | `release/NovaZero4_GMStyle/` |
| Engine binary | `release/NovaZero4_GMStyle/engine/nz15` |
| Engine SHA-256 | `1b8a5594ccbd582c1ab7942474b6d1962e36837fb5600159a614416686b08623` |
| Model | `release/NovaZero4_GMStyle/weights/nnue_phase15_e3_shared_mirror_h128.nz15` |
| Model SHA-256 | `95c13d08ecd8cf96c18e31261edbcbf0d781cb98bc991d5d9589a74dd3242da3` |
| Architecture | Shared-mirror NNUE, ReLU, H128/H2=32, 864 inputs |
| Parameters | 114,881 |
| Model format | `NZ15NNU1` |
| Manifest | `release/NovaZero4_GMStyle/manifest.json` (sha256 `21436e81f52588b4f9d22c95d19ab728bafa5bc596f05cba7dfe2c1d9f2caae6`) |
| Checksums | `release/NovaZero4_GMStyle/checksums.sha256` |
| Stable registry | `release/stable_release.json` (mirrored in `configs/stable_release.yaml`) |
| Verification status | `PROMOTION_SUCCESS` — report `reports/phase15_stable_promotion/runtime_verification.json` |
| Model card | `release/NovaZero4_GMStyle/MODEL_CARD.md` |
| Build info | `release/NovaZero4_GMStyle/BUILD_INFO.md` |
| License audit | `release/NovaZero4_GMStyle/LICENSE_AUDIT.md` |

The previous stable release `release/NovaZero3_GMStyle/` (v3.0.0, Phase 13
`exp_hyb_h128`, model `weights/nnue_hkp_h128.nz13`) is preserved unchanged and recorded
in the stable registry as `historical_preserved`. Phase 14 and Phase 15 remain
experimental phases in `experimental/phase14/`, `experimental/phase15/`, and
`artifacts/phase14/`, `artifacts/phase15/`; the only promoted Phase 15 candidate is
`phase15_e3`. See [`docs/novazero/RELEASES.md`](docs/novazero/RELEASES.md).

## Technical architecture

All components below exist in the production source (`experimental/phase15/engine/`)
compiled into `engine/nz15`; see [`docs/novazero/ARCHITECTURE.md`](docs/novazero/ARCHITECTURE.md)
for details and diagrams.

1. **Board representation** — bitboards for both colours and every piece type, plus a
   64-square piece array, occupancy masks, castling/en-passant state, halfmove clock,
   Zobrist key, and move history with position keys for repetition detection.
2. **Legal move generation** — precomputed leaper attack tables and ray-based sliding
   attacks generate pseudo-legal moves; legality is enforced under make/unmake and
   check filtering. Perft is exposed over UCI.
3. **Position evaluation** — the NNUE network outputs centipawns scaled by 100 for the
   side to move; search applies the usual tempo/terminal handling for mate, draws by
   repetition, fifty-move rule, and insufficient material.
4. **NNUE inference** — `nnue.hpp` loads `NZ13HKP1`, `NZ14NNU1`, and `NZ15NNU1`
   models, including the Phase 15 `shared_mirror` layout, and uses AVX2/FMA intrinsics
   when compiled with them (the production binary is built with `-march=x86-64-v3`).
5. **Feature extraction** — the shared-mirror layout maps both perspectives onto 864
   shared inputs: 12 piece codes × 64 squares (768) plus 8 king buckets × 12 piece
   codes (96). Horizontal mirroring flips piece files when the perspective king is on
   the e–h half of the board.
6. **Incremental accumulators** — each ply keeps per-perspective hidden accumulators;
   `acc_refresh` builds an accumulator from scratch and `acc_delta` applies
   make/unmake deltas incrementally.
7. **Alpha-beta negamax** — the main search in `search.hpp` returns scores from the
   side to move's point of view.
8. **Principal Variation Search** — zero-window searches verify non-first moves after
   the first move has established a bound.
9. **Transposition table** — keyed by the 64-bit Zobrist key, storing depth, score,
   bound, best move, and static eval.
10. **Aspiration windows** — each iteration searches around the previous score with a
    configurable window (`AspDelta`, default 20).
11. **Late Move Reductions** — depth reductions for late quiet moves with separate PV
    and history adjustments; the reduction table is rebuilt when tuning options change.
12. **Null Move Pruning** — applies at non-check nodes with adaptive reduction
    (`NMPRBase`, `NMPRDiv`).
13. **Futility and SEE pruning** — reverse futility pruning, futility pruning, late
    move pruning, SEE pruning, and quiescence delta pruning remove clearly losing
    lines.
14. **History and move ordering** — transposition-table move first, captures scored by
    static exchange evaluation, then killers, countermove, and history tables.
15. **Quiescence search** — searches captures and promotions with stand-pat cutoffs,
    SEE filtering, and delta pruning to resolve tactical sequences.
16. **UCI protocol** — `uci`, `isready`, `setoption`, `ucinewgame`, `position`, `go`,
    `stop`, `eval`, `perft`, `d`, and `quit`, with `go depth|nodes|movetime|wtime|
    btime|winc|binc|movestogo|infinite|searchmoves...`.

Search consumes the neural evaluation at every leaf and interior node; incremental
accumulators keep evaluation cost proportional to the number of changed features per
move rather than a full rescan of the board.

## Neural network architecture

The stable model is the Phase 15 E3 network:

| Property | Value |
|---|---|
| Format | `NZ15NNU1` |
| Layout | `shared_mirror` |
| Inputs | 864 shared features |
| Hidden layers | H128 / H2=32 |
| Activation | ReLU |
| Parameters | 114,881 |
| Output scale | 100 cp |
| File size | 459,560 bytes |

```
features(white, mirrored) ─┐
                           ├─ shared 864→128 ReLU ─┐
features(black, mirrored) ─┘                       ├─ 256→32 ReLU → 1 → ×100 cp
        accumulator rows                           │
        (incremental deltas on make/unmake)        └─ w1/b1 then w2/b2
```

**How shared weights and mirroring work (architectural facts):** both perspectives
index the same 864-row weight table, so one embedding table serves white and black.
In `shared_mirror`, the king's file in perspective-normalized coordinates is mirrored
to the a–d half and mapped to one of 8 king buckets; piece squares are horizontally
mirrored when the king sits on files e–h. The resulting 96 king-interaction features
are appended to the 768 piece-square features. These properties reduce parameter
count and share king-side patterns; the measured strength and speed effects are
reported in [`docs/novazero/BENCHMARKS.md`](docs/novazero/BENCHMARKS.md) (E3 vs E2
direct match +59.8 Elo [27.6, 92.2], 400 games).

## Training pipeline

Phase 15 training uses the clean dataset produced in Phase 14 and the config-driven
trainer `experimental/phase15/tools/train15.py` (see
[`docs/novazero/TRAINING.md`](docs/novazero/TRAINING.md) for full details):

- **Data provenance:** `artifacts/phase14/datasets/sf12_wdl/train.npz` (734,709 rows,
  sha256 `5e63e8e7f3142bb01ed10faac6ac3e7e986b8a463b69248215cb89115926389b`), derived
  from `artifacts/phase13/datasets/expanded_sf10/train.npz` and relabeled with
  Stockfish 19 at depth 12 plus WDL. Provenance is recorded in
  `artifacts/phase14/datasets/sf12_wdl/train_manifest.json`.
- **Position representation:** each row stores a FEN, target score `cp`, `wdl` vector,
  and `phase` label; features are extracted from the FEN by `features15.py`.
- **Splits:** frozen validation `artifacts/phase14/datasets/frozen_deep/val.npz`
  (18,871 rows, sha256 `c9dae1cc1e7ddc69225905738fd6bd9c173bd3792263524309aafc04afbdb897`)
  and frozen tests `test_v4` (7,064), `test_b3` (7,774), `test_b4_clean` (8,510). The
  Phase 14 leakage audit records zero overlap (`artifacts/phase14/preservation/leakage_audit.json`).
- **Supervision:** centipawn targets clipped to ±2000 cp and scaled by 1/100; optional
  WDL auxiliary head.
- **Objective:** smooth L1 (Huber) loss with beta 2.0, AdamW, cosine learning-rate
  schedule, batch size 4096, gradient clipping 5.0.
- **Phase 15 E3 configuration:** `configs/phase15_e3_h128_shared_mirror_relu_e40.yaml`
  — 40 epochs (best epoch 18 in the model card), learning rate 0.002 → 0.00005,
  weight decay 1e-5, seed 15, 2 threads, `wdl_weight = 0.0`.
- **Checkpoint and selection:** each epoch is validated; the best validation checkpoint
  is exported to `nnue.nz15` with a `model_card.json`. Seven candidates E1–E7 were
  trained for 40 epochs; E3 was selected by offline metrics, frozen-benchmark results,
  performance budget, and fixed-node matches (`artifacts/phase15/registry.json`).

## Historical development

| Version | Architecture and focus | Outcome |
|---|---|---|
| Phase 13 / NovaZero3_GMStyle (v3.0.0) | Hybrid NNUE H128 (1,728 inputs, ReLU, 225,601 params, NZ13HKP1), clean labels, search tuning | Promoted stable 2026-12-20 |
| Phase 14 | Data relabel repair, expanded hybrid and WDL variants, `hyb2` 14,016-input variant, search ablations | Clean `exp_hyb_h128_sf12` statistically level with Phase 13 (+7.6 Elo at 6,000 nodes, 1,000 games; CI includes 0); `hyb2` −105.7 Elo; no promotion |
| Phase 15 | Shared-mirror NNUE (864 inputs), H128/H2=32, training redesign to 40 epochs, CounterMove fix | E3 selected: +95.2 Elo vs Phase 13 stable (400 games), +61.0 vs clean Phase 14 E1 on nz15, not promoted until this release |
| NovaZero4_GMStyle (v4.0.0) | Phase 15 E3 production release with verified binary, model, launcher, and docs | Current stable release |

Each generation targeted a specific diagnosed weakness: Phase 13 established the
hybrid NNUE baseline; Phase 14 fixed label noise and tested capacity/search variants
without finding a statistically convincing gain; Phase 15 reduced parameter count and
improved generalization through shared-mirror features and longer training, while
keeping inference within the CPU performance budget. Full history:
[`docs/novazero/phase15/PHASE15_FINAL_REPORT.md`](docs/novazero/phase15/PHASE15_FINAL_REPORT.md)
and [`docs/novazero/research/PHASE13_REPORT.md`](docs/novazero/research/PHASE13_REPORT.md),
[`docs/novazero/research/PHASE14_REPORT.md`](docs/novazero/research/PHASE14_REPORT.md).
Note that the Phase 15 final report predates the NovaZero4 promotion and describes the
experimental selection decision.

## Benchmark results

All matches use the `phase13_corrected_v1` protocol: 6,000 nodes per move unless a clock
is stated, 100-opening bank (`phase13_100`) with colour-reversed pairs giving 400 games,
seed 20261222, max 300 plies. Elo confidence intervals use profile-likelihood score.
Every match recorded 0 forfeits, 0 illegal moves, and 0 overruns. Full methodology and
offline metrics: [`docs/novazero/BENCHMARKS.md`](docs/novazero/BENCHMARKS.md).

| Match | Games | W-D-L (candidate) | Score % | Elo (95% CI) | Interpretation |
|---|---:|---|---:|---|---|
| E3 vs Phase 13 stable (same nz15 binary) | 400 | 230-64-106 | 65.50 | +95.2 [62.6, 128.3] | significant |
| E3 nz15 vs Phase 13 release nz13 binary | 400 | 266-34-100 | 70.75 | +140.0 [105.1, 175.9] | significant |
| E3 vs clean Phase 14 E1 (same nz15 binary) | 400 | 210-60-130 | 60.00 | +61.0 [29.0, 93.5] | significant |
| E3 nz15 vs clean Phase 14 E1 nz14 binary | 400 | 214-64-122 | 61.50 | +69.8 [37.7, 102.3] | significant |
| E3 vs Phase 14 E2 | 400 | 210-58-132 | 65.75 | +59.8 [27.6, 92.2] | significant |
| E2 vs Phase 13 stable | 400 | 202-62-136 | 58.25 | +50.0 [18.1, 82.1] | significant |
| E5 vs Phase 13 stable | 400 | 200-62-138 | 57.75 | +46.9 [15.0, 79.0] | significant offline, fails perf budget |
| E2 vs clean E1 | 400 | 176-44-180 | 49.50 | −3.1 [−35.5, +29.2] | inconclusive |
| CounterMove on vs off | 400 | 154-112-134 | 52.50 | +13.6 [−16.5, +43.7] | inconclusive |
| E3 vs Phase 13 stable, 60+0 (1+0) | 40 | 21-9-10 | 63.75 | +79.3 [−19.0, +182.0] | preliminary, CI includes 0 |
| E3 vs Phase 13 stable, 180+0 (3+0) | 40 | 30-4-6 | 80.00 | +212.6 [96.7, 344.4] | preliminary clock sanity |

Frozen benchmark `artifacts/phase14/benchmarks/tactical_endgame_v1.json` (1,131 rows;
sha256 `1a9d1fbb92f233096f2cda53f522f7414034f015eb99034ad5f99c981d2e7a0c`), evaluated
at 6,000 nodes: E3 top-3 accuracy 76.48% vs 70.82% for Phase 13 stable and 72.50% for
clean Phase 14 E1. Offline test MAE (`test_b4_clean`): E3 135.38 cp vs 143.77 (Phase 13
stable) and 145.89 (clean Phase 14 E1).

Performance budget on the production binary
(`reports/phase15_stable_promotion/production_perf_v3.json`): 1,200,000 NPS at 6,000
nodes (minimum 866,309), mean depth 5.83 (minimum 5.6), mean wall time 94.9 ms at
100 ms movetime (maximum 110 ms). All checks pass.

## Installation and usage

### Obtaining and extracting the release

Clone the repository (the release files are committed in the tree):

```bash
git clone https://github.com/Lilith-VnK/NovaZero-Backup.git
cd NovaZero-Backup
```

Or, if you already have the repository, the release directory is
`release/NovaZero4_GMStyle/`. No build step is required to run the release binary.
To rebuild the engine from source on Linux x86-64:

```bash
g++ -O3 -std=c++17 -march=x86-64-v3 -fno-math-errno -Wall -Wextra -pthread \
  -o release/NovaZero4_GMStyle/engine/nz15 experimental/phase15/engine/uci.cpp
```

Rebuilding changes the binary hash; `tools/verify_release.py` and the launcher check
against the manifest hashes, so restore the original binary or update the release
metadata before running the verifier.

### Running the engine

Always use the launcher for the stable release. It checks the engine and model
SHA-256 hashes, selects the stable model through `NZ15_EVALFILE`, and identifies the
engine as `NovaZero4_GMStyle`:

```bash
printf 'uci\nisready\nucinewgame\nposition startpos\ngo depth 12\nquit\n' \
  | release/NovaZero4_GMStyle/NovaZero4_GMStyle
```

Connect a compatible UCI chess GUI (for example Arena, CuteChess, or a Python
`chess.engine` harness) by setting the engine command to the absolute path of
`release/NovaZero4_GMStyle/NovaZero4_GMStyle` and working directory to the release
directory or repository root; the launcher resolves its own path, so no environment
variables need to be set. The stable model is selected automatically via
`config/runtime.json`. A direct Python client can use `python-chess`:

```python
import chess
import chess.engine

engine = chess.engine.SimpleEngine.popen_uci(
    "release/NovaZero4_GMStyle/NovaZero4_GMStyle",
    cwd=".",
)
board = chess.Board()
info = engine.analyse(board, chess.engine.Limit(depth=12))
print(info["score"], info["pv"][0])
engine.quit()
```

Manual UCI session commands that work with the release engine:

```
uci
isready
ucinewgame
position startpos
go depth 12
quit
```

### Configuration and UCI options

The launcher reads `release/NovaZero4_GMStyle/config/runtime.json` (paths, expected
SHA-256 hashes, launcher identity, environment variables). The engine accepts `setoption
name <Name> value <Value>` for:

| Option | Default | Range / Notes |
|---|---|---|
| `Hash` | 64 MB | 1–4096 MB transposition table |
| `Threads` | 1 | 1–1 (single-threaded search) |
| `EvalFile` | set by launcher | Path to the NNUE model (`NZ15NNU1` or legacy formats) |
| `CounterMove` | 1 | 0–1 countermove move ordering |
| `LMPBase`, `LMPQuad` | 3, 1 | Late move pruning tuning |
| `FutMargin`, `FutOffset` | 120, 80 | Futility pruning tuning |
| `RFPMargin`, `RFPMaxDepth` | 85, 6 | Reverse futility pruning |
| `NMPRBase`, `NMPRDiv` | 2, 5 | Null move reduction |
| `AspDelta` | 20 | Aspiration window |
| `HistMalus`, `HistMax` | 1, 4,194,304 | History heuristic |
| `LMRBaseM`, `LMRDivM`, `LMRPV`, `LMRHist`, `LMRMinDepth`, `LMRMinMove`, `LMRCap`, `LMRCapAdj` | 750, 2250, 1, 1, 3, 3, 0, 0 | LMR tuning |
| `SeePruneDepth`, `SeePruneMargin`, `QDelta`, `QSeeMin` | 0, 80, 180, 0 | SEE/quiescence pruning |

The exact option list and ranges are printed by `uci` from `experimental/phase15/engine/uci.cpp`.
Diagnostic commands: `eval` (static evaluation of current position), `perft <depth>`,
and `d` (board dump).

## System requirements

Tested environment (all release verification and test runs in this repository):

- Linux x86-64 (container on gVisor, kernel 4.19), 16 vCPU, 12 GiB RAM
- `g++` 12.2.0 (GCC, C++17) for building the engine
- Python 3.11.2 for the launcher, verifier, tests, and training tooling
- Python packages: `python-chess` 1.11.2, NumPy 2.4.6, PyYAML, pytest (training also
  uses PyTorch 2.16.0+cpu)

Runtime requirements for the release:

- **CPU:** x86-64 with AVX2 and FMA. The production binary is compiled with
  `-march=x86-64-v3` and uses AVX2/FMA intrinsics in NNUE code; older CPUs that lack
  these instructions are not supported by the shipped binary. Other architectures
  may work by rebuilding from source without those flags, but that configuration is
  not tested here.
- **Operating system:** Linux x86-64 is tested. The launcher is Python 3 standard
  library plus `subprocess`/`hashlib`/`json`; other POSIX or Windows systems are
  theoretically possible with Python 3, but not verified by this project.
- **Memory:** the engine's default hash is 64 MB; the model is under 0.5 MB; a UCI
  session needs well under 1 GiB RAM. The verifier runs self-play and benchmark games
  and used a 12 GiB machine.
- **Model storage:** `weights/nnue_phase15_e3_shared_mirror_h128.nz15` (459,560 bytes).
- **Python for training/verification:** Python 3.11 with `python-chess`, NumPy,
  PyYAML, pytest; PyTorch CPU for training. Dataset files (hundreds of MB) and feature
  caches are required only for retraining/evaluation from scratch and live under
  `artifacts/`.

## Repository structure

| Path | Contents |
|---|---|
| `release/` | Stable releases: `NovaZero4_GMStyle/` (current), `NovaZero3_GMStyle/`, `NovaZero2_GMStyle/`, `NovaZero1_GMStyle/`, plus `stable_release.json` registry |
| `experimental/phase15/` | Phase 15 engine source (`engine/`) and training/evaluation/match/verification tools (`tools/`), plus configs and reports |
| `experimental/phase14/`, `experimental/phase13/`, `experimental/phase12/` | Earlier phase toolchains (training, relabeling, benchmarks, verification) preserved for reproducibility |
| `artifacts/` | Per-phase generated artifacts: models, model cards, datasets, evaluation summaries, match results and PGNs, benchmark outputs, verification reports |
| `docs/novazero/` | Project documentation: `ARCHITECTURE.md`, `TRAINING.md`, `BENCHMARKS.md`, `RELEASES.md`, Phase 15 reports in `phase15/`, historical research reports in `research/` |
| `reports/` | Release promotion reports, snapshots, hashes, performance measurements, and HTML reports |
| `benchmarks/` | MAIA/MAIA2 benchmark tooling and historical reports |
| `configs/` | YAML configurations for training campaigns, benchmarks, matches, and the stable release mirror |
| `tests/` | pytest suite covering board/encoding/native code, phases 3–15, release promotions, and pipeline behavior |
| `novazero/` | Earlier Python engine/package modules (board, encoding, features, model, search, UCI, training and evaluation utilities) preserved from earlier phases |
| `native/` | Earlier C++ native extension sources (`api.cpp`, `board.hpp`, `nnue.hpp`, `search.hpp`, `mcts.hpp`, `Makefile`) |
| `arena/` | Node.js local live chess arena server from Phase 14 |
| `evals/` | Engine evaluation harness and JSONL eval sets |
| `backup/` | Backup inventory, checksums, exclusions, and backup-specific documentation (`backup/README.md`) |
| `tools/` | Ignored third-party tool locations (`stockfish/`, `lc0/`) with reproducible build scripts; not part of the release |
| `PLAN.md`, `CHANGELOG.md`, `README.md`, `pytest.ini`, `package.json`, `package-lock.json` | Project plan, changelog, entry-point docs, test config, and workspace manifest for the arena server |

`release/NovaZero4_GMStyle/` is self-contained and does not reference experimental paths.

## Testing and verification

Run the test suite from the repository root:

```bash
python3 -m pytest -q
```

The suite has 20 test modules covering board rules, encoding/features, native bindings,
UCI/model loading, perft, Phase 3–15 artifacts, release registry/config consistency,
and the NovaZero4 release verifier. Individual areas include:

- **Unit tests:** move generation, perft, encoding/features, model format, search
  helpers (`tests/test_board.py`, `tests/test_encoding_features.py`,
  `tests/test_native.py`, etc.).
- **Integration tests:** phase pipelines and promotion invariants
  (`tests/test_phase13_stable_promotion.py`, `tests/test_phase15.py`).
- **UCI tests:** engine handshake, model selection, identity through the launcher,
  legal moves and bestmove replies (`tests/test_phase15.py`,
  `tests/test_phase15_stable_promotion.py`).
- **Perft:** start position and Kiwipete depths checked by the release verifier and
  native/engine tests.
- **Model loading:** model header validation and SHA-256 checks in the release
  verifier and tests, including corrupted-model failure behavior.
- **Benchmark protocol audits:** match summaries, zero-forfeit/illegal/overrun checks,
  W-D-L/score/Elo consistency, opening-bank metadata.
- **Release integrity:** `release/NovaZero4_GMStyle/tools/verify_release.py` verifies
  manifest/checksum hashes, registry consistency, prior-release preservation, UCI
  handshake, direct engine loading, perft, eval/search legality, and complete games.
- **SHA-256 verification:** `checksums.sha256`, manifest entries, and registry fields.

Release verification command:

```bash
python3 release/NovaZero4_GMStyle/tools/verify_release.py \
  --report reports/phase15_stable_promotion/runtime_verification.json
```

Current verified results: the release verifier exits 0 with `PROMOTION_SUCCESS` and
all nine checks passing (`files_and_manifest`, `model_and_runtime_config`,
`stable_registry`, `previous_release_preserved`, `uci_handshake_wrapper`,
`direct_engine_model_loading`, `perft`, `eval_search_legal_moves`, `complete_games`).
`python3 -m pytest -q` passes all 209 tests. The Phase 15 artifact verifier
(`python3 experimental/phase15/tools/verify_phase15.py`), Phase 14 verifier
(`python3 experimental/phase14/tools/verify_phase14.py`), and Phase 13 completion
verifier (`python3 experimental/phase13/tools/verify_completion.py`) are kept for
historical integrity checks.

## Known limitations

- **No human-calibrated Elo:** internal match Elo is measured at 6,000 nodes or short
  time controls; no rating against humans or external rating pools is established.
- **Tactical and endgame weaknesses:** the frozen benchmark shows 76.48% top-3 move
  match and 8.31% blunders (cp loss >300) at 6,000 nodes for E3; endgame MAE on the
  validation set is higher (178.15 cp) than opening (61.34 cp) and middlegame
  (158.69 cp).
- **Limited time-control validation:** fixed-node matches are the primary evidence;
  clock matches cover only 40 games each (60+0 and 180+0), and the 60+0 CI includes
  zero, so longer time controls are not fully validated.
- **Hardware dependence:** NPS and depth measurements depend on CPU, AVX2/FMA support,
  and load; the budget was measured on the tested Linux x86-64 machine.
- **Single-threaded search:** `Threads` is clamped to 1 in this release.
- **Experimental features excluded from stable:** E4–E7 candidates (SCReLU/CReLU,
  H256, endgame phase weighting), Phase 14 `hyb2`/WDL head variants, and Phase 15
  search experiments are not part of the stable release. WDL head training exists in
  tooling but has `wdl_weight = 0` in E3.
- **Platform support:** only Linux x86-64 with AVX2/FMA was tested; Windows/macOS or
  non-AVX2 builds are not verified.
- **No project-wide license file:** licensing status is documented per component in
  `release/NovaZero4_GMStyle/LICENSE_AUDIT.md`; do not assume an open-source license
  for the whole repository.

## Development and contribution

Experimental development is organized by phase under `experimental/phaseN/` with
matching outputs under `artifacts/phaseN/` and reports under `docs/novazero/` or
`docs/novazero/research/`:

1. **Train a model:** add a YAML config under `configs/` and run
   `python3 -m experimental.phase15.tools.run_campaign <config.yaml>` (resumable;
   `train15.py --config <yaml>` trains one candidate). Models and model cards land in
   `artifacts/phase15/models/<name>/`.
2. **Benchmark a candidate:** run `experimental/phase15/tools/evaluate_candidates15.py`
   with `--candidate name=path --offline --benchmark --perf` to update
   `artifacts/phase15/eval/summary.json`.
3. **Play matches:** use `experimental/phase15/tools/run_matches15.py` with
   `--name`, `--out`, `--cand-eval`, and `--opp-eval` for frozen-node matches; match
   summaries record W-D-L, Elo CI, and zero-forfeit checks.
4. **Preserve history:** do not overwrite earlier models, releases, or datasets; add a
   new model directory or release directory and update the registry only through a
   documented promotion with a fresh verifier run.
5. **Reproduce tests and verification:** run `python3 -m pytest -q` and the relevant
   phase verifier before proposing a change; for a stable promotion, also run
   `verify_release.py` and preserve a snapshot/hash of the previous release.
6. **Propose improvements:** include the config, model/artifact paths, offline and
   benchmark metrics, match protocol, confidence intervals, and a passing verifier or
   regression evidence. Changes that only affect experimental phases should stay out
   of `release/`.

## Licensing and credits

- No repository-wide license file is established (`LICENSE_AUDIT.md` in each release
  records component-level provenance). The Phase 15 model weights and engine source are
  original project artifacts trained and written in this repository.
- Training data uses CC0 Lichess human games with Stockfish 19 depth-12 labels. The
  Stockfish binary (GPLv3) is used offline for label generation only and is not
  redistributed; it lives under the ignored `tools/stockfish/` path.
- Tooling credits: `python-chess` (UCI/GUI test driver), NumPy, PyTorch, PyYAML, and
  pytest; MAIA/MAIA2 benchmark tooling and reports under `benchmarks/`. External
  engines and research sources are recorded in
  `docs/novazero/research/SOURCE_REGISTRY.md` and
  `docs/novazero/research/ENGINE_ECOSYSTEM.md`.
- Historical releases `NovaZero1_GMStyle`, `NovaZero2_GMStyle`, and
  `NovaZero3_GMStyle` retain their own `LICENSE_AUDIT.md` files.

## Roadmap (future research, not implemented)

The following directions are candidates for future phases and are not present in the
current stable release:

- Advanced NNUE features and architectures (for example richer king/pawn interaction
  layouts beyond shared-mirror, or alternative activation/layer configurations after
  profiling inference cost).
- Improved endgame evaluation and specialized endgame training/curricula.
- Policy-guided search and move ordering learned from data.
- Self-play reinforcement learning to complement Stockfish-labeled supervision.
- Multi-head networks (WDL and phase-aware heads) with calibrated training targets.
- Search optimization (time management, deeper reduction tuning, parallel search).
- Training-data expansion and relabeling at higher depth or broader position coverage.
- Focused tactical-performance benchmarks and harder frozen test suites.

See [`docs/novazero/phase15/PHASE15_FINAL_REPORT.md`](docs/novazero/phase15/PHASE15_FINAL_REPORT.md)
and `PLAN.md` for prior research findings and open questions.
