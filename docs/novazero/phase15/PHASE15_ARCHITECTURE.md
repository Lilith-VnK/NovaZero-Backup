# NovaZero Phase 15 — Architecture and Implementation Design

## 1. Goals derived from diagnosis

1. Remove wasted capacity discovered in Phase 13/14 (disjoint white/black embedding halves, no
   horizontal symmetry) without changing the engine interface or slowing inference.
2. Test modern bounded activations (clipped ReLU / SCReLU) and moderate capacity increases under a
   converged training schedule.
3. Fix the dead countermove heuristic in search while guaranteeing byte-exact compatibility with
   Phase 13/14 models and parity with the underlying search when the fix is disabled.
4. Keep every Phase 15 artifact separate from stable release and historical Phase 14 artifacts.

## 2. Model family (`NZ15NNU1`)

### 2.1 Formats

- Legacy (unchanged, loaded read-only): `NZ13HKP1` — Phase 13 release model
  `nnue_hkp_h128.nz13`; `NZ14NNU1` — Phase 14 hybrid `nnue.nz14` / `hyb2`.
- Phase 15 `NZ15NNU1` header (little-endian):
  `magic[8] "NZ15NNU1"`, `int32 version=1`, `int32 in_size`, `int32 hidden`, `int32 hidden2`,
  `float32 out_scale`, `int32 act`, `int32 layout`, then float32 rows:
  `emb[in_size × hidden]`, `b0[hidden]`, `fc1.weight[hidden2 × hidden]`, `fc1.bias[hidden2]`,
  `fc2.weight[hidden2]`, `fc2.bias[1]`.
  Exported by `experimental/phase15/tools/train15.py::export_nnue15`; loaded by
  `experimental/phase15/engine/nnue.hpp::NnueWeights::load`.

### 2.2 Layouts (`layout`, `in_size`)

| id | name | inputs | description |
|---:|---|---:|---|
| 0 | legacy | 1,728 | Phase 13/14 hybrid: persp-split base 12×64 + king-region persp-split 8×12, ×2 perspectives |
| 1 | shared | 864 | one weight table: base `(own×6+piece)×64 + s` (768) + king-region `768 + kb×12 + (own×6+piece)` (96) |
| 2 | shared_mirror | 864 | layout 1 with square `s ^= 7` (file flip) when perspective king (after colour flip) is on file ≥ e |
| 3 | legacy hyb2 | 14,016 | Phase 14 `hyb2` (load-only compatibility) |
| 4 | legacy per-king-bucket | `nb×1536` | generic Phase 13 `NZ13HKP1` (load-only compatibility) |

Perspective conventions (must match in trainer and engine):
`persp = 0` white to move, `1` black to move; `s = sq` if persp 0 else `sq ^ 56` (vertical flip);
`own = 0` for pieces of the perspective side; `king_bucket(persp, ksq)` mirrors the king file to a–d
and buckets by rank half (`(rank≥4 ? 4 : 0) + min(file, 7−file)`), symmetric under file mirroring.
For layout 2 mirroring also applies to the perspective king square in the base features; the bucket
is unchanged because it is file-symmetric.

### 2.3 Activations (`act`)

`0` ReLU `max(x,0)`; `1` CReLU `clamp(x,0,1)`; `2` SCReLU `clamp(x,0,1)²`. Applied to both hidden
layers (`h1` and `h2`), matching `train15.apply_act` and `nnue.hpp::apply_act`. Layer widths:
`H ∈ {128, 256}`, `H2 ∈ {32, 48, 64}` (hard limits `NNUE_MAX_H=256`, `NNUE_MAX_H2=64`).

Parameter counts (full table incl. output):
- legacy/shared/shared_mirror H128 H2=32: legacy 225,473; shared 113,057 (864×128 + 128 + 4096 + 32 + 32 + 1).
- shared H256 H2=48: 864×256 + 256 + 12288 + 48 + 48 + 1 = 233,825.

### 2.4 Inference

- Accumulators remain incremental: two perspective accumulators `acc[ply][2][H]` updated by
  `AccDelta` (removed/added piece list). For layout 2 the mirror decision is a function of the
  perspective king file; when a king moves, `acc_apply_delta` refreshes that perspective from scratch,
  otherwise delta update applies. Evaluation uses only the side-to-move accumulator
  (`acc[ply][pos.side]`), as before.
- `nnue_forward` = `h1 = act(acc + b0)`, `h2 = act(W1·h1 + b1)`, `out = (w2·h2 + b2) × scale`
  using AVX2+FMA when compiled with `-march=native` (same hot-loop structure as nz14).
- New UCI command `eval` prints the static evaluation for the current position (used by parity tests);
  new UCI option `CounterMove` (0/1, default 1); environment variable `NZ15_EVALFILE` (falls back to
  `NZ14_EVALFILE`).

## 3. Search changes in `experimental/phase15/engine`

Only one functional change, plus a gate:

- **Countermove fix.** `search_root` now sets `prev_move = m` for the root move being searched, and
  `negamax` saves `prev_move`, sets it to the move played before recursing, and restores it after
  `pos.unmake_move()` (before quiet-stat updates). With `CounterMove=0`, scoring and counter-table
  writes are disabled, reproducing Phase 14 search exactly.
- No other search parameter or algorithm was changed in Phase 15; all Phase 14 options
  (`LMR*`, `LMP*`, `Fut*`, `Rfp*`, `Nmp*`, `Hist*`, `SeePruneDepth`, `AspDelta`, `QDelta`, `QSeeMin`)
  remain exposed via UCI.

## 4. Training design (`experimental/phase15/tools/train15.py`)

- Data: Phase 14 clean dataset (`artifacts/phase14/datasets/sf12_wdl/train.npz`, 734,709 rows,
  SF19 depth-12 cp + WDL, sha256 `5e63e8e7…`) and frozen depth-14 `val.npz`, `test_v4`, `test_b3`,
  `test_b4_clean`. No new labels were generated (diagnosis showed label noise ≪ model error).
- Features: cached under `artifacts/phase15/features/` keyed by source sha256:
  `shared_*` and `shared_mirror_*` extracted in one pass by `features15.load_shared_features`;
  legacy layout reuses the read-only Phase 14 cache when present.
- Model: `nn.EmbeddingBag(in_size+1, H, mode="sum")` with zeroed padding row (row index `in_size`),
  `b0`, `fc1(H→H2)`, `fc2(H2→1)`. Optional WDL head `Linear(H2,3)` with cross-entropy weight.
- Objective: `smooth_l1_loss(pred, cp/100, beta=2.0)` (optional per-sample phase weights,
  mean-normalized), AdamW(lr∈{2e-3}, wd=1e-5), cosine decay to 5e-5, 40 epochs, batch 4096, seed 15,
  gradient clip 5.0, padding row re-zeroed after each step.
- Checkpoints: `checkpoint_last.pt` every epoch; `model.pt` + exported `nnue.nz15` at best val MAE;
  `metrics.jsonl` per epoch; `model_card.json` with config, source hashes, test metrics, param count,
  nnue/model sha256, timestamps.
- Reproducibility: deterministic seeds; threads=2; campaign runner
  `run_campaign.py` skips candidates with `model_card.json` and logs to `artifacts/phase15/logs/`.

## 5. Interfaces and compatibility

- `experimental/phase15/engine/nz15` is a strict superset of `nz14` for legacy models:
  with `CounterMove=0`, 19/19 sampled frozen-benchmark positions produced identical
  `(bestmove, score, PV)` to `nz14` at 6000 nodes.
- Phase 15 Python feature extraction and C++ inference agree: max |round(python_eval) − engine_eval| = 0
  on 8 positions for a shared_mirror/SCReLU smoke model.
- Stable release `release/NovaZero3_GMStyle/` and `release/stable_release.json` are untouched.

## 6. Tradeoffs and risks

| decision | benefit | cost / risk | mitigation |
|---|---|---|---|
| Shared perspective weights | ~2× data per parameter, half params | could lose colour-specific asymmetry (capture geometry etc.) | E2 vs E1 offline + matches; engine keeps legacy layout |
| Horizontal mirroring | enforces true eval symmetry, better generalization | loses any genuine left/right asymmetry (eval is symmetric, so expected neutral-positive) | E3 vs E2 offline + matches |
| SCReLU/CReLU | bounded activations, nonlinearity, matches modern NNUE practice | init/scale sensitivity, potential dead units if clip saturates | E4/E7 vs E3; learning-rate fixed for isolation |
| H256/H2=48 | more capacity for 153→ error gap | slower (~2× training), overfitting risk | E5 with same schedule; selected only if frozen tests and matches agree |
| Endgame 2× weights | target largest MAE phase | may hurt middlegame | E6; judged on full frozen tests and matches |
| Countermove fix | activates intended ordering signal | changes search behaviour; may be neutral or slightly negative at low depth | gated by `CounterMove`, matched with same net |

## 7. Performance budget

- Inference: `nz15` NPS at `go nodes 6000` must stay ≥ 90% of `nz14` on the same model and machine
  (baseline in `artifacts/phase15/diagnosis/engine_stats.json`: nz14 ≈ 0.93–0.96M NPS).
- Training: each candidate ≤ 15 min on 2 threads.
- Verification suite (`experimental/phase15/tools/verify_phase15.py`) enforces: historical hashes
  intact, parity tests pass, candidate hashes recorded, NPS within budget, benchmark outputs present.
