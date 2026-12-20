# Training Method Research

Status tags: `understood`, `under_test`, `deferred`. Sources: `SOURCE_REGISTRY.md`.

## 1. Supervised learning from engine-labelled positions

### What the data is (S11)
- `Maxlegrec/ChessFENS`: 732M rows; each row: `fen` (white-to-move), `wdl` `[win, draw, loss]` for white-to-move,
  `policy` 1858 floats (probabilities, sum 1.0, illegal moves = -1), `game_winner` one-hot.
- Verified in this run on row group 0 (first 2000 rows all white to move; legal-set equality with python-chess after
  applying the castling/promotion encoding rules; 450/500 exact before castling normalization, all mismatches were
  `e1g1<->e1h1` / `e1c1<->e1a1`).
- Policy targets are strong-engine move distributions (Lc0 encoding). They are **not** human moves.

### Losses — `under_test`
- Policy: cross-entropy between model logits masked to legal moves and target distribution over legal moves.
  Invalid indices (target -1) masked out. Also report KL divergence and top-1 agreement with target argmax.
- WDL: soft cross-entropy against `wdl` (soft targets) — equivalent to optimising log-likelihood of the distribution;
  report log-loss and Brier score, plus calibration (expected vs actual).
- Multi-task: `loss = w_wdl * CE_wdl + w_policy * CE_policy` (configurable weights).
- Baselines on the frozen eval set: constant prior = train-set mean WDL; uniform policy over legal moves.

### Splits and leakage — design under test
- Split unit = "position cluster": piece-placement + side-to-move. All rows sharing a cluster go to exactly one split
  (train/val/test) by deterministic hash of the cluster id (seed fixed in config).
- Leakage check: assert zero cluster intersection between splits; report duplicate-FEN count removed.
- Frozen test set: written once by `prepare_data.py` with a SHA-256 manifest; `train.py` never reads test; `evaluate.py`
  reads test only for the final report. Val is used for checkpoint selection; test is reported once per release.

### Mirror augmentation
- Dataset rows are white-to-move. Mirroring vertically + swapping colours yields black-to-move samples (WDL unchanged
  relative to side to move, policy index mapped: squares flip rank `sq ^ 56`, castling `e1h1 <-> e8h8`, promotion
  suffix unchanged). Config flag `augment_mirror: true`.

## 2. Self-play reinforcement learning (AlphaZero family, S12/S02)
- Loop: generate games with MCTS guided by current net -> targets = game outcome (WDL) + visit-count policy ->
  train -> evaluate vs previous -> accept if stronger.
- lc0 implements this ecosystem for its 112-plane nets (S02); Stockfish's NNUE data comes from game/self-play
  positions with engine eval labels (S01/S03); PlentyChess uses 15B+ self-generated positions with self-distillation
  (S08).
- **NovaZero plan (Phase 2)**: start with policy+WDL net from Phase 1; PUCT self-play on CPU/native engine; gate
  checkpoints on frozen-eval loss; log games and target hashes. `deferred` (not Phase 1).

## 3. Other methods considered (assessment)

| Method | Expected value for NovaZero | Decision |
|---|---|---|
| Behaviour cloning from GM games | direct human-style signal | Phase 3 (needs human data; pgnmentor blocked -> use HF human-move datasets after license check) |
| Distillation from strong engine | already what S11 provides | used (Phase 1) |
| Self-distillation from own search | cheap improvement, used by S08 | Phase 2 |
| Preference / RLHF-like move ranking | possible for style alignment | Phase 3 hypothesis |
| Offline RL (e.g. CQL/IQL) | avoids self-play cost; research-level | deferred |
| Curriculum (easy -> hard positions) | plausible: start with low-material / high-entropy positions | Phase 2 experiment |
| Contrastive learning of position representations | no direct evidence for chess eval gain | rejected for now |
| Multi-task (WDL + policy + style) | shared representation, cheap | WDL+policy in Phase 1; style Phase 3 |
| Meta-learning / population-based training | expensive; needs many runs | deferred |
| Distributed training | not feasible on this machine | full-run recipe documented for GPU |

## 4. Training configuration (Phase 1)

- Config-driven YAML: `configs/smoke.yaml` (tiny CPU smoke run), `configs/full.yaml` (single-GPU recipe).
- Seeds: `seed` sets Python, numpy, torch; DataLoader generator seeded; deterministic dataset order by seed.
- Optimizer: AdamW, cosine or constant LR with warmup (config), grad clip.
- Mixed precision: `amp: true` uses `torch.autocast("cuda", bfloat16)` only when CUDA is available; CPU falls back to
  float32 and logs `amp_active: false`.
- Checkpointing every `checkpoint_every` steps + best-by-val checkpoint; each checkpoint records step, config hash,
  dataset manifest hash, git commit (if available), and its own SHA-256.
- Logging: `metrics.jsonl` per epoch (losses, accuracies, lr, time), `metrics.json` summary, `model.pt`,
  `model_export.npz`, `model_card.json`.

## 5. Compute sizing (honest estimates)

- Phase 1 smoke (CPU, 4 cores): H=64, H2=64, ~2.6M embedding params, 40960x64; 2-4k train rows, a few epochs ->
  minutes. This proves the pipeline, not strength.
- Full recipe (recommended hardware: 1x A100 80GB or 1x RTX 4090 24GB): H=1024 like Stockfish L1 (S01), 40960x1024
  = 42M embedding params (84MB fp32, ~42MB bf16; Adam ~250MB), batch 16384-65536 active features per batch, data
  50M-1B positions from S11 shards. Throughput on A100 with EmbeddingBag is bounded by embedding memory gather and
  optimizer update; expect hours-to-days per epoch over 50M positions. The exact full-run command is in
  `configs/full.yaml` and `docs/novazero/research/TECHNOLOGY_DECISION_RECORDS.md` (DDR-3).
- No GPU is available in this workspace (`torch.cuda.is_available() == False`), so no full-scale numbers are claimed.

## 6. Experimental integrity rules applied in code
- `train.py` reads only `train` and `val` splits; `evaluate.py` is the only consumer of `test`.
- Every metrics file records config, seed, data manifest hash, and checkpoint hash.
- Negative or flat results are reported as-is (e.g. if policy ordering does not reduce nodes).
