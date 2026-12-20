#!/bin/bash
# Continue H128 vs H256 stages 2-5 (cumulative 200 -> 1000 games) for 6000 and 12000 nodes.
set -euo pipefail
ROOT=artifacts/phase13/h128_vs_h256_large_gauntlet
ENGINE=experimental/phase13/engine/nz13
EVAL_C=artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13
EVAL_O=artifacts/phase13/models/exp_kb1_h256_e12/nnue_hkp.nz13
for TC in 6000 12000; do
  for ST in 2 3 4 5; do
    SEED=$((12 + ST))
    RAWDIR="$ROOT/raw/$TC"
    TDIR="$ROOT/logs/transcripts_${TC}_stage${ST}"
    mkdir -p "$RAWDIR" "$TDIR"
    if [ -f "$RAWDIR/stage${ST}_200.json" ]; then
      echo "skip existing stage $ST tc $TC"
      continue
    fi
    echo "=== tc=$TC stage=$ST seed=$SEED start $(date -u +%FT%TZ) ==="
    python3 -m experimental.phase13.tools.match_v2 \
      --candidate-cmd "$ENGINE" --candidate-env "NZ13_EVALFILE=$EVAL_C" \
      --candidate-name exp_hyb_h128 \
      --opponent-cmd "$ENGINE" --opponent-env "NZ13_EVALFILE=$EVAL_O" \
      --opponent-name exp_kb1_h256_e12 \
      --tc "nodes:$TC" --games 200 --workers 6 --max-plies 200 --seed "$SEED" \
      --openings "$ROOT/openings/stage${ST}_100.json" \
      --out "$RAWDIR/stage${ST}_200.json" \
      --pgn "$RAWDIR/stage${ST}_200.pgn" \
      --transcript-dir "$TDIR" \
      > "$ROOT/logs/run_${TC}_stage${ST}.log" 2>&1
    echo "=== tc=$TC stage=$ST done $(date -u +%FT%TZ) ==="
  done
done
echo ALL_STAGES_DONE
