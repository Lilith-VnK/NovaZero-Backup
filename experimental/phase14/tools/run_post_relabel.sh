#!/bin/bash
# Phase 14 post-relabel pipeline: waits for the running relabel job, then builds the
# frozen benchmark, trains E1-E3, evaluates models offline and on the frozen benchmark.
set -u
cd /vercel/sandbox/repo || exit 1
J=/vercel/sandbox/.mini/jobs/${WAIT_JOB:-p14-relabel2}/exit
mkdir -p artifacts/phase14/logs artifacts/phase14/eval artifacts/phase14/benchmarks
while [ ! -f "$J" ]; do sleep 15; done
rc=$(cat "$J")
echo "relabel exit code: $rc"
if [ "$rc" != "0" ]; then echo "RELABLE_FAILED"; exit 1; fi

if [ ! -f artifacts/phase14/benchmarks/manifest.json ]; then
  python3 -u -m experimental.phase14.tools.benchmarks14 build --config configs/phase14_bench.yaml \
    > artifacts/phase14/logs/bench_build.log 2>&1 || { echo "BENCH_BUILD_FAILED"; exit 1; }
fi
echo "BENCH_BUILD_DONE"

for c in e1_hybrid_h128_sf12 e2_hybrid_h128_sf12_wdl e3_hyb2_h128_sf12; do
  out=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/phase14_$c.yaml'))['out_dir'])")
  if [ ! -f "$out/model_card.json" ]; then
    python3 -u -m experimental.phase14.tools.train14 --config configs/phase14_$c.yaml \
      > artifacts/phase14/logs/train_$c.log 2>&1 || { echo "TRAIN_${c}_FAILED"; exit 1; }
  fi
  echo "TRAIN_${c}_DONE"
done
echo "TRAIN_ALL_DONE"

SETS="artifacts/phase14/datasets/frozen_deep/test_v4.npz artifacts/phase14/datasets/frozen_deep/test_b3.npz artifacts/phase14/datasets/frozen_deep/test_b4_clean.npz"
declare -A MODELS=(
  [baseline_h128_phase13]=artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13
  [exp_hyb2_h128_sf10]=artifacts/phase14/models/exp_hyb2_h128_sf10/nnue.nz14
  [exp_hyb_h128_sf12]=artifacts/phase14/models/exp_hyb_h128_sf12/nnue.nz14
  [exp_hyb_h128_sf12_wdl]=artifacts/phase14/models/exp_hyb_h128_sf12_wdl/nnue.nz14
  [exp_hyb2_h128_sf12]=artifacts/phase14/models/exp_hyb2_h128_sf12/nnue.nz14
)
for name in baseline_h128_phase13 exp_hyb2_h128_sf10 exp_hyb_h128_sf12 exp_hyb_h128_sf12_wdl exp_hyb2_h128_sf12; do
  python3 -u -m experimental.phase14.tools.eval_models --model "${MODELS[$name]}" --sets $SETS \
    --out artifacts/phase14/eval/offline_$name.json > artifacts/phase14/logs/eval_offline_$name.log 2>&1 \
    && echo "EVAL_OFFLINE_${name}_DONE" || echo "EVAL_OFFLINE_${name}_FAILED"
done

for name in baseline_h128_phase13 exp_hyb2_h128_sf10 exp_hyb_h128_sf12 exp_hyb_h128_sf12_wdl exp_hyb2_h128_sf12; do
  python3 -u -m experimental.phase14.tools.benchmarks14 run \
    --frozen artifacts/phase14/benchmarks/tactical_endgame_v1.json \
    --candidate-cmd experimental/phase14/engine/nz14 \
    --candidate-env "NZ14_EVALFILE=${MODELS[$name]}" \
    --candidate-name "$name" --go "nodes 6000" --workers 16 --child-depth 14 \
    --out artifacts/phase14/benchmarks/${name}_nodes6000.json \
    > artifacts/phase14/logs/bench_${name}_nodes6000.log 2>&1 \
    && echo "BENCH_${name}_DONE" || echo "BENCH_${name}_FAILED"
done
echo "POST_RELABEL_PIPELINE_DONE"
