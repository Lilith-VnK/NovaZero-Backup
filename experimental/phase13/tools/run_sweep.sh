#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/../../.."
mkdir -p artifacts/phase13/logs
run() {
  echo "=== $* start $(date -u +%H:%M:%S)"
  python3 -m experimental.phase13.tools.train_hkp "$@" >> artifacts/phase13/logs/train_sweep.log 2>&1
  echo "=== $* exit $? $(date -u +%H:%M:%S)"
}
: > artifacts/phase13/logs/train_sweep.log
run --variants kb1_h256 --king-buckets 1 --epochs 8 --lr 2e-3 --wd 1e-5
run --variants kb8_h64_wd --king-buckets 8 --epochs 12 --lr 1e-3 --wd 2e-2
run --variants kb8_h128_wd --king-buckets 8 --epochs 12 --lr 1e-3 --wd 2e-2
echo SWEEP_DONE
