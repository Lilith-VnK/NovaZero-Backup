"""Assemble the Phase 8 results summary from real artifacts on disk.

Reads only files produced by Phase 5/6/7/8 runs; writes
artifacts/phase8/results_summary.json. Missing artifacts are reported, never
fabricated.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(".")

_LOAD_OK = {}


def _load(path: str):
    p = ROOT / path
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _bench_row(path: str) -> dict | None:
    rep = _load(path)
    if rep is None:
        return None
    opp = rep["opponents"][0]
    sprt = rep.get("sprt") or {}
    return {
        "games": opp["games"], "wins": opp.get("wins"), "draws": opp.get("draws"),
        "losses": opp.get("losses"), "score": opp.get("score"),
        "elo": opp.get("elo_estimate"), "elo_ci95_halfwidth": opp.get("elo_ci95_halfwidth"),
        "sprt_llr": sprt.get("llr"), "sprt_decision": sprt.get("decision"),
        "overruns": opp.get("nova_timing_overruns"), "forfeits": opp.get("forfeits_or_illegal"),
        "nova_mean_move_ms": opp.get("nova_mean_move_ms"),
        "nova_max_move_ms": opp.get("nova_max_move_ms"),
    }


def build() -> dict:
    t0 = time.time()
    out: dict = {
        "phase": 8,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "official_release": "release/NovaZero2_GMStyle (Phase 5); unchanged",
        "preserved": {
            "phase5_release": (ROOT / "release/NovaZero2_GMStyle").is_dir(),
            "phase7_models": (ROOT / "artifacts/phase7/models").is_dir(),
            "phase6_models": (ROOT / "artifacts/phase6/models").is_dir(),
            "phase7_promotion_decision": _load("artifacts/phase7/promotion_decision.json") is not None,
            "phase6_promotion_decision": _load("artifacts/phase6/promotion_decision.json") is not None,
            "gm_v4_dataset": (ROOT / "artifacts/phase7/gm_broadcast_v4/manifest.json").exists(),
        },
    }

    continuation = _load("artifacts/phase8/benchmarks/p8_movetime100_continuation.json")
    out["benchmark_100ms_continuation"] = (
        {"path": "artifacts/phase8/benchmarks/p8_movetime100_continuation.json",
         **_bench_row("artifacts/phase8/benchmarks/p8_movetime100_continuation.json")}
        if continuation else {"status": "not_finished"})

    ablations = {}
    for ab in ("no_style", "no_policy", "no_neural", "no_second", "no_lmr", "with_check_ext"):
        row = _bench_row(f"artifacts/phase8/ablations/p8_{ab}.json")
        if row:
            ablations[ab] = row
    out["component_ablations_movetime100_64g"] = ablations

    ni = _load("artifacts/phase8/neural_investigation.json")
    out["neural_investigation"] = {
        "path": "artifacts/phase8/neural_investigation.json",
        "models": {k: {es: r["overall"] for es, r in m.get("eval_sets", {}).items()}
                   for k, m in (ni or {}).get("models", {}).items()},
        "spearman_top1_vs_elo": (ni or {}).get("strength_correlation", {}).get("spearman_top1_vs_elo"),
    } if ni else {"status": "missing"}

    sr = _load("artifacts/phase8/style_report.json")
    out["gm_v4_style"] = {
        "path": "artifacts/phase8/style_report.json",
        "models": {name: {"policy_top1": m["overall"]["policy_top1"],
                          "policy_ce": m["overall"]["policy_ce"],
                          "type_accuracy": m["overall"]["type_accuracy"],
                          "soundness": m.get("soundness_style_top1")}
                   for name, m in (sr or {}).get("models", {}).items()},
    } if sr else {"status": "missing"}

    out["technology_update"] = "docs/novazero/research/PHASE8_TECHNOLOGY_UPDATE.md"
    out["elapsed_sec"] = round(time.time() - t0, 2)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/phase8/results_summary.json")
    args = ap.parse_args(argv)
    summary = build()
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("phase", "created_utc", "benchmark_100ms_continuation")}, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
