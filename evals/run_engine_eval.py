"""Structured evaluation runner for NovaZero engine releases.

Runs evals/phase5_engine_eval.jsonl (60 real positions from the player-disjoint
frozen test split of artifacts/phase5/data_gm_v4) against a baseline and candidate
release, grades each case with structured checks, and reports per-tag pass rates,
latency and local cost. Exits non-zero when the candidate misses its thresholds.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_DATASET = ROOT / "evals/phase5_engine_eval.jsonl"
DEFAULT_BASELINE = ROOT / "release/NovaZero1_GMStyle/weights/nnue_primary.npz"
DEFAULT_CANDIDATE = ROOT / "release/NovaZero2_GMStyle/weights/nnue_primary.npz"
DEFAULT_OUT = ROOT / "artifacts/phase5/evals/results.json"

# Shipping thresholds for the candidate release (structured checks, no model grader).
THRESHOLDS = {
    "bestmove_legal": {"overall": 1.0, "slice:regression": 1.0},
    "native_python_parity": {"overall": 1.0, "slice:regression": 1.0},
    "wdl_top1_matches_target": {"overall": 0.45, "slice:regression": 0.40},
    "policy_top3_contains_played": {"overall": 0.30, "slice:regression": 0.30},
}
PARITY_TOL = 1e-4


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def evaluate(weights: Path, cases: list[dict], depth: int) -> dict:
    from novazero import board as B
    from novazero import native as N
    from novazero.encoding import legal_policy_map
    from novazero.features import extract_features, extract_features_v2
    from novazero.model_eval import ModelEvaluator

    ev = ModelEvaluator(str(weights))
    N.load_model(str(weights))
    checks = ["bestmove_legal", "native_python_parity", "wdl_top1_matches_target", "policy_top3_contains_played"]
    passed = {k: 0 for k in checks}
    per_tag = {}
    latencies_ms = []
    for case in cases:
        bd = B.Board(case["fen"])
        exp = case["expected"]
        t0 = time.perf_counter()
        result = N.search_fen(case["fen"], max_depth=depth)
        feats = extract_features_v2(bd) if ev.feature_version == 2 else extract_features(bd)
        wdl, logits = ev.forward_features(feats)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        nat_wdl, _ = N.eval_fen(case["fen"])
        legal_map = legal_policy_map(bd)
        pis = sorted(legal_map)
        top3 = [pis[j] for j in np.argsort(-logits[pis])[:3]]
        outcomes = {
            "bestmove_legal": bool(exp["bestmove_legal"]) and result["best_move"] in bd.legal_moves(),
            "native_python_parity": float(np.max(np.abs(nat_wdl - wdl))) < PARITY_TOL,
            "wdl_top1_matches_target": int(wdl.argmax()) == int(np.argmax(exp["wdl_target"])),
            "policy_top3_contains_played": exp["played_policy_idx"] in top3,
        }
        for name, ok in outcomes.items():
            passed[name] += int(ok)
        for tag in case["tags"]:
            bucket = per_tag.setdefault(tag, {"n": 0, **{k: 0 for k in checks}})
            bucket["n"] += 1
            for name, ok in outcomes.items():
                bucket[name] += int(ok)

    n = len(cases)
    overall = {k: passed[k] / n for k in checks}
    tags = {}
    for tag, bucket in sorted(per_tag.items()):
        tags[tag] = {"n": bucket["n"], **{k: bucket[k] / bucket["n"] for k in checks}}
    return {
        "weights": str(weights.relative_to(ROOT)) if weights.is_relative_to(ROOT) else str(weights),
        "cases": n,
        "checks": checks,
        "overall": overall,
        "overall_pass": {k: passed[k] for k in checks},
        "per_tag": tags,
        "latency_ms": {
            "mean": float(np.mean(latencies_ms)),
            "p95": float(np.percentile(latencies_ms, 95)),
            "total": float(np.sum(latencies_ms)),
        },
        "cost_usd": 0.0,
        "cost_note": "local CPU inference only; no API or model-grading spend",
    }


def check_thresholds(candidate: dict) -> dict:
    violations = []
    for name, limits in THRESHOLDS.items():
        for scope, floor in limits.items():
            value = candidate["overall"][name] if scope == "overall" else candidate["per_tag"][scope][name]
            if value < floor:
                violations.append({"check": name, "scope": scope, "value": value, "threshold": floor})
    return {"ok": not violations, "violations": violations, "thresholds": THRESHOLDS}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    ap.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    cases = load_cases(args.dataset)
    baseline = evaluate(args.baseline, cases, args.depth)
    candidate = evaluate(args.candidate, cases, args.depth)
    gate = check_thresholds(candidate)
    report = {
        "dataset": str(args.dataset.relative_to(ROOT)),
        "depth": args.depth,
        "baseline": baseline,
        "candidate": candidate,
        "gate": gate,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    for label, res in (("before", baseline), ("after", candidate)):
        print(f"[{label}] {res['weights']} n={res['cases']} latency_mean_ms={res['latency_ms']['mean']:.2f} cost_usd={res['cost_usd']}")
        for check in res["checks"]:
            print(f"  {check}: overall={res['overall'][check]:.3f} "
                  + " ".join(f"{tag}={res['per_tag'][tag][check]:.3f}" for tag in sorted(res["per_tag"])))
    print(f"gate_ok={gate['ok']} violations={gate['violations']}")
    return 0 if gate["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
