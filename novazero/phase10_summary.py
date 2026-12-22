"""Assemble the Phase 10 results summary from real artifacts on disk.

Reads only files produced by Phase 5-10 runs; writes
artifacts/phase10/results_summary.json, artifacts/phase10/experiment_registry.json,
artifacts/phase10/promotion_decision.json and artifacts/phase10/preservation/baseline_hashes.json.
Missing artifacts are reported as pending/missing, never fabricated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(".")
PHASE5 = "release/NovaZero2_GMStyle"
OUT = "artifacts/phase10"

PRESERVED_FILES = (
    "release/NovaZero2_GMStyle/weights/nnue_primary.npz",
    "release/NovaZero2_GMStyle/weights/nnue_secondary.npz",
    "release/NovaZero2_GMStyle/weights/style_head.npz",
    "release/NovaZero2_GMStyle/manifest.json",
    "artifacts/phase7/results_summary.json",
    "artifacts/phase7/promotion_decision.json",
    "artifacts/phase8/results_summary.json",
    "artifacts/phase8/promotion_decision.json",
    "artifacts/phase9/results_summary.json",
    "artifacts/phase9/promotion_decision.json",
    "artifacts/phase9/neural_investigation_draw05.json",
    "artifacts/phase9/evaluator_comparison_draw05.json",
    "artifacts/phase9/benchmarks/p9_gate_draw05_nodes6000.json",
    "artifacts/phase9/benchmarks/p9_gate_draw05_nodes12000.json",
    "artifacts/phase9/benchmarks/p9_gate_draw05_movetime100_clean.json",
    "docs/novazero/research/PHASE9_REPORT.md",
)

CONFIRM_ARMS = ("T050", "T075")
BUDGETS = ("nodes12000", "movetime100")


def _load(path: str):
    p = ROOT / path
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _write(path: str, data) -> None:
    p = ROOT / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=1, sort_keys=False) + "\n")


def _sha256(path: str) -> str | None:
    p = ROOT / path
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _bench_row(path: str) -> dict | None:
    rep = _load(path)
    if rep is None:
        return None
    opp = rep["opponents"][0]
    tc = rep.get("time_control") or {}
    if tc.get("mode") == "movetime":
        tc_label = f"{tc.get('movetime_ms')} ms/move"
    elif tc.get("mode") == "nodes":
        tc_label = f"{tc.get('nodes')} nodes/move"
    else:
        tc_label = rep.get("time_control_str")
    return {
        "path": path,
        "engine": rep.get("engine"),
        "opponent": opp.get("name"),
        "time_control": tc_label,
        "games": opp.get("games"),
        "wins": opp.get("wins"),
        "draws": opp.get("draws"),
        "losses": opp.get("losses"),
        "score": opp.get("score"),
        "elo": opp.get("elo_estimate"),
        "elo_ci95_halfwidth": opp.get("elo_ci95_halfwidth"),
        "sprt": {"llr": opp.get("llr"), "decision": opp.get("sprt_decision")},
        "nova_timing_overruns": opp.get("nova_timing_overruns"),
        "forfeits_or_illegal": opp.get("forfeits_or_illegal"),
        "nova_mean_move_ms": opp.get("nova_mean_move_ms"),
        "nova_max_move_ms": opp.get("nova_max_move_ms"),
        "openings": rep.get("openings"),
    }


def verify_preservation() -> dict:
    """Hash frozen Phase 5-9 files once, then always compare against the recorded hashes."""
    path = f"{OUT}/preservation/baseline_hashes.json"
    recorded = _load(path)
    if not recorded:
        recorded = {rel: {"sha256": _sha256(rel)} for rel in PRESERVED_FILES}
        _write(path, recorded)
    mismatches = []
    missing = []
    for rel, rec in sorted(recorded.items()):
        cur = _sha256(rel)
        if cur is None:
            missing.append(rel)
        elif cur != rec.get("sha256"):
            mismatches.append({"path": rel, "expected": rec.get("sha256"), "current": cur})
    phase9 = _load("artifacts/phase9/preservation/baseline_hashes.json") or {}
    p9_mismatch = [
        rel for rel, rec in sorted(phase9.items()) if _sha256(rel) != rec.get("sha256")
    ]
    return {
        "files_hashed": len(recorded),
        "all_match": not mismatches and not missing,
        "missing": missing,
        "mismatches": mismatches,
        "phase9_baseline_files": len(phase9),
        "phase9_baselines_all_match": bool(phase9) and not p9_mismatch,
        "phase5_release_present": (ROOT / PHASE5).is_dir(),
    }


def _calibration_rows() -> dict:
    cal = _load(f"{OUT}/calibration.json") or {}
    out = {}
    for name, e in cal.get("models", {}).items():
        if "error" in e:
            out[name] = {"error": e["error"]}
            continue
        row = {
            "src": e.get("src"),
            "temperature": e.get("temperature"),
            "val_before": e.get("val", {}).get("before"),
            "val_after": e.get("val", {}).get("after"),
            "test": {},
        }
        for set_name, r in e.get("test", {}).items():
            row["test"][set_name] = {
                "overall_before": r.get("before"),
                "overall_after": r.get("after"),
            }
        out[name] = row
    return out


def _calibration_benchmarks() -> dict:
    names = ("cal_gate_draw05_nodes6000", "cal_phase7_nodes6000", "cal_shared_nodes6000")
    return {n: _bench_row(f"{OUT}/benchmarks/{n}.json") for n in names}


def _scale_sweep() -> dict:
    rows = {
        "T050": _bench_row(f"{OUT}/benchmarks/sweep_T050_nodes6000.json"),
        "T075": _bench_row(f"{OUT}/benchmarks/sweep_T075_nodes6000.json"),
        "T100_raw": _bench_row("artifacts/phase9/benchmarks/p9_gate_draw05_nodes6000.json"),
        "T25093_calibrated": _bench_row(f"{OUT}/benchmarks/cal_gate_draw05_nodes6000.json"),
        "T400": _bench_row(f"{OUT}/benchmarks/sweep_T400_nodes6000.json"),
    }
    prereg = _load(f"{OUT}/preregistration.json") or {}
    out = {}
    for name, row in rows.items():
        if row is None:
            out[name] = None
            continue
        row = {k: v for k, v in row.items() if k != "openings"}
        out[name] = row
    return {
        "preregistration": {k: prereg.get(k) for k in ("experiment_id", "registered_before_run",
                                                       "hypothesis", "decision_rule")}
        if prereg else None,
        "cells": out,
    }


def _factorial() -> dict:
    prereg = _load(f"{OUT}/preregistration_e10_3.json") or {}
    design = (prereg.get("factorial_design") or {}).get("cells", {})
    cells = {}
    for name, c in design.items():
        row = _bench_row(c["benchmark_6000"])
        cells[name] = {
            "model": c["model"],
            "benchmark": row and {k: v for k, v in row.items() if k != "openings"},
        }
    return {
        "hypothesis": prereg.get("hypothesis"),
        "decision_rule": prereg.get("decision_rule"),
        "training": prereg.get("training"),
        "cells": cells,
    }


def _confirmation() -> dict:
    prereg = _load(f"{OUT}/preregistration_e10_4.json") or {}
    cells = {}
    pending = []
    for arm in CONFIRM_ARMS:
        cells[arm] = {}
        for budget in BUDGETS:
            name = f"confirm_{arm}_{budget}"
            row = _bench_row(f"{OUT}/benchmarks/{name}.json")
            if row is None:
                pending.append(name)
                cells[arm][budget] = None
            else:
                cells[arm][budget] = {k: v for k, v in row.items() if k != "openings"}
    return {
        "preregistration": {k: prereg.get(k) for k in ("experiment_id", "hypothesis",
                                                       "decision_rule", "registered_before_run")},
        "cells": cells,
        "pending": pending,
    }


def _ci_lower(row: dict | None) -> float | None:
    if not row or row.get("elo") is None or row.get("elo_ci95_halfwidth") is None:
        return None
    return row["elo"] - row["elo_ci95_halfwidth"]


def decide_promotion(confirm_cells: dict, screen_cells: dict, preservation: dict) -> dict:
    """Pre-registered rule: an arm is promoted only if its 95% Elo CI lower bound is
    positive against Phase 5 at both confirmation budgets AND on the 6000-node screen."""
    arms = {}
    for arm in CONFIRM_ARMS:
        budget_rows = confirm_cells.get(arm, {})
        checks = {}
        for budget in BUDGETS:
            row = budget_rows.get(budget)
            lo = _ci_lower(row)
            checks[budget] = {
                "available": row is not None,
                "elo": row.get("elo") if row else None,
                "ci_lower": lo,
                "positive_ci": lo is not None and lo > 0,
            }
        screen = screen_cells.get(arm)
        screen_lo = _ci_lower(screen)
        checks["screen_nodes6000"] = {
            "available": screen is not None,
            "elo": screen.get("elo") if screen else None,
            "ci_lower": screen_lo,
            "positive_ci": screen_lo is not None and screen_lo > 0,
        }
        arms[arm] = {
            "checks": checks,
            "confirmed": all(c["positive_ci"] for c in checks.values()),
        }
    promoted = [a for a, r in arms.items() if r["confirmed"]] if preservation.get("all_match") else []
    decision = "promote" if promoted else "no_promotion"
    failing = [
        f"{arm}:{key}"
        for arm, r in arms.items()
        for key, c in r["checks"].items()
        if not c["positive_ci"]
    ]
    return {
        "decision": decision,
        "promoted_candidates": promoted,
        "official_release": PHASE5,
        "arms": arms,
        "preservation_ok": bool(preservation.get("all_match")),
        "failing_checks": failing,
        "rule": (
            "Promotion requires a candidate whose 95% Elo CI lower bound vs Phase 5 is > 0 "
            "on the 6000-node screen and at both pre-registered confirmation budgets "
            "(12000 nodes/move and 100 ms/move, 96 games each), with Phase 5-9 baselines preserved."
        ),
    }


def _registry(calibration: dict, sweep: dict, factorial: dict, confirmation: dict) -> list[dict]:
    return [
        {
            "experiment_id": "E10-1",
            "title": "Temperature calibration and playing-strength effect",
            "hypothesis": (
                "Phase 9 candidate exports were uncalibrated while Phase 5 release weights were "
                "calibrated; fitting WDL temperature on union_v3 val should change validation "
                "CE/ECE and, if scale mismatch drove the Phase 9 regression, improve matched play."
            ),
            "artifacts": [
                f"{OUT}/calibration.json", f"{OUT}/benchmarks/cal_gate_draw05_nodes6000.json",
                f"{OUT}/benchmarks/cal_phase7_nodes6000.json", f"{OUT}/benchmarks/cal_shared_nodes6000.json",
            ],
            "result": {
                "temperatures": {k: v.get("temperature") for k, v in calibration.items()},
                "benchmarks": {
                    k: {"elo": v.get("elo"), "ci": v.get("elo_ci95_halfwidth")} if v else None
                    for k, v in _calibration_benchmarks().items()
                },
            },
            "verdict": "refuted_strength_gain",
        },
        {
            "experiment_id": "E10-2",
            "title": "WDL temperature dose-response sweep at 6000 nodes",
            "hypothesis": (
                "If WDL scale is coupled to search strength, intermediate temperatures between "
                "raw (1.0) and validation-fit (~2.5) improve matched-game Elo monotonically in "
                "the softening direction, or sharper (T<1) improves it; endpoint T=4.0 checks the "
                "opposite direction."
            ),
            "artifacts": [f"{OUT}/preregistration.json", f"{OUT}/benchmarks/sweep_T050_nodes6000.json",
                          f"{OUT}/benchmarks/sweep_T075_nodes6000.json",
                          f"{OUT}/benchmarks/sweep_T400_nodes6000.json"],
            "result": {
                "cells": {
                    k: {"elo": v.get("elo"), "ci": v.get("elo_ci95_halfwidth"),
                        "wdl": [v.get("wins"), v.get("draws"), v.get("losses")]}
                    for k, v in sweep.get("cells", {}).items() if v
                }
            },
            "verdict": "screen_only",
        },
        {
            "experiment_id": "E10-3",
            "title": "Shared vs gate x draw-weight factorial (6000 nodes)",
            "hypothesis": factorial.get("hypothesis"),
            "artifacts": [f"{OUT}/preregistration_e10_3.json",
                          f"{OUT}/models/shared_draw05/model_export.npz",
                          f"{OUT}/benchmarks/shared_draw05_nodes6000.json"],
            "result": {
                k: {"elo": v["benchmark"].get("elo"),
                    "ci": v["benchmark"].get("elo_ci95_halfwidth"),
                    "wdl": [v["benchmark"].get("wins"), v["benchmark"].get("draws"),
                            v["benchmark"].get("losses")]}
                if v["benchmark"] else None
                for k, v in factorial.get("cells", {}).items()
            },
            "verdict": "screen_only",
        },
        {
            "experiment_id": "E10-4",
            "title": "T=0.5 / T=0.75 confirmation at 12000 nodes and 100 ms/move",
            "hypothesis": (confirmation.get("preregistration") or {}).get("hypothesis"),
            "artifacts": [
                "configs/phase10_confirm_T050_nodes12000.yaml",
                "configs/phase10_confirm_T075_nodes12000.yaml",
                "configs/phase10_confirm_T050_movetime100.yaml",
                "configs/phase10_confirm_T075_movetime100.yaml",
                f"{OUT}/preregistration_e10_4.json",
            ],
            "result": {
                arm: {
                    budget: ({"elo": row.get("elo"), "ci": row.get("elo_ci95_halfwidth"),
                              "wdl": [row.get("wins"), row.get("draws"), row.get("losses")]}
                             if row else None)
                    for budget, row in budgets.items()
                }
                for arm, budgets in confirmation.get("cells", {}).items()
            },
            "verdict": "pending" if confirmation.get("pending") else "complete",
        },
    ]


def build_summary() -> dict:
    preservation = verify_preservation()
    audit = _load(f"{OUT}/audit.json") or {}
    calibration = _calibration_rows()
    sweep = _scale_sweep()
    factorial = _factorial()
    confirmation = _confirmation()
    screen = {
        arm: _bench_row(f"{OUT}/benchmarks/sweep_{arm}_nodes6000.json") for arm in CONFIRM_ARMS
    }
    decision = decide_promotion(confirmation.get("cells", {}), screen, preservation)
    decision["decided_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    decision["phase"] = 10
    decision["confirmation_pending"] = confirmation.get("pending")
    summary = {
        "phase": 10,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "preservation": preservation,
        "audit": audit,
        "dataset_structure": _load(f"{OUT}/dataset_structure.json"),
        "calibration_experiment": calibration,
        "calibration_benchmarks": _calibration_benchmarks(),
        "scale_sweep": sweep,
        "factorial_e10_3": factorial,
        "confirmation_e10_4": confirmation,
        "promotion_decision": decision,
    }
    registry = {
        "phase": 10,
        "generated_utc": summary["generated_utc"],
        "experiments": _registry(calibration, sweep, factorial, confirmation),
    }
    _write(f"{OUT}/results_summary.json", summary)
    _write(f"{OUT}/experiment_registry.json", registry)
    _write(f"{OUT}/promotion_decision.json", decision)
    return {"summary": summary, "registry": registry, "decision": decision}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None, help="optional path to also copy the summary JSON")
    args = parser.parse_args()
    out = build_summary()
    d = out["decision"]
    print(json.dumps({
        "decision": d["decision"],
        "promoted": d["promoted_candidates"],
        "failing_checks": d["failing_checks"],
        "preservation_ok": d["preservation_ok"],
        "confirmation_pending": d["confirmation_pending"],
    }, indent=1))
    if args.out:
        p = Path(args.out)
        p.write_text(json.dumps(out["summary"], indent=1) + "\n")


if __name__ == "__main__":
    main()
