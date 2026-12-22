"""Assemble the Phase 9 results summary from real artifacts on disk.

Reads only files produced by Phase 5-9 runs; writes
artifacts/phase9/results_summary.json and artifacts/phase9/promotion_decision.json.
Missing artifacts are reported as pending/missing, never fabricated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(".")
PHASE5 = "release/NovaZero2_GMStyle"
CANDIDATES = ("p9_shared", "p9_phase2", "p9_piece4", "p9_gate", "p9_gate_draw05")
BENCH_EXPECTED = (
    "p9_gate_nodes6000", "p9_gate_nodes12000", "p9_gate_movetime50",
    "p9_gate_movetime100", "p9_gate_movetime1000", "p9_phase7_movetime1000",
    "p9_h2h_gate_vs_phase7_nodes6000", "p9_h2h_gate_vs_phase7_movetime100",
    "p9_h2h_gate_vs_shared_nodes6000",
)
ABLATION_EXPECTED = (
    "head_off", "no_neural", "with_policy", "no_lmr", "with_check_ext",
    "no_second", "no_style",
)


def _load(path: str):
    p = ROOT / path
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _sha256(path: str) -> str | None:
    p = ROOT / path
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _engine_name(rep: dict) -> str:
    eng = rep.get("engine")
    return eng.get("name") if isinstance(eng, dict) else str(eng)


def _bench_row(path: str) -> dict | None:
    rep = _load(path)
    if rep is None:
        return None
    opp = rep["opponents"][0]
    tc = rep.get("time_control") or {}
    if tc.get("mode") == "movetime_ms":
        tc_label = f"{tc.get('movetime_ms')} ms/move"
    elif tc.get("mode") == "nodes":
        tc_label = f"{tc.get('nodes')} nodes/move"
    else:
        tc_label = rep.get("time_control_str")
    return {
        "path": path,
        "engine": _engine_name(rep),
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
    }


def _preservation() -> dict:
    hashes = _load("artifacts/phase9/preservation/baseline_hashes.json") or {}
    mismatches = []
    for rel, rec in sorted(hashes.items()):
        cur = _sha256(rel)
        if cur != rec.get("sha256"):
            mismatches.append({"path": rel, "expected": rec.get("sha256"), "current": cur})
    return {
        "baseline_files_hashed": len(hashes),
        "all_match": len(mismatches) == 0 and bool(hashes),
        "mismatches": mismatches,
        "phase5_release_present": (ROOT / PHASE5).is_dir(),
        "phase5_release_unchanged": (ROOT / PHASE5).is_dir() and not any(
            m["path"].startswith(PHASE5) for m in mismatches),
    }


def _models() -> dict:
    comp = _load("artifacts/phase9/evaluator_comparison.json") or {}
    merged = dict(comp.get("models", {}))
    extra = _load("artifacts/phase9/evaluator_comparison_draw05.json") or {}
    merged.update(extra.get("models", {}))
    out = {}
    for name, e in merged.items():
        if "error" in e:
            out[name] = {"error": e["error"]}
            continue
        entry = {k: e.get(k) for k in (
            "wdl_experts", "gated", "params", "export_bytes", "feature_version", "latency",
            "weights_path")}
        entry["weights_sha256"] = _sha256(e.get("weights_path", "")) if e.get("weights_path") else None
        entry["eval_sets"] = {}
        for s in ("v4_test", "gm_v3_test"):
            r = e.get(s)
            if not r:
                continue
            entry["eval_sets"][s] = {
                "overall": r["overall"],
                "buckets": {b: {k: bv.get(k) for k in ("n", "top1", "ce", "brier", "ece15",
                                                       "draw_pred_rate", "true_draw_rate")}
                            for b, bv in r.get("buckets", {}).items()},
            }
        out[name] = entry
    return out


def _benchmarks() -> dict:
    rows = {}
    for p in sorted((ROOT / "artifacts/phase9/benchmarks").glob("p9_*.json")):
        if "_pre_routing_fix_" in p.name:
            continue
        if p.stem.startswith("p9_ablation_"):
            continue
        rows[p.stem] = _bench_row(str(p))
    pending = [n for n in BENCH_EXPECTED if n not in rows]
    archive = sorted(p.name for p in (ROOT / "artifacts/phase9/benchmarks").glob("*pre_routing_fix*.json"))
    return {
        "results": rows,
        "pending_or_unfinished": pending,
        "archived_pre_routing_fix": archive,
    }


def _ablations() -> dict:
    rows = {}
    for p in sorted((ROOT / "artifacts/phase9/benchmarks").glob("p9_ablation_*.json")):
        rows[p.stem[len("p9_ablation_"):]] = _bench_row(str(p))
    pending = [n for n in ABLATION_EXPECTED if n not in rows]
    return {"results": rows, "pending_or_unfinished": pending}


def _benchmark_analysis() -> dict:
    rows = {}
    for p in sorted((ROOT / "artifacts/phase9/benchmark_analysis").glob("*_analysis.json")):
        d = _load(str(p))
        if d is None:
            continue
        rows[p.stem.replace("_analysis", "")] = {
            "path": str(p),
            "overall": d.get("overall"),
            "opponents": d.get("opponents"),
        }
    return rows


def _neural_investigation() -> dict:
    ni = _load("artifacts/phase9/neural_investigation.json")
    if not ni:
        return {"status": "missing"}
    extra_path = "artifacts/phase9/neural_investigation_draw05.json"
    extra = _load(extra_path) or {}
    sources = [ni] + ([extra] if extra else [])
    cal = {}
    for src in sources:
        for model, entry in src.get("calibration", {}).items():
            cal[model] = {}
            for s in ("v4_test", "gm_v3_test"):
                if s not in entry:
                    continue
                e = entry[s]
                cal[model][s] = {
                    "temperature_val": e.get("temperature_val"),
                    "val_ce_before": e.get("val_ce_before"),
                    "val_ce_after": e.get("val_ce_after"),
                    "raw": {k: e.get("overall_raw", {}).get(k) for k in (
                        "n", "top1", "ce", "brier", "ece15", "draw_pred_rate", "true_draw_rate")},
                    "calibrated": {k: e.get("overall_cal", {}).get(k) for k in (
                        "n", "top1", "ce", "brier", "ece15")},
                    "buckets_raw": {b: {k: bv.get(k) for k in (
                        "n", "top1", "ce", "ece15", "draw_pred_rate", "true_draw_rate")}
                        for b, bv in e.get("buckets_raw", {}).items()},
                }
    stability = {}
    for src in sources:
        for model, entry in src.get("stability", {}).items():
            stability[model] = {
                "depths": entry.get("depths"),
                "node_budgets": entry.get("node_budgets"),
                "by_phase": entry.get("by_phase"),
                "phase_summary": entry.get("phase_summary"),
                "max_large_swing_frac": max(
                    [v.get("large_swing_frac_gt300cp", 0.0) for v in entry.get("depths", {}).values()]
                    + [v.get("large_swing_frac_gt300cp", 0.0)
                       for v in entry.get("node_budgets", {}).values()] or [None]),
            }
    return {
        "path": "artifacts/phase9/neural_investigation.json",
        "extra_paths": [extra_path] if extra else [],
        "created_utc": ni.get("created_utc"),
        "stability_positions": ni.get("stability_positions"),
        "depth_pairs": ni.get("depth_pairs"),
        "node_budgets": ni.get("node_budgets"),
        "calibration": cal,
        "stability": stability,
    }


def _style() -> dict:
    sc = _load("artifacts/phase9/style_continuation.json")
    if not sc:
        return {"status": "missing"}
    keep = {k: v for k, v in sc.items()}
    return keep


def _criteria(best: str | None, bench: dict, models: dict) -> tuple[dict, str]:
    rows = bench["results"]
    cand = rows.get(f"{best}_nodes6000") if best else None
    crit = {}
    if cand:
        ci = cand.get("elo_ci95_halfwidth") or 0.0
        elo = cand.get("elo") or 0.0
        crit["6000_nodes_elo_positive_ci_excludes_zero"] = {
            "pass": elo > 0 and (elo - ci) > 0,
            "elo": elo, "ci95_halfwidth": ci, "path": cand["path"],
        }
    else:
        crit["6000_nodes_elo_positive_ci_excludes_zero"] = {"pass": False, "status": "no_benchmark"}

    for key, suffix in (("no_regression_12000_nodes", "nodes12000"),
                        ("no_regression_100ms", "movetime100")):
        name = f"{best}_{suffix}"
        if suffix == "movetime100" and f"{best}_movetime100_clean" in rows:
            name = f"{best}_movetime100_clean"
        row = rows.get(name)
        if row:
            ci = row.get("elo_ci95_halfwidth") or 0.0
            elo = row.get("elo") or 0.0
            crit[key] = {
                "pass": (elo + ci) >= 0,
                "elo": elo, "ci95_halfwidth": ci, "path": row["path"],
            }
        else:
            crit[key] = {"pass": False, "status": "pending_or_unfinished"}

    p5 = models.get("phase5_official", {}).get("eval_sets", {}).get("gm_v3_test", {})
    cand_m = models.get(best or "", {}).get("eval_sets", {}).get("gm_v3_test", {})
    p5_ce = (p5.get("buckets", {}).get("piece4_m_le22") or {}).get("ce")
    c_ce = (cand_m.get("buckets", {}).get("piece4_m_le22") or {}).get("ce")
    v4_p5_ce = (models.get("phase5_official", {}).get("eval_sets", {}).get("v4_test", {})
                .get("buckets", {}).get("piece4_m_le22") or {}).get("ce")
    v4_c_ce = (models.get(best or "", {}).get("eval_sets", {}).get("v4_test", {})
               .get("buckets", {}).get("piece4_m_le22") or {}).get("ce")
    crit["endgame_ce_improves_gm_v3_test"] = {
        "pass": bool(p5_ce is not None and c_ce is not None and c_ce < p5_ce),
        "phase5_ce": p5_ce, "candidate_ce": c_ce,
        "v4_test_phase5_ce": v4_p5_ce, "v4_test_candidate_ce": v4_c_ce,
        "v4_test_note": "endgame bucket n=50 on v4_test; co-primary uses gm_v3_test",
    }

    p5_lat = (models.get("phase5_official", {}).get("latency") or {}).get("us_per_eval")
    c_lat = (models.get(best or "", {}).get("latency") or {}).get("us_per_eval")
    crit["latency_penalty_under_10pct"] = {
        "pass": bool(p5_lat is not None and c_lat is not None and c_lat <= 1.1 * p5_lat),
        "phase5_us_per_eval": p5_lat, "candidate_us_per_eval": c_lat,
        "note": "microbenchmark over 3 probe positions; resolution is coarse",
    }

    for key, suffix, label in (
        ("confirmation_12000_nodes_non_negative", "nodes12000", "12000 nodes/move"),
        ("confirmation_100ms_non_negative", "movetime100", "100 ms/move"),
    ):
        row_key = f"{best}_{suffix}" if best else None
        if suffix == "movetime100" and f"{best}_movetime100_clean" in rows:
            row_key = f"{best}_movetime100_clean"
        row = rows.get(row_key) if row_key else None
        if row:
            elo = row.get("elo")
            crit[key] = {
                "pass": elo is not None and elo >= 0,
                "elo": elo, "ci95_halfwidth": row.get("elo_ci95_halfwidth"),
                "path": row["path"],
                "note": f"point estimate must be non-negative at {label} to confirm the primary result",
            }
        else:
            crit[key] = {"pass": False, "status": "pending_or_unfinished"}

    passed = all(c.get("pass") for c in crit.values())
    decision = "promote" if passed else "no_promotion"
    return crit, decision


def build() -> dict:
    t0 = time.time()
    bench = _benchmarks()
    models = _models()
    rows = bench["results"]
    best = None
    best_elo = None
    for name in CANDIDATES:
        row = rows.get(f"{name}_nodes6000")
        if row and row.get("opponent") in ("phase5_release", PHASE5):
            if best_elo is None or (row.get("elo") or -1e9) > best_elo:
                best, best_elo = name, row.get("elo")
    crit, decision = _criteria(best, bench, models)
    pre_registered = {k: c for k, c in crit.items() if not k.startswith("confirmation_")}
    pre_registered_pass = bool(pre_registered) and all(c.get("pass") for c in pre_registered.values())

    summary = {
        "phase": 9,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "official_release": (f"{PHASE5} (Phase 5); unchanged, no candidate promoted"
                             if decision != "promote" else f"{best} (promoted); {PHASE5} preserved"),
        "preservation": _preservation(),
        "models": models,
        "best_candidate_by_6000_node_elo": best,
        "benchmarks": bench,
        "ablations": _ablations(),
        "benchmark_analysis": _benchmark_analysis(),
        "neural_investigation": _neural_investigation(),
        "style_continuation": _style(),
        "promotion_criteria": crit,
        "decision": decision,
        "provenance": {
            "dataset": "artifacts/phase6/union_v3 (frozen Phase 6 union split)",
            "seed": 202606,
            "train_steps": 600,
            "configs": {p.name: _sha256(str(p)) for p in sorted((ROOT / "configs").glob("phase9_*.yaml"))},
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    if decision == "promote":
        note = (f"{best} satisfies all promotion criteria; promoted over {PHASE5}, which is "
                "preserved unchanged as a historical baseline.")
    elif best and pre_registered_pass:
        c12 = crit.get("confirmation_12000_nodes_non_negative", {})
        c100 = crit.get("confirmation_100ms_non_negative", {})
        parts = []
        pairs = []
        if c12.get("elo") is not None and c12.get("ci95_halfwidth"):
            parts.append(f"12000 nodes {c12['elo']:+.1f} ±{c12['ci95_halfwidth']:.1f}")
            pairs.append((c12["elo"], c12["ci95_halfwidth"] / 1.96))
        if c100.get("elo") is not None and c100.get("ci95_halfwidth"):
            parts.append(f"100 ms {c100['elo']:+.1f} ±{c100['ci95_halfwidth']:.1f}")
            pairs.append((c100["elo"], c100["ci95_halfwidth"] / 1.96))
        combined = ""
        if pairs:
            w = sum(1.0 / (se * se) for _, se in pairs)
            est = sum(elo / (se * se) for elo, se in pairs) / w
            combined = f" (combined {est:+.1f} ±{1.96 / w ** 0.5:.1f} Elo)"
        note = (f"{best} passes the pre-registered strength, endgame and latency checks, but the "
                f"confirmation budgets are not both non-negative: {' and '.join(parts)}"
                f"{combined}. Promotion withheld under the directive not to declare strength "
                "from an isolated favorable budget; the candidate stays experimental and Phase 5 "
                "remains official.")
    else:
        failing = []
        for k, c in crit.items():
            if k.startswith("confirmation_") or c.get("pass"):
                continue
            if "elo" in c and c.get("ci95_halfwidth") is not None:
                failing.append(f"{k} ({c['elo']:+.1f} ±{c['ci95_halfwidth']:.1f} Elo)")
            else:
                failing.append(k)
        detail = f" Failing checks for {best}: {', '.join(failing)}." if best and failing else ""
        note = ("No candidate is promoted; Phase 5 remains the official release and all "
                f"Phase 9 candidates remain experimental.{detail}")
    summary["promotion_decision"] = {
        "phase": 9,
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "official_release": PHASE5 if decision != "promote" else best,
        "decision": decision,
        "candidate_evaluated": best,
        "pre_registered_checks_all_pass": pre_registered_pass,
        "criteria": crit,
        "note": note,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/phase9/results_summary.json")
    ap.add_argument("--decision", default="artifacts/phase9/promotion_decision.json")
    args = ap.parse_args(argv)
    summary = build()
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(summary, indent=1) + "\n")
    d = Path(args.decision)
    d.parent.mkdir(parents=True, exist_ok=True)
    d.write_text(json.dumps(summary["promotion_decision"], indent=1) + "\n")
    print(json.dumps({
        "phase": summary["phase"],
        "decision": summary["decision"],
        "best_candidate": summary["best_candidate_by_6000_node_elo"],
        "pending_benchmarks": summary["benchmarks"]["pending_or_unfinished"],
        "pending_ablations": summary["ablations"]["pending_or_unfinished"],
        "preservation_all_match": summary["preservation"]["all_match"],
    }, indent=1))
    print(f"wrote {args.out} and {args.decision}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
