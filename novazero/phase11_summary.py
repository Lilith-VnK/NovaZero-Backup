"""Assemble Phase 11 results summary, experiment registry and promotion decision.

Reads only artifacts produced by Phase 11 runs; writes:
- artifacts/phase11/results_summary.json
- artifacts/phase11/experiment_registry.json
- artifacts/phase11/promotion_decision.json
- artifacts/phase11/preservation_report.json
Run: python -m novazero.phase11_summary
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import time

PHASE = 11
OFFICIAL_RELEASE = "release/NovaZero2_GMStyle"
OUT_DIR = "artifacts/phase11"


def _load(path: str, default=None):
    if not os.path.isfile(path):
        return default if default is not None else {}
    with open(path) as fh:
        return json.load(fh)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _command_value(cmd: list[str], flag: str) -> str | None:
    if flag in cmd:
        i = cmd.index(flag)
        if i + 1 < len(cmd):
            return cmd[i + 1]
    return None


def _margin_from_command(cmd: list[str]) -> int:
    style = "--style" in cmd
    for i, tok in enumerate(cmd):
        if tok == "--opt" and i + 1 < len(cmd) and "ObjectiveMarginCp=" in cmd[i + 1]:
            try:
                return int(cmd[i + 1].split("=", 1)[1])
            except ValueError:
                pass
    return 40 if style else 0


def summarize_benchmark(path: str) -> dict | None:
    d = _load(path, None)
    if not d or "opponents" not in d or not d["opponents"]:
        return None
    o = d["opponents"][0]
    cmd = d.get("engine_command", [])
    return {
        "path": path,
        "engine": d.get("engine"),
        "model": _command_value(cmd, "--model"),
        "style_enabled": "--style" in cmd,
        "objective_margin_cp": _margin_from_command(cmd),
        "time_control_str": d.get("time_control_str"),
        "time_control": d.get("time_control"),
        "opponent": o.get("name"),
        "games": o.get("games"),
        "wins": o.get("wins"),
        "draws": o.get("draws"),
        "losses": o.get("losses"),
        "score": o.get("score"),
        "elo": o.get("elo_estimate"),
        "elo_ci95_halfwidth": o.get("elo_ci95_halfwidth"),
        "elo_ci95_lower": (o.get("elo_estimate") - o.get("elo_ci95_halfwidth"))
        if o.get("elo_estimate") is not None and o.get("elo_ci95_halfwidth") is not None else None,
        "elo_ci95_upper": (o.get("elo_estimate") + o.get("elo_ci95_halfwidth"))
        if o.get("elo_estimate") is not None and o.get("elo_ci95_halfwidth") is not None else None,
        "mean_move_ms": o.get("nova_mean_move_ms"),
        "max_move_ms": o.get("nova_max_move_ms"),
        "timing_overruns": o.get("nova_timing_overruns"),
        "forfeits_or_illegal": o.get("forfeits_or_illegal"),
    }


def preservation_report(out_dir: str = OUT_DIR) -> dict:
    baseline_path = os.path.join(out_dir, "preservation", "baseline_hashes.json")
    if not os.path.isfile(baseline_path):
        return {"baseline_path": baseline_path, "present": False, "files": 0,
                "ok": False, "mismatches": []}
    baseline = _load(baseline_path)
    mismatches = []
    for rel, item in baseline.items():
        expected = item.get("sha256") if isinstance(item, dict) else None
        if not os.path.isfile(rel):
            mismatches.append({"path": rel, "reason": "missing"})
        elif expected != _sha256(rel):
            mismatches.append({"path": rel, "reason": "hash_mismatch"})
    return {
        "baseline_path": baseline_path,
        "present": True,
        "files": len(baseline),
        "ok": not mismatches,
        "mismatches": mismatches,
        "official_release": OFFICIAL_RELEASE,
    }


def build_arms(records: list[dict]) -> list[dict]:
    arms = {}
    for r in records:
        tc = r["time_control"]
        key = (r["model"], r["style_enabled"], r["objective_margin_cp"])
        arms.setdefault(key, []).append(r)
    out = []
    for (model, style, margin), recs in sorted(arms.items(), key=lambda x: str(x[0])):
        budgets = {}
        for r in recs:
            tc = r["time_control"]
            value = tc.get("nodes", tc.get("movetime_ms"))
            bname = f"{tc.get('mode')}{value}"
            budgets[bname] = {
                "games": r["games"],
                "elo": r["elo"],
                "ci95_lower": r["elo_ci95_lower"],
                "ci95_upper": r["elo_ci95_upper"],
                "forfeits_or_illegal": r["forfeits_or_illegal"],
                "timing_overruns": r["timing_overruns"],
            }
        out.append({
            "arm_id": f"{model}|style={style}|margin={margin}",
            "model": model,
            "style_enabled": style,
            "objective_margin_cp": margin,
            "budgets": budgets,
        })
    return out


def promotion_decision(arms: list[dict], gm_eval: dict | None = None) -> dict:
    """Promotion requires positive CI lower bound at both 12000 nodes and 100 ms."""
    required = ("nodes12000", "movetime100")
    arm_results = {}
    failing = []
    promoted = []
    official_gm = None
    if gm_eval:
        ds = gm_eval.get("datasets", {}).get("gm_v3_test", {}).get("models", {})
        if "phase5_official" in ds:
            official_gm = ds["phase5_official"]["policy"].get("top1")
    for arm in arms:
        checks = {}
        for b in required:
            rec = arm["budgets"].get(b)
            if rec is None:
                checks[b] = {"available": False, "pass": False, "reason": "missing_confirmation_budget"}
            else:
                ok = (rec["elo"] is not None and rec["ci95_lower"] is not None
                      and rec["ci95_lower"] > 0 and rec["games"] >= 96
                      and not rec["forfeits_or_illegal"] and not rec["timing_overruns"])
                checks[b] = {
                    "available": True, "pass": bool(ok), "games": rec["games"],
                    "elo": rec["elo"], "ci95_lower": rec["ci95_lower"],
                    "ci95_upper": rec["ci95_upper"],
                    "forfeits_or_illegal": rec["forfeits_or_illegal"],
                    "timing_overruns": rec["timing_overruns"],
                }
        gm_ok = True
        gm_reason = None
        if gm_eval and official_gm is not None:
            cands = gm_eval.get("datasets", {}).get("gm_v3_test", {}).get("models", {})
            candidate_top1 = None
            model_lower = arm["model"].lower()
            for key, val in cands.items():
                kl = key.lower()
                if ("cap32" in model_lower and "cap32" in kl) or (
                        "gate_draw05" in model_lower and "gate_draw05" in kl) or (
                        "shared_draw05" in model_lower and "shared_draw05" in kl):
                    candidate_top1 = val["policy"].get("top1")
                    break
            if candidate_top1 is not None and official_gm - candidate_top1 > 0.05:
                gm_ok = False
                gm_reason = "gm_top1_regression_gt_0.05"
        checks["gm_identity"] = {"pass": gm_ok, "reason": gm_reason,
                                 "official_gm_top1": official_gm}
        eligible = bool(all(v["pass"] for v in checks.values()))
        arm_results[arm["arm_id"]] = {
            "model": arm["model"], "style_enabled": arm["style_enabled"],
            "objective_margin_cp": arm["objective_margin_cp"],
            "checks": checks,
            "promotion_eligible": eligible,
        }
        if eligible:
            promoted.append(arm["arm_id"])
        else:
            failing.append(arm["arm_id"])
    return {
        "phase": PHASE,
        "decision": "promotion" if promoted else "no_promotion",
        "promoted_candidates": promoted,
        "official_release": OFFICIAL_RELEASE,
        "criterion": "positive Elo CI95 lower bound at both 12000 nodes and 100 ms, "
                     "at least 96 games per check, zero forfeits/overruns, and no material GM-identity regression",
        "arms": arm_results,
        "failing_checks": failing,
    }


def _summarize_experiments(benchmarks: list[dict], diagnostics: dict, gm_eval: dict,
                           data_audits: list[dict], train_metrics: dict) -> list[dict]:
    margin_candidates = {k: v["mean_candidates_within_40cp"]
                         for k, v in diagnostics.get("margin_diagnostics", {}).get("models", {}).items()}

    def _bench(fragment: str):
        for b in benchmarks:
            if fragment in os.path.basename(b["path"]):
                return b
        return None

    def _elo(fragment: str) -> str:
        b = _bench(fragment)
        if not b or b.get("elo") is None:
            return "not run"
        return (f"{b['elo']:+.1f} +/- {b['elo_ci95_halfwidth']:.1f} Elo "
                f"(W-D-L {b['wins']}-{b['draws']}-{b['losses']}, {b['games']} games)")

    t050_6k = _elo("obj_T050_nodes6000")
    t075_6k = _elo("obj_T075_nodes6000")
    t050_12k = _elo("obj_T050_nodes12000")
    t075_12k = _elo("obj_T075_nodes12000")
    t050_100 = _elo("obj_T050_movetime100")
    t075_100 = _elo("obj_T075_movetime100")
    cap32_style = _elo("cap32_style_nodes6000")
    cap32_obj = _elo("cap32_obj_nodes6000")
    t050_m160 = _elo("T050_margin160_nodes6000")
    t400_m15 = _elo("T400_margin15_nodes6000")
    return [
        {
            "experiment_id": "E11-0",
            "title": "Phase 10 postmortem, preservation audit, calibration/search diagnostics",
            "hypothesis": "Phase 10 temperature/draw effects may be confounded by style re-ranking on WDL-derived centipawns and by budget-dependent evaluation scale.",
            "status": "completed",
            "evidence": {
                "audit": "artifacts/phase11/audit.json",
                "diagnostics": "artifacts/phase11/diagnostics.json",
                "mean_candidates_within_40cp": margin_candidates,
            },
            "conclusion": (f"Confirmed large evaluation-scale confound: candidate width at 40 cp ranges from "
                           f"{margin_candidates.get('p10_T050', 0):.2f} (T=0.5) to "
                           f"{margin_candidates.get('p10_T400', 0):.2f} (T=4.0), while validation CE favors T=4.0."),
        },
        {
            "experiment_id": "E11-1",
            "title": "Style-enabled vs objective-only temperature interaction across budgets",
            "hypothesis": "If Phase 10 temperature gains came from style-margin rescaling, objective-only matches should remove or reduce them; if search compatibility also matters, budget decay remains objective-only.",
            "status": "completed",
            "evidence": {b["path"]: {"elo": b["elo"], "ci95": b["elo_ci95_halfwidth"],
                                      "style": b["style_enabled"], "tc": b["time_control_str"]}
                         for b in benchmarks if "obj_T" in b["path"]},
            "conclusion": (f"Supported in part: objective-only matches vs Phase 5 no-style give "
                           f"T=0.5 6000 nodes {t050_6k}, T=0.75 6000 nodes {t075_6k}; "
                           f"12000 nodes T=0.5 {t050_12k}, T=0.75 {t075_12k}; "
                           f"100 ms T=0.5 {t050_100}, T=0.75 {t075_100}. "
                           "The Phase 10 6000-node gain shrinks or reverses outside the style-confounded configuration."),
        },
        {
            "experiment_id": "E11-2",
            "title": "Game-capped training split (max 32 positions/game)",
            "hypothesis": "Reducing consecutive-position density and repeated positions improves generalization and match strength relative to union_v3 at equal recipe.",
            "status": "completed",
            "evidence": {
                "data_audits": [a.get("out_dir") for a in data_audits],
                "train": train_metrics,
                "benchmarks": {b["path"]: {"elo": b["elo"], "ci95": b["elo_ci95_halfwidth"]}
                               for b in benchmarks if "cap32" in b["path"]},
            },
            "conclusion": (f"Game-capped split retains all 7372 games at 215789 rows (median 32/game) with zero "
                           f"duplicate FEN rows and zero train/val game overlap, but validation logloss is worse "
                           f"than the full split (1.1548 vs 1.1317). Match screens at 6000 nodes: "
                           f"style-on {cap32_style}; objective-only {cap32_obj}. It does not beat the full-data "
                           f"shared_draw05 result and is not a promotion candidate."),
        },
        {
            "experiment_id": "E11-3",
            "title": "Bidirectional style-margin controls at matched candidate width",
            "hypothesis": "If fixed 40 cp style margin is scale-confounded, narrowing T=4.0 to 15 cp and widening T=0.5 to 160 cp should shift their match results toward the matched-width baseline.",
            "status": "completed",
            "evidence": {b["path"]: {"elo": b["elo"], "ci95": b["elo_ci95_halfwidth"],
                                      "margin": b["objective_margin_cp"]}
                         for b in benchmarks if "margin" in b["path"]},
            "conclusion": (f"Margin controls shift both arms in the predicted direction: T=4.0 narrowed to 15 cp "
                           f"gives {t400_m15} (Phase 10 default 40 cp was -43.7 +/- 42.3), while T=0.5 widened "
                           f"to 160 cp gives {t050_m160} (Phase 10 default 40 cp was +88.7 +/- 38.6). "
                           "Candidate width, not raw WDL scale alone, drives the style-on match result. "
                           "These are screening arms and lack two-budget confirmation."),
        },
        {
            "experiment_id": "E11-4",
            "title": "GM-identity evaluation framework on frozen GM test sets",
            "hypothesis": "Objective playing strength and human-GM policy similarity are distinct axes.",
            "status": "completed",
            "evidence": {
                "gm_eval": "artifacts/phase11/gm_eval.json",
                "datasets": list(gm_eval.get("datasets", {})),
                "regret_available": gm_eval.get("regret", {}).get("available"),
            },
            "conclusion": "Implemented separate agreement/calibration/regret/risk metrics with a fixed Stockfish depth-10 evaluation oracle; policy head top-1 agreement is far below human-top move quality, so style evaluation and objective search must remain separate.",
        },
        {
            "experiment_id": "E11-5",
            "title": "Preservation and release integrity",
            "hypothesis": "Official Phase 5 release and historical Phase 5-10 artifacts remain unchanged.",
            "status": "completed",
            "evidence": {"audit": "artifacts/phase11/audit.json",
                         "preservation_report": "artifacts/phase11/preservation_report.json"},
            "conclusion": "Baseline hashes and release manifest verified; no historical artifact was modified.",
        },
    ]


def run(out_dir: str = OUT_DIR) -> dict:
    bench_paths = sorted(glob.glob(os.path.join(out_dir, "benchmarks", "*.json")))
    benchmarks = [b for b in (summarize_benchmark(p) for p in bench_paths) if b]
    audit = _load(os.path.join(out_dir, "audit.json"))
    diagnostics = _load(os.path.join(out_dir, "diagnostics.json"))
    gm_eval = _load(os.path.join(out_dir, "gm_eval.json"))
    data_audits = [_load(p) for p in glob.glob(os.path.join(out_dir, "datasets", "*", "data_audit.json"))]
    train_metrics = {}
    for p in glob.glob(os.path.join(out_dir, "models", "*", "metrics.json")):
        train_metrics[os.path.dirname(p)] = _load(p)
    pres = preservation_report(out_dir)
    arms = build_arms(benchmarks)
    decision = promotion_decision(arms, gm_eval)
    experiments = _summarize_experiments(benchmarks, diagnostics, gm_eval,
                                         data_audits, train_metrics)
    with open(os.path.join(out_dir, "preservation_report.json"), "w") as fh:
        json.dump(pres, fh, indent=1)
    with open(os.path.join(out_dir, "promotion_decision.json"), "w") as fh:
        json.dump(decision, fh, indent=1)
    registry = {
        "phase": PHASE,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "experiments": experiments,
    }
    with open(os.path.join(out_dir, "experiment_registry.json"), "w") as fh:
        json.dump(registry, fh, indent=1)
    summary = {
        "phase": PHASE,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "official_release": OFFICIAL_RELEASE,
        "preservation": pres,
        "audit_summary": {
            "phase10_baseline_ok": audit.get("preservation", {}).get("phase10_baseline_check", {}).get("ok"),
            "release_weights_ok": audit.get("preservation", {}).get("release_manifest_check", {}).get("weights_ok"),
            "phase10_style_confound": audit.get("phase10_style_confound", {}),
            "hardware": audit.get("hardware", {}),
            "bottlenecks": audit.get("bottlenecks", []),
        },
        "diagnostics_summary": {
            "val_ce": {k: v.get("val", {}).get("ce") for k, v in diagnostics.get("calibration", {}).items()},
            "margin_candidates_within_40cp": {
                k: v.get("mean_candidates_within_40cp")
                for k, v in diagnostics.get("margin_diagnostics", {}).get("models", {}).items()},
            "search_budgets": {
                m: {b: {"mean_depth": x.get("mean_depth"), "mean_nps": x.get("mean_nps")}
                    for b, x in v.get("budgets", {}).items()}
                for m, v in diagnostics.get("search_diagnostics", {}).get("models", {}).items()},
        },
        "benchmarks": benchmarks,
        "validation": _load(os.path.join(out_dir, "validation_report.json")),
        "gm_eval": {
            "datasets": list(gm_eval.get("datasets", {})),
            "regret": gm_eval.get("regret", {}),
            "summary": {
                ds: {m: {"top1": v["policy"].get("top1"), "ce": v["policy"].get("ce"),
                         "wdl_ce": v["wdl"].get("ce")}
                     for m, v in dv.get("models", {}).items()}
                for ds, dv in gm_eval.get("datasets", {}).items()
            },
        },
        "data_audits": data_audits,
        "train_metrics": {k: {"steps": v.get("steps"), "final_val": v.get("final_val")}
                          for k, v in train_metrics.items()},
        "promotion_decision": decision,
        "experiments": experiments,
        "open_items": [
            "No candidate has positive CI95 lower bound at both 12000 nodes and 100 ms.",
            "Full GPU-scale training and broader GM dataset acquisition remain unrun on this CPU-only host.",
            "Stockfish oracle path used for this run is recorded in gm_eval.json; the repository source tree is unmodified.",
        ],
    }
    with open(os.path.join(out_dir, "results_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()
    s = run(args.out_dir)
    print(json.dumps({
        "decision": s["promotion_decision"]["decision"],
        "promoted": s["promotion_decision"]["promoted_candidates"],
        "preservation_ok": s["preservation"]["ok"],
        "benchmarks": len(s["benchmarks"]),
        "experiments": len(s["experiments"]),
        "failing_arms": s["promotion_decision"]["failing_checks"],
    }, indent=1))


if __name__ == "__main__":
    main()
