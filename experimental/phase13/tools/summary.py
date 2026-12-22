"""Assemble Phase 13 machine-readable summaries and verify preserved baseline hashes."""
from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
A = REPO / "artifacts/phase13"
MODEL_NAME = "exp_hyb_h128"


def load(p: Path):
    return json.loads(p.read_text())


def verify_baseline() -> dict:
    manifest = load(A / "preservation/baseline_hashes.json")
    mismatched, missing = [], []
    for rel, meta in manifest.items():
        p = REPO / rel
        if not p.exists():
            missing.append(rel)
            continue
        if hashlib.sha256(p.read_bytes()).hexdigest() != meta["sha256"]:
            mismatched.append(rel)
    return {"files_hashed": len(manifest), "mismatched": mismatched, "missing": missing,
            "ok": not mismatched and not missing}


def main() -> int:
    audit = load(A / "audit.json")
    models = []
    for f in sorted(glob.glob(str(A / "models/*/model_card.json"))):
        c = load(Path(f))
        models.append({
            "variant": c["variant"], "hidden": c["hidden"], "king_buckets": c.get("king_buckets"),
            "hybrid": c.get("hybrid", False), "weight_decay": c.get("weight_decay"),
            "in_size": c["in_size"], "best_epoch": c["best_epoch"],
            "best_val_mae_cp": c["best_val"]["mae_cp"], "best_val_pearson": c["best_val"]["pearson"],
            "best_val_sign_acc": c["best_val"]["sign_accuracy"],
            "test_metrics": {k: {"n": v["n"], "mae_cp": v["mae_cp"], "pearson": v["pearson"],
                                 "sign_accuracy": v["sign_accuracy"],
                                 "phases": {ph: pv["mae_cp"] for ph, pv in v.get("phases", {}).items()}}
                             for k, v in c["test_metrics"].items()},
            "export": c["export"], "export_sha256": c["export_sha256"],
            "train_seconds": c["train_seconds"],
        })
    evals = load(A / "evals.json") if (A / "evals.json").exists() else {}
    expanded = load(A / "datasets/expanded_sf10/manifest.json") if (A / "datasets/expanded_sf10/manifest.json").exists() else {}
    bench = {}
    for f in sorted(glob.glob(str(A / "benchmarks/*.json"))):
        d = load(Path(f))
        if "records" not in d:
            continue
        bench[Path(f).stem] = {k: v for k, v in d.items() if k != "records"}
    preservation = verify_baseline()
    experiments = [{"kind": "train", **m} for m in models]
    for name, d in bench.items():
        experiments.append({"kind": "match", "name": name, "candidate": d["candidate"], "opponent": d["opponent"],
                            "time_control": d["time_control"],
                            "opponent_time_control": d.get("opponent_time_control", d["time_control"]),
                            "games": d["games"], "wins": d["wins"], "draws": d["draws"], "losses": d["losses"],
                            "score": d["score"], "elo": d["elo"], "elo_ci95": d["elo_ci95"],
                            "overruns": d["overruns"], "candidate_forfeits": d["candidate_forfeits"],
                            "json": f"artifacts/phase13/benchmarks/{name}.json",
                            "pgn": f"artifacts/phase13/benchmarks/{name}.pgn"})
    if evals:
        experiments.append({"kind": "eval", "name": "evals", "json": "artifacts/phase13/evals.json",
                            "model": evals.get("model"), "search": evals.get("search")})
    results = {
        "phase": 13,
        "official_release_unchanged": "release/NovaZero2_GMStyle/",
        "preservation": preservation,
        "audit": {"preservation_files": audit["preservation"]["files"], "val_metrics": audit["val_metrics"],
                  "leakage": audit["leakage"], "clean_test_b4": audit["clean_test_b4"]},
        "dataset_expanded": {k: expanded.get(k) for k in ("rows", "unique_fens", "invalid_fen_skipped",
                                                           "sf_error_skipped", "teacher", "leakage_vs_eval_sets")},
        "models": models,
        "evals": evals,
        "benchmarks": bench,
    }
    decision = load(A / "promotion_decision.json") if (A / "promotion_decision.json").exists() else {}
    results["decision"] = decision.get("decision")
    results["promotion_decision"] = decision
    results["evals_407k"] = load(A / "evals_hyb_h128.json") if (A / "evals_hyb_h128.json").exists() else {}
    (A / "results_summary.json").write_text(json.dumps(results, indent=1))
    (A / "experiment_registry.json").write_text(json.dumps({"phase": 13, "experiments": experiments}, indent=1))
    print(json.dumps({"preservation_ok": preservation["ok"], "models": len(models),
                      "benchmarks": {k: [v["score"], v["elo"], v["elo_ci95"]] for k, v in bench.items()},
                      "decision": decision.get("decision")}))
    return 0 if preservation["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
