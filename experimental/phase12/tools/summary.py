"""Assemble Phase 12 machine-readable summaries and verify preserved baseline hashes."""
from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
A = REPO / "artifacts/phase12"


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
    return {"files_hashed": len(manifest), "mismatched": mismatched, "missing": missing, "ok": not mismatched and not missing}


def main() -> int:
    train_reg = load(A / "models/experiment_registry.json")
    evals = load(A / "evals.json")
    audits = load(A / "audit.json")
    bench = {}
    for f in sorted(glob.glob(str(A / "benchmarks/nz12_vs_*.json"))):
        d = load(Path(f))
        bench[Path(f).stem] = {k: v for k, v in d.items() if k != "records"}
    preservation = verify_baseline()

    experiments = []
    for e in train_reg["experiments"]:
        experiments.append({"kind": "train", **e})
    for name, d in bench.items():
        experiments.append({
            "kind": "match", "name": name, "candidate": d["candidate"], "opponent": d["opponent"],
            "time_control": d["time_control"], "opponent_time_control": d.get("opponent_time_control", d["time_control"]),
            "games": d["games"], "wins": d["wins"], "draws": d["draws"], "losses": d["losses"],
            "score": d["score"], "elo": d["elo"], "elo_ci95": d["elo_ci95"],
            "overruns": d["overruns"], "candidate_forfeits": d["candidate_forfeits"],
            "json": f"artifacts/phase12/benchmarks/{name}.json", "pgn": f"artifacts/phase12/benchmarks/{name}.pgn",
        })
    experiments.append({"kind": "eval", "name": "evals", "json": "artifacts/phase12/evals.json",
                        "search": evals["search"], "oracle_depth": evals["oracle_depth"]})

    results = {
        "phase": 12,
        "official_release_unchanged": "release/NovaZero2_GMStyle/",
        "preservation": preservation,
        "audit_root_causes": audits.get("root_causes", []),
        "audit_data": audits.get("data", {}),
        "hardware": audits.get("hardware", {}),
        "models": {e["variant"]: {k: e[k] for k in (
            "hidden", "export_path", "export_sha256", "best_epoch", "val_sf_cp_mae",
            "val_sf_cp_pearson", "val_sf_sign_acc") if k in e} for e in train_reg["experiments"]},
        "eval_quality": evals["eval_quality"],
        "tactical": evals["tactical"],
        "endgame": evals["endgame"],
        "gm_identity": evals["gm_identity"],
        "benchmarks": bench,
    }
    decision = {
        "phase": 12,
        "decision": "no_promotion",
        "official_release": "release/NovaZero2_GMStyle/",
        "candidate": "experimental/phase12/engine/nz12 + artifacts/phase12/models/main/nnue768_main.nz12",
        "candidate_status": "experimental",
        "rationale": [
            "The experimental C++ engine beats the Phase 5 official engine head-to-head at equal 6000/12000 nodes and 100 ms, but is an isolated experimental build and was not packaged into a release.",
            "Long-term targets are unmet: candidate scores 0.125 vs Maia 1500 and 0.458 vs Maia 1100 (24 games each, 100 ms vs Maia 1 node), eval MAE vs Stockfish depth-10 is 134-183 cp, and GM-identity top-1 agreement with human top moves is 0.29 on both frozen GM test sets.",
            "Training was CPU-only on 407k Stockfish-depth-10 labelled rows; no GPU-scale training, self-play RL loop or policy head exists yet.",
        ],
        "promotion_review_recommended": True,
        "conditions_for_future_promotion": [
            "Confirm head-to-head gain with >= 200 games at both nodes and time controls.",
            "Beat Maia 1500 at the chosen match conditions.",
            "Include a policy head and meet GM-identity agreement targets separately from objective strength.",
        ],
    }
    (A / "results_summary.json").write_text(json.dumps(results, indent=1))
    (A / "experiment_registry.json").write_text(json.dumps({"phase": 12, "experiments": experiments}, indent=1))
    (A / "promotion_decision.json").write_text(json.dumps(decision, indent=1))
    print(json.dumps({"preservation": preservation, "benchmarks": {k: v["score"] for k, v in bench.items()},
                      "decision": decision["decision"]}))
    return 0 if preservation["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
