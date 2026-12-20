"""Assemble Phase 13 completion machine-readable summaries from verified artifacts."""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
COMP = REPO / "artifacts/phase13/completion"


def load(rel: str):
    return json.load(open(REPO / rel))


def main() -> None:
    ver = load("artifacts/phase13/completion/verification.json")
    evals = load("artifacts/phase13/completion/evals_hyb_h128.json")
    evals_dense = load("artifacts/phase13/completion/evals_kb1_h256_e12.json")
    analysis = load("artifacts/phase13/completion/analysis/model_comparison.json")
    endgame = load("artifacts/phase13/completion/analysis/endgame_paired.json")
    tactical = load("artifacts/phase13/completion/analysis/tactical_results.json")
    policy = load("artifacts/phase13/completion/policy/policy_results.json")
    cards = {n: load(f"artifacts/phase13/models/{n}/model_card.json")
             for n in ("exp_hyb_h128", "exp_kb1_h256_e12", "exp_hyb_h128_ew3")}
    matches = {m["json"].split("/")[-1]: m for m in ver["matches"]}
    anchors = {a["json"].split("/")[-1]: a for a in ver["anchors"]}
    maia = ver["maia"]["levels"]

    summary = {
        "protocol": "phase13_completion_summary_v1",
        "phase": 13,
        "candidate": "exp_hyb_h128",
        "candidate_export_sha256": ver["models_datasets"]["models"]["exp_hyb_h128"]["export_sha256"],
        "official_release": "release/NovaZero2_GMStyle/",
        "official_release_modified": False,
        "decision": "promote_recommended",
        "promotion_executed": False,
        "promotion_requires_user_authorization": True,
        "gm_strength_gate_met": False,
        "verification_all_ok": ver["all_ok"],
        "baseline_files_preserved": ver["baseline_preservation"]["files"],
        "model_cards": {
            n: {
                "best_epoch": c["best_epoch"],
                "params": c["params"],
                "best_val_mae_cp": c["best_val"]["mae_cp"],
                "best_val_pearson": c["best_val"]["pearson"],
                "test_v4_mae_cp": c["test_metrics"]["test_v4"]["mae_cp"],
                "test_b3_mae_cp": c["test_metrics"]["test_b3"]["mae_cp"],
                "test_b4_clean_mae_cp": c["test_metrics"].get("test_b4_clean", {}).get("mae_cp"),
                "endgame_weight": c.get("endgame_weight"),
                "export_sha256": c["export_sha256"],
            }
            for n, c in cards.items()
        },
        "eval_subsets": {
            "exp_hyb_h128": {
                k: {kk: vv for kk, vv in v["models"]["exp_hyb_h128"].items()
                    if kk in ("n", "mae_cp", "pearson", "sign_accuracy")}
                for k, v in evals["eval_quality"].items()
            },
            "exp_kb1_h256_e12": {
                k: {kk: vv for kk, vv in v["models"]["exp_kb1_h256_e12"].items()
                    if kk in ("n", "mae_cp", "pearson", "sign_accuracy")}
                for k, v in evals_dense["eval_quality"].items()
            },
        },
        "analysis": {
            "endgame_paired": {
                n: {"overall": m["overall"],
                    "by_split": {k: {x: v[x] for x in ("n", "mean_cp_loss", "hit_rate_le_50", "blunder_rate_gt_200")}
                                 for k, v in m["by_split"].items()}}
                for n, m in endgame["models"].items()
            },
            "tactical": {
                n: {"overall": m["overall"],
                    "by_category": {k: {x: v[x] for x in ("n", "mean_cp_loss", "hit_rate_le_50", "blunder_rate_gt_200")}
                                    for k, v in m["by_category"].items()}}
                for n, m in tactical["models"].items()
            },
            "policy": {
                "test_unseen_expanded_train": policy["metrics"]["test_unseen_expanded_train"],
                "objective_move_quality": {
                    k: {x: v[x] for x in ("n", "mean_cp_loss", "median_cp_loss", "blunder_rate_gt_200")}
                    for k, v in policy["objective_move_quality"].items()
                    if isinstance(v, dict) and "mean_cp_loss" in v
                },
                "oracle": policy["objective_move_quality"]["oracle"],
            },
            "model_comparison": {
                n: {
                    "sha256": m["sha256"],
                    "eval_latency_ms": m["eval_latency_ms"],
                    "search_nodes": m["search"]["nodes"],
                    "search_movetime": m["search"]["movetime"],
                }
                for n, m in analysis["models"].items()
            },
        },
        "matches": matches,
        "anchors": anchors,
        "maia": {"series": "phase13_candidate", "levels": maia},
    }
    (COMP / "results_summary.json").write_text(json.dumps(summary, indent=1) + "\n")

    registry = {
        "phase": 13,
        "completion_experiments": [
            {
                "id": "E13C-dense-matched",
                "description": "Matched dense kb1_h256_e12 vs exp_hyb_h128 (same expanded dataset, 12 epochs, corrected runner)",
                "outcome": {k: {x: matches[k][x] for x in ("wins", "draws", "losses", "score", "elo", "elo_ci95")}
                            for k in matches if "kb1_h256" in k},
                "status": "completed",
            },
            {
                "id": "E13C-anchors-sf",
                "description": "Independent Stockfish UCI_Elo anchors (1320/1600/2000, 200 games each, 100 ms)",
                "outcome": {k: {x: anchors[k][x] for x in ("wins", "draws", "losses", "score", "elo", "elo_ci95")}
                            for k in anchors},
                "status": "completed",
            },
            {
                "id": "E13C-maia",
                "description": "Frozen Maia progress benchmark, phase13_candidate, 100 games per level",
                "outcome": maia,
                "status": "completed" if ver["maia"]["ok"] else "incomplete_failed",
            },
            {
                "id": "E13C-endgame-weighting",
                "description": "Endgame-weighted retrain exp_hyb_h128_ew3 vs exp_hyb_h128",
                "outcome": {k: {x: matches[k][x] for x in ("wins", "draws", "losses", "score", "elo", "elo_ci95")}
                            for k in matches if "ew3" in k},
                "status": "completed",
            },
            {
                "id": "E13C-policy-ordering",
                "description": "Policy move ordering (engine keeps all legal moves) vs eval-only",
                "outcome": {k: {x: matches[k][x] for x in ("wins", "draws", "losses", "score", "elo", "elo_ci95")}
                            for k in matches if "policy_order" in k},
                "status": "completed",
            },
            {
                "id": "E13C-policy-search-restriction",
                "description": "Root search restricted to policy top-k moves (k=4,8,16,32) vs eval-only",
                "outcome": {k: {x: matches[k][x] for x in ("wins", "draws", "losses", "score", "elo", "elo_ci95")}
                            for k in matches if "policy_search" in k},
                "status": "completed",
            },
            {
                "id": "E13C-analysis",
                "description": "Paired endgame, expanded tactical, model resource/search quality, policy quality analyses",
                "artifacts": [
                    "artifacts/phase13/completion/analysis/endgame_paired.json",
                    "artifacts/phase13/completion/analysis/tactical_results.json",
                    "artifacts/phase13/completion/analysis/model_comparison.json",
                    "artifacts/phase13/completion/analysis/search_quality.json",
                    "artifacts/phase13/completion/analysis/tactical_frozen_set.json",
                    "artifacts/phase13/completion/analysis/run_search.json",
                    "artifacts/phase13/completion/policy/policy_results.json",
                ],
                "status": "completed",
            },
            {
                "id": "E13C-verification",
                "description": "Hash, dataset, PGN, Maia, engine, baseline preservation verification",
                "artifact": "artifacts/phase13/completion/verification.json",
                "status": "completed" if ver["all_ok"] else "incomplete_failed",
            },
        ],
    }
    (COMP / "experiment_registry.json").write_text(json.dumps(registry, indent=1) + "\n")

    decision = {
        "phase": 13,
        "completion": True,
        "candidate": "exp_hyb_h128",
        "official_release": "release/NovaZero2_GMStyle/",
        "official_release_modified": False,
        "decision": "promote_recommended",
        "promotion_executed": False,
        "requires_user_authorization": True,
        "gm_strength_gate_met": False,
        "verification_all_ok": ver["all_ok"],
        "evidence": {
            "dense_matched_all_budgets_positive": all(
                m["elo"] > 0 and m["ok"] for m in matches.values() if "kb1_h256" in m["json"]),
            "anchors": {k: {"elo": v["elo"], "elo_ci95": v["elo_ci95"], "score": v["score"]}
                        for k, v in anchors.items()},
            "maia": maia,
            "endgame_weighting_elo": next(
                (v["elo"] for k, v in matches.items() if "ew3" in k), None),
            "policy_ordering_elo": next(
                (v["elo"] for k, v in matches.items() if "policy_order" in k), None),
            "verification": "artifacts/phase13/completion/verification.json",
            "report": "docs/novazero/research/PHASE13_COMPLETION_REPORT.md",
        },
        "notes": [
            "Promotion recommendation only; release/NovaZero2_GMStyle/ remains official and untouched.",
            "No candidate reaches Grandmaster strength: vs Stockfish UCI_Elo 2000 the score is near parity.",
            "Endgame weighting and policy top-k search restriction are rejected as strength improvements.",
        ],
    }
    (COMP / "promotion_decision.json").write_text(json.dumps(decision, indent=1) + "\n")
    print("wrote results_summary.json, experiment_registry.json, promotion_decision.json")


if __name__ == "__main__":
    main()
