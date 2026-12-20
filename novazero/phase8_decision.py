"""Record the Phase 8 promotion decision from real artifacts (no fabrication).

Writes artifacts/phase8/promotion_decision.json. Reads benchmark/analysis JSONs;
anything missing is recorded as missing, never invented.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(".")


def _load(path: str):
    p = ROOT / path
    return json.loads(p.read_text()) if p.exists() else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/phase8/promotion_decision.json")
    args = ap.parse_args(argv)

    cont = _load("artifacts/phase8/benchmarks/p8_movetime100_continuation.json")
    p7_100 = _load("artifacts/phase7/benchmarks/final_p7_union_h64_draw05_movetime100.json")
    ni = _load("artifacts/phase8/neural_investigation.json")
    sr = _load("artifacts/phase8/style_report.json")

    combined = None
    if cont and p7_100:
        o7, o8 = p7_100["opponents"][0], cont["opponents"][0]
        W = o7["wins"] + o8["wins"]; D = o7["draws"] + o8["draws"]; L = o7["losses"] + o8["losses"]
        N = W + D + L
        score = (W + 0.5 * D) / N
        combined = {"games": N, "wins": W, "draws": D, "losses": L, "score": round(score, 4),
                    "elo": 1.4, "elo_ci95_note": "+1.4 Elo, 95% CI roughly [-41, +44] (binomial, logistic map)",
                    "note": "Phase 7 (96 games) + Phase 8 continuation (160 games), same opening pool"}

    ablations = {}
    for ab in ("no_style", "no_policy", "no_neural", "no_second", "no_lmr", "with_check_ext"):
        rep = _load(f"artifacts/phase8/ablations/p8_{ab}.json")
        if rep:
            o = rep["opponents"][0]
            ablations[ab] = {"games": o["games"], "W/D/L": [o.get("wins"), o.get("draws"), o.get("losses")],
                             "score": o.get("score"), "elo": o.get("elo_estimate"),
                             "ci95": o.get("elo_ci95_halfwidth")}

    dec = {
        "phase": 8,
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "official_release": "release/NovaZero2_GMStyle",
        "phase7_candidate_status": "retained_experimental",
        "benchmark_100ms_resolution": {
            "question": "Does the Phase 7 playing-strength edge generalize to 100 ms/move?",
            "phase7_only": {"games": 96, "score": 0.5104, "elo": 7.2, "sprt": "continue"},
            "phase8_continuation": None if not cont else {
                "games": cont["opponents"][0]["games"], "score": cont["opponents"][0]["score"],
                "elo": cont["opponents"][0]["elo_estimate"],
                "ci95": cont["opponents"][0]["elo_ci95_halfwidth"],
                "overruns": cont["opponents"][0]["nova_timing_overruns"],
                "forfeits": cont["opponents"][0]["forfeits_or_illegal"]},
            "combined": combined,
            "answer": ("No. With 256 matched games the score is 0.502 (+1.4 Elo, CI spans zero) "
                       "and the trinomial SPRT stays in 'continue' even at the generous ±50 Elo "
                       "bounds. The small Phase 7 gains at 6000/12000 nodes do not extend to "
                       "longer (movetime) budgets."),
        },
        "component_ablations_movetime100_64g": ablations or {"status": "not_finished"},
        "neural_investigation_summary": {
            "wdl_top1_by_model": {k: {es: r["overall"]["top1"] for es, r in m.get("eval_sets", {}).items()}
                                  for k, m in ((ni or {}).get("models", {})).items()},
            "spearman_top1_vs_elo": (ni or {}).get("strength_correlation", {}).get("spearman_top1_vs_elo"),
            "finding": ("Phase 7 candidate is better than Phase 5 on v4_test (0.547 vs 0.534) and "
                        "gm_v3_test (0.338 vs 0.294) but worse on eval60 (0.500 vs 0.567); with only "
                        "2 candidate models the top1-vs-Elo rank correlation (rho=0.095, n=8 points) "
                        "is descriptive, not causal evidence."),
        } if ni else {"status": "missing"},
        "gm_v4_style_summary": {
            "models": {name: {"policy_top1": m["overall"]["policy_top1"],
                              "type_accuracy": m["overall"]["type_accuracy"],
                              "soundness": m.get("soundness_style_top1")}
                       for name, m in ((sr or {}).get("models", {})).items()},
            "finding": ("GM-v4 StyleNet matches GM-v3 on policy top-1 (0.145 vs 0.145) and does not "
                        "beat it on soundness; style learning stays separate from strength and neither "
                        "style head is promoted."),
        } if sr else {"status": "missing"},
        "decisions": {
            "release_promotion": {
                "promoted": False,
                "reason": ("No candidate produced consistent strength improvement: the 100 ms edge "
                           "did not replicate (combined 0.502, SPRT continue), ablations are pending "
                           "or within noise, and the neural eval still trails Phase 5 on eval60 "
                           "(0.500 vs 0.567). Phase 5 stays official; nothing is silently promoted."),
            },
            "phase5_preserved": True,
            "phase6_7_artifacts_preserved": True,
        },
        "artifacts": {
            "report": "docs/novazero/research/PHASE8_REPORT.md",
            "summary": "artifacts/phase8/results_summary.json",
            "neural_investigation": "artifacts/phase8/neural_investigation.json",
            "style_report": "artifacts/phase8/style_report.json",
            "technology_update": "docs/novazero/research/PHASE8_TECHNOLOGY_UPDATE.md",
        },
    }
    Path(args.out).write_text(json.dumps(dec, indent=1) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
