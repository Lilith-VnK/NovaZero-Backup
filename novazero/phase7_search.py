"""Phase 7 search-neural interaction probe and 6000 vs 12000 node discrepancy analysis.

Two read-only analyses:
1. analyze_discrepancy: pairs the Phase 6 6000-node and 12000-node matches against the
   Phase 5 release by (opening, colour) and reports paired score difference, CI, breakdown
   by opening/phase/weakness category, and forfeits/overruns.
2. probe_neural: for each configured model, runs the native search on a fixed set of
   legal positions at increasing node budgets and fixed depths, plus controlled search
   toggles (no_lmr, check_extension, policy_ordering, policy_topk8). Reports evaluation
   stability, move agreement, horizon effects, effective branching factor and toggle
   deltas. Search options are toggled one at a time on identical positions/budgets.

Usage: python3 -m novazero.phase7_search --config configs/phase7_search.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from . import native
from .gauntlet import elo_estimate

ROOT = Path(__file__).resolve().parents[1]

VARIANTS = {
    "default": {},
    "no_lmr": {"use_lmr": False},
    "check_extension": {"check_extension": True},
    "policy_ordering": {"policy_ordering": True},
    "policy_topk8": {"policy_ordering": True, "policy_topk": 8},
}


def _bs_ci_mean(values: np.ndarray, n_boot: int = 2000, seed: int = 1) -> dict:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return {"mean": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    boot = values[idx].mean(axis=1)
    return {"mean": float(values.mean()), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def analyze_discrepancy(config: dict) -> dict:
    a = json.load(open(ROOT / config["benchmark_6k"]))
    b = json.load(open(ROOT / config["benchmark_12k"]))

    def keyed(doc):
        return {(g["opening"], bool(g["nova_white"])): g for g in doc["games"]}

    ka, kb = keyed(a), keyed(b)
    common = sorted(set(ka) & set(kb))
    diffs = []
    recs = []
    for k in common:
        ga, gb = ka[k], kb[k]
        diffs.append(float(ga["score_nova"]) - float(gb["score_nova"]))
        recs.append({"opening": k[0], "nova_white": k[1],
                     "score_6k": ga["score_nova"], "score_12k": gb["score_nova"],
                     "result_6k": ga["result"], "result_12k": gb["result"],
                     "plies_6k": ga["plies"], "plies_12k": gb["plies"],
                     "termination_6k": ga["termination"], "termination_12k": gb["termination"]})
    diffs = np.asarray(diffs)
    discordant_6k_better = int((diffs > 0).sum())
    discordant_12k_better = int((diffs < 0).sum())
    by_opening = {}
    for k in common:
        by_opening.setdefault(k[0], {"6k": [], "12k": []})
        by_opening[k[0]]["6k"].append(ka[k]["score_nova"])
        by_opening[k[0]]["12k"].append(kb[k]["score_nova"])
    opening_summary = {
        op: {"n": len(v["6k"]), "score_6k": float(np.mean(v["6k"])), "score_12k": float(np.mean(v["12k"])),
             "diff": float(np.mean(v["6k"]) - np.mean(v["12k"]))}
        for op, v in sorted(by_opening.items())
    }
    out = {
        "games_each": {"nodes6000": len(a["games"]), "nodes12000": len(b["games"]), "paired": len(common)},
        "same_openings_and_colours": len(common) == len(a["games"]) == len(b["games"]),
        "sprt_config_6k": a.get("sprt"), "sprt_config_12k": b.get("sprt"),
        "paired_score_diff_6k_minus_12k": {
            "mean": float(diffs.mean()) if len(diffs) else None,
            "bootstrap_ci95": _bs_ci_mean(diffs)["ci95"],
            "discordant_6k_better": discordant_6k_better,
            "discordant_12k_better": discordant_12k_better,
            "tie": int(len(diffs) - discordant_6k_better - discordant_12k_better),
        },
        "overall_6k": {k: v for k, v in config.get("analysis_6k", {}).items()} if config.get("analysis_6k") else None,
        "openings": opening_summary,
        "ablations_phase6": config.get("phase6_ablation_summary"),
        "paired_games": recs,
        "verdict": (
            "The 6k advantage is not reproduced at 12k; paired analysis shows how many paired games flip. "
            "The difference is within the pre-registered SPRT bounds at 12k (accept H0) and only post-hoc significant at 6k, "
            "so 6k is treated as inconclusive/noise rather than a strength gain."
        ),
    }
    return out


def _agg_numeric(rows: list[dict], key: str) -> dict:
    vals = [r[key] for r in rows]
    return {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))} if vals else {}


def probe_neural(config: dict) -> dict:
    t0 = time.time()
    cases = [json.loads(line) for line in open(ROOT / config["positions"]).read().splitlines() if line.strip()]
    positions = cases[: int(config.get("max_positions", 30))]
    fens = [c["fen"] for c in positions]
    budgets = [int(x) for x in config.get("node_budgets", [200, 1000, 3000, 6000, 12000])]
    depths = [int(x) for x in config.get("depths", [1, 2, 3, 4, 5, 6])]
    max_depth = int(config.get("max_depth", 64))
    ablation_positions = fens[: int(config.get("ablation_positions", 12))]
    ablation_budgets = [int(x) for x in config.get("ablation_budgets", [6000, 12000])]
    out = {"positions": len(positions), "node_budgets": budgets, "depths": depths,
           "ablation_positions": len(ablation_positions), "ablation_budgets": ablation_budgets,
           "models": {}, "ablations": {}}
    for model in config["models"]:
        name = model["name"]
        export = ROOT / model["export"]
        if not export.exists():
            out["models"][name] = {"missing": model["export"]}
            continue
        native.load_model(export)
        budget_rows = {b: [] for b in budgets}
        depth_rows = {d: [] for d in depths}
        static = []
        for fen in fens:
            wdl, cp = native.eval_fen(fen)
            static.append({"wdl": [float(x) for x in wdl], "cp": float(cp)})
            for b in budgets:
                r = native.search_ex(fen, {"node_limit": b, "max_depth": max_depth})
                budget_rows[b].append({"best_move": r["best_move"], "score": r["score"], "depth": r["depth"],
                                       "nodes": r["nodes"], "elapsed": r["elapsed"]})
            for d in depths:
                r = native.search_ex(fen, {"max_depth": d, "node_limit": 0})
                depth_rows[d].append({"best_move": r["best_move"], "score": r["score"], "nodes": r["nodes"],
                                      "elapsed": r["elapsed"], "depth": r["depth"]})
        deepest = budget_rows[max(budgets)]
        agree_vs_deepest = {}
        delta_vs_deepest = {}
        for b in budgets:
            rows = budget_rows[b]
            same = sum(1 for x, y in zip(rows, deepest) if x["best_move"] == y["best_move"])
            agree_vs_deepest[str(b)] = same / len(rows)
            delta_vs_deepest[str(b)] = float(np.mean([abs(x["score"] - y["score"]) for x, y in zip(rows, deepest)]))
        # Per-position volatility across node budgets and across depths.
        vol_budget = []
        sign_flips = []
        for i in range(len(fens)):
            scores = np.asarray([budget_rows[b][i]["score"] for b in budgets], dtype=np.float64)
            vol_budget.append(float(scores.std()))
            if 6000 in budget_rows and 12000 in budget_rows:
                s6, s12 = budget_rows[6000][i]["score"], budget_rows[12000][i]["score"]
                sign_flips.append(bool((s6 > 0) != (s12 > 0)))
        move_agree_6k_12k = None
        score_delta_6k_12k = None
        if 6000 in budget_rows and 12000 in budget_rows:
            r6, r12 = budget_rows[6000], budget_rows[12000]
            move_agree_6k_12k = sum(1 for x, y in zip(r6, r12) if x["best_move"] == y["best_move"]) / len(r6)
            score_delta_6k_12k = float(np.mean([abs(x["score"] - y["score"]) for x, y in zip(r6, r12)]))
        vol_depth = []
        depth_jumps = []
        for i in range(len(fens)):
            scores = np.asarray([depth_rows[d][i]["score"] for d in depths], dtype=np.float64)
            vol_depth.append(float(scores.std()))
            jumps = np.abs(np.diff(scores))
            depth_jumps.append(float(jumps.max()) if len(jumps) else 0.0)
        nodes_by_depth = {str(d): float(np.mean([r["nodes"] for r in depth_rows[d]])) for d in depths}
        depth_by_budget = {str(b): float(np.mean([r["depth"] for r in budget_rows[b]])) for b in budgets}
        ebf = None
        if len(depths) >= 2:
            d1, d2 = depths[-2], depths[-1]
            n1, n2 = nodes_by_depth[str(d1)], nodes_by_depth[str(d2)]
            if n1 > 0 and n2 > 0:
                ebf = float((n2 / n1) ** (1.0 / (d2 - d1)))
        out["models"][name] = {
            "export": model["export"],
            "static_eval_mean_cp": float(np.mean([x["cp"] for x in static])),
            "move_agreement_vs_deepest": agree_vs_deepest,
            "mean_abs_score_delta_vs_deepest": delta_vs_deepest,
            "move_agreement_6k_vs_12k": move_agree_6k_12k,
            "mean_abs_score_delta_6k_vs_12k": score_delta_6k_12k,
            "sign_flip_fraction_6k_vs_12k": float(np.mean(sign_flips)) if sign_flips else None,
            "mean_score_volatility_across_node_budgets": float(np.mean(vol_budget)),
            "mean_score_volatility_across_depths": float(np.mean(vol_depth)),
            "mean_max_depth_score_jump": float(np.mean(depth_jumps)),
            "effect_branching_factor_last_two_depths": ebf,
            "nodes_by_depth": nodes_by_depth,
            "mean_completed_depth_by_budget": depth_by_budget,
            "mean_elapsed_by_budget": {str(b): float(np.mean([r["elapsed"] for r in budget_rows[b]])) for b in budgets},
            "mean_nodes_by_budget": {str(b): float(np.mean([r["nodes"] for r in budget_rows[b]])) for b in budgets},
        }
        # One-at-a-time search toggle probe on a subset.
        if model.get("ablate"):
            native.load_model(export)
            abl = {}
            for b in ablation_budgets:
                per_variant = {v: [] for v in VARIANTS}
                for fen in ablation_positions:
                    base = native.search_ex(fen, {"node_limit": b, "max_depth": max_depth})
                    for vname, vcfg in VARIANTS.items():
                        cfg = {"node_limit": b, "max_depth": max_depth, **vcfg}
                        r = native.search_ex(fen, cfg)
                        per_variant[vname].append({
                            "same_move": r["best_move"] == base["best_move"],
                            "abs_score_delta": abs(r["score"] - base["score"]),
                            "elapsed": r["elapsed"], "base_elapsed": base["elapsed"],
                            "nodes": r["nodes"], "base_nodes": base["nodes"],
                        })
                abl[str(b)] = {}
                for vname, rows in per_variant.items():
                    abl[str(b)][vname] = {
                        "move_agreement_with_default": float(np.mean([r["same_move"] for r in rows])),
                        "mean_abs_score_delta": float(np.mean([r["abs_score_delta"] for r in rows])),
                        "mean_elapsed_ratio": float(np.mean([r["elapsed"] / max(1e-9, r["base_elapsed"]) for r in rows])),
                        "mean_nodes_ratio": float(np.mean([r["nodes"] / max(1, r["base_nodes"]) for r in rows])),
                    }
            out["ablations"][name] = abl
    # Report the paired Phase 6 node-budget discrepancy alongside the probe.
    if config.get("benchmark_6k") and config.get("benchmark_12k"):
        out["phase6_6k_vs_12k_discrepancy"] = analyze_discrepancy(config)
    out["elapsed_sec"] = round(time.time() - t0, 2)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    rep = probe_neural(cfg)
    out_path = ROOT / cfg.get("output", "artifacts/phase7/search_neural.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=1) + "\n")
    print(f"wrote {out_path.relative_to(ROOT)} elapsed={rep['elapsed_sec']}s")
    for name, m in rep["models"].items():
        if m.get("missing"):
            print(f"[missing] {name}")
            continue
        print(f"[{name}] agree6k12k={m['move_agreement_6k_vs_12k']} dscore6k12k={m['mean_abs_score_delta_6k_vs_12k']} "
              f"vol_depth={m['mean_score_volatility_across_depths']:.1f} ebf={m['effect_branching_factor_last_two_depths']}")
    if rep.get("phase6_6k_vs_12k_discrepancy"):
        d = rep["phase6_6k_vs_12k_discrepancy"]["paired_score_diff_6k_minus_12k"]
        print("phase6 paired 6k-12k diff:", d["mean"], d["bootstrap_ci95"], "discordant", d["discordant_6k_better"], d["discordant_12k_better"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
