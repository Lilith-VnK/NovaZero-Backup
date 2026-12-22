"""Evaluation of a trained evaluator on the frozen test split, ablations and fixed-depth match.

Usage: python -m novazero.evaluate --config configs/smoke.yaml [--no-match]
The test split is read only here, never in training.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import yaml

from . import board as B
from .data import load_split, sha256_file
from .engine import OPENINGS, make_search_engine, match
from .eval_classical import evaluate as classical_eval
from .model import NovaNet
from .model_eval import ModelEvaluator
from .search import Searcher
from .train import evaluate_model, to_tensors


def test_baselines(cfg: dict, test_npz: dict) -> dict:
    train_npz = load_split(cfg["data"]["out_dir"], "train")
    prior = train_npz["wdl"].mean(0)
    w = test_npz["wdl"]
    n = w.shape[0]
    const_ce = float(-(w * np.log(np.clip(prior, 1e-9, 1))).sum(1).mean())
    const_brier = float(((prior - w) ** 2).sum(1).mean())
    const_acc = float((prior.argmax() == w.argmax(1)).mean())
    pol_len = test_npz["pol_len"]
    uniform_ce = float(np.log(pol_len).mean())
    uniform_top1 = float((1.0 / pol_len).mean())
    uniform_top3 = float((np.minimum(pol_len, 3) / pol_len).mean())
    # classical evaluator reference: logistic 2-class loss vs target expected score
    cls_loss = 0.0
    for fen, wdl in zip(test_npz["fens"], w):
        cp = classical_eval(B.Board(str(fen)))
        p = 1.0 / (1.0 + 10 ** (-cp / 400.0))
        p = min(max(p, 1e-6), 1 - 1e-6)
        e = float(wdl[0] + 0.5 * wdl[1])
        cls_loss += -(e * math.log(p) + (1 - e) * math.log(1 - p))
    return {
        "constant_prior": {"prior": prior.tolist(), "wdl_logloss": const_ce, "wdl_brier": const_brier,
                           "wdl_accuracy": const_acc},
        "uniform_policy": {"policy_ce": uniform_ce, "policy_top1": uniform_top1, "policy_top3": uniform_top3},
        "classical_eval": {"logistic_logloss_vs_expected_score": cls_loss / n},
    }


def policy_ordering_ablation(model_npz: str, cfg: dict, depth: int = 3, n_positions: int = 24) -> dict:
    test_npz = load_split(cfg["data"]["out_dir"], "test")
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    idx = rng.choice(len(test_npz["fens"]), size=min(n_positions, len(test_npz["fens"])), replace=False)
    ev = ModelEvaluator(model_npz)
    rows = []
    for i in idx:
        bd = B.Board(str(test_npz["fens"][i]))
        s_off = Searcher(ev.cp, policy_fn=None)
        r_off = s_off.search(bd, max_depth=depth)
        s_on = Searcher(ev.cp, policy_fn=ev.policy, policy_max_ply=2)
        r_on = s_on.search(bd, max_depth=depth)
        rows.append({"fen": str(test_npz["fens"][i]), "nodes_off": r_off.nodes, "nodes_on": r_on.nodes,
                     "same_move": r_off.best_move == r_on.best_move,
                     "score_off": r_off.score, "score_on": r_on.score})
    n = len(rows)
    return {
        "hypothesis": "H2: policy prior ordering reduces search nodes at fixed depth without changing quality",
        "depth": depth, "n_positions": n,
        "mean_nodes_without_policy": float(np.mean([r["nodes_off"] for r in rows])),
        "mean_nodes_with_policy": float(np.mean([r["nodes_on"] for r in rows])),
        "node_ratio_on_off": float(np.mean([r["nodes_on"] / max(1, r["nodes_off"]) for r in rows])),
        "top1_move_agreement": float(np.mean([r["same_move"] for r in rows])),
        "rows": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--wdl-only", default=None, help="path to ablation run dir (metrics.json)")
    ap.add_argument("--no-match", action="store_true")
    ap.add_argument("--match-depth", type=int, default=2)
    ap.add_argument("--max-plies", type=int, default=60)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out_dir = cfg["train"]["out_dir"]
    with open(os.path.join(out_dir, "metrics.json")) as f:
        summary = json.load(f)
    export_path = summary["export_path"]
    test_npz = load_split(cfg["data"]["out_dir"], "test")
    test_data = to_tensors(test_npz)

    mc = cfg["model"]
    model = NovaNet(hidden=int(mc.get("H", 64)), hidden2=int(mc.get("H2", 64)))
    ckpt = torch.load(os.path.join(out_dir, "model.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    test_metrics = evaluate_model(model, test_data, "cpu")
    baselines = test_baselines(cfg, test_npz)

    eval_out = {
        "split": "test (frozen; not read by training)",
        "n_test": int(test_data["features"].shape[0]),
        "config": args.config,
        "model_export_sha256": summary["export_sha256"],
        "model_metrics": test_metrics,
        "baselines": baselines,
        "delta_vs_constant_prior": {
            "wdl_logloss": test_metrics["wdl_logloss"] - baselines["constant_prior"]["wdl_logloss"],
            "wdl_brier": test_metrics["wdl_brier"] - baselines["constant_prior"]["wdl_brier"],
        },
        "delta_vs_uniform_policy": {
            "policy_ce": test_metrics["policy_ce"] - baselines["uniform_policy"]["policy_ce"],
            "policy_top1": test_metrics["policy_top1"] - baselines["uniform_policy"]["policy_top1"],
        },
        "eval_metrics_vs_val": {"final_val": summary["final_val"]},
    }
    if args.wdl_only:
        with open(os.path.join(args.wdl_only, "metrics.json")) as f:
            wsum = json.load(f)
        wval = wsum["final_val"]
        eval_out["ablation_wdl_only_vs_joint"] = {
            "hypothesis": "H3: joint policy+WDL training does not hurt WDL metrics vs WDL-only",
            "joint": {"wdl_logloss": test_metrics["wdl_logloss"], "wdl_brier": test_metrics["wdl_brier"],
                      "wdl_accuracy": test_metrics["wdl_accuracy"], "policy_top1": test_metrics["policy_top1"]},
            "wdl_only": {"wdl_logloss": wval["wdl_logloss"], "wdl_brier": wval["wdl_brier"],
                         "wdl_accuracy": wval["wdl_accuracy"]},
            "note": "wdl_only uses its own model.pt; metrics recomputed on its val split in that run",
        }
        # recompute WDL-only model on the frozen test split for a fair comparison
        wmodel = NovaNet(hidden=int(mc.get("H", 64)), hidden2=int(mc.get("H2", 64)))
        wckpt = torch.load(os.path.join(args.wdl_only, "model.pt"), map_location="cpu", weights_only=False)
        wmodel.load_state_dict(wckpt["model"])
        wt = evaluate_model(wmodel, test_data, "cpu")
        eval_out["ablation_wdl_only_vs_joint"]["wdl_only_test"] = {
            "wdl_logloss": wt["wdl_logloss"], "wdl_brier": wt["wdl_brier"], "wdl_accuracy": wt["wdl_accuracy"]}
    with open(os.path.join(out_dir, "eval.json"), "w") as f:
        json.dump(eval_out, f, indent=1)

    ablation = policy_ordering_ablation(export_path, cfg)
    with open(os.path.join(out_dir, "ablation.json"), "w") as f:
        json.dump(ablation, f, indent=1)

    if not args.no_match:
        ev = ModelEvaluator(export_path)
        t0 = time.time()
        res = match(
            lambda: make_search_engine(classical_eval, depth=args.match_depth, node_limit=20000),
            lambda: make_search_engine(ev.cp, depth=args.match_depth, node_limit=20000),
            max_plies=args.max_plies,
        )
        res["meta"] = {"depth": args.match_depth, "max_plies": args.max_plies,
                       "openings": len(OPENINGS), "engine_a": "classical material+PST",
                       "engine_b": "NovaZero NNUE-style WDL evaluator",
                       "model_export_sha256": summary["export_sha256"], "elapsed_sec": round(time.time() - t0, 1)}
        with open(os.path.join(out_dir, "match.json"), "w") as f:
            json.dump(res, f, indent=1)
    print(json.dumps({"test_metrics": test_metrics, "baselines": baselines,
                      "ablation": {k: v for k, v in ablation.items() if k != "rows"}}, indent=1))


if __name__ == "__main__":
    main()
