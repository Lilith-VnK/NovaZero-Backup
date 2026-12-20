"""Phase 3 ablation matrix: hybrid components on/off with strength, latency and style metrics.

Usage: python -m novazero.phase3_ablation --config configs/phase3_ablation.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import yaml

from . import board as B
from . import native as N
from .encoding import legal_policy_map
from .engine import OPENINGS, match
from .hybrid import HybridEngine
from .style import StyleEvaluator, TYPE_NAMES

PAD_INDEX = 40960


def _load_npz_model(path):
    z = np.load(path)
    return {
        "emb": z["emb"].astype(np.float32),
        "b0": z["b0"].astype(np.float32),
        "w1": z["w1"].astype(np.float32),
        "b1": z["b1"].astype(np.float32),
        "w_pol": z["w_pol"].astype(np.float32),
        "b_pol": z["b_pol"].astype(np.float32),
    }


def _summed_features(model, feats):
    emb = model["emb"]
    z = model["b0"][None, :].repeat(feats.shape[0], axis=0)
    pad = feats == PAD_INDEX
    for k in range(feats.shape[1]):
        col = feats[:, k].astype(np.int64)
        valid = ~pad[:, k]
        z[valid] += emb[col[valid]]
    return z


def _logits(model, feats):
    z = _summed_features(model, feats)
    np.clip(z, 0.0, 1.0, out=z)
    h = z @ model["w1"] + model["b1"]
    np.clip(h, 0.0, 1.0, out=h)
    return h @ model["w_pol"] + model["b_pol"]


def relevance_metrics(logits, legal_offsets, legal_idx, move_idx, ids):
    ranks = []
    ce = []
    loglegal = []
    for k, i in enumerate(ids):
        s, e = int(legal_offsets[i]), int(legal_offsets[i + 1])
        li = legal_idx[s:e].astype(np.int64)
        lv = logits[k, li].astype(np.float64)
        tgt = int(move_idx[i])
        pos = np.where(li == tgt)[0]
        if len(pos) == 0:
            continue
        tpos = int(pos[0])
        tl = lv[tpos]
        ranks.append(int((lv > tl).sum()))
        lm = lv - lv.max()
        lp = lm - math.log(np.exp(lm).sum())
        ce.append(-float(lp[tpos]))
        loglegal.append(math.log(len(li)))
    r = np.asarray(ranks)
    return {
        "n": int(len(r)),
        "recall_at_1": float((r < 1).mean()) if len(r) else 0.0,
        "recall_at_3": float((r < 3).mean()) if len(r) else 0.0,
        "recall_at_5": float((r < 5).mean()) if len(r) else 0.0,
        "mrr": float((1.0 / (r + 1)).mean()) if len(r) else 0.0,
        "ndcg_at_5": float(np.where(r < 5, 1.0 / np.log2(r + 2.0), 0.0).mean()) if len(r) else 0.0,
        "cross_entropy": float(np.mean(ce)) if ce else 0.0,
        "uniform_cross_entropy_over_legal": float(np.mean(loglegal)) if loglegal else 0.0,
    }


def _perf_summary(samples):
    if not samples:
        return {}
    keys = ["ms", "nodes", "depth", "root_entropy", "root_disagreement", "verify_extra"]
    out = {}
    for k in keys:
        vals = [s[k] for s in samples if k in s]
        if vals:
            out[k + "_mean"] = float(np.mean(vals))
            out[k + "_p95"] = float(np.percentile(vals, 95))
    out["human_hit_at_1"] = float(np.mean([s["human_hit"] for s in samples]))
    out["n"] = len(samples)
    return out


def _judged_ids(npz, cfg, rng):
    split_id = npz["split_id"]
    test_ids = np.where(split_id == 2)[0]
    n_style = int(cfg["judged"]["positions_style"])
    n_search = int(cfg["judged"]["positions_search"])
    n_hybrid = int(cfg["judged"]["positions_hybrid"])
    picked_style = rng.choice(test_ids, min(n_style, len(test_ids)), replace=False)
    # judged positions for search/hybrid: sample among early-to-mid plies for speed
    pool = test_ids[npz["ply"][test_ids] < 80]
    picked_search = rng.choice(pool, min(n_search, len(pool)), replace=False)
    picked_hybrid = rng.choice(pool, min(n_hybrid, len(pool)), replace=False)
    return picked_style, picked_search, picked_hybrid


def _human_move_for(bd, move_idx):
    pmap = legal_policy_map(bd)
    return pmap.get(int(move_idx))


def run_ablation(cfg):
    rng = np.random.default_rng(int(cfg.get("seed", 1234)))
    npz = np.load(cfg["human_dataset"])
    style_ids, search_ids, hybrid_ids = _judged_ids(npz, cfg, rng)

    # 1. Policy relevance before/after on the judged human-move query set.
    obj_model = _load_npz_model(cfg["models"]["primary"])
    sty_model = _load_npz_model(cfg["models"]["style"])
    feats = npz["feats"][style_ids]
    obj_logits = _logits(obj_model, feats)
    sty_logits = _logits(sty_model, feats)
    legal_offsets, legal_idx, move_idx = npz["legal_offsets"], npz["legal_idx"], npz["move_idx"]
    relevance = {
        "before_objective_policy": relevance_metrics(obj_logits, legal_offsets, legal_idx, move_idx, style_ids),
        "after_style_head": relevance_metrics(sty_logits, legal_offsets, legal_idx, move_idx, style_ids),
        "judged_query_set": {
            "source": "held-out human games (test split by game)",
            "n": int(len(style_ids)),
        },
    }
    try:
        with open(cfg["style_metrics"]) as f:
            sm = json.load(f)
        relevance["style_head_eval"] = {"val": sm.get("val"), "test": sm.get("test")}
    except Exception:
        pass

    # 2. Search component ablation on judged FEN positions.
    N.load_model(cfg["models"]["primary"])
    N.load_model_second(cfg["models"]["second"])
    depth = int(cfg["depth"])
    tt_bits = int(cfg["tt_bits"])
    variants = {
        "baseline": {},
        "policy_ordering": {"policy_ordering": True},
        "policy_pruning_top6": {
            "policy_ordering": True, "policy_topk": 6,
            "policy_prune_min_depth": 2, "policy_prune_max_ply": 8,
        },
        "uncertainty_ext": {
            "uncertainty_ext": True, "entropy_thresh": 0.55,
            "uncertainty_max_ext": 1, "uncertainty_max_ply": 20,
        },
        "root_verification": {
            "verify_enabled": True, "verify_extra_depth": 2,
            "verify_entropy_thresh": 0.6, "verify_disagreement_thresh": 0.05,
        },
        "all_search_hybrid": {
            "policy_ordering": True, "policy_topk": 6,
            "policy_prune_min_depth": 2, "policy_prune_max_ply": 8,
            "uncertainty_ext": True, "entropy_thresh": 0.55,
            "uncertainty_max_ext": 1, "uncertainty_max_ply": 20,
            "verify_enabled": True, "verify_extra_depth": 2,
            "verify_entropy_thresh": 0.6, "verify_disagreement_thresh": 0.05,
        },
    }
    search_results = {}
    match_openings = OPENINGS[:int(cfg["match"]["openings"])]
    match_max_plies = int(cfg["match"]["max_plies"])
    baseline_cache = {}
    for name, vcfg in variants.items():
        run_cfg = dict(vcfg)
        run_cfg.update({"max_depth": depth, "tt_bits": tt_bits})
        samples = []
        for idx in search_ids:
            fen = npz["fens"][idx].decode("ascii")
            bd = B.Board(fen)
            human_move = _human_move_for(bd, npz["move_idx"][idx])
            t0 = time.perf_counter()
            r = N.search_ex(fen, run_cfg)
            dt = (time.perf_counter() - t0) * 1000.0
            samples.append({
                "ms": dt, "nodes": r["nodes"], "depth": r["depth"],
                "root_entropy": r["root_entropy"], "root_disagreement": r["root_disagreement"],
                "verify_extra": r["verify_extra"],
                "human_hit": bool(human_move is not None and r["best_move"] == human_move),
            })
            if name == "baseline":
                baseline_cache[int(idx)] = {"best_move": r["best_move"], "score": r["score"]}
        res = _perf_summary(samples)
        m = match(
            lambda: N.NativeSearchEngine(depth=depth, tt_bits=tt_bits, config=vcfg),
            lambda: N.NativeSearchEngine(depth=depth, tt_bits=tt_bits, config={}),
            positions=match_openings, max_plies=match_max_plies,
        )
        res["match_vs_baseline"] = {
            "games": m["games"], "score": m["score_a"], "elo": m["elo_a_vs_b"],
            "elo_stderr": m["elo_stderr"], "wins": m["a_wins"], "losses": m["b_wins"],
            "draws": m["draws"],
        }
        res["config"] = vcfg
        search_results[name] = res

    # 3. Gumbel vs PUCT root search experiment.
    gcfg = cfg["gumbel"]
    gumbel_results = {}
    for mode, label in ((0, "puct"), (1, "gumbel")):
        samples = []
        for k, idx in enumerate(search_ids[:int(gcfg["positions"])]):
            fen = npz["fens"][idx].decode("ascii")
            bd = B.Board(fen)
            human_move = _human_move_for(bd, npz["move_idx"][idx])
            ab = baseline_cache.get(int(idx), {})
            ab_move = ab.get("best_move")
            t0 = time.perf_counter()
            r = N.gumbel_search(fen, mode=mode, top_k=int(gcfg["top_k"]), sims=int(gcfg["sims"]),
                                cpuct=float(gcfg["cpuct"]), gumbel_scale=float(gcfg["gumbel_scale"]),
                                seed=int(cfg["seed"]) + k)
            dt = (time.perf_counter() - t0) * 1000.0
            qbest = None
            for i, mv in enumerate(r["moves"]):
                if mv == r["best_move"]:
                    qbest = r["q_values"][i]
                    break
            samples.append({
                "ms": dt, "human_hit": bool(human_move is not None and r["best_move"] == human_move),
                "ab_agree": bool(ab_move is not None and r["best_move"] == ab_move),
                "root_entropy": r["root_entropy"], "q_chosen": qbest,
                "sims_used": r["sims_used"],
            })
        gres = _perf_summary(samples)
        gres["ab_move_agreement"] = float(np.mean([s["ab_agree"] for s in samples]))
        gres["q_chosen_mean"] = float(np.mean([s["q_chosen"] for s in samples if s["q_chosen"] is not None]))
        gres["root_entropy_mean"] = float(np.mean([s["root_entropy"] for s in samples]))
        gres["sims_used_mean"] = float(np.mean([s["sims_used"] for s in samples]))
        gumbel_results[label] = gres
    # PUCT vs Gumbel match (Gumbel as engine A).
    N.load_model(cfg["models"]["primary"])

    class GumbelEngine:
        def __init__(self, mode, seed_base):
            self.mode = mode
            self.seed_base = seed_base
            self.calls = 0

        def __call__(self, bd):
            self.calls += 1
            r = N.gumbel_search(bd.fen(), mode=self.mode, top_k=int(gcfg["top_k"]),
                                sims=int(gcfg["sims"]), cpuct=float(gcfg["cpuct"]),
                                gumbel_scale=float(gcfg["gumbel_scale"]),
                                seed=self.seed_base + self.calls)
            return r["best_move"]

    gm = match(
        lambda: GumbelEngine(1, int(cfg["seed"])),
        lambda: GumbelEngine(0, int(cfg["seed"]) + 100000),
        positions=OPENINGS[:int(gcfg["match_openings"])],
        max_plies=int(gcfg["match_max_plies"]),
    )
    gumbel_results["match_gumbel_vs_puct"] = {
        "games": gm["games"], "score_gumbel": gm["score_a"], "elo_gumbel_vs_puct": gm["elo_a_vs_b"],
        "elo_stderr": gm["elo_stderr"], "wins": gm["a_wins"], "losses": gm["b_wins"], "draws": gm["draws"],
        "config": {k: gcfg[k] for k in ("sims", "top_k", "cpuct", "gumbel_scale")},
    }

    # 4. Style-conditioned risk-aware selection ablation.
    style_cfg = cfg["style"]
    margin = int(style_cfg["objective_margin_cp"])
    sel_variants = {
        "objective_only": {"style_weight": 0.0, "risk_aversion": 0.0, "margin": margin},
        "style_margin": {"style_weight": float(style_cfg["style_weight"]), "risk_aversion": 0.0, "margin": margin},
        "style_risk_aware": {"style_weight": float(style_cfg["style_weight"]),
                             "risk_aversion": float(style_cfg["risk_aversion"]), "margin": margin},
        "style_risk_aware_strict_margin": {"style_weight": float(style_cfg["style_weight"]),
                                           "risk_aversion": float(style_cfg["risk_aversion"]),
                                           "margin": int(style_cfg["strict_margin_cp"])},
    }
    selection_results = {}
    judged_positions = []
    for idx in hybrid_ids:
        fen = npz["fens"][idx].decode("ascii")
        bd = B.Board(fen)
        human_move = _human_move_for(bd, npz["move_idx"][idx])
        judged_positions.append((int(idx), fen, human_move, int(npz["type_label"][idx])))
    for name, v in sel_variants.items():
        eng = HybridEngine(
            cfg["models"]["primary"], cfg["models"]["style"], cfg["models"]["second"],
            search_config={"max_depth": depth, "tt_bits": tt_bits},
            objective_margin_cp=v["margin"], style_weight=v["style_weight"],
            risk_aversion=v["risk_aversion"],
        )
        losses, hits, fallbacks, style_probs, type_hits, ms_list = [], [], [], [], [], []
        for idx, fen, human_move, type_lab in judged_positions:
            bd = B.Board(fen)
            t0 = time.perf_counter()
            r = eng.analyze(bd)
            ms_list.append((time.perf_counter() - t0) * 1000.0)
            losses.append(r["objective_loss_cp"])
            hits.append(bool(human_move is not None and r["move"] == human_move))
            fallbacks.append(bool(r["fallback"]))
            chosen = next((c for c in r["candidates"] if c["move"] == r["move"]), r["candidates"][-1])
            style_probs.append(chosen["style_prob"])
            type_hits.append(r["type_idx"] == type_lab)
        selection_results[name] = {
            "n": len(judged_positions),
            "config": v,
            "ms_mean": float(np.mean(ms_list)),
            "ms_p95": float(np.percentile(ms_list, 95)),
            "human_hit_at_1": float(np.mean(hits)),
            "mean_objective_loss_cp": float(np.mean(losses)),
            "max_objective_loss_cp": int(np.max(losses)) if losses else 0,
            "margin_violations": int(sum(1 for x in losses if x > v["margin"])),
            "fallback_rate": float(np.mean(fallbacks)),
            "mean_chosen_style_prob": float(np.mean(style_probs)),
            "position_type_accuracy": float(np.mean(type_hits)),
        }

    return {
        "config": cfg,
        "relevance": relevance,
        "search_ablation": search_results,
        "gumbel_puct": gumbel_results,
        "style_selection_ablation": selection_results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase3_ablation.yaml")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    t0 = time.time()
    res = run_ablation(cfg)
    res["elapsed_sec"] = time.time() - t0
    out = cfg["out"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({
        "relevance": {k: v for k, v in res["relevance"].items() if k.startswith(("before", "after"))},
        "search": {k: {"elo": v["match_vs_baseline"]["elo"],
                       "human_hit": v["human_hit_at_1"],
                       "ms": v["ms_mean"], "nodes": v["nodes_mean"]}
                   for k, v in res["search_ablation"].items()},
        "gumbel": res["gumbel_puct"],
        "style": res["style_selection_ablation"],
        "elapsed_sec": res["elapsed_sec"],
    }, indent=2))


if __name__ == "__main__":
    main()
