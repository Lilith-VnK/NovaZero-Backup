"""Human-likeness evaluation on held-out / sealed GM positions.

Measures, per position phase (opening / middlegame / endgame):
  1. GM move agreement (top-1 / top-3) for the style head and objective policy head,
     against the uniform-over-legal baseline, with bootstrap CIs.
  2. Style consistency: position-type accuracy/macro-F1, phase spread of GM agreement,
     and the hybrid engine's style-profile consistency across phases.
  3. No self-harm: objective loss of the hybrid engine's chosen move versus a deeper
     verifier search, compared with the pure objective baseline (margin-violation rate,
     self-harm rate above a cp threshold, mean/max loss).

Usage: python -m novazero.human_eval --config configs/phase4_human_eval.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import yaml

from . import board as B
from . import native as N
from .encoding import legal_policy_map
from .hybrid import HybridEngine, child_fen
from .style import StyleEvaluator, TYPE_NAMES

PAD_INDEX = 40960
PHASE_OF_TYPE = {0: "opening", 1: "middlegame", 2: "middlegame", 3: "endgame", 4: "endgame"}
PHASES = ["opening", "middlegame", "endgame"]


def _fen_str(value) -> str:
    return value.decode() if isinstance(value, (bytes, bytearray, np.bytes_)) else str(value)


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


def _batch_logits(model, feats):
    emb = model["emb"]
    z = model["b0"][None, :].repeat(feats.shape[0], axis=0)
    pad = feats >= emb.shape[0] - 1
    for k in range(feats.shape[1]):
        col = feats[:, k].astype(np.int64)
        valid = ~pad[:, k]
        z[valid] += emb[col[valid]]
    np.clip(z, 0.0, 1.0, out=z)
    h = z @ model["w1"] + model["b1"]
    np.clip(h, 0.0, 1.0, out=h)
    return h @ model["w_pol"] + model["b_pol"]


def _bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int) -> list[float]:
    if len(values) == 0:
        return [0.0, 0.0]
    if n_boot <= 0:
        return [float(values.mean()), float(values.mean())]
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _aggregate_rank_metrics(ranks: list[int], nlegal: list[int], ce: list[float],
                            rng: np.random.Generator, n_boot: int) -> dict:
    r = np.asarray(ranks, dtype=np.float64)
    n = len(r)
    if n == 0:
        return {"n": 0}
    top1 = (r < 1).astype(np.float64)
    top3 = (r < 3).astype(np.float64)
    nl = np.asarray(nlegal, dtype=np.float64)
    return {
        "n": int(n),
        "top1": float(top1.mean()),
        "top1_ci95": _bootstrap_ci(top1, rng, n_boot),
        "top3": float(top3.mean()),
        "top3_ci95": _bootstrap_ci(top3, rng, n_boot),
        "top5": float((r < 5).mean()),
        "mrr": float((1.0 / (r + 1.0)).mean()),
        "ndcg_at_5": float(np.where(r < 5, 1.0 / np.log2(r + 2.0), 0.0).mean()),
        "cross_entropy": float(np.mean(ce)) if ce else None,
        "uniform_baseline": {
            "top1": float((1.0 / nl).mean()),
            "top3": float((np.minimum(3.0, nl) / nl).mean()),
            "cross_entropy": float(np.log(nl).mean()),
        },
    }


def _policy_agreement(logits, npz, ids, rng, n_boot):
    legal_offsets = npz["legal_offsets"]
    legal_idx = npz["legal_idx"]
    move_idx = npz["move_idx"]
    type_label = npz["type_label"]
    ranks, nlegal, ce, phases = [], [], [], []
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
        nlegal.append(len(li))
        lm = lv - lv.max()
        lp = lm - math.log(np.exp(lm).sum())
        ce.append(-float(lp[tpos]))
        phases.append(PHASE_OF_TYPE[int(type_label[i])])
    phases_arr = np.asarray(phases)
    out = {"overall": _aggregate_rank_metrics(ranks, nlegal, ce, rng, n_boot), "by_phase": {}}
    for ph in PHASES:
        sel = np.where(phases_arr == ph)[0]
        out["by_phase"][ph] = _aggregate_rank_metrics(
            [ranks[j] for j in sel], [nlegal[j] for j in sel],
            [ce[j] for j in sel], rng, n_boot)
    return out


def _type_metrics(logits_type, type_label, ids, num_types):
    pred = np.argmax(logits_type, axis=1)
    y = type_label[ids].astype(np.int64)
    cm = np.zeros((num_types, num_types), dtype=np.int64)
    for a, b in zip(y, pred):
        cm[int(a), int(b)] += 1
    f1s = []
    for c in range(num_types):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
    return {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()) if len(y) else 0.0,
        "macro_f1": float(np.mean(f1s)),
        "per_class_f1": {TYPE_NAMES[c]: float(f1s[c]) for c in range(num_types)},
        "confusion": cm.tolist(),
        "type_names": TYPE_NAMES,
    }


def _verifier_search(fen: str, verify_depth: int, tt_bits: int = 16):
    res = N.search_ex(fen, {"max_depth": int(verify_depth), "time_limit": 0.0,
                            "tt_bits": int(tt_bits)})
    return {
        "best_score": int(res["score"]),
        "best_move": int(res["best_move"]),
        "root": {int(m): int(s) for m, s in zip(res["root_moves"], res["root_scores"])},
    }


def _verifier_loss(bd: B.Board, fen: str, chosen_move: int, ver: dict,
                   verify_depth: int, tt_bits: int) -> int:
    root = ver["root"]
    if chosen_move in root:
        sc = root[chosen_move]
    else:
        cfg = {"max_depth": max(0, int(verify_depth) - 1), "time_limit": 0.0,
               "tt_bits": int(tt_bits)}
        child = N.search_ex(child_fen(bd, chosen_move), cfg)
        sc = -int(child["score"])
    return max(0, ver["best_score"] - sc)


def _hybrid_evaluation(npz, ids, cfg, rng):
    models = cfg["models"]
    hy = cfg["hybrid"]
    search_depth = int(hy.get("search_depth", 3))
    verify_depth = int(hy.get("verify_depth", 4))
    margin = int(hy.get("objective_margin_cp", 40))
    self_harm_cp = int(hy.get("self_harm_threshold_cp", 150))
    tt_bits = int(hy.get("tt_bits", 16))
    engine = HybridEngine(
        models["primary"],
        style_path=models["style"],
        second_model_path=models.get("second"),
        search_config={"max_depth": search_depth, "tt_bits": tt_bits},
        objective_margin_cp=margin,
        style_weight=float(hy.get("style_weight", 1.0)),
        risk_aversion=float(hy.get("risk_aversion", 0.5)),
        refine_root_moves=int(hy.get("refine_root_moves", 16)),
        verify_time_limit=float(hy.get("verify_time_limit", 0.0)),
    )
    se = engine.style
    rows = []
    t_all = time.time()
    for k, i in enumerate(ids):
        fen = bytes(npz["fens"][i]).decode().strip("\x00")
        bd = B.Board(fen)
        phase = PHASE_OF_TYPE[int(npz["type_label"][i])]
        gm_move = legal_policy_map(bd).get(int(npz["move_idx"][i]))
        # Style-head ranking over legal moves (used for style consistency metrics).
        idxs, probs = se.policy_probs_by_index(bd)
        pi_to_move = legal_policy_map(bd)
        ranked = sorted(zip(idxs, probs), key=lambda kv: -kv[1])
        style_top1 = pi_to_move[int(ranked[0][0])]
        style_top3 = {pi_to_move[int(pi)] for pi, _ in ranked[:3]}
        style_prob_by_move = {pi_to_move[int(pi)]: float(p) for pi, p in zip(idxs, probs)}
        t0 = time.time()
        res = engine.analyze(bd)
        elapsed_ms = (time.time() - t0) * 1000.0
        chosen = int(res["move"])
        ver = _verifier_search(fen, verify_depth, tt_bits)
        vbest_move = ver["best_move"]
        loss_hybrid = _verifier_loss(bd, fen, chosen, ver, verify_depth, tt_bits)
        # Objective-only baseline: main search best move at the engine's search depth.
        base_move = int(res["best_move"])
        loss_base = _verifier_loss(bd, fen, base_move, ver, verify_depth, tt_bits)
        rows.append({
            "i": int(i), "phase": phase,
            "chosen": res["uci"], "base_move": B.move_uci(base_move),
            "verifier_best": B.move_uci(vbest_move),
            "loss_hybrid": int(loss_hybrid), "loss_objective": int(loss_base),
            "margin_violation": bool(loss_hybrid > margin),
            "self_harm": bool(loss_hybrid > self_harm_cp),
            "baseline_self_harm": bool(loss_base > self_harm_cp),
            "fallback": bool(res["fallback"]),
            "style_deviation": bool(chosen != base_move),
            "style_prob_chosen": float(style_prob_by_move.get(chosen, 0.0)),
            "in_style_top1": bool(chosen == style_top1),
            "in_style_top3": bool(chosen in style_top3),
            "gm_hit": bool(gm_move is not None and chosen == gm_move),
            "gm_hit_style_top1": bool(gm_move is not None and style_top1 == gm_move),
            "explanation": res["explanation"],
            "elapsed_ms": round(elapsed_ms, 2),
        })
        if (k + 1) % 20 == 0:
            print(f"[human_eval] hybrid {k + 1}/{len(ids)} positions", flush=True)

    def summarize(sel_rows):
        n = len(sel_rows)
        if n == 0:
            return {"n": 0}
        lh = np.asarray([r["loss_hybrid"] for r in sel_rows], dtype=np.float64)
        lo = np.asarray([r["loss_objective"] for r in sel_rows], dtype=np.float64)
        return {
            "n": n,
            "hybrid_mean_loss_cp": float(lh.mean()),
            "hybrid_median_loss_cp": float(np.median(lh)),
            "hybrid_max_loss_cp": float(lh.max()),
            "hybrid_margin_violation_rate": float(np.mean([r["margin_violation"] for r in sel_rows])),
            "hybrid_self_harm_rate": float(np.mean([r["self_harm"] for r in sel_rows])),
            "objective_mean_loss_cp": float(lo.mean()),
            "objective_median_loss_cp": float(np.median(lo)),
            "objective_max_loss_cp": float(lo.max()),
            "objective_margin_violation_rate": float(np.mean(lo > margin)),
            "objective_self_harm_rate": float(np.mean([r["baseline_self_harm"] for r in sel_rows])),
            "fallback_rate": float(np.mean([r["fallback"] for r in sel_rows])),
            "style_deviation_rate": float(np.mean([r["style_deviation"] for r in sel_rows])),
            "style_top3_rate": float(np.mean([r["in_style_top3"] for r in sel_rows])),
            "style_top1_rate": float(np.mean([r["in_style_top1"] for r in sel_rows])),
            "mean_style_prob_chosen": float(np.mean([r["style_prob_chosen"] for r in sel_rows])),
            "gm_hit_at_1": float(np.mean([r["gm_hit"] for r in sel_rows])),
            "mean_elapsed_ms": float(np.mean([r["elapsed_ms"] for r in sel_rows])),
        }

    overall = summarize(rows)
    by_phase = {ph: summarize([r for r in rows if r["phase"] == ph]) for ph in PHASES}
    for ph in PHASES:
        if by_phase[ph]["n"] > 0:
            rr = [r["gm_hit"] for r in rows if r["phase"] == ph]
            by_phase[ph]["gm_hit_at_1_ci95"] = _bootstrap_ci(np.asarray(rr, dtype=float), rng, 500)

    def spread(key):
        vals = [by_phase[ph][key] for ph in PHASES if by_phase[ph]["n"] > 0]
        return float(max(vals) - min(vals)) if len(vals) > 1 else 0.0

    consistency = {
        "gm_hit_at_1_phase_spread": spread("gm_hit_at_1"),
        "style_top3_rate_phase_spread": spread("style_top3_rate"),
        "style_deviation_rate_phase_spread": spread("style_deviation_rate"),
        "style_prob_chosen_phase_spread": spread("mean_style_prob_chosen"),
        "style_top3_rate_overall": overall["style_top3_rate"],
        "style_deviation_rate_overall": overall["style_deviation_rate"],
        "phase_style_top3_rate_min_over_mean": float(
            min(by_phase[ph]["style_top3_rate"] for ph in PHASES if by_phase[ph]["n"] > 0)
            / max(1e-9, np.mean([by_phase[ph]["style_top3_rate"] for ph in PHASES
                                 if by_phase[ph]["n"] > 0]))
            if any(by_phase[ph]["n"] > 0 for ph in PHASES) else 0.0
        ),
    }
    return {
        "config": {
            "search_depth": search_depth, "verify_depth": verify_depth,
            "objective_margin_cp": margin, "self_harm_threshold_cp": self_harm_cp,
            "tt_bits": tt_bits, "n_positions": len(rows),
            "wall_seconds": round(time.time() - t_all, 2),
        },
        "no_self_harm": {"overall": overall, "by_phase": by_phase},
        "style_consistency": consistency,
        "samples": rows,
    }


def evaluate_human_likeness(cfg: dict, npz_path: str | None = None,
                            split_id: int | None = 2) -> dict:
    rng = np.random.default_rng(int(cfg.get("seed", 2026)))
    npz_path = npz_path or cfg["human_dataset"]
    npz = np.load(npz_path)
    if split_id is not None and "split_id" in npz.files:
        pool = np.where(npz["split_id"] == int(split_id))[0]
    else:
        pool = np.arange(len(npz["fens"]))
    agr_cfg = cfg.get("agreement", {})
    n_agree = min(int(agr_cfg.get("max_positions", 3000)), len(pool))
    agree_ids = np.sort(rng.choice(pool, n_agree, replace=False))
    n_boot = int(agr_cfg.get("bootstrap", 1000))

    models = cfg["models"]
    obj_model = _load_npz_model(models["primary"])
    sty_model = _load_npz_model(models["style"])
    feats = npz["feats"][agree_ids]
    if obj_model["emb"].shape[0] > PAD_INDEX + 1:
        import chess
        from .gm_data import features_chess_v2
        pad = obj_model["emb"].shape[0] - 1
        rows = [features_chess_v2(chess.Board(_fen_str(npz["fens"][i]))) for i in agree_ids]
        width = max(64, max((len(r) for r in rows), default=1))
        obj_feats = np.full((len(rows), width), pad, dtype=np.int64)
        for k, r in enumerate(rows):
            obj_feats[k, :len(r)] = r
    else:
        obj_feats = feats
    obj_logits = _batch_logits(obj_model, obj_feats)
    sty_logits = _batch_logits(sty_model, feats)
    obj_agreement = _policy_agreement(obj_logits, npz, agree_ids, rng, n_boot)
    sty_agreement = _policy_agreement(sty_logits, npz, agree_ids, rng, n_boot)

    # Position-type head metrics on the style model's type head.
    zf = np.load(models["style"])
    z = sty_model["b0"][None, :].repeat(len(feats), axis=0)
    pad = feats == PAD_INDEX
    for k in range(feats.shape[1]):
        col = feats[:, k].astype(np.int64)
        valid = ~pad[:, k]
        z[valid] += sty_model["emb"][col[valid]]
    np.clip(z, 0.0, 1.0, out=z)
    h = z @ sty_model["w1"] + sty_model["b1"]
    np.clip(h, 0.0, 1.0, out=h)
    type_logits = h @ zf["w_type"].astype(np.float32) + zf["b_type"].astype(np.float32)
    type_metrics = _type_metrics(type_logits, npz["type_label"], agree_ids, len(TYPE_NAMES))

    # Hybrid evaluation sample (shorter plies to keep runtime bounded).
    hy_cfg = cfg.get("hybrid", {})
    n_hybrid = min(int(hy_cfg.get("max_positions", 120)), len(pool))
    mid_pool = pool[npz["ply"][pool] < int(hy_cfg.get("max_ply", 80))] if "ply" in npz.files else pool
    hy_ids = np.sort(rng.choice(mid_pool, min(n_hybrid, len(mid_pool)), replace=False))
    hybrid = _hybrid_evaluation(npz, hy_ids, cfg, rng)
    if not cfg.get("save_samples", False):
        hybrid.pop("samples", None)

    phase_consistency = {
        "gm_hit_style_top1_phase_spread": (
            max(sty_agreement["by_phase"][ph]["top1"] for ph in PHASES if sty_agreement["by_phase"][ph]["n"] > 0)
            - min(sty_agreement["by_phase"][ph]["top1"] for ph in PHASES if sty_agreement["by_phase"][ph]["n"] > 0)
        ) if any(sty_agreement["by_phase"][ph]["n"] > 0 for ph in PHASES) else 0.0,
        "phase_top1_min_over_max": (
            min(sty_agreement["by_phase"][ph]["top1"] for ph in PHASES if sty_agreement["by_phase"][ph]["n"] > 0)
            / max(1e-9, max(sty_agreement["by_phase"][ph]["top1"] for ph in PHASES
                            if sty_agreement["by_phase"][ph]["n"] > 0))
        ) if any(sty_agreement["by_phase"][ph]["n"] > 0 for ph in PHASES) else 0.0,
    }
    result = {
        "dataset": str(npz_path),
        "split_id": split_id,
        "positions_available": int(len(pool)),
        "seed": int(cfg.get("seed", 2026)),
        "phases": PHASES,
        "phase_of_type": {TYPE_NAMES[k]: v for k, v in PHASE_OF_TYPE.items()},
        "gm_move_agreement": {
            "style_head": sty_agreement,
            "objective_policy": obj_agreement,
            "style_minus_objective_top1": (
                sty_agreement["overall"]["top1"] - obj_agreement["overall"]["top1"]
            ),
        },
        "style_consistency": {
            "type_head": type_metrics,
            "phase_agreement": phase_consistency,
            "hybrid": hybrid["style_consistency"],
        },
        "no_self_harm": {
            "config": hybrid["config"],
            "overall": hybrid["no_self_harm"]["overall"],
            "by_phase": hybrid["no_self_harm"]["by_phase"],
        },
    }
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--split", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    split_id = args.split if args.split is not None else cfg.get("split_id", 2)
    result = evaluate_human_likeness(cfg, args.dataset, split_id)
    out = Path(args.out or cfg.get("out", "artifacts/phase4/human_eval.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
