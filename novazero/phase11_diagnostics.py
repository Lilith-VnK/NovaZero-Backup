"""Phase 11 diagnostic measurements: calibration, margin width, and search budgets.

This module is read-only with respect to all historical artifacts. It measures:
- WDL calibration and score-scale statistics on frozen splits;
- effective root candidate width at a fixed 40 cp style margin;
- search depth/time/node behavior and best-move agreement across budgets.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import yaml

from . import board as B
from . import native as N
from .features import extract_features_v2
from .phase_signal import MAX_MATERIAL, expert_array, material_points_from_fen


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _cp_from_wdl(e: np.ndarray) -> np.ndarray:
    e = np.clip(e, 0.002, 0.998)
    return 400.0 * np.log10(e / (1.0 - e))


def _ece(expected: np.ndarray, target: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (expected >= lo) & (expected < hi)
        if i == bins - 1:
            mask = (expected >= lo) & (expected <= hi)
        n = int(mask.sum())
        if n:
            total += n * abs(float(expected[mask].mean() - target[mask].mean()))
    return total / max(len(expected), 1)


class ExportModel:
    def __init__(self, path: str):
        z = np.load(path)
        self.path = path
        self.emb = z["emb"].astype(np.float32)
        self.b0 = z["b0"].astype(np.float32)
        self.w1 = z["w1"].astype(np.float32)
        self.b1 = z["b1"].astype(np.float32)
        self.w_pol = z["w_pol"].astype(np.float32) if "w_pol" in z.files else None
        self.b_pol = z["b_pol"].astype(np.float32) if "b_pol" in z.files else None
        if "w_wdl" in z.files:
            self.w_wdl = [z["w_wdl"].astype(np.float32)]
            self.b_wdl = [z["b_wdl"].astype(np.float32)]
        else:
            i = 0
            self.w_wdl, self.b_wdl = [], []
            while f"w_wdl_{i}" in z.files:
                self.w_wdl.append(z[f"w_wdl_{i}"].astype(np.float32))
                self.b_wdl.append(z[f"b_wdl_{i}"].astype(np.float32))
                i += 1
            if not self.w_wdl:
                raise ValueError(f"no WDL head in {path}")
        self.wdl_experts = len(self.w_wdl)
        self.gated = "w_gate_0" in z.files and self.wdl_experts >= 2
        if self.gated:
            self.w_gate0 = z["w_gate_0"].astype(np.float32)
            self.b_gate0 = z["b_gate_0"].astype(np.float32)
            self.w_gate2 = z["w_gate_2"].astype(np.float32)
            self.b_gate2 = z["b_gate_2"].astype(np.float32)
        self.num_features = self.emb.shape[0]
        self.pad_limit = self.num_features - 1

    def forward(self, features: np.ndarray, fens: np.ndarray | None = None,
                chunk: int = 1024) -> tuple[np.ndarray, np.ndarray | None]:
        wdl_out, pol_out = [], []
        feats = np.asarray(features)
        mats = None
        if fens is not None:
            mats = np.array([material_points_from_fen(f) for f in fens], dtype=np.int16)
        for start in range(0, len(feats), chunk):
            f = feats[start:start + chunk].astype(np.int64)
            mask = f < self.pad_limit
            safe = np.where(mask, f, 0)
            emb_sum = np.zeros((len(f), self.emb.shape[1]), dtype=np.float32)
            for col in range(f.shape[1]):
                m = mask[:, col]
                if m.any():
                    emb_sum[m] += self.emb[safe[m, col]]
            z = np.clip(emb_sum + self.b0[None, :], 0.0, 1.0)
            h = np.clip(z @ self.w1 + self.b1[None, :], 0.0, 1.0)
            if self.wdl_experts == 1:
                logits = h @ self.w_wdl[0] + self.b_wdl[0][None, :]
            else:
                expert_logits = np.stack([h @ w + b[None, :]
                                          for w, b in zip(self.w_wdl, self.b_wdl)], axis=1)
                if mats is None:
                    logits = expert_logits[:, 0, :]
                else:
                    m = mats[start:start + chunk].astype(np.float64)
                    idx = expert_array(mats[start:start + chunk], self.wdl_experts)
                    if self.gated and self.wdl_experts >= 2:
                        gfeat = 2.0 * m / MAX_MATERIAL - 1.0
                        gpre = np.maximum(gfeat[:, None] * self.w_gate0[:, 0][None, :]
                                          + self.b_gate0[None, :], 0.0)
                        g = 1.0 / (1.0 + np.exp(-(gpre @ self.w_gate2.T + self.b_gate2[None, :])))
                        mixed = g * expert_logits[:, 0, :] + (1.0 - g) * expert_logits[:, 1, :]
                        if self.wdl_experts == 2:
                            logits = mixed
                        else:
                            logits = expert_logits[np.arange(len(h)), idx]
                            soft = idx < 2
                            logits[soft] = mixed[soft]
                    else:
                        logits = expert_logits[np.arange(len(h)), idx]
            wdl_out.append(logits)
            if self.w_pol is not None:
                pol_out.append(h @ self.w_pol + self.b_pol[None, :])
        return np.concatenate(wdl_out), (np.concatenate(pol_out) if pol_out else None)


def wdl_metrics(logits: np.ndarray, target: np.ndarray) -> dict:
    p = _softmax(logits.astype(np.float64))
    t = np.asarray(target, dtype=np.float64)
    eps = 1e-12
    logloss = float(-(t * np.log(np.clip(p, eps, 1.0))).sum(axis=1).mean())
    brier = float(((p - t) ** 2).sum(axis=1).mean())
    acc = float((p.argmax(1) == t.argmax(1)).mean())
    e_pred = p[:, 0] + 0.5 * p[:, 1]
    e_true = t[:, 0] + 0.5 * t[:, 1]
    cp = _cp_from_wdl(e_pred)
    ent = -(p * np.log(np.clip(p, eps, 1.0))).sum(axis=1)
    return {
        "ce": logloss,
        "brier": brier,
        "ece_expected_score": _ece(e_pred, e_true),
        "accuracy_argmax": acc,
        "mean_expected_score": float(e_pred.mean()),
        "mean_draw_prob": float(p[:, 1].mean()),
        "mean_entropy": float(ent.mean()),
        "cp_mean": float(cp.mean()),
        "cp_std": float(cp.std()),
        "cp_abs_p90": float(np.percentile(np.abs(cp), 90)),
    }


def _sample_fens(fens: np.ndarray, n: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    if len(fens) <= n:
        idx = np.arange(len(fens))
    else:
        idx = np.sort(rng.choice(len(fens), size=n, replace=False))
    return [str(fens[i]) for i in idx]


def margin_diagnostics(models: dict[str, ExportModel], fens: list[str],
                       margin_cp: float = 40.0) -> dict:
    margin_grid = [5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 60.0, 80.0, 120.0, 160.0]
    per_model = {name: {"positions": 0, "root_moves": [], "candidates_40": [],
                        "candidates_41": [], "best_second_gap": [],
                        "candidate_curves": {str(m): [] for m in margin_grid}}
                  for name in models}
    for pos_idx, fen in enumerate(fens):
        bd = B.Board(fen)
        moves = bd.legal_moves()
        if not moves:
            continue
        child_fens, child_feats = [], []
        for m in moves:
            child = bd.copy()
            child.make_move(m)
            if child.is_game_over():
                continue
            child_fens.append(child.fen())
            child_feats.append(extract_features_v2(child))
        if not child_feats:
            continue
        width = max(len(x) for x in child_feats)
        pad = next(iter(models.values())).pad_limit
        feat_arr = np.full((len(child_feats), max(64, width)), pad, dtype=np.int32)
        for i, x in enumerate(child_feats):
            feat_arr[i, :len(x)] = x
        for name, model in models.items():
            logits, _ = model.forward(feat_arr, np.array(child_fens))
            p = _softmax(logits.astype(np.float64))
            e = p[:, 0] + 0.5 * p[:, 1]
            parent_cp = -_cp_from_wdl(e)
            order = np.argsort(-parent_cp)
            best = float(parent_cp[order[0]])
            second = float(parent_cp[order[1]]) if len(order) > 1 else best
            stats = per_model[name]
            stats["positions"] += 1
            stats["root_moves"].append(len(moves))
            stats["candidates_40"].append(int((parent_cp >= best - margin_cp).sum()))
            stats["candidates_41"].append(int((parent_cp >= best - (margin_cp + 1)).sum()))
            stats["best_second_gap"].append(max(0.0, best - second))
            for grid_margin in margin_grid:
                stats["candidate_curves"][str(grid_margin)].append(
                    int((parent_cp >= best - grid_margin).sum()))
    out = {}
    for name, stats in per_model.items():
        out[name] = {
            "positions": stats["positions"],
            "mean_root_moves": float(np.mean(stats["root_moves"])),
            "mean_candidates_within_40cp": float(np.mean(stats["candidates_40"])),
            "mean_candidates_within_41cp": float(np.mean(stats["candidates_41"])),
            "fraction_positions_multiple_candidates_40cp": float(
                np.mean(np.array(stats["candidates_40"]) > 1)),
            "mean_best_second_gap_cp": float(np.mean(stats["best_second_gap"])),
            "median_best_second_gap_cp": float(np.median(stats["best_second_gap"])),
            "mean_candidates_by_margin_cp": {
                k: float(np.mean(v)) for k, v in stats["candidate_curves"].items()},
        }
    return out


def search_diagnostics(models: dict[str, str], fens: list[str],
                       budgets: dict[str, dict], second_model: str | None) -> dict:
    out = {}
    for name, path in models.items():
        N.load_model(path)
        if second_model and os.path.isfile(second_model):
            N.load_model_second(second_model)
        per_budget = {}
        for bname, bcfg in budgets.items():
            depths, nodes, elapsed, nps, scores = [], [], [], [], []
            root_gaps, root_cands = [], []
            best_by_pos = []
            for fen in fens:
                cfg = {"node_limit": int(bcfg.get("node_limit", 0)),
                       "time_limit": float(bcfg.get("time_limit", 0.0))}
                r = N.search_ex(fen, cfg)
                depths.append(r["depth"])
                nodes.append(r["nodes"])
                elapsed.append(r["elapsed"])
                nps.append(r["nps"])
                scores.append(r["score"])
                best_by_pos.append(r["best_move"])
                rs = sorted(r["root_scores"], reverse=True)
                if len(rs) >= 2:
                    root_gaps.append(rs[0] - rs[1])
                    root_cands.append(sum(1 for x in rs if x >= rs[0] - 40))
            per_budget[bname] = {
                "positions": len(fens),
                "mean_depth": float(np.mean(depths)),
                "mean_nodes": float(np.mean(nodes)),
                "mean_elapsed_s": float(np.mean(elapsed)),
                "mean_nps": float(np.mean(nps)),
                "mean_score_cp": float(np.mean(scores)),
                "score_std_cp": float(np.std(scores)),
                "mean_root_best_second_gap_cp": float(np.mean(root_gaps)) if root_gaps else None,
                "mean_root_candidates_within_40cp": float(np.mean(root_cands)) if root_cands else None,
                "best_moves": best_by_pos,
            }
        bkeys = list(per_budget)
        agreement = {}
        for i in range(len(bkeys)):
            for j in range(i + 1, len(bkeys)):
                a, b = per_budget[bkeys[i]]["best_moves"], per_budget[bkeys[j]]["best_moves"]
                agreement[f"{bkeys[i]}_vs_{bkeys[j]}"] = float(np.mean(np.array(a) == np.array(b)))
        for v in per_budget.values():
            v.pop("best_moves")
        out[name] = {"budgets": per_budget, "best_move_agreement": agreement}
    return out


def run(config_path: str) -> dict:
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)
    models = {name: ExportModel(path) for name, path in cfg["models"].items()}
    datasets = {"val": np.load(cfg["val_npz"])}
    for name, path in cfg.get("tests", {}).items():
        datasets[name] = np.load(path)

    calibration = {}
    for mname, model in models.items():
        calibration[mname] = {}
        for dname, z in datasets.items():
            logits, _ = model.forward(z["features"], z["fens"])
            calibration[mname][dname] = wdl_metrics(logits, z["wdl"])

    test_z = datasets.get("gm_v3_test") or datasets[list(datasets)[-1]]
    margin_fens = _sample_fens(test_z["fens"], int(cfg.get("margin", {}).get("sample_positions", 120)),
                               int(cfg.get("seed", 202611)))
    margin = margin_diagnostics(models, margin_fens,
                                float(cfg.get("margin", {}).get("margin_cp", 40)))
    search_fens = _sample_fens(test_z["fens"], int(cfg.get("search", {}).get("sample_positions", 30)),
                               int(cfg.get("seed", 202611)) + 1)
    scfg = cfg.get("search", {})
    search_models = {k: v for k, v in scfg.get("models", {}).items() if os.path.isfile(v)}
    search = search_diagnostics(search_models, search_fens, scfg.get("budgets", {}),
                                cfg.get("second_model"))
    worst_ce_val = min((calibration[m]["val"]["ce"], m) for m in calibration)
    result = {
        "phase": 11,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": os.path.abspath(config_path),
        "seed": int(cfg.get("seed", 202611)),
        "calibration": calibration,
        "margin_diagnostics": {
            "sample_positions": len(margin_fens),
            "margin_cp": float(cfg.get("margin", {}).get("margin_cp", 40)),
            "models": margin,
        },
        "search_diagnostics": {
            "sample_positions": len(search_fens),
            "budgets": scfg.get("budgets", {}),
            "models": search,
        },
        "summary": {
            "lowest_val_ce_model": worst_ce_val[1],
            "lowest_val_ce": worst_ce_val[0],
        },
    }
    out = cfg.get("output", "artifacts/phase11/diagnostics.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(result, fh, indent=1)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase11_diagnostics.yaml")
    args = ap.parse_args()
    result = run(args.config)
    print(json.dumps({
        "output": result["config"],
        "val_ce": {k: round(v["val"]["ce"], 5) for k, v in result["calibration"].items()},
        "margin_candidates": {k: round(v["mean_candidates_within_40cp"], 3)
                              for k, v in result["margin_diagnostics"]["models"].items()},
        "search_budgets": {k: list(v["budgets"]) for k, v in
                           result["search_diagnostics"]["models"].items()},
    }, indent=1))


if __name__ == "__main__":
    main()
