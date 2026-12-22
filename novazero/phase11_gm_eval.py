"""Phase 11 Grandmaster-identity evaluation framework (evaluation only).

Separates objective playing strength from human-GM decision similarity on frozen
GM test splits:
- GM move agreement (top-1/3/5, MRR) and policy cross-entropy, overall and by phase;
- calibration / risk profile (WDL draw probability, expected score, entropy);
- policy-move quality on a frozen sample against a fixed Stockfish reference at a
  fixed search depth (mean/median/p90 centipawn loss, blunder rates).

Stockfish is used only as a fixed evaluation oracle here, never for training.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import yaml

from . import board as B
from .encoding import legal_policy_map
from .phase11_diagnostics import ExportModel, _softmax, wdl_metrics
from .phase_signal import material_points_from_fen


def _phase_label(ply: int, material: int) -> str:
    if ply < 20:
        return "opening"
    if material <= 22:
        return "endgame"
    return "middlegame"


def _bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n: int = 500) -> list[float]:
    if len(values) == 0:
        return [0.0, 0.0]
    means = []
    for _ in range(n):
        idx = rng.integers(0, len(values), size=len(values))
        means.append(float(values[idx].mean()))
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def policy_metrics(pol_logits: np.ndarray, z, seed: int = 202611) -> dict:
    pl = z["pol_len"]
    pi = z["pol_idx"]
    pp = z["pol_prob"]
    ply = z["ply"]
    fens = z["fens"]
    materials = np.array([material_points_from_fen(str(f)) for f in fens], dtype=np.int16)
    n = len(pl)
    rows = []
    for i in range(n):
        L = int(pl[i])
        if L <= 0:
            continue
        idx = pi[i, :L].astype(np.int64)
        target = pp[i, :L].astype(np.float64)
        legal_logits = pol_logits[i, idx].astype(np.float64)
        legal_logits = legal_logits - legal_logits.max()
        logp = legal_logits - np.log(np.exp(legal_logits).sum())
        p = np.exp(logp)
        t_sum = target.sum()
        if t_sum <= 0:
            continue
        target = target / t_sum
        ttop = int(np.argmax(target))
        rank = int((legal_logits > legal_logits[ttop]).sum())
        rows.append({
            "top1": float(rank == 0),
            "top3": float(rank < 3),
            "top5": float(rank < 5),
            "mrr": 1.0 / (rank + 1),
            "ce": float(-(target * logp).sum()),
            "entropy": float(-(p * np.log(np.clip(p, 1e-12, 1.0))).sum()),
            "top1_prob": float(p.max()),
            "target_entropy": float(-(target * np.log(np.clip(target, 1e-12, 1.0))).sum()),
            "phase": _phase_label(int(ply[i]), int(materials[i])),
        })
    overall = {k: float(np.mean([r[k] for r in rows]))
               for k in ("top1", "top3", "top5", "mrr", "ce", "entropy",
                         "top1_prob", "target_entropy")}
    phases = {}
    for ph in ("opening", "middlegame", "endgame"):
        sub = [r for r in rows if r["phase"] == ph]
        if sub:
            phases[ph] = {
                "n": len(sub),
                **{k: float(np.mean([r[k] for r in sub]))
                   for k in ("top1", "top3", "top5", "mrr", "ce")},
            }
    rng = np.random.default_rng(seed)
    top1 = np.array([r["top1"] for r in rows], dtype=np.float64)
    phase_top1 = [v["top1"] for v in phases.values()] or [0.0]
    return {
        "n": len(rows),
        **overall,
        "top1_ci95": _bootstrap_ci(top1, rng),
        "phases": phases,
        "phase_top1_gap": float(max(phase_top1) - min(phase_top1)),
    }


def _sf_score(info: dict, color) -> int:
    return int(info["score"].pov(color).score(mate_score=10000))


def _move_uci_for_action(board: B.Board, action: int) -> str | None:
    move = legal_policy_map(board).get(int(action))
    return B.move_uci(move) if move is not None else None


def regret_metrics(models: dict[str, ExportModel], z, sf_path: str,
                   sample_positions: int = 32, sf_depth: int = 10,
                   seed: int = 202611) -> dict:
    if not sf_path or not os.path.isfile(sf_path):
        return {"available": False, "reason": f"stockfish binary not found: {sf_path}"}
    import chess
    import chess.engine
    rng = np.random.default_rng(seed)
    n = len(z["fens"])
    chosen_idx = (np.arange(n) if n <= sample_positions
                  else np.sort(rng.choice(n, size=sample_positions, replace=False)))
    engine = chess.engine.SimpleEngine.popen_uci(sf_path)
    engine.configure({"Threads": 1, "Hash": 64})
    loss_by_model = {m: [] for m in models}
    loss_by_model["human_top"] = []
    capture = {m: [] for m in models}
    capture["human_top"] = []
    try:
        for i in chosen_idx:
            fen = str(z["fens"][i])
            board_nz = B.Board(fen)
            pmap = legal_policy_map(board_nz)
            chess_board = chess.Board(fen)
            root_info = engine.analyse(chess_board, chess.engine.Limit(depth=sf_depth))
            root_cp = _sf_score(root_info, chess_board.turn)
            L = int(z["pol_len"][i])
            idx = z["pol_idx"][i, :L].astype(np.int64)
            target = z["pol_prob"][i, :L].astype(np.float64)
            if L <= 0 or target.sum() <= 0 or not pmap:
                continue
            human_action = int(idx[int(np.argmax(target))])
            human_uci = _move_uci_for_action(board_nz, human_action)
            actions = {"human_top": human_action}
            for mname, model in models.items():
                _, pol_out = model.forward(z["features"][i:i + 1], z["fens"][i:i + 1])
                if pol_out is None:
                    continue
                legal_scores = [float(pol_out[0, int(a)]) for a in idx]
                actions[mname] = int(idx[int(np.argmax(legal_scores))])
            cached: dict[str, int | None] = {}
            for label, action in actions.items():
                uci = _move_uci_for_action(board_nz, action)
                if uci is None:
                    continue
                if uci not in cached:
                    try:
                        mv = chess_board.parse_uci(uci)
                        if mv not in chess_board.legal_moves:
                            cached[uci] = None
                        else:
                            child = chess_board.copy()
                            child.push(mv)
                            info = engine.analyse(child, chess.engine.Limit(depth=sf_depth))
                            cached[uci] = -_sf_score(info, child.turn)
                    except Exception:
                        cached[uci] = None
                parent_cp = cached[uci]
                if parent_cp is None:
                    continue
                loss_by_model.setdefault(label, []).append(max(0, root_cp - parent_cp))
                capture.setdefault(label, []).append(
                    1.0 if chess_board.is_capture(chess_board.parse_uci(uci)) else 0.0)
    finally:
        engine.quit()
    out = {
        "available": True,
        "oracle": "Stockfish",
        "path": sf_path,
        "fixed_depth": sf_depth,
        "sample_positions_requested": sample_positions,
        "sample_positions_used": len(loss_by_model.get("human_top", [])),
        "models": {},
    }
    for label, losses in loss_by_model.items():
        if not losses:
            continue
        arr = np.array(losses, dtype=np.float64)
        out["models"][label] = {
            "n": int(len(arr)),
            "mean_cp_loss": float(arr.mean()),
            "median_cp_loss": float(np.median(arr)),
            "p90_cp_loss": float(np.percentile(arr, 90)),
            "mistake_rate_gt100cp": float((arr > 100).mean()),
            "mistake_rate_gt200cp": float((arr > 200).mean()),
            "capture_rate_chosen": float(np.mean(capture.get(label, [0.0]))),
        }
    return out


def run(config_path: str, stockfish_override: str | None = None) -> dict:
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)
    models = {name: ExportModel(path) for name, path in cfg["models"].items()}
    datasets = {name: np.load(path) for name, path in cfg["test_sets"].items()}
    sf_path = stockfish_override or cfg.get("stockfish_path")
    result = {
        "phase": 11,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": os.path.abspath(config_path),
        "seed": int(cfg.get("seed", 202611)),
        "datasets": {},
    }
    for dname, z in datasets.items():
        dres = {"n": int(len(z["fens"])), "models": {}}
        for mname, model in models.items():
            wdl_logits, pol_logits = model.forward(z["features"], z["fens"])
            w = wdl_metrics(wdl_logits, z["wdl"])
            p = policy_metrics(pol_logits, z, seed=int(cfg.get("seed", 202611))) if pol_logits is not None else {}
            dres["models"][mname] = {"wdl": w, "policy": p}
        result["datasets"][dname] = dres
    regret_set = cfg.get("regret_test_set", list(datasets)[-1])
    result["regret"] = {
        "test_set": regret_set,
        **regret_metrics(models, datasets[regret_set], sf_path,
                         int(cfg.get("regret_sample_positions", 32)),
                         int(cfg.get("stockfish_depth", 10)),
                         int(cfg.get("seed", 202611))),
    }
    out = cfg.get("output", "artifacts/phase11/gm_eval.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(result, fh, indent=1)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase11_gm_eval.yaml")
    ap.add_argument("--stockfish", default=None)
    args = ap.parse_args()
    r = run(args.config, args.stockfish)
    print(json.dumps({
        "datasets": list(r["datasets"]),
        "regret_available": r["regret"].get("available"),
        "regret_models": list(r["regret"].get("models", {})),
    }, indent=1))


if __name__ == "__main__":
    main()
