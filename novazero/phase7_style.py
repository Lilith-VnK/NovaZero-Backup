"""Phase 7 human GM style evaluation: dimensions and soundness, separate from strength.

Evaluates each StyleNet on the game/player-disjoint GM-vs-GM v3 test split, sliced by
rule-based position type, curriculum purpose bits, and eval/material-derived situations
(defensive pressure, winning pressure, dynamic compensation, endgame). A stratified
soundness sample compares the style top-1 move and the played GM move against a depth-4
Phase 5 release search: blunder/inaccuracy rate is reported separately so style metrics
are never read as playing strength and blunders are not rewarded.

Usage: python3 -m novazero.phase7_style --config configs/phase7_style.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import chess
import numpy as np
import torch
import yaml

from . import board as B
from . import native
from .encoding import legal_policy_map, move_to_policy_index
from .features import extract_features
from .gm_broadcast_data import PURPOSE_BITS
from .style import StyleNet, _build_legal_batch, _masked_policy_logprob

ROOT = Path(__file__).resolve().parents[1]
TYPE_NAMES = {0: "opening", 1: "middlegame_quiet", 2: "middlegame_tactical", 3: "endgame_quiet", 4: "endgame_tactical"}
PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def _load_style(path: Path) -> StyleNet:
    sd = np.load(path)
    model = StyleNet.build(H=sd["emb"].shape[1], H2=sd["b0"].shape[0])
    state = model.state_dict()
    state["emb.weight"].copy_(torch.from_numpy(sd["emb"].astype(np.float32)))
    state["b0"].copy_(torch.from_numpy(sd["b0"].astype(np.float32)))
    state["fc1.weight"].copy_(torch.from_numpy(sd["w1"].T.astype(np.float32)))
    state["fc1.bias"].copy_(torch.from_numpy(sd["b1"].astype(np.float32)))
    state["type_head.weight"].copy_(torch.from_numpy(sd["w_type"].T.astype(np.float32)))
    state["type_head.bias"].copy_(torch.from_numpy(sd["b_type"].astype(np.float32)))
    state["pol.weight"].copy_(torch.from_numpy(sd["w_pol"].T.astype(np.float32)))
    state["pol.bias"].copy_(torch.from_numpy(sd["b_pol"].astype(np.float32)))
    model.load_state_dict(state)
    model.eval()
    return model


def _aligned_test_rows(gm_test_npz: str, style_dataset: str) -> dict:
    """Replicates phase6_style_data.build row filter to align style rows with GM-v3 test rows."""
    z = np.load(gm_test_npz)
    style = np.load(style_dataset)
    sel = np.where(style["split_id"] == 2)[0]
    cache = Path(str(style_dataset) + ".test_alignment.npz")
    if cache.exists():
        keep = np.load(cache)["gm_idx"].tolist()
    else:
        keep = []
        for i in range(len(z["fens"])):
            fen = z["fens"][i]
            bd = B.Board(fen.decode() if isinstance(fen, (bytes, np.bytes_)) else str(fen))
            if len(extract_features(bd)) >= 32:
                continue
            idx = sorted(legal_policy_map(bd))
            target = int(z["pol_idx"][i, int(np.argmax(z["pol_prob"][i]))])
            if target not in idx:
                continue
            keep.append(i)
        np.savez(cache, gm_idx=np.asarray(keep, dtype=np.int64))
    if len(keep) != len(sel):
        raise RuntimeError(f"style/GM alignment mismatch: {len(keep)} vs {len(sel)}")
    return {"gm": z, "style": style, "rows": sel, "gm_idx": np.asarray(keep, dtype=np.int64)}


def _material_diff_for_stm(board: chess.Board) -> int:
    white = sum(PIECE_VALUES[p.piece_type] for p in board.piece_map().values() if p.color)
    black = sum(PIECE_VALUES[p.piece_type] for p in board.piece_map().values() if not p.color)
    return white - black if board.turn else black - white


def _style_outputs(model, style, rows, batch=1024) -> dict:
    n = len(rows)
    ce = np.zeros(n, dtype=np.float64)
    top1 = np.zeros(n, dtype=bool)
    top3 = np.zeros(n, dtype=bool)
    top5 = np.zeros(n, dtype=bool)
    type_ok = np.zeros(n, dtype=bool)
    top1_policy = np.zeros(n, dtype=np.int64)
    type_pred = np.zeros(n, dtype=np.int64)
    with torch.no_grad():
        for i in range(0, n, batch):
            s = rows[i:i + batch]
            ft = torch.from_numpy(style["feats"][s].astype(np.int64))
            lt = torch.from_numpy(style["move_idx"][s].astype(np.int64))
            typ = torch.from_numpy(style["type_label"][s].astype(np.int64))
            tlogits, plogits = model.forward_features(ft)
            type_pred[i:i + batch] = tlogits.argmax(-1).numpy()
            type_ok[i:i + batch] = (tlogits.argmax(-1) == typ).numpy()
            lbuf, llen = _build_legal_batch(style["legal_offsets"], style["legal_idx"], s)
            lbuf_t = torch.from_numpy(lbuf)
            llen_t = torch.from_numpy(llen)
            tgt_lp, valid = _masked_policy_logprob(plogits, lbuf_t, llen_t, lt)
            ce[i:i + batch] = (-tgt_lp).numpy()
            safe = torch.where(valid, lbuf_t, torch.zeros_like(lbuf_t))
            masked = torch.full_like(plogits, -1e9)
            ar = torch.arange(plogits.shape[0]).unsqueeze(1)
            masked[ar, safe] = plogits[ar, safe]
            tgt = plogits.gather(1, lt.unsqueeze(1))
            rank = (masked > tgt).sum(1).numpy()
            top1[i:i + batch] = rank == 0
            top3[i:i + batch] = rank < 3
            top5[i:i + batch] = rank < 5
            best_col = masked.argmax(1)
            top1_policy[i:i + batch] = best_col.numpy()
    return {"ce": ce, "top1": top1, "top3": top3, "top5": top5, "type_ok": type_ok,
            "top1_policy": top1_policy, "type_pred": type_pred}


def _metrics(out: dict, mask: np.ndarray) -> dict:
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    return {"n": n, "policy_ce": float(out["ce"][mask].mean()), "policy_top1": float(out["top1"][mask].mean()),
            "policy_top3": float(out["top3"][mask].mean()), "policy_top5": float(out["top5"][mask].mean()),
            "type_accuracy": float(out["type_ok"][mask].mean())}


def _search_best_policy(fen: str, depth: int) -> tuple[int, int]:
    info = native.search_ex(fen, {"max_depth": depth, "node_limit": 0})
    board = chess.Board(fen)
    move = board.parse_uci(B.move_uci(int(info["best_move"])))
    return int(move_to_policy_index(board, move)), int(info["score"])


def _move_quality_loss(fen: str, policy_index: int, best_policy: int, best_score: int, depth: int) -> dict:
    if policy_index == best_policy:
        return {"loss_cp": 0, "same_as_best": True}
    board = chess.Board(fen)
    pmap = legal_policy_map(board)
    if policy_index not in pmap:
        return {"loss_cp": None, "same_as_best": False, "illegal": True}
    m = pmap[policy_index]
    board.push(m)
    info = native.search_ex(board.fen(), {"max_depth": depth, "node_limit": 0})
    loss = int(best_score) + int(info["score"])  # mover perspective: -(-score) = +score
    return {"loss_cp": max(0, loss), "same_as_best": False}


def evaluate(config: dict) -> dict:
    t0 = time.time()
    al = _aligned_test_rows(str(ROOT / config["gm_v3_test"]), str(ROOT / config["style_dataset"]))
    z, style, sel, gm_idx = al["gm"], al["style"], al["rows"], al["gm_idx"]
    fens = [f.decode() if isinstance(f, (bytes, np.bytes_)) else str(f) for f in z["fens"][gm_idx]]
    purpose = z["purpose_mask"][gm_idx]
    type_label = style["type_label"][sel]
    native.load_model(ROOT / config["reference_export"])
    eval_cp = np.zeros(len(fens), dtype=np.float64)
    mat_diff = np.zeros(len(fens), dtype=np.int64)
    for i, fen in enumerate(fens):
        _, cp = native.eval_fen(fen)
        eval_cp[i] = cp
        mat_diff[i] = _material_diff_for_stm(chess.Board(fen))
    slices = {}
    for name, bit in PURPOSE_BITS.items():
        slices[f"purpose_{name}"] = (purpose & bit) != 0
    for label, name in TYPE_NAMES.items():
        slices[f"type_{name}"] = type_label == label
    slices["eval_defensive_pressure"] = eval_cp <= -100
    slices["eval_winning_pressure"] = eval_cp >= 100
    slices["dynamic_compensation"] = (mat_diff <= -1) & (eval_cp >= 50)
    slices["eval_balanced"] = np.abs(eval_cp) <= 25

    sample_n = int(config.get("soundness_per_type", 30))
    rng = np.random.default_rng(7)
    sample_rows = []
    for label in range(5):
        idx = np.where(type_label == label)[0]
        if len(idx):
            take = rng.choice(idx, size=min(sample_n, len(idx)), replace=False)
            sample_rows.extend(sorted(int(x) for x in take))
    sample_rows = np.asarray(sample_rows, dtype=np.int64)

    report = {"test_positions": int(len(sel)), "slices": {k: int(v.sum()) for k, v in slices.items()},
              "soundness_sample_n": int(len(sample_rows)),
              "soundness_method": f"depth-4 Phase 5 release search for best move; depth-3 search on child for candidate move; loss_cp = best_score - candidate_score (mover perspective); blunder >= 200cp, inaccuracy >= 50cp",
              "models": {}}
    sound_cache = {}
    for i in sample_rows:
        fen = fens[int(i)]
        bp, bs = _search_best_policy(fen, int(config.get("soundness_depth", 4)))
        sound_cache[int(i)] = (fen, bp, bs)
    played_policy = style["move_idx"][sel]
    reported_models = []
    for entry in config["models"]:
        name = entry["name"]
        path = ROOT / entry["path"]
        if not path.exists():
            report["models"][name] = {"missing": entry["path"]}
            continue
        reported_models.append((name, entry, path))
        model = _load_style(path)
        out = _style_outputs(model, style, sel)
        item = {"path": entry["path"], "overall": _metrics(out, np.ones(len(sel), dtype=bool)),
                "slices": {k: _metrics(out, mask) for k, mask in slices.items()}}
        # Soundness: style top-1 move and played GM move against reference search.
        def soundness(policies):
            losses, same, illegal = [], 0, 0
            for i in sample_rows:
                fen, bp, bs = sound_cache[int(i)]
                q = _move_quality_loss(fen, int(policies[int(i)]), bp, bs, int(config.get("soundness_child_depth", 3)))
                if q.get("illegal"):
                    illegal += 1
                    continue
                losses.append(q["loss_cp"])
                same += int(q["same_as_best"])
            arr = np.asarray(losses, dtype=np.float64)
            return {"n": int(len(arr)), "illegal": illegal, "same_as_best": same / max(1, len(arr)),
                    "blunder_rate_200cp": float((arr >= 200).mean()) if len(arr) else None,
                    "inaccuracy_rate_50cp": float((arr >= 50).mean()) if len(arr) else None,
                    "mean_loss_cp": float(arr.mean()) if len(arr) else None,
                    "median_loss_cp": float(np.median(arr)) if len(arr) else None}
        item["soundness_style_top1"] = soundness(out["top1_policy"])
        item["soundness_played_gm_move"] = soundness(played_policy)
        # Accuracy conditional on a correct GM top-1 prediction (are correct style hits sound?).
        pred = out["top1_policy"]
        hit_mask = np.isin(sample_rows, np.where(out["top1"])[0])
        item["top1_model_accuracy_on_soundness_sample"] = float(out["top1"][sample_rows].mean())
        report["models"][name] = item
        print(f"[{name}] top1={item['overall']['policy_top1']:.3f} ce={item['overall']['policy_ce']:.3f} "
              f"type={item['overall']['type_accuracy']:.3f} "
              f"blunder(style)={item['soundness_style_top1']['blunder_rate_200cp']:.3f} "
              f"blunder(GM played)={item['soundness_played_gm_move']['blunder_rate_200cp']:.3f}", flush=True)

    # Reference: policy head of the Phase 5 release on the same positions (strength model, not a style model).
    report["elapsed_sec"] = round(time.time() - t0, 2)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    rep = evaluate(cfg)
    out = ROOT / cfg.get("output", "artifacts/phase7/style_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1) + "\n")
    print(f"wrote {out.relative_to(ROOT)} elapsed={rep['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
