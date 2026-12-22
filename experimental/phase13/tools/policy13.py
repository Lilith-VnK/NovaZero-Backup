"""Phase 13 completion policy-head experiment.

Trains a legal-move policy head on the human-move dataset using game-level splits,
audits leakage against the expanded NNUE training pool, evaluates move-prediction
metrics and measures objective move quality against a Stockfish oracle.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from novazero.style import StyleNet, _build_legal_batch, _masked_policy_logprob, TYPE_NAMES
from novazero.human_data import policy_index_chess
from experimental.phase13.tools.analysis13 import (
    Oracles, Cand, summarize_losses, paired_bootstrap, sha256_file, ENGINE,
)


def load_data(path: Path):
    z = np.load(path, allow_pickle=True)
    fens = [x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x) for x in z["fens"]]
    return {
        "feats": z["feats"].astype(np.int64),
        "fens": fens,
        "move_idx": z["move_idx"].astype(np.int64),
        "legal_offsets": z["legal_offsets"].astype(np.int64),
        "legal_idx": z["legal_idx"].astype(np.int64),
        "type_label": z["type_label"].astype(np.int64),
        "game_id": z["game_id"].astype(np.int64),
        "ply": z["ply"].astype(np.int64),
        "split_id": z["split_id"].astype(np.int64),
    }


def game_split(game_id, seed):
    games = np.unique(game_id)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(games))
    n = len(games)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    split_of = {}
    for pos, gi in enumerate(perm):
        g = int(games[gi])
        if pos < n_train:
            split_of[g] = "train"
        elif pos < n_train + n_val:
            split_of[g] = "val"
        else:
            split_of[g] = "test"
    return np.array([split_of[int(g)] for g in game_id])


def metrics_on(model, data, idx, batch=512, max_n=None):
    import torch
    import torch.nn.functional as F
    if max_n is not None and len(idx) > max_n:
        idx = idx[:max_n]
    model.eval()
    feats = data["feats"]
    move_idx = data["move_idx"]
    legal_offsets = data["legal_offsets"]
    legal_idx = data["legal_idx"]
    type_label = data["type_label"]
    pol_ce = 0.0
    top1 = top3 = top5 = 0
    ndcg5 = 0.0
    total = 0
    legal_counts = []
    with torch.no_grad():
        for i in range(0, len(idx), batch):
            sel = idx[i:i + batch]
            ft = torch.from_numpy(feats[sel])
            lt = torch.from_numpy(move_idx[sel])
            typ = torch.from_numpy(type_label[sel])
            tlogits, plogits = model.forward_features(ft)
            lbuf, llen = _build_legal_batch(legal_offsets, legal_idx, sel)
            lbuf_t = torch.from_numpy(lbuf)
            llen_t = torch.from_numpy(llen)
            tgt_lp, valid = _masked_policy_logprob(plogits, lbuf_t, llen_t, lt)
            pol_ce += float(-tgt_lp.sum())
            Bn = plogits.shape[0]
            masked = torch.full_like(plogits, -1e9)
            ar = torch.arange(Bn).unsqueeze(1)
            safe = torch.where(valid, lbuf_t, torch.zeros_like(lbuf_t))
            masked[ar, safe] = plogits[ar, safe]
            tgt_logit = plogits.gather(1, lt.unsqueeze(1))
            rank = (masked > tgt_logit).sum(1)
            top1 += int((rank == 0).sum())
            top3 += int((rank < 3).sum())
            top5 += int((rank < 5).sum())
            ndcg5 += float(torch.where(rank < 5, 1.0 / torch.log2(rank.float() + 2.0),
                                       torch.zeros_like(rank.float())).sum())
            total += len(sel)
            legal_counts.extend(np.asarray(llen).tolist())
    model.train()
    uniform_ce = float(np.mean(np.log(np.maximum(np.array(legal_counts), 1))))
    return {
        "n": int(total),
        "policy_ce": round(pol_ce / max(total, 1), 4),
        "uniform_ce_baseline": round(uniform_ce, 4),
        "policy_top1": round(top1 / max(total, 1), 4),
        "policy_top3": round(top3 / max(total, 1), 4),
        "policy_top5": round(top5 / max(total, 1), 4),
        "policy_ndcg_at_5": round(ndcg5 / max(total, 1), 4),
    }


def breakdown(model, data, idx, batch=512):
    import torch
    out = {}
    labels = data["type_label"]
    for lbl, name in enumerate(TYPE_NAMES):
        sub = idx[labels[idx] == lbl]
        if len(sub) >= 30:
            out[name] = metrics_on(model, data, sub, batch=batch)
    # difficulty proxy by legal move count and ply
    legal_counts = np.diff(data["legal_offsets"])[idx]
    for name, mask in (
        ("difficulty_few_moves_le_10", legal_counts <= 10),
        ("difficulty_medium_11_25", (legal_counts > 10) & (legal_counts <= 25)),
        ("difficulty_many_gt_25", legal_counts > 25),
        ("ply_0_19", data["ply"][idx] < 20),
        ("ply_20_49", (data["ply"][idx] >= 20) & (data["ply"][idx] < 50)),
        ("ply_50_plus", data["ply"][idx] >= 50),
    ):
        sub = idx[mask]
        if len(sub) >= 30:
            out[name] = metrics_on(model, data, sub, batch=batch)
    return out


def main(argv=None) -> int:
    import yaml
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(REPO / args.config))
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    torch.set_num_threads(int(cfg.get("torch_threads", 8)))
    out_dir = REPO / cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = REPO / cfg["human_dataset"]
    data = load_data(data_path)
    feats, move_idx, legal_offsets, legal_idx, type_label = (
        data["feats"], data["move_idx"], data["legal_offsets"], data["legal_idx"], data["type_label"])
    gsplit = game_split(data["game_id"], cfg["seed"])
    idx_by = {s: np.where(gsplit == s)[0] for s in ("train", "val", "test")}
    # leakage audits
    z = np.load(REPO / cfg["expanded_train"], allow_pickle=True)
    exp_fens = set(x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x) for x in z["fens"])
    in_exp = np.array([f in exp_fens for f in data["fens"]])
    old_split = data["split_id"]
    games_per_old = {}
    for g, s in zip(data["game_id"], old_split):
        games_per_old.setdefault(int(g), set()).add(int(s))
    shared_games = sum(1 for v in games_per_old.values() if len(v) > 1)
    leakage = {
        "human_positions": len(data["fens"]),
        "human_games": int(len(games_per_old)),
        "human_fens_in_expanded_train_pool": int(in_exp.sum()),
        "human_fens_in_expanded_train_pool_rate": round(float(in_exp.mean()), 4),
        "old_split_ids": {str(int(s)): int((old_split == s).sum()) for s in np.unique(old_split)},
        "old_games_spanning_multiple_split_ids": int(shared_games),
        "old_games_total": int(len(games_per_old)),
        "game_level_split_rows": {k: int(len(v)) for k, v in idx_by.items()},
        "game_level_split_games": {k: int(len(set(data["game_id"][v]))) for k, v in idx_by.items()},
        "test_rows_unseen_in_expanded_train": int((~in_exp[idx_by["test"]]).sum()),
        "test_rows_seen_in_expanded_train": int(in_exp[idx_by["test"]].sum()),
        "val_rows_unseen_in_expanded_train": int((~in_exp[idx_by["val"]]).sum()),
        "train_rows_unseen_in_expanded_train": int((~in_exp[idx_by["train"]]).sum()),
    }
    train_idx, val_idx, test_idx = idx_by["train"], idx_by["val"], idx_by["test"]
    test_unseen_idx = test_idx[~in_exp[test_idx]]
    model = StyleNet.build(int(cfg["H"]), int(cfg["H2"]), float(cfg.get("dropout", 0.0)))
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    batch = int(cfg["batch_size"])
    log = []
    t0 = time.time()
    for ep in range(1, int(cfg["epochs"]) + 1):
        perm = rng.permutation(train_idx)
        run, nb = 0.0, 0
        model.train()
        for i in range(0, len(perm), batch):
            sel = perm[i:i + batch]
            if len(sel) < 2:
                continue
            ft = torch.from_numpy(feats[sel])
            lt = torch.from_numpy(move_idx[sel])
            lbuf, llen = _build_legal_batch(legal_offsets, legal_idx, sel)
            _, plogits = model.forward_features(ft)
            tgt_lp, _ = _masked_policy_logprob(plogits, torch.from_numpy(lbuf), torch.from_numpy(llen), lt)
            loss = -tgt_lp.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            run += float(loss.item())
            nb += 1
        vm = metrics_on(model, data, val_idx, batch=batch)
        log.append({"epoch": ep, "train_loss": round(run / max(nb, 1), 4), "val": vm})
        print(f"epoch {ep} loss {run / max(nb, 1):.4f} val_ce {vm['policy_ce']:.4f} "
              f"val_top1 {vm['policy_top1']:.4f} top5 {vm['policy_top5']:.4f}", flush=True)
    res = {
        "protocol": "phase13_completion_policy_v1",
        "config": cfg,
        "leakage_audit": leakage,
        "metrics": {
            "val": metrics_on(model, data, val_idx, batch=batch),
            "test_game_level": metrics_on(model, data, test_idx, batch=batch),
            "test_unseen_expanded_train": metrics_on(model, data, test_unseen_idx, batch=batch),
            "val_breakdown": breakdown(model, data, val_idx, batch=batch),
            "test_unseen_breakdown": breakdown(model, data, test_unseen_idx, batch=batch),
        },
        "epochs": log,
        "elapsed_s": round(time.time() - t0, 1),
        "time_control_note": "human_dataset.npz contains no time-control field; time-control breakdown is unavailable.",
    }
    torch.save(model.state_dict(), out_dir / "policy_net.pt")
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    np.savez(out_dir / "policy_net.npz", emb=sd["emb.weight"], b0=sd["b0"],
             w1=sd["fc1.weight"].T.copy(), b1=sd["fc1.bias"],
             w_type=sd["type_head.weight"].T.copy(), b_type=sd["type_head.bias"],
             w_pol=sd["pol.weight"].T.copy(), b_pol=sd["pol.bias"])
    # objective move-quality sample on test unseen positions
    sample_n = int(cfg.get("quality_sample", 200))
    if len(test_unseen_idx) > sample_n:
        sample_idx = np.sort(np.random.default_rng(cfg["seed"] + 1).choice(test_unseen_idx, size=sample_n, replace=False))
    else:
        sample_idx = test_unseen_idx
    oracles = Oracles(str(REPO / cfg["sf"]["path"]), cfg["sf"]["depth"], cfg["sf"]["threads"], cfg["sf"]["hash_mb"])
    cand = Cand(str(REPO / cfg["candidate_model"]))
    rows = []
    try:
        for j in sample_idx:
            fen = data["fens"][j]
            board = chess.Board(fen)
            root_cp, root_mate, _ = oracles.root(board)
            legal_map = {policy_index_chess(board, m): m for m in board.legal_moves}
            ft = torch.from_numpy(feats[j:j + 1])
            with torch.no_grad():
                _, plogits = model.forward_features(ft)
            # legal logits sorted
            lidx = [i for i in legal_map if i < plogits.shape[1]]
            if not lidx:
                continue
            scores = plogits[0, torch.tensor(lidx)].numpy()
            order = np.argsort(-scores)
            pol_mv = legal_map[lidx[int(order[0])]]
            human_mv = legal_map.get(int(move_idx[j]))
            eng_uci, info = cand.analyse(fen, f"go nodes {cfg['quality_nodes']}")
            eng_mv = chess.Move.from_uci(eng_uci) if eng_uci not in (None, "none") else None

            def loss_of(mv):
                if mv is None or mv not in board.legal_moves:
                    return 10000.0
                b2 = board.copy()
                b2.push(mv)
                info2 = oracles.engine.analyse(b2, chess.engine.Limit(depth=cfg["sf"]["depth"]))
                cp = int(info2["score"].pov(b2.turn).score(mate_score=10000))
                return float(max(0, root_cp - (-cp)))

            rows.append({
                "fen": fen, "index": int(j), "root_cp": root_cp, "root_is_mate": root_mate,
                "human_move": human_mv.uci() if human_mv else None,
                "policy_top1_move": pol_mv.uci(),
                "engine_move": eng_uci,
                "policy_top1_loss": loss_of(pol_mv),
                "human_move_loss": loss_of(human_mv),
                "engine_move_loss": loss_of(eng_mv),
                "policy_top1_agrees_human": bool(human_mv is not None and pol_mv == human_mv),
            })
    finally:
        cand.close()
        oracles.close()
    res["objective_move_quality"] = {
        "n": len(rows),
        "oracle": {"path": cfg["sf"]["path"], "sha256": sha256_file(str(REPO / cfg["sf"]["path"])),
                   "depth": cfg["sf"]["depth"], "threads": cfg["sf"]["threads"], "hash_mb": cfg["sf"]["hash_mb"]},
        "engine_search": f"go nodes {cfg['quality_nodes']}",
        "policy_top1": summarize_losses([r["policy_top1_loss"] for r in rows]),
        "human_move": summarize_losses([r["human_move_loss"] for r in rows]),
        "eval_only_engine_move": summarize_losses([r["engine_move_loss"] for r in rows]),
        "paired_policy_top1_vs_engine": paired_bootstrap(
            [r["policy_top1_loss"] for r in rows], [r["engine_move_loss"] for r in rows], cfg["seed"]),
        "paired_human_vs_engine": paired_bootstrap(
            [r["human_move_loss"] for r in rows], [r["engine_move_loss"] for r in rows], cfg["seed"]),
        "policy_top1_agrees_human_rate": round(float(np.mean([r["policy_top1_agrees_human"] for r in rows])), 4),
        "rows": rows,
    }
    (out_dir / "policy_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("epochs", "config")}, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
