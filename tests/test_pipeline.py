import os

import pytest
import torch

from novazero import board as B
from novazero.data import prepare
from novazero.engine import elo_from_score, play_game
from novazero.eval_classical import evaluate
from novazero.model_eval import ModelEvaluator
from novazero.search import MATE, INF, Searcher
from novazero.train import train

PARQUET = "/vercel/sandbox/data/chessfens-00000.parquet"


def plain_alpha_beta(bd, depth, alpha, beta, ply, s):
    if depth == 0:
        return s.qsearch(bd, alpha, beta, ply)
    moves = bd.legal_moves()
    if not moves:
        return (-MATE + ply) if bd.in_check() else 0
    best = -INF
    for m in moves:
        u = bd.make_move(m)
        score = -plain_alpha_beta(bd, depth - 1, -beta, -alpha, ply + 1, s)
        bd.unmake_move(m, u)
        if score > best:
            best = score
        if score > alpha:
            alpha = score
        if alpha >= beta:
            break
    return best


@pytest.mark.parametrize("fen", [
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
    B.PERFT_SUITE["pos3"][0],
])
def test_pvs_matches_plain_alpha_beta(fen):
    for use_tt in (False, True):
        s1 = Searcher(evaluate, use_tt=use_tt, eval_cache=use_tt)
        pvs = s1.negamax(B.Board(fen), 2, -INF, INF, 0)
        s2 = Searcher(evaluate, use_tt=False, eval_cache=False)
        plain = plain_alpha_beta(B.Board(fen), 2, -INF, INF, 0, s2)
        assert pvs == plain


def test_finds_mate_in_one():
    bd = B.Board("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1")
    r = Searcher(evaluate).search(bd, max_depth=2)
    assert B.move_uci(r.best_move) == "e1e8"
    assert r.score == MATE - 1


def test_engine_returns_legal_moves_and_node_limit():
    bd = B.Board()
    s = Searcher(evaluate, node_limit=50)
    r = s.search(bd, max_depth=4)
    assert r.best_move is None or r.best_move in bd.legal_moves()
    r2 = Searcher(evaluate, node_limit=500).search(B.Board(), max_depth=8)
    assert r2.best_move in B.Board().legal_moves()


def test_game_and_elo():
    def choose(bd):
        return bd.legal_moves()[0]
    points, result, moves, reason = play_game(choose, choose, max_plies=10)
    assert points == 0.5
    assert elo_from_score(points, 20)[0] == pytest.approx(0.0)
    elo, se = elo_from_score(0.75, 20)
    assert elo > 0 and se > 0


def test_prepare_and_train_end_to_end(tmp_path):
    cfg = {
        "seed": 3,
        "device": "cpu",
        "data": {"parquet": PARQUET, "row_group": 0, "max_rows": 400,
                 "val_frac": 0.2, "test_frac": 0.2, "out_dir": str(tmp_path / "data")},
        "model": {"H": 16, "H2": 16, "sparse_grad": False},
        "train": {"batch_size": 32, "epochs": 1, "lr": 0.01, "weight_decay": 0.0,
                  "wdl_weight": 1.0, "policy_weight": 1.0, "train_policy": True,
                  "grad_clip": 1.0, "amp": False, "max_steps": 2, "log_every": 1,
                  "checkpoint_every": 1, "out_dir": str(tmp_path / "run")},
    }
    manifest = prepare(cfg)
    assert manifest["leakage_check"]["shared_clusters"] == 0
    assert all(manifest["splits"][s]["rows"] > 0 for s in ("train", "val", "test"))
    summary = train_from_dict(cfg, tmp_path)
    assert summary["steps"] == 2
    with open(os.path.join(cfg["train"]["out_dir"], "metrics.json")) as f:
        import json
        saved = json.load(f)
    assert saved["export_sha256"] == summary["export_sha256"]
    ev = ModelEvaluator(summary["export_path"])
    bd = B.Board()
    cp = ev.cp(bd)
    assert -1100 <= cp <= 1100
    pol = ev.policy(bd)
    assert len(pol) == 20
    assert abs(sum(pol.values()) - 1.0) < 1e-6


def train_from_dict(cfg, tmp_path):
    import yaml
    p = tmp_path / "cfg.yaml"
    with open(p, "w") as f:
        yaml.safe_dump(cfg, f)
    return train(str(p))
