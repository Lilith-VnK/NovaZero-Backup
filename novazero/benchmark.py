"""Phase 2 throughput benchmark and fixed-time match: Python vs native NovaZero.

Usage: python -m novazero.benchmark [--no-match] [--match-time 0.1] [--match-plies 60]
Writes artifacts/benchmark_phase2.json.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from . import board as B
from . import native as N
from .engine import OPENINGS, match
from .model_eval import ModelEvaluator
from .search import Searcher

MODEL = "artifacts/smoke/model_export.npz"
OUT = "artifacts/benchmark_phase2.json"


def _time_it(fn, repeats=1):
    t0 = time.perf_counter()
    out = None
    for _ in range(repeats):
        out = fn()
    return (time.perf_counter() - t0) / repeats, out


def bench_perft():
    py_d = 3
    t_py, n_py = _time_it(lambda: B.perft(B.Board(), py_d), repeats=1)
    na_d = 5
    t_na, n_na = _time_it(lambda: N.perft(B.START_FEN, na_d), repeats=1)
    assert B.perft(B.Board(), 4) == N.perft(B.START_FEN, 4) == 197281
    return {
        "python": {"depth": py_d, "nodes": int(n_py), "sec": t_py, "nodes_per_sec": n_py / t_py},
        "native": {"depth": na_d, "nodes": int(n_na), "sec": t_na, "nodes_per_sec": n_na / t_na},
        "speedup": (n_na / t_na) / (n_py / t_py),
    }


def bench_eval(n_positions=200):
    ev = ModelEvaluator(MODEL)
    N.load_model(MODEL)
    data = np.load("artifacts/data_smoke/test.npz", allow_pickle=True)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(data["fens"]), n_positions, replace=False)
    fens = [str(data["fens"][i]) for i in idx]
    boards = [B.Board(f) for f in fens]
    ev.cp(boards[0])  # warm up
    ev._cache.clear()
    t0 = time.perf_counter()
    for bd in boards:
        ev.cp(bd)
    t_py = time.perf_counter() - t0

    N.eval_fen(fens[0])  # warm up
    t0 = time.perf_counter()
    for f in fens:
        N.eval_fen(f)
    t_na = time.perf_counter() - t0

    t0 = time.perf_counter()
    for f, bd in zip(fens, boards):
        N.eval_fen(f)
        N.policy_logits(f, list(range(20)))
    t_na_pol = time.perf_counter() - t0

    t0 = time.perf_counter()
    for bd in boards:
        ev.policy(bd)
    t_py_pol = time.perf_counter() - t0
    return {
        "n_positions": n_positions,
        "python_cp_plus_policy_us": t_py / n_positions * 1e6,
        "native_cp_us": t_na / n_positions * 1e6,
        "native_cp_plus_20_policy_logits_us": t_na_pol / n_positions * 1e6,
        "python_policy_dict_us": t_py_pol / n_positions * 1e6,
        "speedup_cp": t_py / t_na,
        "note": "Python ModelEvaluator.cp always computes the 1858-way policy head; native eval_fen computes WDL only.",
    }


def bench_search():
    ev = ModelEvaluator(MODEL)
    N.load_model(MODEL)
    data = np.load("artifacts/data_smoke/test.npz", allow_pickle=True)
    rng = np.random.default_rng(1)
    idx = rng.choice(len(data["fens"]), 4, replace=False)
    fens = [str(data["fens"][i]) for i in idx]
    py_nodes = py_time = 0
    na_nodes = na_time = 0
    for f in fens:
        bd = B.Board(f)
        s = Searcher(ev.cp)
        res = s.search(bd, max_depth=3)
        py_nodes += res.nodes
        py_time += res.elapsed
        info = N.search_fen(f, max_depth=3)
        na_nodes += info["nodes"]
        na_time += info["elapsed"]
    info5 = N.search_fen(fens[0], max_depth=6)
    return {
        "positions": 4,
        "depth": 3,
        "python_nodes": py_nodes,
        "python_sec": py_time,
        "python_nodes_per_sec": py_nodes / py_time if py_time > 0 else 0.0,
        "native_nodes": na_nodes,
        "native_sec": na_time,
        "native_nodes_per_sec": na_nodes / na_time if na_time > 0 else 0.0,
        "speedup": (na_nodes / na_time) / (py_nodes / py_time) if py_time > 0 else 0.0,
        "native_depth6_example": info5,
    }


def fixed_time_match(per_move: float = 0.1, max_plies: int = 60):
    ev = ModelEvaluator(MODEL)
    N.load_model(MODEL)

    def py_engine():
        def choose(bd):
            s = Searcher(ev.cp)
            res = s.search(bd, max_depth=64, time_limit=per_move)
            return res.best_move
        return choose

    def na_engine():
        eng = N.NativeSearchEngine(depth=64, time_limit=per_move, tt_bits=16)
        return eng

    res = match(na_engine, py_engine, positions=OPENINGS, max_plies=max_plies)
    res["time_per_move_sec"] = per_move
    res["max_plies"] = max_plies
    res["native"] = "native C++ PVS + incremental NNUE"
    res["python"] = "Phase 1 Python PVS + numpy NNUE"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-match", action="store_true")
    ap.add_argument("--match-time", type=float, default=0.1)
    ap.add_argument("--match-plies", type=int, default=60)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    report = {
        "perft": bench_perft(),
        "eval_latency": bench_eval(),
        "search": bench_search(),
    }
    if os.path.exists("artifacts/selfplay_smoke/selfplay.json"):
        with open("artifacts/selfplay_smoke/selfplay.json") as f:
            sp = json.load(f)
        report["selfplay"] = {k: sp[k] for k in
                              ("samples", "games", "results", "mean_plies", "elapsed_sec",
                               "samples_per_sec")}
        report["selfplay"]["sims"] = sp["config"].get("sims")
    if not args.no_match:
        report["fixed_time_match"] = fixed_time_match(args.match_time, args.match_plies)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    printable = {k: v for k, v in report.items() if k != "fixed_time_match"}
    if "fixed_time_match" in report:
        m = report["fixed_time_match"]
        printable["fixed_time_match"] = {k: m[k] for k in
                                         ("games", "a_wins", "b_wins", "draws", "score_a",
                                          "elo_a_vs_b", "elo_stderr", "time_per_move_sec")}
    print(json.dumps(printable, indent=1))


if __name__ == "__main__":
    main()
