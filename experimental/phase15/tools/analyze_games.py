"""NovaZero Phase 15: diagnostic game analysis of the Phase 14 vs Phase 13 duel.

Uses Stockfish 19 at fixed depth as a *diagnostic* reference (not human ground truth)
to estimate centipawn loss, blunder/mistake rates, missed wins and phase splits for
Phase 14 (candidate) and Phase 13 stable across the three duel time controls.

Usage:
  python3 -m experimental.phase15.tools.analyze_games [--games-per-tc 15] [--depth 10] [--workers 2]
"""
from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import subprocess
import time
from pathlib import Path

import chess
import chess.pgn
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/phase15/diagnosis"
SF = ROOT / "tools/stockfish/stockfish/stockfish-linux-x86-64-universal"
DUEL = ROOT / "artifacts/phase14/h2h_phase13_stable_duel"
CAND = "phase14_exp_hyb_h128_sf12"


def open_sf():
    p = subprocess.Popen([str(SF)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True)
    p.stdin.write("uci\nsetoption name Threads value 1\nsetoption name Hash value 64\nisready\n")
    p.stdin.flush()
    while True:
        line = p.stdout.readline()
        if not line or "readyok" in line:
            break
    return p


def sf_score(p, fen: str, depth: int):
    p.stdin.write(f"position fen {fen}\ngo depth {depth}\n")
    p.stdin.flush()
    sc = None
    while True:
        line = p.stdout.readline()
        if line.startswith("info") and " score " in line and f" depth {depth} " in line:
            toks = line.split()
            for i, t in enumerate(toks):
                if t == "score":
                    sc = (toks[i + 1], int(toks[i + 2]))
        if line.startswith("bestmove"):
            break
    return sc


def phase_of(board: chess.Board, ply: int) -> str:
    if ply < 20:
        return "opening"
    vals = {chess.QUEEN: 9, chess.ROOK: 5, chess.BISHOP: 3, chess.KNIGHT: 3}
    mat = 0
    for pt, v in vals.items():
        mat += v * len(board.pieces(pt, chess.WHITE)) + v * len(board.pieces(pt, chess.BLACK))
    queens = len(board.pieces(chess.QUEEN, chess.WHITE)) + len(board.pieces(chess.QUEEN, chess.BLACK))
    if mat <= 12 or (queens == 0 and mat <= 18):
        return "endgame"
    return "middlegame"


def analyze_game(game_str: str, depth: int):
    game = chess.pgn.read_game(io.StringIO(game_str))
    if game is None:
        return None
    hdr = game.headers
    white_is_cand = hdr.get("White") == CAND
    board = game.board()
    moves = list(game.mainline_moves())
    if not moves:
        return None
    sfs = open_sf()
    try:
        scores = []
        boards = []
        b = board.copy()
        for m in moves:
            boards.append(b.copy())
            sc = sf_score(sfs, b.fen(), depth)
            scores.append(sc)
            b.push(m)
        recs = []
        for i, m in enumerate(moves):
            if i + 1 >= len(scores):
                break
            s0, s1 = scores[i], scores[i + 1]
            if s0 is None or s1 is None or s0[0] != "cp" or s1[0] != "cp":
                continue
            e0, e1 = s0[1], s1[1]
            if abs(e0) > 1500 or abs(e1) > 1500:
                continue
            played = -e1  # score for the mover after the played move
            cpl = max(0, min(1000, e0 - played))
            mover_is_cand = (white_is_cand == (i % 2 == 0))
            # missed win: mover had a winning eval but dropped the advantage
            missed_win = e0 >= 300 and played <= 50
            phase = phase_of(boards[i], i)
            recs.append({"ply": i, "mover": "cand" if mover_is_cand else "opp",
                         "cpl": cpl, "e0": e0, "played": played, "phase": phase,
                         "missed_win": bool(missed_win), "blunder": bool(cpl >= 200),
                         "mistake": bool(100 <= cpl < 200)})
        return {"white": hdr.get("White"), "result": hdr.get("Result"),
                "tc": hdr.get("TimeControl"), "termination": hdr.get("Termination"),
                "plies": len(moves), "recs": recs}
    finally:
        sfs.stdin.write("quit\n")
        sfs.stdin.flush()
        try:
            sfs.wait(timeout=2)
        except Exception:
            sfs.kill()


def _worker(args):
    g, depth = args
    return analyze_game(g, depth)


def summarize(recs):
    cpl = np.array([r["cpl"] for r in recs], dtype=np.float64)
    if len(cpl) == 0:
        return {"n_moves": 0}
    return {
        "n_moves": int(len(cpl)),
        "mean_cpl": round(float(cpl.mean()), 1),
        "median_cpl": round(float(np.median(cpl)), 1),
        "p90_cpl": round(float(np.quantile(cpl, 0.9)), 1),
        "blunder_pct_200": round(float((cpl >= 200).mean() * 100), 2),
        "mistake_pct_100_200": round(float(((cpl >= 100) & (cpl < 200)).mean() * 100), 2),
        "missed_win_pct": round(float(np.mean([r["missed_win"] for r in recs]) * 100), 2),
        "missed_wins": int(sum(r["missed_win"] for r in recs)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games-per-tc", type=int, default=15)
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-plies", type=int, default=120)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = []
    meta = {}
    for tc in ("tc_10_0", "tc_3_0", "tc_1_0"):
        pgn = (DUEL / tc / "games.pgn").read_text()
        games = [str(g) for g in chess.pgn.read_headers(io.StringIO(pgn))] if False else None
        # split raw pgn per game robustly
        chunks = []
        cur = []
        for line in pgn.splitlines():
            if line.startswith("[Event ") and cur:
                chunks.append("\n".join(cur))
                cur = [line]
            else:
                cur.append(line)
        if cur:
            chunks.append("\n".join(cur))
        chunks = [c for c in chunks if c.strip()]
        idx = np.linspace(0, len(chunks) - 1, args.games_per_tc).astype(int)
        for i in idx:
            g = chunks[i]
            # truncate very long games for runtime
            jobs.append((g, args.depth))
            meta[len(jobs) - 1] = tc
    with mp.Pool(args.workers) as pool:
        results = pool.map(_worker, jobs)
    out = {}
    for tc in ("tc_10_0", "tc_3_0", "tc_1_0"):
        games = [r for j, r in enumerate(results) if r and meta[j] == tc]
        recs = [x for g in games for x in g["recs"]]
        for who, key in (("cand", "candidate"), ("opp", "opponent")):
            sub = [r for r in recs if r["mover"] == who]
            out.setdefault(tc, {})[key] = summarize(sub)
            out[tc][key]["by_phase"] = {
                ph: summarize([r for r in sub if r["phase"] == ph]) for ph in ("opening", "middlegame", "endgame")}
            out[tc][key]["by_phase"]["endgame"]["share_pct"] = round(
                100 * np.mean([r["phase"] == "endgame" for r in sub]) if sub else 0, 1)
        cpl_c = [r["cpl"] for r in recs if r["mover"] == "cand"]
        cpl_o = [r["cpl"] for r in recs if r["mover"] == "opp"]
        out[tc]["paired_diff_cand_minus_opp"] = round(float(np.mean(cpl_c) - np.mean(cpl_o)), 1) if cpl_c and cpl_o else None
        out[tc]["games_analyzed"] = len(games)
        out[tc]["games_candidate_white"] = sum(1 for g in games if g["white"] == CAND)
        out[tc]["results_of_sample"] = {
            "cand_wins": sum(1 for g in games if (g["result"] == "1-0") == (g["white"] == CAND) and g["result"] != "1/2-1/2"),
            "draws": sum(1 for g in games if g["result"] == "1/2-1/2"),
            "cand_losses": sum(1 for g in games if (g["result"] == "0-1") == (g["white"] == CAND)),
        }
    out["_meta"] = {"depth": args.depth, "games_per_tc": args.games_per_tc, "reference_engine": "Stockfish 19 (diagnostic)",
                    "elapsed_s": round(time.time() - t0, 1)}
    (OUT / "game_analysis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "_meta"}, indent=1)[:2500])
    print("elapsed", out["_meta"]["elapsed_s"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
