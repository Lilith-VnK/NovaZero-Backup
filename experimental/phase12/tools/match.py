"""Phase 12 UCI match runner (candidate nz12 vs any UCI opponent).

Plays colour-swapped pairs over fixed openings, records W/D/L, Elo with a 95%
confidence interval, overruns/forfeits and a PGN file.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from novazero.gauntlet import DEFAULT_OPENINGS  # noqa: E402


def parse_tc(text: str) -> dict:
    kind, _, val = text.partition(":")
    if kind == "nodes":
        return {"kind": "nodes", "nodes": int(val)}
    if kind == "movetime":
        return {"kind": "movetime", "movetime_ms": float(val)}
    raise SystemExit(f"unknown time control {text!r} (use nodes:N or movetime:MS)")


def _limit(tc: dict) -> chess.engine.Limit:
    if tc["kind"] == "nodes":
        return chess.engine.Limit(nodes=tc["nodes"])
    return chess.engine.Limit(time=tc["movetime_ms"] / 1000.0)


def _popen(cmd: list[str], name: str, env_extra: dict[str, str] | None):
    env = os.environ.copy()
    env.update(env_extra or {})
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1, env=env,
    )
    return proc


def _send(proc, line: str):
    proc.stdin.write(line + "\n")
    proc.stdin.flush()


def _read_until(proc, prefix: str, timeout: float = 60.0) -> str:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("engine closed stdout")
        if line.startswith(prefix):
            return line.strip()
    raise TimeoutError(f"no {prefix} line")


def _handshake(proc, name: str):
    _send(proc, "uci")
    while True:
        line = _read_until(proc, "uciok", timeout=30.0)
        if line != "uciok" and not line.startswith("uciok"):
            continue
        break
    _send(proc, "isready")
    _read_until(proc, "readyok", timeout=30.0)


def play_game(job: dict) -> dict:
    tc = job["tc"]
    tc_opp = job.get("tc_opponent") or tc
    opening = job["opening"]
    cand_white = job["candidate_white"]
    cand_cmd, cand_env, cand_name = job["candidate_cmd"], job["candidate_env"], job["candidate_name"]
    opp_cmd, opp_env, opp_name = job["opponent_cmd"], job["opponent_env"], job["opponent_name"]
    max_plies = job["max_plies"]
    board = chess.Board()
    for uci in opening:
        board.push(chess.Move.from_uci(uci))
    procs = {}
    try:
        procs["cand"] = _popen(cand_cmd, cand_name, cand_env)
        procs["opp"] = _popen(opp_cmd, opp_name, opp_env)
        _handshake(procs["cand"], cand_name)
        _handshake(procs["opp"], opp_name)
        _send(procs["cand"], "ucinewgame")
        _send(procs["opp"], "ucinewgame")
    except Exception as exc:  # startup failure: candidate forfeits if it is at fault
        for p in procs.values():
            try:
                p.kill()
            except Exception:
                pass
        return _record(job, [], "startup_error: %s" % exc, None, 0, 0.0, candidate_failed=True)

    moves: list[str] = []
    cand_times: list[float] = []
    overruns = 0
    candidate_failed = False
    termination = ""
    winner = None
    t0 = time.perf_counter()
    try:
        while True:
            if len(moves) >= max_plies:
                termination = "max_plies_draw"
                break
            if board.is_game_over(claim_draw=True):
                outcome = board.outcome(claim_draw=True)
                termination = outcome.termination.name.lower()
                if outcome.winner is not None:
                    winner = "white" if outcome.winner == chess.WHITE else "black"
                break
            cand_turn = (board.turn == chess.WHITE) == cand_white
            who = "cand" if cand_turn else "opp"
            proc = procs[who]
            _send(proc, f"position fen {board.fen()}")
            tcs = tc if cand_turn else tc_opp
            mt = tcs.get("movetime_ms", 0) / 1000.0 if tcs["kind"] == "movetime" else 0
            go = f"go nodes {tcs['nodes']}" if tcs["kind"] == "nodes" else f"go movetime {int(tcs['movetime_ms'])}"
            ts = time.perf_counter()
            _send(proc, go)
            try:
                line = _read_until(proc, "bestmove ", timeout=max(30.0, mt * 30 + 10))
            except Exception as exc:
                termination = f"engine_error:{who}:{exc}"
                winner = "opp" if cand_turn else "cand"
                candidate_failed = cand_turn
                break
            dt = time.perf_counter() - ts
            parts = line.split()
            best = parts[1] if len(parts) > 1 else ""
            mv = chess.Move.from_uci(best) if best and best != "(none)" else None
            if mv is None or mv not in board.legal_moves:
                termination = f"illegal_move:{who}:{best}"
                winner = "opp" if cand_turn else "cand"
                candidate_failed = cand_turn
                break
            if cand_turn:
                cand_times.append(dt)
                if tcs["kind"] == "movetime" and dt > mt * 1.5 + 0.15:
                    overruns += 1
            board.push(mv)
            moves.append(mv.uci())
        wall = time.perf_counter() - t0
    finally:
        for p in procs.values():
            try:
                _send(p, "quit")
            except Exception:
                pass
            try:
                p.wait(timeout=3)
            except Exception:
                p.kill()
    return _record(job, moves, termination, winner, overruns, wall, candidate_failed, cand_times)


def _record(job, moves, termination, winner, overruns, wall, candidate_failed=False, cand_times=None):
    cand_white = job["candidate_white"]
    cand_color = chess.WHITE if cand_white else chess.BLACK
    if winner is None:
        result = "1/2-1/2"
        score = 0.5
    else:
        win_color = chess.WHITE if winner == "white" else chess.BLACK
        # winner field: "white"/"black"/"cand"/"opp"
        if winner in ("cand", "opp"):
            cand_won = winner == "cand"
        else:
            cand_won = win_color == cand_color
        score = 1.0 if cand_won else 0.0
        result = ("1-0" if cand_won == cand_white else "0-1")
    return {
        "game": job["game"],
        "opening": " ".join(job["opening"]),
        "candidate_white": cand_white,
        "white": job["candidate_name"] if cand_white else job["opponent_name"],
        "black": job["opponent_name"] if cand_white else job["candidate_name"],
        "result": result,
        "score": score,
        "termination": termination,
        "plies": len(moves),
        "moves": moves,
        "overruns": overruns,
        "candidate_forfeit": candidate_failed,
        "candidate_mean_move_s": round(sum(cand_times) / len(cand_times), 4) if cand_times else 0.0,
        "wall_seconds": round(wall, 2),
    }


def elo_ci(wins: int, draws: int, losses: int) -> tuple[float, float]:
    n = wins + draws + losses
    if n == 0:
        return 0.0, 0.0
    score = (wins + 0.5 * draws) / n
    score = min(max(score, 0.5 / n), 1 - 0.5 / n)
    elo = -400.0 * __import__("math").log10(1.0 / score - 1.0)
    var = (wins * (1 - score) ** 2 + draws * (0.5 - score) ** 2 + losses * score ** 2) / max(n - 1, 1)
    se = (var / n) ** 0.5
    if se <= 0:
        return elo, 0.0
    d = 400.0 / __import__("math").log(10.0)
    return elo, d * se / (score * (1 - score)) * 1.96


def pgn_of(rec: dict, tc_label: str, round_no: int, cand_name: str, opp_name: str) -> str:
    game = chess.pgn.Game()
    game.headers["Event"] = "NovaZero Phase 12 Experimental Benchmark"
    game.headers["Site"] = "local CPU"
    game.headers["Round"] = str(round_no)
    game.headers["White"] = rec["white"]
    game.headers["Black"] = rec["black"]
    game.headers["Result"] = rec["result"]
    game.headers["TimeControl"] = tc_label
    game.headers["Termination"] = rec["termination"]
    node = game
    for uci in rec["opening"].split() + rec["moves"]:
        node = node.add_variation(chess.Move.from_uci(uci))
    return str(game) + "\n\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate-cmd", required=True)
    ap.add_argument("--candidate-env", default="", help="K=V;K=V")
    ap.add_argument("--candidate-name", default="nz12")
    ap.add_argument("--opponent-cmd", required=True)
    ap.add_argument("--opponent-env", default="")
    ap.add_argument("--opponent-name", default="opponent")
    ap.add_argument("--tc", required=True, help="nodes:N or movetime:MS (candidate, and opponent unless --opponent-tc)")
    ap.add_argument("--opponent-tc", default="")
    ap.add_argument("--games", type=int, default=48)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-plies", type=int, default=200)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pgn", default="")
    args = ap.parse_args(argv)

    def env_of(text):
        out = {}
        for part in filter(None, text.split(";")):
            k, _, v = part.partition("=")
            out[k] = v
        return out

    tc = parse_tc(args.tc)
    tc_opp = parse_tc(args.opponent_tc) if args.opponent_tc else None
    rng = random.Random(args.seed)
    openings = [list(o) for o in DEFAULT_OPENINGS]
    jobs = []
    gid = 0
    rounds = (args.games + 1) // 2
    for r in range(rounds):
        order = list(range(len(openings)))
        if r % len(openings) == 0:
            rng.shuffle(order)
        op = openings[order[r % len(openings)]]
        for cw in (True, False):
            if gid >= args.games:
                break
            jobs.append({
                "game": gid, "opening": op, "candidate_white": cw, "tc": tc, "tc_opponent": tc_opp,
                "candidate_cmd": args.candidate_cmd.split(),
                "candidate_env": env_of(args.candidate_env),
                "candidate_name": args.candidate_name,
                "opponent_cmd": args.opponent_cmd.split(),
                "opponent_env": env_of(args.opponent_env),
                "opponent_name": args.opponent_name,
                "max_plies": args.max_plies,
            })
            gid += 1

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers) as pool:
        records = []
        for rec in pool.imap_unordered(play_game, jobs):
            records.append(rec)
            print(f"game {rec['game']:3d} score={rec['score']} plies={rec['plies']:3d} "
                  f"{rec['termination']} wall={rec['wall_seconds']}s", flush=True)
    records.sort(key=lambda r: r["game"])
    wins = sum(1 for r in records if r["score"] == 1.0)
    losses = sum(1 for r in records if r["score"] == 0.0)
    draws = len(records) - wins - losses
    elo, ci = elo_ci(wins, draws, losses)
    tc_label = f"{tc['nodes']} nodes/move" if tc["kind"] == "nodes" else f"{tc['movetime_ms']:g} ms/move"
    summary = {
        "candidate": args.candidate_name,
        "opponent": args.opponent_name,
        "time_control": args.tc,
        "opponent_time_control": args.opponent_tc or args.tc,
        "time_control_label": tc_label,
        "games": len(records),
        "wins": wins, "draws": draws, "losses": losses,
        "score": round((wins + 0.5 * draws) / max(len(records), 1), 4),
        "elo": round(elo, 1), "elo_ci95": round(ci, 1),
        "overruns": sum(r["overruns"] for r in records),
        "candidate_forfeits": sum(1 for r in records if r["candidate_forfeit"]),
        "candidate_mean_move_s": round(sum(r["candidate_mean_move_s"] for r in records) / len(records), 4),
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "records": records,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1))
    if args.pgn:
        Path(args.pgn).write_text("".join(
            pgn_of(r, tc_label, i + 1, args.candidate_name, args.opponent_name)
            for i, r in enumerate(records)))
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
