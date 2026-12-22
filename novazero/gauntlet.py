"""External gauntlet: NovaZero1_GMStyle against external UCI engines.

Plays colour-swapped opening pairs at a fixed time control, tracks a trinomial SPRT
(elo0 vs elo1, alpha/beta bounds) and writes JSON results and a PGN game file.

Usage: python -m novazero.gauntlet --config configs/phase4_gauntlet.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import yaml

DEFAULT_OPENINGS = [
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"],                          # Ruy Lopez
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"],                          # Italian
    ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6"],  # Sicilian Najdorf
    ["e2e4", "e7e6", "d2d4", "d7d5"],                                  # French
    ["e2e4", "c7c6", "d2d4", "d7d5"],                                  # Caro-Kann
    ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"],                  # QGD
    ["d2d4", "d7d5", "c2c4", "d5c4"],                                  # QGA
    ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4"],                  # Nimzo-Indian
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7"],                  # King's Indian
    ["c2c4", "e7e5", "b1c3", "g8f6"],                                  # English
    ["g1f3", "d7d5", "c2c4"],                                          # Reti
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5"],                  # Grunfeld
]


def elo_to_score(elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-float(elo) / 400.0))


def score_to_elo(score: float) -> float:
    s = min(max(float(score), 1e-6), 1.0 - 1e-6)
    return -400.0 * math.log10(1.0 / s - 1.0)


def elo_estimate(wins: int, draws: int, losses: int) -> tuple[float, float]:
    """Logistic Elo estimate and 95% CI half-width from W/D/L counts."""
    n = wins + draws + losses
    if n == 0:
        return 0.0, float("inf")
    score = (wins + 0.5 * draws) / n
    elo = score_to_elo(score)
    # Delta method on the per-game score variance (W=1, D=0.5, L=0).
    mean_sq = (wins * 1.0 + draws * 0.25) / n
    var = max(0.0, mean_sq - score * score)
    se_s = math.sqrt(var / n)
    s = min(max(score, 1e-4), 1.0 - 1e-4)
    se_elo = math.inf if se_s == 0 else (400.0 / math.log(10.0)) * se_s / (s * (1.0 - s))
    return elo, 1.96 * se_elo


def sprt_llr(wins: int, draws: int, losses: int, elo0: float, elo1: float,
             draw_rate: float | None = None) -> float:
    """Trinomial SPRT log-likelihood ratio for H1: Elo >= elo1 vs H0: Elo <= elo0.

    Uses the standard chess SPRT model: given score s(e) = 1/(1+10^(-e/400)) and draw
    rate d, p_win = s - d/2, p_loss = 1 - s - d/2, p_draw = d.
    """
    n = wins + draws + losses
    if n == 0:
        return 0.0
    dr = (draws / n) if draw_rate is None else float(draw_rate)
    dr = min(max(dr, 1e-6), 1.0 - 2e-6)

    def probs(elo):
        s = elo_to_score(elo)
        pw = max(1e-9, s - dr / 2.0)
        pl = max(1e-9, 1.0 - s - dr / 2.0)
        pd = max(1e-9, dr)
        total = pw + pl + pd
        return pw / total, pd / total, pl / total

    p1 = probs(elo1)
    p0 = probs(elo0)
    return (wins * math.log(p1[0] / p0[0])
            + draws * math.log(p1[1] / p0[1])
            + losses * math.log(p1[2] / p0[2]))


def sprt_bounds(alpha: float, beta: float) -> tuple[float, float]:
    lower = math.log(beta / (1.0 - alpha))
    upper = math.log((1.0 - beta) / alpha)
    return lower, upper


def sprt_decision(llr: float, lower: float, upper: float) -> str:
    if llr >= upper:
        return "accept_h1"
    if llr <= lower:
        return "accept_h0"
    return "continue"


def time_control_mode(tc: dict) -> str:
    mode = str(tc.get("mode", "movetime"))
    return "movetime" if mode == "movetime_ms" else mode


def time_control_label(tc: dict) -> str:
    mode = time_control_mode(tc)
    if mode == "movetime":
        return f"{int(float(tc.get('movetime_ms', 50)))}ms/move"
    if mode == "nodes":
        return f"{int(tc.get('nodes', 1000))} nodes/move"
    return f"{int(tc.get('base_ms', 1000))}+{int(tc.get('inc_ms', 0))}"


def _open_engine(command: list[str], options: dict | None, timeout: float = 30.0):
    engine = chess.engine.SimpleEngine.popen_uci(command, timeout=timeout)
    if options:
        engine.configure({k: v for k, v in options.items() if not k.startswith("_")})
    return engine


def play_game(nova_command: list[str], opponent_command: list[str],
              opponent_options: dict | None, opening: list[str], nova_white: bool,
              tc: dict, max_plies: int, game_id: int,
              nova_name: str = "NovaZero1_GMStyle") -> dict:
    """Play one game; returns result record from NovaZero's perspective."""
    board = chess.Board()
    for uci in opening:
        mv = chess.Move.from_uci(uci)
        if mv not in board.legal_moves:
            raise ValueError(f"illegal opening move {uci}")
        board.push(mv)

    engines = {"white": None, "black": None}
    colors = {"white": nova_white, "black": not nova_white}
    opp_name = str((opponent_options or {}).get("_name", "opponent"))
    startup_error = None
    for color in ("white", "black"):
        try:
            if colors[color]:
                engines[color] = _open_engine(nova_command, None)
            else:
                engines[color] = _open_engine(opponent_command, opponent_options)
        except Exception as exc:  # pragma: no cover - startup failure path
            startup_error = (colors[color], exc)
            break
    if startup_error is not None:
        nova_failed, exc = startup_error
        for e in engines.values():
            if e is not None:
                try:
                    e.quit()
                except Exception:
                    pass
        white_name = nova_name if nova_white else opp_name
        black_name = opp_name if nova_white else nova_name
        winner = "black" if nova_failed and nova_white else ("white" if nova_failed else
                                                            ("white" if nova_white else "black"))
        nova_forfeit = bool(nova_failed)
        score_nova = 1.0 if not nova_failed else 0.0
        result = ("1-0" if (winner == "white") else "0-1")
        return {
            "game": game_id, "opening": " ".join(opening), "nova_white": nova_white,
            "white": white_name, "black": black_name,
            "result": result, "score_nova": score_nova,
            "termination": f"startup_error: {exc}", "winner": winner,
            "plies": 0, "moves": [], "nova_move_times": [], "overruns": 0,
            "nova_forfeit": nova_forfeit, "wall_seconds": 0.0,
        }

    mode = time_control_mode(tc)
    movetime_s = float(tc.get("movetime_ms", 50)) / 1000.0
    node_budget = int(tc.get("nodes", 1000))
    base_ms = float(tc.get("base_ms", 1000.0))
    inc_ms = float(tc.get("inc_ms", 0.0))
    clocks = {"white": base_ms, "black": base_ms}

    moves: list[chess.Move] = []
    nova_times: list[float] = []
    overruns = 0
    termination = ""
    winner: str | None = None
    started = time.perf_counter()
    try:
        while True:
            if len(moves) >= max_plies:
                termination = "max_plies_draw"
                break
            turn = "white" if board.turn == chess.WHITE else "black"
            eng = engines[turn]
            if mode == "clock":
                if clocks[turn] <= 0:
                    termination = "time_loss"
                    winner = "black" if turn == "white" else "white"
                    break
                limit = chess.engine.Limit(
                    white_clock=max(0.001, clocks["white"] / 1000.0),
                    black_clock=max(0.001, clocks["black"] / 1000.0),
                    white_inc=inc_ms / 1000.0,
                    black_inc=inc_ms / 1000.0,
                )
            elif mode == "nodes":
                limit = chess.engine.Limit(nodes=node_budget)
            else:
                limit = chess.engine.Limit(time=movetime_s)
            t0 = time.perf_counter()
            try:
                res = eng.play(board, limit)
            except Exception as exc:
                termination = f"engine_error:{type(exc).__name__}:{exc}"
                winner = "black" if turn == "white" else "white"
                break
            dt = time.perf_counter() - t0
            mv = res.move
            if mv is None or mv not in board.legal_moves:
                termination = f"illegal_move:{turn}:{mv}"
                winner = "black" if turn == "white" else "white"
                break
            if colors[turn]:
                nova_times.append(dt)
                if mode in ("movetime", "clock"):
                    budget = movetime_s if mode != "clock" else max(0.001, clocks[turn] / 1000.0)
                    if dt > 1.5 * budget + 0.02:
                        overruns += 1
                if mode == "clock":
                    clocks[turn] = clocks[turn] - dt * 1000.0 + inc_ms
            else:
                if mode == "clock":
                    clocks[turn] = clocks[turn] - dt * 1000.0 + inc_ms
            board.push(mv)
            moves.append(mv)
            outcome = board.outcome(claim_draw=True)
            if outcome is not None:
                termination = outcome.termination.name
                if outcome.winner is None:
                    winner = None
                else:
                    winner = "white" if outcome.winner == chess.WHITE else "black"
                break
    finally:
        for e in engines.values():
            if e is not None:
                try:
                    e.quit()
                except Exception:
                    pass
    wall = time.perf_counter() - started

    nova_color = "white" if nova_white else "black"
    failed_termination = (termination == "time_loss" or termination.startswith("engine_error")
                          or termination.startswith("illegal_move"))
    nova_forfeit = False
    if winner is None:
        result = "1/2-1/2"
        score_nova = 0.5
    else:
        loser = "black" if winner == "white" else "white"
        if failed_termination and loser == nova_color:
            nova_forfeit = True
        if winner == nova_color:
            result = "1-0" if nova_white else "0-1"
            score_nova = 1.0
        else:
            result = "0-1" if nova_white else "1-0"
            score_nova = 0.0
    white_name = nova_name if nova_white else opp_name
    black_name = opp_name if nova_white else nova_name
    return {
        "game": game_id,
        "opening": " ".join(opening),
        "nova_white": nova_white,
        "white": white_name,
        "black": black_name,
        "result": result,
        "score_nova": score_nova,
        "termination": termination,
        "winner": winner,
        "nova_forfeit": nova_forfeit,
        "plies": len(moves),
        "moves": [m.uci() for m in moves],
        "nova_move_times": [round(t, 5) for t in nova_times],
        "overruns": overruns,
        "wall_seconds": round(wall, 2),
    }


def _pgn_game(rec: dict, opening: list[str], match_name: str, time_control: str,
              round_no: int) -> str:
    game = chess.pgn.Game()
    game.headers["Event"] = f"NovaZero Phase 4 External Gauntlet ({match_name})"
    game.headers["Site"] = "local CPU"
    game.headers["Date"] = "2026.12.17"
    game.headers["Round"] = str(round_no)
    game.headers["White"] = rec["white"]
    game.headers["Black"] = rec["black"]
    game.headers["Result"] = rec["result"]
    game.headers["TimeControl"] = time_control
    game.headers["Termination"] = rec["termination"]
    node = game
    for uci in list(opening) + list(rec["moves"]):
        node = node.add_variation(chess.Move.from_uci(uci))
    node.comment = f"NovaZero score={rec['score_nova']} plies={rec['plies']} termination={rec['termination']}"
    return str(game)


def run_gauntlet(config: dict) -> dict:
    eng_cfg = config.get("engine", {})
    nova_command = list(eng_cfg.get("command", ["python3", "-m", "novazero.uci"]))
    tc = dict(config.get("time_control", {"mode": "movetime", "movetime_ms": 50}))
    openings = [list(o.split()) if isinstance(o, str) else list(o)
                for o in config.get("openings", DEFAULT_OPENINGS)]
    sprt_cfg = config.get("sprt", {"elo0": -50.0, "elo1": 50.0, "alpha": 0.05, "beta": 0.05})
    sprt_cfg = None if sprt_cfg is None else dict(sprt_cfg)
    game_cfg = dict(config.get("games", {}))
    max_games = int(game_cfg.get("max_games_per_opponent", 2 * len(openings)))
    max_plies = int(game_cfg.get("max_plies", 120))
    opponents = config.get("opponents", [])
    lower, upper = sprt_bounds(float(sprt_cfg["alpha"]), float(sprt_cfg["beta"])) if sprt_cfg else (0.0, 0.0)
    time_control_str = time_control_label(tc)
    engine_name = str(eng_cfg.get("name", "NovaZero1_GMStyle"))

    report = {
        "engine": engine_name,
        "engine_command": nova_command,
        "time_control": tc,
        "time_control_str": time_control_str,
        "sprt": ({**sprt_cfg, "lower": lower, "upper": upper} if sprt_cfg
                 else {"enabled": False}),
        "openings": [" ".join(o) for o in openings],
        "max_games_per_opponent": max_games,
        "max_plies": max_plies,
        "opponents": [],
        "games": [],
    }
    pgn_texts: list[str] = []
    game_counter = 0
    for opp in opponents:
        opp_opts = dict(opp.get("options", {}))
        opp_name = opp.get("name", "opponent")
        opp_cmd = list(opp["command"])
        opp_opts["_name"] = opp_name
        w = d = l = 0
        opp_games = 0
        llr = 0.0
        decision = "continue"
        opp_record = {
            "name": opp_name, "options": {k: v for k, v in opp_opts.items() if not k.startswith("_")},
            "command": opp_cmd, "games": 0, "wins": 0, "draws": 0, "losses": 0,
            "score": 0.0, "llr": 0.0, "sprt_decision": "continue",
        }
        pair_no = 0
        while opp_games < max_games:
            opening = openings[pair_no % len(openings)]
            pair_results = []
            for nova_white in (True, False):
                game_counter += 1
                rec = play_game(nova_command, opp_cmd, dict(opp_opts), opening, nova_white,
                                tc, max_plies, game_counter, nova_name=engine_name)
                rec["opponent"] = opp_name
                report["games"].append(rec)
                pgn_texts.append(_pgn_game(rec, opening, opp_name, time_control_str, game_counter))
                opp_games += 1
                if rec["score_nova"] == 1.0:
                    w += 1
                elif rec["score_nova"] == 0.0:
                    l += 1
                else:
                    d += 1
                pair_results.append(rec)
                llr = (sprt_llr(w, d, l, float(sprt_cfg["elo0"]), float(sprt_cfg["elo1"]))
                       if sprt_cfg else 0.0)
                if opp_games >= max_games:
                    break
            pair_no += 1
            decision = sprt_decision(llr, lower, upper) if sprt_cfg else "disabled"
            if sprt_cfg and decision != "continue":
                break
        elo, ci = elo_estimate(w, d, l)
        nova_times = [t for g in report["games"] if g.get("opponent") == opp_name
                      for t in g.get("nova_move_times", [])]
        overruns = sum(g.get("overruns", 0) for g in report["games"]
                       if g.get("opponent") == opp_name)
        forfeits = sum(1 for g in report["games"] if g.get("opponent") == opp_name
                       and g.get("nova_forfeit"))
        opp_record.update({
            "games": opp_games,
            "wins": w, "draws": d, "losses": l,
            "score": round((w + 0.5 * d) / max(opp_games, 1), 4),
            "elo_estimate": round(elo, 1),
            "elo_ci95_halfwidth": round(ci, 1) if math.isfinite(ci) else None,
            "llr": round(llr, 4),
            "sprt_decision": decision,
            "nova_mean_move_ms": round(1000.0 * sum(nova_times) / max(len(nova_times), 1), 2),
            "nova_max_move_ms": round(1000.0 * max(nova_times), 2) if nova_times else None,
            "nova_timing_overruns": overruns,
            "forfeits_or_illegal": forfeits,
        })
        report["opponents"].append(opp_record)
        print(f"[gauntlet] {opp_name}: W{w} D{d} L{l} ({opp_games} games) "
              f"score={opp_record['score']:.3f} elo={elo:+.1f}±{ci:.1f} LLR={llr:.3f} {decision}",
              flush=True)

    return {"report": report, "pgn": "\n\n".join(pgn_texts)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--pgn", default=None)
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--engine", default=None, help="override engine command (shell-style string)")
    args = ap.parse_args(argv)
    config = yaml.safe_load(Path(args.config).read_text())
    if args.max_games is not None:
        config.setdefault("games", {})["max_games_per_opponent"] = args.max_games
    if args.engine is not None:
        config.setdefault("engine", {})["command"] = shlex.split(args.engine)
    result = run_gauntlet(config)
    out_path = Path(args.out or config.get("output", "artifacts/phase4/gauntlet.json"))
    pgn_path = Path(args.pgn or config.get("pgn", "artifacts/phase4/gauntlet.pgn"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pgn_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result["report"], indent=1))
    pgn_path.write_text(result["pgn"] + "\n")
    print(f"wrote {out_path} and {pgn_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
