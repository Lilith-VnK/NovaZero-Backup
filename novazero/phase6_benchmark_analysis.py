"""Categorize a NovaZero match report into tactical/positional/endgame/forfeit weaknesses.

Uses the recorded game moves with a fixed reference NNUE evaluator (Phase 5 release
weights) so both sides are judged identically. Heuristic definitions:
- tactical swing: a move that drops the mover's static eval by >= 300 cp.
- tactical loss: a decisive game in which the loser made at least one tactical swing.
- positional loss: any other decisive game.
- phase: opening <= 24 plies; endgame when non-king material <= 12 pieces or ply >= 80.

Usage: python3 -m novazero.phase6_benchmark_analysis --report r.json --out analysis.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import chess

from . import board as B
from . import native as N
from .gauntlet import sprt_bounds, sprt_decision, sprt_llr

PIECE_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def _material(board: chess.Board) -> int:
    return sum(PIECE_VALUE[p.piece_type] for p in board.piece_map().values() if p.piece_type != chess.KING)


def _phase(ply: int, board: chess.Board) -> str:
    if ply <= 24:
        return "opening"
    if _material(board) <= 12 or ply >= 80:
        return "endgame"
    return "middlegame"


def analyze_game(rec: dict, engine_name: str) -> dict:
    opening = [chess.Move.from_uci(u) for u in rec["opening"].split()]
    moves = [chess.Move.from_uci(u) for u in rec["moves"]]
    board = chess.Board()
    for m in opening:
        board.push(m)

    def eval_white() -> float:
        _, cp = N.eval_fen(B.Board(board.fen()).fen())
        return float(cp if board.turn == chess.WHITE else -cp)

    cp_before = eval_white()
    blunders = {"white": 0, "black": 0}
    first_decisive = None
    last_phase = _phase(len(opening), board)
    for i, m in enumerate(moves):
        mover_white = board.turn == chess.WHITE
        board.push(m)
        cp_after = eval_white()
        ply = len(opening) + i + 1
        last_phase = _phase(ply, board)
        quality = (cp_after - cp_before) if mover_white else (cp_before - cp_after)
        if quality <= -300:
            blunders["white" if mover_white else "black"] += 1
        if first_decisive is None and abs(cp_after) >= 300:
            first_decisive = {"ply": ply, "phase": last_phase, "side_ahead": "white" if cp_after > 0 else "black"}
        cp_before = cp_after

    nova_white = bool(rec["nova_white"])
    nova_side = "white" if nova_white else "black"
    opp_side = "black" if nova_white else "white"
    outcome = "draw" if rec["score_nova"] == 0.5 else ("win" if rec["score_nova"] == 1.0 else "loss")
    category = "draw"
    if outcome == "loss":
        category = "tactical_loss" if blunders[nova_side] > blunders[opp_side] and blunders[nova_side] > 0 else "positional_loss"
        if blunders[nova_side] == 0 and blunders[opp_side] > 0:
            category = "positional_or_opponent_blunder"
    elif outcome == "win":
        category = "opponent_tactical_loss" if blunders[opp_side] > blunders[nova_side] else "win_other"
    phase_key = first_decisive["phase"] if first_decisive else last_phase
    opening_key = " ".join(rec["opening"].split()[:2])
    return {
        "opponent": rec.get("opponent"),
        "outcome": outcome,
        "score_nova": rec["score_nova"],
        "category": category,
        "decisive_phase": phase_key,
        "termination_phase": last_phase,
        "blunders": blunders,
        "nova_blunders": blunders[nova_side],
        "opp_blunders": blunders[opp_side],
        "nova_forfeit": bool(rec.get("nova_forfeit")),
        "termination": rec.get("termination"),
        "plies": rec.get("plies"),
        "opening": opening_key,
        "nova_side": nova_side,
        "engine": engine_name,
    }


def analyze(report: dict, model: str) -> dict:
    N.load_model(model)
    engine_name = report.get("engine", "NovaZero")
    games = report.get("games", [])
    if not isinstance(games, list):
        games = []
    analyzed = [analyze_game(g, engine_name) for g in games]

    def summarize(rows: list[dict]) -> dict:
        w = sum(r["outcome"] == "win" for r in rows)
        d = sum(r["outcome"] == "draw" for r in rows)
        l = sum(r["outcome"] == "loss" for r in rows)
        n = len(rows)
        cats = Counter(r["category"] for r in rows)
        phases = Counter(r["decisive_phase"] for r in rows if r["outcome"] != "draw")
        term_phases = Counter(r["termination_phase"] for r in rows)
        losses_by_phase = Counter(r["termination_phase"] for r in rows if r["outcome"] == "loss")
        losses_by_side = Counter(r["nova_side"] for r in rows if r["outcome"] == "loss")
        openings_lost = Counter(r["opening"] for r in rows if r["outcome"] == "loss")
        tactical_games = [r for r in rows if r["category"] in ("tactical_loss", "opponent_tactical_loss")]
        decisive = [r for r in rows if r["outcome"] != "draw"]

        def score(subset):
            return round(sum(r["score_nova"] for r in subset) / len(subset), 4) if subset else None

        posthoc = None
        if n:
            dr = d / n
            lower, upper = sprt_bounds(0.05, 0.05)
            elo0, elo1 = -50.0, 50.0
            if dr < 0.95:
                llr = sprt_llr(w, d, l, elo0, elo1, draw_rate=dr)
                posthoc = {"elo0": elo0, "elo1": elo1, "alpha": 0.05, "beta": 0.05,
                            "draw_rate": round(dr, 4), "llr": round(llr, 3),
                            "lower": round(lower, 3), "upper": round(upper, 3),
                            "decision": sprt_decision(llr, lower, upper)}
        return {
            "games": n, "wins": w, "draws": d, "losses": l,
            "score": round((w + 0.5 * d) / n, 4) if n else None,
            "posthoc_sprt": posthoc,
            "tactical_games": len(tactical_games),
            "tactical_score": score(tactical_games),
            "positional_games": len([r for r in decisive if r not in tactical_games]),
            "positional_score": score([r for r in decisive if r not in tactical_games]),
            "endgame_games": len([r for r in rows if r["decisive_phase"] == "endgame"]),
            "endgame_score": score([r for r in rows if r["decisive_phase"] == "endgame"]),
            "opening_phase_score": score([r for r in rows if r["decisive_phase"] == "opening"]),
            "middlegame_phase_score": score([r for r in rows if r["decisive_phase"] == "middlegame"]),
            "time_forfeits": sum(r["nova_forfeit"] for r in rows),
            "categories": dict(cats),
            "decisive_phase_counts": dict(phases),
            "termination_phase_counts": dict(term_phases),
            "losses_by_termination_phase": dict(losses_by_phase),
            "losses_by_side": dict(losses_by_side),
            "openings_lost": dict(openings_lost.most_common(5)),
            "nova_blunders": sum(r["nova_blunders"] for r in rows),
            "opponent_blunders": sum(r["opp_blunders"] for r in rows),
            "weaknesses": {
                "tactical_losses": cats.get("tactical_loss", 0),
                "positional_losses": cats.get("positional_loss", 0)
                + cats.get("positional_or_opponent_blunder", 0),
                "endgame_losses": losses_by_phase.get("endgame", 0),
                "opening_losses": losses_by_phase.get("opening", 0),
                "middlegame_losses": losses_by_phase.get("middlegame", 0),
                "black_losses": losses_by_side.get("black", 0),
                "white_losses": losses_by_side.get("white", 0),
                "time_forfeits": sum(r["nova_forfeit"] for r in rows),
            },
        }

    opponents = {}
    for opp in report.get("opponents", []):
        name = opp.get("name")
        rows = [r for r in analyzed if r.get("opponent") == name]
        opponents[name] = {**summarize(rows), "report": {k: opp.get(k) for k in (
            "games", "wins", "draws", "losses", "score", "elo_estimate", "elo_ci95_halfwidth",
            "llr", "sprt_decision", "nova_mean_move_ms", "nova_max_move_ms",
            "nova_timing_overruns", "forfeits_or_illegal")}}
    return {
        "engine": engine_name,
        "time_control_str": report.get("time_control_str"),
        "sprt": report.get("sprt"),
        "reference_eval_model": model,
        "overall": summarize(analyzed),
        "opponents": opponents,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="release/NovaZero2_GMStyle/weights/nnue_primary.npz")
    args = ap.parse_args(argv)
    report = json.loads(Path(args.report).read_text())
    result = analyze(report, args.model)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result["overall"][k] for k in (
        "games", "wins", "draws", "losses", "score", "weaknesses")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
