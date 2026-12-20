"""Engine adapters and fixed-depth match harness."""

from __future__ import annotations

import math

from . import board as B
from .search import Searcher

OPENINGS = [
    B.START_FEN,
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    "rnbqkb1r/pppppppp/5n2/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1",
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 0 3",
]


def make_search_engine(eval_fn, depth=2, policy_fn=None, policy_max_ply=0, **kwargs):
    """Return a callable board -> move that searches at fixed depth."""
    def choose(bd):
        s = Searcher(eval_fn, policy_fn=policy_fn, policy_max_ply=policy_max_ply, **kwargs)
        res = s.search(bd, max_depth=depth)
        return res.best_move
    return choose


def format_result(white_points: float) -> str:
    return "1-0" if white_points == 1.0 else "0-1" if white_points == 0.0 else "1/2-1/2"


def play_game(white_choose, black_choose, start_fen=B.START_FEN, max_plies=100):
    """Play one game. Returns (white_points, result_text, uci_moves, termination_reason)."""
    bd = B.Board(start_fen)
    seen = {}
    moves = []
    for ply in range(max_plies):
        if bd.halfmove >= 100:
            return 0.5, format_result(0.5), moves, "fifty"
        legal = bd.legal_moves()
        if not legal:
            points = 0.0 if bd.turn == B.WHITE else 1.0
            return points, format_result(points), moves, "checkmate" if bd.in_check() else "stalemate"
        legal_set = set(legal)
        choose = white_choose if bd.turn == B.WHITE else black_choose
        m = choose(bd)
        if m not in legal_set:
            m = legal[0]
        moves.append(B.move_uci(m))
        bd.make_move(m)
        seen[bd.zobrist()] = seen.get(bd.zobrist(), 0) + 1
        if seen[bd.zobrist()] >= 3:
            return 0.5, format_result(0.5), moves, "repetition"
    return 0.5, format_result(0.5), moves, "max_plies"


def elo_from_score(score, n):
    if n == 0:
        return 0.0, float("inf")
    s = min(max(score, 0.5 / n), 1 - 0.5 / n)
    elo = -400.0 * math.log10(1.0 / s - 1.0)
    se = 400.0 / (math.log(10) * math.sqrt(n * s * (1 - s))) if 0 < s < 1 else float("inf")
    return elo, se


def match(engine_a, engine_b, positions=None, max_plies=80):
    """Play 2 games per opening (both colours). engine_* are factory functions returning choose(board)."""
    if positions is None:
        positions = OPENINGS
    points_a = 0.0
    wins_a = wins_b = draws = 0
    games = []
    for fen in positions:
        for a_white in (True, False):
            w, bl = (engine_a(), engine_b()) if a_white else (engine_b(), engine_a())
            white_points, result, moves, reason = play_game(w, bl, fen, max_plies=max_plies)
            pts = white_points if a_white else 1.0 - white_points
            points_a += pts
            if pts == 1.0:
                wins_a += 1
            elif pts == 0.0:
                wins_b += 1
            else:
                draws += 1
            games.append({"fen": fen, "a_white": a_white, "result": result, "reason": reason, "moves": moves})
    n = wins_a + wins_b + draws
    score = points_a / n if n else 0.0
    elo, se = elo_from_score(score, n)
    return {"games": n, "a_wins": wins_a, "b_wins": wins_b, "draws": draws, "score_a": score,
            "elo_a_vs_b": elo, "elo_stderr": se, "detail": games}
