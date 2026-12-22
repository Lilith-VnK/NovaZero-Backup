#!/usr/bin/env python3
"""Play one live game: official NovaZero release vs an official Maia model."""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import chess
import chess.engine
import chess.pgn

REPO = Path(__file__).resolve().parents[2]
LEVELS = (1100, 1200, 1300, 1400, 1500)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def display_board(board: chess.Board) -> None:
    print(board.unicode(borders=True, empty_square="·"), flush=True)


def outcome_text(board: chess.Board) -> tuple[str, str]:
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return "1/2-1/2", "adjudicated_draw"
    return outcome.result(), outcome.termination.name.lower()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--maia-level",
        type=int,
        choices=LEVELS,
        default=1500,
        help="Official Maia rating level (default: 1500)",
    )
    parser.add_argument(
        "--nova-color",
        choices=("white", "black"),
        default="white",
        help="NovaZero's side (default: white)",
    )
    parser.add_argument("--novazero-movetime-ms", type=int, default=100)
    parser.add_argument("--maia-nodes", type=int, default=1)
    parser.add_argument("--max-plies", type=int, default=300)
    parser.add_argument("--pgn", type=Path, default=None)
    parser.add_argument(
        "--novazero", type=Path,
        default=REPO / "release" / "NovaZero2_GMStyle" / "NovaZero2_GMStyle",
    )
    parser.add_argument("--lc0", type=Path, default=REPO / "tools" / "lc0" / "lc0")
    parser.add_argument(
        "--weights-dir", type=Path, default=REPO / "benchmarks" / "maia" / "weights"
    )
    args = parser.parse_args()

    nova_path = args.novazero.resolve()
    lc0_path = args.lc0.resolve()
    weights_path = (args.weights_dir / f"maia-{args.maia_level}.pb.gz").resolve()
    manifest_path = nova_path.parent / "manifest.json"
    for path in (nova_path, lc0_path, weights_path):
        if not path.exists():
            parser.error(f"required file not found: {path}")
    if args.novazero_movetime_ms <= 0:
        parser.error("--novazero-movetime-ms must be positive")
    if args.maia_nodes <= 0:
        parser.error("--maia-nodes must be positive")

    level = args.maia_level
    nova_name = "NovaZero2_GMStyle"
    maia_name = f"Maia {level}"
    nova_white = args.nova_color == "white"
    white_name = nova_name if nova_white else maia_name
    black_name = maia_name if nova_white else nova_name

    print(
        f"Live match: {nova_name} ({args.nova_color}) vs {maia_name}\n"
        f"NovaZero: {nova_path.relative_to(REPO)} | "
        f"{args.novazero_movetime_ms} ms/move\n"
        f"Maia: {weights_path.name} via Lc0 | {args.maia_nodes} node/move",
        flush=True,
    )

    nova = maia = None
    board = chess.Board()
    moves: list[chess.Move] = []
    nova_times_ms: list[float] = []
    maia_times_ms: list[float] = []
    result = None
    termination = None

    try:
        nova = chess.engine.SimpleEngine.popen_uci([str(nova_path)], cwd=str(REPO))
        maia = chess.engine.SimpleEngine.popen_uci(
            [str(lc0_path), f"--weights={weights_path}"], cwd=str(REPO)
        )
        maia.configure({"Threads": 1})
        nova.ping()
        maia.ping()

        print("\nPosisi awal:", flush=True)
        display_board(board)

        while not board.is_game_over(claim_draw=True):
            if len(moves) >= args.max_plies:
                result, termination = "1/2-1/2", "max_plies_draw"
                break

            whites_turn = board.turn == chess.WHITE
            nova_to_move = whites_turn == nova_white
            engine_name = nova_name if nova_to_move else maia_name
            move_number = board.fullmove_number
            label = f"{move_number}. " if whites_turn else f"{move_number}... "

            started = time.perf_counter()
            try:
                if nova_to_move:
                    info = nova.analyse(
                        board, chess.engine.Limit(time=args.novazero_movetime_ms / 1000.0)
                    )
                else:
                    info = maia.analyse(
                        board, chess.engine.Limit(nodes=args.maia_nodes)
                    )
                pv = info.get("pv") or []
                if not pv:
                    raise RuntimeError("engine returned no move")
                move = pv[0]
                if move not in board.legal_moves:
                    raise RuntimeError(f"illegal move {move}")
            except Exception as exc:
                loser_white = whites_turn
                result = "0-1" if loser_white else "1-0"
                termination = (
                    "nova_failure" if nova_to_move else "maia_failure"
                )
                print(
                    f"\n{engine_name} gagal melangkah: {exc}. "
                    f"Hasil: {result} ({termination})",
                    flush=True,
                )
                break

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if nova_to_move:
                nova_times_ms.append(elapsed_ms)
            else:
                maia_times_ms.append(elapsed_ms)
            san = board.san(move)
            board.push(move)
            moves.append(move)
            print(
                f"\n{label}{san}  ({engine_name}, {elapsed_ms:.1f} ms, {move.uci()})",
                flush=True,
            )
            display_board(board)
        else:
            result, termination = outcome_text(board)
            if termination == "adjudicated_draw":
                termination = "game_over"
    finally:
        for engine in (nova, maia):
            if engine is not None:
                engine.quit()

    if result is None:
        result, termination = outcome_text(board)

    now = datetime.now(timezone.utc)
    pgn_path = args.pgn
    if pgn_path is None:
        pgn_path = (
            REPO / "benchmarks" / "maia" / "live_games"
            / f"{nova_name}_vs_Maia{level}.pgn"
        )
    if pgn_path.exists() and args.pgn is None:
        stamp = now.strftime("%Y%m%dT%H%M%SZ")
        pgn_path = pgn_path.with_name(f"{pgn_path.stem}_{stamp}.pgn")
    pgn_path = pgn_path.resolve()
    pgn_path.parent.mkdir(parents=True, exist_ok=True)

    game = chess.pgn.Game.from_board(board)
    game.headers.update(
        {
            "Event": f"NovaZero live match vs {maia_name}",
            "Site": "ML AI Code workspace",
            "Date": now.strftime("%Y.%m.%d"),
            "Round": "1",
            "White": white_name,
            "Black": black_name,
            "Result": result,
            "TimeControl": f"{args.novazero_movetime_ms / 1000.0:g}",
            "Termination": termination,
            "PlyCount": str(len(moves)),
            "MaiaLevel": str(level),
            "MaiaWeights": weights_path.name,
            "MaiaWeightsSHA256": sha256_file(weights_path),
            "MaiaNodes": str(args.maia_nodes),
            "NovaZeroRelease": "release/NovaZero2_GMStyle",
            "NovaZeroMovetimeMs": str(args.novazero_movetime_ms),
        }
    )
    if manifest_path.exists():
        game.headers["NovaZeroManifestSHA256"] = sha256_file(manifest_path)

    with open(pgn_path, "w", encoding="utf-8") as f:
        f.write(str(game) + "\n")

    with open(pgn_path, encoding="utf-8") as f:
        parsed = chess.pgn.read_game(f)
    if parsed is None:
        raise RuntimeError("saved PGN could not be reopened")
    replay = parsed.board()
    replayed = 0
    for move in parsed.mainline_moves():
        if move not in replay.legal_moves:
            raise RuntimeError(f"replayed illegal move {move}")
        replay.push(move)
        replayed += 1
    if replayed != len(moves) or replay.fen() != board.fen():
        raise RuntimeError("saved PGN does not match the played game")
    if parsed.headers.get("Result") != result:
        raise RuntimeError("saved PGN result does not match")

    def avg(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    print("\n=== HASIL ===", flush=True)
    print(f"Hasil: {result} ({termination})", flush=True)
    print(f"Langkah: {len(moves)} ply", flush=True)
    print(
        f"Waktu NovaZero: rata-rata {avg(nova_times_ms):.1f} ms, "
        f"maks {max(nova_times_ms, default=0.0):.1f} ms",
        flush=True,
    )
    print(
        f"Waktu Maia: rata-rata {avg(maia_times_ms):.1f} ms, "
        f"maks {max(maia_times_ms, default=0.0):.1f} ms",
        flush=True,
    )
    print(f"PGN: {pgn_path.relative_to(REPO)}", flush=True)
    print(f"Validasi PGN: OK ({replayed} langkah, {game.headers['White']} vs {game.headers['Black']})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
