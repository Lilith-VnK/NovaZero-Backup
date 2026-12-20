"""Extract a human move-distribution and position-type dataset from Lichess rated game shards.

Source: Lichess/standard-chess-games (Hugging Face, CC0-1.0), filtered to strong human games
(both players >= min_elo, at least one titled player, no BOT accounts).
Shards are split into train/val/test by game id so the same game never crosses splits.

Usage: python -m novazero.human_data --config configs/phase3_style.yaml
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import multiprocessing as mp
import re
import time
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import pyarrow.parquet as pq

from .encoding import MOVE_TO_IDX
from .features import NUM_FEATURES, PAD_FEATURE
from .position_index import update_index
from .style import TYPE_NAMES, type_label_chess

COMMENT_RE = re.compile(r"\{[^}]*\}")
RESULT_TOKENS = {"1-0", "0-1", "1/2-1/2", "*"}
PIECE_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def _square_name(sq: int) -> str:
    return "abcdefgh"[sq & 7] + "12345678"[sq >> 3]


def policy_index_chess(board: chess.Board, move: chess.Move) -> int:
    """Map a python-chess move to the 1858 Lc0 index used by NovaZero."""
    frm, to = move.from_square, move.to_square
    flip = 0 if board.turn == chess.WHITE else 56
    piece = board.piece_at(frm)
    if piece is not None and piece.piece_type == chess.KING and abs((to & 7) - (frm & 7)) == 2:
        rook = frm + 3 if (to & 7) > (frm & 7) else frm - 4
        to = rook
    s = _square_name(frm ^ flip) + _square_name(to ^ flip)
    if move.promotion:
        if move.promotion == chess.QUEEN:
            s += "q"
        elif move.promotion == chess.ROOK:
            s += "r"
        elif move.promotion == chess.BISHOP:
            s += "b"
    return MOVE_TO_IDX[s]


def features_chess(board: chess.Board) -> list[int]:
    """Half-king sparse features matching novazero.features.extract_features."""
    flip = 0 if board.turn == chess.WHITE else 56
    own_color = chess.WHITE if board.turn == chess.WHITE else chess.BLACK
    ksq = board.king(own_color) ^ flip
    base = ksq * 640
    feats = []
    for sq, piece in board.piece_map().items():
        if piece.piece_type == chess.KING:
            continue
        slot = (0 if piece.color == own_color else 6) + (piece.piece_type - 1)
        feats.append(base + slot * 64 + (sq ^ flip))
    feats.sort()
    return feats


def _tokens(movetext: str) -> list[str]:
    text = COMMENT_RE.sub(" ", movetext)
    out = []
    for tok in text.split():
        if tok in RESULT_TOKENS or tok.endswith("."):
            continue
        out.append(tok)
    return out


def _parse_game_moves(movetext: str) -> list[chess.Move]:
    board = chess.Board()
    moves = []
    for tok in _tokens(movetext):
        try:
            mv = board.parse_san(tok)
        except Exception:
            break
        moves.append(mv)
        board.push(mv)
    return moves


def extract_row(row: dict, game_id: int, max_plies: int) -> list[tuple]:
    moves = _parse_game_moves(row["movetext"])
    board = chess.Board()
    out = []
    for ply, mv in enumerate(moves[:max_plies]):
        legal = list(board.legal_moves)
        if mv not in legal:
            break
        try:
            move_idx = policy_index_chess(board, mv)
            legal_idx = [policy_index_chess(board, m) for m in legal]
        except KeyError:
            break
        if not (0 <= move_idx < 1858):
            break
        out.append((
            board.fen(),
            features_chess(board),
            move_idx,
            legal_idx,
            int(type_label_chess(board, legal)),
            game_id,
            ply,
        ))
        board.push(mv)
    return out


def _worker(task):
    row, game_id, max_plies = task
    try:
        return extract_row(row, game_id, max_plies)
    except Exception:
        return []


def load_filtered_rows(paths: list[str], min_elo: int, require_title: bool,
                       exclude_bot: bool) -> list[dict]:
    cols = ["White", "Black", "WhiteTitle", "BlackTitle", "WhiteElo", "BlackElo",
            "movetext", "Result", "ECO", "TimeControl", "Termination"]
    rows = []
    for p in paths:
        t = pq.read_table(p, columns=cols)
        for r in t.to_pylist():
            if exclude_bot and (r["WhiteTitle"] == "BOT" or r["BlackTitle"] == "BOT"):
                continue
            if (r["WhiteElo"] or 0) < min_elo or (r["BlackElo"] or 0) < min_elo:
                continue
            if require_title and not (r["WhiteTitle"] or r["BlackTitle"]):
                continue
            if not r["movetext"]:
                continue
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase3_style.yaml")
    args = ap.parse_args()
    cfg = json.loads(io.open(args.config, encoding="utf-8").read()) if args.config.endswith(".json") else None
    if cfg is None:
        import yaml
        cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    hd = cfg["human_data"]
    paths = []
    for pattern in hd["parquet"]:
        paths.extend(sorted(glob.glob(pattern)))
    if not paths:
        raise SystemExit(f"no parquet files matched: {hd['parquet']}")
    t0 = time.time()
    rows = load_filtered_rows(paths, int(hd["min_elo"]), bool(hd.get("require_title", True)),
                              bool(hd.get("exclude_bot", True)))
    rng = np.random.default_rng(int(cfg.get("seed", 1234)))
    order = rng.permutation(len(rows))
    max_games = int(hd.get("max_games", len(rows)))
    rows = [rows[i] for i in order[:max_games]]
    print(f"filtered games: {len(rows)} from {len(paths)} shards", flush=True)

    tasks = [(r, gid, int(hd.get("max_plies", 120))) for gid, r in enumerate(rows)]
    workers = max(1, min(4, mp.cpu_count()))
    samples = []
    if workers > 1:
        with mp.Pool(workers) as pool:
            for i, res in enumerate(pool.imap(_worker, tasks, chunksize=16)):
                samples.append(res)
    else:
        samples = [_worker(t) for t in tasks]
    print(f"parsed {len(samples)} games in {time.time() - t0:.1f}s", flush=True)

    feats, fens, move_idx, legal_off, legal_idx, labels, gids, plies = [], [], [], [], [], [], [], []
    train_games, val_games, test_games = [], [], []
    game_split = {}
    for gid, res in enumerate(samples):
        if not res:
            continue
        mod = (gid * 2654435761) % 100
        split = "train" if mod < 80 else ("val" if mod < 90 else "test")
        game_split[gid] = split
        if split == "train":
            train_games.append(gid)
        elif split == "val":
            val_games.append(gid)
        else:
            test_games.append(gid)
        for fen, f, mi, li, lab, g, ply in res:
            row_f = np.full(32, PAD_FEATURE, dtype=np.uint16)
            row_f[:min(32, len(f))] = f[:32]
            feats.append(row_f)
            fens.append(fen.encode("ascii"))
            move_idx.append(mi)
            legal_off.append(len(legal_idx))
            legal_idx.extend(li)
            labels.append(lab)
            gids.append(g)
            plies.append(ply)
    legal_off.append(len(legal_idx))
    feats = np.stack(feats) if feats else np.zeros((0, 32), dtype=np.uint16)
    legal_idx_arr = np.asarray(legal_idx, dtype=np.int16)
    move_idx_arr = np.asarray(move_idx, dtype=np.int16)
    if len(feats) and np.any((move_idx_arr < 0) | (move_idx_arr >= 1858)):
        raise RuntimeError("move index out of range")
    gids_arr = np.asarray(gids, dtype=np.int32)
    split_id = np.array([{"train": 0, "val": 1, "test": 2}[game_split[int(g)]] for g in gids_arr],
                        dtype=np.int8) if len(gids_arr) else np.zeros(0, dtype=np.int8)
    out_path = Path(hd["out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        feats=feats,
        fens=np.asarray(fens, dtype="S120"),
        move_idx=move_idx_arr,
        legal_offsets=np.asarray(legal_off, dtype=np.int32),
        legal_idx=legal_idx_arr,
        type_label=np.asarray(labels, dtype=np.int8),
        game_id=gids_arr,
        ply=np.asarray(plies, dtype=np.int16),
        split_id=split_id,
    )
    index_path = hd.get("index_path", str(out_path.parent / "human_index.sqlite"))
    index_stats = update_index(str(out_path), str(index_path))
    counts = {
        "positions": int(len(move_idx)),
        "games": int(len(game_split)),
        "train_games": len(train_games),
        "val_games": len(val_games),
        "test_games": len(test_games),
        "train_positions": int((split_id == 0).sum()),
        "val_positions": int((split_id == 1).sum()),
        "test_positions": int((split_id == 2).sum()),
        "type_histogram": {TYPE_NAMES[i]: int((np.asarray(labels) == i).sum()) for i in range(len(TYPE_NAMES))},
        "source": "Lichess/standard-chess-games (Hugging Face), 2024-01 shards 0-2",
        "license": "CC0-1.0",
        "filter": {
            "min_elo": int(hd["min_elo"]),
            "require_title": bool(hd.get("require_title", True)),
            "exclude_bot": bool(hd.get("exclude_bot", True)),
            "max_plies": int(hd.get("max_plies", 120)),
            "max_games": max_games,
        },
        "shards": [str(p) for p in paths],
        "position_index": {"path": str(index_path), **index_stats},
    }
    manifest_path = Path(hd["manifest"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
