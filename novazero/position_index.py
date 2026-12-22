"""Incremental SQLite index of real human-game positions for ranked move search.

Index schema: positions(position_id PK, game_id, ply, type_label, move_idx) with
indexes on (type_label, ply, move_idx) and game_id; indexed_games(game_id PK, positions)
tracks idempotent incremental updates. Queries return ranked human moves by frequency with
keyset cursor pagination.
"""

from __future__ import annotations

import os
import sqlite3

import numpy as np


def _connect(db_path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    con = sqlite3.connect(db_path)
    con.execute(
        "CREATE TABLE IF NOT EXISTS positions ("
        "position_id TEXT PRIMARY KEY, game_id INTEGER NOT NULL, ply INTEGER NOT NULL, "
        "type_label INTEGER NOT NULL, move_idx INTEGER NOT NULL)"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS indexed_games (game_id INTEGER PRIMARY KEY, positions INTEGER NOT NULL)"
    )
    con.execute(
        "CREATE INDEX IF NOT EXISTS idx_positions_filter ON positions(type_label, ply, move_idx)"
    )
    con.execute("CREATE INDEX IF NOT EXISTS idx_positions_game ON positions(game_id)")
    return con


def update_index(npz_path: str, db_path: str) -> dict:
    """Idempotently add games from the dataset that are not already indexed."""
    data = np.load(npz_path)
    gids = data["game_id"].astype(np.int64)
    plies = data["ply"].astype(np.int64)
    labels = data["type_label"].astype(np.int64)
    moves = data["move_idx"].astype(np.int64)
    con = _connect(db_path)
    try:
        existing = {int(r[0]) for r in con.execute("SELECT game_id FROM indexed_games")}
        unique_gids = np.unique(gids)
        new_gids = [int(g) for g in unique_gids if int(g) not in existing]
        if not new_gids:
            total = con.execute("SELECT COUNT(*) FROM positions").fetchone()[0]
            games = con.execute("SELECT COUNT(*) FROM indexed_games").fetchone()[0]
            return {"updated_games": 0, "total_games": int(games), "total_positions": int(total), "updated_positions": 0}
        mask = np.isin(gids, np.asarray(new_gids, dtype=np.int64))
        rows = [
            (f"{int(g)}:{int(p)}", int(g), int(p), int(t), int(m))
            for g, p, t, m in zip(gids[mask], plies[mask], labels[mask], moves[mask])
        ]
        con.executemany("INSERT OR REPLACE INTO positions VALUES (?, ?, ?, ?, ?)", rows)
        counts = {}
        for g in gids[mask].tolist():
            counts[g] = counts.get(g, 0) + 1
        con.executemany(
            "INSERT OR REPLACE INTO indexed_games VALUES (?, ?)",
            [(int(g), int(c)) for g, c in counts.items()],
        )
        con.commit()
        total = con.execute("SELECT COUNT(*) FROM positions").fetchone()[0]
        games = con.execute("SELECT COUNT(*) FROM indexed_games").fetchone()[0]
        return {
            "updated_games": len(new_gids),
            "total_games": int(games),
            "total_positions": int(total),
            "updated_positions": len(rows),
        }
    finally:
        con.close()


def index_stats(db_path: str) -> dict:
    con = _connect(db_path)
    try:
        total = int(con.execute("SELECT COUNT(*) FROM positions").fetchone()[0])
        games = int(con.execute("SELECT COUNT(*) FROM indexed_games").fetchone()[0])
        by_type = {
            int(t): int(c)
            for t, c in con.execute("SELECT type_label, COUNT(*) FROM positions GROUP BY type_label")
        }
        return {"games": games, "positions": total, "by_type": by_type}
    finally:
        con.close()


def search_human_moves(db_path: str, type_label: int | None = None, ply_min: int | None = None,
                       ply_max: int | None = None, cursor: str | None = None,
                       limit: int = 20) -> dict:
    """Ranked legal policy indices by human frequency, keyset-paginated."""
    where = []
    params: list = []
    if type_label is not None:
        where.append("type_label = ?")
        params.append(int(type_label))
    if ply_min is not None:
        where.append("ply >= ?")
        params.append(int(ply_min))
    if ply_max is not None:
        where.append("ply <= ?")
        params.append(int(ply_max))
    clause = (" WHERE " + " AND ".join(where)) if where else ""
    if cursor:
        c_count, c_move = cursor.split(":")
        having = " HAVING cnt < ? OR (cnt = ? AND move_idx > ?)"
        having_params = [int(c_count), int(c_count), int(c_move)]
    else:
        having = ""
        having_params = []
    limit = max(1, int(limit))
    sql = (
        "SELECT move_idx, COUNT(*) AS cnt FROM positions"
        + clause
        + " GROUP BY move_idx"
        + having
        + " ORDER BY cnt DESC, move_idx ASC LIMIT ?"
    )
    con = _connect(db_path)
    try:
        rows = con.execute(sql, params + having_params + [limit + 1]).fetchall()
        total = con.execute(
            "SELECT COUNT(*) FROM positions" + clause, params
        ).fetchone()[0]
    finally:
        con.close()
    page = rows[:limit]
    next_cursor = None
    if len(rows) > limit and page:
        next_cursor = f"{int(page[-1][1])}:{int(page[-1][0])}"
    total_moves = sum(int(r[1]) for r in page)
    return {
        "results": [
            {"move_idx": int(m), "count": int(c), "prob_within_page": (float(c) / total_moves if total_moves else 0.0)}
            for m, c in page
        ],
        "next_cursor": next_cursor,
        "total_positions": int(total),
    }
