"""Build the Phase 5 supervised WDL + policy dataset from CC0 Lichess human games.

Usage: python -m novazero.gm_data --config configs/phase5_data.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing as mp
import os
import re
import time
from collections import Counter, defaultdict

import chess
import chess.pgn
import numpy as np
import yaml

from .encoding import MOVE_TO_IDX
from .features import NUM_FEATURES_PADDED, NUM_FEATURES_V2_PADDED, PAD_FEATURE_V2, PSQT_OFFSET
from .human_data import _parse_game_moves, features_chess, policy_index_chess

MAX_FEATURES = 64


def features_chess_v2(board: chess.Board) -> list[int]:
    flip = 0 if board.turn == chess.WHITE else 56
    own_color = board.turn
    ksq = board.king(own_color) ^ flip
    base = ksq * 640
    feats = []
    for sq, piece in board.piece_map().items():
        if piece.piece_type == chess.KING:
            continue
        slot = (0 if piece.color == own_color else 5) + (piece.piece_type - 1)
        sqc = sq ^ flip
        feats.append(base + slot * 64 + sqc)
        feats.append(PSQT_OFFSET + slot * 64 + sqc)
    feats.sort()
    return feats
MAX_MOVES = 220
RESULT_TOKENS = {"1-0", "0-1", "1/2-1/2", "*"}
COMMENT_RE = re.compile(r"\{[^}]*\}")
SPEEDS = ["classical", "rapid", "blitz", "bullet"]
TIER_NAMES = ["gm_gm", "gm_strong", "titled_titled", "titled_strong", "strong_2400", "strong_2200"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_u64(text: str) -> int:
    return int.from_bytes(hashlib.md5(text.encode("utf-8")).digest()[:8], "big")


def _split_for(text: str, seed: int, val_frac: float, test_frac: float) -> str:
    u = _hash_u64(f"{seed}:{text}") / 2 ** 64
    if u < val_frac:
        return "val"
    if u < val_frac + test_frac:
        return "test"
    return "train"


def cluster_key(epd: str) -> str:
    return " ".join(epd.split()[:2])


def _speed_from_event(event: str) -> str:
    ev = event or ""
    if "Classical" in ev:
        return "classical"
    if "Rapid" in ev:
        return "rapid"
    if "UltraBullet" in ev:
        return "ultrabullet"
    if "Bullet" in ev:
        return "bullet"
    if "Blitz" in ev:
        return "blitz"
    return "other"


def _norm_player(name: str | None) -> str:
    return " ".join((name or "").strip().lower().split())


def _tier(wt: str, bt: str, we: int, be: int, titles: set[str]) -> int | None:
    wt = wt if wt in titles else ""
    bt = bt if bt in titles else ""
    if wt == "GM" and bt == "GM":
        return 0
    if (wt == "GM" and (bt or be >= 2400)) or (bt == "GM" and (wt or we >= 2400)):
        return 1
    if wt and bt:
        return 2
    if (wt and be >= 2400) or (bt and we >= 2400):
        return 3
    if we >= 2400 and be >= 2400:
        return 4
    if we >= 2200 and be >= 2200:
        return 5
    return None


def _game_key(row: dict) -> str:
    toks = []
    for tok in COMMENT_RE.sub(" ", row.get("movetext") or "").split():
        if tok in RESULT_TOKENS or tok.endswith("."):
            continue
        toks.append(tok)
    payload = "|".join([
        _norm_player(row.get("White")), _norm_player(row.get("Black")),
        row.get("Result") or "", " ".join(toks),
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _result_wdl(result: str, turn: int) -> list[float] | None:
    if result == "1-0":
        white_win = True
        draw = False
    elif result == "0-1":
        white_win = False
        draw = False
    elif result == "1/2-1/2":
        white_win = False
        draw = True
    else:
        return None
    if draw:
        return [0.0, 1.0, 0.0]
    side_won = white_win if turn == chess.WHITE else not white_win
    return [1.0, 0.0, 0.0] if side_won else [0.0, 0.0, 1.0]


def extract_game(task: tuple) -> dict:
    row, game_hash, tier, speed, max_plies, min_plies = task
    try:
        moves = _parse_game_moves(row["movetext"])
    except Exception:
        return {"hash": game_hash, "positions": [], "error": "parse_failed"}
    if len(moves) < min_plies:
        return {"hash": game_hash, "positions": [], "error": "too_short"}
    board = chess.Board()
    out = []
    seen_epd = set()
    for ply, mv in enumerate(moves[:max_plies]):
        if mv not in board.legal_moves:
            break
        wdl = _result_wdl(row["Result"], board.turn)
        if wdl is None:
            break
        epd = board.epd()
        if epd not in seen_epd:
            seen_epd.add(epd)
            try:
                feats = features_chess_v2(board)
                if len(feats) <= MAX_FEATURES:
                    legal = sorted({policy_index_chess(board, m) for m in board.legal_moves})
                    move_idx = policy_index_chess(board, mv)
                    if move_idx in legal and 0 <= move_idx < 1858:
                        probs = [1.0 if i == move_idx else 0.0 for i in legal]
                        out.append({
                            "epd": epd,
                            "cluster": cluster_key(epd),
                            "fen": board.fen(),
                            "features": feats,
                            "wdl": wdl,
                            "legal": legal,
                            "probs": probs,
                            "move_idx": move_idx,
                            "tier": tier,
                            "speed": speed,
                            "side": 0 if board.turn == chess.WHITE else 1,
                            "ply": ply,
                            "game_hash": game_hash,
                        })
            except Exception:
                pass
        board.push(mv)
    return {"hash": game_hash, "positions": out, "error": None}


def _select_games(config: dict) -> tuple[list[dict], dict]:
    import pyarrow.parquet as pq

    dc = config["dataset"]
    fc = config["filters"]
    titles = {t.upper() for t in fc.get("titles", [])}
    allowed_speeds = set(fc.get("allowed_speeds", SPEEDS))
    allowed_term = set(fc.get("allowed_terminations", ["Normal"]))
    excluded_events = set(fc.get("excluded_events", []))
    max_speed = {k: int(v) for k, v in fc.get("max_games_per_speed", {}).items()}
    fallback_speeds = set(fc.get("fallback_speeds", []))
    rows_by_game: dict[str, dict] = {}
    stats = Counter()
    sources = []
    cols = ["Event", "Site", "White", "Black", "Result", "WhiteTitle", "BlackTitle",
            "WhiteElo", "BlackElo", "UTCDate", "UTCTime", "ECO", "Opening",
            "Termination", "TimeControl", "movetext"]
    for shard in dc["shards"]:
        path = shard["path"]
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if shard.get("sha256") and actual != shard["sha256"]:
            raise RuntimeError(f"sha256 mismatch for {path}: {actual} != {shard['sha256']}")
        sources.append({"path": path, "source": shard.get("source"), "sha256": actual,
                        "bytes": os.path.getsize(path)})
        table = pq.read_table(path, columns=cols)
        d = table.to_pydict()
        for i in range(table.num_rows):
            stats["rows_scanned"] += 1
            wt_raw = (d["WhiteTitle"][i] or "").upper()
            bt_raw = (d["BlackTitle"][i] or "").upper()
            if fc.get("exclude_bots", True) and ("BOT" in (wt_raw, bt_raw)):
                stats["excluded_bot"] += 1
                continue
            term = d["Termination"][i] or ""
            if term not in allowed_term:
                stats["excluded_termination"] += 1
                continue
            ev = d["Event"][i] or ""
            if ev in excluded_events:
                stats["excluded_event"] += 1
                continue
            speed = _speed_from_event(ev)
            if speed not in allowed_speeds:
                stats["excluded_speed"] += 1
                continue
            we = int(d["WhiteElo"][i] or 0)
            be = int(d["BlackElo"][i] or 0)
            tier = _tier(wt_raw if wt_raw in titles else "", bt_raw if bt_raw in titles else "",
                         we, be, titles)
            strong = ((we >= int(fc.get("min_elo_both", 2400)) and be >= int(fc.get("min_elo_both", 2400)))
                      or wt_raw in titles or bt_raw in titles)
            fallback = (speed in fallback_speeds and we >= int(fc.get("fallback_min_elo_both", 2200))
                        and be >= int(fc.get("fallback_min_elo_both", 2200)))
            if not (strong or fallback) or tier is None:
                stats["excluded_strength"] += 1
                continue
            movetext = d["movetext"][i] or ""
            if not movetext:
                stats["excluded_empty"] += 1
                continue
            row = {k: d[k][i] for k in cols}
            row["_tier"] = tier
            row["_speed"] = speed
            row["_min_elo"] = min(we, be)
            row["_title_count"] = int(bool(wt_raw in titles)) + int(bool(bt_raw in titles))
            row["_gm_count"] = int(wt_raw == "GM") + int(bt_raw == "GM")
            stats["eligible_raw"] += 1
            gh = _game_key(row)
            if gh in rows_by_game:
                stats["deduplicated_games"] += 1
                continue
            row["_hash"] = gh
            rows_by_game[gh] = row

    # Prioritize directly verified GM games, titled games, stronger Elo, then deterministic hash.
    rows = list(rows_by_game.values())
    rows.sort(key=lambda r: (r["_tier"], -r["_gm_count"], -r["_title_count"], -r["_min_elo"], r["_hash"]))
    selected: list[dict] = []
    taken_speed = Counter()
    taken_tier = Counter()
    for r in rows:
        sp = r["_speed"]
        cap = max_speed.get(sp, 0)
        if cap and taken_speed[sp] >= cap:
            stats["dropped_speed_cap"] += 1
            continue
        if len(selected) >= int(fc.get("max_games", 1000000)):
            stats["dropped_total_cap"] += 1
            continue
        selected.append(r)
        taken_speed[sp] += 1
        taken_tier[TIER_NAMES[r["_tier"]]] += 1
        stats["selected_games"] += 1
    stats["selected_by_speed"] = dict(taken_speed)
    stats["selected_by_tier"] = dict(taken_tier)
    # Canonical processing order: priority tiers first so position clusters resolve deterministically.
    selected.sort(key=lambda r: (r["_tier"], -r["_min_elo"], r["_hash"]))
    return selected, {"stats": dict(stats), "sources": sources}


def build(config: dict) -> dict:
    out_dir = config["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "manifest.json")
    config_payload = json.dumps(config, sort_keys=True)
    config_sha = hashlib.sha256(config_payload.encode()).hexdigest()
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            old = json.load(f)
        if old.get("config_sha256") != config_sha:
            if config.get("immutable", True):
                raise RuntimeError(f"immutable dataset already exists at {out_dir} with a different config")
        else:
            return old

    t0 = time.time()
    selected, selection_info = _select_games(config)
    seed = int(config.get("seed", 0))
    split_cfg = config.get("split", {})
    val_frac = float(split_cfg.get("val_frac", 0.1))
    test_frac = float(split_cfg.get("test_frac", 0.1))
    fc = config["filters"]
    max_plies = int(fc.get("max_plies", 60))
    min_plies = int(fc.get("min_plies", 8))

    # Player-disjoint split: a game is kept only when both players map to the same split.
    player_splits: dict[str, str] = {}
    gm_anchor_players = set()
    for r in selected:
        if r["_tier"] == 0:
            gm_anchor_players.add(_norm_player(r["White"]))
            gm_anchor_players.add(_norm_player(r["Black"]))
    for r in selected:
        for name in (_norm_player(r["White"]), _norm_player(r["Black"])):
            if name in gm_anchor_players:
                player_splits[name] = "train"
            elif name not in player_splits:
                player_splits[name] = _split_for("player:" + name, seed, val_frac, test_frac)
    kept_games = []
    stats = Counter()
    for r in selected:
        ws = player_splits[_norm_player(r["White"])]
        bs = player_splits[_norm_player(r["Black"])]
        if ws != bs:
            stats["dropped_player_split"] += 1
            continue
        r["_split"] = ws
        kept_games.append(r)

    tasks = [(r, r["_hash"], r["_tier"], r["_speed"], max_plies, min_plies) for r in kept_games]
    workers = max(1, min(int(config.get("workers", 1)), os.cpu_count() or 1))
    game_positions: list[tuple[dict, list[dict]]] = []
    parse_errors = Counter()
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            results = pool.map(extract_game, tasks, chunksize=4)
    else:
        results = [extract_game(t) for t in tasks]
    by_hash = {r["_hash"]: r for r in kept_games}
    for res in results:
        if res["error"]:
            parse_errors[res["error"]] += 1
            continue
        if res["positions"]:
            game_positions.append((by_hash[res["hash"]], res["positions"]))

    # Position-cluster assignment: cluster belongs to the split of its first (highest-priority) game.
    cluster_split: dict[str, str] = {}
    seen_epd: set[str] = set()
    rows = {s: [] for s in ("train", "val", "test")}
    for game, positions in game_positions:
        gs = game["_split"]
        for pos in positions:
            ck = pos["cluster"]
            cs = cluster_split.get(ck)
            if cs is None:
                cluster_split[ck] = gs
                cs = gs
            if cs != gs:
                stats["dropped_cluster_split"] += 1
                continue
            if pos["epd"] in seen_epd:
                stats["dropped_duplicate_position"] += 1
                continue
            seen_epd.add(pos["epd"])
            rows[gs].append(pos)
            stats["positions_kept"] += 1

    split_info = {}
    meta_keys = ["tier", "speed", "side", "ply", "game_hash"]
    for s in ("train", "val", "test"):
        rs = rows[s]
        n = len(rs)
        if n == 0:
            raise RuntimeError(f"empty split: {s}")
        speed_codes = {k: i for i, k in enumerate(SPEEDS)}
        feats = np.full((n, MAX_FEATURES), PAD_FEATURE_V2, dtype=np.uint16)
        feat_len = np.zeros(n, dtype=np.uint8)
        wdl = np.zeros((n, 3), dtype=np.float32)
        pol_idx = np.zeros((n, MAX_MOVES), dtype=np.uint16)
        pol_prob = np.zeros((n, MAX_MOVES), dtype=np.float32)
        pol_len = np.zeros(n, dtype=np.uint16)
        fens = []
        tiers = np.zeros(n, dtype=np.uint8)
        speeds = np.zeros(n, dtype=np.uint8)
        sides = np.zeros(n, dtype=np.uint8)
        plies = np.zeros(n, dtype=np.uint16)
        game_hashes = np.zeros(n, dtype=np.uint64)
        for i, p in enumerate(rs):
            fl = len(p["features"])
            feats[i, :fl] = p["features"]
            feat_len[i] = fl
            wdl[i] = p["wdl"]
            pl = len(p["legal"])
            pol_idx[i, :pl] = p["legal"]
            pol_prob[i, :pl] = p["probs"]
            pol_len[i] = pl
            fens.append(p["fen"])
            tiers[i] = p["tier"]
            speeds[i] = speed_codes[p["speed"]]
            sides[i] = p["side"]
            plies[i] = p["ply"]
            game_hashes[i] = _hash_u64(p["game_hash"])
        path = os.path.join(out_dir, s + ".npz")
        np.savez_compressed(
            path, features=feats, feat_len=feat_len, wdl=wdl,
            pol_idx=pol_idx, pol_prob=pol_prob, pol_len=pol_len,
            fens=np.array(fens), tier=tiers, speed=speeds, side=sides, ply=plies,
            game_hash=game_hashes,
        )
        split_info[s] = {
            "rows": n,
            "clusters": len({cluster_key(p["epd"]) for p in rs}),
            "sha256": sha256_file(path),
            "mean_wdl": [float(x) for x in wdl.mean(0)],
            "by_speed": dict(Counter(SPEEDS[int(x)] for x in speeds)),
            "by_tier": dict(Counter(TIER_NAMES[int(x)] for x in tiers)),
            "unique_games": int(len(np.unique(game_hashes))),
        }

    split_players = {s: set() for s in ("train", "val", "test")}
    for r in kept_games:
        sp = r["_split"]
        split_players[sp].add(_norm_player(r["White"]))
        split_players[sp].add(_norm_player(r["Black"]))
    overlap = (split_players["train"] & split_players["val"]) | \
              (split_players["train"] & split_players["test"]) | \
              (split_players["val"] & split_players["test"])
    if overlap:
        raise RuntimeError(f"player leakage detected: {len(overlap)} players")
    split_clusters = {s: set() for s in ("train", "val", "test")}
    for s in ("train", "val", "test"):
        for p in rows[s]:
            split_clusters[s].add(p["cluster"])
    cluster_overlap = (split_clusters["train"] & split_clusters["val"]) | \
                      (split_clusters["train"] & split_clusters["test"]) | \
                      (split_clusters["val"] & split_clusters["test"])
    if cluster_overlap:
        raise RuntimeError(f"cluster leakage detected: {len(cluster_overlap)} clusters")

    date_by_split = {s: Counter() for s in ("train", "val", "test")}
    for r in kept_games:
        date_by_split[r["_split"]][str(r["UTCDate"])] += 1

    manifest = {
        "config": config,
        "config_sha256": config_sha,
        "revision": config.get("revision"),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        "dataset": {
            "id": config["dataset"]["id"],
            "hf_revision": config["dataset"]["hf_revision"],
            "license": config["dataset"]["license"],
            "license_url": config["dataset"]["license_url"],
            "sources": selection_info["sources"],
        },
        "selection": selection_info["stats"],
        "game_stats": dict(stats),
        "parse_errors": dict(parse_errors),
        "splits": split_info,
        "leakage_check": {
            "shared_players": 0,
            "shared_position_clusters": 0,
            "player_overlap_verified": True,
            "cluster_overlap_verified": True,
            "split_unit": "player-disjoint games; cluster = piece placement + side to move; exact EPD dedup",
            "assignment": "md5(seed:player) + tier-priority first-game cluster ownership",
            "players_per_split": {s: len(split_players[s]) for s in ("train", "val", "test")},
            "games_per_split": {s: len({r["_hash"] for r in kept_games if r["_split"] == s}) for s in ("train", "val", "test")},
            "dates_per_split": date_by_split,
        },
        "notes": (
            "Direct GM-vs-GM games are scarce in random CC0 shards; they are included first (tier 0), "
            "then GM-vs-strong (tier 1), titled games (tier 2/3) and 2400+ games (tier 4). "
            "WDL is from the side-to-move perspective; policy is one-hot on the played legal move. "
            "Titles and ratings are the Lichess dataset fields; no ChessFENS rows are used."
        ),
    }
    if config.get("immutable", True):
        with open(manifest_path, "x" if not os.path.exists(manifest_path) else "w") as f:
            json.dump(manifest, f, indent=1)
    else:
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=1)
    return manifest


def load_split(out_dir: str, split: str) -> dict:
    with np.load(os.path.join(out_dir, split + ".npz"), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase5_data.yaml")
    args = ap.parse_args()
    with io.open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    m = build(cfg)
    print(json.dumps({
        "out_dir": cfg["out_dir"], "revision": m["revision"],
        "selection": m["selection"], "game_stats": m["game_stats"],
        "splits": {s: {k: v for k, v in m["splits"][s].items() if k != "dates"} for s in m["splits"]},
        "leakage_check": m["leakage_check"],
    }, indent=1))


if __name__ == "__main__":
    main()
