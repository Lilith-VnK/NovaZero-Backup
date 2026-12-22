"""Build the Phase 6 verified GM-vs-GM dataset from Lichess Broadcasts.

Usage: python -m novazero.gm_broadcast_data --config configs/phase6_gm_broadcast.yaml

Source: Lichess/tournament-chess-games (Lichess Broadcasts Dataset),
license CC-BY-SA-4.0, attribution Lichess.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import logging
import multiprocessing as mp
import os
import re
import time
from collections import Counter, defaultdict

import chess
import chess.pgn
import numpy as np
import pyarrow.parquet as pq
import pyarrow as pa
import pyarrow.compute as pc
import yaml

from .gm_data import (
    MAX_FEATURES,
    MAX_MOVES,
    _hash_u64,
    _norm_player,
    _result_wdl,
    cluster_key,
    features_chess_v2,
    policy_index_chess,
    sha256_file,
)

logging.getLogger("chess").setLevel(logging.CRITICAL)

CLASSES = ("classical", "rapid", "blitz", "bullet", "unspecified")
PURPOSE_BITS = {"positional": 1, "tactical": 2, "strategic": 4, "gm_style": 8, "policy": 16, "wdl": 32}
VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def normalize_time_control(raw: str | None, event: str | None) -> tuple[str, str]:
    s = (raw or "").strip()
    low = s.lower()
    ev = (event or "").lower()
    if not s:
        for k in ("ultrabullet", "bullet", "blitz", "rapid", "classical"):
            if k in ev:
                return ("bullet" if k == "ultrabullet" else k), "event_keyword"
        return "unspecified", "none"
    for k in ("bullet", "blitz", "rapid", "classical"):
        if k in low:
            return k, "tc_text"
    if re.search(r"\d+\s*/\s*\d+", low) or "moves in" in low or "minutes for" in low or "min for" in low:
        return "classical", "tc_text"
    base_min = None
    m = re.match(r"\s*g\s*/\s*(\d+(?:\.\d+)?)", low)
    if m:
        base_min = float(m.group(1))
    else:
        m = re.match(r"\s*(\d+(?:\.\d+)?)\s*(?:min|m)?\s*\+\s*(\d+(?:\.\d+)?)", low)
        if m:
            x = float(m.group(1))
            if "min" in low or re.search(r"\bm\b", low):
                base_min = x
            elif x >= 100:
                base_min = x / 60.0
            else:
                base_min = x
        else:
            m = re.match(r"\s*(\d+(?:\.\d+)?)\s*(?:min|m)?\s*$", low)
            if m:
                x = float(m.group(1))
                if "min" in low or re.search(r"\bm\b", low):
                    base_min = x
                elif x >= 100:
                    base_min = x / 60.0
                else:
                    base_min = x
    if base_min is None:
        m = re.search(r"(\d+(?:\.\d+)?)\s*minutes?", low)
        if m:
            base_min = float(m.group(1))
    if base_min is None:
        for k in ("bullet", "blitz", "rapid", "classical"):
            if k in ev:
                return k, "event_keyword"
        return "unspecified", "unparsed"
    if base_min < 3:
        return "bullet", "tc_text"
    if base_min < 8:
        return "blitz", "tc_text"
    if base_min < 25:
        return "rapid", "tc_text"
    return "classical", "tc_text"


def _fide_id(value) -> str | None:
    if value is None:
        return None
    m = re.search(r"(\d{5,})", str(value))
    if m:
        return m.group(1)
    text = str(value).strip()
    return text or None


def _player_key(row: dict, color: str) -> str:
    fid = _fide_id(row.get(f"{color}FideId"))
    if fid:
        return "fide:" + fid
    return "name:" + _norm_player(row.get(color))


def _parse_game(mt: str):
    game = chess.pgn.read_game(io.StringIO(mt))
    if game is None:
        return None, "parse_none"
    if game.errors:
        return None, "pgn_errors:" + type(game.errors[0]).__name__
    board = game.board()
    moves = []
    for mv in game.mainline_moves():
        if mv not in board.legal_moves:
            return None, "illegal_move"
        board.push(mv)
        moves.append(mv)
    if not moves:
        return None, "empty"
    return game, "ok"


def _mainline_comments(game):
    node = game
    comments = []
    while node.variations:
        node = node.variation(0)
        comments.append(node.comment or "")
    return comments


def audit_game(row: dict) -> dict:
    mt = row.get("movetext") or ""
    out = {
        "source_file": row.get("_source_file"),
        "source_sha256": row.get("_source_sha256"),
        "White": row.get("White"), "Black": row.get("Black"),
        "WhiteTitle": (row.get("WhiteTitle") or "").upper(),
        "BlackTitle": (row.get("BlackTitle") or "").upper(),
        "WhiteFideId": _fide_id(row.get("WhiteFideId")),
        "BlackFideId": _fide_id(row.get("BlackFideId")),
        "WhiteElo": int(row.get("WhiteElo") or 0),
        "BlackElo": int(row.get("BlackElo") or 0),
        "WhiteKey": _player_key(row, "White"),
        "BlackKey": _player_key(row, "Black"),
        "Event": row.get("Event") or "",
        "Site": row.get("Site") or "",
        "UTCDate": str(row.get("UTCDate")) if row.get("UTCDate") is not None else None,
        "ECO": row.get("ECO") or "",
        "Opening": row.get("Opening") or "",
        "Termination": row.get("Termination") or "",
        "TimeControlRaw": row.get("TimeControl") or "",
        "Result": row.get("Result") or "",
        "BroadcastName": row.get("BroadcastName") or "",
        "BroadcastURL": row.get("BroadcastURL") or "",
        "GameURL": row.get("GameURL") or "",
        "StudyName": row.get("StudyName") or "",
        "Variant": row.get("Variant") or "",
    }
    tc_class, tc_method = normalize_time_control(row.get("TimeControl"), row.get("Event"))
    out["TimeControlClass"] = tc_class
    out["TimeControlMethod"] = tc_method
    if not mt.strip():
        out.update({"Plies": 0, "ParseOk": False, "LegalOk": False, "ResultConsistent": False,
                    "Comments": 0, "ClkAnnotations": 0, "EvalAnnotations": 0,
                    "GameHash": "", "Error": "empty_movetext", "Quality": "empty_movetext"})
        return out
    game, err = _parse_game(mt)
    if game is None:
        out.update({"Plies": 0, "ParseOk": False, "LegalOk": False, "ResultConsistent": False,
                    "Comments": 0, "ClkAnnotations": 0, "EvalAnnotations": 0,
                    "GameHash": "", "Error": err, "Quality": err})
        return out
    moves = list(game.mainline_moves())
    comments = _mainline_comments(game)
    result = out["Result"]
    token_match = mt.rstrip().split()[-1] == result if mt.strip() else False
    board = game.board()
    for mv in moves:
        board.push(mv)
    board_result = board.result(claim_draw=False) if board.is_game_over(claim_draw=False) else None
    result_consistent = bool(token_match and (board_result is None or board_result == result))
    move_str = " ".join(m.uci() for m in moves)
    game_hash = hashlib.sha256(
        f"{_norm_player(out['White'])}|{_norm_player(out['Black'])}|{out['UTCDate']}|{move_str}".encode()
    ).hexdigest()
    clk = sum(1 for c in comments if "%clk" in c)
    evc = sum(1 for c in comments if "%eval" in c)
    out.update({
        "Plies": len(moves),
        "ParseOk": True,
        "LegalOk": True,
        "ResultConsistent": result_consistent,
        "Comments": sum(1 for c in comments if c),
        "ClkAnnotations": clk,
        "EvalAnnotations": evc,
        "GameHash": game_hash,
        "Error": "",
        "Quality": "ok" if result_consistent else "result_mismatch",
    })
    return out


def audit_task(row: dict) -> dict:
    return audit_game(row)


def _winning_capture(board: chess.Board) -> bool:
    for mv in board.legal_moves:
        if not board.is_capture(mv):
            continue
        victim = board.piece_at(mv.to_square)
        if victim is None:
            victim_val = 1
        else:
            victim_val = VALUES.get(victim.piece_type, 0)
        attacker = board.piece_at(mv.from_square)
        attacker_val = VALUES.get(attacker.piece_type, 0) if attacker else 0
        if victim_val > attacker_val:
            return True
    return False


def _purpose_mask(board: chess.Board, ply: int, last_capture: bool, last_check: bool,
                  last_promo: bool, eval_swing_cp: int | None) -> tuple[int, dict]:
    nonpawn = sum(1 for p in board.piece_map().values() if p.piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN))
    mat = 0
    for p in board.piece_map().values():
        v = VALUES.get(p.piece_type, 0)
        mat += v if p.color == chess.WHITE else -v
    tactical = (board.is_check() or last_capture or last_check or last_promo
                or (eval_swing_cp is not None and eval_swing_cp >= 100)
                or _winning_capture(board))
    endgame = nonpawn <= 6
    opening = ply < 16
    quiet = not tactical
    positional = quiet and (not endgame) and ply >= 8
    strategic = quiet and (not endgame) and nonpawn >= 10 and abs(mat) <= 1 and ply >= 12
    mask = PURPOSE_BITS["gm_style"] | PURPOSE_BITS["policy"] | PURPOSE_BITS["wdl"]
    if positional:
        mask |= PURPOSE_BITS["positional"]
    if strategic:
        mask |= PURPOSE_BITS["strategic"]
    if tactical:
        mask |= PURPOSE_BITS["tactical"]
    tags = {"opening": opening, "endgame": endgame, "middlegame": (not opening and not endgame)}
    return mask, tags


def extract_task(task: tuple) -> dict:
    row, game_hash, hash_u64, split, tc_code, max_plies_per_game = task
    mt = row.get("movetext") or ""
    game, err = _parse_game(mt)
    if game is None:
        return {"game_hash": game_hash, "positions": [], "error": err}
    nodes = []
    node = game
    while node.variations:
        node = node.variation(0)
        ev = node.eval()
        score = ev.white().score(mate_score=10000) if ev is not None else None
        nodes.append((node.move, score))
    board = chess.Board()
    seen_epd = set()
    out = []
    last_capture = False
    last_check = False
    last_promo = False
    prev_scores = [None, None]
    for ply, (mv, score_after) in enumerate(nodes[:max_plies_per_game]):
        if mv not in board.legal_moves:
            break
        wdl = _result_wdl(row.get("Result"), board.turn)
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
                        swing = None
                        if prev_scores[0] is not None and prev_scores[1] is not None:
                            swing = abs(prev_scores[1] - prev_scores[0])
                        mask, tags = _purpose_mask(board, ply, last_capture, last_check, last_promo, swing)
                        out.append({
                            "epd": epd,
                            "cluster": cluster_key(epd),
                            "fen": board.fen(),
                            "features": feats,
                            "wdl": wdl,
                            "legal": legal,
                            "probs": [1.0 if i == move_idx else 0.0 for i in legal],
                            "move_idx": move_idx,
                            "ply": ply,
                            "side": 0 if board.turn == chess.WHITE else 1,
                            "game_hash": game_hash,
                            "hash_u64": hash_u64,
                            "split": split,
                            "tc_code": tc_code,
                            "purpose_mask": mask,
                            "opening": tags["opening"],
                            "endgame": tags["endgame"],
                        })
            except Exception:
                pass
        was_capture = board.is_capture(mv)
        board.push(mv)
        last_capture = was_capture
        last_check = board.is_check()
        last_promo = mv.promotion is not None
        prev_scores[0], prev_scores[1] = prev_scores[1], score_after
    return {"game_hash": game_hash, "positions": out, "error": None}


def _split_for(text: str, seed: int, val_frac: float, test_frac: float) -> str:
    u = _hash_u64(f"{seed}:{text}") / 2 ** 64
    if u < val_frac:
        return "val"
    if u < val_frac + test_frac:
        return "test"
    return "train"


def _select_rows(rows_all, config, stats):
    fc = config["filters"]
    sc = config["selection"]
    seed = int(sc.get("seed", 202601))
    max_games = int(sc.get("max_games", 2200))
    max_positions = int(sc.get("max_positions", 170000))
    max_plies_extract = int(sc.get("max_plies_per_game", 140))
    caps = {k: int(v) for k, v in sc.get("class_caps", {}).items()}
    classes = set(fc.get("allowed_results", ["1-0", "0-1", "1/2-1/2"]))
    excluded_term = {t.lower() for t in fc.get("excluded_terminations", [])}
    min_plies = int(fc.get("min_plies", 20))
    max_plies = int(fc.get("max_plies", 200))
    unique = {}
    for r in rows_all:
        quality = r["Quality"]
        if quality != "ok":
            stats["dropped_" + quality] += 1
            continue
        if r["Result"] not in classes:
            stats["dropped_result"] += 1
            continue
        if r["Termination"] and r["Termination"].lower() in excluded_term:
            stats["dropped_termination"] += 1
            continue
        if r["Plies"] < min_plies:
            stats["dropped_too_short"] += 1
            continue
        if r["Plies"] > max_plies:
            stats["dropped_too_long"] += 1
            continue
        if not r["UTCDate"] or r["UTCDate"] == "None":
            stats["dropped_missing_date"] += 1
            continue
        gh = r["GameHash"]
        if gh in unique:
            stats["dropped_duplicate_game"] += 1
            continue
        unique[gh] = r
    stats["quality_candidates"] = len(unique)
    by_class = defaultdict(list)
    for gh, r in unique.items():
        by_class[r["TimeControlClass"]].append((gh, r))
    candidates = []
    stats["selected_by_class"] = {}
    for cls in CLASSES:
        items = sorted(by_class.get(cls, []), key=lambda kv: _hash_u64(f"{seed}:{kv[0]}"))
        cap = caps.get(cls, max_games)
        take = items[:cap]
        stats["selected_by_class"][cls] = len(take)
        candidates.extend(take)
    candidates.sort(key=lambda kv: _hash_u64(f"{seed}:select:{kv[0]}"))
    selected = []
    est_positions = 0
    cap_by_class_left = dict(stats["selected_by_class"])
    for gh, r in candidates:
        if len(selected) >= max_games:
            break
        cls = r["TimeControlClass"]
        if cap_by_class_left.get(cls, 0) <= 0:
            continue
        est = min(int(r["Plies"]), max_plies_extract)
        if est_positions + est > int(max_positions * 0.95):
            break
        selected.append(r)
        est_positions += est
        cap_by_class_left[cls] -= 1
    stats["selected_games"] = len(selected)
    stats["estimated_positions"] = est_positions
    return selected, max_plies_extract


def build(config_path: str) -> dict:
    t0 = time.time()
    with open(config_path) as fh:
        config = yaml.safe_load(fh)
    config_sha = sha256_file(config_path)
    out_dir = config["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "manifest.json")
    if os.path.exists(manifest_path):
        old = json.load(open(manifest_path))
        if old.get("config_sha256") != config_sha and config.get("immutable", True):
            raise RuntimeError(f"immutable dataset already exists at {out_dir} with a different config")
    ds = config["dataset"]
    fc = config["filters"]
    sc = config["selection"]
    sp = config["splits"]
    seed = int(sc.get("seed", 202601))
    workers = int(config.get("workers", 8))
    files = sorted(glob.glob(ds["source_glob"]))
    if not files:
        raise FileNotFoundError(ds["source_glob"])

    source_info = []
    rows_all = []
    rows_scanned = 0
    gm_gm = 0
    for path in files:
        digest = sha256_file(path)
        pf = pq.ParquetFile(path)
        cols = pf.schema_arrow.names
        table = pq.read_table(path)
        rows_scanned += table.num_rows
        wt = pc.fill_null(table["WhiteTitle"], "")
        bt = pc.fill_null(table["BlackTitle"], "")
        var = pc.fill_null(table["Variant"], "")
        mask = pc.and_(pc.equal(wt, "GM"), pc.equal(bt, "GM"))
        if fc.get("require_standard", True):
            mask = pc.and_(mask, pc.equal(var, "Standard"))
        filtered = table.filter(mask)
        gm_gm += filtered.num_rows
        d = filtered.to_pydict()
        for i in range(filtered.num_rows):
            row = {k: d[k][i] for k in cols}
            row["_source_file"] = os.path.basename(path)
            row["_source_sha256"] = digest
            rows_all.append(row)
        source_info.append({
            "file": os.path.basename(path), "bytes": os.path.getsize(path),
            "sha256": digest, "rows_scanned": table.num_rows, "gm_gm_standard": filtered.num_rows,
        })
    stats = Counter()
    stats["rows_scanned"] = rows_scanned
    stats["gm_gm_standard_rows"] = gm_gm
    with mp.Pool(workers) as pool:
        audited = list(pool.imap_unordered(audit_task, rows_all, chunksize=64))
    stats["audited_games"] = len(audited)
    for r in audited:
        if r["Quality"] == "ok":
            stats["audit_quality_ok"] += 1
        else:
            stats["audit_quality_" + r["Quality"].split(":")[0]] += 1
        stats["fide_both_present"] += int(bool(r["WhiteFideId"]) and bool(r["BlackFideId"]))
        stats["titles_gm_both"] += int(r["WhiteTitle"] == "GM" and r["BlackTitle"] == "GM")
        stats["time_class_" + r["TimeControlClass"]] += 1
    selected, max_plies_extract = _select_rows(audited, config, stats)
    if not selected:
        raise RuntimeError("no selected games after filters")

    val_frac = float(sp.get("val_frac", 0.06))
    test_frac = float(sp.get("test_frac", 0.06))
    player_splits = {}
    for r in selected:
        for key in (r["WhiteKey"], r["BlackKey"]):
            if key not in player_splits:
                player_splits[key] = _split_for(f"player:{key}", seed, val_frac, test_frac)
    kept_selected = []
    for r in selected:
        sw = player_splits[r["WhiteKey"]]
        sb = player_splits[r["BlackKey"]]
        if sw != sb:
            stats["dropped_player_split_conflict"] += 1
            continue
        r2 = dict(r)
        r2["Split"] = sw
        kept_selected.append(r2)
    stats["selected_after_player_split"] = len(kept_selected)

    row_by_hash = {}
    for row in rows_all:
        mt = row.get("movetext") or ""
        game, _ = _parse_game(mt)
        if game is None:
            continue
        moves = " ".join(m.uci() for m in game.mainline_moves())
        gh = hashlib.sha256(
            f"{_norm_player(row.get('White'))}|{_norm_player(row.get('Black'))}|{row.get('UTCDate')}|{moves}".encode()
        ).hexdigest()
        row_by_hash[gh] = row
    tc_codes = {k: i for i, k in enumerate(CLASSES)}
    tasks = []
    for r in kept_selected:
        row = row_by_hash.get(r["GameHash"])
        if row is None:
            continue
        tasks.append((row, r["GameHash"], _hash_u64(r["GameHash"]), r["Split"],
                      tc_codes[r["TimeControlClass"]], max_plies_extract))
    with mp.Pool(workers) as pool:
        extracted = list(pool.imap_unordered(extract_task, tasks, chunksize=16))
    pos_by_hash = {e["game_hash"]: e for e in extracted}
    stats["extraction_errors"] = sum(1 for e in extracted if e["error"])

    order = sorted(kept_selected, key=lambda r: _hash_u64(f"cluster:{seed}:{r['GameHash']}"))
    cluster_split = {}
    seen_epd = set()
    rows = {s: [] for s in ("train", "val", "test")}
    purpose_counts = {s: Counter() for s in ("train", "val", "test")}
    game_split = {r["GameHash"]: r["Split"] for r in kept_selected}
    kept_games_by_split = {s: 0 for s in rows}
    for r in order:
        e = pos_by_hash.get(r["GameHash"])
        if not e:
            continue
        gs = r["Split"]
        added = 0
        for pos in e["positions"]:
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
            added += 1
            for name, bit in PURPOSE_BITS.items():
                if pos["purpose_mask"] & bit:
                    purpose_counts[gs][name] += 1
        if added:
            kept_games_by_split[gs] += 1

    split_players = {s: set() for s in rows}
    for r in kept_selected:
        if kept_games_by_split.get(r["Split"], 0) == 0:
            continue
        for key in (r["WhiteKey"], r["BlackKey"]):
            split_players[r["Split"]].add(key)
    player_overlap = ((split_players["train"] & split_players["val"]) |
                      (split_players["train"] & split_players["test"]) |
                      (split_players["val"] & split_players["test"]))
    if player_overlap:
        raise RuntimeError(f"player leakage detected: {len(player_overlap)} players")
    split_clusters = {s: {p["cluster"] for p in rows[s]} for s in rows}
    cluster_overlap = ((split_clusters["train"] & split_clusters["val"]) |
                       (split_clusters["train"] & split_clusters["test"]) |
                       (split_clusters["val"] & split_clusters["test"]))
    if cluster_overlap:
        raise RuntimeError(f"cluster leakage detected: {len(cluster_overlap)} clusters")
    split_hashes = {s: {p["game_hash"] for p in rows[s]} for s in rows}
    hash_overlap = ((split_hashes["train"] & split_hashes["val"]) |
                    (split_hashes["train"] & split_hashes["test"]) |
                    (split_hashes["val"] & split_hashes["test"]))
    if hash_overlap:
        raise RuntimeError(f"game leakage detected: {len(hash_overlap)} games")
    split_fens = {s: {p["fen"] for p in rows[s]} for s in rows}
    fen_overlap = ((split_fens["train"] & split_fens["val"]) |
                   (split_fens["train"] & split_fens["test"]) |
                   (split_fens["val"] & split_fens["test"]))
    if fen_overlap:
        raise RuntimeError(f"position leakage detected: {len(fen_overlap)} positions")
    for s in rows:
        if not rows[s]:
            raise RuntimeError(f"empty split: {s}")

    split_info = {}
    for s in ("train", "val", "test"):
        rs = rows[s]
        n = len(rs)
        feats = np.full((n, MAX_FEATURES), 41600, dtype=np.uint16)
        feat_len = np.zeros(n, dtype=np.uint8)
        wdl = np.zeros((n, 3), dtype=np.float32)
        pol_idx = np.zeros((n, MAX_MOVES), dtype=np.uint16)
        pol_prob = np.zeros((n, MAX_MOVES), dtype=np.float32)
        pol_len = np.zeros(n, dtype=np.uint16)
        fens = []
        pmask = np.zeros(n, dtype=np.uint8)
        sides = np.zeros(n, dtype=np.uint8)
        plies = np.zeros(n, dtype=np.uint16)
        ghashes = np.zeros(n, dtype=np.uint64)
        tcs = np.zeros(n, dtype=np.uint8)
        opening = np.zeros(n, dtype=np.uint8)
        endgame = np.zeros(n, dtype=np.uint8)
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
            pmask[i] = p["purpose_mask"]
            sides[i] = p["side"]
            plies[i] = p["ply"]
            ghashes[i] = p["hash_u64"]
            tcs[i] = p["tc_code"]
            opening[i] = int(p["opening"])
            endgame[i] = int(p["endgame"])
        path = os.path.join(out_dir, s + ".npz")
        np.savez_compressed(
            path, features=feats, feat_len=feat_len, wdl=wdl,
            pol_idx=pol_idx, pol_prob=pol_prob, pol_len=pol_len,
            fens=np.array(fens), purpose_mask=pmask, side=sides, ply=plies,
            game_hash=ghashes, tc_class=tcs, opening=opening, endgame=endgame,
        )
        split_info[s] = {
            "rows": n,
            "unique_games": int(len(np.unique(ghashes))),
            "clusters": len(split_clusters[s]),
            "sha256": sha256_file(path),
            "mean_wdl": [float(x) for x in wdl.mean(0)],
            "by_time_class": dict(Counter(CLASSES[int(x)] for x in tcs)),
            "purpose_counts": {k: int(purpose_counts[s][k]) for k in PURPOSE_BITS},
            "opening_rows": int(opening.sum()),
            "endgame_rows": int(endgame.sum()),
        }

    selected_hashes = {p["game_hash"] for s in rows for p in rows[s]}
    sel_meta = []
    for r in kept_selected:
        if r["GameHash"] not in selected_hashes:
            continue
        e = pos_by_hash.get(r["GameHash"], {"positions": []})
        rec = {
            "game_hash": r["GameHash"],
            "split": r["Split"],
            "source": {"dataset": ds.get("id"), "license": ds.get("license"),
                       "revision": ds.get("revision"), "file": r["source_file"],
                       "file_sha256": r["source_sha256"]},
            "identities": {
                "white": {"name": r["White"], "fide_id": r["WhiteFideId"],
                          "title_at_game": r["WhiteTitle"], "elo": r["WhiteElo"]},
                "black": {"name": r["Black"], "fide_id": r["BlackFideId"],
                          "title_at_game": r["BlackTitle"], "elo": r["BlackElo"]},
            },
            "event": r["Event"], "site": r["Site"], "date": r["UTCDate"],
            "time_control": {"raw": r["TimeControlRaw"], "class": r["TimeControlClass"],
                             "method": r["TimeControlMethod"]},
            "result": r["Result"], "termination": r["Termination"],
            "eco": r["ECO"], "opening": r["Opening"],
            "broadcast": {"name": r["BroadcastName"], "url": r["BroadcastURL"],
                          "game_url": r["GameURL"], "study": r["StudyName"]},
            "verification": {
                "title_source": "Lichess Broadcast PGN header at game time",
                "titles_gm_both": r["WhiteTitle"] == "GM" and r["BlackTitle"] == "GM",
                "fide_ids_present": {"white": bool(r["WhiteFideId"]), "black": bool(r["BlackFideId"])},
                "pgn_parse_ok": r["ParseOk"], "legal_moves_ok": r["LegalOk"],
                "result_consistent": r["ResultConsistent"], "status": "verified",
            },
            "pgn_quality": {
                "plies": r["Plies"], "comments": r["Comments"],
                "clk_annotations": r["ClkAnnotations"], "eval_annotations": r["EvalAnnotations"],
            },
            "positions": len(e["positions"]),
        }
        sel_meta.append(rec)
    with open(os.path.join(out_dir, "games_selected.jsonl"), "w") as fh:
        for rec in sel_meta:
            fh.write(json.dumps(rec) + "\n")
    inv_cols = ["source_file", "source_sha256", "White", "Black", "WhiteTitle", "BlackTitle",
                "WhiteFideId", "BlackFideId", "WhiteElo", "BlackElo", "Event", "Site",
                "UTCDate", "ECO", "Opening", "Termination", "TimeControlRaw", "TimeControlClass",
                "TimeControlMethod", "Result", "Plies", "ParseOk", "LegalOk", "ResultConsistent",
                "Comments", "ClkAnnotations", "EvalAnnotations", "GameHash", "Error", "Quality"]
    inv_table = pa.Table.from_pylist([{k: r.get(k) for k in inv_cols} for r in audited])
    pq.write_table(inv_table, os.path.join(out_dir, "gm_games_inventory.parquet"), compression="zstd")

    def _sha(p):
        return sha256_file(os.path.join(out_dir, p))

    manifest = {
        "revision": config.get("revision", "nova-gm-broadcast-v1"),
        "config": config,
        "config_sha256": config_sha,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        "dataset": ds,
        "sources": {"files": source_info, "file_count": len(source_info),
                    "total_bytes": sum(x["bytes"] for x in source_info)},
        "stats": dict(stats),
        "verification": {
            "criteria": "WhiteTitle==GM and BlackTitle==GM at game time in Lichess Broadcast PGN header; standard variant; legal PGN parse; result consistency; FIDE ID recorded when present",
            "titles_gm_both_audited": int(stats["titles_gm_both"]),
            "fide_both_present_audited": int(stats["fide_both_present"]),
            "pgn_quality_ok_audited": int(stats["audit_quality_ok"]),
            "note": "Titles are from the broadcast PGN headers at game time; FIDE IDs are recorded when provided by the broadcast. Games without FIDE IDs remain verified by GM title headers and legal PGN.",
        },
        "splits": split_info,
        "leakage_check": {
            "player_overlap": 0, "cluster_overlap": 0, "game_hash_overlap": 0, "fen_overlap": 0,
            "player_split_unit": "FIDE ID when present else normalized player name",
            "cluster_key": "first two EPD fields (piece placement + side to move)",
        },
        "purpose_legend": PURPOSE_BITS,
        "outputs": {
            "games_selected.jsonl": {"sha256": _sha("games_selected.jsonl")},
            "gm_games_inventory.parquet": {"sha256": _sha("gm_games_inventory.parquet")},
        },
        "attribution": "Derived from the Lichess Broadcasts Dataset (Lichess/tournament-chess-games), licensed CC-BY-SA-4.0. Attribution: Lichess.",
        "notes": "Purpose masks are deterministic heuristic curriculum tags: tactical = check/capture/checking last move/winning capture/eval swing>=1 pawn; positional/strategic = quiet non-endgame positions; gm_style/policy/wdl = all verified GM-vs-GM positions.",
    }
    with open(manifest_path, "w") as fh:
        json.dump(manifest, fh, indent=1)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    m = build(args.config)
    print(json.dumps({
        "revision": m["revision"], "selected_games": m["stats"].get("selected_games"),
        "splits": {s: v["rows"] for s, v in m["splits"].items()},
        "elapsed_sec": m["elapsed_sec"], "out_dir": m["config"]["out_dir"],
    }, indent=1))


if __name__ == "__main__":
    main()
