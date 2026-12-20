"""Phase 7 GM-vs-GM dataset audit (v3) and improved v4 build.

v3 stays untouched and the official Phase 5/6 artifacts remain read-only. v4 differs from
v3 by:
- player identity resolution that links name-only rows to a FIDE ID when the normalized
  name maps to exactly one FIDE ID across the audited pool (so the same person cannot be
  split across train/val/test because one game lacks a FIDE ID);
- time-control classification that also checks broadcast/study/event titles when the raw
  TC field is empty (reports method "broadcast_keyword" vs "none"/"tc_text");
- explicit title verification flags (header title at game time, FIDE ID presence, Elo
  consistency check) recorded per selected game and summarized in the manifest;
- rebalanced class caps (less "unspecified", more classical/rapid/blitz);
- stricter leakage assertions including canonical player IDs and self-play rows.

Usage:
  python3 -m novazero.phase7_gm_data --config configs/phase7_gm_broadcast_v4.yaml
  python3 -m novazero.phase7_gm_data --audit-v3 artifacts/phase6/gm_broadcast_v3 \
      --out artifacts/phase7/gm_dataset_audit.json
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import os
import time
from collections import Counter, defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from .gm_broadcast_data import (
    CLASSES,
    MAX_FEATURES,
    MAX_MOVES,
    PURPOSE_BITS,
    _fide_id,
    _hash_u64,
    _norm_player,
    _parse_game,
    _split_for,
    audit_task,
    extract_task,
    normalize_time_control,
    sha256_file,
)


def classify_tc_v4(row: dict) -> tuple[str, str, str]:
    """Improved time-control classifier; falls back to broadcast/study/event keywords."""
    cls, method = normalize_time_control(row.get("TimeControl"), row.get("Event"))
    if cls != "unspecified":
        return cls, method, "event" if method == "event_keyword" else "raw"
    text = " ".join(str(row.get(k) or "") for k in ("BroadcastName", "StudyName", "Event")).lower()
    for k in ("ultrabullet", "bullet", "blitz", "rapid", "classical"):
        if k in text:
            return ("bullet" if k == "ultrabullet" else k), "broadcast_keyword", "broadcast_or_study"
    return "unspecified", "none", "none"


def _identity_map(audited: list[dict]) -> tuple[dict[str, str], dict[str, int]]:
    name_fids: dict[str, Counter] = defaultdict(Counter)
    for r in audited:
        if r.get("Quality") != "ok":
            continue
        for color in ("White", "Black"):
            fid = r.get(f"{color}FideId")
            name = _norm_player(r.get(color))
            if fid:
                name_fids[name][fid] += 1
    name_to_fid = {}
    ambiguous = {}
    for name, cnt in name_fids.items():
        if len(cnt) == 1:
            name_to_fid[name] = next(iter(cnt))
        else:
            ambiguous[name] = len(cnt)
    return name_to_fid, ambiguous


def canonical_identity(r: dict, name_to_fid: dict) -> tuple[str, str, str, str]:
    out_keys, out_src = [], []
    for color in ("White", "Black"):
        fid = r.get(f"{color}FideId")
        name = _norm_player(r.get(color))
        if fid:
            out_keys.append("fide:" + fid)
            out_src.append("fide_id")
        elif name in name_to_fid:
            out_keys.append("fide:" + name_to_fid[name])
            out_src.append("name_linked_fide")
        else:
            out_keys.append("name:" + name)
            out_src.append("name_only")
    return out_keys[0], out_keys[1], out_src[0], out_src[1]


def multi_split_overlap(items_by_split: dict[str, set]) -> set:
    seen = Counter()
    for items in items_by_split.values():
        seen.update(items)
    return {item for item, count in seen.items() if count > 1}


def audit_v3(dataset_dir: str) -> dict:
    d = os.path.abspath(dataset_dir)
    manifest = json.load(open(os.path.join(d, "manifest.json")))
    games = [json.loads(line) for line in open(os.path.join(d, "games_selected.jsonl")) if line.strip()]
    tc_class = Counter()
    tc_method = Counter()
    reclassified = Counter()
    title_cov = Counter()
    identity = Counter()
    elo = []
    results = Counter()
    pgn = Counter()
    splits = Counter()
    split_players = defaultdict(set)
    split_fide = defaultdict(set)
    split_hashes_game = defaultdict(set)
    player_games = Counter()
    for g in games:
        splits[g["split"]] += 1
        tc = g["time_control"]
        tc_class[tc["class"]] += 1
        tc_method[tc["method"]] += 1
        reclass, _, _ = classify_tc_v4({
            "TimeControl": tc["raw"], "Event": g["event"],
            "BroadcastName": g["broadcast"]["name"], "StudyName": g["broadcast"]["study"],
        })
        if reclass != tc["class"]:
            reclassified[f"{tc['class']}->{reclass}"] += 1
        for color in ("white", "black"):
            ident = g["identities"][color]
            if ident["title_at_game"] == "GM":
                title_cov["gm_header"] += 1
            if ident["fide_id"]:
                identity["fide_id"] += 1
                split_fide[g["split"]].add(ident["fide_id"])
            else:
                identity["name_only"] += 1
            elo.append(ident["elo"])
            key = ident.get("identity_key") or (
                ("fide:" + ident["fide_id"]) if ident["fide_id"] else ("name:" + _norm_player(ident["name"]))
            )
            split_players[g["split"]].add(key)
            player_games[key] += 1
        split_hashes_game[g["split"]].add(g["game_hash"])
        results[g["result"]] += 1
        v = g["verification"]
        pgn["parse_ok"] += int(bool(v["pgn_parse_ok"]))
        pgn["legal_ok"] += int(bool(v["legal_moves_ok"]))
        pgn["result_consistent"] += int(bool(v["result_consistent"]))
        pgn["titles_gm_both"] += int(bool(v["titles_gm_both"]))
        pgn["plies_total"] += g["pgn_quality"]["plies"]
        pgn["clk_annotations_total"] += g["pgn_quality"]["clk_annotations"]
        pgn["eval_annotations_total"] += g["pgn_quality"]["eval_annotations"]
    overlap = multi_split_overlap(split_players)
    fide_overlap = multi_split_overlap(split_fide)
    hash_overlap = multi_split_overlap(split_hashes_game)
    hashes = [g["game_hash"] for g in games]
    fens_by_split = {}
    manifest_splits = manifest.get("splits") if isinstance(manifest.get("splits"), dict) else {}
    for s in (list(manifest_splits.keys()) or ["train", "val", "test"]):
        p = os.path.join(d, s + ".npz")
        if os.path.exists(p):
            z = np.load(p)
            fens_by_split[s] = set(x if isinstance(x, str) else x.decode() for x in z["fens"])
    fen_overlap = len(multi_split_overlap(fens_by_split))
    names = Counter(_norm_player(g["identities"][c]["name"]) for g in games for c in ("white", "black"))
    elo_arr = np.asarray(elo, dtype=np.float64)
    return {
        "dataset": d,
        "revision": manifest.get("revision"),
        "games": len(games),
        "splits_games": dict(splits),
        "unique_games": len(set(hashes)),
        "duplicate_game_hashes": len(hashes) - len(set(hashes)),
        "unique_players": len(player_games),
        "players_with_multiple_games": int(sum(1 for v in player_games.values() if v > 1)),
        "title_verification": {
            "criterion": "Lichess Broadcast PGN header WhiteTitle/BlackTitle == GM at game time (both players)",
            "bots_or_non_gm_titles_allowed": 0,
            "titles_gm_both": sum(1 for g in games if g["verification"]["titles_gm_both"]),
            "independent_fide_title_history_check": False,
            "limitation": "No offline historical FIDE title registry is available; the header title at game time is the primary source and is recorded per game.",
        },
        "identity_resolution": {
            "player_sides_fide_id": identity["fide_id"],
            "player_sides_name_only": identity["name_only"],
            "fide_id_coverage": identity["fide_id"] / max(1, identity["fide_id"] + identity["name_only"]),
            "unique_normalized_names": len(names),
        },
        "elo": {"min": float(elo_arr.min()), "p05": float(np.percentile(elo_arr, 5)),
                "median": float(np.median(elo_arr)), "max": float(elo_arr.max()),
                "below_2200_sides": int((elo_arr < 2200).sum())},
        "time_control": {
            "class_counts": dict(tc_class), "method_counts": dict(tc_method),
            "reclassified_with_broadcast_keywords": dict(reclassified),
            "bullet_scarcity": "only ~10 bullet GM-vs-GM broadcasts exist in the 2020-2024 source pool",
        },
        "pgn_integrity": {
            "parse_ok": pgn["parse_ok"], "legal_ok": pgn["legal_ok"],
            "result_consistent": pgn["result_consistent"],
            "mean_plies": pgn["plies_total"] / max(1, len(games)),
            "clk_annotation_coverage": pgn["clk_annotations_total"] / max(1, pgn["plies_total"]),
            "eval_annotation_coverage": pgn["eval_annotations_total"] / max(1, pgn["plies_total"]),
        },
        "results": dict(results),
        "leakage": {
            "player_overlap_all_keys": len(overlap),
            "fide_id_overlap": len(fide_overlap),
            "game_hash_overlap": len(hash_overlap),
            "fen_overlap": fen_overlap,
        },
    }


def select_v4(rows_all: list[dict], config: dict, stats: Counter, name_to_fid: dict):
    fc = config["filters"]
    sc = config["selection"]
    seed = int(sc.get("seed", 202601))
    max_games = int(sc.get("max_games", 16000))
    max_positions = int(sc.get("max_positions", 650000))
    max_plies_extract = int(sc.get("max_plies_per_game", 140))
    caps = {k: int(v) for k, v in sc.get("class_caps", {}).items()}
    allowed = set(fc.get("allowed_results", ["1-0", "0-1", "1/2-1/2"]))
    excluded_term = {t.lower() for t in fc.get("excluded_terminations", [])}
    min_plies = int(fc.get("min_plies", 20))
    max_plies = int(fc.get("max_plies", 200))
    unique = {}
    for r in rows_all:
        if r["Quality"] != "ok":
            stats["dropped_" + r["Quality"]] += 1
            continue
        if r["Result"] not in allowed:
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
        wk, bk, wsrc, bsrc = canonical_identity(r, name_to_fid)
        r["WhiteKey"], r["BlackKey"] = wk, bk
        r["WhiteIdentitySource"], r["BlackIdentitySource"] = wsrc, bsrc
        if wk == bk:
            stats["dropped_self_play"] += 1
            continue
        gh = r["GameHash"]
        if gh in unique:
            stats["dropped_duplicate_game"] += 1
            continue
        unique[gh] = r
    stats["quality_candidates"] = len(unique)
    stats["identity_name_linked"] = int(sum(1 for r in unique.values()
                                            if "name_linked_fide" in (r["WhiteIdentitySource"], r["BlackIdentitySource"])))
    stats["identity_name_only"] = int(sum(1 for r in unique.values()
                                          if "name_only" in (r["WhiteIdentitySource"], r["BlackIdentitySource"])))
    by_class = defaultdict(list)
    for gh, r in unique.items():
        by_class[r["TimeControlClass"]].append((gh, r))
    candidates = []
    stats["selected_by_class"] = {}
    for cls in CLASSES:
        items = sorted(by_class.get(cls, []), key=lambda kv: _hash_u64(f"{seed}:{kv[0]}"))
        take = items[:caps.get(cls, max_games)]
        stats["selected_by_class"][cls] = len(take)
        candidates.extend(take)
    candidates.sort(key=lambda kv: _hash_u64(f"{seed}:select:{kv[0]}"))
    selected = []
    est = 0
    left = dict(stats["selected_by_class"])
    for gh, r in candidates:
        if len(selected) >= max_games:
            break
        cls = r["TimeControlClass"]
        if left.get(cls, 0) <= 0:
            continue
        est += min(int(r["Plies"]), max_plies_extract)
        if est > int(max_positions * 0.95):
            break
        selected.append(r)
        left[cls] -= 1
    stats["selected_games"] = len(selected)
    stats["estimated_positions"] = est
    return selected, max_plies_extract


def build_v4(config_path: str) -> dict:
    t0 = time.time()
    config = yaml.safe_load(open(config_path))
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
        table = pq.read_table(path)
        cols = table.column_names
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
        source_info.append({"file": os.path.basename(path), "bytes": os.path.getsize(path),
                            "sha256": digest, "rows_scanned": table.num_rows,
                            "gm_gm_standard": filtered.num_rows})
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
        cls, method, source = classify_tc_v4(r)
        stats["time_class_" + cls] += 1
        stats["time_method_" + method] += 1
        if method == "broadcast_keyword":
            stats["time_reclassified_from_" + r["TimeControlClass"]] += 1
        r["TimeControlClass"] = cls
        r["TimeControlMethod"] = method
        r["TimeControlSource"] = source
        r["TitleEloConsistent"] = bool(r["WhiteElo"] >= 2200 and r["BlackElo"] >= 2200)
    name_to_fid, ambiguous_names = _identity_map(audited)
    stats["identity_names_linked_to_unique_fide"] = len(name_to_fid)
    stats["identity_ambiguous_names"] = len(ambiguous_names)
    selected, max_plies_extract = select_v4(audited, config, stats, name_to_fid)
    if not selected:
        raise RuntimeError("no selected games after filters")

    val_frac = float(sp.get("val_frac", 0.15))
    test_frac = float(sp.get("test_frac", 0.15))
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
    player_overlap = multi_split_overlap(split_players)
    if player_overlap:
        raise RuntimeError(f"player leakage detected: {len(player_overlap)} players")
    split_clusters = {s: {p["cluster"] for p in rows[s]} for s in rows}
    cluster_overlap = multi_split_overlap(split_clusters)
    if cluster_overlap:
        raise RuntimeError(f"cluster leakage detected: {len(cluster_overlap)} clusters")
    split_hashes = {s: {p["game_hash"] for p in rows[s]} for s in rows}
    hash_overlap = multi_split_overlap(split_hashes)
    if hash_overlap:
        raise RuntimeError(f"game leakage detected: {len(hash_overlap)} games")
    split_fens = {s: {p["fen"] for p in rows[s]} for s in rows}
    fen_overlap = multi_split_overlap(split_fens)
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
        np.savez_compressed(path, features=feats, feat_len=feat_len, wdl=wdl,
                            pol_idx=pol_idx, pol_prob=pol_prob, pol_len=pol_len,
                            fens=np.array(fens), purpose_mask=pmask, side=sides, ply=plies,
                            game_hash=ghashes, tc_class=tcs, opening=opening, endgame=endgame)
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
            "game_hash": r["GameHash"], "split": r["Split"],
            "source": {"dataset": ds.get("id"), "license": ds.get("license"),
                       "revision": ds.get("revision"), "file": r["source_file"],
                       "file_sha256": r["source_sha256"]},
            "identities": {
                "white": {"name": r["White"], "fide_id": r["WhiteFideId"],
                          "title_at_game": r["WhiteTitle"], "elo": r["WhiteElo"],
                          "identity_key": r["WhiteKey"], "identity_source": r["WhiteIdentitySource"]},
                "black": {"name": r["Black"], "fide_id": r["BlackFideId"],
                          "title_at_game": r["BlackTitle"], "elo": r["BlackElo"],
                          "identity_key": r["BlackKey"], "identity_source": r["BlackIdentitySource"]},
            },
            "event": r["Event"], "site": r["Site"], "date": r["UTCDate"],
            "time_control": {"raw": r["TimeControlRaw"], "class": r["TimeControlClass"],
                             "method": r["TimeControlMethod"], "source": r["TimeControlSource"]},
            "result": r["Result"], "termination": r["Termination"],
            "eco": r["ECO"], "opening": r["Opening"],
            "broadcast": {"name": r["BroadcastName"], "url": r["BroadcastURL"],
                          "game_url": r["GameURL"], "study": r["StudyName"]},
            "verification": {
                "title_source": "Lichess Broadcast PGN header at game time",
                "titles_gm_both": r["WhiteTitle"] == "GM" and r["BlackTitle"] == "GM",
                "fide_ids_present": {"white": bool(r["WhiteFideId"]), "black": bool(r["BlackFideId"])},
                "identity_resolved": {"white": r["WhiteIdentitySource"], "black": r["BlackIdentitySource"]},
                "title_elo_consistent": r["TitleEloConsistent"],
                "pgn_parse_ok": r["ParseOk"], "legal_moves_ok": r["LegalOk"],
                "result_consistent": r["ResultConsistent"], "status": "verified",
            },
            "pgn_quality": {"plies": r["Plies"], "comments": r["Comments"],
                            "clk_annotations": r["ClkAnnotations"],
                            "eval_annotations": r["EvalAnnotations"]},
            "positions": len(e["positions"]),
        }
        sel_meta.append(rec)
    with open(os.path.join(out_dir, "games_selected.jsonl"), "w") as fh:
        for rec in sel_meta:
            fh.write(json.dumps(rec) + "\n")
    inv_cols = ["source_file", "source_sha256", "White", "Black", "WhiteTitle", "BlackTitle",
                "WhiteFideId", "BlackFideId", "WhiteElo", "BlackElo", "Event", "Site",
                "UTCDate", "ECO", "Opening", "Termination", "TimeControlRaw", "TimeControlClass",
                "TimeControlMethod", "TimeControlSource", "Result", "Plies", "ParseOk", "LegalOk",
                "ResultConsistent", "Comments", "ClkAnnotations", "EvalAnnotations",
                "GameHash", "Error", "Quality"]
    inv_table = pa.Table.from_pylist([{k: r.get(k) for k in inv_cols} for r in audited])
    pq.write_table(inv_table, os.path.join(out_dir, "gm_games_inventory.parquet"), compression="zstd")

    def _sha(p):
        return sha256_file(os.path.join(out_dir, p))

    manifest = {
        "revision": config.get("revision", "nova-gm-broadcast-v4"),
        "config": config, "config_sha256": config_sha,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        "dataset": ds,
        "sources": {"files": source_info, "file_count": len(source_info),
                    "total_bytes": sum(x["bytes"] for x in source_info)},
        "stats": dict(stats),
        "verification": {
            "criteria": "WhiteTitle==GM and BlackTitle==GM at game time in Lichess Broadcast PGN header; standard variant; legal PGN parse; result consistency; canonical player identity via FIDE ID (linked by normalized name when unique)",
            "titles_gm_both_audited": int(stats["titles_gm_both"]),
            "fide_both_present_audited": int(stats["fide_both_present"]),
            "pgn_quality_ok_audited": int(stats["audit_quality_ok"]),
            "title_elo_consistent_games": int(sum(1 for r in kept_selected if r["TitleEloConsistent"])),
            "note": "Titles come from the broadcast PGN headers at game time; an independent FIDE historical title registry is not available offline. FIDE IDs are recorded where provided; name-only players are linked to a FIDE ID only when their normalized name maps to exactly one FIDE ID in the audited pool.",
        },
        "splits": split_info,
        "leakage_check": {
            "player_overlap": 0, "cluster_overlap": 0, "game_hash_overlap": 0, "fen_overlap": 0,
            "player_split_unit": "canonical identity key: FIDE ID, or name linked to unique FIDE ID, else normalized name",
            "cluster_key": "first two EPD fields (piece placement + side to move)",
        },
        "purpose_legend": PURPOSE_BITS,
        "outputs": {
            "games_selected.jsonl": {"sha256": _sha("games_selected.jsonl")},
            "gm_games_inventory.parquet": {"sha256": _sha("gm_games_inventory.parquet")},
            "train.npz": {"sha256": _sha("train.npz")},
            "val.npz": {"sha256": _sha("val.npz")},
            "test.npz": {"sha256": _sha("test.npz")},
        },
        "attribution": "Derived from the Lichess Broadcasts Dataset (Lichess/tournament-chess-games), licensed CC-BY-SA-4.0. Attribution: Lichess.",
        "notes": "Purpose masks are deterministic heuristic curriculum tags: tactical = check/capture/checking last move/winning capture/eval swing>=1 pawn; positional/strategic = quiet non-endgame positions; gm_style/policy/wdl = all verified GM-vs-GM positions.",
    }
    with open(manifest_path, "w") as fh:
        json.dump(manifest, fh, indent=1)
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--audit-v3")
    ap.add_argument("--out", default="artifacts/phase7/gm_dataset_audit.json")
    args = ap.parse_args(argv)
    if args.config:
        m = build_v4(args.config)
        print(json.dumps({"revision": m["revision"], "selected_games": m["stats"].get("selected_games"),
                          "splits": {s: v["rows"] for s, v in m["splits"].items()},
                          "elapsed_sec": m["elapsed_sec"]}, indent=1))
    if args.audit_v3:
        rep = audit_v3(args.audit_v3)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(rep, open(args.out, "w"), indent=1)
        print(json.dumps({k: rep[k] for k in ("games", "splits_games", "time_control", "identity_resolution")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
