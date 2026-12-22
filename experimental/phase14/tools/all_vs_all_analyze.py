#!/usr/bin/env python3
"""Final statistics, protocol audit and reports for the Phase 14 all-vs-all tournament.

Reads the completed tournament records under the data directory, computes the
Bradley-Terry leaderboard, paired-opening pairwise statistics with Holm-Bonferroni
correction, bootstrap confidence intervals and adaptive-extension summaries, then
writes STATISTICS.json, RANKING.csv, PAIRWISE_MATRIX.csv, PAIRWISE_COMPARISONS.csv,
PROTOCOL_AUDIT.json, FINAL_REPORT.md and the HTML report.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import re
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import chess
import yaml

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experimental.phase14.tools import tournament_stats as ts  # noqa: E402


def parse_result_white_score(result) -> float | None:
    """Parse a PGN result score pair (e.g. a win for white, draw) into white's score."""
    if not isinstance(result, str):
        return None
    parts = result.split("-")
    if len(parts) != 2 or not all(re.fullmatch(r"\d+(?:/\d+)?", p) for p in parts):
        return None
    left, right = Fraction(parts[0]), Fraction(parts[1])
    if left + right != 1:
        return None
    return float(left)

RELEASE_STABLE_MODEL = ROOT / "release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13"
STABLE_MODEL_SHA256 = "bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4"
MAIA2_RESULTS = ROOT / "artifacts/phase14/maia2_rapid_2000/RESULTS.csv"
NEW_ARTIFACT_DIRS = ["all_vs_all", "all_vs_all_smoke", "all_vs_all_e2e_smoke",
                     "all_vs_all_e2e_smoke2", "all_vs_all_quick100"]
REPO_HTML_REPORT = ROOT / "reports/phase14_all_vs_all.html"


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj) -> None:
    atomic_write_text(path, json.dumps(obj, indent=1) + "\n")


def digest_tree(root: Path, exclude_rel_prefixes: list[str] | None = None) -> dict:
    exclude = exclude_rel_prefixes or []
    h = hashlib.sha256()
    n = 0
    total = 0
    root = root.resolve()
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel_root = p.relative_to(root).as_posix()
        if any(rel_root == e or rel_root.startswith(e + "/") for e in exclude):
            continue
        rel = str(p.relative_to(ROOT))
        size = p.stat().st_size
        digest = sha256_file(p)
        h.update(f"{rel}\t{size}\t{digest}\n".encode())
        n += 1
        total += size
    return {"sha256": h.hexdigest(), "files": n, "bytes": total}


def load_config(config_path: Path) -> tuple[dict, str]:
    text = config_path.read_text()
    config = yaml.safe_load(text)
    return config, hashlib.sha256(text.encode()).hexdigest()


def load_index(data_dir: Path) -> list[dict]:
    path = data_dir / "statistics/games_index.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def load_pairing_files(data_dir: Path, config: dict) -> dict[str, dict]:
    out = {}
    for p in config.get("pairings", []):
        path = data_dir / "matches" / p["pairing_dir"] / "pairing.json"
        if path.exists():
            out[p["pairing_id"]] = json.loads(path.read_text())
    return out


def model_meta_from_config(config: dict) -> dict:
    meta = {}
    for m in config["models"]:
        meta[m["model_id"]] = {
            "eligibility": m.get("eligibility", ""),
            "arch": m.get("arch", ""),
            "sha256": m.get("sha256", ""),
            "nnue_path": m.get("nnue_path", ""),
            "parameter_count": m.get("parameter_count"),
            "expected_eval_cp": m.get("expected_eval_cp"),
        }
    return meta


def compute_statistics(games: list[dict], config: dict, model_meta: dict,
                       openings_count: int, provisional: bool,
                       pairings_info: dict | None = None) -> dict:
    model_ids = [m["model_id"] for m in config["models"]]
    stats_cfg = config["statistics"]
    alpha = float(stats_cfg["alpha"])
    seed = int(stats_cfg["bootstrap_seed"])
    resamples = int(stats_cfg["bootstrap_resamples_pairwise"])
    bt_resamples = int(stats_cfg["bootstrap_resamples_bradley_terry"])
    overall = ts.overall_model_stats(games, model_ids)
    bt = ts.bradley_terry_ratings(games, model_ids, openings=openings_count)
    boot = ts.bootstrap_bradley_terry(
        games, model_ids, resamples=bt_resamples, seed=seed,
        openings=openings_count, alpha=alpha,
    )
    tables = ts.build_pairwise_tables(
        games, model_ids, resamples=resamples, seed=seed, alpha=alpha,
        openings=openings_count,
    )
    beats: dict[str, list[str]] = {m: [] for m in model_ids}
    loses: dict[str, list[str]] = {m: [] for m in model_ids}
    for entry in tables["pairs"].values():
        if entry.get("games") and entry.get("significant_after_holm") and entry.get("stronger"):
            s = entry["stronger"]
            o = entry["model_b"] if s == entry["model_a"] else entry["model_a"]
            beats[s].append(o)
            loses[o].append(s)
    leaderboard = []
    for mid in model_ids:
        o = overall[mid]
        ci = boot["ci95"][mid]
        wci = ts.wilson_interval(o["points"], o["games"])
        leaderboard.append({
            "model_id": mid,
            "eligibility": model_meta[mid]["eligibility"],
            "arch": model_meta[mid]["arch"],
            "games": o["games"],
            "wins": o["wins"],
            "draws": o["draws"],
            "losses": o["losses"],
            "points": o["points"],
            "score_pct": o["score_pct"],
            "score_ci95_low": wci[0] * 100.0,
            "score_ci95_high": wci[1] * 100.0,
            "white_score_pct": o["white_score_pct"],
            "black_score_pct": o["black_score_pct"],
            "win_rate_pct": o["win_rate_pct"],
            "draw_rate_pct": o["draw_rate_pct"],
            "avg_plies": o["avg_plies"],
            "avg_game_duration_s": o["avg_game_duration_s"],
            "avg_thinking_ms_per_move": o["avg_thinking_ms_per_move"],
            "avg_nodes_per_move": o["avg_nodes_per_move"],
            "illegal_moves": o["illegal_moves"],
            "crashes": o["crashes"],
            "time_forfeits": o["time_forfeits"],
            "elo": bt["ratings"][mid],
            "elo_ci95_low": ci[0],
            "elo_ci95_high": ci[1],
            "bounded_low": mid in bt["bounded_low"],
            "bounded_high": mid in bt["bounded_high"],
            "significantly_beats": sorted(beats[mid]),
            "significantly_loses_to": sorted(loses[mid]),
            "indistinguishable_from": sorted(
                other for other in model_ids
                if other != mid and other not in beats[mid] and other not in loses[mid]
            ),
        })
    leaderboard.sort(key=lambda r: (-r["elo"], -r["points"], r["model_id"]))
    for rank, row in enumerate(leaderboard, 1):
        row["rank"] = rank
    top = leaderboard[0]["model_id"] if leaderboard else None
    established = bool(top and len(beats[top]) == len(model_ids) - 1)
    top_group = [r["model_id"] for r in leaderboard
                 if top is not None and (r["model_id"] == top or r["model_id"] not in beats[top])]
    # top_group means: models the leader does NOT significantly beat.
    clean_rows = [r for r in leaderboard if r["eligibility"] == "CLEAN"]
    extensions = {}
    if pairings_info:
        for pid, p in sorted(pairings_info.items()):
            dec = p.get("extension_decision") or {}
            extensions[pid] = {
                "pairing_id": pid,
                "model_a": p.get("model_a"),
                "model_b": p.get("model_b"),
                "extended": p.get("extended"),
                "games_planned": p.get("games_planned"),
                "games_completed": p.get("games_completed"),
                "reason": dec.get("reason"),
                "reasons": dec.get("reasons", []),
            }
    out = {
        "schema_version": 1,
        "provisional": provisional,
        "generated_utc": utc_now(),
        "games_completed": len(games),
        "models": model_ids,
        "overall": overall,
        "bradley_terry": {
            "ratings": bt["ratings"],
            "ci95": boot["ci95"],
            "converged": bt["converged"],
            "bounded_low": bt["bounded_low"],
            "bounded_high": bt["bounded_high"],
        },
        "leaderboard": leaderboard,
        "pairwise": tables["pairs"],
        "holm": tables["holm"],
        "score_matrix": tables["score_matrix"],
        "wdl_matrix": tables["wdl_matrix"],
        "elo_matrix": tables["elo_matrix"],
        "ranking_summary": {
            "observed_strongest": top,
            "statistically_established_best": established,
            "leader_beats_significantly": sorted(beats.get(top, [])) if top else [],
            "top_group_not_significantly_beaten_by_leader": top_group,
            "strongest_clean": clean_rows[0]["model_id"] if clean_rows else None,
            "weakest_valid": leaderboard[-1]["model_id"] if leaderboard else None,
            "observed_rank_note": (
                "Observed rank is ordered by Bradley-Terry Elo; it is not a claim of "
                "statistical superiority unless the pairwise comparison is significant "
                "after Holm-Bonferroni correction."
            ),
        },
        "extensions": extensions,
        "methods": {
            "rating_model": "Bradley-Terry (MM), mean-centred Elo, draws = half point",
            "confidence": "opening-cluster bootstrap percentile 95% CI (Bradley-Terry)",
            "score_ci": "Wilson 95% interval on score percentage",
            "pairwise_test": "paired-opening cluster z-test, Holm-Bonferroni corrected",
            "bootstrap_resamples_pairwise": resamples,
            "bootstrap_resamples_bradley_terry": bt_resamples,
            "bootstrap_seed": seed,
            "alpha": alpha,
            "multiple_comparison": stats_cfg.get("multiple_comparison", "holm_bonferroni"),
            "openings_count": openings_count,
        },
    }
    return out


def _pair_lookup(pairs: dict, a: str, b: str) -> dict | None:
    return pairs.get(f"{a}|{b}") or pairs.get(f"{b}|{a}")


def run_audit(data_dir: Path, config: dict, cfg_sha: str, manifest: dict, state: dict,
              games_index: list[dict], pairings: dict[str, dict], baseline: dict,
              openings: list[dict]) -> dict:
    checks: dict[str, dict] = {}
    failures: list[str] = []

    def check(name: str, ok: bool, details=None) -> None:
        checks[name] = {"ok": bool(ok), "details": details if details is not None else {}}
        if not ok:
            failures.append(name)

    # 1. state completed
    status = state.get("status")
    check("tournament_completed", status == "completed",
          {"status": status, "completed_utc": state.get("completed_utc")})

    # 2. config hash consistency
    manifest_cfg_sha = manifest.get("config_sha256")
    state_cfg_sha = state.get("config_sha256")
    check("config_hash", cfg_sha == manifest_cfg_sha == state_cfg_sha,
          {"file": cfg_sha, "manifest": manifest_cfg_sha, "state": state_cfg_sha})

    # 3. engine binary + per-game engine identity
    engine_path = ROOT / config["engine"]["binary"]
    engine_sha_disk = sha256_file(engine_path) if engine_path.exists() else None
    engine_sha_cfg = config["engine"]["binary_sha256"]
    index_engine_ok = all(
        g.get("game_path") for g in games_index
    )

    # 4. openings bank
    openings_path = data_dir / config["openings"]["file"]
    openings_sha = sha256_file(openings_path) if openings_path.exists() else None
    base_idx = list(config["openings"]["base_opening_indices"])
    ext_idx = list(config["openings"]["extension_opening_indices"])
    by_pairing_idx = config["openings"].get("base_opening_indices_by_pairing") or {}
    bank_range = set(range(len(openings)))
    if by_pairing_idx:
        pairing_ids = {p["pairing_id"] for p in config.get("pairings", [])}
        all_base = [oi for p in config.get("pairings", [])
                    for oi in by_pairing_idx.get(p["pairing_id"], [])]
        bank_ok = (
            openings_sha == config["openings"]["sha256"]
            and set(by_pairing_idx) == pairing_ids
            and all(len(v) > 0 for v in by_pairing_idx.values())
            and set(all_base + ext_idx).issubset(bank_range)
            and set(all_base).isdisjoint(ext_idx)
        )
        bank_details = {
            "file_sha256": openings_sha, "expected": config["openings"]["sha256"],
            "openings": len(openings), "base": len(all_base),
            "base_unique": len(set(all_base)), "extension": len(ext_idx),
        }
    else:
        bank_ok = (
            openings_sha == config["openings"]["sha256"]
            and set(base_idx + ext_idx) == bank_range
            and set(base_idx).isdisjoint(ext_idx)
            and len(base_idx) == len(ext_idx)
        )
        bank_details = {
            "file_sha256": openings_sha, "expected": config["openings"]["sha256"],
            "openings": len(openings), "base": len(base_idx), "extension": len(ext_idx),
        }
    check("openings_bank", bank_ok, bank_details)

    # 5. model integrity (immutable checkpoints still match manifest/config)
    model_meta = model_meta_from_config(config)
    model_rows = []
    models_ok = True
    for mid, meta in model_meta.items():
        p = ROOT / meta["nnue_path"]
        disk_sha = sha256_file(p) if p.exists() else None
        ok = disk_sha == meta["sha256"]
        models_ok = models_ok and ok
        model_rows.append({"model_id": mid, "sha256": meta["sha256"], "disk_sha256": disk_sha,
                          "ok": ok, "eligibility": meta["eligibility"]})
    discovered_ids = {m.get("model_id") for m in manifest.get("all_discovered_models", [])}
    registered = set(manifest.get("registered_models", []))
    check("model_integrity",
          models_ok and set(model_meta).issubset(discovered_ids)
          and set(model_meta).issubset(registered),
          {"models": model_rows, "registered": sorted(registered),
           "discovered": len(discovered_ids)})
    check("engine_binary",
          engine_sha_disk == engine_sha_cfg
          and manifest.get("engine", {}).get("binary_sha256") == engine_sha_cfg
          and index_engine_ok,
          {"disk_sha256": engine_sha_disk, "config_sha256": engine_sha_cfg})

    # 6. pairing coverage
    model_ids = list(model_meta)
    expected_pairs = set()
    for i in range(len(model_ids)):
        for j in range(i + 1, len(model_ids)):
            expected_pairs.add(frozenset((model_ids[i], model_ids[j])))
    cfg_pairs = [p for p in config.get("pairings", [])]
    seen_pairs = set()
    pair_coverage_errors = []
    for p in cfg_pairs:
        key = frozenset((p["model_a"], p["model_b"]))
        if key in seen_pairs:
            pair_coverage_errors.append(f"duplicate pairing {p['pairing_id']}")
        seen_pairs.add(key)
        pf = pairings.get(p["pairing_id"])
        if pf is None:
            pair_coverage_errors.append(f"missing pairing.json for {p['pairing_id']}")
            continue
        if pf.get("status") != "completed":
            pair_coverage_errors.append(f"{p['pairing_id']} status={pf.get('status')}")
        if {pf.get("model_a"), pf.get("model_b")} != {p["model_a"], p["model_b"]}:
            pair_coverage_errors.append(f"{p['pairing_id']} model mismatch")
    check("pairing_coverage",
          len(cfg_pairs) == len(model_ids) * (len(model_ids) - 1) // 2
          and seen_pairs == expected_pairs and not pair_coverage_errors,
          {"pairings_expected": len(expected_pairs), "pairings_config": len(cfg_pairs),
           "errors": pair_coverage_errors})

    # 7. games protocol, identity, PGNs, duplication
    by_pairing: dict[str, list[dict]] = {}
    for g in games_index:
        by_pairing.setdefault(g["pairing_id"], []).append(g)
    game_ids = [g["game_id"] for g in games_index]
    duplicates = len(game_ids) - len(set(game_ids))
    protocol_errors: list[str] = []
    pgn_errors: list[str] = []
    identity_errors: list[str] = []
    tc_errors: list[str] = []
    pgn_files_checked = 0
    game_files_checked = 0
    base_set = set(base_idx)
    ext_set = set(ext_idx)
    for p in cfg_pairs:
        pid = p["pairing_id"]
        pf = pairings.get(pid) or {}
        games = by_pairing.get(pid, [])
        extended = bool(pf.get("extended"))
        pair_base_idx = by_pairing_idx.get(pid, base_idx) if by_pairing_idx else base_idx
        expected_base = [(oi, tag) for oi in pair_base_idx for tag in ("wA", "wB")]
        expected_ext = [(oi, tag) for oi in ext_idx for tag in ("wA", "wB")] if extended else []
        got = [(g["opening_idx"], g.get("color_tag")) for g in games]
        if sorted(got) != sorted(expected_base + expected_ext) or len(got) != len(set(got)):
            protocol_errors.append(
                f"{pid}: got {len(got)} games, expected {len(expected_base) + len(expected_ext)}"
            )
        if any((g["opening_idx"] in ext_set) for g in games) and not extended:
            protocol_errors.append(f"{pid}: extension games present but pairing not extended")
        for g in games:
            if g["model_a"] != p["model_a"] or g["model_b"] != p["model_b"]:
                protocol_errors.append(f"{g['game_id']}: model mismatch vs pairing")
            white_is_a = g["white_is_a"]
            if g["white"] != (g["model_a"] if white_is_a else g["model_b"]):
                protocol_errors.append(f"{g['game_id']}: white/model_a mismatch")
            if g["color_tag"] != ("wA" if white_is_a else "wB"):
                protocol_errors.append(f"{g['game_id']}: color_tag mismatch")
            white_score = parse_result_white_score(g.get("result"))
            try:
                board = chess.Board(g["fen_final"])
                outcome = board.outcome(claim_draw=False)
            except Exception:
                outcome = None
            winner = g.get("winner")
            color_scores = {chess.COLOR_NAMES[chess.WHITE]: 1.0,
                            chess.COLOR_NAMES[chess.BLACK]: 0.0}
            if outcome is not None and outcome.winner is not None:
                expected_white = 1.0 if outcome.winner == chess.WHITE else 0.0
            elif winner is None:
                expected_white = 0.5
            elif winner in color_scores:
                expected_white = color_scores[winner]
            elif winner == g["white"]:
                expected_white = 1.0
            elif winner == g["black"]:
                expected_white = 0.0
            else:
                loser = (g.get("time_forfeit_by") or g.get("illegal_by")
                         or g.get("crash_by") or g.get("failed_model_id"))
                if loser in (g["white"], g["black"]):
                    expected_white = 0.0 if loser == g["white"] else 1.0
                else:
                    expected_white = None
            score_a = g.get("score_a")
            if white_score is None:
                expected_a = None
            else:
                expected_a = white_score if white_is_a else 1.0 - white_score
            if (white_score is None or expected_white is None or score_a is None
                    or abs(white_score - expected_white) > 1e-9
                    or abs(float(score_a) - expected_a) > 1e-9):
                protocol_errors.append(f"{g['game_id']}: bad result {g['result']}")
            if int(g.get("plies", 0)) > int(config["time_control"]["max_plies"]):
                protocol_errors.append(f"{g['game_id']}: plies exceed max_plies")
            if g.get("illegal_by") or g.get("crash_by") or g.get("failed_model_id"):
                protocol_errors.append(f"{g['game_id']}: illegal/crash/failed_model recorded")
            gpath = data_dir / g["game_path"]
            if not gpath.exists():
                protocol_errors.append(f"{g['game_id']}: missing game file")
            else:
                game_files_checked += 1
                try:
                    rec = json.loads(gpath.read_text())
                except Exception as exc:
                    protocol_errors.append(f"{g['game_id']}: unreadable game file: {exc}")
                    rec = None
                if rec is not None:
                    if rec.get("config_sha256") != cfg_sha:
                        identity_errors.append(f"{g['game_id']}: config hash mismatch")
                    if rec.get("time_control") != config["time_control"]:
                        tc_errors.append(f"{g['game_id']}: time_control mismatch")
                    ident = rec.get("identity") or {}
                    tol = int(config["engine"]["identity_verification"]["tolerance_cp"])
                    for color in ("white", "black"):
                        mid = rec.get(color)
                        if ident.get(f"{color}_model_sha256") != model_meta[mid]["sha256"]:
                            identity_errors.append(f"{g['game_id']}: {color} model sha mismatch")
                        if ident.get(f"{color}_engine_sha256") != engine_sha_cfg:
                            identity_errors.append(f"{g['game_id']}: {color} engine sha mismatch")
                        ec = ident.get(f"{color}_eval_cp_engine")
                        ex = ident.get(f"{color}_eval_cp_expected")
                        if ec is None or ex is None or abs(int(ec) - int(ex)) > tol:
                            identity_errors.append(f"{g['game_id']}: {color} eval identity mismatch")
                    if rec.get("engine", {}).get("binary_sha256") != engine_sha_cfg:
                        identity_errors.append(f"{g['game_id']}: game engine sha mismatch")
            ppath = data_dir / g["pgn_path"]
            if not ppath.exists():
                pgn_errors.append(f"{g['game_id']}: missing pgn")
            else:
                pgn_files_checked += 1
                text = ppath.read_text()
                if f'[Result "{g["result"]}"]' not in text:
                    pgn_errors.append(f"{g['game_id']}: PGN Result mismatch")
                if f'[White "{g["white"]}"]' not in text or f'[Black "{g["black"]}"]' not in text:
                    pgn_errors.append(f"{g['game_id']}: PGN players mismatch")
                if "1." not in text:
                    pgn_errors.append(f"{g['game_id']}: PGN has no moves")
    check("games_protocol", not protocol_errors,
          {"games_completed": len(games_index), "duplicate_game_ids": duplicates,
           "game_files_checked": game_files_checked, "errors": protocol_errors[:50],
           "error_count": len(protocol_errors)})
    check("model_identity_per_game", not identity_errors,
          {"checked": game_files_checked, "errors": identity_errors[:50],
           "error_count": len(identity_errors)})
    check("pgn_collection", not pgn_errors and pgn_files_checked == len(games_index),
          {"checked": pgn_files_checked, "errors": pgn_errors[:50],
           "error_count": len(pgn_errors)})
    check("duplicate_games", duplicates == 0, {"duplicates": duplicates})
    check("search_fairness_config", not tc_errors
          and config["tournament"].get("settings_identical_all_candidates") is True
          and config["engine"]["uci_options"].get("Threads") == 1,
          {"time_control": config["time_control"],
           "uci_options": config["engine"]["uci_options"],
           "errors": tc_errors[:20], "error_count": len(tc_errors)})

    # 8. adaptive extension rule verification
    ext_cfg = config["adaptive_extension"]
    ext_errors = []
    ext_summary = {"enabled": bool(ext_cfg.get("enabled")), "extended_pairings": 0}
    if ext_cfg.get("enabled"):
        for p in cfg_pairs:
            pid = p["pairing_id"]
            pf = pairings.get(pid) or {}
            base_games = [g for g in by_pairing.get(pid, []) if g["opening_idx"] in base_set]
            if len(base_games) != len(base_idx) * 2:
                ext_errors.append(f"{pid}: base games {len(base_games)}")
                continue
            dec = ts.evaluate_extension(
                base_games, p["model_a"], p["model_b"],
                resamples=int(ext_cfg["bootstrap_resamples"]),
                seed=int(ext_cfg["bootstrap_seed"]),
                abs_elo_below=float(ext_cfg["trigger_abs_elo_below"]),
                ci_width_above=float(ext_cfg["trigger_elo_ci_width_above"]),
            )
            recorded = pf.get("extension_decision") or {}
            if bool(pf.get("extended")) != bool(dec["extend"]):
                ext_errors.append(
                    f"{pid}: recorded extended={pf.get('extended')} vs rule={dec['extend']}"
                )
            elif sorted(recorded.get("reasons") or []) != sorted(dec["reasons"]):
                ext_errors.append(f"{pid}: recorded reasons differ from re-evaluation")
            if pf.get("extended"):
                ext_summary["extended_pairings"] += 1
    check("adaptive_extensions", not ext_errors,
          {"extended_pairings": ext_summary["extended_pairings"],
           "total_pairings": len(cfg_pairs), "errors": ext_errors[:50],
           "error_count": len(ext_errors),
           "rule": {k: ext_cfg.get(k) for k in (
               "trigger_ci_includes_zero", "trigger_abs_elo_below",
               "trigger_elo_ci_width_above", "bootstrap_seed", "alpha")}})

    # 9. results CSV consistency
    rpath = data_dir / "statistics/RESULTS.csv"
    ppath_csv = data_dir / "statistics/PAIRINGS.csv"
    results_rows = 0
    pairings_csv_ok = False
    if rpath.exists():
        with open(rpath, newline="") as f:
            results_rows = sum(1 for _ in csv.DictReader(f))
    if ppath_csv.exists():
        with open(ppath_csv, newline="") as f:
            rows = list(csv.DictReader(f))
        pairings_csv_ok = len(rows) == len(cfg_pairs) and all(
            r.get("status") == "completed" for r in rows
        )
    corrupt_detected = state.get("corrupt_records") or []
    incomplete = state.get("incomplete_games") or []
    check("csv_consistency",
          results_rows == len(games_index) and pairings_csv_ok and not corrupt_detected,
          {"results_rows": results_rows, "index_rows": len(games_index),
           "pairings_csv_ok": pairings_csv_ok,
           "corrupt_records": len(corrupt_detected),
           "incomplete_attempts_not_counted": len(incomplete),
           "failed_games": state.get("counts", {}).get("games_failed")})

    # 10. preservation baseline (historical artifacts untouched)
    release_now = digest_tree(ROOT / "release")
    backup_now = digest_tree(ROOT / "backup")
    phase14_excluded = baseline.get("artifacts_phase14_excluded") or NEW_ARTIFACT_DIRS
    phase14_now = digest_tree(ROOT / "artifacts/phase14", exclude_rel_prefixes=phase14_excluded)
    stable_now = sha256_file(RELEASE_STABLE_MODEL) if RELEASE_STABLE_MODEL.exists() else None
    maia_now = sha256_file(MAIA2_RESULTS) if MAIA2_RESULTS.exists() else None
    git_head_now = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True
    ).stdout.strip()
    pres_details = {
        "release": {"baseline": baseline.get("release"), "now": release_now},
        "backup": {"baseline": baseline.get("backup"), "now": backup_now},
        "artifacts_phase14_existing": {
            "baseline": baseline.get("artifacts_phase14_existing"), "now": phase14_now,
        },
        "stable_model_sha256": {"baseline": baseline.get("stable_model_sha256"),
                                "now": stable_now},
        "maia2_benchmark_results_sha256": {
            "baseline": baseline.get("maia2_benchmark_results_sha256"), "now": maia_now,
        },
        "git_head": {"baseline": baseline.get("git_head"), "now": git_head_now},
    }
    preserved = (
        release_now == baseline.get("release")
        and backup_now == baseline.get("backup")
        and phase14_now == baseline.get("artifacts_phase14_existing")
        and stable_now == baseline.get("stable_model_sha256") == STABLE_MODEL_SHA256
        and maia_now == baseline.get("maia2_benchmark_results_sha256")
    )
    check("preservation", preserved, pres_details)

    passed = not failures
    return {
        "schema_version": 1,
        "generated_utc": utc_now(),
        "data_dir": str(data_dir.relative_to(ROOT)) if data_dir.is_relative_to(ROOT) else str(data_dir),
        "passed": passed,
        "checks": checks,
        "failures": failures,
        "summary": {
            "tournament_status": status,
            "models_registered": len(model_ids),
            "pairings": len(cfg_pairs),
            "games_completed": len(games_index),
            "extended_pairings": ext_summary["extended_pairings"],
            "models": model_rows,
            "preservation": pres_details,
        },
    }


def write_outputs(data_dir: Path, stats: dict, audit: dict, config: dict,
                  manifest: dict, provisional: bool) -> dict[str, str]:
    written: dict[str, str] = {}
    stats_dir = data_dir / "statistics"
    reports_dir = data_dir / "reports"
    inventory_dir = data_dir / "inventory"

    def emit(path: Path, text: str) -> None:
        atomic_write_text(path, text)
        try:
            written[str(path.relative_to(ROOT))] = sha256_file(path)
        except ValueError:
            written[str(path)] = sha256_file(path)

    # Statistics
    stats_text = json.dumps(stats, indent=1) + "\n"
    if not provisional:
        emit(stats_dir / "STATISTICS.json", stats_text)
        emit(data_dir / "STATISTICS.json", stats_text)
    else:
        emit(stats_dir / "STATISTICS_provisional.json", stats_text)

    # Ranking CSV
    lb_cols = [
        "rank", "model_id", "eligibility", "arch", "games", "wins", "draws", "losses",
        "points", "score_pct", "score_ci95_low", "score_ci95_high", "white_score_pct",
        "black_score_pct", "win_rate_pct", "draw_rate_pct", "avg_plies",
        "avg_game_duration_s", "avg_thinking_ms_per_move", "avg_nodes_per_move",
        "illegal_moves", "crashes", "time_forfeits", "elo", "elo_ci95_low",
        "elo_ci95_high", "bounded_low", "bounded_high", "significantly_beats",
        "significantly_loses_to", "indistinguishable_from",
    ]
    ranking_csv = _csv_text(lb_cols, [
        _row_for_csv(r, lb_cols) for r in stats["leaderboard"]
    ])
    if not provisional:
        emit(data_dir / "RANKING.csv", ranking_csv)
        emit(stats_dir / "RANKING.csv", ranking_csv)
    else:
        emit(reports_dir / "RANKING_provisional.csv", ranking_csv)

    # Pairwise matrix (score % from row model's perspective)
    models = stats["models"]
    matrix_rows = []
    for a in models:
        row = {"model_id": a}
        for b in models:
            if a == b:
                row[b] = ""
            else:
                v = stats["score_matrix"].get(a, {}).get(b)
                row[b] = "" if v is None else f"{v:.1f}"
        matrix_rows.append(row)
    matrix_csv = _csv_text(["model_id"] + models, matrix_rows)
    if not provisional:
        emit(data_dir / "PAIRWISE_MATRIX.csv", matrix_csv)
        emit(stats_dir / "PAIRWISE_MATRIX.csv", matrix_csv)
    else:
        emit(reports_dir / "PAIRWISE_MATRIX_provisional.csv", matrix_csv)

    # Long-format pairwise comparisons
    pair_cols = [
        "key", "model_a", "model_b", "games", "wins_a", "draws", "losses_a", "points_a",
        "score_pct_a", "score_diff", "score_diff_ci95_low", "score_diff_ci95_high",
        "elo_diff", "elo_diff_ci95_low", "elo_diff_ci95_high", "p_value", "z", "p_holm",
        "significant_after_holm", "stronger", "white_score_pct_a", "black_score_pct_a",
        "avg_move_ms_a", "avg_move_ms_b", "avg_nodes_per_move_a", "avg_nodes_per_move_b",
    ]
    pair_rows = []
    for key, e in stats["pairwise"].items():
        a = e["model_a"]
        sc = e.get("search_cost") or {}
        pair_rows.append({
            "key": key, "model_a": a, "model_b": e["model_b"], "games": e["games"],
            "wins_a": e["wins_a"], "draws": e["draws"], "losses_a": e["losses_a"],
            "points_a": e["points_a"], "score_pct_a": e["score_pct_a"],
            "score_diff": e["score_diff"],
            "score_diff_ci95_low": (e.get("score_diff_ci95") or [None, None])[0],
            "score_diff_ci95_high": (e.get("score_diff_ci95") or [None, None])[1],
            "elo_diff": e["elo_diff"],
            "elo_diff_ci95_low": (e.get("elo_diff_ci95") or [None, None])[0],
            "elo_diff_ci95_high": (e.get("elo_diff_ci95") or [None, None])[1],
            "p_value": e.get("p_value"), "z": e.get("z"), "p_holm": e.get("p_holm"),
            "significant_after_holm": e.get("significant_after_holm"),
            "stronger": e.get("stronger"),
            "white_score_pct_a": ((e.get("white") or {}).get(a) or {}).get("score_pct"),
            "black_score_pct_a": ((e.get("black") or {}).get(a) or {}).get("score_pct"),
            "avg_move_ms_a": (sc.get(a) or {}).get("avg_move_ms"),
            "avg_move_ms_b": (sc.get(e["model_b"]) or {}).get("avg_move_ms"),
            "avg_nodes_per_move_a": (sc.get(a) or {}).get("avg_nodes_per_move"),
            "avg_nodes_per_move_b": (sc.get(e["model_b"]) or {}).get("avg_nodes_per_move"),
        })
    pair_csv = _csv_text(pair_cols, [_row_for_csv(r, pair_cols) for r in pair_rows])
    if not provisional:
        emit(data_dir / "PAIRWISE_COMPARISONS.csv", pair_csv)
        emit(stats_dir / "PAIRWISE_COMPARISONS.csv", pair_csv)
    else:
        emit(reports_dir / "PAIRWISE_COMPARISONS_provisional.csv", pair_csv)

    # Top-level copies required by the protocol
    for src_name, dst_name in [
        ("inventory/MODEL_INVENTORY.csv", "MODEL_INVENTORY.csv"),
        ("inventory/MODEL_MANIFEST.json", "MODEL_MANIFEST.json"),
        ("statistics/RESULTS.csv", "RESULTS.csv"),
        ("statistics/PAIRINGS.csv", "PAIRINGS.csv"),
    ]:
        src = data_dir / src_name
        if src.exists() and (not provisional or dst_name in ("MODEL_INVENTORY.csv", "MODEL_MANIFEST.json")):
            emit(data_dir / dst_name, src.read_text())

    # Protocol audit
    audit_text = json.dumps(audit, indent=1) + "\n"
    if not provisional:
        emit(data_dir / "PROTOCOL_AUDIT.json", audit_text)
        emit(reports_dir / "PROTOCOL_AUDIT.json", audit_text)
    else:
        emit(reports_dir / "PROTOCOL_AUDIT_provisional.json", audit_text)

    # Final report (Markdown + HTML)
    md = render_markdown(stats, audit, config, manifest, provisional)
    html_text = render_html(stats, audit, config, manifest, provisional)
    if not provisional:
        emit(data_dir / "FINAL_REPORT.md", md)
        emit(reports_dir / "FINAL_REPORT.md", md)
        emit(reports_dir / "FINAL_REPORT.html", html_text)
        if data_dir.resolve() == (ROOT / "artifacts/phase14/all_vs_all").resolve():
            emit(REPO_HTML_REPORT, html_text)
    else:
        emit(reports_dir / "FINAL_REPORT_provisional.md", md)
    return written


def _row_for_csv(row: dict, cols: list[str]) -> dict:
    out = {}
    for c in cols:
        v = row.get(c)
        if isinstance(v, list):
            v = ";".join(str(x) for x in v)
        elif isinstance(v, bool):
            v = "true" if v else "false"
        elif isinstance(v, float):
            v = round(v, 3)
        out[c] = "" if v is None else v
    return out


def _csv_text(cols: list[str], rows: list[dict]) -> str:
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") for c in cols})
    return buf.getvalue()


def _fmt(v, digits=1):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _ranking_table_md(stats: dict) -> list[str]:
    lines = [
        "| Rank | Model | Eligibility | Score % | Elo | Elo 95% CI | W-D-L | Games | "
        "White % | Black % | Avg ms/move | Avg nodes/move | Significantly beats |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in stats["leaderboard"]:
        beats = ", ".join(r["significantly_beats"]) or "none"
        lines.append(
            f"| {r['rank']} | {r['model_id']} | {r['eligibility']} | {_fmt(r['score_pct'])} "
            f"| {_fmt(r['elo'])} | [{_fmt(r['elo_ci95_low'])}, {_fmt(r['elo_ci95_high'])}] "
            f"| {r['wins']}-{r['draws']}-{r['losses']} | {r['games']} "
            f"| {_fmt(r['white_score_pct'])} | {_fmt(r['black_score_pct'])} "
            f"| {_fmt(r['avg_thinking_ms_per_move'])} | {_fmt(r['avg_nodes_per_move'], 0)} "
            f"| {beats} |"
        )
    return lines


def _matrix_table_md(stats: dict) -> list[str]:
    models = stats["models"]
    short = {m: m for m in models}
    lines = ["| Model | " + " | ".join(short[m] for m in models) + " |",
             "|---|" + "---|" * len(models)]
    for a in models:
        cells = []
        for b in models:
            if a == b:
                cells.append("—")
            else:
                v = stats["score_matrix"].get(a, {}).get(b)
                cells.append(_fmt(v))
        lines.append(f"| {a} | " + " | ".join(cells) + " |")
    return lines


def render_markdown(stats: dict, audit: dict, config: dict, manifest: dict,
                    provisional: bool) -> str:
    rs = stats["ranking_summary"]
    lb = stats["leaderboard"]
    by_id = {r["model_id"]: r for r in lb}
    status = "TOURNAMENT_COMPLETE" if (not provisional and audit["passed"]) else (
        "TOURNAMENT_COMPLETE_WITH_LIMITATIONS" if not provisional else "TOURNAMENT_IN_PROGRESS"
    )
    lines = [
        "# NovaZero Phase 14 — All-vs-All Tournament Report",
        "",
        f"- Status: **{status}**",
        f"- Generated: {stats['generated_utc']}",
        f"- Data directory: `{audit.get('data_dir')}`",
        f"- Games completed: {stats['games_completed']}",
        f"- Models: {len(stats['models'])}; pairings: {audit['summary']['pairings']} "
        f"(extended: {audit['summary']['extended_pairings']})",
        f"- Engine: `{config['engine']['binary']}` (sha256 `{config['engine']['binary_sha256']}`)",
        f"- Config sha256: `{manifest.get('config_sha256')}`; openings sha256: "
        f"`{config['openings']['sha256']}`",
        f"- Time control: {config['time_control']['label']} (initial {config['time_control']['initial_ms']} ms, "
        f"increment {config['time_control']['increment_ms']} ms, soft_fraction "
        f"{config['time_control']['soft_fraction']}, soft_min_ms {config['time_control']['soft_min_ms']}, "
        f"max_plies {config['time_control']['max_plies']})",
        "",
        "## Headline results",
        "",
        f"- Overall strongest (observed rank 1 by Bradley-Terry Elo): **{rs['observed_strongest']}**",
        f"- Statistically established as best (significant after Holm-Bonferroni against every "
        f"other model): **{'yes' if rs['statistically_established_best'] else 'no'}**",
        "- Models not significantly beaten by the leader: "
        + ", ".join(rs["top_group_not_significantly_beaten_by_leader"]),
        f"- Strongest CLEAN candidate: **{rs['strongest_clean']}**",
        f"- Weakest valid candidate: **{rs['weakest_valid']}**",
        "",
        "Observed rank is a point estimate ordered by Elo. Statistical significance comes from "
        "the paired-opening cluster z-test with Holm-Bonferroni correction across all "
        f"{len(stats['pairwise'])} pairings (alpha = {stats['methods']['alpha']}); top-group "
        "members are statistically indistinguishable from the leader at that level.",
        "",
        "## Final ranking",
        "",
    ]
    lines += _ranking_table_md(stats)
    lines += [
        "",
        "Score % 95% intervals are Wilson intervals; Elo 95% intervals are opening-cluster "
        f"bootstrap percentile intervals ({stats['methods']['bootstrap_resamples_bradley_terry']} "
        f"resamples, seed {stats['methods']['bootstrap_seed']}).",
        "",
        "## Pairwise score matrix (% from row model's perspective)",
        "",
    ]
    lines += _matrix_table_md(stats)
    lines += ["", "## Statistical significance", ""]
    for key, e in sorted(stats["pairwise"].items()):
        ci = e.get("elo_diff_ci95") or [None, None]
        lines.append(
            f"- {e['model_a']} vs {e['model_b']}: {e['games']} games, "
            f"W-D-L {e['wins_a']}-{e['draws']}-{e['losses_a']}, score {_fmt(e['score_pct_a'])}%, "
            f"Elo diff {_fmt(e['elo_diff'])} [{_fmt(ci[0])}, {_fmt(ci[1])}], "
            f"p={_fmt(e.get('p_value'), 4)}, p_holm={_fmt(e.get('p_holm'), 4)}, "
            f"significant={e.get('significant_after_holm')}, stronger={e.get('stronger')}"
        )
    lines += [
        "",
        "## Leaderboard interpretation",
        "",
    ]
    for r in lb:
        ind = ", ".join(r["indistinguishable_from"]) or "none"
        lines.append(
            f"- {r['model_id']} ({r['eligibility']}): rank {r['rank']}, Elo {_fmt(r['elo'])} "
            f"[{_fmt(r['elo_ci95_low'])}, {_fmt(r['elo_ci95_high'])}], "
            f"score {_fmt(r['score_pct'])}% (Wilson 95% [{_fmt(r['score_ci95_low'])}, "
            f"{_fmt(r['score_ci95_high'])}]), significantly beats: "
            f"{', '.join(r['significantly_beats']) or 'none'}; indistinguishable from: {ind}"
        )
    if stats.get("extensions"):
        lines += ["", "## Adaptive extensions", "",
                  f"Extended pairings: {sum(1 for e in stats['extensions'].values() if e['extended'])} "
                  f"of {len(stats['extensions'])} (100 base games, +100 extension games when the "
                  "pre-registered rule fires: score-diff CI includes 0, |Elo diff| < 35 or Elo CI "
                  "width > 100).", "",
                  "| Pairing | A | B | Extended | Games | Reason |",
                  "|---|---|---|---|---|---|"]
        for pid, e in sorted(stats["extensions"].items()):
            lines.append(
                f"| {pid} | {e['model_a']} | {e['model_b']} | {e['extended']} "
                f"| {e['games_completed']}/{e['games_planned']} | {e.get('reason') or ''} |"
            )
    lines += ["", "## Search fairness and cost", "",
              "Every game used the same engine binary, UCI options "
              f"({config['engine']['uci_options']}), time control and stopping policy. "
              "Per-model search cost:", "",
              "| Model | Avg thinking ms/move | Avg nodes/move | Illegal | Crashes | Time forfeits |",
              "|---|---|---|---|---|---|"]
    for r in lb:
        lines.append(
            f"| {r['model_id']} | {_fmt(r['avg_thinking_ms_per_move'])} | "
            f"{_fmt(r['avg_nodes_per_move'], 0)} | {r['illegal_moves']} | {r['crashes']} | "
            f"{r['time_forfeits']} |"
        )
    lines += ["", "## Protocol audit", "",
              f"Passed: **{audit['passed']}**; failures: {', '.join(audit['failures']) or 'none'}.",
              "", "| Check | Result |", "|---|---|"]
    for name, c in audit["checks"].items():
        lines.append(f"| {name} | {'PASS' if c['ok'] else 'FAIL'} |")
    pres = audit["summary"]["preservation"]
    lines += ["", "### Preservation", "",
              f"- `release/` digest: baseline `{pres['release']['baseline']['sha256']}` vs now "
              f"`{pres['release']['now']['sha256']}`",
              f"- `backup/` digest: baseline `{pres['backup']['baseline']['sha256']}` vs now "
              f"`{pres['backup']['now']['sha256']}`",
              f"- `artifacts/phase14/` (excluding all_vs_all*): baseline "
              f"`{pres['artifacts_phase14_existing']['baseline']['sha256']}` vs now "
              f"`{pres['artifacts_phase14_existing']['now']['sha256']}`",
              f"- Stable model `release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13`: "
              f"`{pres['stable_model_sha256']['now']}` (expected `{STABLE_MODEL_SHA256}`)",
              f"- Maia-2 Rapid 2000 `RESULTS.csv`: baseline "
              f"`{pres['maia2_benchmark_results_sha256']['baseline']}` vs now "
              f"`{pres['maia2_benchmark_results_sha256']['now']}`",
              "",
              "## Artifacts", "",
              "- `MODEL_INVENTORY.csv`, `MODEL_MANIFEST.json` — complete Phase 14 model inventory",
              "- `PAIRINGS.csv`, `RESULTS.csv` — pairing schedule and per-game results",
              "- `RANKING.csv`, `PAIRWISE_MATRIX.csv`, `PAIRWISE_COMPARISONS.csv` — final ranking and head-to-head records",
              "- `STATISTICS.json`, `PROTOCOL_AUDIT.json`, `FINAL_REPORT.md`, `FINAL_REPORT.html`",
              "- `pgn/` — complete PGN collection; `games/` — full game records; `events/` — event log",
              "",
              "## Live local chess arena", "",
              "Start with `npm start` (or the ML AI Code preview) in the repository root; the arena "
              "serves on port 3000, reads this data directory and exposes SSE at `/api/events`. "
              "Controls: Start, Pause, Resume, Stop; tabs: Live arena, Leaderboard, Compare, Games, Models.",
              ""]
    if provisional:
        lines += ["## Provisional notice", "",
                  "This run was generated before the tournament completed; results are provisional.", ""]
    return "\n".join(lines) + "\n"


def render_html(stats: dict, audit: dict, config: dict, manifest: dict,
                provisional: bool) -> str:
    esc = html.escape
    rs = stats["ranking_summary"]
    lb = stats["leaderboard"]
    status = "TOURNAMENT_COMPLETE" if (not provisional and audit["passed"]) else (
        "TOURNAMENT_COMPLETE_WITH_LIMITATIONS" if not provisional else "TOURNAMENT_IN_PROGRESS"
    )
    rows = []
    for r in lb:
        rows.append(
            "<tr>"
            f"<td>{r['rank']}</td><td><code>{esc(r['model_id'])}</code></td>"
            f"<td>{esc(r['eligibility'])}</td><td>{esc(r['arch'])}</td>"
            f"<td>{_fmt(r['score_pct'])}</td>"
            f"<td>{_fmt(r['elo'])}</td>"
            f"<td>[{_fmt(r['elo_ci95_low'])}, {_fmt(r['elo_ci95_high'])}]</td>"
            f"<td>{r['wins']}-{r['draws']}-{r['losses']}</td><td>{r['games']}</td>"
            f"<td>{_fmt(r['white_score_pct'])}</td><td>{_fmt(r['black_score_pct'])}</td>"
            f"<td>{_fmt(r['avg_thinking_ms_per_move'])}</td>"
            f"<td>{_fmt(r['avg_nodes_per_move'], 0)}</td>"
            f"<td>{esc(', '.join(r['significantly_beats']) or 'none')}</td>"
            "</tr>"
        )
    models = stats["models"]
    mhead = "".join(f"<th>{esc(m)}</th>" for m in models)
    mrows = []
    for a in models:
        cells = []
        for b in models:
            if a == b:
                cells.append("<td>—</td>")
            else:
                cells.append(f"<td>{_fmt(stats['score_matrix'].get(a, {}).get(b))}</td>")
        mrows.append(f"<tr><th>{esc(a)}</th>{''.join(cells)}</tr>")
    prow = []
    for key, e in sorted(stats["pairwise"].items()):
        ci = e.get("elo_diff_ci95") or [None, None]
        prow.append(
            "<tr>"
            f"<td><code>{esc(e['model_a'])}</code></td><td><code>{esc(e['model_b'])}</code></td>"
            f"<td>{e['games']}</td><td>{e['wins_a']}-{e['draws']}-{e['losses_a']}</td>"
            f"<td>{_fmt(e['score_pct_a'])}</td><td>{_fmt(e['elo_diff'])}</td>"
            f"<td>[{_fmt(ci[0])}, {_fmt(ci[1])}]</td>"
            f"<td>{_fmt(e.get('p_value'), 4)}</td><td>{_fmt(e.get('p_holm'), 4)}</td>"
            f"<td>{'yes' if e.get('significant_after_holm') else 'no'}</td>"
            f"<td>{esc(str(e.get('stronger') or '—'))}</td>"
            "</tr>"
        )
    arows = []
    for name, c in audit["checks"].items():
        arows.append(
            f"<tr><td>{esc(name)}</td>"
            f"<td class=\"{'ok' if c['ok'] else 'bad'}\">{'PASS' if c['ok'] else 'FAIL'}</td></tr>"
        )
    pres = audit["summary"]["preservation"]
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NovaZero Phase 14 — All-vs-All Tournament Report</title>
<style>
body {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif; margin: 0; padding: 24px;
  background: #0f1115; color: #e6e8ec; }}
h1, h2 {{ margin: 0.6em 0 0.3em; }}
h1 {{ font-size: 1.5rem; }}
h2 {{ font-size: 1.1rem; color: #9ecbff; }}
p, li {{ line-height: 1.5; }}
code {{ color: #ffd479; }}
.wrap {{ max-width: 1200px; margin: 0 auto; }}
.cards {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 12px 0; }}
.card {{ background: #1a1e26; border: 1px solid #2b323d; border-radius: 8px; padding: 10px 14px;
  min-width: 180px; }}
.card .k {{ font-size: 0.75rem; color: #9aa4b2; text-transform: uppercase; letter-spacing: .04em; }}
.card .v {{ font-size: 1.05rem; margin-top: 2px; }}
.scroll {{ overflow-x: auto; }}
table {{ border-collapse: collapse; width: 100%; font-size: 0.85rem; margin: 8px 0 16px; }}
th, td {{ border: 1px solid #2b323d; padding: 4px 6px; text-align: right; white-space: nowrap; }}
th {{ background: #1a1e26; }}
td:first-child, th:first-child {{ text-align: left; }}
.ok {{ color: #6ee7a8; }} .bad {{ color: #ff8080; }}
.note {{ color: #9aa4b2; font-size: 0.85rem; }}
</style>
</head>
<body><div class="wrap">
<h1>NovaZero Phase 14 — All-vs-All Tournament</h1>
<p>Status: <strong>{esc(status)}</strong> · generated {esc(stats['generated_utc'])} ·
games {stats['games_completed']} · models {len(models)} ·
pairings {audit['summary']['pairings']} (extended {audit['summary']['extended_pairings']})</p>
<div class="cards">
<div class="card"><div class="k">Observed strongest</div><div class="v"><code>{esc(str(rs['observed_strongest']))}</code></div></div>
<div class="card"><div class="k">Statistically established best</div><div class="v">{'yes' if rs['statistically_established_best'] else 'no'}</div></div>
<div class="card"><div class="k">Strongest CLEAN</div><div class="v"><code>{esc(str(rs['strongest_clean']))}</code></div></div>
<div class="card"><div class="k">Weakest valid</div><div class="v"><code>{esc(str(rs['weakest_valid']))}</code></div></div>
</div>
<p class="note">Not significantly beaten by the leader: {esc(', '.join(rs['top_group_not_significantly_beaten_by_leader']))}.
Observed rank is ordered by Bradley-Terry Elo and is not a claim of statistical superiority
without a significant paired-opening test after Holm-Bonferroni correction (alpha {stats['methods']['alpha']}).</p>
<h2>Final ranking</h2>
<div class="scroll"><table>
<tr><th>Rank</th><th>Model</th><th>Eligibility</th><th>Arch</th><th>Score %</th><th>Elo</th>
<th>Elo 95% CI</th><th>W-D-L</th><th>Games</th><th>White %</th><th>Black %</th>
<th>Avg ms/move</th><th>Avg nodes/move</th><th>Significantly beats</th></tr>
{''.join(rows)}
</table></div>
<h2>Pairwise score matrix (% from row model's perspective)</h2>
<div class="scroll"><table>
<tr><th>Model</th>{mhead}</tr>
{''.join(mrows)}
</table></div>
<h2>Pairwise comparisons</h2>
<div class="scroll"><table>
<tr><th>Model A</th><th>Model B</th><th>Games</th><th>W-D-L (A)</th><th>Score % A</th>
<th>Elo diff</th><th>Elo diff 95% CI</th><th>p</th><th>p_holm</th><th>Significant</th><th>Stronger</th></tr>
{''.join(prow)}
</table></div>
<h2>Protocol audit</h2>
<div class="scroll"><table><tr><th>Check</th><th>Result</th></tr>
{''.join(arows)}
</table></div>
<p class="note">Preservation: release digest {esc(pres['release']['now']['sha256'])} ·
backup digest {esc(pres['backup']['now']['sha256'])} ·
artifacts/phase14 digest {esc(pres['artifacts_phase14_existing']['now']['sha256'])} ·
stable model {esc(str(pres['stable_model_sha256']['now']))}</p>
<h2>Files</h2>
<ul>
<li><code>artifacts/phase14/all_vs_all/RANKING.csv</code>, <code>PAIRWISE_MATRIX.csv</code>, <code>PAIRWISE_COMPARISONS.csv</code></li>
<li><code>artifacts/phase14/all_vs_all/STATISTICS.json</code>, <code>PROTOCOL_AUDIT.json</code>, <code>FINAL_REPORT.md</code></li>
<li><code>artifacts/phase14/all_vs_all/pgn/</code>, <code>games/</code>, <code>events/</code></li>
</ul>
<p class="note">Live local arena: run <code>npm start</code> in the repository root and open port 3000
(or the ML AI Code preview). The arena reads this data directory and streams events over SSE at <code>/api/events</code>.</p>
</div></body></html>
"""


def analyze(data_dir: Path, config_path: Path, allow_incomplete: bool = False) -> dict:
    data_dir = data_dir.resolve()
    config, cfg_sha = load_config(config_path)
    state_path = data_dir / "tournament_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    manifest_path = data_dir / "inventory/MODEL_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    baseline_path = data_dir / "preservation_baseline.json"
    baseline = json.loads(baseline_path.read_text()) if baseline_path.exists() else {}
    openings_path = data_dir / config["openings"]["file"]
    openings = json.loads(openings_path.read_text()) if openings_path.exists() else []
    games = load_index(data_dir)
    pairings = load_pairing_files(data_dir, config)
    model_meta = model_meta_from_config(config)

    complete = state.get("status") == "completed" and all(
        (pairings.get(p["pairing_id"]) or {}).get("status") == "completed"
        for p in config.get("pairings", [])
    )
    if not complete and not allow_incomplete:
        raise SystemExit(
            f"Tournament is not complete (status={state.get('status')!r}); "
            "rerun with --allow-incomplete for a provisional analysis."
        )
    provisional = not complete
    by_pairing_idx = config["openings"].get("base_opening_indices_by_pairing")
    if by_pairing_idx:
        used_openings = set(config["openings"]["extension_opening_indices"])
        for idx_list in by_pairing_idx.values():
            used_openings.update(idx_list)
        openings_count = len(used_openings)
    else:
        openings_count = len(openings)
    stats = compute_statistics(games, config, model_meta, openings_count, provisional,
                               pairings_info=pairings)
    audit = run_audit(data_dir, config, cfg_sha, manifest, state, games, pairings,
                      baseline, openings)
    written = write_outputs(data_dir, stats, audit, config, manifest, provisional)
    return {"provisional": provisional, "stats": stats, "audit": audit, "written": written}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=str(ROOT / "artifacts/phase14/all_vs_all"))
    ap.add_argument("--config", default=None,
                    help="tournament_config.yaml (default: <data-dir>/configs/tournament_config.yaml)")
    ap.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args(argv)
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    config_path = Path(args.config) if args.config else data_dir / "configs/tournament_config.yaml"
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    result = analyze(data_dir, config_path, allow_incomplete=args.allow_incomplete)
    stats = result["stats"]
    audit = result["audit"]
    rs = stats["ranking_summary"]
    print(f"provisional={result['provisional']} audit_passed={audit['passed']} "
          f"games={stats['games_completed']} pairings={audit['summary']['pairings']} "
          f"extended={audit['summary']['extended_pairings']}")
    print(f"observed_strongest={rs['observed_strongest']} "
          f"established_best={rs['statistically_established_best']} "
          f"strongest_clean={rs['strongest_clean']} weakest={rs['weakest_valid']}")
    if audit["failures"]:
        print("audit failures:", ", ".join(audit["failures"]))
    for row in stats["leaderboard"]:
        print(f"  #{row['rank']} {row['model_id']:<30} {row['eligibility']:<18} "
              f"score={row['score_pct']:.1f}% elo={row['elo']:.1f} "
              f"[{row['elo_ci95_low']:.1f}, {row['elo_ci95_high']:.1f}] "
              f"W-D-L={row['wins']}-{row['draws']}-{row['losses']}")
    print(f"written files: {len(result['written'])}")
    return 0 if (audit["passed"] or result["provisional"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
