"""Tests for the Phase 13 completion work: corrected match runner and opening banks."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import chess
import chess.pgn

REPO = Path(__file__).resolve().parents[1]
ENGINE = REPO / "experimental/phase13/engine/nz13"
HYBRID_MODEL = REPO / "artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13"
STOCKFISH = REPO / "tools/stockfish/stockfish/stockfish-linux-x86-64-universal"

FAKE_UCI = r'''
import os, sys
import chess

log_path = os.environ.get("FAKE_LOG", "")
repeat = os.environ.get("FAKE_REPEAT") == "1"
illegal = os.environ.get("FAKE_ILLEGAL") == "1"
script = ["g1f3", "g8f6", "f3g1", "f6g8"]
options = {}

def out(s):
    sys.stdout.write(s + "\n")
    sys.stdout.flush()

def parse_position(cmd):
    toks = cmd.split()
    if toks[1] == "startpos":
        board = chess.Board()
        rest = toks[2:]
    else:
        fi = toks.index("fen")
        mi = toks.index("moves") if "moves" in toks else len(toks)
        board = chess.Board(" ".join(toks[fi + 1:mi]))
        rest = toks[mi:]
    moves = rest[1:] if rest and rest[0] == "moves" else []
    for u in moves:
        board.push_uci(u)
    return board, moves

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    if log_path:
        with open(log_path, "a") as fh:
            fh.write(line + "\n")
    if line == "uci":
        out("id name FakeUCI 1.0")
        out("id author tests")
        out("option name Hash type spin default 16 min 1 max 1024")
        out("option name Threads type spin default 1 min 1 max 1")
        out("uciok")
    elif line.startswith("setoption "):
        toks = line.split()
        if "name" in toks and "value" in toks:
            ni, vi = toks.index("name"), toks.index("value")
            options[" ".join(toks[ni + 1:vi])] = " ".join(toks[vi + 1:])
    elif line == "isready":
        out("readyok")
    elif line == "ucinewgame":
        pass
    elif line.startswith("position "):
        pass
    elif line.startswith("go"):
        if illegal:
            out("bestmove e9e9")
            continue
        board, moves = parse_position(last_position)
        if repeat:
            # derive scripted move from current position using legal-move matching
            legal = {m.uci(): m for m in board.legal_moves}
            seq = ["g1f3", "g8f6", "f3g1", "f6g8"]
            cand = seq[len(moves) % 4]
            mv = legal.get(cand)
            if mv is None:
                mv = sorted(legal.values(), key=lambda m: m.uci())[0]
            out(f"bestmove {mv.uci()}")
        else:
            mv = sorted(board.legal_moves, key=lambda m: m.uci())[0]
            out(f"bestmove {mv.uci()}")
    elif line == "quit":
        break
    if line.startswith("position "):
        last_position = line
'''


def _run_match(tmp_path: Path, extra: list[str]) -> dict:
    out = tmp_path / "match.json"
    cmd = [sys.executable, "-m", "experimental.phase13.tools.match_v2",
           "--out", str(out), "--workers", "1", "--games", "2", "--seed", "1",
           "--tc", "nodes:1", "--max-plies", "60"] + extra
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads(out.read_text())


def test_opening_banks_legal_and_unique():
    from experimental.phase13.tools.match_v2 import opening_bank, validate_openings
    m = opening_bank("maia50")
    d = opening_bank("phase13_100")
    assert len(m) == 50
    assert len(d) == 100
    validate_openings(m)
    validate_openings(d)
    assert len(set(tuple(o) for o in d)) == 100


def test_initial_position_command_history():
    from experimental.phase13.tools.match_v2 import START_FEN, initial_position_command
    assert initial_position_command(START_FEN, []) == "position startpos"
    assert initial_position_command(START_FEN, ["e2e4", "e7e5"]) == "position startpos moves e2e4 e7e5"
    fen = "k7/8/8/8/8/8/4P3/K7 w - - 0 1"
    assert initial_position_command(fen, ["e2e4"]) == f"position fen {fen} moves e2e4"


def test_profile_elo_ci_boundaries_and_symmetry():
    from experimental.phase13.tools.match_v2 import profile_elo_ci
    a = profile_elo_ci(200, 0, 0)
    b = profile_elo_ci(0, 0, 200)
    assert a["ci95_high"] is None and a["ci95_low"] == 806.2
    assert b["ci95_low"] is None and b["ci95_high"] == -806.2
    assert a["ci95_low"] > 600.0  # far wider/lower than a naive normal approximation
    d = profile_elo_ci(60, 40, 60)
    assert d["elo"] == 0.0
    assert d["ci95_low"] < d["elo"] < d["ci95_high"]
    e = profile_elo_ci(70, 40, 50)
    f = profile_elo_ci(50, 40, 70)
    assert e["elo"] == -f["elo"]
    assert e["ci95_low"] == -f["ci95_high"]
    assert e["ci95_high"] == -f["ci95_low"]
    assert profile_elo_ci(0, 100, 0)["ci95_low"] < 0 < profile_elo_ci(0, 100, 0)["ci95_high"]


def test_match_runner_preserves_history_and_detects_repetition(tmp_path):
    fake = tmp_path / "fake_uci.py"
    fake.write_text(FAKE_UCI)
    bank = tmp_path / "openings.json"
    bank.write_text(json.dumps([[]]))
    tdir = tmp_path / "transcripts"
    out_pgn = tmp_path / "games.pgn"
    env_logs = str(tmp_path / "cand_positions.log")
    summary = _run_match(tmp_path, [
        "--candidate-cmd", f"{sys.executable} {fake}",
        "--candidate-env", f"FAKE_REPEAT=1;FAKE_LOG={env_logs}",
        "--opponent-cmd", f"{sys.executable} {fake}",
        "--opponent-env", "FAKE_REPEAT=1",
        "--openings", str(bank),
        "--transcript-dir", str(tdir),
        "--pgn", str(out_pgn),
    ])
    assert summary["protocol"] == "phase13_corrected_v1"
    assert summary["games"] == 2
    for rec in summary["records"]:
        assert rec["termination"] == "threefold_repetition", rec
        assert rec["result"] == "1/2-1/2"
        assert rec["score"] == 0.5
        assert rec["moves"] == ["g1f3", "g8f6", "f3g1", "f6g8"] * 2, rec["moves"]
    # fake engine saw the full growing history in every position command
    log_lines = Path(env_logs).read_text().splitlines()
    positions = [l for l in log_lines if l.startswith("position ")]
    seq = ["g1f3", "g8f6", "f3g1", "f6g8"] * 2
    expected_prefixes = [0, 2, 4, 6, 1, 3, 5, 7]
    assert len(positions) == len(expected_prefixes)
    for line, k in zip(positions, expected_prefixes):
        want = "position startpos" if k == 0 else "position startpos moves " + " ".join(seq[:k])
        assert line == want, (line, want)
    # transcript written once per line (no duplicated stale reads)
    tlogs = sorted(tdir.glob("*.uci.log"))
    assert len(tlogs) == 4
    for p in tlogs:
        lines = p.read_text().splitlines()
        sends = [l for l in lines if l.startswith(">> ")]
        assert sends.count(">> position startpos") <= 1
        for i in range(1, len(sends)):
            assert sends[i] != sends[i - 1] or sends[i] == ">> isready"
    # PGN replays legally
    games = []
    with open(out_pgn) as fh:
        while True:
            g = chess.pgn.read_game(fh)
            if g is None:
                break
            b = g.board()
            for mv in g.mainline_moves():
                assert mv in b.legal_moves
                b.push(mv)
            games.append(g)
    assert len(games) == 2
    assert all(g.headers["Result"] == "1/2-1/2" for g in games)


def test_match_runner_options_and_two_sided_forfeits(tmp_path):
    fake = tmp_path / "fake_uci.py"
    fake.write_text(FAKE_UCI)
    bank = tmp_path / "openings.json"
    bank.write_text(json.dumps([[]]))
    # accepted options recorded
    s = _run_match(tmp_path, [
        "--candidate-cmd", f"{sys.executable} {fake}",
        "--candidate-option", "Hash=32",
        "--candidate-option", "Threads=1",
        "--opponent-cmd", f"{sys.executable} {fake}",
        "--openings", str(bank),
    ])
    assert s["candidate_meta"]["accepted_options"] == [
        {"name": "Hash", "value": "32"}, {"name": "Threads", "value": "1"}]
    assert s["candidate_meta"]["options"]["Hash"]["min"] == "1"
    assert s["candidate_meta"]["options"]["Hash"]["max"] == "1024"
    assert s["candidate_forfeits"] == 0 and s["opponent_forfeits"] == 0
    # unsupported option -> candidate startup forfeit in both colors, opponent wins
    out2 = tmp_path / "m2.json"
    r = subprocess.run([sys.executable, "-m", "experimental.phase13.tools.match_v2",
                        "--candidate-cmd", f"{sys.executable} {fake}",
                        "--candidate-option", "NoSuchOption=1",
                        "--opponent-cmd", f"{sys.executable} {fake}",
                        "--openings", str(bank), "--games", "2", "--workers", "1",
                        "--tc", "nodes:1", "--out", str(out2)], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    s2 = json.loads(out2.read_text())
    assert s2["candidate_forfeits"] == 2
    assert s2["wins"] == 0 and s2["score"] == 0.0
    for rec in s2["records"]:
        assert rec["termination"].startswith("startup_error:candidate:")
        assert rec["result"] == ("0-1" if rec["candidate_white"] else "1-0")
    # opponent illegal move -> candidate wins in both colors
    s3 = _run_match(tmp_path, [
        "--candidate-cmd", f"{sys.executable} {fake}",
        "--opponent-cmd", f"{sys.executable} {fake}",
        "--opponent-env", "FAKE_ILLEGAL=1",
        "--openings", str(bank),
    ])
    assert s3["candidate_forfeits"] == 0 and s3["opponent_forfeits"] == 2
    assert s3["wins"] == 2 and s3["score"] == 1.0
    for rec in s3["records"]:
        assert rec["termination"].startswith("illegal_move:opponent:")
        assert rec["result"] == ("1-0" if rec["candidate_white"] else "0-1")


def test_analysis_helpers_and_categories():
    from experimental.phase13.tools.analysis13 import (
        summarize_losses, paired_bootstrap, endgame_category, tactical_category,
    )
    s = summarize_losses([0, 0, 10, 50, 100, 250, 400])
    assert s["n"] == 7
    assert s["median_cp_loss"] == 50
    assert s["blunder_count_gt_200"] == 2
    assert s["p95_cp_loss"] >= s["p90_cp_loss"] >= s["median_cp_loss"]
    d = paired_bootstrap([1, 2, 3, 4], [2, 2, 3, 5], seed=1, n_boot=200)
    assert d["mean_diff_a_minus_b"] == -0.5
    assert d["mean_diff_ci95"][0] <= d["mean_diff_a_minus_b"] <= d["mean_diff_ci95"][1]
    b = chess.Board("8/5pk1/4p3/8/8/4P3/5PK1/8 w - - 0 1")
    assert endgame_category(b, 2) == "pawn_ending"
    tb = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    assert tactical_category(tb, 2, 600) == "tactical_endgame"
    qb = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    assert tactical_category(qb, 0, 300) == "quiet"
    assert tactical_category(qb, 0, 500) == "tactical"


def test_maia_config_phase13_series_and_checkpoint_hash():
    import hashlib
    import yaml
    cfg = yaml.safe_load((REPO / "configs/maia_bench.yaml").read_text())
    series = {s["series"]: s for s in cfg["matches"]}
    assert "phase13_candidate" in series
    s = series["phase13_candidate"]
    assert s["games"] == 100 and s["movetime_ms"] == 100 and s["max_plies"] == 120
    assert s["maia_levels"] == [1100, 1300, 1500]
    assert s["nova_command"] == ["experimental/phase13/engine/nz13"]
    assert (REPO / s["nova_env"]["NZ13_EVALFILE"]).exists()
    h = hashlib.sha256((REPO / s["nova_env"]["NZ13_EVALFILE"]).read_bytes()).hexdigest()
    assert h == s["checkpoint_sha256"]
    cfg_maia = yaml.safe_load((REPO / "configs/maia_bench.yaml").read_text())
    assert len(cfg_maia["matches"]) >= 4


def test_policy_game_level_split_has_no_game_leakage():
    import numpy as np
    from experimental.phase13.tools.policy13 import game_split
    game_id = np.array([10, 10, 11, 12, 12, 12, 13, 14, 15, 16, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25])
    labels = game_split(game_id, seed=1313)
    assert set(labels) == {"train", "val", "test"}
    by_game = {}
    for g, lab in zip(game_id, labels):
        by_game.setdefault(int(g), set()).add(lab)
    assert all(len(v) == 1 for v in by_game.values())


def test_train_config_endgame_weight():
    import yaml
    from experimental.phase13.tools.train_hkp import DEFAULT_CONFIG
    assert DEFAULT_CONFIG["endgame_weight"] == 1.0
    cfg = yaml.safe_load((REPO / "configs/phase13_completion_hyb_h128_ew3.yaml").read_text())
    assert cfg["endgame_weight"] == 3.0 and cfg["variants"] == "exp_hyb_h128_ew3"


def test_real_uci_engines_option_parsing_and_hash_option():
    from experimental.phase13.tools.match_v2 import EngineProcess
    sf = EngineProcess([str(STOCKFISH)], {}, None)
    try:
        info = sf.handshake([("UCI_LimitStrength", "true"), ("UCI_Elo", "1320"),
                             ("Threads", "1"), ("Hash", "16")])
    finally:
        sf.close(None)
    assert info["name"].startswith("Stockfish")
    elo = info["options"]["UCI_Elo"]
    assert elo["min"] == "1320" and elo["max"] == "3190"
    assert len(info["accepted_options"]) == 4
    import os
    env = {"NZ13_EVALFILE": str(HYBRID_MODEL)}
    nz = EngineProcess([str(ENGINE)], env, None)
    try:
        ni = nz.handshake([("Hash", "32")])
        nz.send("position startpos moves g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8")
        nz.send("go nodes 100")
        bm = nz.wait_for(lambda s: s.startswith("bestmove "), 10)
    finally:
        nz.close(None)
    assert ni["accepted_options"] == [{"name": "Hash", "value": "32"}]
    assert bm.startswith("bestmove ")


FAKE_BASE = r'''#!/usr/bin/env python3
import os, sys
log_path = os.environ.get("FAKE_BASE_LOG", "")
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    if log_path:
        with open(log_path, "a") as fh:
            fh.write(line + "\n")
    if line == "uci":
        print("id name FakeBase 1.0", flush=True)
        print("uciok", flush=True)
    elif line == "isready":
        print("readyok", flush=True)
    elif line.startswith("go"):
        print("bestmove e2e4", flush=True)
    elif line == "quit":
        break
'''


def _run_wrapper(tmp_path: Path, mode: str, go_cmd: str) -> list[str]:
    fake = tmp_path / "fake_base.py"
    fake.write_text(FAKE_BASE)
    fake.chmod(0o755)
    log = tmp_path / f"go_{mode}.log"
    cmd = [sys.executable, str(REPO / "experimental/phase13/tools/policy_wrapper.py"),
           "--base-engine", str(fake), "--mode", mode, "--k", "4",
           "--policy", str(REPO / "artifacts/phase13/completion/policy/policy_net.npz"),
           "--evalfile", str(HYBRID_MODEL)]
    env = dict(**__import__("os").environ, FAKE_BASE_LOG=str(log))
    inp = "uci\nisready\nposition startpos\n" + go_cmd + "\nquit\n"
    r = subprocess.run(cmd, input=inp, capture_output=True, text=True, env=env, cwd=REPO)
    assert r.returncode == 0, r.stderr
    lines = log.read_text().splitlines()
    return [x for x in lines if x.startswith("go")]


def test_policy_wrapper_search_restricts_and_strips_searchmoves(tmp_path):
    search = _run_wrapper(tmp_path, "search", "go nodes 100 searchmoves e2e4")
    assert len(search) == 1
    toks = search[0].split()
    assert toks.count("searchmoves") == 1
    moves = toks[toks.index("searchmoves") + 1:]
    assert len(moves) == 4
    legal = {m.uci() for m in chess.Board().legal_moves}
    assert all(m in legal for m in moves)
    order = _run_wrapper(tmp_path, "order", "go nodes 100")
    toks = order[0].split()
    assert len(toks[toks.index("searchmoves") + 1:]) == 20
    plain = _run_wrapper(tmp_path, "plain", "go nodes 100")
    assert plain == ["go nodes 100"]


def test_engine_honors_searchmoves_restriction():
    env = dict(**__import__("os").environ, NZ13_EVALFILE=str(HYBRID_MODEL))
    r = subprocess.run(
        [str(ENGINE)], input="uci\nisready\nposition startpos moves e2e4 e7e5\n"
                            "go nodes 100 searchmoves g1f3\nquit\n",
        capture_output=True, text=True, env=env, timeout=20)
    assert r.returncode == 0, r.stderr
    assert "bestmove g1f3" in r.stdout


def test_maia_report_colour_percentages():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "maia_report", REPO / "benchmarks/maia/maia_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = []
    for i in range(50):
        for color in ("white", "black"):
            if color == "white":
                s = 1.0 if i < 49 else 0.5
            else:
                s = 1.0 if i < 48 else 0.5 if i == 48 else 0.0
            rows.append({
                "series": "phase13_candidate", "novazero_version": "v",
                "maia_level": "1100", "game": str(len(rows) + 1),
                "opening": "0", "nova_color": color,
                "white": "a", "black": "b", "result": "1-0" if s == 1 else "1/2-1/2",
                "score_nova": str(s), "termination": "natural", "plies": "60",
                "nova_mean_move_ms": "90", "nova_forfeit": "False",
                "maia_forfeit": "False", "nova_illegal_moves": "0",
                "maia_illegal_moves": "0",
            })
    agg = mod.aggregate(rows)
    entry = agg[("phase13_candidate", 1100)]
    assert entry["score"] == 98.0
    assert entry["score_pct"] == 98.0
    assert entry["white_score_pct"] == 99.0
    assert entry["black_score_pct"] == 97.0
