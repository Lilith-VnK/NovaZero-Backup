"""Tests for the NovaZero Phase 14 engine, trainer exports, data and frozen benchmarks."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from experimental.phase14.tools import benchmarks14 as b14
from experimental.phase14.tools.eval_models import load_npz_model, predict_numpy
from experimental.phase14.tools.train14 import (HYB2_SIZE, HYBRID_SIZE, Nnue14, export_nnue14,
                                                extract_features, pred_metrics, predict_torch)

REPO = Path(__file__).resolve().parents[1]
NZ13 = REPO / "experimental/phase13/engine/nz13"
NZ13_MODEL = REPO / "artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13"
NZ14 = REPO / "experimental/phase14/engine/nz14"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def run_uci(cmd, lines, env_extra=None):
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                         env=env, bufsize=1)
    out_lines = []
    reader = threading.Thread(target=lambda: out_lines.extend(p.stdout), daemon=True)
    reader.start()
    searches = 0
    deadline = time.time() + 60
    for line in lines:
        p.stdin.write(line + "\n")
        p.stdin.flush()
        searches += sum(1 for sub in line.splitlines() if sub.strip().startswith("go "))
        # Let each search print its bestmove before the next command or quit: the
        # frozen nz13 exits via stop+join on quit and can abort a search that has
        # not started its worker thread yet.
        while searches and sum(l.startswith("bestmove") for l in out_lines) < searches:
            if time.time() > deadline:
                p.kill()
                raise subprocess.TimeoutExpired(cmd, 60)
            time.sleep(0.005)
    p.stdin.write("quit\n")
    p.stdin.flush()
    p.stdin.close()
    try:
        p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
    reader.join(timeout=5)
    return "".join(out_lines)


def test_engine_binary_built():
    assert NZ14.exists() and os.access(NZ14, os.X_OK)
    assert NZ13.exists() and os.access(NZ13, os.X_OK)


def test_legacy_eval_parity():
    fens = ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "8/5pk1/6p1/3P3p/4P3/5KP1/8/8 w - - 0 1"]
    m = load_npz_model(NZ13_MODEL)
    py = predict_numpy(m, extract_features(fens, "hybrid"))
    out = run_uci([str(NZ14)], ["uci"] + [f"position fen {f}\neval" for f in fens],
                  {"NZ14_EVALFILE": str(NZ13_MODEL)})
    eng = [int(l.split()[-1]) for l in out.splitlines() if l.startswith("NNUE eval")]
    assert len(eng) == len(fens)
    for a, b in zip(py, eng):
        assert abs(float(a) - b) <= 1.0


def test_default_search_legacy_parity():
    pos = ["position fen r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
           "position fen 8/5pk1/6p1/3P3p/4P3/5KP1/8/8 w - - 0 1"]
    env13 = {"NZ13_EVALFILE": str(NZ13_MODEL)}
    env14 = {"NZ14_EVALFILE": str(NZ13_MODEL)}
    for p in pos:
        o13 = run_uci([str(NZ13)], [p, "go nodes 6000"], env13)
        o14 = run_uci([str(NZ14)], ["uci", "setoption name HistMalus value 0", p, "go nodes 6000"], env14)
        b13 = [l for l in o13.splitlines() if l.startswith("bestmove")][-1].split()[1]
        b14 = [l for l in o14.splitlines() if l.startswith("bestmove")][-1].split()[1]
        assert b13 == b14
        n13 = [l for l in o13.splitlines() if l.startswith("info ") and " nodes " in l][-1]
        n14 = [l for l in o14.splitlines() if l.startswith("info ") and " nodes " in l][-1]
        assert n13.split(" nodes ")[1].split()[0] == n14.split(" nodes ")[1].split()[0]


def test_hyb2_export_engine_parity():
    fens = ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "4k3/8/8/8/8/8/4P3/4K3 b - - 0 1"]
    torch.manual_seed(3)
    model = Nnue14(HYB2_SIZE, hidden=16, hidden2=8)
    model.eval()
    x = extract_features(fens, "hyb2")
    real = x[x != HYB2_SIZE]
    assert int(real.max()) < HYB2_SIZE and int(real.min()) >= 0
    py_t = predict_torch(model, x) * 100.0
    tmp = REPO / "artifacts/phase14/models/_test_hyb2.nz14"
    export_nnue14(model, tmp, 100.0)
    try:
        m = load_npz_model(tmp)
        py_n = predict_numpy(m, x)
        assert np.allclose(py_t, py_n, atol=1e-3)
        out = run_uci([str(NZ14)], ["uci"] + [f"position fen {f}\neval" for f in fens],
                      {"NZ14_EVALFILE": str(tmp)})
        eng = [int(l.split()[-1]) for l in out.splitlines() if l.startswith("NNUE eval")]
        for a, b in zip(py_n, eng):
            assert abs(float(a) - b) <= 1.0
    finally:
        if tmp.exists():
            tmp.unlink()


def test_leakage_audit_clean():
    d = json.loads((REPO / "artifacts/phase14/preservation/leakage_audit.json").read_text())
    assert d["train_rows"] == d["train_unique"]
    for k in ("val", "test_v4", "test_b3", "test_b4_clean"):
        assert d[k]["overlap"] == 0


def test_frozen_deep_datasets():
    base = REPO / "artifacts/phase14/datasets/frozen_deep"
    for name in ("val", "test_v4", "test_b3", "test_b4_clean"):
        npz = base / f"{name}.npz"
        man = base / f"{name}_manifest.json"
        assert npz.exists() and man.exists(), f"missing {npz}"
        m = json.loads(man.read_text())
        assert sha256_file(npz) == m["out_sha256"]
        assert m["depth"] == 14 and m["bad_positions"] == 0
        d = np.load(npz, allow_pickle=True)
        assert {"cp", "wdl", "fens", "phase"}.issubset(d.files)
        assert d["wdl"].sum(axis=1).min() == 1000 and d["wdl"].sum(axis=1).max() == 1000
        assert int(d["cp"].min()) >= -2000 and int(d["cp"].max()) <= 2000


def test_sf12_train_manifest():
    base = REPO / "artifacts/phase14/datasets/sf12_wdl"
    m = json.loads((base / "train_manifest.json").read_text())
    assert m["rows"] == 734709 and m["bad_positions"] == 0 and m["depth"] == 12
    assert sha256_file(base / "train.npz") == m["out_sha256"]
    d = np.load(base / "train.npz", allow_pickle=True)
    assert d["wdl"].sum(axis=1).min() == 1000 and d["wdl"].sum(axis=1).max() == 1000


def test_frozen_benchmark_file():
    man_path = REPO / "artifacts/phase14/benchmarks/manifest.json"
    assert man_path.exists()
    man = json.loads(man_path.read_text())
    fp = REPO / man["path"]
    assert sha256_file(fp) == man["sha256"]
    d = json.loads(fp.read_text())
    assert d["n"] == man["n"] and len(d["rows"]) == d["n"]
    cats = {}
    for r in d["rows"]:
        cats[(r["suite"], r["category"])] = cats.get((r["suite"], r["category"]), 0) + 1
    for c in b14.TACTICAL_CATS:
        assert cats.get(("tactical", c), 0) > 0, c
    for c in b14.ENDGAME_CATS:
        assert cats.get(("endgame", c), 0) > 0, c
    tr = np.load(REPO / "artifacts/phase13/datasets/expanded_sf10/train.npz", allow_pickle=True)
    trset = set(str(x) for x in tr["fens"])
    assert sum(1 for r in d["rows"] if r["fen"] in trset) == 0


def test_see_detector():
    b = chess.Board("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1")
    mv = chess.Move.from_uci("e4d5")
    assert b14.see(b, mv) == 900  # free queen (Q=900, attacker pawn P=100, no recapture)
    b2 = chess.Board("4k3/8/2p5/3q4/4P3/8/8/4K3 w - - 0 1")
    mv2 = chess.Move.from_uci("e4d5")
    assert b14.see(b2, mv2) == 900 - 100  # PxQ recaptured by the c6 pawn


def test_summarize_rule_based():
    rows = [
        {"suite": "tactical", "category": "fork", "cp_loss": 0, "exact_match": True,
         "top3_match": True, "root_cp": 300, "illegal": False, "root_is_mate": False},
        {"suite": "tactical", "category": "fork", "cp_loss": 400, "exact_match": False,
         "top3_match": False, "root_cp": 300, "illegal": False, "root_is_mate": False},
        {"suite": "tactical", "category": "fork", "cp_loss": 100, "exact_match": True,
         "top3_match": True, "root_cp": 0, "illegal": False, "root_is_mate": False},
        {"suite": "tactical", "category": "fork", "cp_loss": 50, "exact_match": False,
         "top3_match": True, "root_cp": 0, "illegal": False, "root_is_mate": False},
    ]
    s = b14.summarize(rows)["tactical"]["fork"]
    assert s["n"] == 4
    assert s["exact_match_pct"] == 50.0
    assert s["top3_match_pct"] == 75.0
    assert s["mean_cp_loss"] == (0 + 400 + 100 + 50) / 4
    assert s["blunder_pct_300"] == 25.0
    assert s["missed_win_pct"] == 25.0


def test_preservation_manifest():
    man = json.loads((REPO / "artifacts/phase14/preservation/baseline_hashes.json").read_text())
    hashes = man["hashes"]
    assert len(hashes) >= 40000
    for rel in ("experimental/phase13/engine/nz13",
                "artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13",
                "artifacts/phase13/completion/verification.json",
                "release/NovaZero2_GMStyle/model/model.pt"):
        if rel in hashes:
            assert sha256_file(REPO / rel) == hashes[rel], rel


def test_prior_phase_artifacts_pinned_hashes():
    from experimental.phase14.tools.verify_phase14 import PINNED_PRIOR_PHASE_SHA256 as pinned
    bench = {p for p in pinned if p.startswith("artifacts/phase10/benchmarks/")}
    smoke = {p for p in pinned if p.startswith("artifacts/data_smoke/")}
    assert "artifacts/phase10/audit.json" in pinned
    assert len(bench) == 22
    assert len(smoke) == 4
    on_disk_bench = {str(p.relative_to(REPO)) for p in (REPO / "artifacts/phase10/benchmarks").iterdir() if p.is_file()}
    on_disk_smoke = {str(p.relative_to(REPO)) for p in (REPO / "artifacts/data_smoke").iterdir() if p.is_file()}
    assert on_disk_bench == bench
    assert on_disk_smoke == smoke
    for rel, expected in pinned.items():
        p = REPO / rel
        assert p.exists(), f"missing prior-phase file: {rel}"
        assert sha256_file(p) == expected, rel
    base = json.loads((REPO / "artifacts/phase14/preservation/baseline_hashes.json").read_text())["hashes"]
    tree = json.loads((REPO / "artifacts/phase14/preservation/prior_phase_tree_hashes.json").read_text())
    th = tree["hashes"]
    for rel, expected in pinned.items():
        assert base.get(rel) == expected, rel
        assert th.get(rel) == expected, rel
    common = set(base) & set(th)
    assert len(common) >= 46000
    assert all(base[r] == th[r] for r in common)
    assert tree["derived_from"]["created_utc"] == "2026-12-19T21:41:18Z"
    assert tree["n"] == len(th) == len(base) - len(tree["baseline_excluded_paths"]) + len(tree["extra"])


def test_candidate_model_loads_in_engine():
    mdir = REPO / "artifacts/phase14/models"
    cards = sorted(mdir.glob("exp_*/model_card.json"))
    assert cards, "no phase14 candidate model cards"
    for c in cards:
        card = json.loads(c.read_text())
        nnue = c.parent / "nnue.nz14"
        assert nnue.exists()
        assert sha256_file(nnue) == card["nnue_sha256"]
        w = load_npz_model(nnue)
        assert w["in_size"] in (HYBRID_SIZE, HYB2_SIZE) and w["h"] <= 256


def test_relabel_wdl_scaling_per_mille(monkeypatch):
    import chess.engine

    from experimental.phase14.tools import relabel_sf as R

    class FakeEngine:
        def analyse(self, board, limit, info=None):
            turn = board.turn
            return {
                "score": chess.engine.PovScore(chess.engine.Cp(35), turn),
                "wdl": chess.engine.PovWdl(chess.engine.Wdl(62, 933, 5), turn),
            }

    monkeypatch.setattr(R, "_ENGINE", FakeEngine())
    monkeypatch.setattr(R, "_CFG", {"clip_cp": 2000})
    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    res = R._label_chunk({"start": 0, "fens": [fen], "depth": 12})
    assert res["bad"].tolist() == [0]
    assert res["cp"].tolist() == [35]
    assert res["wdl"].tolist() == [[62, 933, 5]]


def test_relabel_terminal_positions_labeled_without_engine(monkeypatch):
    from experimental.phase14.tools import relabel_sf as R

    class NoEngine:
        def analyse(self, *args, **kwargs):
            raise AssertionError("engine queried for a game-over position")

    monkeypatch.setattr(R, "_ENGINE", NoEngine())
    monkeypatch.setattr(R, "_CFG", {"clip_cp": 2000})
    fens = [
        "8/8/8/4K3/6k1/8/8/8 w - - 0 63",    # K vs K, dead draw
        "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",    # checkmate, side to move loses
    ]
    res = R._label_chunk({"start": 0, "fens": fens, "depth": 12})
    assert res["bad"].tolist() == [0, 0]
    assert res["cp"].tolist() == [0, -2000]
    assert res["wdl"].tolist() == [[0, 1000, 0], [0, 0, 1000]]


def test_reserve_zugzwang_populates_both_categories():
    # King-and-pawn endgames with side-to-move-worse null-move diffs (test-split FENs).
    rows = [
        {"fen": "8/8/p1p5/P1P1k1p1/1P3pP1/5K1P/8/8 b - - 0 62", "root_cp": -600, "null_cp": -100},
        {"fen": "8/6k1/7p/5P1K/6P1/8/8/8 b - - 0 55", "root_cp": -650, "null_cp": -400},
        {"fen": "8/2k5/1p6/1K3p1p/1P2pP1P/4P3/8/8 b - - 0 49", "root_cp": -44, "null_cp": 0},
        {"fen": "8/7p/8/8/6p1/6K1/4kP1P/8 b - - 4 46", "root_cp": -63, "null_cp": -11},
        {"fen": "8/8/8/8/8/8/8/K6k w - - 0 1", "root_cp": 0, "null_cp": 0},
    ]
    pool = [{**r, "best_move": None, "root_is_mate": False, "second_gap": 0, "pv": []}
            for r in rows]
    ct = {c: 0 for c in b14.TACTICAL_CATS}
    ce = {c: 0 for c in b14.ENDGAME_CATS}
    chosen, reserved = b14.reserve_zugzwang(pool, range(len(pool)), ct, ce, 70, 70)
    cats = [r["category"] for r in chosen]
    assert cats.count("zugzwang_endgame") > 0
    assert cats.count("zugzwang_tactic") > 0
    assert len(chosen) == len(reserved) == 4
    assert rows[4]["fen"] not in reserved
    for r in chosen:
        assert r["suite"] == ("tactical" if r["category"] == "zugzwang_tactic" else "endgame")


def test_uci_cand_analyse_sends_go_prefix(tmp_path):
    script = tmp_path / "stub_engine.py"
    script.write_text(
        "import sys\n"
        "for line in sys.stdin:\n"
        "    line = line.strip()\n"
        "    if line == 'uci':\n"
        "        print('uciok', flush=True)\n"
        "    elif line == 'isready':\n"
        "        print('readyok', flush=True)\n"
        "    elif line.startswith('go '):\n"
        "        print('info depth 1 nodes 5', flush=True)\n"
        "        print('bestmove a2a3', flush=True)\n"
        "    elif line == 'quit':\n"
        "        break\n"
        "    elif not (line.startswith('position ') or line.startswith('setoption ') or\n"
        "              line == 'ucinewgame'):\n"
        "        sys.exit(3)\n"
    )
    cand = b14.UciCand(f"{sys.executable} {script}", {}, [])
    try:
        mv, info = cand.analyse("8/8/8/8/8/8/8/K6k w - - 0 1", "nodes 5")
        assert mv == "a2a3" and info["nodes"] == 5 and info["depth"] == 1
    finally:
        cand.close()


_FAKE_TOURNAMENT_ENGINE = r'''#!{python}
import sys
import threading

import chess

lock = threading.Lock()
board = chess.Board()
best = None
timer = None


def pick_move():
    for m in board.legal_moves:
        return m.uci()
    return "0000"


def finish():
    global best, timer
    with lock:
        if best is None:
            return
        mv = best
        best = None
        timer = None
    print("info depth 1 nodes 10 score cp 0 pv " + mv, flush=True)
    print("bestmove " + mv, flush=True)


while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.strip()
    if line == "uci":
        print("uciok", flush=True)
    elif line == "isready":
        print("readyok", flush=True)
    elif line.startswith("position fen "):
        board = chess.Board(line[len("position fen "):])
    elif line.startswith("position startpos"):
        board = chess.Board()
        parts = line.split(" moves ")
        if len(parts) > 1:
            for u in parts[1].split():
                board.push(chess.Move.from_uci(u))
    elif line == "eval":
        print("NNUE eval 50", flush=True)
    elif line.startswith("go "):
        with lock:
            best = pick_move()
            timer = threading.Timer(5.0, finish)
            timer.daemon = True
            timer.start()
    elif line == "stop":
        with lock:
            if timer is not None:
                timer.cancel()
                timer = None
        finish()
    elif line == "quit":
        break
'''


def _read_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def test_all_vs_all_runner_pause_resume_requeues_aborted_games(tmp_path):
    """Regression: pausing mid-game must requeue aborted games, not finalize an empty pairing."""
    import yaml

    data_dir = tmp_path / "tournament"
    (data_dir / "configs").mkdir(parents=True)
    engine = tmp_path / "fake_engine.py"
    engine.write_text(_FAKE_TOURNAMENT_ENGINE.replace("{python}", sys.executable))
    engine.chmod(0o755)
    model_a = tmp_path / "model_a.nnue"
    model_b = tmp_path / "model_b.nnue"
    model_a.write_bytes(b"fake-model-a")
    model_b.write_bytes(b"fake-model-b")
    openings = [{
        "index": 0, "name": "Test opening", "family": "1.e4",
        "moves": ["e2e4", "e7e5"], "source": "test_fixture",
    }]
    openings_path = data_dir / "configs/openings_test.json"
    openings_path.write_text(json.dumps(openings))
    verify_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    config = {
        "schema_version": 1,
        "mode": "test",
        "data_dir": str(data_dir),
        "engine": {
            "binary": str(engine),
            "binary_sha256": sha256_file(engine),
            "uci_options": {"Hash": 16, "Threads": 1},
            "identity_verification": {"fen": verify_fen, "tolerance_cp": 1, "per_game": True},
        },
        "time_control": {
            "label": "test", "initial_ms": 600000, "increment_ms": 0,
            "soft_fraction": 0.00001, "soft_min_ms": 20, "hard_forfeit": True, "max_plies": 80,
        },
        "openings": {
            "file": "configs/openings_test.json",
            "sha256": sha256_file(openings_path),
            "base_opening_indices": [0],
            "extension_opening_indices": [],
            "base_games_per_pairing": 2,
            "extended_games_per_pairing": 2,
        },
        "tournament": {
            "protocol": "round_robin_all_vs_all", "registered_models": 2,
            "pairings_expected": 1, "base_games_expected": 2, "max_games_expected": 2,
            "workers": 2, "settings_identical_all_candidates": True,
        },
        "adaptive_extension": {
            "enabled": False, "trigger_ci_includes_zero": True, "trigger_abs_elo_below": 35.0,
            "trigger_elo_ci_width_above": 100.0, "bootstrap_resamples": 100,
            "bootstrap_seed": 7, "alpha": 0.05,
        },
        "statistics": {
            "confidence": 0.95, "alpha": 0.05,
            "bootstrap_resamples_pairwise": 100, "bootstrap_resamples_bradley_terry": 100,
            "bootstrap_resamples_live": 100, "bootstrap_seed": 7,
            "multiple_comparison": "holm_bonferroni", "elo_scale": 400.0,
            "paired_unit": "opening (two color-reversed games)",
        },
        "models": [
            {"model_id": mid, "nnue_path": str(path), "sha256": sha256_file(path),
             "eligibility": "CLEAN", "arch": "hybrid", "in_size": 1728, "hidden": 128,
             "hidden2": 32, "parameter_count": 1, "expected_eval_cp": 50}
            for mid, path in (("model_a", model_a), ("model_b", model_b))
        ],
        "pairings": [{
            "pairing_id": "p01",
            "pairing_dir": "p01__model_a__vs__model_b",
            "model_a": "model_a",
            "model_b": "model_b",
        }],
    }
    cfg_path = data_dir / "configs/tournament_config.yaml"
    cfg_path.write_text(yaml.safe_dump(config, sort_keys=False))
    events_path = data_dir / "events/events.jsonl"
    state_path = data_dir / "tournament_state.json"
    cmd_path = data_dir / "control/command.json"

    runner = REPO / "experimental/phase14/tools/all_vs_all_runner.py"
    proc = subprocess.Popen(
        [sys.executable, str(runner), "--config", str(cfg_path)],
        cwd=str(REPO), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if any(e.get("type") == "move_played" for e in _read_events(events_path)):
                break
            assert proc.poll() is None, proc.stdout.read() if proc.stdout else ""
            time.sleep(0.02)
        else:
            pytest.fail("runner never played a move before pause")

        cmd_path.parent.mkdir(parents=True, exist_ok=True)
        cmd_path.write_text(json.dumps({
            "cmd_seq": 1, "action": "pause", "ts_ms": int(time.time() * 1000), "source": "test",
        }))
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            st = json.loads(state_path.read_text()) if state_path.exists() else {}
            if st.get("status") == "paused":
                break
            assert proc.poll() is None, proc.stdout.read() if proc.stdout else ""
            time.sleep(0.02)
        else:
            pytest.fail("runner did not reach paused state")

        cmd_path.write_text(json.dumps({
            "cmd_seq": 2, "action": "resume", "ts_ms": int(time.time() * 1000), "source": "test",
        }))
        try:
            out, _ = proc.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
            pytest.fail(f"runner did not complete after resume:\n{out}")
        assert proc.returncode == 0, out
    finally:
        if proc.poll() is None:
            proc.kill()

    st = json.loads(state_path.read_text())
    assert st["status"] == "completed"
    index = [json.loads(l) for l in (data_dir / "statistics/games_index.jsonl").read_text().splitlines() if l.strip()]
    assert {g["game_id"] for g in index} == {"p01__o000__wA", "p01__o000__wB"}
    for g in index:
        assert g["result"] in ("1-0", "0-1", "1/2-1/2")
        pgn = data_dir / g["pgn_path"]
        assert pgn.exists() and "[Result " in pgn.read_text()
        rec = json.loads((data_dir / g["game_path"]).read_text())
        assert len(rec["moves"]) == rec["plies"] - 2 and rec["plies"] >= 3
    events = [e.get("type") for e in _read_events(events_path)]
    for needed in ("game_aborted", "tournament_paused", "tournament_resumed", "tournament_completed"):
        assert needed in events, f"missing {needed}"
    pairing = json.loads((data_dir / "matches/p01__model_a__vs__model_b/pairing.json").read_text())
    assert pairing["status"] == "completed"
    assert pairing["games_completed"] == 2


def _analyze_fixture():
    strength = {"model_a": 3, "model_b": 2, "model_c": 1}
    edges = [("model_a", "model_b"), ("model_a", "model_c"), ("model_b", "model_c")]
    games = []
    for pi, (mi, mj) in enumerate(edges, 1):
        for oi in range(4):
            for tag in ("wA", "wB"):
                white_is_a = tag == "wA"
                white, black = (mi, mj) if white_is_a else (mj, mi)
                if oi == 3:
                    result = "1/2-1/2"
                else:
                    result = "1-0" if strength[white] > strength[black] else "0-1"
                games.append({
                    "game_id": f"p{pi:02d}__o{oi:03d}__{tag}", "pairing_id": f"p{pi:02d}",
                    "pairing_dir": f"p{pi:02d}__{mi}__vs__{mj}", "model_a": mi, "model_b": mj,
                    "white": white, "black": black, "white_is_a": white_is_a, "color_tag": tag,
                    "opening_idx": oi, "result": result,
                    "termination": "checkmate" if result != "1/2-1/2" else "max_plies",
                    "winner": "white" if result == "1-0" else ("black" if result == "0-1" else None),
                    "plies": 60, "engine_plies": 58, "duration_s": 50.0,
                    "illegal_by": None, "crash_by": None, "time_forfeit_by": None,
                    "summary": {
                        "white_think_ms": 25000.0, "black_think_ms": 25000.0,
                        "white_move_count": 29, "black_move_count": 29,
                        "white_avg_move_ms": 862.1, "black_avg_move_ms": 862.1,
                        "white_nodes": 2900000, "black_nodes": 2900000,
                        "white_nodes_move_count": 29, "black_nodes_move_count": 29,
                        "white_avg_nodes": 100000.0, "black_avg_nodes": 100000.0,
                    },
                })
    model_meta = {
        "model_a": {"eligibility": "CLEAN", "arch": "hybrid", "sha256": "a"},
        "model_b": {"eligibility": "CLEAN", "arch": "hybrid", "sha256": "b"},
        "model_c": {"eligibility": "EXPERIMENTAL", "arch": "hybrid", "sha256": "c"},
    }
    config = {
        "models": [{"model_id": m, "eligibility": model_meta[m]["eligibility"],
                    "arch": "hybrid"} for m in ("model_a", "model_b", "model_c")],
        "engine": {"binary": "experimental/phase14/engine/nz14", "binary_sha256": "e",
                   "uci_options": {"Hash": 64, "Threads": 1}},
        "openings": {"sha256": "o"},
        "time_control": {"label": "10+0", "initial_ms": 600000, "increment_ms": 0,
                         "soft_fraction": 0.0015, "soft_min_ms": 100, "max_plies": 400},
        "tournament": {"settings_identical_all_candidates": True},
        "statistics": {
            "alpha": 0.05, "bootstrap_seed": 123,
            "bootstrap_resamples_pairwise": 200, "bootstrap_resamples_bradley_terry": 200,
            "multiple_comparison": "holm_bonferroni",
        },
    }
    return games, config, model_meta


def test_all_vs_all_analysis_statistics_and_reports(tmp_path):
    from experimental.phase14.tools import all_vs_all_analyze as ava

    games, config, model_meta = _analyze_fixture()
    stats = ava.compute_statistics(games, config, model_meta, openings_count=4,
                                   provisional=False)
    assert stats["games_completed"] == 24
    order = [r["model_id"] for r in stats["leaderboard"]]
    assert order == ["model_a", "model_b", "model_c"]
    assert stats["leaderboard"][0]["elo"] > stats["leaderboard"][1]["elo"] > stats["leaderboard"][2]["elo"]
    assert abs(sum(stats["bradley_terry"]["ratings"].values())) < 1e-6
    ab = stats["pairwise"]["model_a|model_b"]
    assert ab["games"] == 8
    assert (ab["wins_a"], ab["draws"], ab["losses_a"]) == (6, 2, 0)
    assert ab["score_pct_a"] == 87.5
    assert ab["stronger"] == "model_a"
    assert ab["significant_after_holm"] is True
    assert ab["score_diff_ci95"][0] > 0
    top = stats["leaderboard"][0]
    assert 0 < top["score_ci95_low"] < top["score_ci95_high"] <= 100
    assert top["significantly_beats"] == ["model_b", "model_c"]
    assert stats["leaderboard"][2]["significantly_loses_to"] == ["model_a", "model_b"]
    rs = stats["ranking_summary"]
    assert rs["observed_strongest"] == "model_a"
    assert rs["statistically_established_best"] is True
    assert rs["strongest_clean"] == "model_a"
    assert rs["weakest_valid"] == "model_c"
    assert rs["top_group_not_significantly_beaten_by_leader"] == ["model_a"]
    assert stats["methods"]["bootstrap_seed"] == 123
    assert stats["provisional"] is False

    data_dir = tmp_path / "all_vs_all"
    (data_dir / "statistics").mkdir(parents=True)
    audit = {
        "passed": True, "failures": [], "data_dir": "artifacts/phase14/all_vs_all",
        "checks": {"demo_check": {"ok": True}},
        "summary": {
            "pairings": 3, "extended_pairings": 0,
            "preservation": {
                "release": {"baseline": {"sha256": "r"}, "now": {"sha256": "r"}},
                "backup": {"baseline": {"sha256": "b"}, "now": {"sha256": "b"}},
                "artifacts_phase14_existing": {"baseline": {"sha256": "p"}, "now": {"sha256": "p"}},
                "stable_model_sha256": {"baseline": "s", "now": "s"},
                "maia2_benchmark_results_sha256": {"baseline": "m", "now": "m"},
            },
        },
    }
    manifest = {"config_sha256": "cfg"}
    written = ava.write_outputs(data_dir, stats, audit, config, manifest, provisional=False)
    for name in ("STATISTICS.json", "RANKING.csv", "PAIRWISE_MATRIX.csv",
                 "PAIRWISE_COMPARISONS.csv", "PROTOCOL_AUDIT.json", "FINAL_REPORT.md"):
        assert (data_dir / name).exists(), name
    assert (data_dir / "reports/FINAL_REPORT.html").exists()
    assert (data_dir / "statistics/STATISTICS.json").exists()
    assert not any(k.endswith("reports/phase14_all_vs_all.html") for k in written)
    parsed = json.loads((data_dir / "STATISTICS.json").read_text())
    assert parsed["provisional"] is False
    csv_text = (data_dir / "RANKING.csv").read_text().splitlines()
    assert csv_text[0].startswith("rank,model_id,eligibility")
    assert len(csv_text) == 4
    report = (data_dir / "FINAL_REPORT.md").read_text()
    assert "model_a" in report and "Statistically established as best" in report
