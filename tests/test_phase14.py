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
