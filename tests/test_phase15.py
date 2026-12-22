"""Tests for the NovaZero Phase 15 engine (nz15), NZ15NNU1 models, features and search fix."""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import threading
import time
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from experimental.phase15.tools import features15 as F15
from experimental.phase15.tools.train15 import Nnue15, export_nnue15, predict_torch

REPO = Path(__file__).resolve().parents[1]
NZ14 = REPO / "experimental/phase14/engine/nz14"
NZ15 = REPO / "experimental/phase15/engine/nz15"
CLEAN_E1 = REPO / "artifacts/phase14/models_clean/exp_hyb_h128_sf12/nnue.nz14"
STABLE = REPO / "release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13"
STABLE_SHA = "bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4"
FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "8/5pk1/6p1/3P3p/4P3/5KP1/8/8 w - - 0 1",
    "4rrk1/ppp2ppp/2n2n2/3qp3/3P4/2PB1N2/PP3PPP/R2Q1RK1 b - - 2 12",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
]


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
    p = subprocess.Popen([str(cmd)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                         env=env, bufsize=1)
    out = []
    reader = threading.Thread(target=lambda: out.extend(p.stdout), daemon=True)
    reader.start()
    searches = 0
    deadline = time.time() + 60
    for line in lines:
        p.stdin.write(line + "\n")
        p.stdin.flush()
        searches += sum(1 for sub in line.splitlines() if sub.strip().startswith("go "))
        while searches and sum(l.startswith("bestmove") for l in out) < searches:
            if time.time() > deadline:
                p.kill()
                raise subprocess.TimeoutExpired(str(cmd), 60)
            time.sleep(0.005)
    p.stdin.write("quit\n")
    p.stdin.flush()
    p.stdin.close()
    try:
        p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
    reader.join(timeout=5)
    return "".join(out)


def parse_last_info_and_bestmove(text: str):
    score = pv = bm = None
    for line in text.splitlines():
        if line.startswith("info") and " score " in line and " pv " in line:
            toks = line.split()
            i = toks.index("score")
            score = " ".join(toks[i:i + 3])
            pv = " ".join(toks[toks.index("pv") + 1:])
        elif line.startswith("bestmove"):
            bm = line.split()[1]
    return bm, score, pv


def test_nz15_binary_built():
    assert NZ15.exists() and os.access(NZ15, os.X_OK)
    assert NZ14.exists() and os.access(NZ14, os.X_OK)


def test_baselines_untouched():
    assert sha256_file(STABLE) == STABLE_SHA
    import json
    reg = json.loads((REPO / "release/stable_release.json").read_text())
    assert "NovaZero3" in json.dumps(reg)


def test_nz15_legacy_parity_with_nz14():
    lines = ["uci", "isready"]
    for fen in FENS:
        lines += [f"position fen {fen}", "go nodes 3000"]
    e14 = dict(os.environ, NZ14_EVALFILE=str(CLEAN_E1))
    e15 = dict(os.environ, NZ15_EVALFILE=str(CLEAN_E1))
    out14 = run_uci(NZ14, lines, e14)
    out15 = run_uci(NZ15, ["uci", "isready", "setoption name CounterMove value 0"] +
                    [l for l in lines[2:]], e15)
    bms14 = re.findall(r"^bestmove (\S+)", out14, flags=re.M)
    bms15 = re.findall(r"^bestmove (\S+)", out15, flags=re.M)
    assert len(bms14) == len(FENS) and bms14 == bms15
    # each search's final score/pv must also match, ignoring time/nps fields
    def finals(text):
        res, cur = [], None
        for line in text.splitlines():
            if line.startswith("info") and " score " in line and " pv " in line:
                toks = line.split()
                i = toks.index("score")
                cur = (" ".join(toks[i:i + 3]), " ".join(toks[toks.index("pv") + 1:]))
            elif line.startswith("bestmove"):
                res.append((cur, line.split()[1]))
        return res
    assert finals(out14) == finals(out15)


def _tiny_model(layout: str, act: str, seed: int = 7):
    torch.manual_seed(seed)
    m = Nnue15(F15.SHARED_IN, 24, 12, act=act)
    return m


@pytest.mark.parametrize("layout", ["shared", "shared_mirror"])
@pytest.mark.parametrize("act", ["relu", "crelu", "screlu"])
def test_nz15_python_engine_eval_parity(tmp_path, layout, act):
    m = _tiny_model(layout, act)
    out = tmp_path / f"{layout}_{act}.nz15"
    export_nnue15(m, out, 100.0, layout)
    x = (F15.extract_shared(FENS)[0] if layout == "shared" else F15.extract_shared(FENS)[1])
    py = predict_torch(m, x) * 100.0
    lines = ["uci", "isready"]
    for fen in FENS:
        lines += [f"position fen {fen}", "eval"]
    text = run_uci(NZ15, lines, dict(os.environ, NZ15_EVALFILE=str(out)))
    eng = [int(v) for v in re.findall(r"^NNUE eval (-?\d+)", text, flags=re.M)]
    assert len(eng) == len(FENS)
    diffs = [abs(round(float(a)) - b) for a, b in zip(py, eng)]
    assert max(diffs) <= 1, (py, eng)


def test_nz15_mirror_symmetry(tmp_path):
    m = _tiny_model("shared_mirror", "relu", seed=11)
    out = tmp_path / "mirror.nz15"
    export_nnue15(m, out, 100.0, "shared_mirror")
    boards = [chess.Board(f) for f in FENS]
    mirrored = [b.mirror() for b in boards]
    fens = [b.fen() for b in boards] + [b.fen() for b in mirrored]
    x = F15.extract_shared(fens)[1]
    py = predict_torch(m, x) * 100.0
    n = len(boards)
    for i in range(n):
        assert abs(float(py[i]) - float(py[n + i])) < 1e-3, (fens[i], py[i], py[n + i])
    # and through the engine
    lines = ["uci", "isready"]
    for fen in fens:
        lines += [f"position fen {fen}", "eval"]
    text = run_uci(NZ15, lines, dict(os.environ, NZ15_EVALFILE=str(out)))
    eng = [int(v) for v in re.findall(r"^NNUE eval (-?\d+)", text, flags=re.M)]
    assert len(eng) == 2 * n
    for i in range(n):
        assert abs(eng[i] - eng[n + i]) <= 1


def test_nz15_countermove_fix_is_active():
    """The Phase 14 countermove heuristic was dead code; CounterMove=1 must now change the search."""
    env = dict(os.environ, NZ15_EVALFILE=str(CLEAN_E1))
    lines = ["uci", "isready"]
    for fen in FENS:
        lines += [f"position fen {fen}", "go nodes 4000"]
    off = run_uci(NZ15, ["uci", "isready", "setoption name CounterMove value 0"] + lines[2:], env)
    on = run_uci(NZ15, ["uci", "isready", "setoption name CounterMove value 1"] + lines[2:], env)
    fin_off = [parse_last_info_and_bestmove(chunk) for chunk in off.split("bestmove")[:-1]]
    fin_on = [parse_last_info_and_bestmove(chunk) for chunk in on.split("bestmove")[:-1]]
    assert len(fin_off) == len(FENS)
    assert any(a != b for a, b in zip(fin_off, fin_on)), "CounterMove=1 produced identical search to off"


def test_nz15_search_returns_legal_moves():
    env = dict(os.environ, NZ15_EVALFILE=str(CLEAN_E1))
    lines = ["uci", "isready"]
    for fen in FENS:
        lines += [f"position fen {fen}", "go nodes 2000"]
    text = run_uci(NZ15, lines, env)
    bms = re.findall(r"^bestmove (\S+)", text, flags=re.M)
    assert len(bms) == len(FENS)
    for fen, bm in zip(FENS, bms):
        b = chess.Board(fen)
        mv = chess.Move.from_uci(bm)
        assert mv in b.legal_moves
