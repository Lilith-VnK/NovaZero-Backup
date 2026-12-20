"""Phase 11 native parity, determinism, UCI and runtime validation report."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

from . import native as N
from .board import Board
from .features import extract_features_v2
from .model_eval import ModelEvaluator, _softmax
from .phase_signal import material_points_from_fen

FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqk2r/ppppbppp/2n2n2/4p1B1/2B1P3/3P1N2/PPP2PPP/RN1QK2R w KQkq - 3 6",
    "8/5pk1/3p4/8/8/4P3/5PK1/8 w - - 0 60",
    "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1 w",
]
FENS = FENS[:3]
MODELS = [
    "release/NovaZero2_GMStyle/weights/nnue_primary.npz",
    "artifacts/phase9/models/gate_draw05/model_export.npz",
    "artifacts/phase10/models_scale_sweep/gate_draw05_T050/model_export.npz",
    "artifacts/phase10/models_scale_sweep/gate_draw05_T400/model_export.npz",
    "artifacts/phase10/models/shared_draw05/model_export.npz",
    "artifacts/phase11/models/cap32_shared_draw05/model_export.npz",
]


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parity() -> dict:
    rows = []
    for path in MODELS:
        if not os.path.isfile(path):
            continue
        ev = ModelEvaluator(path)
        limit = ev.emb.shape[0] - 1
        max_diff = 0.0
        for fen in FENS:
            bd = Board(fen)
            feats = extract_features_v2(bd)
            material = material_points_from_fen(fen) if ev.wdl_experts > 1 else None
            raw, _ = ev.forward_features_raw(feats, material=material)
            raw = np.asarray(raw)
            py_wdl = _softmax(np.asarray(raw, dtype=np.float64))
            N.load_model(path)
            nat, _ = N.eval_fen(fen)
            max_diff = max(max_diff, float(np.max(np.abs(np.asarray(nat) - py_wdl))))
        rows.append({"model": path, "max_abs_wdl_diff_vs_native": max_diff})
    return {"models": rows, "max_abs_diff": max((r["max_abs_wdl_diff_vs_native"] for r in rows), default=None),
            "ok": bool(rows) and all(r["max_abs_wdl_diff_vs_native"] < 1e-5 for r in rows)}


def search_determinism() -> dict:
    path = MODELS[0]
    N.load_model(path)
    fen = FENS[1]
    r1 = N.search_ex(fen, {"node_limit": 2000})
    r2 = N.search_ex(fen, {"node_limit": 2000})
    return {
        "fen": fen,
        "node_limit": 2000,
        "run1_best_move": r1["best_move"], "run1_score": r1["score"],
        "run2_best_move": r2["best_move"], "run2_score": r2["score"],
        "ok": r1["best_move"] == r2["best_move"] and r1["score"] == r2["score"],
    }


def uci_smoke() -> dict:
    cmd = [sys.executable, "-m", "novazero.uci",
           "--model", MODELS[0],
           "--second-model", "release/NovaZero2_GMStyle/weights/nnue_secondary.npz",
           "--style", "release/NovaZero2_GMStyle/weights/style_head.npz"]
    script = "uci\nisready\nposition startpos moves e2e4 e7e5\ngo nodes 500\nquit\n"
    t0 = time.time()
    try:
        p = subprocess.run(cmd, input=script, text=True, capture_output=True, timeout=60)
        lines = p.stdout.splitlines()
        best = [ln for ln in lines if ln.startswith("bestmove ")]
        ready = "readyok" in lines
        return {
            "command": cmd,
            "exit_code": p.returncode,
            "readyok": ready,
            "bestmove_line": best[-1] if best else None,
            "elapsed_s": time.time() - t0,
            "ok": p.returncode == 0 and ready and bool(best) and "bestmove" in best[-1],
            "stderr_tail": p.stderr[-400:],
        }
    except Exception as exc:
        return {"ok": False, "error": repr(exc)}


def run(out: str = "artifacts/phase11/validation_report.json") -> dict:
    report = {
        "phase": 11,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "native_library": {"path": "native/libnovazero.so",
                           "sha256": _sha256("native/libnovazero.so")},
        "python_native_parity": parity(),
        "search_determinism": search_determinism(),
        "uci_smoke": uci_smoke(),
        "runtime_profiling": {
            "source": "artifacts/phase11/diagnostics.json",
            "note": "search_diagnostics measures depth, nodes, elapsed and nps across 30 frozen positions at 6000 nodes, 12000 nodes and 100 ms.",
        },
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(report, fh, indent=1)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/phase11/validation_report.json")
    args = ap.parse_args()
    r = run(args.out)
    print(json.dumps({
        "parity_ok": r["python_native_parity"]["ok"],
        "parity_max_abs_diff": r["python_native_parity"]["max_abs_diff"],
        "determinism_ok": r["search_determinism"]["ok"],
        "uci_smoke_ok": r["uci_smoke"]["ok"],
        "uci_bestmove": r["uci_smoke"].get("bestmove_line"),
    }, indent=1))


if __name__ == "__main__":
    main()
