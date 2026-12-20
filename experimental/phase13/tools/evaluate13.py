"""Phase 13 evaluation: eval quality, SF-oracle tactical/endgame subsets, GM-identity agreement.

Reuses the Phase 12 protocols with the Phase 13 engine (nz13) and HalfKP model.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import chess
import chess.engine
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from experimental.phase13.tools.train_hkp import (  # noqa: E402
    load_nnue_numpy, forward_numpy, load_split, metrics,
)
from experimental.phase12.tools.evaluate import Candidate, oracle_regret, sample_positions, human_top_move  # noqa: E402

SF = str(REPO / "tools/stockfish/stockfish/stockfish-linux-x86-64-universal")
ENGINE = str(REPO / "experimental/phase13/engine/nz13")
EVAL_ENV = "NZ13_EVALFILE"


class Candidate13(Candidate):
    def __init__(self, model_path: str):
        env = os.environ.copy()
        env[EVAL_ENV] = str(model_path)
        self.p = __import__("subprocess").Popen([ENGINE], stdin=__import__("subprocess").PIPE,
                                                stdout=__import__("subprocess").PIPE,
                                                text=True, bufsize=1, env=env)
        self._send("uci")
        while not self.p.stdout.readline().startswith("uciok"):
            pass
        self._send("isready")
        while self.p.stdout.readline().strip() != "readyok":
            pass
        self._send("ucinewgame")


def eval_quality(models: dict[str, str]) -> dict:
    from experimental.phase13.tools.train_hkp import set_buckets, HYBRID_SIZE
    out = {}
    for path in models.values():
        w = load_nnue_numpy(path)
        set_buckets(-1 if int(w["IN"]) == HYBRID_SIZE else int(w["nb"]))
    for split in ("test_v4", "test_b3", "test_b4", "test_b4_clean"):
        x, cp, phase, _ = load_split(split)
        sec = {"n": int(len(cp)), "constant_zero_mae": round(float(np.abs(cp).mean()), 2), "models": {}}
        for name, path in models.items():
            w = load_nnue_numpy(path)
            set_buckets(-1 if int(w["IN"]) == HYBRID_SIZE else int(w["nb"]))
            sec["models"][name] = metrics(forward_numpy(w, x), cp, phase)
        out[split] = sec
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-name", default="phase13")
    ap.add_argument("--out", default=str(REPO / "artifacts/phase13/evals.json"))
    ap.add_argument("--go", default="go nodes 6000")
    ap.add_argument("--sf-depth", type=int, default=12)
    ap.add_argument("--n-tactical", type=int, default=200)
    ap.add_argument("--n-endgame", type=int, default=150)
    ap.add_argument("--n-gm", type=int, default=100)
    args = ap.parse_args(argv)

    sf = chess.engine.SimpleEngine.popen_uci(SF)
    sf.configure({"Threads": 1, "Hash": 64})
    cand = Candidate13(args.model)
    out: dict = {"model": os.path.relpath(args.model, REPO), "search": args.go, "oracle_depth": args.sf_depth}
    try:
        print("eval_quality...", flush=True)
        out["eval_quality"] = eval_quality({args.model_name: args.model})

        print("tactical oracle subset...", flush=True)
        z4, idx4 = sample_positions(str(REPO / "artifacts/phase12/datasets/nnue_sf10/test_v4.npz"), args.n_tactical, 12)
        z3, idx3 = sample_positions(str(REPO / "artifacts/phase12/datasets/nnue_sf10/test_b3.npz"), args.n_tactical, 13)
        tac_boards = []
        for z, idx in ((z4, idx4), (z3, idx3)):
            for i in idx:
                if abs(int(z["cp"][i])) >= 250:
                    b = chess.Board(str(z["fens"][i]))
                    if b.is_valid() and not b.is_game_over():
                        tac_boards.append(b)
        tac_boards = tac_boards[: args.n_tactical]
        out["tactical"] = {"definition": "|SF depth-10 cp| >= 250 rows sampled from frozen test_v4 + gm_broadcast_v3 test",
                           **oracle_regret(cand, tac_boards, sf, args.go, args.sf_depth)}

        print("endgame subset...", flush=True)
        out["endgame"] = {}
        for split, tag in (("artifacts/phase6/gm_broadcast_v3/test.npz", "b3"),
                           ("artifacts/phase7/gm_broadcast_v4/test.npz", "b4")):
            ze, ie = sample_positions(str(REPO / split), args.n_endgame, 21, endgame_flag=True)
            boards_e = [chess.Board(str(ze["fens"][i])) for i in ie if chess.Board(str(ze["fens"][i])).is_valid()]
            out["endgame"][tag] = oracle_regret(cand, boards_e, sf, args.go, args.sf_depth)

        print("gm identity...", flush=True)
        out["gm_identity"] = {}
        for split, tag in (("artifacts/phase6/gm_broadcast_v3/test.npz", "gm_v3_test"),
                           ("artifacts/phase7/gm_broadcast_v4/test.npz", "gm_v4_test")):
            zg, ig = sample_positions(str(REPO / split), args.n_gm, 31)
            boards_g, hmoves = [], []
            for i in ig:
                b = chess.Board(str(zg["fens"][i]))
                if not b.is_valid() or b.is_game_over():
                    continue
                boards_g.append(b)
                hmoves.append(human_top_move(zg, i))
            res = oracle_regret(cand, boards_g, sf, args.go, 10, human_moves=hmoves)
            res["note"] = "candidate has no policy head; agreement is measured on the searched move"
            out["gm_identity"][tag] = res
    finally:
        cand.close()
        sf.quit()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "eval_quality"}, indent=1)[:2500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
