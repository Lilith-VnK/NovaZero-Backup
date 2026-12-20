"""Diagnostic: compare Phase 13 model predictions on search-reached (engine match) positions vs SF."""
import json
import sys
from pathlib import Path

import chess
import chess.pgn
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from experimental.phase13.tools import train_hkp as T  # noqa: E402

PGN = REPO / "artifacts/phase13/benchmarks/nz13_kb8_h128_wd_vs_nz12_nodes6000.pgn"
SF = str(REPO / "tools/stockfish/stockfish/stockfish-linux-x86-64-universal")


def sf_eval(fens):
    import subprocess
    p = subprocess.Popen([SF], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    def send(s):
        p.stdin.write(s + "\n"); p.stdin.flush()
    send("uci")
    while not p.stdout.readline().startswith("uciok"):
        pass
    send("isready")
    while p.stdout.readline().strip() != "readyok":
        pass
    out = []
    for fen in fens:
        send("position fen " + fen)
        send("go depth 10")
        score = None
        while True:
            l = p.stdout.readline()
            if " score " in l and " pv " in l:
                score = l.split(" score ")[1].split(" pv ")[0]
            if l.startswith("bestmove"):
                break
        if score is None:
            cp = 0
        elif score.startswith("mate"):
            n = int(score.split()[1]); cp = 15000 if n > 0 else -15000
        else:
            cp = int(score.split()[1])
        out.append(max(-1500, min(1500, cp)))
    send("quit")
    p.wait(timeout=5)
    return np.array(out, dtype=np.float32)


def main():
    fens = []
    with open(PGN) as fh:
        for gi in range(12):
            g = chess.pgn.read_game(fh)
            if g is None:
                break
            b = chess.Board()
            for ply, mv in enumerate(g.mainline_moves()):
                b.push(mv)
                if ply >= 8 and ply % 2 == 0:
                    fens.append(b.fen())
    fens = fens[:120]
    cp = sf_eval(fens)
    res = {}
    for name, model, nb in (("kb8_h128_wd", "kb8_h128_wd", 8), ("kb1_h256", "kb1_h256", 1)):
        T.set_buckets(nb)
        w = T.load_nnue_numpy(str(REPO / f"artifacts/phase13/models/{model}/nnue_hkp.nz13"))
        x = T.extract_features(fens, nb)
        pred = T.forward_numpy(w, x)
        err = pred - cp
        res[name] = {"n": len(fens), "mae_cp": round(float(np.abs(err).mean()), 2),
                     "pearson": round(float(np.corrcoef(pred, cp)[0, 1]), 4),
                     "pred_std": round(float(pred.std()), 1), "sf_std": round(float(cp.std()), 1),
                     "mean_pred": round(float(pred.mean()), 1), "mean_sf": round(float(cp.mean()), 1)}
    out = REPO / "artifacts/phase13/ood_diagnostic.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
