"""Phase 12 evaluation: eval quality, tactical subset, endgame subset, GM-identity agreement.

All Stockfish use is an evaluation oracle on frozen test sets; Maia is never used here.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import chess
import chess.engine
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from experimental.phase12.tools.train import forward_numpy, load_nnue_numpy  # noqa: E402

SF = str(REPO / "tools/stockfish/stockfish/stockfish-linux-x86-64-universal")
ENGINE = str(REPO / "experimental/phase12/engine/nz12")
DS = REPO / "artifacts/phase12/datasets/nnue_sf10"
MODELS = REPO / "artifacts/phase12/models"


def sf_score(info, color) -> int:
    return int(info["score"].pov(color).score(mate_score=10000))


class Candidate:
    def __init__(self, model_path: str):
        env = os.environ.copy()
        env["NZ12_EVALFILE"] = str(model_path)
        self.p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1, env=env)
        self._send("uci")
        while not self.p.stdout.readline().startswith("uciok"):
            pass
        self._send("isready")
        while self.p.stdout.readline().strip() != "readyok":
            pass
        self._send("ucinewgame")

    def _send(self, s: str):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def bestmove(self, fen: str, go: str) -> str:
        self._send(f"position fen {fen}")
        self._send(go)
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine closed")
            if line.startswith("bestmove "):
                return line.split()[1]

    def close(self):
        try:
            self._send("quit")
            self.p.wait(timeout=3)
        except Exception:
            self.p.kill()


def eval_quality() -> dict:
    models = {}
    for name in ("main", "h128", "wdl_game"):
        path = MODELS / name / f"nnue768_{name}.nz12"
        if path.exists():
            models[name] = load_nnue_numpy(str(path))
    out = {}
    for split in ("test_v4", "test_b3", "test_b4"):
        z = np.load(DS / f"{split}.npz", allow_pickle=True)
        fens = [str(x) for x in z["fens"]]
        cp = z["cp"].astype(np.float64)
        phase = z["phase"]
        sec = {"n": len(fens), "target_cp_mean": float(cp.mean()), "target_cp_std": float(cp.std()),
               "constant_zero_mae": float(np.abs(cp).mean()), "models": {}}
        for name, w in models.items():
            pred = forward_numpy(w, fens).astype(np.float64)
            err = pred - cp
            row = {
                "mae_cp": float(np.abs(err).mean()),
                "rmse_cp": float(np.sqrt((err ** 2).mean())),
                "bias_cp": float(err.mean()),
                "pearson": float(np.corrcoef(pred, cp)[0, 1]) if pred.std() > 0 else 0.0,
                "sign_accuracy": float((np.sign(pred) == np.sign(cp)).mean()),
                "sign_accuracy_nontiny": float((np.sign(pred) == np.sign(cp))[np.abs(cp) >= 100].mean()),
                "phases": {},
            }
            for ph, nm in ((0, "opening"), (1, "middlegame"), (2, "endgame")):
                m = phase == ph
                if m.sum():
                    row["phases"][nm] = {
                        "n": int(m.sum()),
                        "mae_cp": float(np.abs(err[m]).mean()),
                        "pearson": float(np.corrcoef(pred[m], cp[m])[0, 1]) if pred[m].std() > 0 else 0.0,
                        "sign_accuracy": float((np.sign(pred[m]) == np.sign(cp[m])).mean()),
                    }
            sec["models"][name] = row
        out[split] = sec
    return out


def oracle_regret(cand: Candidate, boards: list[chess.Board], sf: chess.engine.SimpleEngine,
                  go: str, depth: int, human_moves: list[str | None] | None = None) -> dict:
    losses, losses_human, hits50, blunders200, mate_found, mate_total = [], [], 0, 0, 0, 0
    top1 = 0
    cache: dict[tuple[str, str], int | None] = {}
    for i, b in enumerate(boards):
        fen = b.fen()
        root_info = sf.analyse(b, chess.engine.Limit(depth=depth))
        root_cp = sf_score(root_info, b.turn)
        is_mate = root_info["score"].pov(b.turn).is_mate() and root_cp > 5000
        uci = cand.bestmove(fen, go)
        try:
            mv = chess.Move.from_uci(uci)
        except Exception:
            mv = None
        if mv is None or mv not in b.legal_moves:
            losses.append(10000)
            continue
        child = b.copy()
        child.push(mv)
        key = (fen, uci)
        if key not in cache:
            info = sf.analyse(child, chess.engine.Limit(depth=depth))
            cache[key] = -sf_score(info, child.turn)
        cp = cache[key]
        loss = max(0, root_cp - cp) if cp is not None else 10000
        losses.append(loss)
        if loss <= 50:
            hits50 += 1
        if loss > 200:
            blunders200 += 1
        if is_mate:
            mate_total += 1
            if cp >= 5000:
                mate_found += 1
        if human_moves is not None:
            hm = human_moves[i]
            if hm is not None and uci == hm:
                top1 += 1
            if hm is not None:
                try:
                    hmv = chess.Move.from_uci(hm)
                    if hmv in b.legal_moves:
                        hc = b.copy()
                        hc.push(hmv)
                        hkey = (fen, hm)
                        if hkey not in cache:
                            hi = sf.analyse(hc, chess.engine.Limit(depth=depth))
                            cache[hkey] = -sf_score(hi, hc.turn)
                        if cache[hkey] is not None:
                            losses_human.append(max(0, root_cp - cache[hkey]))
                except Exception:
                    pass
    arr = np.array(losses, dtype=np.float64)
    res = {
        "n": int(len(arr)),
        "mean_cp_loss": float(arr.mean()),
        "median_cp_loss": float(np.median(arr)),
        "p90_cp_loss": float(np.percentile(arr, 90)),
        "hit_rate_loss_le_50cp": float(hits50 / max(len(arr), 1)),
        "blunder_rate_loss_gt_200cp": float(blunders200 / max(len(arr), 1)),
        "mate_positions": mate_total,
        "mate_found": mate_found,
    }
    if losses_human:
        ha = np.array(losses_human, dtype=np.float64)
        res["human_top_move"] = {"n": int(len(ha)), "mean_cp_loss": float(ha.mean()),
                                 "median_cp_loss": float(np.median(ha))}
        res["top1_human_agreement"] = float(top1 / max(len(ha), 1))
    return res


def sample_positions(split: str, n: int, seed: int, endgame_flag: bool | None = None):
    z = np.load(split, allow_pickle=True)
    idx = np.arange(len(z["fens"]))
    if endgame_flag is not None and "endgame" in z.files:
        idx = idx[z["endgame"].astype(bool) == endgame_flag]
    rng = np.random.default_rng(seed)
    if len(idx) > n:
        idx = np.sort(rng.choice(idx, size=n, replace=False))
    return z, idx


def human_top_move(z, i) -> str | None:
    from novazero.board import Board as NBoard, move_uci
    from novazero.encoding import legal_policy_map
    b = NBoard(str(z["fens"][i]))
    pmap = legal_policy_map(b)
    L = int(z["pol_len"][i])
    if L <= 0:
        return None
    idx = z["pol_idx"][i, :L].astype(np.int64)
    prob = z["pol_prob"][i, :L].astype(np.float64)
    act = int(idx[int(np.argmax(prob))])
    mv = pmap.get(act)
    return move_uci(mv) if mv is not None else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODELS / "main/nnue768_main.nz12"))
    ap.add_argument("--out", default=str(REPO / "artifacts/phase12/evals.json"))
    ap.add_argument("--go", default="go nodes 6000")
    ap.add_argument("--sf-depth", type=int, default=12)
    ap.add_argument("--n-tactical", type=int, default=200)
    ap.add_argument("--n-endgame", type=int, default=150)
    ap.add_argument("--n-gm", type=int, default=100)
    args = ap.parse_args(argv)

    sf = chess.engine.SimpleEngine.popen_uci(SF)
    sf.configure({"Threads": 1, "Hash": 64})
    cand = Candidate(args.model)
    out: dict = {"model": os.path.relpath(args.model, REPO), "search": args.go, "oracle_depth": args.sf_depth}
    try:
        print("eval_quality...", flush=True)
        out["eval_quality"] = eval_quality()

        print("tactical oracle subset...", flush=True)
        z4, idx4 = sample_positions(str(DS / "test_v4.npz"), args.n_tactical, 12)
        z3, idx3 = sample_positions(str(DS / "test_b3.npz"), args.n_tactical, 13)
        tac_boards = []
        for z, idx in ((z4, idx4), (z3, idx3)):
            for i in idx:
                cp = int(z["cp"][i])
                if abs(cp) >= 250:
                    b = chess.Board(str(z["fens"][i]))
                    if b.is_valid() and not b.is_game_over():
                        tac_boards.append(b)
        tac_boards = tac_boards[: args.n_tactical]
        out["tactical"] = {"definition": "|SF depth-10 cp| >= 250 rows sampled from frozen test_v4 + gm_broadcast_v3 test",
                           **oracle_regret(cand, tac_boards, sf, args.go, args.sf_depth)}

        print("endgame subset...", flush=True)
        out["endgame"] = {}
        for split, tag in (("gm_broadcast_v3/test.npz", "b3"), ("gm_broadcast_v4/test.npz", "b4")):
            zp = REPO / "artifacts/phase6" / split if tag == "b3" else REPO / "artifacts/phase7" / split
            ze, ie = sample_positions(str(zp), args.n_endgame, 21, endgame_flag=True)
            boards_e = [chess.Board(str(ze["fens"][i])) for i in ie if chess.Board(str(ze["fens"][i])).is_valid()]
            out["endgame"][tag] = oracle_regret(cand, boards_e, sf, args.go, args.sf_depth)

        print("gm identity...", flush=True)
        out["gm_identity"] = {}
        for split, tag in (("gm_broadcast_v3/test.npz", "gm_v3_test"), ("gm_broadcast_v4/test.npz", "gm_v4_test")):
            zp = (REPO / "artifacts/phase6" / split) if tag == "gm_v3_test" else (REPO / "artifacts/phase7" / split)
            zg, ig = sample_positions(str(zp), args.n_gm, 31)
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
    print(json.dumps({k: v for k, v in out.items() if k != "eval_quality"}, indent=1)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
