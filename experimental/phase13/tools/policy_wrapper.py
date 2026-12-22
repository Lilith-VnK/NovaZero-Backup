"""UCI proxy that augments nz13 with a legal-move policy head.

Modes:
  search  restrict root search to the policy top-k moves (searchmoves ordered by policy)
  order   pass all legal root moves ordered by policy score via searchmoves
  plain   forward go unchanged (sanity baseline)
The policy head is the numpy export written by policy13.py.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import chess
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from novazero.human_data import features_chess, policy_index_chess


class Policy:
    def __init__(self, path: str):
        z = np.load(path)
        self.emb = z["emb"].astype(np.float32)
        self.b0 = z["b0"].astype(np.float32)
        self.w1 = z["w1"].astype(np.float32)
        self.b1 = z["b1"].astype(np.float32)
        self.wpol = z["w_pol"].astype(np.float32)
        self.bpol = z["b_pol"].astype(np.float32)

    def legal_scores(self, board: chess.Board):
        feats = features_chess(board)
        z = self.emb[feats].sum(axis=0) + self.b0
        z = np.clip(z, 0.0, 1.0)
        h = np.clip(z @ self.w1 + self.b1, 0.0, 1.0)
        logits = h @ self.wpol + self.bpol
        pairs = []
        for m in board.legal_moves:
            pi = policy_index_chess(board, m)
            if 0 <= pi < len(logits):
                pairs.append((float(logits[pi]), m.uci()))
        pairs.sort(key=lambda x: (-x[0], x[1]))
        return pairs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-engine", default=str(REPO / "experimental/phase13/engine/nz13"))
    ap.add_argument("--evalfile", default=str(REPO / "artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13"))
    ap.add_argument("--policy", default=str(REPO / "artifacts/phase13/completion/policy/policy_net.npz"))
    ap.add_argument("--mode", choices=["search", "order", "plain"], default="search")
    ap.add_argument("--k", type=int, default=4)
    args = ap.parse_args(argv)
    policy = Policy(args.policy) if args.mode != "plain" else None
    env = os.environ.copy()
    env["NZ13_EVALFILE"] = args.evalfile
    base = subprocess.Popen([args.base_engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, bufsize=1, env=env)

    def bsend(s):
        base.stdin.write(s + "\n")

    def bflush():
        base.stdin.flush()

    def emit(s):
        sys.stdout.write(s + "\n")
        sys.stdout.flush()

    board = chess.Board()
    board_ready = True
    last_position_cmd = None

    def rebuild_board(cmd: str):
        toks = cmd.split()
        try:
            if toks[1] == "startpos":
                b = chess.Board()
                rest = toks[2:]
            else:
                fi = toks.index("fen")
                mi = toks.index("moves") if "moves" in toks else len(toks)
                b = chess.Board(" ".join(toks[fi + 1:mi]))
                rest = toks[mi:]
            if rest and rest[0] == "moves":
                for u in rest[1:]:
                    b.push_uci(u)
            return b, True
        except Exception:
            return chess.Board(), False

    for raw in sys.stdin:
        line = raw.rstrip("\n")
        cmd = line.strip()
        if not cmd:
            continue
        cmd0 = cmd.split()[0]
        if cmd0 == "position":
            last_position_cmd = line
            board, board_ready = rebuild_board(cmd)
            bsend(line)
            bflush()
        elif cmd0 == "go":
            go_line = line
            if policy is not None and board_ready:
                try:
                    pairs = policy.legal_scores(board)
                    if args.mode == "search":
                        chosen = [u for _, u in pairs[:max(1, args.k)]]
                    else:
                        chosen = [u for _, u in pairs]
                    if chosen:
                        toks = line.split()
                        if "searchmoves" in toks:
                            line = " ".join(toks[:toks.index("searchmoves")])
                        go_line = line + " searchmoves " + " ".join(chosen)
                except Exception:
                    pass
            bsend(go_line)
            bflush()
            while True:
                out = base.stdout.readline()
                if not out:
                    return 1
                emit(out.rstrip("\n"))
                if out.startswith("bestmove"):
                    break
        elif cmd0 in ("uci", "isready", "eval", "perft"):
            bsend(line)
            bflush()
            term = {"uci": "uciok", "isready": "readyok", "eval": "NNUE eval",
                    "perft": "perft "}[cmd0]
            while True:
                out = base.stdout.readline()
                if not out:
                    return 1
                emit(out.rstrip("\n"))
                if out.startswith(term):
                    break
        elif cmd0 == "quit":
            bsend("quit")
            bflush()
            try:
                base.wait(timeout=3)
            except Exception:
                base.kill()
            break
        else:
            if cmd0 == "ucinewgame":
                board = chess.Board()
                board_ready = True
            bsend(line)
            bflush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
