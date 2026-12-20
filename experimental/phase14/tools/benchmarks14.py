"""NovaZero Phase 14: frozen tactical + endgame benchmarks.

build: draws positions only from frozen test splits (never training data), labels them with
       Stockfish (multiPV=3, plus null-move eval), assigns motif/endgame categories with
       deterministic geometric detectors, re-labels the selected rows at a deeper oracle
       depth, and freezes the file with a sha256 manifest.
run:   evaluates a UCI candidate on the frozen rows (parallel), computing SF-oracle cp loss,
       exact/top-3 move match, blunder/missed-win/missed-defense rates per category.

Usage:
  python3 -m experimental.phase14.tools.benchmarks14 build --config configs/phase14_bench.yaml
  python3 -m experimental.phase14.tools.benchmarks14 run --frozen <json> --candidate-cmd ... \
      --candidate-env NZ14_EVALFILE=... --candidate-name ... --go "nodes 6000" --out <json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import time
from pathlib import Path

import chess
import chess.engine
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
VAL = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 20000}
TACTICAL_CATS = [
    "forced_mate", "mate_threat", "sacrifice", "hanging_piece", "fork", "pin", "skewer",
    "discovered_attack", "quiet_tactical", "defensive_resource", "zugzwang_tactic",
    "multi_move_combination",
]
ENDGAME_CATS = [
    "king_pawn_ending", "rook_ending", "minor_piece_ending", "queen_ending",
    "bishop_pair", "opposite_colored_bishops", "passed_pawn", "zugzwang_endgame",
]
SPLITS = [
    ("test_b4_clean", "artifacts/phase13/datasets/test_b4_clean.npz"),
    ("test_v4", "artifacts/phase12/datasets/nnue_sf10/test_v4.npz"),
    ("test_b3", "artifacts/phase12/datasets/nnue_sf10/test_b3.npz"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def see_recapture(board: chess.Board, to: int, stm: bool, target_val: int) -> int:
    atk = board.attackers(stm, to)
    if not atk:
        return 0
    from_ = min(atk, key=lambda s: VAL[board.piece_at(s).piece_type])
    pc = board.piece_at(from_)
    b = board.copy(stack=False)
    b.remove_piece_at(from_)
    gain = target_val - see_recapture(b, to, not stm, VAL[pc.piece_type])
    return max(0, gain)


def see(board: chess.Board, move: chess.Move) -> int:
    victim = board.piece_at(move.to_square)
    if victim is None:
        return 0
    pc = board.piece_at(move.from_square)
    b = board.copy(stack=False)
    b.remove_piece_at(move.from_square)
    b.remove_piece_at(move.to_square)
    new_type = move.promotion or pc.piece_type
    b.set_piece_at(move.to_square, chess.Piece(new_type, pc.color))
    attacker_val = VAL[new_type]
    return VAL[victim.piece_type] - see_recapture(b, move.to_square, not pc.color, attacker_val)


def ray_squares(sq: int, df: int, dr: int):
    f, r = sq & 7, sq >> 3
    while True:
        f += df
        r += dr
        if f < 0 or f > 7 or r < 0 or r > 7:
            return
        yield r * 8 + f


def slider_dirs(pt: int):
    if pt == chess.BISHOP:
        return ((1, 1), (1, -1), (-1, 1), (-1, -1))
    if pt == chess.ROOK:
        return ((1, 0), (-1, 0), (0, 1), (0, -1))
    if pt == chess.QUEEN:
        return ((1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1))
    return ()


def count_skewers(board: chess.Board, color: bool) -> int:
    cnt = 0
    enemy = not color
    for sq in chess.SquareSet(board.occupied_co[color]):
        pc = board.piece_at(sq)
        if pc.piece_type not in (chess.BISHOP, chess.ROOK, chess.QUEEN):
            continue
        for df, dr in slider_dirs(pc.piece_type):
            seq = []
            for t in ray_squares(sq, df, dr):
                p = board.piece_at(t)
                if p is not None:
                    seq.append((t, p))
                    if len(seq) == 2:
                        break
            if len(seq) == 2 and seq[0][1].color == enemy and seq[1][1].color == enemy:
                if VAL[seq[0][1].piece_type] >= 300 and VAL[seq[1][1].piece_type] >= 300:
                    cnt += 1
    return cnt


def count_xray_through(board: chess.Board, blocker_sq: int, color: bool) -> int:
    cnt = 0
    for sq in chess.SquareSet(board.occupied_co[color]):
        pc = board.piece_at(sq)
        if pc.piece_type not in (chess.BISHOP, chess.ROOK, chess.QUEEN):
            continue
        for df, dr in slider_dirs(pc.piece_type):
            first = None
            for t in ray_squares(sq, df, dr):
                if board.piece_at(t) is not None:
                    first = t
                    break
            if first != blocker_sq:
                continue
            # pieces strictly behind blocker_sq on the same ray
            f, r = sq & 7, sq >> 3
            while (f & 7, r) != (blocker_sq & 7, blocker_sq >> 3):
                f += df
                r += dr
            f += df
            r += dr
            while 0 <= f <= 7 and 0 <= r <= 7:
                p = board.piece_at(r * 8 + f)
                if p is not None:
                    if p.color != color and (VAL[p.piece_type] >= 300 or p.piece_type == chess.KING):
                        cnt += 1
                    break
                f += df
                r += dr
    return cnt


def tactical_motifs(board: chess.Board, move: chess.Move, root_cp: int, root_mate: bool,
                    gap: int, pv: list[str], null_cp: int | None) -> list[str]:
    if move not in board.legal_moves:
        return []
    mot = []
    before_king_ring = count_king_attacks(board, board.turn)
    after = board.copy(stack=False)
    after.push(move)
    mover = not after.turn
    s = see(board, move)
    cap = board.is_capture(move)
    promo = move.promotion is not None
    if root_mate and root_cp > 0:
        mot.append("forced_mate")
    if not root_mate and root_cp >= 250 and gap >= 80 and after.is_check():
        replies = list(after.legal_moves)
        if len(replies) <= 3:
            mot.append("mate_threat")
    if s <= -100 and root_cp >= 100 and gap >= 50:
        mot.append("sacrifice")
    if cap and s >= 100:
        mot.append("hanging_piece")
    moved = after.piece_at(move.to_square)
    if moved is not None:
        atk = after.attacks(move.to_square)
        victims = [sq for sq in chess.SquareSet(atk) if after.piece_at(sq) and after.piece_at(sq).color != mover
                   and (VAL[after.piece_at(sq).piece_type] >= 300 or after.piece_at(sq).piece_type == chess.KING)]
        if len(victims) >= 2 and gap >= 30:
            mot.append("fork")
    new_pins = 0
    for sq in chess.SquareSet(after.occupied_co[not mover]):
        if after.piece_at(sq).piece_type == chess.KING:
            continue
        if after.is_pinned(not mover, sq) and not board.is_pinned(not mover, sq):
            new_pins += 1
    if new_pins > 0 and gap >= 30:
        mot.append("pin")
    if count_skewers(after, mover) > count_skewers(board, mover) and gap >= 30:
        mot.append("skewer")
    if count_xray_through(board, move.from_square, mover) > 0:
        # moved piece uncovered an own slider attack on a valuable enemy piece
        if gap >= 30:
            mot.append("discovered_attack")
    if (not cap) and (not promo) and root_cp >= 150 and gap >= 120:
        mot.append("quiet_tactical")
    if (board.is_check() or root_cp <= -50) and (not (root_mate and root_cp > 0)) and gap >= 80:
        mot.append("defensive_resource")
    if null_cp is not None and root_cp - null_cp <= -50:
        mot.append("zugzwang_tactic")
    if root_cp >= 150 and len(pv) >= 4 and gap >= 80:
        mot.append("multi_move_combination")
    return mot


def count_king_attacks(board: chess.Board, color: bool) -> int:
    k = board.king(not color)
    if k is None:
        return 0
    ring = chess.SquareSet(chess.BB_KING_ATTACKS[k])
    cnt = 0
    for sq in chess.SquareSet(board.occupied_co[color]):
        pc = board.piece_at(sq)
        if pc.piece_type == chess.KING:
            continue
        if chess.SquareSet(board.attacks(sq)) & ring:
            cnt += 1
    return cnt


def is_passed_pawn(board: chess.Board, sq: int) -> bool:
    color = board.color_at(sq)
    f, r = sq & 7, sq >> 3
    step = 1 if color == chess.WHITE else -1
    targets = 0
    rr = r + step
    while 0 <= rr <= 7:
        for ff in (f - 1, f, f + 1):
            if 0 <= ff <= 7:
                targets |= 1 << (rr * 8 + ff)
        rr += step
    return not (board.pieces_mask(chess.PAWN, not color) & targets)


def endgame_cats(board: chess.Board, root_cp: int, null_cp: int | None) -> list[str]:
    pieces = list(board.piece_map().values())
    types = [p.piece_type for p in pieces]
    has_q, has_r = chess.QUEEN in types, chess.ROOK in types
    minors = [p for p in pieces if p.piece_type in (chess.KNIGHT, chess.BISHOP)]
    has_pawn = chess.PAWN in types
    npm = sum(VAL[t] for t in types if t not in (chess.PAWN, chess.KING))
    cats = []
    if not has_q and not has_r and not minors:
        cats.append("king_pawn_ending")
    if has_r and not has_q and npm <= 1100:
        cats.append("rook_ending")
    if not has_q and not has_r and minors:
        cats.append("minor_piece_ending")
    if has_q and npm <= 1700:
        cats.append("queen_ending")
    for color in (chess.WHITE, chess.BLACK):
        bs = board.pieces(chess.BISHOP, color)
        if len(bs) >= 2 and not has_q and not has_r:
            cats.append("bishop_pair")
    wb, bb = board.pieces(chess.BISHOP, chess.WHITE), board.pieces(chess.BISHOP, chess.BLACK)
    if len(wb) == 1 and len(bb) == 1 and not has_q and not has_r:
        w = next(iter(wb)); b = next(iter(bb))
        if ((chess.square_file(w) + chess.square_rank(w)) & 1) != ((chess.square_file(b) + chess.square_rank(b)) & 1):
            cats.append("opposite_colored_bishops")
    for color in (chess.WHITE, chess.BLACK):
        if any(is_passed_pawn(board, sq) for sq in board.pieces(chess.PAWN, color)):
            cats.append("passed_pawn")
            break
    if null_cp is not None and root_cp - null_cp <= -40:
        cats.append("zugzwang_endgame")
    return cats


_SF = None
_SF_ARGS = None


def _sf_init(binary: str, depth: int, hash_mb: int):
    global _SF, _SF_ARGS
    _SF_ARGS = (binary, hash_mb)
    _SF = chess.engine.SimpleEngine.popen_uci(str(ROOT / binary), timeout=120)
    _SF.configure({"Threads": 1, "Hash": hash_mb})


def _sf_restart():
    try:
        _SF.quit()
    except Exception:
        pass
    _sf_init(_SF_ARGS[0], 0, _SF_ARGS[1])


def _oracle_chunk(args):
    global _SF
    rows, depth = args
    if _SF is None:
        _sf_init(_SF_ARGS[0], 0, _SF_ARGS[1])
    out = []
    for fen in rows:
        b = chess.Board(fen)
        try:
            infos = _SF.analyse(b, chess.engine.Limit(depth=depth), multipv=3, info=chess.engine.INFO_ALL)
        except chess.engine.EngineTerminatedError:
            _sf_restart()
            infos = _SF.analyse(b, chess.engine.Limit(depth=depth), multipv=3, info=chess.engine.INFO_ALL)
        if isinstance(infos, dict):
            infos = [infos]
        pvs = []
        for inf in infos:
            sc = inf["score"].pov(b.turn)
            v = sc.score(mate_score=10000)
            pvs.append({"move": inf["pv"][0].uci() if inf.get("pv") else None,
                        "cp": int(v), "is_mate": sc.is_mate(),
                        "mate": sc.mate() if sc.is_mate() else None,
                        "pv": [m.uci() for m in inf.get("pv", [])][:8]})
        pvs.sort(key=lambda x: -x["cp"])
        root = pvs[0]
        gap = root["cp"] - pvs[1]["cp"] if len(pvs) > 1 else 0
        null_cp = None
        # A null move in check is an illegal position that crashes Stockfish.
        if not b.is_check():
            try:
                nb = b.copy(stack=False)
                nb.push(chess.Move.null())
                ninf = _SF.analyse(nb, chess.engine.Limit(depth=max(6, depth - 4)))
                scn = ninf["score"].pov(nb.turn)
                null_cp = -int(scn.score(mate_score=10000))
            except chess.engine.EngineTerminatedError:
                _sf_restart()
            except Exception:
                null_cp = None
        out.append({"fen": fen, "root_cp": int(root["cp"]), "root_is_mate": bool(root["is_mate"]),
                    "root_mate": root["mate"], "best_move": root["move"], "pv": root["pv"],
                    "top_moves": [p["move"] for p in pvs if p["move"]],
                    "second_gap": int(gap), "null_cp": null_cp,
                    "multi_pv": pvs[:3]})
    # Close the engine at chunk end: pool workers are terminated on close, which would
    # otherwise leave Stockfish children running as orphans and competing for CPU.
    try:
        _SF.quit()
    except Exception:
        pass
    _SF = None
    return out


def reserve_zugzwang(pool, order, counts_t, counts_e, quota_t, quota_e):
    """Assign zugzwang positions to their two categories before the greedy passes.

    The tactical and endgame passes take the first matching category in list order, so
    zugzwang positions (last in both lists) are otherwise consumed under earlier categories
    and one of the two zugzwang categories ends up empty. Qualifying positions alternate
    between zugzwang_endgame and zugzwang_tactic (endgame first on ties).
    """
    chosen, reserved = [], set()
    for k in order:
        r = pool[int(k)]
        if r["null_cp"] is None or r["root_cp"] - r["null_cp"] > -40:
            continue
        board = chess.Board(r["fen"])
        cats = endgame_cats(board, r["root_cp"], r["null_cp"])
        if "zugzwang_endgame" not in cats:
            continue
        tac_ok = r["root_cp"] - r["null_cp"] <= -50 and counts_t["zugzwang_tactic"] < quota_t
        end_ok = counts_e["zugzwang_endgame"] < quota_e
        if not tac_ok and not end_ok:
            continue
        if end_ok and (not tac_ok or counts_e["zugzwang_endgame"] <= counts_t["zugzwang_tactic"]):
            counts_e["zugzwang_endgame"] += 1
            chosen.append({**r, "suite": "endgame", "category": "zugzwang_endgame",
                           "endgame_cats": cats})
        else:
            mot = ["zugzwang_tactic"]
            if r.get("best_move"):
                try:
                    mv = chess.Move.from_uci(r["best_move"])
                    mot = tactical_motifs(board, mv, r["root_cp"], r["root_is_mate"],
                                          r["second_gap"], r["pv"], r["null_cp"])
                except Exception:
                    mot = ["zugzwang_tactic"]
            counts_t["zugzwang_tactic"] += 1
            chosen.append({**r, "suite": "tactical", "category": "zugzwang_tactic",
                           "motifs": mot})
        reserved.add(r["fen"])
    return chosen, reserved


def build(cfg: dict) -> dict:
    t0 = time.time()
    seed = int(cfg["seed"])
    rng = np.random.default_rng(seed)
    sf = cfg["sf"]
    workers = int(cfg["workers"])
    pool = []
    seen = set()
    for split, rel in SPLITS:
        d = np.load(ROOT / rel, allow_pickle=True)
        fens, cp, phase = d["fens"], d["cp"], d["phase"]
        idxs = np.where((np.abs(cp) >= 150) | (phase == 2) | (np.abs(cp) >= 50))[0]
        if len(idxs) > int(cfg["stage1_per_split"]):
            idxs = np.sort(rng.choice(idxs, size=int(cfg["stage1_per_split"]), replace=False))
        # Keep every endgame position (phase==2) on top of the random sample: zugzwang
        # positions are rare enough that the random sample misses most of them.
        idxs = np.unique(np.concatenate([idxs, np.where(phase == 2)[0]]))
        for i in idxs:
            fen = str(fens[i])
            if fen in seen:
                continue
            b = chess.Board(fen)
            if b.is_game_over():
                continue
            seen.add(fen)
            pool.append({"split": split, "split_index": int(i), "fen": fen,
                         "label_cp": float(cp[i]), "phase": int(phase[i])})
    print(f"stage1 pool {len(pool)} unique positions", flush=True)
    ctx = mp.get_context("fork")
    chunks = [pool[i::workers] for i in range(workers)]
    with ctx.Pool(workers, initializer=_sf_init,
                  initargs=(sf["binary"], int(cfg["stage1_depth"]), int(sf["hash_mb"]))) as p:
        res = p.map(_oracle_chunk, [([r["fen"] for r in ch], int(cfg["stage1_depth"])) for ch in chunks if ch])
    orc = {r["fen"]: r for ch in res for r in ch}
    for r in pool:
        r.update(orc[r["fen"]])
    # Select tactical rows, balanced per category.
    quota_t = int(cfg["tactical_per_category"])
    quota_e = int(cfg["endgame_per_category"])
    chosen_t, counts_t = [], {c: 0 for c in TACTICAL_CATS}
    chosen_e, counts_e = [], {c: 0 for c in ENDGAME_CATS}
    chosen_fens = set()
    order = rng.permutation(len(pool))
    chosen_z, z_fens = reserve_zugzwang(pool, order, counts_t, counts_e, quota_t, quota_e)
    chosen_fens |= z_fens
    for k in order:
        r = pool[int(k)]
        if r["fen"] in chosen_fens:
            continue
        b = chess.Board(r["fen"])
        mv = None
        if r["best_move"]:
            try:
                mv = chess.Move.from_uci(r["best_move"])
            except Exception:
                mv = None
        if mv is None:
            continue
        mot = tactical_motifs(b, mv, r["root_cp"], r["root_is_mate"], r["second_gap"],
                              r["pv"], r["null_cp"])
        pick = None
        for c in TACTICAL_CATS:
            if c in mot and counts_t[c] < quota_t:
                pick = c
                break
        if pick is not None:
            counts_t[pick] += 1
            chosen_t.append({**r, "suite": "tactical", "category": pick, "motifs": mot})
            chosen_fens.add(r["fen"])
    for k in order:
        r = pool[int(k)]
        if r["fen"] in chosen_fens:
            continue
        b = chess.Board(r["fen"])
        cats = endgame_cats(b, r["root_cp"], r["null_cp"])
        pick = None
        for c in ENDGAME_CATS:
            if c in cats and counts_e[c] < quota_e:
                pick = c
                break
        if pick is not None:
            counts_e[pick] += 1
            chosen_e.append({**r, "suite": "endgame", "category": pick, "endgame_cats": cats})
            chosen_fens.add(r["fen"])
    selected = chosen_z + chosen_t + chosen_e
    print("selected", len(chosen_t), "tactical", counts_t, "|", len(chosen_e), "endgame", counts_e,
          f"| zugzwang reserved {len(chosen_z)} t={time.time()-t0:.1f}s", flush=True)
    # Stage 2: deeper oracle for selected rows.
    chunks = [selected[i::workers] for i in range(workers)]
    with ctx.Pool(workers, initializer=_sf_init,
                  initargs=(sf["binary"], int(cfg["oracle_depth"]), int(sf["hash_mb"]))) as p:
        res = p.map(_oracle_chunk, [([r["fen"] for r in ch], int(cfg["oracle_depth"])) for ch in chunks if ch])
    deep = {r["fen"]: r for ch in res for r in ch}
    rows = []
    for r in selected:
        dr = deep[r["fen"]]
        rows.append({**r, "stage1": {k: r[k] for k in ("root_cp", "best_move", "second_gap", "null_cp")},
                     **dr})
    # Oracle labels can overturn a stage-1 zugzwang verdict (the null probe is shallower
    # there); keep only rows that still satisfy their zugzwang rule at oracle depth.
    kept = []
    for r in rows:
        if r["category"] == "zugzwang_endgame":
            if r.get("null_cp") is None or r["root_cp"] - r["null_cp"] > -40:
                counts_e[r["category"]] -= 1
                continue
        elif r["category"] == "zugzwang_tactic":
            if r.get("null_cp") is None or r["root_cp"] - r["null_cp"] > -50:
                counts_t[r["category"]] -= 1
                continue
        kept.append(r)
    rows = kept
    out = {
        "protocol": "phase14_tactical_endgame_v1",
        "seed": seed,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sources": [{"split": s, "path": rel, "sha256": sha256_file(ROOT / rel)} for s, rel in SPLITS],
        "training_overlap": "0 (see artifacts/phase14/preservation/leakage_audit.json)",
        "oracle": {"binary": sf["binary"], "sha256": sha256_file(ROOT / sf["binary"]),
                   "stage1_depth": int(cfg["stage1_depth"]), "oracle_depth": int(cfg["oracle_depth"]),
                   "multipv": 3},
        "selection": {"stage1_per_split": int(cfg["stage1_per_split"]),
                      "tactical_per_category": quota_t, "endgame_per_category": quota_e,
                      "tactical_counts": counts_t, "endgame_counts": counts_e},
        "category_rules": {
            "forced_mate": "SF oracle mate score for side to move (depth oracle)",
            "mate_threat": "not mate, root_cp>=250, gap>=80, bestmove gives check with <=3 replies",
            "sacrifice": "SEE(bestmove)<=-100, root_cp>=100, gap>=50",
            "hanging_piece": "bestmove is a capture with SEE>=100",
            "fork": "moved piece attacks >=2 enemy pieces of value>=300 (or king), gap>=30",
            "pin": "bestmove newly pins an enemy non-king piece, gap>=30",
            "skewer": "bestmove creates a new slider skewer of two enemy pieces >=300, gap>=30",
            "discovered_attack": "bestmove uncovers own slider attack through from-square on enemy >=300, gap>=30",
            "quiet_tactical": "non-capture non-promotion, root_cp>=150, gap>=120",
            "defensive_resource": "position in check or root_cp<=-50, not winning mate, gap>=80",
            "zugzwang_tactic": "root_cp - null_cp <= -50",
            "multi_move_combination": "root_cp>=150, SF PV length>=4, gap>=80",
            "endgame": "material/positional rules (king_pawn, rook, minor, queen, bishop_pair, "
                       "opposite_colored_bishops, passed_pawn, zugzwang_endgame null-move diff<=-40)",
        },
        "n": len(rows), "rows": rows,
    }
    out_path = ROOT / cfg["out"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1))
    manifest = {"path": cfg["out"], "sha256": sha256_file(out_path), "n": len(rows),
                "tactical": sum(1 for r in rows if r["suite"] == "tactical"),
                "endgame": sum(1 for r in rows if r["suite"] == "endgame"),
                "created_utc": out["created_utc"], "elapsed_s": round(time.time() - t0, 1)}
    (out_path.parent / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("FROZEN", json.dumps(manifest), flush=True)
    return manifest


class UciCand:
    def __init__(self, cmd: str, env_extra: dict, options: list[tuple[str, str]]):
        env = os.environ.copy()
        env.update(env_extra)
        self.p = subprocess.Popen(cmd.split(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1, env=env)
        self.send("uci")
        while True:
            l = self.readline()
            if l.startswith("uciok"):
                break
        for k, v in options:
            self.send(f"setoption name {k} value {v}")
        self.send("isready")
        while self.readline().strip() != "readyok":
            pass
        self.send("ucinewgame")

    def send(self, s: str):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def readline(self) -> str:
        l = self.p.stdout.readline()
        if not l:
            raise RuntimeError("candidate closed")
        return l.strip()

    def analyse(self, fen: str, go: str) -> tuple[str, dict]:
        self.send(f"position fen {fen}")
        self.send(go if go.startswith("go ") else "go " + go)
        info = {}
        while True:
            l = self.readline()
            if l.startswith("info "):
                toks = l.split()
                for i, t in enumerate(toks):
                    if t == "depth" and i + 1 < len(toks):
                        try: info["depth"] = int(toks[i + 1])
                        except ValueError: pass
                    elif t == "nodes" and i + 1 < len(toks):
                        try: info["nodes"] = int(toks[i + 1])
                        except ValueError: pass
                    elif t == "score" and i + 2 < len(toks):
                        typ, val = toks[i + 1], toks[i + 2]
                        try: info["score"] = int(val) if typ == "cp" else f"mate {val}"
                        except ValueError: info["score"] = val
            elif l.startswith("bestmove"):
                toks = l.split()
                return (toks[1] if len(toks) > 1 else "none"), info

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=3)
        except Exception:
            self.p.kill()


_W_CAND = None
_W_SF = None
_W_CHILD_DEPTH = 14


def _run_init(cand_cmd, cand_env, cand_opts, sf_binary, child_depth, hash_mb):
    global _W_CAND, _W_SF, _W_CHILD_DEPTH
    _W_CHILD_DEPTH = child_depth
    _W_CAND = UciCand(cand_cmd, cand_env, cand_opts)
    _W_SF = chess.engine.SimpleEngine.popen_uci(str(ROOT / sf_binary), timeout=120)
    _W_SF.configure({"Threads": 1, "Hash": hash_mb})


def _run_chunk(task):
    rows, go = task
    out = []
    for r in rows:
        b = chess.Board(r["fen"])
        best, info = _W_CAND.analyse(r["fen"], go)
        loss = None
        child_cp = None
        illegal = False
        try:
            mv = chess.Move.from_uci(best)
            if mv not in b.legal_moves:
                illegal = True
        except Exception:
            illegal = True
            mv = None
        if not illegal and mv is not None:
            b2 = b.copy(stack=False)
            b2.push(mv)
            if b2.is_checkmate():
                child_cp = -10000
            elif b2.is_stalemate() or b2.is_insufficient_material():
                child_cp = 0
            else:
                inf = _W_SF.analyse(b2, chess.engine.Limit(depth=_W_CHILD_DEPTH))
                child_cp = int(inf["score"].pov(b2.turn).score(mate_score=10000))
            root = int(r["root_cp"])
            cand_val = -child_cp
            loss = max(0, root - cand_val)
        top3 = r.get("top_moves", [])[:3]
        out.append({
            "fen": r["fen"], "suite": r["suite"], "category": r["category"],
            "root_cp": int(r["root_cp"]), "root_is_mate": bool(r.get("root_is_mate")),
            "sf_best_move": r.get("best_move"), "top3": top3,
            "candidate_move": best, "candidate_info": info,
            "cp_loss": loss, "child_cp": child_cp, "illegal": illegal,
            "exact_match": best == (top3[0] if top3 else None), "top3_match": best in top3,
        })
    return out


def summarize(rows: list[dict]) -> dict:
    def agg(rs):
        n = len(rs)
        if n == 0:
            return {"n": 0}
        losses = np.array([r["cp_loss"] for r in rs if r["cp_loss"] is not None], dtype=float)
        losses_cap = np.minimum(losses, 1000.0)
        return {
            "n": n,
            "exact_match_pct": round(100.0 * sum(r["exact_match"] for r in rs) / n, 2),
            "top3_match_pct": round(100.0 * sum(r["top3_match"] for r in rs) / n, 2),
            "mean_cp_loss": round(float(losses.mean()), 2) if len(losses) else None,
            "mean_cp_loss_cap1000": round(float(losses_cap.mean()), 2) if len(losses) else None,
            "blunder_pct_300": round(100.0 * float((losses >= 300).mean()), 2) if len(losses) else None,
            "missed_win_pct": round(100.0 * sum(1 for r in rs if r["root_cp"] >= 200 and
                                                (r["cp_loss"] or 0) >= 200) / n, 2),
            "missed_defense_pct": round(100.0 * sum(1 for r in rs if r["root_cp"] <= -200 and
                                                     (r["cp_loss"] or 0) >= 200) / n, 2),
            "forced_mate_found_pct": (round(100.0 * sum(1 for r in rs if r["exact_match"] or
                                                         (r["cp_loss"] is not None and r["cp_loss"] <= 50)) /
                                           n, 2) if all(r["root_is_mate"] for r in rs) else None),
            "illegal": sum(1 for r in rs if r["illegal"]),
        }
    out = {"overall": agg(rows), "tactical": {}, "endgame": {}}
    for suite, cats in (("tactical", TACTICAL_CATS), ("endgame", ENDGAME_CATS)):
        for c in cats:
            rs = [r for r in rows if r["suite"] == suite and r["category"] == c]
            if rs:
                out[suite][c] = agg(rs)
        out[suite]["_suite_total"] = agg([r for r in rows if r["suite"] == suite])
    # tactical diagnostics
    trows = [r for r in rows if r["suite"] == "tactical"]
    out["tactical"]["forced_mate_found_pct"] = round(
        100.0 * sum(1 for r in trows if r["root_is_mate"] and r["root_cp"] > 0 and
                    (r["exact_match"] or (r["cp_loss"] is not None and r["cp_loss"] <= 50))) /
        max(1, sum(1 for r in trows if r["root_is_mate"] and r["root_cp"] > 0)), 2)
    out["tactical"]["missed_forced_defense_pct"] = round(
        100.0 * sum(1 for r in trows if r["root_is_mate"] and r["root_cp"] < 0 and
                    (r["cp_loss"] or 0) >= 200) /
        max(1, sum(1 for r in trows if r["root_is_mate"] and r["root_cp"] < 0)), 2)
    return out


def run(frozen_path: Path, cand_cmd: str, cand_env: dict, cand_opts: list, cand_name: str,
        go: str, out_path: Path, workers: int, child_depth: int, sf_binary: str,
        hash_mb: int = 64) -> dict:
    d = json.loads(frozen_path.read_text())
    rows = d["rows"]
    ctx = mp.get_context("fork")
    chunks = [rows[i::workers] for i in range(workers)]
    t0 = time.time()
    with ctx.Pool(workers, initializer=_run_init,
                  initargs=(cand_cmd, cand_env, cand_opts, sf_binary, child_depth, hash_mb)) as p:
        res = p.map(_run_chunk, [(ch, go) for ch in chunks if ch])
    recs = [r for ch in res for r in ch]
    recs.sort(key=lambda r: (r["suite"], r["category"], r["fen"]))
    summary = summarize(recs)
    out = {
        "protocol": "phase14_benchmark_run_v1",
        "frozen": str(frozen_path), "frozen_sha256": sha256_file(frozen_path),
        "candidate": cand_name, "candidate_cmd": cand_cmd, "candidate_env": cand_env,
        "candidate_options": [{"name": k, "value": v} for k, v in cand_opts],
        "go": go, "child_depth": child_depth, "workers": workers,
        "binary_sha256": sha256_file(Path(cand_cmd)) if Path(ROOT / cand_cmd).exists() else None,
        "model_sha256": sha256_file(ROOT / cand_env["NZ14_EVALFILE"])
        if "NZ14_EVALFILE" in cand_env and (ROOT / cand_env["NZ14_EVALFILE"]).exists() else None,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 1),
        "summary": summary, "rows": recs,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1))
    print(cand_name, json.dumps(summary["overall"], indent=1))
    print(cand_name, "tactical_total", json.dumps(summary["tactical"]["_suite_total"]))
    print(cand_name, "endgame_total", json.dumps(summary["endgame"]["_suite_total"]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--config", required=True)
    r = sub.add_parser("run")
    r.add_argument("--frozen", required=True)
    r.add_argument("--candidate-cmd", required=True)
    r.add_argument("--candidate-env", default="")
    r.add_argument("--candidate-name", required=True)
    r.add_argument("--candidate-option", action="append", default=[])
    r.add_argument("--go", default="nodes 6000")
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--child-depth", type=int, default=14)
    r.add_argument("--sf-binary", default="tools/stockfish/stockfish/stockfish-linux-x86-64-universal")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        cfg = yaml.safe_load(open(args.config))
        build(cfg)
        return 0
    env = {}
    for part in filter(None, args.candidate_env.split(";")):
        k, _, v = part.partition("=")
        env[k] = v
    opts = []
    for it in args.candidate_option:
        k, _, v = it.partition("=")
        opts.append((k, v))
    run(Path(args.frozen), args.candidate_cmd, env, opts, args.candidate_name, args.go,
        Path(args.out), args.workers, args.child_depth, args.sf_binary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
