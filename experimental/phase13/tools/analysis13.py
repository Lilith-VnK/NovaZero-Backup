"""Phase 13 completion analyses.

Tasks (selected with --tasks):
  endgame  paired per-position endgame loss analysis with bootstrap CIs
  tactical larger frozen tactical set with category breakdown and oracle config
  models   matched model resource / eval-quality / inference-speed comparison
  search   search depth, NPS, effective branching factor, TT and time management
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import chess
import chess.engine
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

ENGINE = str(REPO / "experimental/phase13/engine/nz13")
SF_DEFAULT = str(REPO / "tools/stockfish/stockfish/stockfish-linux-x86-64-universal")
DATASETS = {
    "test_v4": REPO / "artifacts/phase12/datasets/nnue_sf10/test_v4.npz",
    "test_b3": REPO / "artifacts/phase12/datasets/nnue_sf10/test_b3.npz",
    "test_b4_clean": REPO / "artifacts/phase13/datasets/test_b4_clean.npz",
}
ENDGAME_CATS = ["pawn_ending", "minor_piece", "rook_ending", "queen_ending", "mixed"]
TACTICAL_CATS = ["quiet", "intermediate", "defense", "king_attack", "tactical_endgame", "tactical"]
NONPAWN_VAL = {2: 3, 3: 3, 4: 5, 5: 9}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(split: str):
    z = np.load(DATASETS[split], allow_pickle=True)
    fens = [x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x) for x in z["fens"]]
    return fens, z["cp"].astype(np.float64), z["phase"].astype(int)


def sf_score(info, color) -> int:
    return int(info["score"].pov(color).score(mate_score=10000))


class Oracles:
    def __init__(self, sf_path: str, depth: int, threads: int, hash_mb: int):
        self.sf_path = sf_path
        self.depth = depth
        self.engine = chess.engine.SimpleEngine.popen_uci(sf_path)
        self.engine.configure({"Threads": threads, "Hash": hash_mb})
        self.info = {
            "binary": str(Path(sf_path).relative_to(REPO)) if str(sf_path).startswith(str(REPO)) else sf_path,
            "sha256": sha256_file(sf_path),
            "id": dict(self.engine.id),
            "options": {"Threads": threads, "Hash": hash_mb, "Depth": depth},
            "mate_score": 10000,
        }
        self.cache: dict[tuple[str, str], int] = {}
        self.last_root_best: str | None = None

    def close(self):
        self.engine.quit()

    def root(self, board: chess.Board) -> tuple[int, bool, bool]:
        info = self.engine.analyse(board, chess.engine.Limit(depth=self.depth))
        sc = info["score"].pov(board.turn)
        cp = int(sc.score(mate_score=10000))
        pv = info.get("pv") or []
        self.last_root_best = pv[0].uci() if pv else None
        return cp, bool(sc.is_mate()), cp > 0

    def child(self, board: chess.Board, uci: str) -> int | None:
        key = (board.fen(), uci)
        if key in self.cache:
            return self.cache[key]
        try:
            mv = chess.Move.from_uci(uci)
        except Exception:
            return None
        if mv not in board.legal_moves:
            return None
        b = board.copy()
        b.push(mv)
        info = self.engine.analyse(b, chess.engine.Limit(depth=self.depth))
        val = -sf_score(info, b.turn)
        self.cache[key] = val
        return val


class Cand:
    def __init__(self, model_path: str, hash_mb: int = 64):
        env = os.environ.copy()
        env["NZ13_EVALFILE"] = str(model_path)
        self.p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1, env=env)
        self.model_path = str(model_path)
        self.send("uci")
        self.seen = []
        while True:
            line = self.readline()
            self.seen.append(line)
            if line.startswith("uciok"):
                break
        self.send(f"setoption name Hash value {hash_mb}")
        self.send("isready")
        while self.readline().strip() != "readyok":
            pass
        self.send("ucinewgame")

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def readline(self):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("engine closed")
        return line.strip()

    def eval_cp(self, fen: str) -> int:
        self.send(f"position fen {fen}")
        self.send("eval")
        while True:
            line = self.readline()
            if line.startswith("NNUE eval"):
                return int(line.split()[-1])
            if line.startswith("bestmove"):
                raise RuntimeError("unexpected bestmove during eval")

    def analyse(self, fen: str, go: str):
        self.send(f"position fen {fen}")
        self.send(go)
        last_info = {}
        while True:
            line = self.readline()
            if line.startswith("info "):
                last_info = parse_info(line)
            elif line.startswith("bestmove"):
                toks = line.split()
                return toks[1] if len(toks) > 1 else "none", last_info

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=3)
        except Exception:
            self.p.kill()


def parse_info(line: str) -> dict:
    toks = line.split()
    out = {}
    i = 1
    while i < len(toks):
        k = toks[i]
        if k == "depth" and i + 1 < len(toks):
            out["depth"] = int(toks[i + 1]); i += 2
        elif k == "seldepth" and i + 1 < len(toks):
            out["seldepth"] = int(toks[i + 1]); i += 2
        elif k == "nodes" and i + 1 < len(toks):
            out["nodes"] = int(toks[i + 1]); i += 2
        elif k == "nps" and i + 1 < len(toks):
            out["nps"] = int(toks[i + 1]); i += 2
        elif k == "time" and i + 1 < len(toks):
            out["time_ms"] = int(toks[i + 1]); i += 2
        elif k == "score" and i + 2 < len(toks):
            typ, val = toks[i + 1], toks[i + 2]
            try:
                out["score"] = int(val) if typ == "cp" else f"mate {val}"
            except ValueError:
                out["score"] = val
            i += 3
        elif k == "pv":
            out["pv"] = toks[i + 1:]
            break
        else:
            i += 1
    return out


def non_pawn_material(board: chess.Board) -> int:
    tot = 0
    for p in board.piece_map().values():
        tot += NONPAWN_VAL.get(p.piece_type, 0)
    return tot


def endgame_category(board: chess.Board, phase: int) -> str:
    pieces = [p.piece_type for p in board.piece_map().values()]
    has_q = 5 in pieces
    has_r = 4 in pieces
    has_minor = 2 in pieces or 3 in pieces
    has_pawn = 1 in pieces
    if phase == 0:
        return "mixed"
    if has_q:
        return "queen_ending"
    if has_r and not has_minor:
        return "rook_ending"
    if has_r:
        return "mixed"
    if has_minor and not has_pawn:
        return "minor_piece"
    if has_minor:
        return "mixed"
    if has_pawn:
        return "pawn_ending"
    return "mixed"


def attacks_king_ring(board: chess.Board, attacker: bool) -> int:
    king_sq = board.king(not attacker)
    if king_sq is None:
        return 0
    ring = chess.SquareSet(chess.BB_KING_ATTACKS[king_sq])
    cnt = 0
    for sq in board.pieces(chess.QUEEN, attacker) | board.pieces(chess.ROOK, attacker) | \
            board.pieces(chess.BISHOP, attacker) | board.pieces(chess.KNIGHT, attacker) | \
            board.pieces(chess.PAWN, attacker) | board.pieces(chess.KING, attacker):
        if chess.SquareSet(board.attacks(sq)) & ring:
            cnt += 1
    return cnt


def tactical_category(board: chess.Board, phase: int, label_cp: float) -> str:
    if phase == 2 or non_pawn_material(board) <= 13:
        return "tactical_endgame"
    stm = board.turn
    if board.is_check():
        return "defense"
    if attacks_king_ring(board, stm) >= 2:
        return "king_attack"
    if attacks_king_ring(board, not stm) >= 2:
        return "defense"
    if abs(label_cp) >= 400:
        return "tactical"
    has_tactic = any(board.is_capture(m) or board.gives_check(m) for m in board.legal_moves)
    if not has_tactic:
        return "quiet"
    return "intermediate"


def summarize_losses(losses: list[float] | np.ndarray) -> dict:
    a = np.asarray(losses, dtype=np.float64)
    n = len(a)
    return {
        "n": int(n),
        "mean_cp_loss": round(float(a.mean()), 3) if n else None,
        "median_cp_loss": round(float(np.median(a)), 3) if n else None,
        "p75_cp_loss": round(float(np.percentile(a, 75)), 3) if n else None,
        "p90_cp_loss": round(float(np.percentile(a, 90)), 3) if n else None,
        "p95_cp_loss": round(float(np.percentile(a, 95)), 3) if n else None,
        "p99_cp_loss": round(float(np.percentile(a, 99)), 3) if n else None,
        "max_cp_loss": round(float(a.max()), 3) if n else None,
        "blunder_count_gt_200": int((a > 200).sum()),
        "blunder_rate_gt_200": round(float((a > 200).mean()), 4) if n else None,
        "hit_count_le_50": int((a <= 50).sum()),
        "hit_rate_le_50": round(float((a <= 50).mean()), 4) if n else None,
    }


def paired_bootstrap(a: list[float], b: list[float], seed: int, n_boot: int = 10000) -> dict:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    meds = np.median(d[idx], axis=1)
    return {
        "n": int(len(d)),
        "mean_diff_a_minus_b": round(float(d.mean()), 3),
        "mean_diff_ci95": [round(float(np.percentile(means, 2.5)), 3),
                           round(float(np.percentile(means, 97.5)), 3)],
        "median_diff_a_minus_b": round(float(np.median(d)), 3),
        "median_diff_ci95": [round(float(np.percentile(meds, 2.5)), 3),
                             round(float(np.percentile(meds, 97.5)), 3)],
        "a_better_count": int((d < 0).sum()),
        "b_better_count": int((d > 0).sum()),
        "tie_count": int((d == 0).sum()),
        "blunder_count_a": int((a > 200).sum()),
        "blunder_count_b": int((b > 200).sum()),
        "bootstrap": {"resamples": n_boot, "seed": seed},
    }


def eval_positions(models: dict[str, Cand], rows: list[dict], oracles: Oracles, go: str):
    results = {name: [] for name in models}
    for row in rows:
        board = chess.Board(row["fen"])
        root_cp, root_mate, root_mate_pos = oracles.root(board)
        row["root_cp"] = root_cp
        row["root_is_mate"] = root_mate
        row["root_mate_positive"] = bool(root_mate and root_mate_pos)
        row["root_mate_negative"] = bool(root_mate and not root_mate_pos)
        row["sf_best_move"] = oracles.last_root_best
        for name, cand in models.items():
            uci, info = cand.analyse(row["fen"], go)
            cp = oracles.child(board, uci)
            if cp is None:
                rec = {"move": uci, "legal": False, "loss": 10000.0, "child_cp": None,
                       "depth": info.get("depth"), "nodes": info.get("nodes"), "nps": info.get("nps")}
            else:
                loss = max(0, root_cp - cp)
                rec = {"move": uci, "legal": True, "loss": float(loss), "child_cp": int(cp),
                       "depth": info.get("depth"), "nodes": info.get("nodes"), "nps": info.get("nps")}
            rec["matches_sf_best"] = bool(row["sf_best_move"] and uci == row["sf_best_move"])
            if row["sf_best_move"]:
                try:
                    m = chess.Move.from_uci(row["sf_best_move"])
                    rec["sf_best_is_capture"] = bool(board.is_capture(m))
                except Exception:
                    rec["sf_best_is_capture"] = False
            if row["root_mate_positive"]:
                rec["forced_win_preserved"] = bool(cp is not None and cp >= 5000)
            if row["root_mate_negative"]:
                rec["forced_defense_escaped"] = bool(cp is not None and cp > root_cp)
            results[name].append(rec)
    return results


def make_endgame_rows(per_split: int, seed: int) -> list[dict]:
    rows = []
    rng = np.random.default_rng(seed)
    for split in ("test_b3", "test_b4_clean"):
        fens, cp, phase = load_split(split)
        idx = np.where(phase == 2)[0]
        if len(idx) > per_split:
            idx = np.sort(rng.choice(idx, size=per_split, replace=False))
        for i in idx:
            board = chess.Board(fens[i])
            if board.is_game_over():
                continue
            rows.append({"split": split, "index": int(i), "fen": fens[i],
                         "label_cp": float(cp[i]), "phase": int(phase[i]),
                         "category": endgame_category(board, int(phase[i]))})
    return rows


def make_tactical_rows(total: int, seed: int) -> tuple[list[dict], int]:
    pool = []
    seen = set()
    dropped_dup = 0
    for split in ("test_v4", "test_b3", "test_b4_clean"):
        fens, cp, phase = load_split(split)
        for i in range(len(fens)):
            if abs(cp[i]) < 250:
                continue
            fen = fens[i]
            if fen in seen:
                dropped_dup += 1
                continue
            board = chess.Board(fen)
            if board.is_game_over():
                continue
            seen.add(fen)
            cat = tactical_category(board, int(phase[i]), float(cp[i]))
            pool.append({"split": split, "index": int(i), "fen": fen, "label_cp": float(cp[i]),
                         "phase": int(phase[i]), "category": cat})
    rng = np.random.default_rng(seed)
    by_cat = {c: [r for r in pool if r["category"] == c] for c in TACTICAL_CATS}
    present = [c for c in TACTICAL_CATS if by_cat[c]]
    quota = max(1, total // max(len(present), 1))
    chosen = []
    for c in present:
        arr = by_cat[c]
        k = min(quota, len(arr))
        idx = rng.choice(len(arr), size=k, replace=False)
        chosen.extend(arr[int(j)] for j in sorted(idx))
    # fill remaining quota from largest categories deterministically
    remaining = total - len(chosen)
    if remaining > 0:
        chosen_fens = {r["fen"] for r in chosen}
        rest = [r for r in pool if r["fen"] not in chosen_fens]
        rng.shuffle(rest)
        chosen.extend(rest[:remaining])
    rng.shuffle(chosen)
    return chosen[:total], dropped_dup


def task_endgame(cfg: dict) -> dict:
    out_dir = REPO / cfg["out_dir"]
    model_paths = {k: v for k, v in cfg["models"].items() if (REPO / v).exists()}
    rows = make_endgame_rows(cfg["endgame_per_split"], cfg["seed"])
    oracles = Oracles(str(REPO / cfg["sf"]["path"]), cfg["sf"]["depth"],
                      cfg["sf"]["threads"], cfg["sf"]["hash_mb"])
    cands = {k: Cand(str(REPO / v)) for k, v in model_paths.items()}
    try:
        res = eval_positions(cands, rows, oracles, f"go nodes {cfg['candidate_nodes']}")
        oracle_meta = oracles.info
    finally:
        for c in cands.values():
            c.close()
        oracles.close()
    models_out = {}
    for name, recs in res.items():
        losses = [r["loss"] for r in recs]
        cats = {}
        for cat in sorted(set(r["category"] for r in rows)):
            cl = [r["loss"] for r, row in zip(recs, rows) if row["category"] == cat]
            cats[cat] = summarize_losses(cl)
        by_split = {}
        for split in sorted(set(r["split"] for r in rows)):
            sl = [r["loss"] for r, row in zip(recs, rows) if row["split"] == split]
            by_split[split] = summarize_losses(sl)
        balanced = [r["loss"] for r, row in zip(recs, rows)
                    if abs(row["root_cp"]) <= 500 and not row["root_is_mate"]]
        near_balanced = [r["loss"] for r, row in zip(recs, rows)
                         if abs(row["root_cp"]) <= 200 and not row["root_is_mate"]]
        mate_wins = [r for r, row in zip(recs, rows) if row["root_mate_positive"]]
        mate_defs = [r for r, row in zip(recs, rows) if row["root_mate_negative"]]
        models_out[name] = {
            "overall": summarize_losses(losses),
            "by_split": by_split,
            "by_category": cats,
            "balanced_filter_abs_root_cp_le_500": summarize_losses(balanced),
            "balanced_filter_abs_root_cp_le_200": summarize_losses(near_balanced),
            "forced_wins": {"n": len(mate_wins),
                            "found": sum(1 for r in mate_wins if r.get("forced_win_preserved"))},
            "forced_defenses": {"n": len(mate_defs),
                                "escaped": sum(1 for r in mate_defs if r.get("forced_defense_escaped"))},
        }
    paired = {}
    names = [n for n in ("exp_hyb_h128", "exp_kb1_h256_e12", "hyb_h128", "exp_hyb_h128_ew3") if n in res]
    if "exp_hyb_h128" in res:
        a = [r["loss"] for r in res["exp_hyb_h128"]]
        for other in names:
            if other == "exp_hyb_h128":
                continue
            b = [r["loss"] for r in res[other]]
            paired[f"exp_hyb_h128_vs_{other}"] = paired_bootstrap(a, b, cfg["seed"])
    out = {
        "task": "endgame_paired",
        "go": f"go nodes {cfg['candidate_nodes']}",
        "oracle": oracle_meta,
        "sampling": {"per_split": cfg["endgame_per_split"], "seed": cfg["seed"],
                     "splits": ["test_b3", "test_b4_clean"], "n_rows": len(rows)},
        "models": models_out,
        "paired": paired,
        "positions": [dict(row, results={n: res[n][i] for n in res}) for i, row in enumerate(rows)],
    }
    (out_dir / "endgame_paired.json").write_text(json.dumps(out, indent=1))
    return {k: v for k, v in out.items() if k != "positions"}


def task_tactical(cfg: dict) -> dict:
    out_dir = REPO / cfg["out_dir"]
    model_paths = {k: v for k, v in cfg["models"].items() if (REPO / v).exists()}
    rows, dropped_dup = make_tactical_rows(cfg["tactical_n"], cfg["seed"])
    oracles = Oracles(str(REPO / cfg["sf"]["path"]), cfg["sf"]["depth"],
                      cfg["sf"]["threads"], cfg["sf"]["hash_mb"])
    cands = {k: Cand(str(REPO / v)) for k, v in model_paths.items()}
    try:
        res = eval_positions(cands, rows, oracles, f"go nodes {cfg['candidate_nodes']}")
        oracle_meta = oracles.info
    finally:
        for c in cands.values():
            c.close()
        oracles.close()
    model_out = {}
    for name, recs in res.items():
        losses = [r["loss"] for r in recs]
        cats = {}
        for cat in TACTICAL_CATS:
            cl = [r["loss"] for r, row in zip(recs, rows) if row["category"] == cat]
            if cl:
                cats[cat] = summarize_losses(cl)
        phases = {}
        for ph, nm in ((0, "opening"), (1, "middlegame"), (2, "endgame")):
            pl = [r["loss"] for r, row in zip(recs, rows) if row["phase"] == ph]
            if pl:
                phases[nm] = summarize_losses(pl)
        mate_wins = [r for r, row in zip(recs, rows) if row["root_mate_positive"]]
        mate_defs = [r for r, row in zip(recs, rows) if row["root_mate_negative"]]
        top_outliers = sorted(
            [{"fen": row["fen"], "split": row["split"], "category": row["category"],
              "root_cp": row["root_cp"], "label_cp": row["label_cp"], "loss": rec["loss"],
              "move": rec["move"], "child_cp": rec["child_cp"]}
             for row, rec in zip(rows, recs)],
            key=lambda x: -x["loss"])[:15]
        sf_best_agree = sum(1 for r in recs if r.get("matches_sf_best"))
        cap_pos = [r for r in recs if r.get("sf_best_is_capture")]
        model_out[name] = {
            "overall": summarize_losses(losses),
            "by_category": cats,
            "by_phase": phases,
            "sf_best_move_agreement_count": sf_best_agree,
            "sf_best_move_agreement_rate": round(sf_best_agree / max(len(recs), 1), 4),
            "sf_best_capture_positions": len(cap_pos),
            "sf_best_capture_agreement_rate": round(
                sum(1 for r in cap_pos if r.get("matches_sf_best")) / max(len(cap_pos), 1), 4),
            "forced_wins": {"n": len(mate_wins),
                            "found": sum(1 for r in mate_wins if r.get("forced_win_preserved"))},
            "forced_defenses": {"n": len(mate_defs),
                                "escaped": sum(1 for r in mate_defs if r.get("forced_defense_escaped"))},
            "top_loss_outliers": top_outliers,
        }
    paired = {}
    if "exp_hyb_h128" in res:
        a = [r["loss"] for r in res["exp_hyb_h128"]]
        for other in model_out:
            if other == "exp_hyb_h128":
                continue
            b = [r["loss"] for r in res[other]]
            paired[f"exp_hyb_h128_vs_{other}"] = paired_bootstrap(a, b, cfg["seed"])
    frozen = {
        "protocol": "phase13_completion_tactical_v1",
        "seed": cfg["seed"],
        "selection": "frozen test splits (test_v4, test_b3, test_b4_clean), |SF10 label cp| >= 250, "
                     "unique FENs, non-terminal, stratified across 6 heuristic categories",
        "dropped_duplicate_fens": dropped_dup,
        "oracle": oracle_meta,
        "candidate_search": f"go nodes {cfg['candidate_nodes']}",
        "loss_definition": "max(0, SF(root)_cp - (-SF(child after candidate move)_cp)) from side-to-move POV, mate_score=10000",
        "category_rules": {
            "tactical_endgame": "phase==endgame or non-pawn material <= 13",
            "defense": "side to move in check or opponent attacks >=2 squares of side-to-move king ring",
            "king_attack": "side to move attacks >=2 squares of opponent king ring",
            "tactical": "|label_cp| >= 400 (otherwise)",
            "quiet": "|label_cp| in [250,400), no legal capture or check",
            "intermediate": "remaining",
        },
        "n": len(rows),
        "rows": rows,
    }
    (out_dir / "tactical_frozen_set.json").write_text(json.dumps(frozen, indent=1))
    out = {
        "task": "tactical",
        "oracle": oracle_meta,
        "candidate_search": f"go nodes {cfg['candidate_nodes']}",
        "n": len(rows),
        "category_counts": {c: sum(1 for r in rows if r["category"] == c) for c in TACTICAL_CATS},
        "models": model_out,
        "paired": paired,
        "positions": [dict(row, results={n: res[n][i] for n in res}) for i, row in enumerate(rows)],
    }
    (out_dir / "tactical_results.json").write_text(json.dumps(out, indent=1))
    return {k: v for k, v in out.items() if k != "positions"}


def task_models(cfg: dict) -> dict:
    out_dir = REPO / cfg["out_dir"]
    go = f"go nodes {cfg['candidate_nodes']}"
    fens, cp, phase = load_split("test_v4")
    probe_fens = fens[:200]
    out = {"task": "model_comparison", "go_nodes": cfg["candidate_nodes"], "probe_positions": len(probe_fens),
           "models": {}}
    # fresh held-out eval quality from completion evals if present, plus model card/test metrics
    evals = {}
    for name in ("evals_hyb_h128", "evals_kb1_h256_e12"):
        p = REPO / "artifacts/phase13/completion" / f"{name}.json"
        if p.exists():
            evals[name] = json.loads(p.read_text())
    for name, rel in cfg["models"].items():
        path = REPO / rel
        if not path.exists():
            continue
        cand = Cand(str(path))
        try:
            # eval latency (UCI eval command round-trip)
            times = []
            vals = []
            for fen in probe_fens[:100]:
                t0 = time.perf_counter()
                vals.append(cand.eval_cp(fen))
                times.append((time.perf_counter() - t0) * 1000.0)
            # search performance: fixed nodes and fixed time on 30 fixed positions
            search = {"nodes": [], "movetime": []}
            for go_mode, key, count in ((go, "nodes", 30), ("go movetime 100", "movetime", 30)):
                for fen in probe_fens[:count]:
                    mv, info = cand.analyse(fen, go_mode)
                    search[key].append({"move": mv, **info})
            # eval_quality from matching eval json if present
            model_rel = rel
            eq = None
            for ev in evals.values():
                if ev.get("model") == model_rel:
                    eq = ev.get("eval_quality")
            rec = {
                "path": rel,
                "sha256": sha256_file(path),
                "file_bytes": path.stat().st_size,
                "eval_latency_ms": {
                    "n": len(times), "mean": round(float(np.mean(times)), 4),
                    "median": round(float(np.median(times)), 4),
                    "p95": round(float(np.percentile(times, 95)), 4),
                },
                "eval_output_mean_cp": round(float(np.mean(vals)), 2),
                "search": {},
                "eval_quality": eq,
            }
            for key in ("nodes", "movetime"):
                rows = search[key]
                depths = [r["depth"] for r in rows if r.get("depth")]
                nodes = [r["nodes"] for r in rows if r.get("nodes")]
                nps = [r["nps"] for r in rows if r.get("nps")]
                tms = [r["time_ms"] for r in rows if r.get("time_ms") is not None]
                ebf = [math.exp(math.log(r["nodes"]) / r["depth"]) for r in rows
                       if r.get("nodes") and r.get("depth")]
                rec["search"][key] = {
                    "n": len(rows),
                    "mean_depth": round(float(np.mean(depths)), 3) if depths else None,
                    "median_depth": round(float(np.median(depths)), 3) if depths else None,
                    "mean_nodes": round(float(np.mean(nodes)), 1) if nodes else None,
                    "mean_nps": round(float(np.mean(nps)), 1) if nps else None,
                    "mean_time_ms": round(float(np.mean(tms)), 2) if tms else None,
                    "mean_effective_branching_factor": round(float(np.mean(ebf)), 3) if ebf else None,
                }
            out["models"][name] = rec
        finally:
            cand.close()
    out["sources"] = {"eval_jsons": sorted(evals)}
    (out_dir / "model_comparison.json").write_text(json.dumps(out, indent=1))
    return out


def task_search(cfg: dict) -> dict:
    out_dir = REPO / cfg["out_dir"]
    path = REPO / cfg["models"]["exp_hyb_h128"]
    fens, cp, phase = load_split("test_v4")
    probe_fens = fens[:40]
    cand = Cand(str(path))
    try:
        res = {"task": "search_quality", "model": cfg["models"]["exp_hyb_h128"],
               "go_nodes": cfg["candidate_nodes"]}
        # fixed-node determinism and repetition of analysis (fresh search state each time)
        fixed = []
        for fen in probe_fens[:20]:
            moves = []
            infos = []
            for _ in range(3):
                cand.send("ucinewgame")
                mv, info = cand.analyse(fen, f"go nodes {cfg['candidate_nodes']}")
                moves.append(mv)
                infos.append(info)
            fixed.append({"fen": fen, "moves": moves,
                          "deterministic": len(set(moves)) == 1,
                          "same_depth": len({i.get("depth") for i in infos}) == 1,
                          "same_score": len({i.get("score") for i in infos}) == 1})
        res["fixed_node_determinism"] = {
            "n": len(fixed), "all_deterministic_move": all(x["deterministic"] for x in fixed),
            "all_same_depth": all(x["same_depth"] for x in fixed),
            "all_same_score": all(x["same_score"] for x in fixed),
        }
        # fixed-node and fixed-time depth/NPS/EBF
        for label, go in (("nodes", f"go nodes {cfg['candidate_nodes']}"), ("movetime", "go movetime 100")):
            rows = []
            for fen in probe_fens:
                cand.send("ucinewgame")
                mv, info = cand.analyse(fen, go)
                rows.append({"move": mv, **info})
            depths = [r["depth"] for r in rows if r.get("depth")]
            nodes = [r["nodes"] for r in rows if r.get("nodes")]
            nps = [r["nps"] for r in rows if r.get("nps")]
            ebf = [math.exp(math.log(r["nodes"]) / r["depth"]) for r in rows if r.get("nodes") and r.get("depth")]
            res[label] = {
                "n": len(rows),
                "mean_depth": round(float(np.mean(depths)), 3),
                "median_depth": round(float(np.median(depths)), 3),
                "p90_depth": round(float(np.percentile(depths, 90)), 3),
                "mean_nodes": round(float(np.mean(nodes)), 1),
                "mean_nps": round(float(np.mean(nps)), 1),
                "median_nps": round(float(np.median(nps)), 1),
                "mean_ebf": round(float(np.mean(ebf)), 3),
                "median_ebf": round(float(np.median(ebf)), 3),
            }
        # tactical stability across node budgets: how often does the chosen move change?
        budgets = [2000, 4000, 6000, 12000]
        stability = []
        for fen in probe_fens[:30]:
            moves = {}
            scores = {}
            for b in budgets:
                cand.send("ucinewgame")
                mv, info = cand.analyse(fen, f"go nodes {b}")
                moves[b] = mv
                scores[b] = info.get("score")
            stability.append({"fen": fen, "moves": moves, "scores": scores})
        def cp_score(sc):
            return sc if isinstance(sc, int) else None

        cp_diffs = []
        for s in stability:
            a, b = cp_score(s["scores"][6000]), cp_score(s["scores"][12000])
            if a is not None and b is not None:
                cp_diffs.append(abs(a - b))
        res["tactical_stability"] = {
            "n": len(stability),
            "same_move_4000_vs_6000": round(float(np.mean([s["moves"][4000] == s["moves"][6000] for s in stability])), 4),
            "same_move_6000_vs_12000": round(float(np.mean([s["moves"][6000] == s["moves"][12000] for s in stability])), 4),
            "same_move_2000_vs_12000": round(float(np.mean([s["moves"][2000] == s["moves"][12000] for s in stability])), 4),
            "score_change_6000_vs_12000_mean_abs_cp": round(float(np.mean(cp_diffs)), 2) if cp_diffs else None,
            "score_change_6000_vs_12000_gt_100cp_rate": round(float(np.mean([d > 100 for d in cp_diffs])), 4) if cp_diffs else None,
        }
        # time management: wall-clock overrun for movetime 100
        overruns = []
        for fen in probe_fens[:40]:
            cand.send(f"position fen {fen}")
            t0 = time.perf_counter()
            cand.send("go movetime 100")
            while True:
                line = cand.readline()
                if line.startswith("bestmove"):
                    break
            dt = (time.perf_counter() - t0) * 1000.0
            overruns.append(dt)
        ov = np.array(overruns)
        res["time_management_100ms"] = {
            "n": int(len(ov)),
            "mean_wall_ms": round(float(ov.mean()), 2),
            "median_wall_ms": round(float(np.median(ov)), 2),
            "p95_wall_ms": round(float(np.percentile(ov, 95)), 2),
            "max_wall_ms": round(float(ov.max()), 2),
            "over_150ms_rate": round(float((ov > 150).mean()), 4),
            "over_200ms_rate": round(float((ov > 200).mean()), 4),
        }
    finally:
        cand.close()
    # TT behavior: fresh engine per Hash size at fixed depth 8
    tt = {}
    for hash_mb in (1, 16, 64, 256):
        c2 = Cand(str(path), hash_mb=hash_mb)
        try:
            nodes, times, moves = [], [], []
            for fen in probe_fens[:20]:
                t0 = time.perf_counter()
                mv, info = c2.analyse(fen, "go depth 8")
                times.append((time.perf_counter() - t0) * 1000.0)
                nodes.append(info.get("nodes"))
                moves.append(mv)
            tt[str(hash_mb)] = {
                "n": len(nodes),
                "mean_depth8_nodes": round(float(np.mean([n for n in nodes if n])), 1),
                "mean_depth8_time_ms": round(float(np.mean(times)), 2),
                "moves": moves,
            }
        finally:
            c2.close()
    res["transposition_table_fixed_depth_8"] = tt
    (out_dir / "search_quality.json").write_text(json.dumps(res, indent=1))
    return res


def main(argv=None) -> int:
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tasks", default="endgame,tactical,models,search")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(REPO / args.config))
    out_dir = REPO / cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for t in [x.strip() for x in args.tasks.split(",") if x.strip()]:
        t0 = time.time()
        if t == "endgame":
            r = task_endgame(cfg)
        elif t == "tactical":
            r = task_tactical(cfg)
        elif t == "models":
            r = task_models(cfg)
        elif t == "search":
            r = task_search(cfg)
        else:
            raise SystemExit(f"unknown task {t}")
        summary[t] = {"elapsed_s": round(time.time() - t0, 1)}
        print(f"task {t} done in {summary[t]['elapsed_s']}s", flush=True)
    (out_dir / f"run_{args.tasks.replace(',', '_')}.json").write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
