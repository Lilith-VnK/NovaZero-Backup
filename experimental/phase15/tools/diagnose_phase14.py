"""NovaZero Phase 15: forensic diagnosis of Phase 13 stable and Phase 14 candidates.

Measures, without modifying historical assets, and writes artifacts/phase15/diagnosis/:
  - data_stats.json      dataset composition, split overlap, label distribution
  - model_stats.json     weight/activation utilisation, calibration, per-phase error
  - duel_stats.json      300-game duel: results, forfeits, time use by time control
  - engine_stats.json    fixed-node depth/NPS and movetime behaviour of nz13/nz14
  - label_noise.json     Stockfish depth-12 vs depth-16 oracle disagreement on a sample

Usage:
  python3 -m experimental.phase15.tools.diagnose_phase14 [--skip-noise] [--skip-engine]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/phase15/diagnosis"
SF = ROOT / "tools/stockfish/stockfish/stockfish-linux-x86-64-universal"
BENCH = ROOT / "artifacts/phase14/benchmarks/tactical_endgame_v1.json"
DUEL = ROOT / "artifacts/phase14/h2h_phase13_stable_duel"
TRAIN = ROOT / "artifacts/phase14/datasets/sf12_wdl/train.npz"
VAL = ROOT / "artifacts/phase14/datasets/frozen_deep/val.npz"
TESTS = ["test_v4", "test_b3", "test_b4_clean"]


def load_nnue(path: Path) -> dict:
    raw = path.read_bytes()
    magic = raw[:8]
    ver, in_size, h, h2 = struct.unpack_from("<4i", raw, 8)
    scale = struct.unpack_from("<f", raw, 24)[0]
    off = 28
    def take(n):
        nonlocal off
        a = np.frombuffer(raw, dtype="<f4", count=n, offset=off)
        off += 4 * n
        return a
    emb = take(in_size * h).reshape(in_size, h)
    b0 = take(h)
    w1 = take(h * h2).reshape(h2, h)  # torch Linear(h, h2): weight (h2, h)
    b1 = take(h2)
    w2 = take(h2)
    b2 = take(1)[0]
    return {"magic": magic.decode("latin1"), "in_size": in_size, "hidden": h, "hidden2": h2,
            "scale": float(scale), "emb": emb, "b0": b0, "w1": w1, "b1": b1, "w2": w2,
            "b2": float(b2), "params": int(emb.size + b0.size + w1.size + b1.size + w2.size + 1)}


def forward_np(w: dict, x: np.ndarray, chunk: int = 4096):
    """Returns (pred_cp, h1, h2pre, h2) for feature index matrix x (n, 32) with pad == in_size."""
    n = len(x)
    in_size, h, h2 = w["in_size"], w["hidden"], w["hidden2"]
    emb = w["emb"]
    pred = np.empty(n, dtype=np.float32)
    h1_all = np.empty((n, h), dtype=np.float32)
    h2_all = np.empty((n, h2), dtype=np.float32)
    for s in range(0, n, chunk):
        idx = x[s:s + chunk]
        valid = idx < in_size
        safe = np.where(valid, idx, 0)
        acc = emb[safe].sum(axis=1)
        # pad rows: subtract contribution of index 0 for invalid slots, then add b0
        n_valid = valid.sum(axis=1, keepdims=True)
        n_slots = idx.shape[1]
        if (n_valid < n_slots).any():
            acc -= emb[0][None, :] * (n_slots - n_valid)
        z = acc + w["b0"]
        h1 = np.maximum(z, 0.0)
        h2p = h1 @ w["w1"].T + w["b1"]
        h2 = np.maximum(h2p, 0.0)
        pred[s:s + chunk] = (h2 @ w["w2"] + w["b2"]) * w["scale"]
        h1_all[s:s + chunk] = h1
        h2_all[s:s + chunk] = h2
    return pred, h1_all, h2_all


def pred_metrics(pred, cp, phase=None):
    err = pred.astype(np.float64) - cp.astype(np.float64)
    r = {"n": int(len(cp)), "mae_cp": round(float(np.abs(err).mean()), 2),
         "rmse_cp": round(float(np.sqrt((err ** 2).mean())), 2),
         "bias_cp": round(float(err.mean()), 2),
         "pearson": round(float(np.corrcoef(pred, cp)[0, 1]), 4),
         "sign_accuracy": round(float(((pred > 0) == (cp > 0)).mean()), 4)}
    if phase is not None:
        r["phases"] = {}
        for ph, nm in ((0, "opening"), (1, "middlegame"), (2, "endgame")):
            m = phase == ph
            if m.sum():
                e = err[m]
                r["phases"][nm] = {"n": int(m.sum()), "mae_cp": round(float(np.abs(e).mean()), 2),
                                   "pearson": round(float(np.corrcoef(pred[m], cp[m])[0, 1]), 4)}
    return r


def feat_path(tag: str) -> Path:
    if not tag.endswith(".npy"):
        tag += ".npy"
    return ROOT / f"artifacts/phase14/features/hybrid_{tag}"


def data_stats():
    tr = np.load(TRAIN, allow_pickle=True)
    va = np.load(VAL, allow_pickle=True)
    tr_f = set(map(bytes, tr["fens"].tolist())) if tr["fens"].dtype.kind == "S" else set(map(str, tr["fens"].tolist()))
    out = {"train_n": len(tr["fens"]), "val_n": len(va["fens"]),
           "train_unique": len(tr_f)}
    # split overlap
    for t in TESTS:
        p = ROOT / f"artifacts/phase14/datasets/frozen_deep/{t}.npz"
        d = np.load(p, allow_pickle=True)
        tf = set(map(bytes, d["fens"].tolist())) if d["fens"].dtype.kind == "S" else set(map(str, d["fens"].tolist()))
        out.setdefault("overlap_train", {})[t] = len(tr_f & tf)
        out.setdefault("test_n", {})[t] = len(d["fens"])
    def dist(cp):
        a = np.abs(cp)
        return {"mean": round(float(cp.mean()), 2), "std": round(float(cp.std()), 2),
                "abs_mean": round(float(a.mean()), 2),
                "pct_abs_lt50": round(float((a < 50).mean() * 100), 2),
                "pct_abs_gt300": round(float((a > 300).mean() * 100), 2),
                "pct_abs_gt900": round(float((a > 900).mean() * 100), 2),
                "pct_clipped_2000": round(float((a >= 2000).mean() * 100), 3)}
    out["train_cp"] = dist(tr["cp"])
    out["val_cp"] = dist(va["cp"])
    out["train_phase_counts"] = np.bincount(tr["phase"]).tolist()
    out["val_phase_counts"] = np.bincount(va["phase"]).tolist()
    # perspective split from cached features: base slot persp 0 is [0,768), persp 1 [768,1536)
    x = np.load(feat_path("train_n734709"), mmap_mode="r")
    n = x.shape[0]
    white = 0
    for s in range(0, n, 50000):
        blk = np.asarray(x[s:s + 50000, :32])
        white += int(((blk >= 0) & (blk < 768)).any(axis=1).sum())
    out["train_white_to_move"] = white
    out["train_black_to_move"] = n - white
    # feature usage: every slot count across the whole train set
    counts = np.zeros(1728 + 1, dtype=np.int64)
    for s in range(0, n, 50000):
        blk = np.asarray(x[s:s + 50000, :32]).ravel()
        counts += np.bincount(blk, minlength=1729)
    used = counts[:1728]
    out["features"] = {"total": 1728, "never_used_in_train": int((used == 0).sum()),
                       "used_lt_100": int((used < 100).sum()),
                       "min_count": int(used.min()), "median_count": int(np.median(used)),
                       "max_count": int(used.max()),
                       "mean_active_per_pos": round(float((x.shape[1] - (np.asarray(x[:20000]) == 1728).sum(axis=1)).mean()), 2)}
    # wdl target stats
    if "wdl" in tr.files:
        w = tr["wdl"].astype(np.float64) / 1000.0
        pmax = w.max(axis=1)
        out["train_wdl"] = {"mean_win": round(float(w[:, 0].mean()), 3),
                            "mean_draw": round(float(w[:, 1].mean()), 3),
                            "mean_loss": round(float(w[:, 2].mean()), 3),
                            "pct_confident_gt0.8": round(float((pmax > 0.8).mean() * 100), 2),
                            "pct_uniform_lt0.4": round(float((pmax < 0.4).mean() * 100), 2)}
    out["val_wdl_present"] = "wdl" in va.files
    return out


def model_stats():
    va = np.load(VAL, allow_pickle=True)
    va_x = np.load(feat_path("val_n18871.npy"))
    va_cp = np.clip(va["cp"].astype(np.float32), -2000, 2000)
    va_ph = va["phase"]
    models = {
        "phase13_stable_exp_hyb_h128": ROOT / "release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13",
        "phase14_clean_exp_hyb_h128_sf12": ROOT / "artifacts/phase14/models_clean/exp_hyb_h128_sf12/nnue.nz14",
        "phase14_clean_exp_hyb_h128_sf12_wdl": ROOT / "artifacts/phase14/models_clean/exp_hyb_h128_sf12_wdl/nnue.nz14",
        "phase14_exp_hyb_h128_sf12": ROOT / "artifacts/phase14/models/exp_hyb_h128_sf12/nnue.nz14",
    }
    res = {}
    for name, path in models.items():
        w = load_nnue(path)
        pred, h1, h2 = forward_np(w, va_x)
        m = pred_metrics(pred, va_cp, va_ph)
        # hidden utilisation on val
        dead_h1 = float((h1.max(axis=0) == 0).mean())
        active_h1 = h1 > 0
        dead_h2 = float((h2.max(axis=0) == 0).mean())
        h2_act_rate = h2.astype(np.float64).mean(axis=0)
        # calibration: regression of target on prediction
        slope, intercept = np.polyfit(pred.astype(np.float64), va_cp.astype(np.float64), 1)
        # binned calibration
        qs = np.quantile(pred, np.linspace(0, 1, 11))
        bins = []
        for i in range(10):
            lo, hi = qs[i], qs[i + 1]
            sel = (pred >= lo) & (pred <= hi if i == 9 else pred < hi)
            if sel.sum():
                bins.append({"pred_mean": round(float(pred[sel].mean()), 1),
                             "target_mean": round(float(va_cp[sel].mean()), 1),
                             "mae": round(float(np.abs(pred[sel] - va_cp[sel]).mean()), 1), "n": int(sel.sum())})
        # perspective halves of embedding: norms
        in_s = w["in_size"]
        norms = {
            "persp0_base_mean_norm": round(float(np.linalg.norm(w["emb"][0:768], axis=1).mean()), 4),
            "persp1_base_mean_norm": round(float(np.linalg.norm(w["emb"][768:1536], axis=1).mean()), 4),
            "king_persp0_mean_norm": round(float(np.linalg.norm(w["emb"][1536:1632], axis=1).mean()), 4),
            "king_persp1_mean_norm": round(float(np.linalg.norm(w["emb"][1632:1728], axis=1).mean()), 4),
            "b0_norm": round(float(np.linalg.norm(w["b0"])), 4),
            "w1_norm": round(float(np.linalg.norm(w["w1"])), 4),
            "w2_norm": round(float(np.linalg.norm(w["w2"])), 4),
        }
        # eval on frozen test sets for offline comparison
        tests = {}
        for t in TESTS:
            d = np.load(ROOT / f"artifacts/phase14/datasets/frozen_deep/{t}.npz", allow_pickle=True)
            fp = ROOT / f"artifacts/phase14/features/hybrid_test_n{len(d['fens'])}.npy"
            if fp.exists():
                xt = np.load(fp)
                pt, _, _ = forward_np(w, xt)
                tests[t] = pred_metrics(pt, np.clip(d["cp"].astype(np.float32), -2000, 2000), d.get("phase"))
        res[name] = {"path": str(path.relative_to(ROOT)), "params": w["params"], "hidden": w["hidden"],
                     "hidden2": w["hidden2"], "scale": w["scale"], "val": m,
                     "test_sets": tests,
                     "hidden_utilisation": {
                         "h1_dead_fraction": round(dead_h1, 3),
                         "h1_mean_active_fraction": round(float(active_h1.mean()), 3),
                         "h1_mean_abs_active": round(float(h1.mean()), 3),
                         "h2_dead_fraction": round(dead_h2, 3),
                         "h2_mean_active_fraction": round(float((h2 > 0).mean()), 3),
                         "h2_neuron_active_rate_min": round(float(h2_act_rate.min()), 4),
                         "h2_neuron_active_rate_max": round(float(h2_act_rate.max()), 4)},
                     "calibration": {"slope": round(float(slope), 4), "intercept": round(float(intercept), 2),
                                     "bins": bins},
                     "pred_std": round(float(pred.std()), 1), "target_std": round(float(va_cp.std()), 1)}
    return res


def duel_stats():
    out = {}
    all_rows = []
    for tc in ("tc_10_0", "tc_3_0", "tc_1_0"):
        rows = [json.loads(l) for l in open(DUEL / tc / "records.jsonl")][1:]
        all_rows += [(tc, r) for r in rows]
        w = sum(1 for r in rows if r["score"] == 1.0 and not (r.get("candidate_time_forfeit") or r.get("opponent_time_forfeit")))
        d = sum(1 for r in rows if r["score"] == 0.5 and not (r.get("candidate_time_forfeit") or r.get("opponent_time_forfeit")))
        l = sum(1 for r in rows if r["score"] == 0.0 and not (r.get("candidate_time_forfeit") or r.get("opponent_time_forfeit")))
        ctf = [r["game"] for r in rows if r.get("candidate_time_forfeit")]
        otf = [r["game"] for r in rows if r.get("opponent_time_forfeit")]
        score = sum(r["score"] for r in rows)
        # results by color
        by_color = {}
        for cw in (True, False):
            sub = [r for r in rows if r["candidate_white"] == cw]
            by_color["white" if cw else "black"] = {"n": len(sub), "score": round(sum(r["score"] for r in sub) / max(len(sub), 1), 3)}
        ctime = [r["candidate_mean_move_s"] for r in rows if r.get("candidate_mean_move_s") is not None]
        otime = [r["opponent_mean_move_s"] for r in rows if r.get("opponent_mean_move_s") is not None]
        cmax = [r["candidate_max_move_s"] for r in rows if r.get("candidate_max_move_s") is not None]
        # move-time split by outcome (candidate perspective)
        def mt(pred):
            xs = [r["candidate_mean_move_s"] for r in rows if pred(r) and r.get("candidate_mean_move_s") is not None]
            return round(float(np.mean(xs)), 3) if xs else None
        out[tc] = {
            "n": len(rows), "wins": w, "draws": d, "losses": l, "score_pct": round(100 * score / len(rows), 1),
            "forfeits_candidate": ctf, "forfeits_opponent": otf,
            "overruns_train": sum(r.get("overruns_candidate", 0) + r.get("overruns_opponent", 0) for r in rows),
            "illegal": sum(r.get("candidate_illegal_moves", 0) + r.get("opponent_illegal_moves", 0) for r in rows),
            "terminations": {t: sum(1 for r in rows if r["termination"] == t) for t in sorted(set(r["termination"] for r in rows))},
            "mean_plies": round(float(np.mean([r["plies"] for r in rows])), 1),
            "by_color": by_color,
            "candidate_mean_move_s": round(float(np.mean(ctime)), 3), "opponent_mean_move_s": round(float(np.mean(otime)), 3),
            "candidate_max_move_s_p95": round(float(np.quantile(cmax, 0.95)), 2),
            "candidate_think_when_win": mt(lambda r: r["score"] == 1.0),
            "candidate_think_when_draw": mt(lambda r: r["score"] == 0.5),
            "candidate_think_when_loss": mt(lambda r: r["score"] == 0.0),
        }
    return out


def parse_go(engine: Path, env: dict, fen: str, go: str) -> dict:
    p = subprocess.Popen([str(engine)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, env=env)
    p.stdin.write("uci\n")
    p.stdin.flush()
    while True:
        line = p.stdout.readline()
        if not line or "uciok" in line:
            break
    p.stdin.write("isready\nposition fen " + fen + "\n" + go + "\n")
    p.stdin.flush()
    info = {"depth": 0, "seldepth": 0, "score": None, "nodes": None}
    t0 = time.time()
    while True:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith("info") and " depth " in line:
            toks = line.split()
            for i, t in enumerate(toks):
                if t == "depth":
                    info["depth"] = int(toks[i + 1])
                elif t == "seldepth":
                    info["seldepth"] = int(toks[i + 1])
                elif t == "nodes":
                    info["nodes"] = int(toks[i + 1])
                elif t == "score":
                    info["score"] = toks[i + 1] + " " + toks[i + 2]
        if line.startswith("bestmove"):
            info["bestmove"] = line.split()[1]
            break
    dt = time.time() - t0
    p.stdin.write("quit\n")
    p.stdin.flush()
    try:
        p.wait(timeout=2)
    except Exception:
        p.kill()
    info["wall_s"] = round(dt, 4)
    return info


def engine_stats():
    bench = json.loads(BENCH.read_text())
    rows = bench["rows"]
    # 30 deterministic positions: spread across tactical/endgame categories
    step = max(1, len(rows) // 30)
    sample = rows[::step][:30]
    engines = {
        "nz13_phase13_stable": (ROOT / "release/NovaZero3_GMStyle/engine/nz13",
                                {"NZ13_EVALFILE": str(ROOT / "release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13")},
                                ROOT / "release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13"),
        "nz14_phase14_clean": (ROOT / "experimental/phase14/engine/nz14",
                               {"NZ14_EVALFILE": str(ROOT / "artifacts/phase14/models_clean/exp_hyb_h128_sf12/nnue.nz14")},
                               ROOT / "artifacts/phase14/models_clean/exp_hyb_h128_sf12/nnue.nz14"),
    }
    out = {}
    for name, (eng, env, model) in engines.items():
        if not eng.exists():
            out[name] = {"error": "missing binary"}
            continue
        e = dict(os.environ)
        e.update(env)
        proc = PersistentUci(eng, e)
        depths, walls, scores, times = [], [], [], []
        for r in sample:
            info = proc.go(r["fen"], "go nodes 6000")
            depths.append(info["depth"])
            walls.append(info["wall_s"])
            times.append(info["time"] or 0)
            scores.append(info["score"])
        tm_wall, tm_depth, tm_nodes = [], [], []
        for r in sample[:10]:
            info = proc.go(r["fen"], "go movetime 100")
            tm_wall.append(info["wall_s"])
            tm_depth.append(info["depth"])
            tm_nodes.append(info["nodes"] or 0)
        proc.close()
        mean_go = float(np.mean(times)) / 1000.0
        out[name] = {
            "binary_sha256": __import__("hashlib").sha256(Path(eng).read_bytes()).hexdigest(),
            "model_sha256": __import__("hashlib").sha256(Path(model).read_bytes()).hexdigest(),
            "nodes6000": {"n": len(sample), "mean_depth": round(float(np.mean(depths)), 2),
                          "median_depth": float(np.median(depths)), "min_depth": int(min(depths)),
                          "pct_depth_le_4": round(100 * float(np.mean(np.array(depths) <= 4)), 1),
                          "mean_go_ms": round(float(np.mean(times)), 2),
                          "mean_wall_ms": round(1000 * float(np.mean(walls)), 1),
                          "nps_from_go_ms": int(6000 / max(mean_go, 1e-6)),
                          "mate_scores": sum(1 for s in scores if s and "mate" in s)},
            "movetime100": {"n": 10, "mean_wall_ms": round(1000 * float(np.mean(tm_wall)), 1),
                            "max_wall_ms": round(1000 * float(np.max(tm_wall)), 1),
                            "mean_depth": round(float(np.mean(tm_depth)), 2),
                            "mean_nodes": int(np.mean(tm_nodes))},
        }
    return out


class PersistentUci:
    def __init__(self, engine: Path, env: dict):
        self.p = subprocess.Popen([str(engine)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, env=env)
        self.p.stdin.write("uci\n")
        self.p.stdin.flush()
        while True:
            line = self.p.stdout.readline()
            if not line or "uciok" in line:
                break
        self.p.stdin.write("isready\n")
        self.p.stdin.flush()
        while True:
            line = self.p.stdout.readline()
            if not line or "readyok" in line:
                break

    def go(self, fen: str, go: str) -> dict:
        self.p.stdin.write("position fen " + fen + "\n" + go + "\n")
        self.p.stdin.flush()
        info = {"depth": 0, "seldepth": 0, "score": None, "nodes": None, "time": None}
        t0 = time.time()
        while True:
            line = self.p.stdout.readline()
            if not line:
                break
            if line.startswith("info") and " depth " in line:
                toks = line.split()
                for i, t in enumerate(toks):
                    if t == "depth":
                        info["depth"] = int(toks[i + 1])
                    elif t == "seldepth":
                        info["seldepth"] = int(toks[i + 1])
                    elif t == "nodes":
                        info["nodes"] = int(toks[i + 1])
                    elif t == "time":
                        info["time"] = int(toks[i + 1])
                    elif t == "score":
                        info["score"] = toks[i + 1] + " " + toks[i + 2]
            if line.startswith("bestmove"):
                info["bestmove"] = line.split()[1]
                break
        info["wall_s"] = round(time.time() - t0, 4)
        return info

    def close(self):
        try:
            self.p.stdin.write("quit\n")
            self.p.stdin.flush()
            self.p.wait(timeout=2)
        except Exception:
            self.p.kill()


def sf_eval_batch(fens, depth):
    p = subprocess.Popen([str(SF)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True)
    p.stdin.write("uci\nsetoption name Threads value 1\nsetoption name Hash value 64\nisready\n")
    p.stdin.flush()
    while True:
        line = p.stdout.readline()
        if not line or "readyok" in line:
            break
    out = []
    for fen in fens:
        p.stdin.write(f"position fen {fen}\ngo depth {depth}\n")
        p.stdin.flush()
        score = None
        while True:
            line = p.stdout.readline()
            if line.startswith("info") and " score " in line and f" depth {depth} " in line:
                toks = line.split()
                for i, t in enumerate(toks):
                    if t == "score":
                        score = (toks[i + 1], int(toks[i + 2]))
            if line.startswith("bestmove"):
                break
        out.append(score)
    p.stdin.write("quit\n")
    p.stdin.flush()
    try:
        p.wait(timeout=2)
    except Exception:
        p.kill()
    return out


def label_noise():
    va = np.load(VAL, allow_pickle=True)
    n = len(va["fens"])
    idx = np.linspace(0, n - 1, 48).astype(int)
    fens = [str(bytes(f, "utf-8").decode()) if isinstance(f, bytes) else str(f) for f in va["fens"][idx]]
    t0 = time.time()
    d12 = sf_eval_batch(fens, 12)
    d16 = sf_eval_batch(fens, 16)
    lab = va["cp"][idx].astype(np.float64)
    def tocp(s, mate=2000):
        if s is None:
            return None
        kind, v = s
        if kind == "cp":
            return float(v)
        return float(np.sign(v) * mate)
    v12 = np.array([tocp(s) for s in d12])
    v16 = np.array([tocp(s) for s in d16])
    ok = np.isfinite(v12) & np.isfinite(v16)
    err12_16 = np.abs(np.clip(v12[ok], -2000, 2000) - np.clip(v16[ok], -2000, 2000))
    err_lab_12 = np.abs(np.clip(lab[ok], -2000, 2000) - np.clip(v12[ok], -2000, 2000))
    return {"n": int(ok.sum()), "depth_a": 12, "depth_b": 16,
            "mae_sf12_vs_sf16_cp": round(float(err12_16.mean()), 1),
            "median_abs_sf12_vs_sf16_cp": round(float(np.median(err12_16)), 1),
            "pearson_sf12_vs_sf16": round(float(np.corrcoef(np.clip(v12[ok], -2000, 2000), np.clip(v16[ok], -2000, 2000))[0, 1]), 4),
            "mae_dataset_cp_vs_sf12_now_cp": round(float(err_lab_12.mean()), 1),
            "median_abs_dataset_cp_vs_sf12_now_cp": round(float(np.median(err_lab_12)), 1),
            "pct_ident_label_vs_sf12": round(float((err_lab_12 <= 1).mean() * 100), 1),
            "elapsed_s": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-noise", action="store_true")
    ap.add_argument("--skip-engine", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.skip_engine:
        r = engine_stats()
        (OUT / "engine_stats.json").write_text(json.dumps(r, indent=1))
        print("engine", json.dumps({k: v.get("nodes6000") for k, v in r.items()}))
    r = duel_stats()
    (OUT / "duel_stats.json").write_text(json.dumps(r, indent=1))
    print("duel", json.dumps({k: {"score": v["score_pct"], "ctf": v["forfeits_candidate"], "otf": v["forfeits_opponent"],
                                   "c_time": v["candidate_mean_move_s"], "o_time": v["opponent_mean_move_s"],
                                   "t_w": v["candidate_think_when_win"], "t_l": v["candidate_think_when_loss"]} for k, v in r.items()}))
    r = data_stats()
    (OUT / "data_stats.json").write_text(json.dumps(r, indent=1))
    print("data", json.dumps({k: r[k] for k in ("train_n", "val_n", "overlap_train", "train_white_to_move",
                                                "train_black_to_move", "features", "train_cp", "train_wdl")
                              if k in r}))
    r = model_stats()
    (OUT / "model_stats.json").write_text(json.dumps(r, indent=1))
    for k, v in r.items():
        print("model", k, "val_mae", v["val"]["mae_cp"], "r", v["val"]["pearson"],
              "test_b4", v["test_sets"].get("test_b4_clean", {}).get("mae_cp"),
              "h1_dead", v["hidden_utilisation"]["h1_dead_fraction"],
              "h2_dead", v["hidden_utilisation"]["h2_dead_fraction"],
              "cal_slope", v["calibration"]["slope"])
    if not args.skip_noise:
        r = label_noise()
        (OUT / "label_noise.json").write_text(json.dumps(r, indent=1))
        print("noise", json.dumps(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
