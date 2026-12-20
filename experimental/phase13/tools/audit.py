"""Phase 13 Stage 0: independent audit of Phase 12 artifacts and preservation manifest."""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import chess
import chess.pgn
import numpy as np

REPO = Path(__file__).resolve().parents[3]
A13 = REPO / "artifacts/phase13"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_preservation() -> dict:
    out = {}
    roots = [REPO / "release", REPO / "experimental/phase12", REPO / "docs/novazero/research/phase12",
             REPO / "docs/novazero/research/PHASE12_REPORT.md", REPO / "tests/test_phase12.py"]
    for ph in range(5, 13):
        roots.append(REPO / f"artifacts/phase{ph}")
    for root in roots:
        if root.is_file():
            out[str(root.relative_to(REPO))] = {"bytes": root.stat().st_size, "sha256": sha(root)}
            continue
        if not root.exists():
            continue
        for dp, _, fns in os.walk(root):
            for fn in sorted(fns):
                p = Path(dp) / fn
                if p.is_symlink() or not p.is_file():
                    continue
                rel = str(p.relative_to(REPO))
                if "/__pycache__/" in rel or rel.endswith(".pyc"):
                    continue
                out[rel] = {"bytes": p.stat().st_size, "sha256": sha(p)}
    return out


def verify_val_metrics() -> dict:
    sys.path.insert(0, str(REPO))
    from experimental.phase12.tools.train import forward_numpy, load_nnue_numpy
    z = np.load(REPO / "artifacts/phase12/datasets/nnue_sf10/val.npz", allow_pickle=True)
    fens = [str(x) for x in z["fens"]]
    cp = z["cp"].astype(np.float64)
    w = load_nnue_numpy(str(REPO / "artifacts/phase12/models/main/nnue768_main.nz12"))
    pred = forward_numpy(w, fens).astype(np.float64)
    mae = float(np.abs(pred - cp).mean())
    pearson = float(np.corrcoef(pred, cp)[0, 1])
    sign = float((np.sign(pred) == np.sign(cp)).mean())
    return {"n": len(fens), "val_mae_cp": round(mae, 3), "val_pearson": round(pearson, 4),
            "val_sign_acc": round(sign, 4),
            "registry_val_mae_154_16": abs(mae - 154.16) < 0.02,
            "registry_pearson_0_5537": abs(pearson - 0.5537) < 0.0002}


def verify_prior_and_logloss() -> dict:
    z = np.load(REPO / "artifacts/phase6/union_v3/val.npz", allow_pickle=True)
    wdl = z["wdl"].astype(np.float64)
    wdl = wdl / wdl.sum(axis=1, keepdims=True)
    p = wdl.mean(axis=0)
    soft_ce_prior = float(-(wdl * np.log(p)).mean())
    hard_labels = wdl.argmax(axis=1)
    ce_prior = float(-np.log(p[hard_labels]).mean())  # one-hot labels, constant class prior
    ce_uniform = float(math.log(3.0))
    reported = {}
    for pat in ("artifacts/phase9/**/metrics.json", "artifacts/phase10/**/metrics.json",
                "artifacts/phase11/**/metrics.json", "artifacts/phase9/**/model_card.json"):
        for f in glob.glob(str(REPO / pat), recursive=True):
            try:
                d = json.loads(Path(f).read_text())
            except Exception:
                continue
            text = json.dumps(d)
            if "val_logloss" in text or "val_ce" in text:
                for k in ("val_logloss", "val_ce", "val_loss"):
                    if isinstance(d.get(k), (int, float)):
                        reported[str(Path(f).relative_to(REPO))] = d[k]
    return {"val_rows": int(len(wdl)), "class_prior": [round(float(x), 4) for x in p],
            "hard_label_ce_prior": round(ce_prior, 4), "hard_label_ce_uniform": round(ce_uniform, 4),
            "soft_label_ce_prior": round(soft_ce_prior, 4),
            "note": "Phase 12 audits report hard-label CE of a constant prior (1.0973)"}


def verify_leakage() -> dict:
    sets = {}
    for s in ("train", "val", "test_v4", "test_b3", "test_b4"):
        z = np.load(REPO / f"artifacts/phase12/datasets/nnue_sf10/{s}.npz", allow_pickle=True)
        sets[s] = set(str(x) for x in z["fens"])
    res = {"rows": {k: len(v) for k, v in sets.items()}}
    for t in ("val", "test_v4", "test_b3", "test_b4"):
        res[f"train\u2229{t}"] = len(sets["train"] & sets[t])
    return res


def verify_benchmarks() -> dict:
    out = {}
    bdir = REPO / "artifacts/phase12/benchmarks"
    for f in sorted(glob.glob(str(bdir / "nz12_vs_*.json"))):
        d = json.loads(Path(f).read_text())
        pgn = Path(f).with_suffix(".pgn")
        games, legal, illegal_total, result_mismatch = 0, 0, 0, 0
        if pgn.exists():
            with open(pgn) as fh:
                while True:
                    g = chess.pgn.read_game(fh)
                    if g is None:
                        break
                    games += 1
                    b = chess.Board()
                    ok = True
                    for mv in g.mainline_moves():
                        if mv not in b.legal_moves:
                            ok = False
                            break
                        b.push(mv)
                    if ok:
                        legal += 1
                    illegal_total += 0 if ok else 1
        recs = d["records"]
        w = sum(1 for r in recs if r["score"] == 1.0)
        dr = sum(1 for r in recs if r["score"] == 0.5)
        l = sum(1 for r in recs if r["score"] == 0.0)
        out[Path(f).stem] = {
            "json_games": len(recs), "pgn_games": games, "pgn_legal_games": legal,
            "pgn_illegal_games": illegal_total, "json_wdl": [w, dr, l],
            "reported_score": d["score"], "recomputed_score": round((w + 0.5 * dr) / max(len(recs), 1), 4),
            "reported_elo": d["elo"], "forfeits": d["candidate_forfeits"], "overruns": d["overruns"],
            "score_consistent": abs(d["score"] - (w + 0.5 * dr) / max(len(recs), 1)) < 1e-3,
        }
    return out


def build_clean_test_b4() -> dict:
    src = REPO / "artifacts/phase12/datasets/nnue_sf10/test_b4.npz"
    tr = np.load(REPO / "artifacts/phase12/datasets/nnue_sf10/train.npz", allow_pickle=True)
    tb = np.load(src, allow_pickle=True)
    train_fens = set(str(x) for x in tr["fens"])
    keep = np.array([str(x) not in train_fens for x in tb["fens"]])
    outdir = REPO / "artifacts/phase13/datasets"
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez(outdir / "test_b4_clean.npz", fens=tb["fens"][keep], cp=tb["cp"][keep], phase=tb["phase"][keep])
    meta = {"source": "artifacts/phase12/datasets/nnue_sf10/test_b4.npz (read-only)",
            "rows_source": int(len(tb["fens"])), "rows_removed_train_overlap": int((~keep).sum()),
            "rows_kept": int(keep.sum()), "sha256_source": sha(src),
            "sha256_clean": sha(outdir / "test_b4_clean.npz")}
    return meta


def main() -> int:
    A13.mkdir(parents=True, exist_ok=True)
    pres = collect_preservation()
    (A13 / "preservation").mkdir(parents=True, exist_ok=True)
    (A13 / "preservation/baseline_hashes.json").write_text(json.dumps(pres, indent=0))
    audit = {
        "preservation": {"files": len(pres)},
        "val_metrics": verify_val_metrics(),
        "prior_and_logloss": verify_prior_and_logloss(),
        "leakage": verify_leakage(),
        "benchmarks": verify_benchmarks(),
        "clean_test_b4": build_clean_test_b4(),
        "hardware": {"logical_cpus": os.cpu_count()},
    }
    (A13 / "audit.json").write_text(json.dumps(audit, indent=1))
    print(json.dumps(audit, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
