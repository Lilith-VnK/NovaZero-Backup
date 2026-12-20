"""Phase 7 diagnosis: preservation registry, WDL regression root cause and dataset audit.

Read-only over Phase 5/6 artifacts. Produces:
- registry.json: sha256 inventory of the official Phase 5 release, Phase 5 data and all
  Phase 6 datasets/models/reports (provenance for preservation).
- wdl_diagnosis.json: label distributions, duplicate/conflict counts, train/val/test
  overlap, feature parity, per-model WDL/policy metrics on eval60 and frozen test sets
  (raw and val-calibrated), training-curve convergence and pipeline differences.

Usage: python3 -m novazero.phase7_diagnose --config configs/phase7_diagnose.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import chess
import numpy as np
import yaml

from . import board as B
from .encoding import legal_policy_map
from .features import NUM_FEATURES_V2, extract_features_v2
from .phase5_eval import _ece, _log_softmax, _softmax, forward, load_export
from .phase6_neural_eval import fit_temperature_wide

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["win", "draw", "loss"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _fen(value) -> str:
    return value.decode() if isinstance(value, (bytes, bytearray, np.bytes_)) else str(value)


def build_registry(config: dict) -> dict:
    paths = []
    for group in config.get("registry_groups", []):
        for entry in group["paths"]:
            p = ROOT / entry
            if p.is_file():
                paths.append({"group": group["name"], "path": entry, "bytes": p.stat().st_size, "sha256": _sha256(p)})
            elif p.is_dir():
                files = sorted(f for f in p.rglob("*") if f.is_file())
                paths.append({
                    "group": group["name"], "path": entry, "kind": "dir", "files": len(files),
                    "bytes": int(sum(f.stat().st_size for f in files)),
                    "tree_sha256": hashlib.sha256("".join(f"{_rel(f)}:{_sha256(f)}\n" for f in files).encode()).hexdigest(),
                })
            else:
                paths.append({"group": group["name"], "path": entry, "missing": True})
    return {
        "phase": 7,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "official_release": "release/NovaZero2_GMStyle",
        "experimental_candidates": ["artifacts/phase6/models/union_h64", "artifacts/phase6/models/gmv3_h64", "artifacts/phase6/style_gm_v3"],
        "policy": "phase5 release and all phase6 artifacts are read-only; no phase7 deletion or promotion in this registry",
        "inventory": paths,
    }


def _split_arrays(path: Path) -> dict:
    z = np.load(path)
    out = {
        "path": _rel(path),
        "n": int(len(z["fens"])),
        "wdl": z["wdl"].astype(np.float32),
        "fens": [_fen(f) for f in z["fens"]],
        "feat_len": z["feat_len"].astype(np.int64),
        "features": z["features"].astype(np.int64),
    }
    for key in ("speed", "tc_class", "side", "ply", "game_hash", "domain_id", "purpose_mask", "endgame"):
        if key in z.files:
            out[key] = z[key]
    if "pol_idx" in z.files:
        out["pol_idx"] = z["pol_idx"].astype(np.int64)
        out["pol_prob"] = z["pol_prob"].astype(np.float32)
        out["pol_len"] = z["pol_len"].astype(np.int64)
    return out


def split_stats(a: dict) -> dict:
    wdl = a["wdl"]
    pred = wdl.argmax(axis=1)
    counts = np.bincount(pred, minlength=3)
    fen_to_labels: dict[str, set[int]] = defaultdict(set)
    for fen, lab in zip(a["fens"], pred):
        fen_to_labels[fen].add(int(lab))
    dup_rows = len(a["fens"]) - len(fen_to_labels)
    conflict_fens = sum(1 for labels in fen_to_labels.values() if len(labels) > 1)
    row_sum = wdl.sum(axis=1)
    out = {
        "n": a["n"],
        "wdl_mean": [float(x) for x in wdl.mean(axis=0)],
        "wdl_argmax_counts": {CLASS_NAMES[i]: int(counts[i]) for i in range(3)},
        "wdl_argmax_frac": {CLASS_NAMES[i]: float(counts[i] / max(1, len(pred))) for i in range(3)},
        "wdl_rows_sum_to_one": float(np.isclose(row_sum, 1.0).mean()),
        "feat_len_mean": float(a["feat_len"].mean()),
        "feat_len_max": int(a["feat_len"].max()),
        "feature_max_index": int(a["features"].max()),
        "features_at_pad": float((a["features"] >= NUM_FEATURES_V2).mean()),
        "unique_fens": len(fen_to_labels),
        "duplicate_fen_rows": int(dup_rows),
        "conflicting_label_fens": int(conflict_fens),
        "feature_version": "v2" if a["features"].max() < NUM_FEATURES_V2 + 1 else "legacy_or_other",
        "_fens": fen_to_labels,
    }
    for key in ("speed", "tc_class", "domain_id", "purpose_mask"):
        if key in a:
            vals = a[key]
            unique, cnt = np.unique(vals, return_counts=True)
            out[f"{key}_counts"] = {str(int(u)): int(c) for u, c in zip(unique[:20], cnt[:20])}
    if "ply" in a:
        ply = a["ply"].astype(np.float32)
        out["ply_mean"] = float(ply.mean())
        out["ply_p95"] = float(np.percentile(ply, 95))
    if "game_hash" in a:
        out["unique_games"] = int(len(set(a["game_hash"].tolist())))
    if "side" in a:
        out["side_counts"] = {str(int(k)): int(v) for k, v in zip(*np.unique(a["side"], return_counts=True))}
    return out


def feature_parity(a: dict, sample: int = 5) -> dict:
    idx = np.linspace(0, a["n"] - 1, sample, dtype=int)
    matches = 0
    for i in idx:
        bd = B.Board(a["fens"][int(i)])
        recomputed = extract_features_v2(bd)
        stored = sorted(int(x) for x in a["features"][int(i)][: int(a["feat_len"][int(i)])])
        matches += int(recomputed == stored)
    return {"checked": int(sample), "matches": int(matches)}


def _load_jsonl_eval(path: Path) -> dict:
    cases = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    wdl = np.asarray([c["expected"]["wdl_target"] for c in cases], dtype=np.float32)
    feats = []
    for c in cases:
        feats.append(extract_features_v2(B.Board(c["fen"])))
    width = max(len(r) for r in feats)
    arr = np.full((len(feats), max(64, width)), NUM_FEATURES_V2, dtype=np.int64)
    lens = np.asarray([len(r) for r in feats], dtype=np.int64)
    for i, r in enumerate(feats):
        arr[i, : len(r)] = r
    boards = [chess.Board(c["fen"]) for c in cases]
    return {
        "path": _rel(path),
        "n": len(cases),
        "wdl": wdl,
        "features": arr,
        "feat_len": lens,
        "boards": boards,
        "played_policy_idx": np.asarray([c["expected"]["played_policy_idx"] for c in cases], dtype=np.int64),
        "tags": [c["tags"] for c in cases],
    }


def _eval_npz(model: dict, a: dict) -> dict:
    logits, pol_logits = forward(model, a["features"], a["feat_len"])
    out = {"wdl": _wdl_metrics(logits, a["wdl"], 1.0)}
    if "pol_idx" in a:
        out["policy"] = _policy_metrics(pol_logits, a["pol_idx"], a["pol_prob"], a["pol_len"])
    of = model["emb"].shape[0]
    out["features_used"] = "stored_v2" if of >= NUM_FEATURES_V2 else "recomputed_legacy"
    return {"logits": logits, "report": out}


def _wdl_metrics(logits: np.ndarray, target: np.ndarray, temperature: float) -> dict:
    logp = _log_softmax(logits / temperature)
    probs = np.exp(logp)
    pred = probs.argmax(axis=1)
    truth = target.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = (pred == truth).astype(np.float32)
    n = len(target)
    counts = np.bincount(truth, minlength=3)
    recalls = {}
    for c in range(3):
        mask = truth == c
        recalls[CLASS_NAMES[c]] = float((pred[mask] == c).mean()) if counts[c] else None
    pred_counts = np.bincount(pred, minlength=3)
    return {
        "n": int(n),
        "ce": float(-(target * logp).sum(axis=1).mean()),
        "brier": float(((probs - target) ** 2).sum(axis=1).mean()),
        "ece15": float(_ece(conf, correct, bins=15)),
        "top1": float(correct.mean()),
        "mean_confidence": float(conf.mean()),
        "per_class_recall": recalls,
        "pred_counts": {CLASS_NAMES[i]: int(pred_counts[i]) for i in range(3)},
        "pred_frac": {CLASS_NAMES[i]: float(pred_counts[i] / max(1, n)) for i in range(3)},
        "true_counts": {CLASS_NAMES[i]: int(counts[i]) for i in range(3)},
    }


def _policy_metrics(pol_logits: np.ndarray, pol_idx: np.ndarray, pol_prob: np.ndarray, pol_len: np.ndarray) -> dict:
    has = pol_len > 0
    cols = np.arange(pol_idx.shape[1])[None, :]
    valid = cols < pol_len[:, None]
    gathered = np.take_along_axis(pol_logits, np.where(valid, pol_idx, 0).astype(np.int64), axis=1)
    gathered = np.where(valid, gathered, -1e30)
    logp = _log_softmax(gathered)
    prob_weight = pol_prob * valid
    ce = -(prob_weight * logp * valid).sum(axis=1)[has]
    target = np.argmax(prob_weight, axis=1)
    target_logit = np.take_along_axis(gathered, target[:, None], axis=1)[:, 0]
    rank = (gathered > target_logit[:, None]).sum(axis=1)
    return {
        "ce": float(ce.mean()),
        "top1": float(((rank == 0) & has).sum() / max(1, has.sum())),
        "top3": float(((rank < 3) & has).sum() / max(1, has.sum())),
    }


def _eval60_model(model: dict, ev: dict, temperature: float) -> dict:
    logits, pol_logits = forward(model, ev["features"], ev["feat_len"])
    out = {"wdl_raw": _wdl_metrics(logits, ev["wdl"], 1.0),
           "wdl_calibrated": _wdl_metrics(logits, ev["wdl"], temperature)}
    top3_hits = 0
    policy_ce = 0.0
    for i, board in enumerate(ev["boards"]):
        legal = legal_policy_map(board)
        pis = sorted(legal)
        played = int(ev["played_policy_idx"][i])
        top3 = [pis[j] for j in np.argsort(-pol_logits[i, pis])[:3]]
        top3_hits += int(played in top3)
        probs = _softmax(pol_logits[i, pis])
        pos = pis.index(played) if played in pis else None
        policy_ce += float(-np.log(np.clip(probs[pos], 1e-12, 1.0))) if pos is not None else 0.0
    out["policy"] = {"top3": top3_hits / ev["n"], "ce_legal": policy_ce / ev["n"], "top3_hits": top3_hits}
    return out


def training_curves(model_dirs: list[dict]) -> dict:
    out = {}
    for entry in model_dirs:
        name = entry["name"]
        d = ROOT / entry["dir"]
        mpath = d / "metrics.json"
        if not mpath.exists():
            out[name] = {"missing": _rel(mpath)}
            continue
        m = json.loads(mpath.read_text())
        rows = []
        jpath = d / "metrics.jsonl"
        if jpath.exists():
            for line in jpath.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if "val" in r:
                    rows.append({"step": r.get("step"), "epoch": r.get("epoch"), **{k: r["val"].get(k) for k in
                                 ("wdl_logloss", "wdl_brier", "wdl_accuracy", "policy_ce", "policy_top1", "policy_top3")}})
        cfg = m.get("config", {})
        tr = cfg.get("train", {}) if isinstance(cfg, dict) else {}
        out[name] = {
            "metrics_path": _rel(mpath),
            "config_path": m.get("config_path"),
            "seed": m.get("seed"),
            "H": (cfg.get("model", {}) or {}).get("H") if isinstance(cfg, dict) else None,
            "H2": (cfg.get("model", {}) or {}).get("H2") if isinstance(cfg, dict) else None,
            "batch_size": tr.get("batch_size"),
            "epochs": tr.get("epochs"),
            "lr": tr.get("lr"),
            "train_policy": tr.get("train_policy"),
            "policy_weight": tr.get("policy_weight"),
            "steps": m.get("steps"),
            "train_rows": m.get("train_rows"),
            "val_rows": m.get("val_rows"),
            "params": m.get("params"),
            "elapsed_sec": m.get("elapsed_sec"),
            "best_val": m.get("best_val"),
            "final_val": m.get("final_val"),
            "export_sha256": m.get("export_sha256"),
            "checkpoint_sha256": m.get("checkpoint_sha256"),
            "val_curve": rows,
        }
    return out


def diagnose(config: dict) -> dict:
    t0 = time.time()
    splits_dir = {name: {s: _split_arrays(ROOT / p) for s, p in d.items()} for name, d in config["datasets"].items()}
    datasets = {}
    for name, splits in splits_dir.items():
        stats = {s: split_stats(a) | {"feature_parity": feature_parity(a)} for s, a in splits.items()}
        train_fens = stats["train"].pop("_fens")
        ds = {"splits": {s: {k: v for k, v in st.items() if k != "_fens"} for s, st in stats.items()}}
        eval_splits = [s for s in splits if s != "train"]
        ds["train_overlap"] = {}
        for s in eval_splits:
            ds["train_overlap"][f"{s}_fen_overlap"] = int(len(set(train_fens).intersection(stats[s]["_fens"])))
            if "game_hash" in splits["train"] and "game_hash" in splits[s]:
                ds["train_overlap"][f"{s}_game_hash_overlap"] = int(
                    len(set(splits["train"]["game_hash"].tolist()) & set(splits[s]["game_hash"].tolist())))
        if "val" in splits and "test" in splits:
            ds["val_test_overlap"] = {
                "fen_overlap": int(len(set(stats["val"]["_fens"]).intersection(stats["test"]["_fens"]))),
                "game_hash_overlap": (
                    int(len(set(splits["val"]["game_hash"].tolist()) & set(splits["test"]["game_hash"].tolist())))
                    if "game_hash" in splits["val"] and "game_hash" in splits["test"] else None
                ),
            }
        for st in stats.values():
            st.pop("_fens", None)
        datasets[name] = ds

    ev60 = _load_jsonl_eval(ROOT / config["eval60"])
    calib_val = _split_arrays(ROOT / config["calibration_val_v4"])
    calib_val_logits_cache: dict[str, np.ndarray] = {}

    eval_sets = {}
    for es in config["eval_sets"]:
        if es["kind"] == "jsonl":
            eval_sets[es["name"]] = {"kind": "jsonl", "data": ev60, "calib": calib_val}
        else:
            eval_sets[es["name"]] = {
                "kind": "npz",
                "data": _split_arrays(ROOT / es["eval"]),
                "calib": _split_arrays(ROOT / es["val"]),
            }

    models_report = {}
    for entry in config["models"]:
        name = entry["name"]
        export = ROOT / entry["export"]
        if not export.exists():
            models_report[name] = {"export": entry["export"], "missing": True}
            continue
        model = load_export(export)
        item = {"export": entry["export"], "hidden": int(model["emb"].shape[1]), "emb_rows": int(model["emb"].shape[0]),
                "group": entry.get("group", "other"), "eval_sets": {}}
        for es_name, es in eval_sets.items():
            if es["kind"] == "jsonl":
                ev = es["data"]
                if name not in calib_val_logits_cache:
                    calib_val_logits_cache[name], _ = forward(model, calib_val["features"], calib_val["feat_len"])
                T, _ = fit_temperature_wide(calib_val_logits_cache[name], calib_val["wdl"])
                res = _eval60_model(model, ev, T)
                item["eval_sets"][es_name] = {
                    "temperature_from_v4_val": T,
                    "wdl_raw": res["wdl_raw"],
                    "wdl_calibrated": res["wdl_calibrated"],
                    "policy": res["policy"],
                }
            else:
                a = es["data"]
                r = _eval_npz(model, a)
                cv = es["calib"]
                vlogits, _ = forward(model, cv["features"], cv["feat_len"])
                T, val_ce_after = fit_temperature_wide(vlogits, cv["wdl"])
                item["eval_sets"][es_name] = {
                    "temperature": T,
                    "val_ce_after": val_ce_after,
                    "wdl_raw": r["report"]["wdl"],
                    "wdl_calibrated": _wdl_metrics(r["logits"], a["wdl"], T),
                    "policy": r["report"].get("policy"),
                }
        models_report[name] = item

    curves = training_curves(config.get("curve_models", []))
    priors = {
        name: {s: datasets[name]["splits"][s]["wdl_mean"] for s in datasets[name]["splits"]}
        for name in datasets
    }
    eval60_counts = ev60["wdl"].argmax(axis=1)
    return {
        "phase": 7,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_sec": round(time.time() - t0, 2),
        "eval60": {
            "path": ev60["path"], "n": ev60["n"],
            "target_counts": {CLASS_NAMES[i]: int((eval60_counts == i).sum()) for i in range(3)},
            "target_mean": [float(x) for x in ev60["wdl"].mean(axis=0)],
            "tags": dict(Counter(t for tags in ev60["tags"] for t in tags)),
        },
        "datasets": datasets,
        "dataset_class_priors": priors,
        "models": models_report,
        "training_curves": curves,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    out_dir = ROOT / cfg.get("out_dir", "artifacts/phase7")
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg.get("registry_groups"):
        reg = build_registry(cfg)
        (out_dir / "registry.json").write_text(json.dumps(reg, indent=1) + "\n")
        print(f"wrote {_rel(out_dir / 'registry.json')} entries={len(reg['inventory'])}")
    if cfg.get("datasets"):
        rep = diagnose(cfg)
        out_name = cfg.get("output_name", "wdl_diagnosis.json")
        (out_dir / out_name).write_text(json.dumps(rep, indent=1) + "\n")
        print(f"wrote {_rel(out_dir / out_name)} elapsed={rep['elapsed_sec']}s")
        for name, m in rep["models"].items():
            if m.get("missing"):
                print(f"[missing] {name}: {m['export']}")
                continue
            e60 = m["eval_sets"].get("eval60", {})
            v4 = m["eval_sets"].get("v4_test", {})
            gm = m["eval_sets"].get("gm_v3_test", {})
            print(f"[{name}] eval60 top1={e60.get('wdl_calibrated', {}).get('top1', float('nan')):.3f} "
                  f"pred={e60.get('wdl_calibrated', {}).get('pred_counts')} "
                  f"v4_test ce={v4.get('wdl_calibrated', {}).get('ce', float('nan')):.4f} "
                  f"gm3_test ce={gm.get('wdl_calibrated', {}).get('ce', float('nan')):.4f} "
                  f"gm3_test top1={gm.get('wdl_calibrated', {}).get('top1', float('nan')):.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
