"""Build and one-shot open the Phase 4 sealed test set.

Build:
  python -m novazero.sealed build --config configs/phase4_sealed.yaml
Open (once only, after pre-registration has frozen the hash and thresholds):
  python -m novazero.sealed open --config configs/phase4_prereg.yaml

The sealed positions come from a fresh Lichess month shard (2024-02) that was never
used for training or tuning. Opening records a marker file and refuses a second open.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from . import human_data as HD
from .features import PAD_FEATURE
from .human_eval import evaluate_human_likeness
from .style import TYPE_NAMES


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_source(src: dict) -> str:
    local = Path(src["local_path"])
    url = src.get("url")
    if not local.exists():
        if not url:
            raise SystemExit(f"source parquet missing and no URL: {local}")
        local.parent.mkdir(parents=True, exist_ok=True)
        print(f"[sealed] downloading {url} -> {local}", flush=True)
        urllib.request.urlretrieve(url, local)
    actual = sha256_file(local)
    expected = src.get("expected_sha256")
    if expected and actual != expected:
        raise SystemExit(f"source sha256 mismatch: expected {expected}, got {actual}")
    return str(local)


def build_sealed(cfg: dict) -> dict:
    t0 = time.time()
    src = dict(cfg["source"])
    parquet = fetch_source(src)
    hd = dict(cfg["human_data"])
    rows = HD.load_filtered_rows([parquet], int(hd["min_elo"]),
                                 bool(hd.get("require_title", True)),
                                 bool(hd.get("exclude_bot", True)))
    rng = np.random.default_rng(int(cfg.get("seed", 2027)))
    order = rng.permutation(len(rows))
    max_games = int(hd.get("max_games", len(rows)))
    rows = [rows[i] for i in order[:max_games]]
    print(f"[sealed] {len(rows)} filtered games from {parquet}", flush=True)
    tasks = [(r, gid, int(hd.get("max_plies", 120))) for gid, r in enumerate(rows)]
    workers = max(1, min(4, mp.cpu_count()))
    if workers > 1:
        with mp.Pool(workers) as pool:
            samples = list(pool.imap(HD._worker, tasks, chunksize=8))
    else:
        samples = [HD._worker(t) for t in tasks]

    all_rows = []
    game_ids = []
    for gid, res in enumerate(samples):
        for item in res:
            all_rows.append(item)
            game_ids.append(gid)
    max_positions = int(cfg.get("max_positions", 4000))
    if len(all_rows) > max_positions:
        pick = np.sort(rng.choice(len(all_rows), max_positions, replace=False))
        all_rows = [all_rows[int(i)] for i in pick]
        game_ids = [game_ids[int(i)] for i in pick]

    feats, fens, move_idx, legal_off, legal_idx, labels, gids, plies = [], [], [], [], [], [], [], []
    for (fen, f, mi, li, lab, g, ply), gid in zip(all_rows, game_ids):
        row_f = np.full(32, PAD_FEATURE, dtype=np.uint16)
        row_f[:min(32, len(f))] = f[:32]
        feats.append(row_f)
        fens.append(fen.encode("ascii"))
        move_idx.append(mi)
        legal_off.append(len(legal_idx))
        legal_idx.extend(li)
        labels.append(lab)
        gids.append(gid)
        plies.append(ply)
    legal_off.append(len(legal_idx))
    npz_path = Path(cfg["out_npz"])
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        feats=np.stack(feats) if feats else np.zeros((0, 32), dtype=np.uint16),
        fens=np.asarray(fens, dtype="S120"),
        move_idx=np.asarray(move_idx, dtype=np.int16),
        legal_offsets=np.asarray(legal_off, dtype=np.int32),
        legal_idx=np.asarray(legal_idx, dtype=np.int16),
        type_label=np.asarray(labels, dtype=np.int8),
        game_id=np.asarray(gids, dtype=np.int32),
        ply=np.asarray(plies, dtype=np.int16),
        split_id=np.full(len(feats), -1, dtype=np.int8),
    )
    manifest = {
        "name": "NovaZero Phase 4 sealed test set",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "dataset": "Lichess/standard-chess-games (Hugging Face)",
            "license": "CC0-1.0",
            "month": src.get("month"),
            "shard": src.get("shard"),
            "url": src.get("url"),
            "local_parquet_sha256": sha256_file(parquet),
        },
        "disjoint_from_training": (
            "Fresh 2024-02 shard; Phase 2 NNUE training used ChessFENS smoke rows; "
            "Phase 3 style training used Lichess 2024-01 shards 0-2. No game from this "
            "shard was used in training, tuning or baseline selection."
        ),
        "filter": {
            "min_elo": int(hd["min_elo"]),
            "require_title": bool(hd.get("require_title", True)),
            "exclude_bot": bool(hd.get("exclude_bot", True)),
            "max_plies": int(hd.get("max_plies", 120)),
            "max_games": max_games,
        },
        "sampling_seed": int(cfg.get("seed", 2027)),
        "positions": int(len(feats)),
        "games": int(len(set(gids))),
        "type_histogram": {TYPE_NAMES[i]: int((np.asarray(labels) == i).sum())
                           for i in range(len(TYPE_NAMES))},
        "npz_path": str(npz_path),
        "npz_sha256": sha256_file(npz_path),
        "build_config_sha256": sha256_bytes(Path(cfg.get("_config_path", "")).read_bytes())
        if cfg.get("_config_path") and Path(cfg.get("_config_path")).exists() else None,
        "build_seconds": round(time.time() - t0, 2),
    }
    man_path = Path(cfg["out_manifest"])
    man_path.write_text(json.dumps(manifest, indent=1))
    print(f"[sealed] wrote {npz_path} ({manifest['positions']} positions, "
          f"{manifest['games']} games) sha256={manifest['npz_sha256']}", flush=True)
    return manifest


def _get_metric(result: dict, key: str):
    derived = {
        "style_top1_over_uniform": (
            result["gm_move_agreement"]["style_head"]["overall"]["top1"]
            / max(1e-9, result["gm_move_agreement"]["style_head"]["overall"]["uniform_baseline"]["top1"])
        ),
        "style_top3_over_uniform": (
            result["gm_move_agreement"]["style_head"]["overall"]["top3"]
            / max(1e-9, result["gm_move_agreement"]["style_head"]["overall"]["uniform_baseline"]["top3"])
        ),
        "style_minus_objective_top1": (
            result["gm_move_agreement"]["style_head"]["overall"]["top1"]
            - result["gm_move_agreement"]["objective_policy"]["overall"]["top1"]
        ),
        "hybrid_vs_objective_mean_loss_delta": (
            result["no_self_harm"]["overall"]["hybrid_mean_loss_cp"]
            - result["no_self_harm"]["overall"]["objective_mean_loss_cp"]
        ),
    }
    if key in derived:
        return derived[key]
    cur = result
    for part in key.split("."):
        cur = cur[part]
    return cur


def _check(actual, op: str, threshold) -> bool:
    if op == ">=":
        return actual >= threshold
    if op == "<=":
        return actual <= threshold
    if op == ">":
        return actual > threshold
    if op == "<":
        return actual < threshold
    if op == "==":
        return actual == threshold
    raise ValueError(f"unknown operator {op}")


def open_sealed(cfg: dict) -> dict:
    """Open the sealed test set exactly once and evaluate pre-registered thresholds."""
    sealed_path = Path(cfg["sealed_dataset"])
    expected_sha = cfg["sealed_sha256"]
    marker_path = Path(cfg.get("marker", "artifacts/phase4/sealed_open.json"))
    results_path = Path(cfg.get("results", "artifacts/phase4/sealed_results.json"))
    if not sealed_path.exists():
        raise SystemExit(f"sealed dataset missing: {sealed_path}")
    actual_sha = sha256_file(sealed_path)
    if actual_sha != expected_sha:
        raise SystemExit(f"sealed hash mismatch: registered {expected_sha}, found {actual_sha}")
    if marker_path.exists():
        raise RuntimeError(
            f"SEALED TEST SET ALREADY OPENED: {marker_path} exists. "
            "The sealed set is one-shot; it cannot be opened again."
        )
    prereg_path = cfg.get("prereg_doc")
    prereg_sha = None
    if prereg_path and Path(prereg_path).exists():
        prereg_sha = sha256_file(prereg_path)
        if cfg.get("prereg_sha256") and prereg_sha != cfg["prereg_sha256"]:
            raise RuntimeError("pre-registration document hash mismatch")
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create prevents a concurrent double-open.
    with open(marker_path, "x") as f:
        json.dump({
            "opened_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sealed_sha256": actual_sha,
            "prereg_sha256": prereg_sha,
            "prereg_config": cfg.get("_config_path"),
        }, f, indent=1)

    he_cfg = yaml.safe_load(Path(cfg["human_eval_config"]).read_text())
    he_cfg["human_dataset"] = str(sealed_path)
    he_cfg["seed"] = int(cfg.get("seed", 2029))
    result = evaluate_human_likeness(he_cfg, str(sealed_path), None)

    checks = []
    for spec in cfg["thresholds"]:
        actual = _get_metric(result, spec["metric"])
        ok = _check(actual, spec["op"], spec["value"])
        checks.append({
            "name": spec.get("name", spec["metric"]),
            "metric": spec["metric"], "op": spec["op"], "threshold": spec["value"],
            "actual": round(float(actual), 6), "passed": bool(ok),
        })
    passed = all(c["passed"] for c in checks)
    summary = {
        "opened_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sealed_dataset": str(sealed_path),
        "sealed_sha256": actual_sha,
        "prereg_sha256": prereg_sha,
        "seed": he_cfg["seed"],
        "thresholds": cfg["thresholds"],
        "checks": checks,
        "passed": passed,
        "metrics": result,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(summary, indent=1))
    print(f"[sealed] opened once; passed={passed}; wrote {results_path}", flush=True)
    for c in checks:
        print(f"  {'PASS' if c['passed'] else 'FAIL'} {c['name']}: "
              f"{c['actual']} {c['op']} {c['threshold']}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--config", required=True)
    o = sub.add_parser("open")
    o.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg["_config_path"] = args.config
    if args.cmd == "build":
        build_sealed(cfg)
    else:
        try:
            res = open_sealed(cfg)
        except RuntimeError as exc:
            print(str(exc), flush=True)
            return 2
        return 0 if res["passed"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
