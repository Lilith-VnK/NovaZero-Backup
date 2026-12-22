"""Phase 11 dataset construction: game-capped, position-diverse training splits.

The source frozen split is read only. Output is a new derived split with at most
max_per_game positions per game, evenly spaced across the game, plus an unchanged
copy of the frozen validation split. No source file is modified.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time

import numpy as np
import yaml

SOURCE_DIR = "artifacts/phase6/union_v3"
OUT_DIR = "artifacts/phase11/datasets/union_v3_cap32"


def _select_cap(game_hash: np.ndarray, max_per_game: int) -> np.ndarray:
    if max_per_game <= 0:
        return np.arange(len(game_hash))
    order = np.argsort(game_hash, kind="stable")
    sorted_gh = game_hash[order]
    starts = np.r_[0, np.flatnonzero(sorted_gh[1:] != sorted_gh[:-1]) + 1]
    ends = np.r_[starts[1:], len(order)]
    chosen = []
    for s, e in zip(starts, ends):
        idx = order[s:e]
        if len(idx) <= max_per_game:
            chosen.append(idx)
        else:
            pos = np.rint(np.linspace(0, len(idx) - 1, max_per_game)).astype(int)
            chosen.append(idx[pos])
    return np.sort(np.concatenate(chosen))


def split_stats(z) -> dict:
    gh = z["game_hash"]
    _, counts = np.unique(gh, return_counts=True)
    fens = z["fens"]
    return {
        "rows": int(len(gh)),
        "games": int(len(counts)),
        "unique_fens": int(len(np.unique(fens))),
        "duplicate_fen_rows": int(len(fens) - len(np.unique(fens))),
        "rows_per_game": {
            "min": int(counts.min()),
            "median": float(np.median(counts)),
            "mean": float(counts.mean()),
            "p90": float(np.percentile(counts, 90)),
            "max": int(counts.max()),
        },
        "domain_id_counts": {str(i): int((z["domain_id"] == i).sum())
                             for i in range(int(z["domain_id"].max()) + 1)}
        if "domain_id" in z.files else {},
    }


def build_capped_split(source_dir: str, out_dir: str, max_per_game: int = 32) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    train_path = os.path.join(source_dir, "train.npz")
    val_path = os.path.join(source_dir, "val.npz")
    z = np.load(train_path)
    keep = _select_cap(z["game_hash"], max_per_game)
    arrays = {k: z[k][keep] for k in z.files}
    np.savez(os.path.join(out_dir, "train.npz"), **arrays)
    shutil.copyfile(val_path, os.path.join(out_dir, "val.npz"))

    manifest_name = os.path.join(source_dir, "manifest.json")
    manifest = {}
    if os.path.isfile(manifest_name):
        with open(manifest_name) as fh:
            manifest = json.load(fh)
    manifest["phase11_sampling"] = {
        "source_dir": source_dir,
        "selection": "evenly spaced per game_hash",
        "max_per_game": int(max_per_game),
        "rows_before": int(len(z["game_hash"])),
        "rows_after": int(len(keep)),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)

    train_new = np.load(os.path.join(out_dir, "train.npz"))
    val = np.load(os.path.join(out_dir, "val.npz"))
    train_games = set(np.unique(train_new["game_hash"]).tolist())
    val_games = set(np.unique(val["game_hash"]).tolist())
    result = {
        "source_dir": source_dir,
        "out_dir": out_dir,
        "max_per_game": int(max_per_game),
        "train_before": split_stats(z),
        "train_after": split_stats(train_new),
        "val": split_stats(val),
        "train_val_game_hash_overlap": len(train_games & val_games),
        "train_rows_retained_fraction": float(len(keep) / len(z["game_hash"])),
    }
    with open(os.path.join(out_dir, "data_audit.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase11_data_cap32.yaml")
    args = ap.parse_args()
    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)
    result = build_capped_split(cfg.get("source_dir", SOURCE_DIR),
                                cfg.get("out_dir", OUT_DIR),
                                int(cfg.get("max_per_game", 32)))
    print(json.dumps({
        "out_dir": result["out_dir"],
        "rows_before": result["train_before"]["rows"],
        "rows_after": result["train_after"]["rows"],
        "games_before": result["train_before"]["games"],
        "games_after": result["train_after"]["games"],
        "rows_per_game_median_after": result["train_after"]["rows_per_game"]["median"],
        "duplicate_fen_rows_after": result["train_after"]["duplicate_fen_rows"],
        "overlap": result["train_val_game_hash_overlap"],
    }, indent=1))


if __name__ == "__main__":
    main()
