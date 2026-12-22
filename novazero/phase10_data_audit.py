"""Phase 10 dataset structure audit: per-game position density, repeats and openings.

Reads frozen dataset splits without modifying them and writes
artifacts/phase10/dataset_structure.json. Run: python3 -m novazero.phase10_data_audit
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ART = REPO / "artifacts"

DATASETS = {
    "union_v3": ["train", "val"],
    "gm_broadcast_v4": ["train", "val", "test"],
    "data_gm_v4": ["train", "val", "test"],
}


def per_game_stats(game_hash: np.ndarray, ply: np.ndarray) -> dict:
    order = np.lexsort((ply, game_hash))
    gh = game_hash[order]
    pl = ply[order].astype(np.int64)
    counts = np.unique(gh, return_counts=True)[1]
    same_game_prev = np.zeros(len(gh), dtype=bool)
    same_game_prev[1:] = (gh[1:] == gh[:-1]) & (pl[1:] == pl[:-1] + 1)
    return {
        "rows": int(len(gh)),
        "games": int(len(counts)),
        "rows_per_game": {
            "min": int(counts.min()),
            "median": float(np.median(counts)),
            "mean": round(float(counts.mean()), 2),
            "p95": float(np.percentile(counts, 95)),
            "max": int(counts.max()),
        },
        "consecutive_ply_row_frac": round(float(same_game_prev.mean()), 4),
    }


def placement_stats(fens: np.ndarray, game_hash: np.ndarray) -> dict:
    placements = np.array([str(f).split()[0] for f in fens], dtype=object)
    unique_global = len(set(placements))
    seen_by_game: set[tuple[int, str]] = set()
    repeat_in_game = 0
    for gh, pos in zip(game_hash.tolist(), placements):
        key = (gh, pos)
        if key in seen_by_game:
            repeat_in_game += 1
        else:
            seen_by_game.add(key)
    return {
        "unique_placements_global": int(unique_global),
        "duplicate_placement_row_frac_global": round(float(1.0 - unique_global / len(placements)), 4),
        "repeat_placement_within_game_frac": round(float(repeat_in_game / len(placements)), 4),
        "unique_placements_per_game_mean": round(float(unique_global / max(1, len(np.unique(game_hash)))), 2),
    }


def opening_stats(z) -> dict:
    out = {}
    if "opening" in z.files:
        counts = Counter(map(int, z["opening"].tolist()))
        out["opening_bucket_counts"] = dict(sorted((str(k), int(v)) for k, v in counts.items()))
    if "tc_class" in z.files:
        counts = Counter(map(int, z["tc_class"].tolist()))
        out["tc_class_counts"] = dict(sorted((str(k), int(v)) for k, v in counts.items()))
    if "purpose_mask" in z.files:
        counts = Counter(map(int, z["purpose_mask"].tolist()))
        out["purpose_mask_counts"] = dict(sorted((str(k), int(v)) for k, v in counts.items()))
    if "ply" in z.files:
        pl = z["ply"].astype(np.float64)
        out["ply_quantiles"] = {q: float(np.percentile(pl, q)) for q in (0, 25, 50, 75, 95, 100)}
    if "wdl" in z.files:
        wdl = z["wdl"]
        out["draw_label_frac"] = round(float(wdl[:, 1].mean()), 4)
    return out


def audit_split(path: Path) -> dict:
    z = np.load(path)
    res = {"path": str(path.relative_to(REPO))}
    res.update(per_game_stats(z["game_hash"], z["ply"]))
    res.update(placement_stats(z["fens"], z["game_hash"]))
    res.update(opening_stats(z))
    return res


def main() -> int:
    report = {"phase": 10, "datasets": {}}
    for name, splits in DATASETS.items():
        report["datasets"][name] = {}
        for split in splits:
            candidates = [ART / f"phase6/{name}/{split}.npz", ART / f"phase7/{name}/{split}.npz",
                          ART / f"phase5/{name}/{split}.npz"]
            fp = next((c for c in candidates if c.exists()), None)
            if fp is None:
                continue
            report["datasets"][name][split] = audit_split(fp)
            d = report["datasets"][name][split]
            print(f"{name}/{split}: rows={d['rows']} games={d['games']} "
                  f"rows/game mean={d['rows_per_game']['mean']} max={d['rows_per_game']['max']} "
                  f"consec={d['consecutive_ply_row_frac']} repeat_in_game={d['repeat_placement_within_game_frac']}")
    out = ART / "phase10/dataset_structure.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
