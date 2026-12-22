"""Real-data preparation from ChessFENS parquet shards into leak-free split npz files."""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from . import board as B
from .encoding import legal_policy_map
from .features import extract_features, PAD_FEATURE, NUM_FEATURES_PADDED

MAX_FEATURES = 32
MAX_MOVES = 220
DEFAULT_DATASET = "Maxlegrec/ChessFENS"
DEFAULT_REVISION = "0d8d4e6bbda49d42e84c3272be026701659a457c"
DEFAULT_PARQUET = "/vercel/sandbox/data/chessfens-00000.parquet"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cluster_id(fen: str) -> str:
    parts = fen.split()
    return parts[0] + " " + parts[1]


def split_of(cluster: str, seed: int, val_frac: float, test_frac: float) -> str:
    h = hashlib.md5(f"{seed}:{cluster}".encode()).digest()
    u = int.from_bytes(h[:8], "big") / 2 ** 64
    if u < val_frac:
        return "val"
    if u < val_frac + test_frac:
        return "test"
    return "train"


def prepare(config: dict) -> dict:
    """Read the configured parquet slice, build splits and write manifest; returns manifest."""
    import pyarrow.parquet as pq

    dc = config["data"]
    seed = int(config.get("seed", 0))
    out_dir = dc["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "manifest.json")
    parquet = dc.get("parquet", DEFAULT_PARQUET)
    row_group = int(dc.get("row_group", 0))
    max_rows = int(dc.get("max_rows", 0))
    val_frac = float(dc.get("val_frac", 0.15))
    test_frac = float(dc.get("test_frac", 0.15))
    manifest_extra = {"dataset_id": dc.get("dataset_id", DEFAULT_DATASET),
                      "revision": dc.get("revision", DEFAULT_REVISION),
                      "parquet": parquet, "row_group": row_group, "max_rows": max_rows,
                      "val_frac": val_frac, "test_frac": test_frac, "seed": seed}

    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            old = json.load(f)
        if old.get("config") == manifest_extra and all(
                os.path.exists(os.path.join(out_dir, s + ".npz")) for s in ("train", "val", "test")):
            return old

    pf = pq.ParquetFile(parquet)
    table = pf.read_row_group(row_group)
    if max_rows > 0:
        table = table.slice(0, max_rows)
    cols = table.to_pydict()
    fens, wdls, pols = cols["fen"], cols["wdl"], cols["policy"]

    rows = {s: {"fens": [], "feat_len": [], "features": [], "wdl": [], "pol_len": [],
                "pol_idx": [], "pol_prob": []} for s in ("train", "val", "test")}
    clusters = {s: set() for s in ("train", "val", "test")}
    seen_fen = set()
    stats = {"rows_read": 0, "skipped_illegal_policy_mismatch": 0, "skipped_no_legal_moves": 0,
             "skipped_duplicate_position": 0, "skipped_feature_overflow": 0}

    for fen, wdl, pol in zip(fens, wdls, pols):
        stats["rows_read"] += 1
        bd = B.Board(fen)
        if fen in seen_fen:
            stats["skipped_duplicate_position"] += 1
            continue
        seen_fen.add(fen)
        pmap = legal_policy_map(bd)
        if not pmap:
            stats["skipped_no_legal_moves"] += 1
            continue
        pol_nz = {i for i, v in enumerate(pol) if v >= 0}
        if pol_nz != set(pmap):
            # dataset FENs with inconsistent castling rights can carry pseudo-castling entries
            stats["skipped_illegal_policy_mismatch"] += 1
            continue
        feats = extract_features(bd)
        if len(feats) > MAX_FEATURES:
            stats["skipped_feature_overflow"] += 1
            continue
        cid = cluster_id(fen)
        s = split_of(cid, seed, val_frac, test_frac)
        clusters[s].add(cid)
        r = rows[s]
        r["fens"].append(fen)
        r["feat_len"].append(len(feats))
        r["features"].append(feats + [PAD_FEATURE] * (MAX_FEATURES - len(feats)))
        r["wdl"].append([float(x) for x in wdl])
        idxs = sorted(pmap.keys())
        probs = [max(float(pol[i]), 0.0) for i in idxs]
        total = sum(probs)
        probs = [p / total for p in probs]
        r["pol_len"].append(len(idxs))
        r["pol_idx"].append(idxs + [0] * (MAX_MOVES - len(idxs)))
        r["pol_prob"].append(probs + [0.0] * (MAX_MOVES - len(idxs)))

    # leakage check
    leak = (clusters["train"] & clusters["val"]) | (clusters["train"] & clusters["test"]) | \
           (clusters["val"] & clusters["test"])
    if leak:
        raise RuntimeError(f"split leakage detected: {len(leak)} shared clusters")

    split_info = {}
    for s in ("train", "val", "test"):
        r = rows[s]
        n = len(r["fens"])
        path = os.path.join(out_dir, s + ".npz")
        np.savez_compressed(
            path,
            features=np.array(r["features"], dtype=np.uint16),
            feat_len=np.array(r["feat_len"], dtype=np.uint8),
            wdl=np.array(r["wdl"], dtype=np.float32),
            pol_idx=np.array(r["pol_idx"], dtype=np.uint16),
            pol_prob=np.array(r["pol_prob"], dtype=np.float32),
            pol_len=np.array(r["pol_len"], dtype=np.uint16),
            fens=np.array(r["fens"]),
        )
        split_info[s] = {"rows": n, "clusters": len(clusters[s]), "sha256": sha256_file(path),
                         "mean_wdl": [float(x) for x in np.array(r["wdl"]).mean(0)] if n else None}

    manifest = {
        "config": manifest_extra,
        "parquet_sha256": sha256_file(parquet),
        "num_features": NUM_FEATURES_PADDED,
        "splits": split_info,
        "stats": stats,
        "leakage_check": {"shared_clusters": 0, "split_unit": "piece_placement + side_to_move",
                          "assignment": "md5(seed:cluster)"},
        "notes": "Rows are white-to-move canonical positions; features are side-to-move relative.",
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


def load_split(out_dir: str, split: str) -> dict:
    p = os.path.join(out_dir, split + ".npz")
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def ensure_prepared(config: dict) -> dict:
    return prepare(config)
