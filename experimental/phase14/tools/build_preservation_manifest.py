"""Derive prior_phase_tree_hashes.json from the independent task-start baseline manifest.

The source of truth is artifacts/phase14/preservation/baseline_hashes.json (created at
task start, 2026-12-19T21:41:18Z). Only the explicitly listed extra paths (tracked files
absent from that baseline) are hashed from disk. Nothing else is read from the worktree.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PRES = ROOT / "artifacts/phase14/preservation"
BASELINE = PRES / "baseline_hashes.json"
OUT = PRES / "prior_phase_tree_hashes.json"

ROOTS = ["artifacts", "tools", "release", "novazero", "experimental", "configs",
         "docs", "benchmarks", "evals", "tests", "native"]
EXTRA = ["README.md", "pytest.ini", "experimental/__init__.py"]
EXCLUDE = ["artifacts/phase14/", "experimental/phase14/", "tests/test_phase14.py",
           "configs/phase14*", "docs/**/PHASE14*",
           "release/NovaZero3_GMStyle/", "release/stable_release.json",
           "configs/stable_release.yaml", "tests/test_phase13_stable_promotion.py",
           "novazero/release.py", "novazero/phase5_release.py"]


def excluded(rel: str) -> bool:
    for ex in EXCLUDE:
        if rel == ex or rel.startswith(ex):
            return True
        if ex.endswith("*") and rel.startswith(ex[:-1]):
            return True
        if ex.startswith("docs/**/") and rel.startswith("docs/") and ex.split("/")[-1].rstrip("*") in rel:
            return True
    return False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    base = json.loads(BASELINE.read_text())
    bh = base["hashes"]
    hashes = {rel: digest for rel, digest in bh.items() if not excluded(rel)}
    excluded_paths = sorted(rel for rel in bh if excluded(rel))
    for rel in EXTRA:
        if rel in bh:
            hashes[rel] = bh[rel]
        else:
            hashes[rel] = sha256_file(ROOT / rel)
    counts = {}
    for rel in hashes:
        r = rel.split("/", 1)[0] if "/" in rel else rel
        counts[r] = counts.get(r, 0) + 1
    doc = {
        "protocol": "phase14_prior_phase_tree_v2",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "derived_from": {
            "path": "artifacts/phase14/preservation/baseline_hashes.json",
            "protocol": base.get("protocol"),
            "created_utc": base.get("created_utc"),
            "recorded": len(bh),
        },
        "roots": ROOTS,
        "extra": EXTRA,
        "exclude": EXCLUDE,
        "baseline_excluded_paths": excluded_paths,
        "extra_hashed_from_disk": [rel for rel in EXTRA if rel not in bh],
        "n": len(hashes),
        "counts_by_root": dict(sorted(counts.items())),
        "hashes": dict(sorted(hashes.items())),
    }
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({"out": str(OUT.relative_to(ROOT)), "n": doc["n"],
                      "baseline_recorded": len(bh), "excluded": excluded_paths,
                      "extra_hashed_from_disk": doc["extra_hashed_from_disk"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
