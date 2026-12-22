"""Write SHA-256 hashes of Phase 13 models, datasets, engine, configs and results."""
from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "artifacts/phase13/manifests/hashes.json"

PATTERNS = [
    "experimental/phase13/engine/*",
    "experimental/phase13/tools/*",
    "configs/phase13_*.yaml",
    "artifacts/phase13/models/*/nnue_hkp.nz13",
    "artifacts/phase13/models/*/model_card.json",
    "artifacts/phase13/models/*/metrics.jsonl",
    "artifacts/phase13/datasets/expanded_sf10/train.npz",
    "artifacts/phase13/datasets/expanded_sf10/manifest.json",
    "artifacts/phase13/datasets/test_b4_clean.npz",
    "artifacts/phase13/audit.json",
    "artifacts/phase13/evals.json",
    "artifacts/phase13/evals_hyb_h128.json",
    "artifacts/phase13/promotion_decision.json",
    "artifacts/phase13/benchmarks/*.json",
    "artifacts/phase13/benchmarks/*.pgn",
    "tests/test_phase13.py",
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    files = {}
    for pat in PATTERNS:
        for f in sorted(glob.glob(str(REPO / pat))):
            p = Path(f)
            if p.is_file():
                files[str(p.relative_to(REPO))] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"phase": 13, "file_count": len(files), "files": files}, indent=1))
    print(json.dumps({"hashes_file": str(OUT.relative_to(REPO)), "files": len(files)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
