"""Phase 10 postmortem audit: dataset material mix, leakage, provenance, calibration state.

Reads frozen Phase 5-9 artifacts without modifying them and writes
artifacts/phase10/audit.json. Run: python -m novazero.phase10_audit
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np

from .phase_signal import material_points_from_fen

REPO = Path(__file__).resolve().parents[1]
ART = REPO / "artifacts"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_stats(dataset: Path, split: str, max_rows: int = 80000) -> dict:
    p = dataset / f"{split}.npz"
    z = np.load(p)
    fens = z["fens"]
    n = int(fens.shape[0])
    idx = np.linspace(0, n - 1, min(n, max_rows)).astype(int)
    mats = np.array([material_points_from_fen(str(fens[i])) for i in idx])
    out = {
        "path": str(p.relative_to(REPO)),
        "sha256": sha256(p),
        "rows": n,
        "sampled_rows": int(len(idx)),
        "endgame_material_le22_frac": round(float(np.mean(mats <= 22)), 4),
        "material_le30_frac": round(float(np.mean(mats <= 30)), 4),
        "median_material": float(np.median(mats)),
        "draw_label_frac": round(float(z["wdl"][:, 1].mean()), 4),
        "mean_ply": round(float(z["ply"].mean()), 2),
    }
    if "game_hash" in z.files:
        out["unique_games"] = int(len(np.unique(z["game_hash"])))
    if "domain_id" in z.files:
        out["domain_rows"] = {str(int(k)): int(v) for k, v in zip(*np.unique(z["domain_id"], return_counts=True))}
    return out


def placement_sets(fens) -> set[str]:
    return {str(f).split()[0] for f in fens}


def leak_checks() -> dict:
    union_train = np.load(ART / "phase6/union_v3/train.npz")
    union_val = np.load(ART / "phase6/union_v3/val.npz")
    v4_test = np.load(ART / "phase5/data_gm_v4/test.npz")
    gm_test = np.load(ART / "phase6/gm_broadcast_v3/test.npz")
    tr_pos = placement_sets(union_train["fens"])
    res = {}
    for name, z in (("union_val", union_val), ("v4_test", v4_test), ("gm_v3_test", gm_test)):
        pos = placement_sets(z["fens"])
        res[name] = {
            "fen_piece_placement_overlap": len(tr_pos & pos),
            "game_hash_overlap": len(set(map(str, union_train["game_hash"])) & set(map(str, z["game_hash"]))),
        }
    res["union_train_duplicate_positions"] = int(len(union_train["fens"]) - len(tr_pos))
    res["union_val_vs_tests"] = {
        "v4_test": len(placement_sets(union_val["fens"]) & placement_sets(v4_test["fens"])),
        "gm_v3_test": len(placement_sets(union_val["fens"]) & placement_sets(gm_test["fens"])),
    }
    return res


def calibration_state() -> dict:
    cal_path = ART / "phase10/calibration.json"
    cal = json.loads(cal_path.read_text()) if cal_path.exists() else {}
    rows = {}
    for name, entry in cal.get("models", {}).items():
        src = REPO / entry["src"]
        z = np.load(src)
        wkeys = [k for k in z.files if k.startswith("w_wdl")]
        rows[name] = {
            "src": entry["src"],
            "src_sha256": entry["src_sha256"],
            "wdl_weight_abs_mean": round(float(np.mean([np.mean(np.abs(z[k])) for k in wkeys])), 5),
            "fitted_temperature_union_val": round(float(entry["temperature"]), 4),
            "out": entry.get("out"),
            "out_sha256": entry.get("out_sha256"),
        }
    phase5_baked = None
    p5cal = ART / "phase5/eval/calibration.json"
    if p5cal.exists():
        phase5_baked = json.loads(p5cal.read_text())
    return {"models": rows, "phase5_calibration": phase5_baked}


def preservation() -> dict:
    p = ART / "phase9/preservation/baseline_hashes.json"
    data = json.loads(p.read_text())
    mismatches = []
    files = data.get("files", data if isinstance(data, dict) else {})
    checked = 0
    for rel, expected in files.items():
        exp = expected.get("sha256") if isinstance(expected, dict) else expected
        fp = REPO / rel if not Path(rel).is_absolute() else Path(rel)
        if not fp.exists():
            mismatches.append({"path": rel, "reason": "missing"})
            continue
        checked += 1
        if sha256(fp) != exp:
            mismatches.append({"path": rel, "reason": "hash_mismatch"})
    return {"baseline_file": str(p.relative_to(REPO)), "checked": checked,
            "all_match": not mismatches, "mismatches": mismatches}


def hardware() -> dict:
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines()[:3]:
        k, v = line.split(":")
        mem[k] = v.strip()
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "memory": mem,
        "gpu_present": any(Path(p).exists() for p in ("/dev/nvidia0", "/dev/nvidiactl")),
    }


def main() -> int:
    datasets = {}
    for rel in ("phase6/union_v3", "phase5/data_gm_v4", "phase6/gm_broadcast_v3", "phase7/gm_broadcast_v4"):
        d = ART / rel
        datasets[rel] = {sp: split_stats(d, sp) for sp in ("train", "val", "test") if (d / f"{sp}.npz").exists()}
        mp = d / "manifest.json"
        if mp.exists():
            m = json.loads(mp.read_text())
            datasets[rel]["manifest"] = {
                "revision": m.get("revision"),
                "dataset": m.get("dataset"),
                "created_utc": m.get("created_utc"),
                "leakage_check": m.get("leakage_check"),
                "verification": m.get("verification"),
                "clean": m.get("clean"),
            }
    gm_audit = None
    ga = ART / "phase7/gm_dataset_audit_v4.json"
    if ga.exists():
        gm_audit = json.loads(ga.read_text())
    report = {
        "phase": 10,
        "hardware": hardware(),
        "datasets": datasets,
        "leakage": leak_checks(),
        "calibration_state": calibration_state(),
        "preservation": preservation(),
        "gm_v4_audit": gm_audit,
        "postmortem_corrections": [
            "Phase 9 stated union_v3 endgame (material <= 22) share was about 0.9%. "
            "Direct sampling gives 9.06% for union_v3 train and 11.49% for union_v3 val; "
            "0.71% is the v4_test share under material<=22. The union data is not endgame-poor.",
            "Phase 7/8/9 candidate exports were evaluated with validation-fitted temperature in "
            "reports but the engine benchmarks loaded raw, uncalibrated exports, while the "
            "Phase 5 release weights carry calibration baked in. Candidate-vs-Phase5 benchmarks "
            "confound architecture with evaluation scale.",
        ],
    }
    out = ART / "phase10/audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(f"wrote {out}")
    print("preservation", report["preservation"]["checked"], report["preservation"]["all_match"])
    for rel, splits in datasets.items():
        tr = splits.get("train", {})
        print(rel, "train_endgame", tr.get("endgame_material_le22_frac"), "rows", tr.get("rows"))
    print("leakage", json.dumps(report["leakage"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
