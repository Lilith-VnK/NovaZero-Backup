"""Verify NovaZero Phase 14 deliverables and historical baseline immutability."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

PINNED_PRIOR_PHASE_SHA256 = {
    "artifacts/phase10/audit.json":
        "4caef696562f3526a61df8f169f25112ef66d12a8988e69ad788b1099a560399",
    "artifacts/phase10/benchmarks/cal_gate_draw05_nodes6000.json":
        "98303a2cc1dd14caae3e2d949fbcca97fa77795d60b5acb3f7940efdef4fe302",
    "artifacts/phase10/benchmarks/cal_gate_draw05_nodes6000.pgn":
        "f0f6200766196be8fa8ef7841cabf5b0244208847176e541e4ab2d78cebac50c",
    "artifacts/phase10/benchmarks/cal_phase7_nodes6000.json":
        "ac46cd2e7e518a6ef87d8f6441ab03f8eeb8ba5a7871e5c925024231de620915",
    "artifacts/phase10/benchmarks/cal_phase7_nodes6000.pgn":
        "42bb27d9ab95b8047f510b1c66cc6bbadbf88aad1a5ed3e003508461a87c6718",
    "artifacts/phase10/benchmarks/cal_shared_nodes6000.json":
        "e4f109963433cf10af5271279ae31210cc1b2ee7864fe55537dcba8fb18d50ad",
    "artifacts/phase10/benchmarks/cal_shared_nodes6000.pgn":
        "714da07967e8a3f1ed54fea79467ac66170f08c29ba60cbb2065bdb149e0fbd3",
    "artifacts/phase10/benchmarks/confirm_T050_movetime100.json":
        "5a73eb9cdac4a99e4bfa748d34ad9fe71a9aba717a1c19617b975c1f946730e0",
    "artifacts/phase10/benchmarks/confirm_T050_movetime100.pgn":
        "0f108b5222863502f536066b27a3130c757c6286bb31c2e1c4a0c44e6c2c35dc",
    "artifacts/phase10/benchmarks/confirm_T050_nodes12000.json":
        "59c1e655630513637eb3683cb3a56efe7f78ad6529ce2a9ac25402e79c82842d",
    "artifacts/phase10/benchmarks/confirm_T050_nodes12000.pgn":
        "42f80625fa72192dfd920588c4c501b77ea2f4a800c0063792355b0cdd1a4f52",
    "artifacts/phase10/benchmarks/confirm_T075_movetime100.json":
        "fad163c31a2d81c67759150d13127f304182ced7ff0fc8b0257fd03a6055ead4",
    "artifacts/phase10/benchmarks/confirm_T075_movetime100.pgn":
        "76e61541e800de6163acbc88b8e2f21bf27b57ee486267b562b87f24121121cd",
    "artifacts/phase10/benchmarks/confirm_T075_nodes12000.json":
        "8ef73671d1267940d0a53c6d24340bf8b5607e4618f887f4485b0d5205fc36a2",
    "artifacts/phase10/benchmarks/confirm_T075_nodes12000.pgn":
        "3571d7e475ad30820e18494d4201dcb4c25e8f2a3c1b896d68f1bd831cd27036",
    "artifacts/phase10/benchmarks/shared_draw05_nodes6000.json":
        "db9023f528a92a60dc5d7ba5c6aa1de9b2c709913043edead90fce89eed3a51c",
    "artifacts/phase10/benchmarks/shared_draw05_nodes6000.pgn":
        "68d731230e27affed70d993cc048650190b264ef054b249f673ad9cceb782714",
    "artifacts/phase10/benchmarks/sweep_T050_nodes6000.json":
        "e989f1065e77d8cf5209065afe36e06daf0ac1555748f2554fca202fc6ebc274",
    "artifacts/phase10/benchmarks/sweep_T050_nodes6000.pgn":
        "bc06e332b1dba1b46474d9e914b5afca2797665833a7ece24afbcb63913f17f9",
    "artifacts/phase10/benchmarks/sweep_T075_nodes6000.json":
        "0a0211bfca982770fede0305cac95688c3296e8f06c70a4fe96c57d639ef34c5",
    "artifacts/phase10/benchmarks/sweep_T075_nodes6000.pgn":
        "bdf32ac19551b776fd8688c44e677fea0f874afb71d9a0bde25177b3c0211788",
    "artifacts/phase10/benchmarks/sweep_T400_nodes6000.json":
        "21b8143e80d4f51622ba066f69121bacd43cb3809cf3e43a8e5e83c2caaede2e",
    "artifacts/phase10/benchmarks/sweep_T400_nodes6000.pgn":
        "e370c9b151e71b18dd1c40205fbc8ea0f48ae31335dcf11c876499cf07866e7e",
    "artifacts/data_smoke/manifest.json":
        "8af47c92e66e363b50da93fc7560b0e24e77dc5fcc1b389d43bbce8da9edc906",
    "artifacts/data_smoke/test.npz":
        "536cab51cba088ec48507f3db859578bde8f0a77065f4355137afd6110ab1193",
    "artifacts/data_smoke/train.npz":
        "df68153bdeda0fea52883dcf53c12b51664fe293bbaec03f47a303d1375aec15",
    "artifacts/data_smoke/val.npz":
        "d4364cfa5b823c391e3d537f81f7bbe8294a4a025dad6baddee06f9547e85fbe",
}
PRE_TASK_CHECKPOINT_COMMIT = "29f346cf4f670f2f4938ce64b0144cee91061a49"
# Post-promotion integrity audit (2026-12-21): the only authorized baseline source edits,
# pinned to their exact new hashes. Everything else must still match the task-start baseline.
AUDIT_AUTHORIZED_BASELINE_UPDATES = {
    "novazero/release.py": "8e79464eeb54b1525a256a2c824b0de221a357079cc7da402ea6bda1701124b7",
    "novazero/phase5_release.py": "18dd019803d52df6e609c16e490f863d66803f62b55b3a482daf20e050e89e55",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    checks = {}
    # 1. Baseline preservation: every file hashed at task start that still exists must match.
    man = json.loads((ROOT / "artifacts/phase14/preservation/baseline_hashes.json").read_text())
    mismatches, missing, checked, authorized_updates = [], [], 0, []
    for rel, digest in man["hashes"].items():
        if rel.startswith("artifacts/phase14/"):
            continue
        p = ROOT / rel
        if not p.exists():
            missing.append(rel)
            continue
        checked += 1
        actual = sha256_file(p)
        if actual != digest:
            expected_new = AUDIT_AUTHORIZED_BASELINE_UPDATES.get(rel)
            if expected_new and actual == expected_new:
                authorized_updates.append(rel)
            else:
                mismatches.append(rel)
    checks["baseline_preservation"] = {
        "ok": not mismatches and not missing, "recorded": len(man["hashes"]),
        "checked_present": checked, "mismatches": mismatches[:20], "missing": missing[:20],
        "mismatch_count": len(mismatches), "missing_count": len(missing),
        "authorized_audit_updates": authorized_updates,
    }
    # 1b. Full prior-phase tree preservation: every prior-phase file on disk is listed with a matching hash.
    tree = json.loads((ROOT / "artifacts/phase14/preservation/prior_phase_tree_hashes.json").read_text())
    th = tree["hashes"]
    t_missing, t_mismatch = [], []
    for rel, digest in th.items():
        p = ROOT / rel
        if not p.exists():
            t_missing.append(rel)
        elif sha256_file(p) != digest:
            t_mismatch.append(rel)
    def _is_prior(rel: str) -> bool:
        for ex in tree["exclude"]:
            if rel == ex or rel.startswith(ex):
                return False
            if ex.endswith("*") and rel.startswith(ex[:-1]):
                return False
            if ex.startswith("docs/**/") and rel.startswith("docs/") and ex.split("/")[-1].rstrip("*") in rel:
                return False
        return rel.split("/")[0] in tree["roots"] or rel in tree["extra"]
    disk = set()
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in (".git", "__pycache__", ".pytest_cache", ".mlai")]
        for f in files:
            rel = os.path.relpath(os.path.join(d, f), ROOT)
            if _is_prior(rel):
                disk.add(rel)
    unlisted = sorted(disk - set(th))
    flagged = {}
    for rel in ("artifacts/phase10/audit.json",
                "artifacts/phase10/benchmarks/cal_gate_draw05_nodes6000.json",
                "artifacts/data_smoke/manifest.json",
                "artifacts/data_smoke/train.npz",
                "artifacts/data_smoke/val.npz",
                "artifacts/data_smoke/test.npz"):
        p = ROOT / rel
        flagged[rel] = {"ok": p.exists() and sha256_file(p) == th.get(rel), "listed": rel in th}
    phase10_dir = sum(1 for d, _, fs in os.walk(ROOT / "artifacts/phase10") for _ in fs)
    phase10_listed = sum(1 for rel in th if rel.startswith("artifacts/phase10/"))
    checks["prior_phase_tree_preservation"] = {
        "ok": not t_missing and not t_mismatch and not unlisted and all(v["ok"] for v in flagged.values()),
        "recorded": len(th), "disk_files": len(disk), "checked_present": len(th) - len(t_missing),
        "mismatch_count": len(t_mismatch), "missing_count": len(t_missing),
        "mismatches": t_mismatch[:20], "missing": t_missing[:20], "unlisted": unlisted[:20],
        "unlisted_count": len(unlisted), "counts_by_root": tree["counts_by_root"],
        "phase10_files_on_disk": phase10_dir, "phase10_files_listed": phase10_listed,
        "flagged_restored": flagged,
    }
    # 1c. Independent-source validation of the preservation manifest: it must equal the
    # task-start baseline minus excluded Phase-14 paths plus the explicit extra paths, and
    # pinned prior-phase artifacts must match fixed hashes also held by the pre-task
    # checkpoint object (when available).
    base_h = man["hashes"]
    exclude_rules = tree["exclude"]
    def _excluded(rel: str) -> bool:
        for ex in exclude_rules:
            if rel == ex or rel.startswith(ex):
                return True
            if ex.endswith("*") and rel.startswith(ex[:-1]):
                return True
            if ex.startswith("docs/**/") and rel.startswith("docs/") and ex.split("/")[-1].rstrip("*") in rel:
                return True
        return False
    expected_from_base = {rel: d for rel, d in base_h.items() if not _excluded(rel)}
    manifest_only = sorted(set(th) - set(expected_from_base))
    base_only = sorted(set(expected_from_base) - set(th))
    value_diffs = sorted(rel for rel in set(th) & set(expected_from_base) if th[rel] != expected_from_base[rel])
    extras_ok = all(rel in tree["extra"] and rel in th and (ROOT / rel).exists()
                    and sha256_file(ROOT / rel) == th[rel] for rel in manifest_only)
    derived = tree.get("derived_from", {})
    manifest_consistency = {
        "ok": (not value_diffs and not base_only and set(manifest_only) <= set(tree["extra"])
               and extras_ok
               and derived.get("created_utc") == man.get("created_utc")
               and derived.get("recorded") == len(base_h)
               and tree.get("baseline_excluded_paths") == sorted(rel for rel in base_h if _excluded(rel))),
        "baseline_recorded": len(base_h), "baseline_excluded": tree.get("baseline_excluded_paths"),
        "tree_recorded": len(th), "manifest_minus_baseline": manifest_only,
        "baseline_minus_manifest": base_only, "value_diff_count": len(value_diffs),
        "value_diffs": value_diffs[:20], "extras_ok": extras_ok,
    }
    pinned = {}
    for rel, expected in PINNED_PRIOR_PHASE_SHA256.items():
        p = ROOT / rel
        actual = sha256_file(p) if p.exists() else None
        pinned[rel] = {
            "ok": actual == expected and base_h.get(rel) == expected and th.get(rel) == expected,
            "exists": p.exists(), "sha256": actual,
        }
    gd = ROOT / ".git/mlai-checkpoints"
    if (gd.exists() and subprocess.run(
            ["git", f"--git-dir={gd}", "cat-file", "-e", PRE_TASK_CHECKPOINT_COMMIT + "^{commit}"],
            capture_output=True).returncode == 0):
        ckpt = {"ok": True, "checked": 0, "mismatches": []}
        for rel, expected in PINNED_PRIOR_PHASE_SHA256.items():
            blob = subprocess.run(["git", f"--git-dir={gd}", "show",
                                   f"{PRE_TASK_CHECKPOINT_COMMIT}:{rel}"], capture_output=True).stdout
            ckpt["checked"] += 1
            if hashlib.sha256(blob).hexdigest() != expected:
                ckpt["mismatches"].append(rel)
        ckpt["ok"] = not ckpt["mismatches"]
    else:
        ckpt = {"ok": True, "checked": 0, "mismatches": [],
                "skipped": "pre-task checkpoint object unavailable"}
    checks["preservation_independent_check"] = {
        "ok": manifest_consistency["ok"] and all(v["ok"] for v in pinned.values()) and ckpt["ok"],
        "manifest_consistency": manifest_consistency, "pinned_files": pinned,
        "pre_task_checkpoint_commit": PRE_TASK_CHECKPOINT_COMMIT,
        "pre_task_checkpoint": ckpt,
    }
    # 2. Phase 13 completion verifier still passes.
    p = subprocess.run([sys.executable, "experimental/phase13/tools/verify_completion.py"],
                       cwd=ROOT, capture_output=True, text=True)
    checks["phase13_verification"] = {"ok": p.returncode == 0, "rc": p.returncode,
                                      "tail": p.stdout[-800:]}
    # 3. Phase 14 dataset/model/benchmark manifests.
    p14 = {}
    for rel in ("artifacts/phase14/datasets/sf12_wdl/train.npz",
                "artifacts/phase14/datasets/frozen_deep/val.npz",
                "artifacts/phase14/datasets/frozen_deep/test_v4.npz",
                "artifacts/phase14/datasets/frozen_deep/test_b3.npz",
                "artifacts/phase14/datasets/frozen_deep/test_b4_clean.npz"):
        fp = ROOT / rel
        mpath = fp.with_name(fp.stem + "_manifest.json")
        if fp.exists() and mpath.exists():
            m = json.loads(mpath.read_text())
            ok = sha256_file(fp) == m["out_sha256"]
            p14[rel] = {"ok": ok, "sha256": m["out_sha256"]}
        else:
            p14[rel] = {"ok": False, "error": "missing"}
    for base in ("artifacts/phase14/models", "artifacts/phase14/models_clean"):
        for card in sorted((ROOT / base).glob("exp_*/model_card.json")):
            c = json.loads(card.read_text())
            nnue = card.parent / "nnue.nz14"
            p14[str(nnue.relative_to(ROOT))] = {
                "ok": nnue.exists() and sha256_file(nnue) == c["nnue_sha256"],
                "sha256": c.get("nnue_sha256"), "best_val_mae_cp": c.get("best_val", {}).get("mae_cp"),
                "arch": c.get("arch"), "hidden": c.get("hidden"), "wdl_weight": c.get("config", {}).get("train", {}).get("wdl_weight"),
            }
    bman = ROOT / "artifacts/phase14/benchmarks/manifest.json"
    if bman.exists():
        bm = json.loads(bman.read_text())
        fp = ROOT / bm["path"]
        p14["benchmarks/tactical_endgame_v1.json"] = {
            "ok": fp.exists() and sha256_file(fp) == bm["sha256"], "sha256": bm["sha256"],
            "n": bm["n"], "tactical": bm["tactical"], "endgame": bm["endgame"]}
    else:
        p14["benchmarks/tactical_endgame_v1.json"] = {"ok": False, "error": "missing"}
    checks["phase14_artifacts"] = {"ok": all(v["ok"] for v in p14.values()), "files": p14}
    # 4. Leakage audit.
    la = json.loads((ROOT / "artifacts/phase14/preservation/leakage_audit.json").read_text())
    lk_ok = all(la[k]["overlap"] == 0 for k in ("val", "test_v4", "test_b3", "test_b4_clean"))
    checks["leakage_audit"] = {"ok": lk_ok, "audit": la}
    # 5. Required deliverables present.
    req = [
        "experimental/phase14/engine/nz14",
        "experimental/phase14/tools/train14.py",
        "experimental/phase14/tools/eval_models.py",
        "experimental/phase14/tools/relabel_sf.py",
        "experimental/phase14/tools/benchmarks14.py",
        "tests/test_phase14.py",
        "artifacts/phase14/experiment_registry.json",
        "artifacts/phase14/promotion_decision.json",
        "docs/novazero/research/PHASE14_REPORT.md",
        "docs/novazero/research/PHASE14_ARCHITECTURE.md",
        "docs/novazero/research/PHASE14_DATA_REPORT.md",
        "docs/novazero/research/PHASE14_TRAINING_REPORT.md",
        "docs/novazero/research/PHASE14_SEARCH_REPORT.md",
        "docs/novazero/research/PHASE14_STRENGTH_REPORT.md",
    ]
    checks["deliverables"] = {
        "ok": all((ROOT / r).exists() for r in req),
        "missing": [r for r in req if not (ROOT / r).exists()],
    }
    # 6. Reproducible evidence checks (frozen probe and match validation).
    ev_path = ROOT / "artifacts/phase14/validation/summary.json"
    if ev_path.exists():
        ev = json.loads(ev_path.read_text())
        checks["evidence_validation"] = {"ok": bool(ev.get("ok")), "summary": ev}
    else:
        checks["evidence_validation"] = {"ok": False, "error": "missing artifacts/phase14/validation/summary.json"}
    all_ok = all(c["ok"] for c in checks.values())
    out = {"protocol": "phase14_verification_v1",
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "all_ok": all_ok, "checks": checks}
    (ROOT / "artifacts/phase14/verification.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"all_ok": all_ok,
                      "baseline_checked": checks["baseline_preservation"]["checked_present"],
                      "baseline_mismatches": checks["baseline_preservation"]["mismatch_count"],
                      "baseline_missing": checks["baseline_preservation"]["missing_count"],
                      "prior_phase_tree_checked": checks["prior_phase_tree_preservation"]["checked_present"],
                      "prior_phase_tree_mismatches": checks["prior_phase_tree_preservation"]["mismatch_count"],
                      "prior_phase_tree_missing": checks["prior_phase_tree_preservation"]["missing_count"],
                      "prior_phase_tree_unlisted": checks["prior_phase_tree_preservation"]["unlisted_count"],
                      "preservation_independent_ok": checks["preservation_independent_check"]["ok"],
                      "pinned_prior_phase_files": len(PINNED_PRIOR_PHASE_SHA256),
                      "pre_task_checkpoint_checked": checks["preservation_independent_check"]["pre_task_checkpoint"]["checked"],
                      "phase13_ok": checks["phase13_verification"]["ok"],
                      "evidence_ok": checks["evidence_validation"]["ok"],
                      "phase14_artifacts_ok": checks["phase14_artifacts"]["ok"],
                      "leakage_ok": checks["leakage_audit"]["ok"],
                      "deliverables_ok": checks["deliverables"]["ok"],
                      "deliverables_missing": checks["deliverables"]["missing"]}, indent=1))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
