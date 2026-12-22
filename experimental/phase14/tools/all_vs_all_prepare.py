"""Prepare the Phase 14 all-vs-all round-robin tournament.

Inventories every Phase 14 checkpoint under artifacts/phase14, verifies each
through the nz14 engine and the Python reference evaluator, classifies it,
writes MODEL_INVENTORY.csv / MODEL_MANIFEST.json, freezes the tournament
configuration and opening bank, and records a preservation baseline of all
historical artifacts.

Usage:
  python3 experimental/phase14/tools/all_vs_all_prepare.py
  python3 experimental/phase14/tools/all_vs_all_prepare.py --smoke
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import chess  # noqa: E402

from experimental.phase14.tools.eval_models import (  # noqa: E402
    arch_for_in,
    load_npz_model,
    predict_numpy,
)
from experimental.phase14.tools.train14 import extract_features  # noqa: E402

ENGINE = ROOT / "experimental/phase14/engine/nz14"
ENGINE_SHA256 = "469a917bd000bfdc3bd88d57c145ba0ac4b0e40d9ee41c9ec604ad0a5ded0042"
VERIFY_FEN = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
MAIA_DIR = ROOT / "artifacts/phase14/maia2_rapid_2000"
OPENINGS_SRC = MAIA_DIR / "openings/openings_100.json"
OPENINGS_SHA256 = "0fe18959bb426b66b979330b0dcbb66f7fc06de8fed6ff6c1330765c23ec34e2"

DEFAULT_OUT = ROOT / "artifacts/phase14/all_vs_all"
SMOKE_OUT = ROOT / "artifacts/phase14/all_vs_all_smoke"
PHASE14_TOURNAMENT_DIRS = [
    "all_vs_all",
    "all_vs_all_smoke",
    "all_vs_all_quick100",
    "all_vs_all_e2e_smoke",
    "all_vs_all_e2e_smoke2",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_digest(root: Path, exclude: list[Path] | None = None) -> dict:
    exclude = [p.resolve() for p in (exclude or [])]
    h = hashlib.sha256()
    n = 0
    total = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rp = p.resolve()
        if any(rp == e or e in rp.parents for e in exclude):
            continue
        rel = str(p.relative_to(ROOT))
        size = p.stat().st_size
        digest = sha256_file(p)
        h.update(f"{rel}\t{size}\t{digest}\n".encode())
        n += 1
        total += size
    return {"sha256": h.hexdigest(), "files": n, "bytes": total}


def is_excluded_path(p: Path) -> bool:
    rp = p.resolve()
    for name in PHASE14_TOURNAMENT_DIRS:
        if (ROOT / "artifacts/phase14" / name).resolve() in rp.parents:
            return True
    return False


def discover_models() -> dict:
    phase14 = ROOT / "artifacts/phase14"
    nnue_files = []
    other_ckpts = []
    for p in sorted(phase14.rglob("*")):
        if not p.is_file():
            continue
        if is_excluded_path(p):
            continue
        if (MAIA_DIR.resolve()) in p.resolve().parents:
            continue
        if p.name == "nnue.nz14" or p.suffix == ".nz14":
            nnue_files.append(p)
        elif p.name in ("model.pt", "checkpoint_last.pt") or p.suffix == ".nnue":
            other_ckpts.append(p)
    # Non-phase14 stray checkpoints that could be mistaken for Phase 14 models
    other_dirs = []
    for d in ("experimental/phase14", "configs"):
        base = ROOT / d
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix in (".nz14", ".nz13", ".nnue"):
                other_dirs.append(str(p.relative_to(ROOT)))
    return {
        "nnue_files": [str(p.relative_to(ROOT)) for p in nnue_files],
        "other_checkpoint_files": [str(p.relative_to(ROOT)) for p in other_ckpts],
        "experimental_config_checkpoints": other_dirs,
        "excluded_dirs": [
            "artifacts/phase14/maia2_rapid_2000 (Maia-2 external benchmark)",
            "artifacts/phase14/all_vs_all (this tournament output)",
            "artifacts/phase14/all_vs_all_smoke (smoke-test output)",
            "artifacts/phase14/all_vs_all_quick100 (100-game quick tournament output)",
        ],
        "scanned_root": "artifacts/phase14/**",
    }


def engine_probe(eval_file: Path) -> dict:
    cmds = (
        "uci\n"
        f"setoption name EvalFile value {eval_file.resolve()}\n"
        "isready\n"
        f"position fen {VERIFY_FEN}\n"
        "eval\n"
        "position startpos\n"
        "go depth 1\n"
        "quit\n"
    )
    proc = subprocess.run([str(ENGINE)], input=cmds, text=True, capture_output=True, timeout=60)
    out = proc.stdout.splitlines()
    cp = None
    bestmove = None
    name = None
    for line in out:
        if line.startswith("NNUE eval "):
            cp = int(line.split()[2])
        elif line.startswith("bestmove "):
            bestmove = line.split()[1] if len(line.split()) > 1 else None
        elif line.startswith("id name "):
            name = line[len("id name "):]
    move_legal = bool(bestmove and bestmove != "0000" and
                      chess.Move.from_uci(bestmove) in chess.Board().legal_moves)
    return {
        "returncode": proc.returncode,
        "eval_cp": cp,
        "bestmove": bestmove,
        "bestmove_legal": move_legal,
        "engine_name": name,
        "stderr": proc.stderr.splitlines()[:5],
        "stdout_lines": len(out),
    }


def python_eval(model_path: Path, fen: str) -> tuple[str, float]:
    m = load_npz_model(model_path)
    arch = arch_for_in(m["in_size"])
    x = extract_features([fen], arch)
    y = predict_numpy(m, x)
    return arch, float(y[0])


def previous_benchmark() -> dict:
    path = MAIA_DIR / "RESULTS.csv"
    out = {}
    if not path.exists():
        return out
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("stage") not in (None, "full"):
                continue
            out[row["model_id"]] = {
                "rank": int(row["rank"]),
                "games": int(row["games"]),
                "wins": int(row["wins"]),
                "draws": int(row["draws"]),
                "losses": int(row["losses"]),
                "score_pct": float(row["score_pct"]),
                "elo_estimate": float(row["elo_estimate"]),
                "elo_ci95_low": float(row["elo_ci95_low"]),
                "elo_ci95_high": float(row["elo_ci95_high"]),
            }
    return out


def classify(rel_dir: str, name: str, train_sha: str, train_source: str) -> tuple[str, str, str]:
    if rel_dir.startswith("models_clean/"):
        return (
            "CLEAN",
            "relabel_fix_applied",
            "clean relabeled SF12/WDL dataset; valid clean Phase 14 candidate",
        )
    if name.startswith("smoke_"):
        return (
            "EXPERIMENTAL",
            "smoke_subset_8000_rows",
            "smoke-test training run on an 8000-row subset; valid loadable experimental checkpoint",
        )
    if train_sha.startswith("fbd4efc2"):
        return (
            "SUPERSEDED_PRE_FIX",
            "pre_relabel_fix_corrupted_merge",
            "trained on corrupted pre-fix relabeled dataset (sha fbd4efc2); superseded by models_clean, retained as valid historical checkpoint",
        )
    if "expanded_sf10" in train_source or "sf10" in name:
        return (
            "SUPERSEDED_PRE_FIX",
            "pre_sf12_dataset_expanded_sf10",
            "trained on pre-SF12 expanded_sf10 dataset; superseded by SF12 clean candidates, retained as valid historical checkpoint",
        )
    return (
        "SUPERSEDED_PRE_FIX",
        "superseded",
        "superseded pre-fix Phase 14 checkpoint; retained as valid historical checkpoint",
    )


def inventory_models(verify: bool = True) -> tuple[list[dict], dict]:
    scan = discover_models()
    dirs = []
    for rel in scan["nnue_files"]:
        p = ROOT / rel
        dirs.append(p.parent)
    dirs = sorted(set(dirs), key=lambda d: str(d.relative_to(ROOT)))
    prev = previous_benchmark()
    models = []
    seen_hash: dict[str, str] = {}
    verification_rows = []
    for d in dirs:
        rel_dir = str(d.relative_to(ROOT / "artifacts/phase14"))
        card_path = d / "model_card.json"
        card = json.loads(card_path.read_text()) if card_path.exists() else {}
        nnue = d / "nnue.nz14"
        sha = sha256_file(nnue)
        size = nnue.stat().st_size
        name = card.get("name") or d.name
        train_source = card.get("train_source", "")
        train_sha = card.get("train_source_sha256", "")
        train_rows = int(card.get("train_rows", 0) or 0)
        eligibility, fix_status, eligibility_reason = classify(rel_dir, name, train_sha, train_source)
        arch = card.get("arch", "")
        in_size = int(card.get("in_size", 0) or 0)
        hidden = int(card.get("hidden", 0) or 0)
        hidden2 = int(card.get("hidden2", 0) or 0)
        scale = card.get("scale", 100.0)
        params = in_size * hidden + hidden + hidden2 * hidden + hidden2 + hidden2 + 1
        model_pt = d / "model.pt"
        ckpt_last = d / "checkpoint_last.pt"
        pt_sha = sha256_file(model_pt) if model_pt.exists() else ""
        ckpt_sha = sha256_file(ckpt_last) if ckpt_last.exists() else ""
        probe = engine_probe(nnue) if verify else {}
        py_arch, py_cp = "", None
        py_err = ""
        if verify:
            try:
                py_arch, py_cp = python_eval(nnue, VERIFY_FEN)
            except Exception as exc:  # pragma: no cover
                py_err = repr(exc)
        engine_cp = probe.get("eval_cp")
        identity_ok = bool(
            verify
            and probe.get("returncode") == 0
            and engine_cp is not None
            and py_cp is not None
            and abs(engine_cp - round(py_cp)) <= 1
            and probe.get("bestmove_legal")
        )
        loadable = bool(verify and probe.get("returncode") == 0 and engine_cp is not None)
        if verify and not identity_ok:
            eligibility = "INVALID"
            fix_status = "invalid_or_unloadable"
            eligibility_reason = (
                f"identity/loading verification failed: engine_cp={engine_cp} "
                f"python_cp={py_cp} bestmove_legal={probe.get('bestmove_legal')} err={py_err}"
            )
        if sha in seen_hash:
            eligibility_reason += f"; duplicate weight hash of {seen_hash[sha]}"
        seen_hash.setdefault(sha, rel_dir)
        prev_row = prev.get(name)
        row = {
            "model_id": name,
            "directory": rel_dir,
            "checkpoint_path": str(nnue.relative_to(ROOT)),
            "sha256": sha,
            "size_bytes": size,
            "arch": arch or py_arch,
            "in_size": in_size,
            "hidden": hidden,
            "hidden2": hidden2,
            "scale": scale,
            "parameter_count": params,
            "train_source": train_source,
            "train_source_sha256": train_sha,
            "train_rows": train_rows,
            "val_source": card.get("val_source", ""),
            "val_source_sha256": card.get("val_source_sha256", ""),
            "training_data_version": (
                "clean_sf12_wdl_relabel_fix" if eligibility == "CLEAN" else
                ("smoke_subset_8000" if name.startswith("smoke_") else
                 ("expanded_sf10" if "sf10" in train_source else "pre_fix_relabel"))
            ),
            "best_epoch": card.get("best_epoch", ""),
            "seed": card.get("seed", ""),
            "val_mae_cp": (card.get("best_val") or {}).get("mae_cp", ""),
            "fix_status": fix_status,
            "eligibility": eligibility,
            "inclusion": "INCLUDED" if identity_ok else "EXCLUDED",
            "inclusion_reason": eligibility_reason if identity_ok else eligibility_reason,
            "model_card_nnue_sha_match": card.get("nnue_sha256", "") == sha,
            "model_pt_path": str(model_pt.relative_to(ROOT)) if model_pt.exists() else "",
            "model_pt_sha256": pt_sha,
            "model_pt_card_sha_match": card.get("model_pt_sha256", "") == pt_sha,
            "checkpoint_last_path": str(ckpt_last.relative_to(ROOT)) if ckpt_last.exists() else "",
            "checkpoint_last_sha256": ckpt_sha,
            "loadable": loadable,
            "engine_loads": loadable,
            "engine_eval_cp": engine_cp,
            "python_eval_cp": py_cp,
            "identity_verified": identity_ok,
            "engine_binary": str(ENGINE.relative_to(ROOT)),
            "engine_binary_sha256": ENGINE_SHA256,
            "prev_maia2_rank": prev_row["rank"] if prev_row else "",
            "prev_maia2_games": prev_row["games"] if prev_row else "",
            "prev_maia2_score_pct": prev_row["score_pct"] if prev_row else "",
            "prev_maia2_elo": prev_row["elo_estimate"] if prev_row else "",
        }
        models.append(row)
        verification_rows.append({
            "model_id": name,
            "nnue_path": row["checkpoint_path"],
            "nnue_sha256": sha,
            "verify_fen": VERIFY_FEN,
            "engine_probe": probe,
            "python_arch": py_arch,
            "python_eval_cp": py_cp,
            "identity_verified": identity_ok,
        })
    scan["loading_verification"] = verification_rows
    return models, scan


def build_pairings(model_ids: list[str]) -> list[dict]:
    pairings = []
    n = 0
    for i in range(len(model_ids)):
        for j in range(i + 1, len(model_ids)):
            n += 1
            a, b = model_ids[i], model_ids[j]
            pid = f"p{n:02d}"
            pairings.append({
                "pairing_id": pid,
                "pairing_dir": f"{pid}__{a}__vs__{b}",
                "model_a": a,
                "model_b": b,
            })
    return pairings


def assign_openings_to_pairings(pairings: list[dict], base_openings: int) -> dict[str, list[int]]:
    per_pairing: dict[str, list[int]] = {p["pairing_id"]: [] for p in pairings}
    for idx in range(base_openings):
        per_pairing[pairings[idx % len(pairings)]["pairing_id"]].append(idx)
    return per_pairing


def game_specs_for_pairing(pairing: dict, openings: list[dict], opening_indices: list[int]) -> list[dict]:
    specs = []
    for idx in opening_indices:
        op = openings[idx]
        for tag, white, black, white_is_a in (
            ("wA", pairing["model_a"], pairing["model_b"], True),
            ("wB", pairing["model_b"], pairing["model_a"], False),
        ):
            specs.append({
                "game_id": f"{pairing['pairing_id']}__o{idx:03d}__{tag}",
                "pairing_id": pairing["pairing_id"],
                "pairing_dir": pairing["pairing_dir"],
                "model_a": pairing["model_a"],
                "model_b": pairing["model_b"],
                "opening_idx": idx,
                "opening_name": op["name"],
                "opening_family": op["family"],
                "white": white,
                "black": black,
                "white_is_a": white_is_a,
                "color_tag": tag,
            })
    return specs


def select_model_order(models: list[dict]) -> list[str]:
    order_rank = {"CLEAN": 0, "EXPERIMENTAL": 1, "SUPERSEDED_PRE_FIX": 2, "INVALID": 3}
    included = [m for m in models if m["inclusion"] == "INCLUDED"]
    included.sort(key=lambda m: (order_rank.get(m["eligibility"], 9), m["model_id"]))
    return [m["model_id"] for m in included]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-models", default="clean_exp_hyb_h128_sf12,exp_hyb_h128_sf12")
    ap.add_argument("--total-games", type=int, default=None,
                    help="Plan exactly N base games across all pairings (opening indices are "
                         "distributed per pairing; adaptive extension is disabled).")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.output).resolve() if args.output else (SMOKE_OUT if args.smoke else DEFAULT_OUT)
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("inventory", "configs", "matches", "games", "pgn", "events",
                "statistics", "reports", "logs", "runtime", "control"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    engine_sha = sha256_file(ENGINE)
    if engine_sha != ENGINE_SHA256:
        raise SystemExit(f"engine sha mismatch: {engine_sha}")
    openings_sha = sha256_file(OPENINGS_SRC)
    if openings_sha != OPENINGS_SHA256:
        raise SystemExit(f"openings sha mismatch: {openings_sha}")
    openings = json.loads(OPENINGS_SRC.read_text())
    if not isinstance(openings, list) or not openings or not all(
            isinstance(o, dict) and isinstance(o.get("moves"), list) and o["moves"] for o in openings):
        raise SystemExit(f"malformed opening bank: {OPENINGS_SRC}")

    models, scan = inventory_models(verify=not args.no_verify)
    by_id = {m["model_id"]: m for m in models}
    ordered_ids = select_model_order(models)

    if args.smoke:
        wanted = [s.strip() for s in args.smoke_models.split(",") if s.strip()]
        for w in wanted:
            if w not in by_id or by_id[w]["inclusion"] != "INCLUDED":
                raise SystemExit(f"smoke model unavailable: {w}")
        registered = wanted
        base_openings = 2
        extension_openings = 0
        workers = min(4, base_openings * 2)
        extension_enabled = False
        mode = "smoke"
    elif args.total_games is not None:
        registered = ordered_ids
        n = len(registered)
        planned_pairings = n * (n - 1) // 2
        if args.total_games < planned_pairings * 2 or args.total_games % 2:
            raise SystemExit(
                f"--total-games must be an even number >= {planned_pairings * 2} "
                f"(2 color-reversed games per pairing), got {args.total_games}"
            )
        base_openings = args.total_games // 2
        extension_openings = 0
        workers = 8
        extension_enabled = False
        mode = "quick"
    else:
        registered = ordered_ids
        base_openings = 50
        extension_openings = 50
        workers = 8
        extension_enabled = True
        mode = "full"

    pairings = build_pairings(registered)
    n = len(registered)
    expected_pairings = n * (n - 1) // 2
    by_pairing = (assign_openings_to_pairings(pairings, base_openings)
                  if mode == "quick" else None)
    if by_pairing is not None:
        base_games_expected = sum(len(v) for v in by_pairing.values()) * 2
        games_per_pairing = sorted({len(v) * 2 for v in by_pairing.values()})
        base_games_label = (
            f"variable {games_per_pairing[0]}-{games_per_pairing[-1]} per pairing "
            f"({base_games_expected} total)"
        )
    else:
        base_games_expected = expected_pairings * base_openings * 2
        base_games_label = base_openings * 2

    # Inventory outputs
    inv_csv = out / "inventory/MODEL_INVENTORY.csv"
    fields = list(models[0].keys())
    with open(inv_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in models:
            w.writerow(row)
    (out / "inventory/discovery_scan.json").write_text(json.dumps(scan, indent=1) + "\n")

    # Freeze openings file (copy) and hash
    shutil.copyfile(OPENINGS_SRC, out / "configs/openings_100.json")
    (out / "configs/openings_sha256.txt").write_text(
        f"{openings_sha}  openings_100.json\n"
        f"source {str(OPENINGS_SRC.relative_to(ROOT))}\n"
    )

    config = {
        "schema_version": 1,
        "mode": mode,
        "created_utc": now,
        "data_dir": str(out.relative_to(ROOT)),
        "engine": {
            "binary": str(ENGINE.relative_to(ROOT)),
            "binary_sha256": engine_sha,
            "uci_options": {"Hash": 64, "Threads": 1},
            "identity_verification": {
                "fen": VERIFY_FEN,
                "tolerance_cp": 1,
                "per_game": True,
            },
        },
        "time_control": {
            "label": "10+0",
            "initial_ms": 600000,
            "increment_ms": 0,
            "soft_fraction": 0.0015,
            "soft_min_ms": 100,
            "hard_forfeit": True,
            "max_plies": 400,
        },
        "openings": {
            "file": "configs/openings_100.json",
            "sha256": openings_sha,
            "base_opening_indices": list(range(base_openings)),
            "extension_opening_indices": list(range(base_openings, base_openings + extension_openings)),
            **({"base_opening_indices_by_pairing": by_pairing} if by_pairing is not None else {}),
            "base_games_per_pairing": base_games_label,
            "extended_games_per_pairing": (base_games_label if by_pairing is not None
                                           else (base_openings + extension_openings) * 2),
        },
        "tournament": {
            "protocol": "round_robin_all_vs_all",
            "registered_models": n,
            "pairings_expected": expected_pairings,
            "base_games_expected": base_games_expected,
            "max_games_expected": base_games_expected,
            "workers": workers,
            "settings_identical_all_candidates": True,
        },
        "adaptive_extension": {
            "enabled": extension_enabled,
            "trigger_ci_includes_zero": True,
            "trigger_abs_elo_below": 35.0,
            "trigger_elo_ci_width_above": 100.0,
            "bootstrap_resamples": 10000,
            "bootstrap_seed": 20261221,
            "alpha": 0.05,
        },
        "statistics": {
            "confidence": 0.95,
            "alpha": 0.05,
            "bootstrap_resamples_pairwise": 10000,
            "bootstrap_resamples_bradley_terry": 2000,
            "bootstrap_resamples_live": 100,
            "bootstrap_seed": 20261221,
            "multiple_comparison": "holm_bonferroni",
            "elo_scale": 400.0,
            "paired_unit": "opening (two color-reversed games)",
        },
        "models": [
            {
                "model_id": m["model_id"],
                "nnue_path": m["checkpoint_path"],
                "sha256": m["sha256"],
                "eligibility": m["eligibility"],
                "arch": m["arch"],
                "in_size": m["in_size"],
                "hidden": m["hidden"],
                "hidden2": m["hidden2"],
                "parameter_count": m["parameter_count"],
                "expected_eval_cp": m["engine_eval_cp"],
            }
            for m in models if m["model_id"] in registered
        ],
        "pairings": pairings,
    }
    cfg_path = out / "configs/tournament_config.yaml"
    cfg_path.write_text(yaml.safe_dump(config, sort_keys=False, default_flow_style=False))
    cfg_sha = sha256_file(cfg_path)
    (out / "configs/tournament_config.sha256").write_text(f"{cfg_sha}  tournament_config.yaml\n")

    manifest = {
        "manifest_version": 1,
        "generated_utc": now,
        "mode": mode,
        "data_dir": str(out.relative_to(ROOT)),
        "config_path": str(cfg_path.relative_to(ROOT)),
        "config_sha256": cfg_sha,
        "engine": config["engine"],
        "openings": config["openings"],
        "time_control": config["time_control"],
        "registered_models": registered,
        "pairings_count": len(pairings),
        "all_discovered_models": models,
        "discovery_scan": {
            "nnue_files": scan["nnue_files"],
            "other_checkpoint_files": scan["other_checkpoint_files"],
            "experimental_config_checkpoints": scan["experimental_config_checkpoints"],
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": __import__("os").cpu_count(),
            "node": subprocess.run(["node", "--version"], text=True, capture_output=True).stdout.strip(),
        },
        "preservation_stable_model": {
            "path": "release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13",
            "sha256_expected": "bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4",
        },
    }
    (out / "inventory/MODEL_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")

    # Preservation baseline of historical artifacts (computed without touching them)
    baseline = {
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                   capture_output=True).stdout.strip(),
        "release": tree_digest(ROOT / "release"),
        "backup": tree_digest(ROOT / "backup"),
        "artifacts_phase14_existing": tree_digest(
            ROOT / "artifacts/phase14",
            exclude=[ROOT / "artifacts/phase14" / name for name in PHASE14_TOURNAMENT_DIRS],
        ),
        "artifacts_phase14_excluded": PHASE14_TOURNAMENT_DIRS,
        "stable_model_sha256": sha256_file(
            ROOT / "release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13"
        ),
        "maia2_benchmark_results_sha256": sha256_file(MAIA_DIR / "RESULTS.csv"),
    }
    (out / "preservation_baseline.json").write_text(json.dumps(baseline, indent=1) + "\n")

    print(f"output: {out}")
    print(f"mode: {mode}; discovered={len(models)}; registered={len(registered)}; "
          f"pairings={len(pairings)}; base_games={base_games_expected}")
    print("registered models:", ", ".join(registered))
    for m in models:
        print(f"  {m['model_id']:32s} {m['eligibility']:20s} {m['inclusion']:9s} "
              f"eval_cp={m['engine_eval_cp']} py={m['python_eval_cp']} sha={m['sha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
