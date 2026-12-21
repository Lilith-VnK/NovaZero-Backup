"""Prepare the Phase 14 vs Maia-2 Rapid 2000 benchmark.

Builds the complete model inventory, verifies the Maia-2 rapid checkpoint and
every NNUE checkpoint through the Phase 14 engine (cross-checked against the
Python reference evaluator), records preservation baseline hashes, and writes
CONFIG.yaml, MODEL_INVENTORY.csv, MODEL_SHA256.txt, MAIA2_SHA256.txt,
openings/openings_100.json and engine_loading_verification.jsonl.
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import chess  # noqa: E402
import numpy as np  # noqa: E402

from experimental.phase14.tools.eval_models import (  # noqa: E402
    arch_for_in,
    load_npz_model,
    predict_numpy,
)
from experimental.phase14.tools.train14 import extract_features  # noqa: E402
from openings_100 import OPENINGS_100  # noqa: E402

OUT = ROOT / "artifacts/phase14/maia2_rapid_2000"
ENGINE = ROOT / "experimental/phase14/engine/nz14"
MAIA_MODEL = OUT / "models/rapid_model.pt"
MAIA_SHA256 = "65aae8465eed5e65df66a24ea7370715579f9e5435098d06fe18bdb1e267e997"
VERIFY_FEN = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
SOFT_FRACTION = 0.0015
SOFT_MIN_MS = 100
INITIAL_MS = 600000
INCREMENT_MS = 0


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
    files = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rp = p.resolve()
        if any(rp == e or e in rp.parents for e in exclude):
            continue
        files.append(p)
    for p in files:
        rel = str(p.relative_to(ROOT))
        size = p.stat().st_size
        digest = sha256_file(p)
        h.update(f"{rel}\t{size}\t{digest}\n".encode())
        n += 1
        total += size
    return {"sha256": h.hexdigest(), "files": n, "bytes": total}


def engine_eval(eval_file: Path, fen: str) -> dict:
    cmds = (
        "uci\n"
        f"setoption name EvalFile value {eval_file.resolve()}\n"
        "isready\n"
        f"position fen {fen}\n"
        "eval\n"
        "quit\n"
    )
    proc = subprocess.run(
        [str(ENGINE)], input=cmds, text=True, capture_output=True, timeout=30
    )
    out = proc.stdout.splitlines()
    cp = None
    for line in out:
        if line.startswith("NNUE eval "):
            cp = int(line.split()[2])
    return {
        "returncode": proc.returncode,
        "uci_output": out,
        "stderr": proc.stderr.splitlines(),
        "eval_cp": cp,
    }


def python_eval(model_path: Path, fen: str) -> tuple[str, float]:
    m = load_npz_model(model_path)
    arch = arch_for_in(m["in_size"])
    x = extract_features([fen], arch)
    y = predict_numpy(m, x)
    return arch, float(y[0])


def classify(rel_dir: str, name: str, train_sha: str, train_rows: int, train_source: str = "") -> tuple[str, str]:
    if name.startswith("smoke_"):
        return "smoke_test", "smoke-test training run (8000-row subset); not a production candidate"
    if rel_dir.startswith("models_clean/"):
        return "clean_candidate", "clean relabeled SF12/WDL dataset; valid clean Phase 14 candidate"
    if train_sha.startswith("fbd4efc2"):
        return "superseded_pre_fix", "pre-fix relabeled training dataset (corrupted v1 merge; superseded by models_clean)"
    if "expanded_sf10" in train_source or "expanded_sf10" in rel_dir:
        return "superseded_pre_fix", "superseded: Phase 13 expanded_sf10 dataset (pre-SF12)"
    if rel_dir.startswith("models/"):
        return "superseded_pre_fix", (
            "superseded: pre-relabel artifact in artifacts/phase14/models/ "
            "(old validation split; clean conclusions must use models_clean/)"
        )
    return "superseded_pre_fix", "superseded/pre-fix artifact in artifacts/phase14/models"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ["openings", "logs", "pgn", "raw", "smoke", "screening", "full"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    # Preservation baseline (existing artifacts outside the new benchmark dir,
    # official release, and backup metadata).
    baseline = {
        "git_head": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True
        ).stdout.strip(),
        "git_branch_status": subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True, capture_output=True
        ).stdout.splitlines(),
        "artifacts_phase14_existing": tree_digest(
            ROOT / "artifacts/phase14", exclude=[OUT]
        ),
        "release": tree_digest(ROOT / "release"),
        "backup": tree_digest(ROOT / "backup"),
        "experimental_phase14": tree_digest(ROOT / "experimental/phase14"),
    }
    (OUT / "preservation_baseline.json").write_text(json.dumps(baseline, indent=1) + "\n")

    # Maia-2 verification
    maia_actual = sha256_file(MAIA_MODEL)
    if maia_actual != MAIA_SHA256:
        raise SystemExit(f"Maia-2 rapid_model.pt hash mismatch: {maia_actual}")
    (OUT / "MAIA2_SHA256.txt").write_text(
        f"{maia_actual}  models/rapid_model.pt\n"
        f"size_bytes  {MAIA_MODEL.stat().st_size}\n"
        f"source      https://huggingface.co/shermansiu/maia2-rapid/resolve/main/original/model.pt "
        f"(mirrors official CSSLab/maia2 asset rapid_model.pt; validated by maia2 0.11.0)\n"
    )

    # Openings
    openings_out = []
    for op in OPENINGS_100:
        b = chess.Board()
        for m in op["moves"]:
            mv = chess.Move.from_uci(m)
            if mv not in b.legal_moves:
                raise SystemExit(f"illegal opening move {op['index']} {op['name']} {m}")
            b.push(mv)
        openings_out.append(op)
    op_path = OUT / "openings/openings_100.json"
    op_path.write_text(json.dumps(openings_out, indent=1) + "\n")
    # PGN record of opening lines
    opening_pgn_lines = []
    for op in openings_out:
        b = chess.Board()
        for m in op["moves"]:
            b.push(chess.Move.from_uci(m))
        opening_pgn_lines.append(
            f'[Event "Opening {op["index"]}"]\n[OpeningName "{op["name"]}"]\n'
            f'[OpeningFamily "{op["family"]}"]\n[SetUp "1"]\n[FEN "startpos"]\n\n'
        )
    (OUT / "openings/openings_100.txt").write_text(
        "\n".join(
            f'{op["index"]:03d}\t{op["family"]}\t{op["name"]}\t{" ".join(op["moves"])}'
            for op in openings_out
        )
        + "\n"
    )

    # Inventory of all Phase 14 NNUE checkpoints, including any stray files
    model_dirs = []
    for sub in ["models_clean", "models"]:
        for d in sorted((ROOT / "artifacts/phase14" / sub).iterdir()):
            if d.is_dir():
                model_dirs.append(d)
    all_nnue = {
        p.resolve()
        for p in (ROOT / "artifacts/phase14").rglob("nnue.nz14")
        if OUT.resolve() not in p.resolve().parents
    }
    found = {(d / "nnue.nz14").resolve() for d in model_dirs if (d / "nnue.nz14").exists()}
    stray = sorted(str(p.relative_to(ROOT)) for p in all_nnue - found)
    if stray:
        raise SystemExit(f"unaccounted nnue checkpoints: {stray}")

    rows = []
    verification = []
    seen_hash: dict[str, str] = {}
    for d in model_dirs:
        rel_dir = str(d.relative_to(ROOT / "artifacts/phase14"))
        card_path = d / "model_card.json"
        card = json.loads(card_path.read_text()) if card_path.exists() else {}
        name = card.get("name") or d.name
        nnue = d / "nnue.nz14"
        sha = sha256_file(nnue)
        size = nnue.stat().st_size
        model_pt = d / "model.pt"
        ckpt = d / "checkpoint_last.pt"
        pt_sha = sha256_file(model_pt) if model_pt.exists() else ""
        ck_sha = sha256_file(ckpt) if ckpt.exists() else ""
        train_source = card.get("train_source", "")
        train_sha = card.get("train_source_sha256", "")
        train_rows = card.get("train_rows", 0)
        provenance_class, provenance_note = classify(rel_dir, name, train_sha, train_rows, train_source)
        if sha in seen_hash:
            provenance_note += f"; duplicate weight hash of {seen_hash[sha]}"
        seen_hash.setdefault(sha, rel_dir)

        ev = engine_eval(nnue, VERIFY_FEN)
        try:
            py_arch, py_cp = python_eval(nnue, VERIFY_FEN)
            py_err = ""
        except Exception as exc:  # pragma: no cover
            py_arch, py_cp, py_err = "", None, repr(exc)
        engine_cp = ev["eval_cp"]
        identity_ok = (
            ev["returncode"] == 0
            and engine_cp is not None
            and py_cp is not None
            and abs(engine_cp - round(py_cp)) <= 1
        )
        verification.append({
            "model_id": name,
            "directory": rel_dir,
            "nnue_path": str(nnue.relative_to(ROOT)),
            "nnue_sha256": sha,
            "engine_returncode": ev["returncode"],
            "engine_uci_output": ev["uci_output"],
            "engine_eval_cp": engine_cp,
            "python_eval_cp": py_cp,
            "python_arch": py_arch,
            "identity_verified": identity_ok,
            "verify_fen": VERIFY_FEN,
        })
        rows.append({
            "model_id": name,
            "directory": rel_dir,
            "provenance_class": provenance_class,
            "provenance_notes": provenance_note,
            "nnue_path": str(nnue.relative_to(ROOT)),
            "sha256": sha,
            "size_bytes": size,
            "arch": card.get("arch") or py_arch,
            "in_size": card.get("in_size") or 0,
            "hidden": card.get("hidden") or 0,
            "hidden2": card.get("hidden2") or 0,
            "scale": card.get("scale", ""),
            "train_source": train_source,
            "train_source_sha256": train_sha,
            "train_rows": train_rows,
            "val_source": card.get("val_source", ""),
            "val_source_sha256": card.get("val_source_sha256", ""),
            "best_epoch": card.get("best_epoch", ""),
            "seed": card.get("seed", ""),
            "val_mae_cp": (card.get("best_val") or {}).get("mae_cp", ""),
            "model_card_nnue_sha256": card.get("nnue_sha256", ""),
            "model_card_nnue_sha_match": card.get("nnue_sha256", "") == sha,
            "model_pt_path": str(model_pt.relative_to(ROOT)) if model_pt.exists() else "",
            "model_pt_sha256": pt_sha,
            "model_pt_card_sha_match": card.get("model_pt_sha256", "") == pt_sha,
            "checkpoint_last_path": str(ckpt.relative_to(ROOT)) if ckpt.exists() else "",
            "checkpoint_last_sha256": ck_sha,
            "duplicate_of": "" if seen_hash[sha] == rel_dir else seen_hash[sha],
            "engine_loads": ev["returncode"] == 0 and engine_cp is not None,
            "engine_eval_cp": engine_cp,
            "python_eval_cp": py_cp,
            "identity_verified": identity_ok,
            "evaluable": identity_ok,
            "compatibility_limitations": (
                "" if identity_ok else f"engine/python eval mismatch or load failure: {py_err}"
            ),
        })

    inv_fields = list(rows[0].keys())
    with open(OUT / "MODEL_INVENTORY.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=inv_fields)
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "MODEL_SHA256.txt", "w") as f:
        for r in rows:
            f.write(f"{r['sha256']}  {r['nnue_path']}\n")
        for r in rows:
            if r["model_pt_path"]:
                f.write(f"{r['model_pt_sha256']}  {r['model_pt_path']}\n")
    with open(OUT / "logs/engine_loading_verification.jsonl", "w") as f:
        for v in verification:
            f.write(json.dumps(v) + "\n")

    # Config
    engine_sha = sha256_file(ENGINE)
    config = {
        "benchmark": "novazero_phase14_vs_maia2_rapid_2000",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hypothesis": (
            "Among distinct Phase 14 NNUE checkpoints, clean SF12/WDL candidates "
            "outscore superseded pre-fix checkpoints against Maia-2 Rapid conditioned at 2000 "
            "under a fixed 10+0 clock; the primary metric is NovaZero score percentage."
        ),
        "stopping_rule": "Fixed 200 games per model (100 White + 100 Black over 100 paired openings); no optional stopping or peeking.",
        "maia2": {
            "model": "Maia-2 Rapid",
            "asset": "models/rapid_model.pt",
            "sha256": MAIA_SHA256,
            "size_bytes": MAIA_MODEL.stat().st_size,
            "elo_self": 2000,
            "elo_oppo": 2000,
            "rating_bucket": ">=2000",
            "sampling_method": "deterministic argmax over official legal-move-masked policy distribution (temperature 0.0)",
            "temperature": 0.0,
            "legal_move_masking": "maia2.inference.inference_each (_masked_softmax over legal moves)",
            "search": "none (pure Maia-2 policy; no Stockfish/alpha-beta/other evaluator)",
            "seed": 0,
            "package_version": "0.11.0",
            "model_source": "https://huggingface.co/shermansiu/maia2-rapid (original/model.pt, hash verified against official CSSLab asset rapid_model.pt)",
        },
        "time_control": {
            "name": "10+0",
            "initial_ms": INITIAL_MS,
            "increment_ms": INCREMENT_MS,
            "white_clock_ms": INITIAL_MS,
            "black_clock_ms": INITIAL_MS,
            "uci_go_template": "go wtime {wtime} btime {btime} winc 0 binc 0",
            "nova_soft_budget_policy": (
                f"clock-proportional UCI stop at max({SOFT_MIN_MS} ms, remaining_ms*{SOFT_FRACTION}); "
                "hard forfeit when elapsed exceeds remaining clock; no fixed movetime/nodes"
            ),
            "soft_fraction": SOFT_FRACTION,
            "soft_min_ms": SOFT_MIN_MS,
            "time_forfeit_enforced": True,
        },
        "engine": {
            "binary": str(ENGINE.relative_to(ROOT)),
            "binary_sha256": engine_sha,
            "options": {"Hash": 64, "EvalFile": "per-model verified nnue.nz14"},
            "identity_verification": {
                "fen": VERIFY_FEN,
                "check": "engine NNUE eval must equal round(python reference eval) within 1 cp",
                "per_game": True,
            },
            "search_configuration_identical_all_candidates": True,
            "time_management_policy_identical_all_candidates": True,
        },
        "protocol": {
            "openings_file": "openings/openings_100.json",
            "openings_sha256": sha256_file(op_path),
            "openings_count": len(openings_out),
            "games_per_model": 200,
            "games_as_white": 100,
            "games_as_black": 100,
            "pairing": "for each opening index: one game NovaZero White vs Maia2 Black, one game NovaZero Black vs Maia2 White",
            "stages": {
                "smoke": {"openings": 2, "games_per_model": 4},
                "screening": {"openings": 10, "games_per_model": 20},
                "full": {"openings": 100, "games_per_model": 200},
            },
            "workers_default": 16,
            "max_plies": 400,
            "max_plies_rule": "draw adjudication only if no chess termination before 400 plies; recorded explicitly",
            "record_seed": 20261220,
        },
        "statistics": {
            "primary_metric": "paired score percentage vs Maia-2 (points / games)",
            "paired_unit": "opening index (two color-reversed games clustered per opening)",
            "elo_estimate": "-400*log10(1/score - 1)",
            "ci_method": "95% percentile bootstrap over opening clusters (10000 resamples, seed 20261220)",
            "significance": "two-sided paired cluster z-test vs score 0.5; color imbalance paired z-test",
            "bootstrap_seed": 20261220,
            "bootstrap_resamples": 10000,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": 16,
            "torch": str(__import__("torch").__version__),
            "python_chess": str(chess.__version__),
            "numpy": str(np.__version__),
        },
        "models": [
            {
                "model_id": r["model_id"],
                "nnue_path": r["nnue_path"],
                "sha256": r["sha256"],
                "provenance_class": r["provenance_class"],
                "evaluable": r["evaluable"],
            }
            for r in rows
        ],
    }
    (OUT / "CONFIG.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    # Summary print
    print("Maia-2 sha256 OK:", maia_actual)
    print("Openings:", len(openings_out), "sha:", config["protocol"]["openings_sha256"][:16])
    for r in rows:
        print(
            f"{r['provenance_class']:20s} {r['model_id']:32s} {r['arch']:7s} "
            f"{r['sha256'][:12]} load={r['engine_loads']} eval={r['engine_eval_cp']} "
            f"py={r['python_eval_cp']} identity={r['identity_verified']}"
        )
    print("Baseline phase14 tree:", baseline["artifacts_phase14_existing"])
    print("Baseline release:", baseline["release"])
    print("Baseline backup:", baseline["backup"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
