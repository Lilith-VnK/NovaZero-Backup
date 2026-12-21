"""Stage-level protocol and fairness audit (run before the full benchmark and on demand)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "artifacts/phase14/maia2_rapid_2000"
STAGE_DEFAULTS = {"smoke": (2, 4), "screening": (10, 20), "full": (100, 200)}


def load_csv(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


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
        h.update(f"{rel}\t{size}\t{sha256_file(p)}\n".encode())
        n += 1
        total += size
    return {"sha256": h.hexdigest(), "files": n, "bytes": total}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="screening", choices=["smoke", "screening", "full"])
    args = ap.parse_args()
    config = yaml.safe_load((OUT / "CONFIG.yaml").read_text())
    config_sha = sha256_file(OUT / "CONFIG.yaml")
    inventory = load_csv(OUT / "MODEL_INVENTORY.csv")
    eligible = [r for r in inventory if r["evaluable"] in ("True", "true", "1", True)]
    n_open, games_per_model = STAGE_DEFAULTS[args.stage]
    rows = load_csv(OUT / "raw" / f"{args.stage}_results.csv")
    moves = load_csv(OUT / "logs" / f"per_move_clocks_{args.stage}.csv")
    failures = []
    expected = len(eligible) * games_per_model
    if len(rows) != expected:
        failures.append(f"row count {len(rows)} != expected {expected}")
    if len({r["game_id"] for r in rows}) != len(rows):
        failures.append("duplicate game_id")
    if any(r["config_sha256"] != config_sha for r in rows):
        failures.append("config hash mismatch in rows")
    if any(r["opening_sha256"] != config["protocol"]["openings_sha256"] for r in rows):
        failures.append("opening hash mismatch in rows")
    if any(r["maia_model_sha256"] != config["maia2"]["sha256"] for r in rows):
        failures.append("maia2 sha mismatch in rows")
    if any(int(r["maia_self_elo"]) != 2000 or int(r["maia_oppo_elo"]) != 2000 for r in rows):
        failures.append("maia2 elo inputs not 2000/2000")
    if any(int(r["initial_ms"]) != 600000 or int(r["increment_ms"]) != 0 for r in rows):
        failures.append("time control not 600000+0")
    if any(r["engine_identity_verified"] not in ("1", "True", "true") for r in rows):
        failures.append("engine identity check failed")
    by_model: dict[str, list[dict]] = {}
    for r in rows:
        by_model.setdefault(r["model_id"], []).append(r)
    if set(by_model) != {r["model_id"] for r in eligible}:
        failures.append("model coverage mismatch")
    for mid, rs in by_model.items():
        if len(rs) != games_per_model:
            failures.append(f"{mid}: {len(rs)} games != {games_per_model}")
        expected_shape = {(o, c) for o in range(n_open) for c in ("white", "black")}
        got = {(int(r["opening_idx"]), r["nova_color"]) for r in rs}
        if got != expected_shape:
            failures.append(f"{mid}: opening/color pairing mismatch")
        inv = next(x for x in eligible if x["model_id"] == mid)
        if any(r["model_sha256"] != inv["sha256"] for r in rs):
            failures.append(f"{mid}: row model sha mismatch")
        if any(r["nnue_path"] != inv["nnue_path"] for r in rs):
            failures.append(f"{mid}: row model path mismatch")
    terms: dict[str, int] = {}
    for r in rows:
        terms[r["termination"]] = terms.get(r["termination"], 0) + 1
    for bad in ("harness_error", "maia_error"):
        if terms.get(bad, 0):
            failures.append(f"{bad} terminations: {terms[bad]}")
    import io

    import chess
    import chess.pgn

    pgn_games = 0
    pgn_errors = []
    for p in sorted((OUT / "pgn").glob(f"{args.stage}_*.pgn")):
        f = io.StringIO(p.read_text(errors="replace"))
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            if not g.headers:
                continue
            pgn_games += 1
            b = chess.Board()
            legal = True
            for mv in g.mainline_moves():
                if mv not in b.legal_moves:
                    legal = False
                    break
                b.push(mv)
            if not legal:
                pgn_errors.append(f"{p.name} {g.headers.get('Round', '?')}: illegal move")
                continue
            term = g.headers.get("Termination", "")
            if "forfeit" not in term and "illegal" not in term and "crash" not in term:
                if term != "max_plies_adjudicated_draw" and g.headers.get("Result") != b.result(claim_draw=False):
                    pgn_errors.append(f"{p.name} {g.headers.get('Round', '?')}: result mismatch")
    if pgn_games != len(rows):
        failures.append(f"PGN games {pgn_games} != rows {len(rows)}")
    if pgn_errors:
        failures.append(f"PGN replay errors: {len(pgn_errors)}")
    clock_errors = 0
    for r in moves:
        try:
            wb, bb = int(r["wtime_before_ms"]), int(r["btime_before_ms"])
            wa, ba = int(r["wtime_after_ms"]), int(r["btime_after_ms"])
            el = int(r["elapsed_ms"])
        except Exception:
            clock_errors += 1
            continue
        if r["color_to_move"] == "white":
            if wb - el != wa or bb != ba:
                clock_errors += 1
        else:
            if bb - el != ba or wb != wa:
                clock_errors += 1
        if min(wb, bb, wa, ba) < 0:
            clock_errors += 1
    if clock_errors:
        failures.append(f"per-move clock continuity errors: {clock_errors}")
    # History preservation
    baseline = json.loads((OUT / "preservation_baseline.json").read_text())
    current = {
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True).stdout.strip(),
        "artifacts_phase14_existing": tree_digest(ROOT / "artifacts/phase14", exclude=[OUT]),
        "release": tree_digest(ROOT / "release"),
        "backup": tree_digest(ROOT / "backup"),
        "experimental_phase14": tree_digest(ROOT / "experimental/phase14"),
    }
    preservation_match = {k: (baseline[k] == current[k]) for k in current}
    for k, ok in preservation_match.items():
        if not ok:
            failures.append(f"preservation mismatch: {k}")
    result = {
        "stage": args.stage,
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "passed": len(failures) == 0,
        "failures": failures,
        "games": len(rows),
        "expected_games": expected,
        "models": sorted(by_model),
        "terminations": terms,
        "time_forfeits": sum(1 for r in rows if r["time_forfeit_side"]),
        "illegal_moves": sum(1 for r in rows if r["illegal_move_side"]),
        "crashes": sum(int(r["crash"]) for r in rows if r["crash"] not in ("", None)),
        "pgn_replay_games": pgn_games,
        "pgn_replay_errors": len(pgn_errors),
        "per_move_rows": len(moves),
        "per_move_clock_errors": clock_errors,
        "engine_identity_verified": sum(1 for r in rows if r["engine_identity_verified"] in ("1", "True", "true")),
        "config_sha256": config_sha,
        "opening_sha256": config["protocol"]["openings_sha256"],
        "maia2_sha256": config["maia2"]["sha256"],
        "preservation_match": preservation_match,
    }
    (OUT / "analysis").mkdir(exist_ok=True)
    (OUT / "analysis" / f"protocol_audit_{args.stage}.json").write_text(json.dumps(result, indent=1) + "\n")
    if args.stage in ("smoke", "screening"):
        lines = [
            "# Protocol Audit Before Full Benchmark",
            "",
            f"Stage audited: **{args.stage}** ({len(rows)} games across {len(by_model)} models)",
            f"Checked: {result['checked_utc']}",
            f"Result: **{'PASS' if result['passed'] else 'FAIL'}**",
            "",
            f"- Expected games: {expected}; completed: {len(rows)}; unique game IDs: {len({r['game_id'] for r in rows})}.",
            f"- Engine identity verified: {result['engine_identity_verified']}/{len(rows)} games.",
            f"- Maia-2 SHA256 and Elo inputs 2000/2000 verified in every row; time control 600000+0 verified in every row.",
            f"- Opening/color pairing complete for every model ({n_open} openings x 2 colors per model; identical openings across models).",
            f"- Terminations: {json.dumps(terms, sort_keys=True)}; time forfeits={result['time_forfeits']}, illegal moves={result['illegal_moves']}, crashes={result['crashes']}.",
            f"- Per-move clock logs: {len(moves)} rows, continuity errors={clock_errors}.",
            f"- Preservation (git HEAD, existing artifacts/phase14, release/, backup/, experimental/phase14): {json.dumps(preservation_match)}.",
            "",
            "## Failures",
            "",
        ]
        lines += [f"- {x}" for x in failures] if failures else ["- None; cleared to proceed to Stage C full benchmark."]
        (OUT / "analysis" / "PROTOCOL_AUDIT_PRE_FULL.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(result, indent=1))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
