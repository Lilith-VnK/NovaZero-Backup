"""Verify Phase 13 completion artifacts: hashes, datasets, PGNs, Maia, engine."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from pathlib import Path

import chess
import chess.pgn
import numpy as np

REPO = Path(__file__).resolve().parents[3]
COMP = REPO / "artifacts/phase13/completion"
ENGINE = REPO / "experimental/phase13/engine/nz13"
MODELS = REPO / "artifacts/phase13/models"
DATASETS = REPO / "artifacts/phase13/datasets"
EXPECTED_SF = "0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19"
HISTORICAL_BINARIES = {"81bd03d61a7316c8518e2c86be3b91097898d1cf38df3803a0a1fb17adb37962",
                       "b192fede440998dabce8a3686914a3500a7696223b3ff826b16902aeb3a30182"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_baseline() -> dict:
    manifest = json.load(open(REPO / "artifacts/phase13/preservation/baseline_hashes.json"))
    mismatch, missing = [], []
    for rel, meta in manifest.items():
        p = REPO / rel
        if not p.exists():
            missing.append(rel)
        elif sha256(p) != meta["sha256"]:
            mismatch.append(rel)
    return {"files": len(manifest), "mismatch": mismatch, "missing": missing,
            "ok": not mismatch and not missing}


def verify_models_and_datasets() -> dict:
    out = {"models": {}, "datasets": {}}
    expected = {
        "exp_hyb_h128": "bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4",
        "exp_kb1_h256_e12": "d13d6f439c9f",
        "exp_hyb_h128_ew3": "042bb6ef6e65",
    }
    for name in expected:
        d = MODELS / name
        export = d / "nnue_hkp.nz13"
        card = json.load(open(d / "model_card.json"))
        h = sha256(export)
        ok = h.startswith(expected[name]) and card.get("export_sha256") == h
        out["models"][name] = {
            "export_sha256": h,
            "checkpoint_pt_sha256": sha256(d / "model.pt"),
            "best_epoch": card.get("best_epoch"),
            "best_val_mae_cp": card.get("best_val", {}).get("mae_cp"),
            "card_hash_matches": card.get("export_sha256") == h,
            "ok": ok,
        }
    policy = COMP / "policy/policy_net.npz"
    out["models"]["policy_net"] = {"sha256": sha256(policy), "bytes": policy.stat().st_size,
                                   "ok": policy.exists()}
    expanded = DATASETS / "expanded_sf10/train.npz"
    man = json.load(open(DATASETS / "expanded_sf10/manifest.json"))
    exp_hash = sha256(expanded)
    out["datasets"]["expanded_sf10"] = {
        "sha256": exp_hash, "rows": man["rows"], "unique_fens": man["unique_fens"],
        "manifest_hash_matches": man["output_sha256"] == exp_hash,
        "leakage_vs_eval_sets": man["leakage_vs_eval_sets"],
        "ok": man["output_sha256"] == exp_hash and man["rows"] == 734709,
    }
    clean = DATASETS / "test_b4_clean.npz"
    audit = json.load(open(REPO / "artifacts/phase13/audit.json"))
    clean_hash = sha256(clean)
    z_clean = np.load(clean, allow_pickle=True)
    z_train = np.load(expanded, allow_pickle=True)
    clean_fens = set(z_clean["fens"].tolist())
    train_fens = set(z_train["fens"].tolist())
    overlap = len(clean_fens & train_fens)
    out["datasets"]["test_b4_clean"] = {
        "sha256": clean_hash, "rows": len(z_clean["fens"]),
        "audit_hash_matches": audit["clean_test_b4"]["sha256_clean"] == clean_hash,
        "rows_removed_train_overlap": audit["clean_test_b4"]["rows_removed_train_overlap"],
        "overlap_with_expanded_train": overlap,
        "ok": (audit["clean_test_b4"]["sha256_clean"] == clean_hash
               and len(z_clean["fens"]) == 8510 and overlap == 0),
    }
    return out


def check_pgn(path: Path, records: list[dict], strict_moves: bool) -> dict:
    games = []
    with open(path) as fh:
        while True:
            g = chess.pgn.read_game(fh)
            if g is None:
                break
            games.append(g)
    errors = []
    if len(games) != len(records):
        errors.append(f"pgn games {len(games)} != records {len(records)}")
    for i, (g, rec) in enumerate(zip(games, records)):
        if g.headers.get("Result") != rec["result"]:
            errors.append(f"game {i} pgn result {g.headers.get('Result')} != {rec['result']}")
            continue
        if g.headers.get("FEN"):
            b = chess.Board(g.headers["FEN"])
        else:
            b = chess.Board()
        moves = []
        try:
            for mv in g.mainline_moves():
                moves.append(mv.uci())
                b.push(mv)
        except Exception as exc:
            errors.append(f"game {i} illegal pgn move: {exc}")
            continue
        expected = (rec.get("opening") or "").split() + rec["moves"]
        if strict_moves and moves != expected:
            errors.append(f"game {i} pgn moves != opening + record moves")
        if rec.get("candidate_forfeit") or rec.get("opponent_forfeit"):
            errors.append(f"game {i} forfeit")
        if rec.get("candidate_illegal_moves") or rec.get("opponent_illegal_moves"):
            errors.append(f"game {i} illegal move count")
        if rec.get("overruns_candidate") or rec.get("overruns_opponent"):
            errors.append(f"game {i} overrun")
    return {"pgn_games": len(games), "records": len(records), "errors": errors[:10],
            "ok": not errors}


def verify_match(path: Path, strict_moves: bool = True) -> dict:
    d = json.load(open(path))
    recs = d["records"]
    pgn = path.with_suffix(".pgn")
    pgn_check = check_pgn(pgn, recs, strict_moves)
    w = sum(1 for r in recs if r["score"] == 1.0)
    dr = sum(1 for r in recs if r["score"] == 0.5)
    l = sum(1 for r in recs if r["score"] == 0.0)
    counts_ok = (len(recs) == d["games"] and (w, dr, l) == (d["wins"], d["draws"], d["losses"])
                 and abs(d["score"] - (w + 0.5 * dr) / max(len(recs), 1)) < 1e-4)
    clean = (d["forfeit_rate"] == 0 and d["candidate_forfeits"] == 0
             and d["opponent_forfeits"] == 0 and d["candidate_illegal_moves"] == 0
             and d["opponent_illegal_moves"] == 0 and d["overruns"] == 0)
    bins = {d.get("candidate_binary_sha256", ""), d.get("opponent_binary_sha256", "")}
    known = all((b in HISTORICAL_BINARIES) or b == EXPECTED_SF or b == "" for b in bins)
    return {
        "json": str(path.relative_to(REPO)),
        "candidate": d.get("candidate"), "opponent": d.get("opponent"),
        "time_control": d.get("time_control"),
        "games": d["games"], "wins": d["wins"], "draws": d["draws"], "losses": d["losses"],
        "score": round(d["score"], 4),
        "elo": (round(d["elo"], 1)
                if isinstance(d.get("elo"), (int, float)) and abs(d["elo"]) != float("inf")
                else "unbounded_below"),
        "elo_ci95": [d.get("elo_ci95_low"), d.get("elo_ci95_high")],
        "binary_sha256": sorted(b for b in bins if b),
        "counts_ok": counts_ok, "clean": clean, "known_binary": known,
        "pgn": pgn_check,
        "ok": counts_ok and clean and known and pgn_check["ok"],
    }


def verify_maia() -> dict:
    res = REPO / "benchmarks/maia/results"
    csv_path = res / "MAIA_MATCH_RESULTS.csv"
    rows = list(csv.DictReader(open(csv_path)))
    levels = {}
    errors = []
    for lvl in ("1100", "1300", "1500"):
        rs = [r for r in rows if r["maia_level"] == lvl]
        w = sum(1 for r in rs if float(r["score_nova"]) == 1.0)
        dr = sum(1 for r in rs if float(r["score_nova"]) == 0.5)
        lo = sum(1 for r in rs if float(r["score_nova"]) == 0.0)
        forb = sum(1 for r in rs if r["nova_forfeit"] in ("True", "true", "1")
                   or r["maia_forfeit"] in ("True", "true", "1"))
        ill = sum(int(r["nova_illegal_moves"]) + int(r["maia_illegal_moves"]) for r in rs)
        sp = res / f"summary_phase13_candidate_maia{lvl}.json"
        s = json.load(open(sp)) if sp.exists() else {}
        wr = [r for r in rs if r["nova_color"] == "white"]
        br = [r for r in rs if r["nova_color"] == "black"]
        white_pct = 100 * sum(float(r["score_nova"]) for r in wr) / len(wr) if wr else None
        black_pct = 100 * sum(float(r["score_nova"]) for r in br) / len(br) if br else None
        summary_ok = (s.get("games") == len(rs) and s.get("wins") == w
                      and s.get("draws") == dr and s.get("losses") == lo
                      and s.get("nova_forfeits") == 0 and s.get("maia_forfeits") == 0
                      and s.get("nova_illegal_moves_total") == 0
                      and s.get("maia_illegal_moves_total") == 0
                      and abs((s.get("white_score_pct") or 0) - (white_pct or 0)) < 0.02
                      and abs((s.get("black_score_pct") or 0) - (black_pct or 0)) < 0.02)
        levels[lvl] = {
            "games": len(rs), "wins": w, "draws": dr, "losses": lo,
            "score_pct": round(100 * (w + 0.5 * dr) / max(len(rs), 1), 2),
            "white_score_pct": s.get("white_score_pct"),
            "black_score_pct": s.get("black_score_pct"),
            "forfeits": forb, "illegal_moves": ill, "summary_ok": summary_ok,
            "ok": len(rs) == 100 and forb == 0 and ill == 0 and summary_ok,
        }
        if not levels[lvl]["ok"]:
            errors.append(f"level {lvl} failed")
    pgn = res / "MAIA_MATCHES.pgn"
    games = []
    with open(pgn) as fh:
        while True:
            g = chess.pgn.read_game(fh)
            if g is None:
                break
            games.append(g)
    pgn_errors = 0
    for g in games:
        b = chess.Board(g.headers.get("FEN")) if g.headers.get("FEN") else chess.Board()
        try:
            for mv in g.mainline_moves():
                b.push(mv)
        except Exception:
            pgn_errors += 1
    meta = json.load(open(res / "MAIA_EXECUTION_METADATA.json"))
    ck = meta["nova_checkpoint_sha256"].get("artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13")
    binary = meta["nova_binary_sha256"].get("experimental/phase13/engine/nz13")
    weights_ok = all(sha256(REPO / "benchmarks/maia/weights" / k) == v
                     for k, v in meta["weights_sha256"].items())
    return {
        "levels": levels,
        "pgn_games": len(games), "pgn_errors": pgn_errors,
        "metadata_checkpoint_matches": ck == sha256(MODELS / "exp_hyb_h128/nnue_hkp.nz13"),
        "metadata_binary_matches": binary == sha256(ENGINE),
        "weights_match": weights_ok,
        "errors": errors,
        "ok": all(v["ok"] for v in levels.values()) and len(games) == len(rows)
              and pgn_errors == 0 and ck == sha256(MODELS / "exp_hyb_h128/nnue_hkp.nz13")
              and binary == sha256(ENGINE) and weights_ok,
    }


def verify_engine() -> dict:
    h = sha256(ENGINE)
    r = subprocess.run([str(ENGINE)], input="uci\nisready\nquit\n",
                       capture_output=True, text=True, timeout=20)
    ident = [ln for ln in r.stdout.splitlines() if ln.startswith("id name")]
    return {"sha256": h, "id_line": ident[0] if ident else None,
            "reproducible_with_portable0": h in HISTORICAL_BINARIES,
            "ok": bool(ident) and ident[0] == "id name NovaZero13-Experimental"}


def main() -> int:
    report = {
        "protocol": "phase13_completion_verification_v1",
        "baseline_preservation": verify_baseline(),
        "models_datasets": verify_models_and_datasets(),
        "engine": verify_engine(),
        "matches": [], "anchors": [], "maia": verify_maia(),
    }
    for p in sorted((COMP / "benchmarks").glob("*.json")):
        report["matches"].append(verify_match(p))
    for p in sorted((COMP / "anchors").glob("*.json")):
        report["anchors"].append(verify_match(p))
    checks = [report["baseline_preservation"]["ok"],
              all(v["ok"] for v in report["models_datasets"]["models"].values()),
              all(v["ok"] for v in report["models_datasets"]["datasets"].values()),
              report["engine"]["ok"], report["maia"]["ok"]]
    checks += [m["ok"] for m in report["matches"]]
    checks += [a["ok"] for a in report["anchors"]]
    report["all_ok"] = all(checks)
    out = COMP / "verification.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"all_ok": report["all_ok"],
                      "baseline": report["baseline_preservation"]["files"],
                      "matches": len(report["matches"]),
                      "anchors": len(report["anchors"]),
                      "maia_games": report["maia"]["pgn_games"]}, indent=1))
    if not report["all_ok"]:
        for key in ("baseline_preservation", "maia", "engine"):
            if not report[key]["ok"]:
                print("FAILED", key, json.dumps(report[key])[:500])
        for m in report["matches"] + report["anchors"]:
            if not m["ok"]:
                print("FAILED match", json.dumps(m)[:500])
        for k, v in report["models_datasets"]["models"].items():
            if not v["ok"]:
                print("FAILED model", k, v)
        for k, v in report["models_datasets"]["datasets"].items():
            if not v["ok"]:
                print("FAILED dataset", k, v)
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
