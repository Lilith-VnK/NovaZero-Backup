"""Reproducible Phase 14 evidence checks: frozen-benchmark probe and match validation.

Usage:
  python3 -m experimental.phase14.tools.verify_evidence
  python3 -m experimental.phase14.tools.verify_evidence --single-probe

Checks recorded:
  - probe_exact: UciCand.analyse(..., "nodes 6000") on the 32-row /tmp/frozen_small.json
    probe (derived deterministically from the first 32 rows of the frozen benchmark if
    the file is absent), with a 5 s per-row timeout.
  - probe_stress: 100 sequential repeats, 40 concurrent probe processes, and one probe
    under 48 CPU-burning processes.
  - match_validation: both 1,000-game confirmation matches against H128, replayed from
    the recorded JSON records and PGNs (paired openings, balanced colors, identical
    search limits, binary and EvalFile identity, legal replay, result/score tallies).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import chess
import chess.pgn

from experimental.phase14.tools import benchmarks14 as b14

ROOT = Path(__file__).resolve().parents[3]
ENGINE = "experimental/phase14/engine/nz14"
CAND_EVAL = "artifacts/phase14/models_clean/exp_hyb_h128_sf12/nnue.nz14"
OPP_EVAL = "artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13"
BENCH = ROOT / "artifacts/phase14/benchmarks/tactical_endgame_v1.json"
PROBE_FILE = Path("/tmp/frozen_small.json")
GO = "nodes 6000"
TIMEOUT_S = 5
MATCHES = {
    "nodes6000": {
        "json": "artifacts/phase14/matches/confirm_clean_e1_vs_h128_1000_nodes6000.json",
        "pgn": "artifacts/phase14/matches/pgn/confirm_clean_e1_vs_h128_1000_nodes6000.pgn",
        "transcripts": "artifacts/phase14/matches/transcripts/confirm_clean_e1_vs_h128_1000",
        "nodes": 6000,
    },
    "nodes12000": {
        "json": "artifacts/phase14/matches/confirm_clean_e1_vs_h128_1000_nodes12000.json",
        "pgn": "artifacts/phase14/matches/pgn/confirm_clean_e1_vs_h128_1000_nodes12000.pgn",
        "transcripts": "artifacts/phase14/matches/transcripts/confirm_clean_e1_vs_h128_1000_n12k",
        "nodes": 12000,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_rows() -> tuple[list[dict], str]:
    if PROBE_FILE.exists():
        data = json.loads(PROBE_FILE.read_text())
        return data["rows"], f"{PROBE_FILE} sha256={sha256_file(PROBE_FILE)}"
    bench = json.loads(BENCH.read_text())
    rows = bench["rows"][:32]
    PROBE_FILE.write_text(json.dumps({"source": str(BENCH.name), "n": len(rows), "rows": rows}))
    return rows, f"derived {BENCH.relative_to(ROOT)} rows[:32] -> {PROBE_FILE} sha256={sha256_file(PROBE_FILE)}"


class RowTimeout(Exception):
    pass


def _alarm(_signum, _frame):
    raise RowTimeout("per-row timeout")


def run_probe_once(rows: list[dict]) -> dict:
    old = signal.signal(signal.SIGALRM, _alarm)
    cand = b14.UciCand(ENGINE, {"NZ14_EVALFILE": CAND_EVAL}, [])
    ok = fail = 0
    worst = 0.0
    errors = []
    per_row = []
    try:
        for i, r in enumerate(rows):
            t0 = time.time()
            try:
                signal.alarm(TIMEOUT_S)
                best, _info = cand.analyse(r["fen"], GO)
                signal.alarm(0)
                board = chess.Board(r["fen"])
                legal = chess.Move.from_uci(best) in board.legal_moves if best and best != "none" else False
                if not legal:
                    fail += 1
                    errors.append({"row": i, "error": f"illegal bestmove {best!r}"})
                else:
                    ok += 1
                dt = time.time() - t0
                worst = max(worst, dt)
                per_row.append({"row": i, "bestmove": best, "seconds": round(dt, 4)})
            except Exception as exc:
                signal.alarm(0)
                fail += 1
                errors.append({"row": i, "error": repr(exc)})
                break
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
        cand.close()
    return {"ok": ok, "fail": fail, "max_row_s": round(worst, 4), "errors": errors,
            "rows": len(rows), "per_row": per_row}


def single_probe_payload() -> int:
    rows, source = probe_rows()
    res = run_probe_once(rows)
    res["source"] = source
    print(json.dumps(res))
    return 0 if res["fail"] == 0 else 1


def stress_tests(rows: list[dict], repeats: int, n_concurrent: int, load: int) -> dict:
    seq_ok = seq_fail = 0
    seq_worst = 0.0
    seq_errors = []
    t0 = time.time()
    for rep in range(repeats):
        res = run_probe_once(rows)
        seq_ok += res["ok"]
        seq_fail += res["fail"]
        seq_worst = max(seq_worst, res["max_row_s"])
        if res["errors"]:
            seq_errors.append({"repeat": rep, "errors": res["errors"][:3]})
            break
    seq = {"repeats": repeats, "probes": repeats, "searches_ok": seq_ok, "searches_fail": seq_fail,
           "max_row_s": round(seq_worst, 4), "seconds": round(time.time() - t0, 2),
           "errors": seq_errors, "ok": seq_fail == 0 and seq_ok == repeats * len(rows)}

    def call_one(_i):
        p = subprocess.run([sys.executable, "-m", "experimental.phase14.tools.verify_evidence", "--single-probe"],
                           cwd=str(ROOT), capture_output=True, text=True, timeout=300)
        try:
            payload = json.loads(p.stdout.strip().splitlines()[-1])
        except Exception:
            payload = {"ok": 0, "fail": len(rows), "error": (p.stderr or p.stdout)[-500:], "rc": p.returncode}
        return payload

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_concurrent) as ex:
        results = list(ex.map(call_one, range(n_concurrent)))
    conc = {
        "processes": n_concurrent,
        "probes_ok": sum(1 for r in results if r.get("fail") == 0 and r.get("ok") == len(rows)),
        "probes_fail": sum(1 for r in results if not (r.get("fail") == 0 and r.get("ok") == len(rows))),
        "searches_ok": sum(r.get("ok", 0) for r in results),
        "searches_fail": sum(r.get("fail", 0) for r in results),
        "max_row_s": round(max((r.get("max_row_s", 0.0) for r in results), default=0.0), 4),
        "seconds": round(time.time() - t0, 2),
        "ok": all(r.get("fail") == 0 and r.get("ok") == len(rows) for r in results),
    }

    burners = [subprocess.Popen([sys.executable, "-c", "while True: pass"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
               for _ in range(load)]
    try:
        time.sleep(1.0)
        t0 = time.time()
        res = run_probe_once(rows)
    finally:
        for b in burners:
            b.kill()
        for b in burners:
            b.wait()
    loaded = {"load_processes": load, "probe": res, "seconds": round(time.time() - t0, 2),
              "ok": res["fail"] == 0 and res["ok"] == len(rows)}
    loaded.pop("per_row", None)
    return {"sequential": seq, "concurrent": conc, "loaded": loaded}


def _parse_pgn(path: Path) -> list[dict]:
    games = []
    with open(path) as fh:
        while True:
            game = chess.pgn.read_game(fh)
            if game is None:
                break
            board = game.board()
            legal = True
            err = None
            n_moves = 0
            try:
                for mv in game.mainline_moves():
                    if mv not in board.legal_moves:
                        legal = False
                        err = f"illegal move {mv.uci()}"
                        break
                    board.push(mv)
                    n_moves += 1
            except Exception as exc:
                legal = False
                err = repr(exc)
            games.append({
                "white": game.headers.get("White"), "black": game.headers.get("Black"),
                "result": game.headers.get("Result"), "termination": game.headers.get("Termination"),
                "legal": legal, "error": err, "plies": n_moves,
                "final_checkmate": board.is_checkmate(), "final_stalemate": board.is_stalemate(),
            })
    return games


def validate_match(key: str, spec: dict, engine_sha: str) -> dict:
    js = json.loads((ROOT / spec["json"]).read_text())
    checks: dict[str, dict] = {}

    def add(name, ok, **detail):
        checks[name] = {"ok": bool(ok), **detail}

    games_n = len(js["records"])
    add("game_count", games_n == 1000 and js["wins"] + js["draws"] + js["losses"] == games_n,
        records=games_n, wins=js["wins"], draws=js["draws"], losses=js["losses"])
    add("pgn_game_count", sum(1 for _ in open(ROOT / spec["pgn"]) if _.startswith("[Event ")) == games_n)

    # Paired openings and balanced colors.
    by_open: dict[int, list[dict]] = {}
    for r in js["records"]:
        by_open.setdefault(r["opening_index"], []).append(r)
    pair_bad = [k for k, v in by_open.items()
                if len(v) != 2 or v[0]["candidate_white"] == v[1]["candidate_white"]
                or v[0]["opening"] != v[1]["opening"] or v[0]["initial_fen"] != v[1]["initial_fen"]]
    add("opening_pairs", len(by_open) == 500 and not pair_bad,
        openings=len(by_open), bad=len(pair_bad), games_per_opening=sorted({len(v) for v in by_open.values()}))
    white = sum(1 for r in js["records"] if r["candidate_white"])
    add("balanced_colors", white == 500 and games_n - white == 500, candidate_white=white,
        candidate_black=games_n - white)

    opening_legal = True
    for v in by_open.values():
        b = chess.Board(v[0]["initial_fen"])
        for uci in v[0]["opening"].split():
            mv = chess.Move.from_uci(uci)
            if mv not in b.legal_moves:
                opening_legal = False
                break
            b.push(mv)
        if not opening_legal:
            break
    add("openings_legal", opening_legal)

    # Search limits and options identical for both sides.
    sc = js["search_configuration"]
    tc_ok = js["time_control"] == js["opponent_time_control"] == f"nodes:{spec['nodes']}"
    sc_ok = sc["candidate"] == sc["opponent"] == {"kind": "nodes", "nodes": spec["nodes"]}
    opt_ok = js["candidate_options"] == js["opponent_options"] == [] and sc["candidate_options"] == sc["opponent_options"] == []
    add("identical_search_limits", tc_ok and sc_ok and opt_ok, time_control=js["time_control"],
        opponent_time_control=js["opponent_time_control"], search_configuration=sc)
    add("identical_binary", js["candidate_binary_sha256"] == js["opponent_binary_sha256"] == engine_sha,
        recorded=js["candidate_binary_sha256"], current=engine_sha)
    per_game_bin = all(r["engine_meta"]["cand"]["binary_sha256"] == engine_sha
                       and r["engine_meta"]["opp"]["binary_sha256"] == engine_sha for r in js["records"])
    add("per_game_engine_binary", per_game_bin, games=games_n)

    # EvalFile identity per side (no hidden model substitution).
    cand_meta_eval = js["candidate_meta"]["options"]["EvalFile"]["default"]
    opp_meta_eval = js["opponent_meta"]["options"]["EvalFile"]["default"]
    per_game_eval = all(r["engine_meta"]["cand"]["options"]["EvalFile"]["default"] == CAND_EVAL
                        and r["engine_meta"]["opp"]["options"]["EvalFile"]["default"] == OPP_EVAL
                        for r in js["records"])
    tdir = ROOT / spec["transcripts"]
    tfiles = sorted(tdir.glob("*.uci.log"))
    bad_transcripts = []
    for tf in tfiles:
        want = CAND_EVAL if tf.name.endswith("_cand.uci.log") else OPP_EVAL
        with open(tf, errors="replace") as fh:
            lines = {ln.strip() for ln in fh if "option name EvalFile" in ln}
        if not lines or any(f"default {want}" not in ln for ln in lines):
            bad_transcripts.append(tf.name)
            if len(bad_transcripts) >= 5:
                break
    add("evale_file_identity", cand_meta_eval == CAND_EVAL and opp_meta_eval == OPP_EVAL and per_game_eval
        and len(tfiles) == 2 * games_n and not bad_transcripts,
        candidate_eval=cand_meta_eval, opponent_eval=opp_meta_eval, transcripts=len(tfiles),
        bad_transcripts=bad_transcripts)
    add("model_files_present", (ROOT / CAND_EVAL).exists() and (ROOT / OPP_EVAL).exists(),
        candidate_sha256=sha256_file(ROOT / CAND_EVAL) if (ROOT / CAND_EVAL).exists() else None,
        opponent_sha256=sha256_file(ROOT / OPP_EVAL) if (ROOT / OPP_EVAL).exists() else None)

    # Records vs PGNs.
    pgn_games = _parse_pgn(ROOT / spec["pgn"])
    rec = js["records"]
    mismatch = []
    for i, (r, g) in enumerate(zip(rec, pgn_games)):
        if (not g["legal"] or g["white"] != r["white"] or g["black"] != r["black"]
                or g["result"] != r["result"] or g["plies"] != r["plies"]
                or g["termination"] != r["termination"]):
            mismatch.append({"game": i, "error": g["error"], "pgn": {k: g[k] for k in ("white", "black", "result", "termination", "plies", "legal")},
                             "rec": {k: r[k] for k in ("white", "black", "result", "termination", "plies")}})
            if len(mismatch) >= 5:
                break
    add("pgn_replay_legal_and_matches_records", len(pgn_games) == games_n and not mismatch,
        replayed=len(pgn_games), legal=sum(1 for g in pgn_games if g["legal"]), mismatches=len(mismatch),
        examples=mismatch)
    term_bad = []
    for i, (r, g) in enumerate(zip(rec, pgn_games)):
        t = g["termination"]
        ok = True
        if t == "checkmate":
            ok = g["final_checkmate"]
        elif t == "stalemate":
            ok = g["final_stalemate"]
        elif t == "max_plies_draw":
            ok = g["plies"] >= js["max_plies"]
        if not ok:
            term_bad.append({"game": i, "termination": t, "plies": g["plies"],
                             "checkmate": g["final_checkmate"], "stalemate": g["final_stalemate"]})
            if len(term_bad) >= 5:
                break
    add("pgn_termination_consistent", not term_bad, bad=term_bad)

    # Records vs moves replay (independent of PGN): opening moves first, then continuation.
    move_bad = []
    for i, r in enumerate(rec):
        b = chess.Board(r["initial_fen"])
        opening = r["opening"].split()
        illegal = None
        for uci in opening + r["moves"]:
            mv = chess.Move.from_uci(uci)
            if mv not in b.legal_moves:
                illegal = uci
                break
            b.push(mv)
        if illegal is not None:
            move_bad.append({"game": i, "move": illegal})
        elif len(opening) + len(r["moves"]) != r["plies"]:
            move_bad.append({"game": i, "plies_mismatch": [len(opening) + len(r["moves"]), r["plies"]]})
        if len(move_bad) >= 5:
            break
    add("records_replay_legal", not move_bad, bad=move_bad)

    # Tallies, anomalies and Elo CI reproduce from raw records.
    wins = draws = losses = 0
    for r in rec:
        if r["score"] == 1.0:
            wins += 1
        elif r["score"] == 0.5:
            draws += 1
        elif r["score"] == 0.0:
            losses += 1
    score = (wins + 0.5 * draws) / games_n
    anomalies = {
        "forfeits": sum(1 for r in rec if r["candidate_forfeit"] or r["opponent_forfeit"]),
        "illegal_moves": sum(r["candidate_illegal_moves"] + r["opponent_illegal_moves"] for r in rec),
        "overruns": sum(r["overruns"] for r in rec),
        "time_forfeits": sum(1 for r in rec if r["candidate_time_forfeit"] or r["opponent_time_forfeit"]),
    }
    tally_ok = (wins, draws, losses) == (js["wins"], js["draws"], js["losses"])
    add("tallies_reproduced", tally_ok and abs(score - js["score"]) < 1e-9,
        recomputed={"wins": wins, "draws": draws, "losses": losses, "score": round(score, 6)},
        recorded={"wins": js["wins"], "draws": js["draws"], "losses": js["losses"], "score": js["score"]})
    add("zero_anomalies", all(v == 0 for v in anomalies.values())
        and js["candidate_forfeits"] == 0 and js["opponent_forfeits"] == 0
        and js["candidate_illegal_moves"] == 0 and js["opponent_illegal_moves"] == 0 and js["overruns"] == 0,
        recomputed_from_records=anomalies, top_level={
            "candidate_forfeits": js["candidate_forfeits"], "opponent_forfeits": js["opponent_forfeits"],
            "candidate_illegal_moves": js["candidate_illegal_moves"],
            "opponent_illegal_moves": js["opponent_illegal_moves"], "overruns": js["overruns"]})
    add("elo_ci_includes_point_estimate", js["elo_ci95_low"] <= js["elo"] <= js["elo_ci95_high"],
        elo=js["elo"], ci=[js["elo_ci95_low"], js["elo_ci95_high"]])
    return {"match": key, "path": spec["json"], "ok": all(c["ok"] for c in checks.values()),
            "checks": checks}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single-probe", action="store_true")
    ap.add_argument("--repeats", type=int, default=100)
    ap.add_argument("--concurrent", type=int, default=40)
    ap.add_argument("--load", type=int, default=48)
    ap.add_argument("--skip-stress", action="store_true")
    ap.add_argument("--out", default="artifacts/phase14/validation")
    args = ap.parse_args()
    if args.single_probe:
        return single_probe_payload()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    rows, source = probe_rows()
    exact = run_probe_once(rows)
    exact["source"] = source
    exact["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "probe_exact.json").write_text(json.dumps(exact, indent=1))
    print(f"probe_exact: ok={exact['ok']} fail={exact['fail']} max_row_s={exact['max_row_s']} rows={exact['rows']} source={source}")

    stress = None
    if not args.skip_stress:
        stress = stress_tests(rows, args.repeats, args.concurrent, args.load)
        stress["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        (out / "probe_stress.json").write_text(json.dumps(stress, indent=1))
        s = stress["sequential"]
        c = stress["concurrent"]
        ld = stress["loaded"]
        print(f"probe_stress: sequential {s['searches_ok']}/{s['repeats'] * len(rows)} fail={s['searches_fail']} "
              f"max_row_s={s['max_row_s']} ({s['seconds']}s); concurrent {c['probes_ok']}/{c['processes']} probes "
              f"fail={c['searches_fail']} max_row_s={c['max_row_s']} ({c['seconds']}s); "
              f"loaded {ld['probe']['ok']}/{len(rows)} fail={ld['probe']['fail']} max_row_s={ld['probe']['max_row_s']}")

    engine_sha = sha256_file(ROOT / ENGINE)
    matches = [validate_match(k, spec, engine_sha) for k, spec in MATCHES.items()]
    match_doc = {"engine": ENGINE, "engine_sha256": engine_sha,
                 "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "matches": matches, "ok": all(m["ok"] for m in matches)}
    (out / "match_validation.json").write_text(json.dumps(match_doc, indent=1))
    for m in matches:
        bad = [k for k, v in m["checks"].items() if not v["ok"]]
        print(f"match_validation {m['match']}: ok={m['ok']} checks={len(m['checks'])} failed={bad}")

    summary = {
        "protocol": "phase14_evidence_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ok": exact["fail"] == 0 and exact["ok"] == len(rows)
              and (stress is None or (stress["sequential"]["ok"] and stress["concurrent"]["ok"] and stress["loaded"]["ok"]))
              and match_doc["ok"],
        "probe_exact": {"ok": exact["fail"] == 0 and exact["ok"] == len(rows), "ok_rows": exact["ok"],
                        "fail_rows": exact["fail"], "max_row_s": exact["max_row_s"], "source": source},
        "probe_stress": None if stress is None else {
            "sequential_ok": stress["sequential"]["ok"], "concurrent_ok": stress["concurrent"]["ok"],
            "loaded_ok": stress["loaded"]["ok"],
            "sequential": {k: stress["sequential"][k] for k in ("repeats", "searches_ok", "searches_fail", "max_row_s")},
            "concurrent": {k: stress["concurrent"][k] for k in ("processes", "probes_ok", "probes_fail", "max_row_s")},
            "loaded": {"load_processes": stress["loaded"]["load_processes"], "max_row_s": stress["loaded"]["probe"]["max_row_s"],
                       "fail_rows": stress["loaded"]["probe"]["fail"]},
        },
        "match_validation": {m["match"]: {"ok": m["ok"], "failed": [k for k, v in m["checks"].items() if not v["ok"]]}
                             for m in matches},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"evidence summary ok={summary['ok']}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
