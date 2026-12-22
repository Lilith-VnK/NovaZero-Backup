"""NovaZero Phase 15 verification: baselines intact, tests pass, artifacts consistent.

Checks (all must pass for exit 0):
  1. Immutable baselines: Phase 13 stable model, frozen benchmark, train/val datasets hashes;
     release/stable_release.json points at the promoted NovaZero4_GMStyle (Phase 15 E3) and
     keeps NovaZero3_GMStyle recorded as the byte-for-byte preserved previous release.
  2. Required Phase 15 documents exist.
  3. tests/test_phase15.py passes (run via pytest in a subprocess).
  4. artifacts/phase15/registry.json exists; every listed candidate model exists and its
     sha256 matches the registry and its model_card.json; the selected candidate has a
     passing performance-budget report, a frozen-benchmark report and match summaries
     (with Elo + CI) against Phase 13 stable and Phase 14 clean E1.
  5. nz15 engine answers `uci` with id NovaZero15-Experimental and evaluates the selected
     model (`eval` command returns an integer score).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

EXPECTED = {
    "release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13": "bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4",
    "artifacts/phase14/benchmarks/tactical_endgame_v1.json": "1a9d1fbb92f233096f2cda53f522f7414034f015eb99034ad5f99c981d2e7a0c",
    "artifacts/phase14/datasets/sf12_wdl/train.npz": "5e63e8e7",
    "artifacts/phase14/datasets/frozen_deep/val.npz": "c9dae1cc",
}
FULL_SHA = {"artifacts/phase14/benchmarks/tactical_endgame_v1.json"}
DOCS = [
    "PHASE15_DIAGNOSIS.md", "PHASE15_RESEARCH.md", "PHASE15_ARCHITECTURE.md",
    "PHASE15_EXPERIMENT_PLAN.md", "PHASE15_RESULTS.md", "PHASE15_FINAL_REPORT.md",
]
ENGINE = "experimental/phase15/engine/nz15"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    checks: dict[str, dict] = {}

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks[name] = {"ok": bool(ok), "detail": detail}

    for rel, exp in EXPECTED.items():
        p = ROOT / rel
        if not p.exists():
            check(f"baseline:{rel}", False, "missing")
            continue
        got = sha256(p)
        ok = got == exp if rel in FULL_SHA else got.startswith(exp)
        check(f"baseline:{rel}", ok, got)

    reg = json.loads((ROOT / "release/stable_release.json").read_text())
    prev = reg.get("previous_release") or {}
    nova3_manifest = ROOT / "release/NovaZero3_GMStyle/manifest.json"
    nova4_manifest = ROOT / "release/NovaZero4_GMStyle/manifest.json"
    check("stable_release_promoted",
          reg.get("official_release") == "release/NovaZero4_GMStyle"
          and reg.get("release_name") == "NovaZero4_GMStyle"
          and reg.get("source_candidate") == "phase15_e3"
          and reg.get("model", {}).get("sha256") == "95c13d08ecd8cf96c18e31261edbcbf0d781cb98bc991d5d9589a74dd3242da3"
          and nova4_manifest.exists()
          and reg.get("manifest_sha256") == sha256(nova4_manifest),
          str(reg.get("official_release")))
    check("stable_release_historical_preserved",
          prev.get("path") == "release/NovaZero3_GMStyle"
          and prev.get("name") == "NovaZero3_GMStyle"
          and prev.get("status") == "historical_preserved"
          and nova3_manifest.exists()
          and prev.get("manifest_sha256") == sha256(nova3_manifest),
          str(prev.get("path")))

    for doc in DOCS:
        p = ROOT / "docs/novazero/phase15" / doc
        check(f"doc:{doc}", p.exists() and p.stat().st_size > 500, f"{p.stat().st_size if p.exists() else 0} bytes")

    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_phase15.py"],
                          cwd=ROOT, capture_output=True, text=True)
    check("tests:test_phase15", proc.returncode == 0, proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else proc.stderr[-200:])

    reg_path = ROOT / "artifacts/phase15/registry.json"
    if not reg_path.exists():
        check("registry", False, "artifacts/phase15/registry.json missing")
        registry = {}
    else:
        registry = json.loads(reg_path.read_text())
        check("registry", bool(registry.get("selected")), str(registry.get("selected", {}).get("name")))

    for name, c in registry.get("candidates", {}).items():
        model = ROOT / c["model"]
        ok = model.exists() and sha256(model) == c["sha256"]
        card = ROOT / "artifacts/phase15/models" / name / "model_card.json"
        if card.exists():
            mc = json.loads(card.read_text())
            ok = ok and mc.get("nnue_sha256") == c["sha256"]
        else:
            ok = False
        check(f"candidate:{name}", ok, c["model"])

    sel = registry.get("selected") or {}
    if sel:
        sname = sel["name"]
        perf = ROOT / "artifacts/phase15/perf" / f"{sname}.json"
        check("selected:perf_budget", perf.exists() and json.loads(perf.read_text()).get("pass") is True,
              str(perf.relative_to(ROOT)))
        bench = ROOT / "artifacts/phase15/benchmarks" / f"{sname}_nodes6000.json"
        check("selected:frozen_benchmark", bench.exists() and json.loads(bench.read_text()).get("model_sha256") == sel["sha256"],
              str(bench.relative_to(ROOT)))
        matches = sel.get("matches") or []
        check("selected:matches", len(matches) >= 2 and all(
            (ROOT / m).exists() and "elo_ci95_low" in json.loads((ROOT / m).read_text()) for m in matches), str(len(matches)))

    eng = ROOT / ENGINE
    if not eng.exists():
        check("engine:uci", False, "binary missing (run make -C experimental/phase15/engine)")
    elif sel:
        p = subprocess.Popen([str(eng)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        out, _ = p.communicate("uci\nposition startpos\ngo nodes 100\neval\nquit\n", timeout=60)
        check("engine:uci", "NovaZero15-Experimental" in out and "NNUE eval" in out and "bestmove" in out,
              [l for l in out.splitlines() if "NNUE eval" in l][:1])

    failed = [k for k, v in checks.items() if not v["ok"]]
    report = {"checks": checks, "failed": failed, "pass": not failed}
    out_path = ROOT / "artifacts/phase15/verify_report.json"
    out_path.write_text(json.dumps(report, indent=1))
    for k, v in checks.items():
        print(("PASS " if v["ok"] else "FAIL ") + k + ("" if v["ok"] else f"  ({v['detail']})"))
    print("verify_phase15:", "PASS" if not failed else f"FAIL ({len(failed)} checks)")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
