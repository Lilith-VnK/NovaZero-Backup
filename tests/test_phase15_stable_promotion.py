"""Tests for the NovaZero4_GMStyle Phase 15 E3 stable promotion."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import chess
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "release/NovaZero4_GMStyle"
PREVIOUS = ROOT / "release/NovaZero3_GMStyle"
SOURCE_MODEL = ROOT / "artifacts/phase15/models/phase15_e3_h128_shared_mirror_relu_e40/nnue.nz15"
MODEL_SHA = "95c13d08ecd8cf96c18e31261edbcbf0d781cb98bc991d5d9589a74dd3242da3"
ENGINE_SHA = "1b8a5594ccbd582c1ab7942474b6d1962e36837fb5600159a614416686b08623"
PREVIOUS_MANIFEST_SHA = "9ca31e9c9f5ede0a0ea129926e849e27a325af03aa2560241dfb81ad87e8380b"
PREVIOUS_MODEL_SHA = "bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4"
PREVIOUS_SNAPSHOT_SHA = "2c3fbea9e3684e7a2bf2525ed21b59a1037f9df7ed5dae43f2a57e9cf10f514d"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_stable_release_registry_and_configuration():
    cfg = yaml.safe_load((ROOT / "configs/stable_release.yaml").read_text())
    reg = json.loads((ROOT / "release/stable_release.json").read_text())
    runtime = json.loads((RELEASE / "config/runtime.json").read_text())
    manifest = json.loads((RELEASE / "manifest.json").read_text())

    assert cfg["release_name"] == reg["release_name"] == manifest["name"] == "NovaZero4_GMStyle"
    assert str(cfg["release_version"]) == reg["release_version"] == manifest["release_version"] == "4.0.0"
    assert cfg["status"] == reg["status"] == manifest["status"] == "stable"
    assert cfg["source_phase"] == reg["source_phase"] == manifest["source_phase"] == 15
    assert cfg["source_candidate"] == reg["source_candidate"] == manifest["source_candidate"] == "phase15_e3"
    assert cfg["release_dir"] == reg["official_release"] == "release/NovaZero4_GMStyle"
    assert cfg["runtime_config"] == reg["runtime_config"] == "release/NovaZero4_GMStyle/config/runtime.json"
    assert cfg["model"] == reg["model"]["path"] == "release/NovaZero4_GMStyle/weights/nnue_phase15_e3_shared_mirror_h128.nz15"
    assert cfg["model_sha256"] == reg["model"]["sha256"] == runtime["model_sha256"] == manifest["model"]["sha256"] == MODEL_SHA
    assert cfg["engine"] == reg["engine"]["path"] == "release/NovaZero4_GMStyle/engine/nz15"
    assert cfg["engine_sha256"] == reg["engine"]["sha256"] == runtime["engine_sha256"] == manifest["engine"]["sha256"] == ENGINE_SHA
    assert reg["manifest_sha256"] == sha256_file(RELEASE / "manifest.json")
    assert manifest["model"]["format"] == reg["model"]["format"] == runtime["model_format"] == "NZ15NNU1"
    arch = manifest["model"]["architecture"]
    assert arch["layout"] == reg["model"]["architecture"]["layout"] == runtime["model_architecture"]["layout"] == "shared_mirror"
    assert arch["activation"] == reg["model"]["architecture"]["activation"] == runtime["model_architecture"]["activation"] == "relu"
    assert arch["in_size"] == reg["model"]["architecture"]["in_size"] == runtime["model_architecture"]["in_size"] == 864
    assert arch["hidden"] == reg["model"]["architecture"]["hidden"] == runtime["model_architecture"]["hidden"] == 128
    assert arch["hidden2"] == reg["model"]["architecture"]["hidden2"] == runtime["model_architecture"]["hidden2"] == 32
    assert arch["params"] == reg["model"]["architecture"]["params"] == runtime["model_architecture"]["params"] == 114881
    assert runtime["phase"] == 15
    assert runtime["source_candidate"] == "phase15_e3"
    assert runtime["previous_release"] == "release/NovaZero3_GMStyle"
    assert cfg["phase14_experimental_default"] is False
    assert cfg["phase15_experimental_default"] is False
    assert reg["phase14_experimental_default"] is False
    assert reg["phase15_experimental_default"] is False
    assert reg["verification_status"] == "PROMOTION_SUCCESS"
    assert reg["verification_report"] == "reports/phase15_stable_promotion/runtime_verification.json"
    assert manifest["verification"]["status"] == "PROMOTION_SUCCESS"
    assert manifest["verification"]["all_ok"] is True

    assert cfg["previous_release"] == reg["previous_release"]["path"] == "release/NovaZero3_GMStyle"
    assert cfg["previous_release_manifest_sha256"] == reg["previous_release"]["manifest_sha256"] == PREVIOUS_MANIFEST_SHA
    assert sha256_file(PREVIOUS / "manifest.json") == PREVIOUS_MANIFEST_SHA
    assert reg["previous_release"]["status"] == "historical_preserved"
    assert sha256_file(PREVIOUS / "weights/nnue_hkp_h128.nz13") == PREVIOUS_MODEL_SHA
    snapshot = ROOT / "reports/phase15_stable_promotion/previous_release_snapshot/NovaZero3_GMStyle_phase13_snapshot.tar.gz"
    assert sha256_file(snapshot) == PREVIOUS_SNAPSHOT_SHA
    assert cfg["previous_release_snapshot_sha256"] == reg["previous_release"]["snapshot_sha256"] == PREVIOUS_SNAPSHOT_SHA

    assert sha256_file(RELEASE / "weights/nnue_phase15_e3_shared_mirror_h128.nz15") == MODEL_SHA
    assert sha256_file(SOURCE_MODEL) == MODEL_SHA
    assert (RELEASE / "weights/nnue_phase15_e3_shared_mirror_h128.nz15").read_bytes() == SOURCE_MODEL.read_bytes()
    assert sha256_file(RELEASE / "engine/nz15") == ENGINE_SHA
    assert "artifacts/phase14" not in json.dumps(manifest["model"])
    assert "artifacts/phase14" not in json.dumps(reg["model"])


def test_stable_release_runtime_verification(tmp_path):
    report = tmp_path / "runtime_verify.json"
    cmd = [
        sys.executable,
        str(RELEASE / "tools/verify_release.py"),
        "--report",
        str(report),
    ]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    data = json.loads(report.read_text())
    assert data["all_ok"] is True
    assert data["status"] == "PROMOTION_SUCCESS"
    assert data["model_sha256"] == MODEL_SHA
    assert data["engine_sha256"] == ENGINE_SHA
    assert all(data["summary"].values()), data["summary"]
    checks = {c["name"]: c for c in data["checks"]}
    handshake = checks["uci_handshake_wrapper"]["details"]["handshake_lines"]
    assert "id name NovaZero4_GMStyle" in handshake
    assert "info string StableModel phase15_e3" in handshake
    assert f"info string ModelSHA256 {MODEL_SHA}" in handshake
    assert not any("experimental/" in line for line in handshake)
    direct = checks["direct_engine_model_loading"]["details"]
    assert direct["direct_uci_id"] == "NovaZero15-Experimental"
    assert checks["perft"]["details"]["startpos"] == {"1": 20, "2": 400, "3": 8902}
    assert checks["perft"]["details"]["kiwipete"] == {"1": 48, "2": 2039, "3": 97862}
    assert checks["previous_release_preserved"]["details"]["byte_for_byte_preserved"] is True
    games = checks["complete_games"]["details"]["games"]
    assert len(games) == 2
    assert all(g["illegal_moves"] == 0 and g["exit_code"] == 0 for g in games)


def test_stable_release_launcher_reports_identity():
    proc = subprocess.run(
        [str(RELEASE / "NovaZero4_GMStyle")],
        input="uci\nisready\nucinewgame\nposition startpos\ngo depth 12\nquit\n",
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "id name NovaZero4_GMStyle" in proc.stdout
    assert "id author NovaZero Phase 15" in proc.stdout
    assert "info string StableRelease NovaZero4_GMStyle" in proc.stdout
    assert "info string StableModel phase15_e3" in proc.stdout
    assert f"info string ModelSHA256 {MODEL_SHA}" in proc.stdout
    assert "uciok" in proc.stdout and "readyok" in proc.stdout
    best = None
    for line in proc.stdout.splitlines():
        if line.startswith("bestmove "):
            best = line.split()[1]
    assert best is not None and best != "0000"
    assert chess.Move.from_uci(best) in chess.Board().legal_moves


def _load_release_verifier(path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("nz4_verify_release", path)
    module = importlib.util.module_from_spec(spec)
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = old
    return module


def _copy_release(tmp_path):
    import shutil
    dest = tmp_path / "release/NovaZero4_GMStyle"
    shutil.copytree(RELEASE, dest)
    shutil.copy2(RELEASE.parent / "stable_release.json", tmp_path / "release/stable_release.json")
    return dest


def _copy_verifier(tmp_path):
    root = _copy_release(tmp_path)
    mod = _load_release_verifier(root / "tools/verify_release.py")
    mod.ROOT = root
    mod.REPO = tmp_path
    mod.PREVIOUS_RELEASE = ROOT / "release/NovaZero3_GMStyle"
    mod.STABLE_REGISTRY = ROOT / "release/stable_release.json"
    mod.RELEASE_CONFIG = ROOT / "configs/stable_release.yaml"
    mod.PREVIOUS_HASHES_FILE = ROOT / "reports/phase15_stable_promotion/previous_release_hashes.sha256"
    mod.PREVIOUS_SNAPSHOT = (
        ROOT / "reports/phase15_stable_promotion/previous_release_snapshot/"
        "NovaZero3_GMStyle_phase13_snapshot.tar.gz"
    )
    return root, mod


def _flip_first_byte(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[0] = ord("X") if data[0] != ord("X") else ord("Y")
    path.write_bytes(bytes(data))


def test_release_verifier_rejects_corrupted_hash(tmp_path):
    root, mod = _copy_verifier(tmp_path)
    assert mod.check_files_and_manifest()["unlisted_files"] == []
    _flip_first_byte(root / "README.md")
    with pytest.raises(AssertionError, match="sha256 mismatch for README.md"):
        mod.check_files_and_manifest()


def test_release_verifier_rejects_missing_file(tmp_path):
    root, mod = _copy_verifier(tmp_path)
    (root / "LICENSE_AUDIT.md").unlink()
    with pytest.raises(AssertionError, match="listed release file missing: LICENSE_AUDIT.md"):
        mod.check_files_and_manifest()


def test_release_verifier_rejects_unlisted_file(tmp_path):
    root, mod = _copy_verifier(tmp_path)
    (root / "unexpected.txt").write_text("x")
    with pytest.raises(AssertionError, match="unlisted release files"):
        mod.check_files_and_manifest()


def test_release_verifier_failed_check_exits_nonzero(tmp_path, monkeypatch):
    root, mod = _copy_verifier(tmp_path)
    _flip_first_byte(root / "README.md")
    report = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv",
                        ["verify_release.py", "--games", "0", "--report", str(report)])
    assert mod.main() == 1
    data = json.loads(report.read_text())
    assert data["status"] == "PROMOTION_FAILED"
    assert data["all_ok"] is False
    failed = {c["name"]: c for c in data["checks"] if not c["ok"]}
    assert "files_and_manifest" in failed
    assert "sha256 mismatch for README.md" in failed["files_and_manifest"]["error"]
    assert all(v is True for k, v in data["summary"].items() if k not in failed)


def test_release_verifier_refuses_optimized_mode():
    proc = subprocess.run(
        [sys.executable, "-O", str(RELEASE / "tools/verify_release.py"), "--games", "0"],
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode != 0
    assert "without python -O" in (proc.stdout + proc.stderr)
