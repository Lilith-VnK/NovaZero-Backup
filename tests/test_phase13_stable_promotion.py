"""Tests for the NovaZero3_GMStyle Phase 13 H128 stable promotion."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "release/NovaZero3_GMStyle"
PREVIOUS = ROOT / "release/NovaZero2_GMStyle"
MODEL_SHA = "bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4"
ENGINE_SHA = "81bd03d61a7316c8518e2c86be3b91097898d1cf38df3803a0a1fb17adb37962"
PREVIOUS_MANIFEST_SHA = "eed7006b4f3cedb77646428a4975dec7f3b894168adc8d6830f458cd147fb905"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_stable_release_registry_and_configuration():
    cfg = yaml.safe_load((ROOT / "configs/stable_release.yaml").read_text())
    reg = json.loads((ROOT / "release/stable_release.json").read_text())
    runtime = json.loads((RELEASE / "config/runtime.json").read_text())
    manifest = json.loads((RELEASE / "manifest.json").read_text())

    assert cfg["release_name"] == reg["release_name"] == manifest["name"] == "NovaZero3_GMStyle"
    assert cfg["status"] == reg["status"] == manifest["status"] == "stable"
    assert cfg["source_candidate"] == reg["source_candidate"] == manifest["source_candidate"] == "exp_hyb_h128"
    assert cfg["source_phase"] == reg["source_phase"] == manifest["source_phase"] == 13
    assert cfg["release_dir"] == reg["official_release"] == "release/NovaZero3_GMStyle"
    assert cfg["runtime_config"] == reg["runtime_config"] == "release/NovaZero3_GMStyle/config/runtime.json"
    assert cfg["stable_registry"] == "release/stable_release.json"
    assert cfg["model"] == reg["model"]["path"] == "release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13"
    assert cfg["model_sha256"] == reg["model"]["sha256"] == runtime["model_sha256"] == manifest["model"]["sha256"] == MODEL_SHA
    assert cfg["engine_sha256"] == reg["engine"]["sha256"] == runtime["engine_sha256"] == manifest["engine"]["sha256"] == ENGINE_SHA
    assert reg["manifest_sha256"] == sha256_file(RELEASE / "manifest.json")
    assert cfg["phase14_experimental_default"] is False
    assert reg["phase14_experimental_default"] is False
    assert runtime["phase14_experimental_default"] is False
    assert manifest["phase14_experimental_default"] is False
    assert cfg["previous_release"] == reg["previous_release"]["path"] == manifest["previous_release"]["path"] == "release/NovaZero2_GMStyle"
    assert cfg["previous_release_manifest_sha256"] == reg["previous_release"]["manifest_sha256"] == manifest["previous_release"]["manifest_sha256"] == PREVIOUS_MANIFEST_SHA
    assert sha256_file(PREVIOUS / "manifest.json") == PREVIOUS_MANIFEST_SHA

    assert sha256_file(RELEASE / "weights/nnue_hkp_h128.nz13") == MODEL_SHA
    assert sha256_file(ROOT / "artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13") == MODEL_SHA
    assert (RELEASE / "weights/nnue_hkp_h128.nz13").read_bytes() == (
        ROOT / "artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13"
    ).read_bytes()
    assert sha256_file(RELEASE / "engine/nz13") == ENGINE_SHA
    assert sha256_file(ROOT / "experimental/phase13/engine/nz13") == ENGINE_SHA
    assert "artifacts/phase14" not in json.dumps(manifest["model"])
    assert "artifacts/phase14" not in json.dumps(reg["model"])
    assert runtime["default_model"] == runtime["model"] == "weights/nnue_hkp_h128.nz13"


def test_stable_release_runtime_verification(tmp_path):
    report = tmp_path / "runtime_verify.json"
    cmd = [
        sys.executable,
        str(RELEASE / "tools/verify_release.py"),
        "--report",
        str(report),
    ]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    data = json.loads(report.read_text())
    assert data["all_ok"] is True
    assert data["status"] == "PROMOTION_SUCCESS"
    assert data["model_sha256"] == MODEL_SHA
    assert data["engine_sha256"] == ENGINE_SHA
    assert all(data["summary"].values()), data["summary"]
    checks = {c["name"]: c for c in data["checks"]}
    handshake = checks["uci_handshake_wrapper"]["details"]["handshake_lines"]
    assert "id name NovaZero3_GMStyle" in handshake
    assert "info string StableModel exp_hyb_h128" in handshake
    assert f"info string ModelSHA256 {MODEL_SHA}" in handshake
    games = checks["complete_games"]["details"]["games"]
    assert len(games) == 2
    assert all(g["illegal_moves"] == 0 and g["exit_code"] == 0 for g in games)


def test_stable_release_launcher_reports_identity():
    proc = subprocess.run(
        [str(RELEASE / "NovaZero3_GMStyle")],
        input="uci\nisready\nquit\n",
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "id name NovaZero3_GMStyle" in proc.stdout
    assert "info string StableModel exp_hyb_h128" in proc.stdout
    assert f"info string ModelSHA256 {MODEL_SHA}" in proc.stdout
    assert "uciok" in proc.stdout and "readyok" in proc.stdout


def _load_release_verifier(path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("nz3_verify_release", path)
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
    dest = tmp_path / "release/NovaZero3_GMStyle"
    shutil.copytree(RELEASE, dest)
    shutil.copy2(RELEASE.parent / "stable_release.json", tmp_path / "release/stable_release.json")
    return dest


def _copy_verifier(tmp_path):
    root = _copy_release(tmp_path)
    mod = _load_release_verifier(root / "tools/verify_release.py")
    mod.ROOT = root
    mod.REPO = tmp_path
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
    mod.REPO = ROOT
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


def test_historical_verifiers_ignore_only_generated_python_cache():
    from novazero.release import is_generated_python_cache
    from novazero.phase5_release import is_generated_python_cache as phase5_classifier
    assert is_generated_python_cache("novazero/__pycache__/board.cpython-311.pyc")
    assert is_generated_python_cache("novazero/__pycache__/board.cpython-311.pyo")
    assert not is_generated_python_cache("novazero/board.py")
    assert not is_generated_python_cache("novazero/__pycache__/notes.txt")
    assert not is_generated_python_cache("novazero/extra.pyc")
    assert phase5_classifier is is_generated_python_cache
