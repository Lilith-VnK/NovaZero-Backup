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

    # After the authorized Phase 15 promotion the live registry points at NovaZero4_GMStyle,
    # while NovaZero3_GMStyle remains unchanged and is recorded as the preserved previous release.
    assert cfg["release_name"] == reg["release_name"] == "NovaZero4_GMStyle"
    assert cfg["status"] == reg["status"] == "stable"
    assert cfg["previous_release"] == reg["previous_release"]["path"] == "release/NovaZero3_GMStyle"
    assert cfg["previous_release_manifest_sha256"] == reg["previous_release"]["manifest_sha256"] == sha256_file(RELEASE / "manifest.json")
    assert reg["previous_release"]["name"] == "NovaZero3_GMStyle"
    assert reg["previous_release"]["status"] == "historical_preserved"
    assert cfg["phase14_experimental_default"] is False
    assert reg["phase14_experimental_default"] is False

    # The NovaZero3 package itself is preserved with its Phase 13 identity and hashes.
    assert runtime["release"] == manifest["name"] == "NovaZero3_GMStyle"
    assert runtime["release_version"] == manifest["release_version"] == "3.0.0"
    assert runtime["status"] == manifest["status"] == "stable"
    assert runtime["source_candidate"] == manifest["source_candidate"] == "exp_hyb_h128"
    assert runtime["phase"] == manifest["source_phase"] == 13
    assert runtime["model_sha256"] == manifest["model"]["sha256"] == MODEL_SHA
    assert runtime["engine_sha256"] == manifest["engine"]["sha256"] == ENGINE_SHA
    assert runtime["default_model"] == runtime["model"] == "weights/nnue_hkp_h128.nz13"
    assert runtime["phase14_experimental_default"] is False
    assert manifest["phase14_experimental_default"] is False
    assert manifest["previous_release"]["path"] == "release/NovaZero2_GMStyle"
    assert manifest["previous_release"]["manifest_sha256"] == PREVIOUS_MANIFEST_SHA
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


def _historical_phase13_repo(tmp_path):
    import shutil

    trelease = tmp_path / "release"
    trelease.mkdir(parents=True)
    shutil.copytree(RELEASE, trelease / "NovaZero3_GMStyle")
    (trelease / "NovaZero2_GMStyle").symlink_to(PREVIOUS, target_is_directory=True)
    for name in ("reports", "artifacts", "experimental", "configs", "docs"):
        src = ROOT / name
        if src.exists():
            (tmp_path / name).symlink_to(src, target_is_directory=True)
    manifest = json.loads((RELEASE / "manifest.json").read_text())
    historical_registry = {
        "schema": "novazero_stable_release_registry_v1",
        "status": "stable",
        "official_release": "release/NovaZero3_GMStyle",
        "release_name": "NovaZero3_GMStyle",
        "release_version": "3.0.0",
        "source_phase": 13,
        "source_candidate": "exp_hyb_h128",
        "model": {
            "path": "release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13",
            "sha256": MODEL_SHA,
        },
        "runtime_config": "release/NovaZero3_GMStyle/config/runtime.json",
        "manifest": "release/NovaZero3_GMStyle/manifest.json",
        "manifest_sha256": sha256_file(RELEASE / "manifest.json"),
        "phase14_experimental_default": False,
        "previous_release": manifest["previous_release"],
    }
    (trelease / "stable_release.json").write_text(json.dumps(historical_registry, indent=1))
    return tmp_path


def test_stable_release_runtime_verification(tmp_path):
    # The historical NovaZero3 verifier expects the historical registry that named NovaZero3
    # as official, so it runs in an isolated repository layout that preserves that context.
    repo = _historical_phase13_repo(tmp_path)
    report = tmp_path / "runtime_verify.json"
    cmd = [
        sys.executable,
        str(repo / "release/NovaZero3_GMStyle/tools/verify_release.py"),
        "--report",
        str(report),
    ]
    proc = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=120)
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
