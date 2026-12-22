import json

import numpy as np
import pytest
import torch
import yaml

from novazero.model import wdl_loss
from novazero.train import train


def test_wdl_loss_sample_weight_matches_manual():
    logits = torch.tensor([[2.0, 0.0, -1.0], [0.0, 1.0, 0.5], [-1.0, 0.0, 2.0]])
    target = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    logp = torch.log_softmax(logits, dim=-1)
    per = -(target * logp).sum(dim=-1)
    np.testing.assert_allclose(wdl_loss(logits, target).item(), per.mean().item(), rtol=1e-6)
    w = torch.tensor([2.0, 2.0, 2.0])
    np.testing.assert_allclose(wdl_loss(logits, target, sample_weight=w).item(), per.mean().item(), rtol=1e-6)
    w2 = torch.tensor([1.0, 0.25, 1.0])
    expected = ((per * w2).sum() / w2.sum()).item()
    assert wdl_loss(logits, target, sample_weight=w2).item() == pytest.approx(expected, rel=1e-6)
    assert torch.isfinite(wdl_loss(logits, target, sample_weight=torch.zeros(3)))


def _tiny_dataset(root):
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for split, n in (("train", 64), ("val", 32)):
        features = np.full((n, 64), 41600, dtype=np.uint16)
        features[:, :8] = rng.integers(0, 40000, size=(n, 8)).astype(np.uint16)
        wdl = np.eye(3, dtype=np.float32)[rng.integers(0, 3, size=n)]
        pol_idx = rng.integers(0, 1858, size=(n, 4)).astype(np.uint16)
        pol_prob = np.full((n, 4), 0.25, dtype=np.float32)
        np.savez(
            root / f"{split}.npz",
            features=features, feat_len=np.full(n, 8, dtype=np.uint8), wdl=wdl,
            pol_idx=pol_idx, pol_prob=pol_prob, pol_len=np.full(n, 4, dtype=np.uint16),
            domain_id=np.asarray([0] * (n // 2) + [1] * (n - n // 2), dtype=np.uint8),
        )
    (root / "manifest.json").write_text(json.dumps({"revision": "tiny-phase7-test"}))


def test_train_supports_select_metric_class_and_domain_weights(tmp_path):
    data_dir = tmp_path / "data"
    _tiny_dataset(data_dir)
    cfg = {
        "seed": 7,
        "device": "cpu",
        "data": {"out_dir": str(data_dir), "prepared": True},
        "model": {"features": 41601, "H": 8, "H2": 8, "bias_init": 0.25, "init_scale": 0.05, "sparse_grad": False},
        "train": {
            "batch_size": 16, "epochs": 1, "lr": 0.01, "weight_decay": 0.0, "wdl_weight": 1.0,
            "policy_weight": 1.0, "train_policy": True, "grad_clip": 1.0, "amp": False,
            "max_steps": 3, "log_every": 1, "checkpoint_every": 1,
            "select_metric": "wdl", "wdl_class_weights": [1.0, 0.5, 1.0],
            "domain_weights": {"0": 2.0, "1": 1.0}, "out_dir": str(tmp_path / "run"),
        },
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    summary = train(str(cfg_path))
    assert summary["steps"] == 3
    saved = json.loads((tmp_path / "run" / "metrics.json").read_text())
    assert saved["config"]["train"]["select_metric"] == "wdl"
    assert saved["config"]["train"]["wdl_class_weights"] == [1.0, 0.5, 1.0]
    assert saved["config"]["train"]["domain_weights"] == {"0": 2.0, "1": 1.0}
    assert (tmp_path / "run" / "model_export.npz").exists()


def test_train_rejects_unknown_select_metric(tmp_path):
    data_dir = tmp_path / "data"
    _tiny_dataset(data_dir)
    cfg = {
        "seed": 7, "device": "cpu",
        "data": {"out_dir": str(data_dir), "prepared": True},
        "model": {"features": 41601, "H": 8, "H2": 8, "sparse_grad": False},
        "train": {"batch_size": 16, "epochs": 1, "lr": 0.01, "max_steps": 1, "log_every": 1,
                  "train_policy": True, "amp": False, "select_metric": "bogus",
                  "out_dir": str(tmp_path / "run2")},
    }
    cfg_path = tmp_path / "cfg2.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        train(str(cfg_path))


def test_multi_split_overlap_generalises_to_any_split_count():
    from novazero.phase7_gm_data import multi_split_overlap

    assert multi_split_overlap({"a": {"x", "y"}, "b": {"y", "z"}}) == {"y"}
    assert multi_split_overlap({"a": {"x"}, "b": {"y"}, "c": {"x", "y"}}) == {"x", "y"}
    assert multi_split_overlap({"a": {"x"}, "b": {"y"}, "c": {"z"}, "d": set()}) == set()


def test_train_class_weight_length_derived_from_wdl_targets(tmp_path):
    data_dir = tmp_path / "data"
    _tiny_dataset(data_dir)
    cfg = {
        "seed": 7, "device": "cpu",
        "data": {"out_dir": str(data_dir), "prepared": True},
        "model": {"features": 41601, "H": 8, "H2": 8, "sparse_grad": False},
        "train": {"batch_size": 16, "epochs": 1, "lr": 0.01, "max_steps": 1, "log_every": 1,
                  "train_policy": True, "amp": False, "wdl_class_weights": [1.0, 0.5],
                  "out_dir": str(tmp_path / "run3")},
    }
    cfg_path = tmp_path / "cfg3.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        train(str(cfg_path))
