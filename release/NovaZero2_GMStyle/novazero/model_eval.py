"""Numpy inference adapter: exported NNUE-style model inside the searcher."""

from __future__ import annotations

import math

import numpy as np

from . import board as B
from .encoding import legal_policy_map
from .features import NUM_FEATURES_V2_PADDED, extract_features, extract_features_v2


class ModelEvaluator:
    def __init__(self, weights_path: str):
        z = np.load(weights_path)
        self.emb = z["emb"].astype(np.float32)
        self.b0 = z["b0"].astype(np.float32)
        self.w1 = z["w1"].astype(np.float32)
        self.b1 = z["b1"].astype(np.float32)
        self.w_wdl = z["w_wdl"].astype(np.float32)
        self.b_wdl = z["b_wdl"].astype(np.float32)
        self.w_pol = z["w_pol"].astype(np.float32)
        self.b_pol = z["b_pol"].astype(np.float32)
        self.policy_enabled = True
        self.feature_version = 2 if self.emb.shape[0] >= NUM_FEATURES_V2_PADDED - 1 else 1
        self._cache: dict[int, tuple] = {}

    def forward_features(self, feats: list[int]):
        z = self.emb[feats].sum(axis=0) + self.b0
        np.clip(z, 0.0, 1.0, out=z)
        h = z @ self.w1 + self.b1
        np.clip(h, 0.0, 1.0, out=h)
        wdl_logits = h @ self.w_wdl + self.b_wdl
        wdl = _softmax(wdl_logits)
        pol_logits = h @ self.w_pol + self.b_pol
        return wdl, pol_logits

    def _forward_board(self, bd: B.Board):
        key = bd.zobrist()
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        feats = extract_features_v2(bd) if self.feature_version == 2 else extract_features(bd)
        out = self.forward_features(feats)
        if len(self._cache) > 50000:
            self._cache.clear()
        self._cache[key] = out
        return out

    def wdl(self, bd: B.Board) -> np.ndarray:
        wdl, _ = self._forward_board(bd)
        return wdl

    def cp(self, bd: B.Board) -> float:
        wdl = self.wdl(bd)
        e = float(wdl[0] + 0.5 * wdl[1])
        e = min(max(e, 0.002), 0.998)
        return 400.0 * math.log10(e / (1.0 - e))

    def policy(self, bd: B.Board) -> dict[int, float]:
        _, logits = self._forward_board(bd)
        pmap = legal_policy_map(bd)
        vals = np.array([logits[i] for i in pmap], dtype=np.float64)
        vals -= vals.max()
        p = np.exp(vals)
        p /= p.sum()
        return {m: float(pr) for (_, m), pr in zip(sorted(pmap.items()), p)}


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()
