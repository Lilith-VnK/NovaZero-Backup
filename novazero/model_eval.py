"""Numpy inference adapter: exported NNUE-style model inside the searcher."""

from __future__ import annotations

import math

import numpy as np

from . import board as B
from .encoding import legal_policy_map
from .phase_signal import (MAX_MATERIAL, expert_id, material_points_from_fen)
from .features import NUM_FEATURES_V2_PADDED, extract_features, extract_features_v2


class ModelEvaluator:
    def __init__(self, weights_path: str):
        z = np.load(weights_path)
        self.emb = z["emb"].astype(np.float32)
        self.b0 = z["b0"].astype(np.float32)
        self.w1 = z["w1"].astype(np.float32)
        self.b1 = z["b1"].astype(np.float32)
        if "w_wdl" in z.files:
            self.wdl_experts = 1
            self.w_wdl = [z["w_wdl"].astype(np.float32)]
            self.b_wdl = [z["b_wdl"].astype(np.float32)]
        else:
            self.wdl_experts = 0
            self.w_wdl = []
            self.b_wdl = []
            e = 0
            while f"w_wdl_{e}" in z.files:
                self.w_wdl.append(z[f"w_wdl_{e}"].astype(np.float32))
                self.b_wdl.append(z[f"b_wdl_{e}"].astype(np.float32))
                e += 1
            self.wdl_experts = len(self.w_wdl)
        self.gated = "w_gate_0" in z.files
        if self.gated:
            self.w_gate0 = z["w_gate_0"].astype(np.float32)
            self.b_gate0 = z["b_gate_0"].astype(np.float32)
            self.w_gate2 = z["w_gate_2"].astype(np.float32)
            self.b_gate2 = z["b_gate_2"].astype(np.float32)
        self.w_pol = z["w_pol"].astype(np.float32)
        self.b_pol = z["b_pol"].astype(np.float32)
        self.policy_enabled = True
        self.feature_version = 2 if self.emb.shape[0] >= NUM_FEATURES_V2_PADDED - 1 else 1
        self._cache: dict[int, tuple] = {}

    def forward_features_raw(self, feats: list[int], material: int | None = None):
        limit = self.emb.shape[0] - 1
        valid = [f for f in feats if 0 <= f < limit]
        z = (self.emb[valid].sum(axis=0) if valid else np.zeros(self.b0.shape, dtype=np.float32)) + self.b0
        np.clip(z, 0.0, 1.0, out=z)
        h = z @ self.w1 + self.b1
        np.clip(h, 0.0, 1.0, out=h)
        if self.wdl_experts == 1:
            wdl_logits = h @ self.w_wdl[0] + self.b_wdl[0]
        elif self.gated and material is not None:
            idx = expert_id(material, self.wdl_experts)
            if idx < 2:
                gfeat = 2.0 * float(material) / MAX_MATERIAL - 1.0
                gpre = np.maximum(gfeat * self.w_gate0[:, 0] + self.b_gate0, 0.0)
                g = 1.0 / (1.0 + math.exp(-float((self.w_gate2 @ gpre + self.b_gate2)[0])))
                wdl_logits = g * (h @ self.w_wdl[0] + self.b_wdl[0]) \
                    + (1.0 - g) * (h @ self.w_wdl[1] + self.b_wdl[1])
            else:
                wdl_logits = h @ self.w_wdl[idx] + self.b_wdl[idx]
        else:
            idx = expert_id(material, self.wdl_experts) if material is not None else 0
            wdl_logits = h @ self.w_wdl[idx] + self.b_wdl[idx]
        pol_logits = h @ self.w_pol + self.b_pol
        return wdl_logits, pol_logits

    def forward_features(self, feats: list[int], material: int | None = None):
        wdl_logits, pol_logits = self.forward_features_raw(feats, material=material)
        return _softmax(wdl_logits), pol_logits

    def _forward_board(self, bd: B.Board):
        key = bd.zobrist()
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        feats = extract_features_v2(bd) if self.feature_version == 2 else extract_features(bd)
        material = material_points_from_fen(bd.fen()) if self.wdl_experts > 1 else None
        out = self.forward_features(feats, material=material)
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
