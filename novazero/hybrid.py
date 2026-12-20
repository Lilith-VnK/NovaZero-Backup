"""Hybrid engine: native hybrid search + style/condition heads + risk-aware move selection.

Objective play is guaranteed by a hard margin: only moves whose verified objective score is
within `objective_margin_cp` of the best root score may be chosen; style and risk only break
ties inside that band. If the selected move fails the margin verification, the best move is used.
"""

from __future__ import annotations

import math

import numpy as np

from . import board as B
from . import native as N
from .style import NUM_TYPES, StyleEvaluator, TYPE_NAMES

DEFAULT_TYPE_STYLE_SCALE = {
    "opening": 1.0,
    "middlegame_quiet": 1.0,
    "middlegame_tactical": 0.5,
    "endgame_quiet": 1.0,
    "endgame_tactical": 0.5,
}
DEFAULT_TYPE_RISK_SCALE = {
    "opening": 1.0,
    "middlegame_quiet": 1.0,
    "middlegame_tactical": 1.5,
    "endgame_quiet": 1.0,
    "endgame_tactical": 1.5,
}


def child_fen(bd: B.Board, move: int) -> str:
    c = bd.copy()
    c.make_move(move)
    return c.fen()


class HybridEngine:
    def __init__(self, model_path: str, style_path: str | None = None,
                 second_model_path: str | None = None, search_config: dict | None = None,
                 objective_margin_cp: int = 40, style_weight: float = 1.0,
                 risk_aversion: float = 0.5, refine_root_moves: int = 64,
                 type_style_scale: dict | None = None, type_risk_scale: dict | None = None,
                 verify_time_limit: float = 0.0):
        N.load_model(model_path)
        if second_model_path:
            N.load_model_second(second_model_path)
        self.style = StyleEvaluator(style_path) if style_path else None
        self.search_config = dict(search_config or {})
        self.objective_margin_cp = int(objective_margin_cp)
        self.style_weight = float(style_weight)
        self.risk_aversion = float(risk_aversion)
        self.refine_root_moves = int(refine_root_moves)
        self.verify_time_limit = float(verify_time_limit)
        self.type_style_scale = dict(DEFAULT_TYPE_STYLE_SCALE if type_style_scale is None else type_style_scale)
        self.type_risk_scale = dict(DEFAULT_TYPE_RISK_SCALE if type_risk_scale is None else type_risk_scale)
        self.last_analysis = None

    def set_style(self, style_path: str | None) -> None:
        if not style_path:
            self.style = None
        elif self.style is None:
            self.style = StyleEvaluator(style_path)

    def _config(self) -> dict:
        cfg = dict(self.search_config)
        cfg.setdefault("refine_root_moves", self.refine_root_moves)
        cfg.setdefault("root_refine_margin", max(self.objective_margin_cp, 0) + 1)
        return cfg

    def _exact_move_score(self, bd: B.Board, move: int, depth: int) -> int | None:
        if depth <= 0:
            return None
        fen = child_fen(bd, move)
        if depth == 1:
            _, cp = N.eval_fen(fen)
            return -int(round(cp))
        cfg = dict(self.search_config)
        cfg.pop("refine_root_moves", None)
        cfg.pop("root_refine_margin", None)
        cfg["max_depth"] = depth - 1
        cfg["time_limit"] = float(self.verify_time_limit)
        cfg["node_limit"] = 0
        res = N.search_ex(fen, cfg)
        return -int(res["score"])

    def analyze(self, bd: B.Board) -> dict:
        fen = bd.fen()
        info = N.search_ex(fen, self._config())
        best_score = int(info["score"])
        best_move = int(info["best_move"])
        depth = int(info["depth"])
        margin = self.objective_margin_cp

        if self.style is not None:
            type_idx, type_name, type_probs = self.style.position_type(bd)
            human_probs = self.style.human_policy(bd)
        else:
            type_idx, type_name = 0, TYPE_NAMES[0]
            type_probs = np.zeros(NUM_TYPES, dtype=np.float32)
            type_probs[0] = 1.0
            human_probs = {}

        style_scale = float(self.type_style_scale.get(type_name, 1.0))
        risk_scale = float(self.type_risk_scale.get(type_name, 1.0))

        if self.style is None and margin <= 0:
            uci = B.move_uci(best_move)
            result = {
                "move": best_move, "uci": uci, "score": best_score,
                "verified_score": best_score, "best_move": best_move, "best_score": best_score,
                "objective_margin_cp": 0, "objective_loss_cp": 0, "fallback": False,
                "type_idx": int(type_idx), "type_name": type_name,
                "type_probs": [float(x) for x in type_probs], "search": info,
                "candidates": [{"move": best_move, "score": best_score, "uci": uci,
                                "objective_delta": 0, "within_margin": True,
                                "style_prob": 0.0, "risk": 0.0, "combined": 0.0}],
                "explanation": (f"{uci} (objective {best_score}cp; objective-only; "
                                f"depth={depth}; nodes={int(info['nodes'])})"),
            }
            self.last_analysis = result
            return result

        # Candidate moves within the objective margin (exact scores where refined).
        root_moves = info["root_moves"]
        root_scores = info["root_scores"]
        seen = set()
        candidates = []
        for m, s in zip(root_moves, root_scores):
            if m in seen:
                continue
            seen.add(m)
            if s >= best_score - margin:
                candidates.append({"move": m, "score": int(s)})
        if not any(c["move"] == best_move for c in candidates):
            candidates.append({"move": best_move, "score": best_score})

        eps = 1e-9
        for c in candidates:
            m = c["move"]
            sp = float(human_probs.get(m, 0.0))
            unc = N.uncertainty_fen(child_fen(bd, m))
            ent = float(unc["entropy"])
            dis = float(unc["disagreement"])
            # WDL entropy is near-saturated on this evaluator; ensemble disagreement is
            # scaled to the same 0..1 range before blending.
            c["risk_raw"] = 0.2 * ent + 0.8 * min(1.0, dis * 10.0)
            c["uci"] = B.move_uci(m)
            c["objective_delta"] = best_score - c["score"]
            c["within_margin"] = bool(c["objective_delta"] <= margin)
            c["style_prob"] = sp
            c["entropy"] = ent
            c["disagreement"] = dis
        risks = [c["risk_raw"] for c in candidates]
        rmin, rmax = min(risks), max(risks)
        span = rmax - rmin
        for c in candidates:
            risk_norm = (c["risk_raw"] - rmin) / span if span > 1e-6 else 0.0
            c["risk"] = risk_norm
            style_term = math.log(c["style_prob"] + eps) if self.style is not None else 0.0
            c["combined"] = (style_scale * self.style_weight * style_term
                             - risk_scale * self.risk_aversion * risk_norm
                             + 1e-6 * c["score"])
        candidates.sort(key=lambda c: c["combined"], reverse=True)
        chosen = candidates[0]
        verified_score = self._exact_move_score(bd, chosen["move"], depth)
        fallback = False
        if verified_score is not None:
            verified_loss = best_score - verified_score
            if verified_loss > margin:
                fallback = True
                chosen = next((c for c in candidates if c["move"] == best_move), candidates[0])
                verified_score = self._exact_move_score(bd, chosen["move"], depth)
            else:
                chosen["score"] = verified_score
                chosen["objective_delta"] = verified_loss
        objective_loss = max(0, best_score - int(verified_score if verified_score is not None else chosen["score"]))
        explanation = (
            f"{chosen['uci']} (objective {chosen['score']} vs best {best_score}, loss {objective_loss}cp "
            f"<= margin {margin}cp; type={type_name}; human-GM prob={chosen['style_prob']:.3f}; "
            f"risk={chosen['risk']:.3f}; style_scale={style_scale:.2f}, risk_scale={risk_scale:.2f}"
            + ("; fallback=best" if fallback else "") + ")"
        )
        result = {
            "move": int(chosen["move"]),
            "uci": chosen["uci"],
            "score": int(chosen["score"]),
            "verified_score": None if verified_score is None else int(verified_score),
            "best_move": best_move,
            "best_score": best_score,
            "objective_margin_cp": margin,
            "objective_loss_cp": int(objective_loss),
            "fallback": fallback,
            "type_idx": int(type_idx),
            "type_name": type_name,
            "type_probs": [float(x) for x in type_probs],
            "search": info,
            "candidates": candidates,
            "explanation": explanation,
        }
        self.last_analysis = result
        return result

    def choose(self, bd: B.Board) -> int:
        return int(self.analyze(bd)["move"])

    def __call__(self, bd: B.Board) -> int:
        return self.choose(bd)
