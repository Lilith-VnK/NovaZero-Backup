import json
from pathlib import Path

import numpy as np
import pytest

from novazero import board as B
from novazero import native as N
from novazero.encoding import legal_policy_map
from novazero.hybrid import HybridEngine
from novazero.style import (
    TYPE_NAMES,
    StyleEvaluator,
    position_type_from_fen,
    type_label_board,
    type_label_chess,
)

ROOT = Path(__file__).resolve().parents[1]
PRIMARY = ROOT / "artifacts/rl_smoke/promoted/model_export.npz"
SECOND = ROOT / "artifacts/smoke/model_export.npz"
STYLE = ROOT / "artifacts/phase3/style/style_net.npz"
DATASET = ROOT / "artifacts/phase3/human_dataset.npz"
MANIFEST = ROOT / "artifacts/phase3/human_dataset_manifest.json"
STYLE_METRICS = ROOT / "artifacts/phase3/style/metrics.json"

POSITIONS = [
    B.START_FEN,
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "8/8/4k3/8/8/4K3/4P3/8 w - - 0 40",
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
]


@pytest.fixture(scope="module")
def loaded():
    N.load_model(str(PRIMARY))
    N.load_model_second(str(SECOND))
    yield
    N.clear_model_second()


def _legal_set(fen):
    return set(B.Board(fen).legal_moves())


def test_search_ex_root_moves_and_defaults(loaded):
    fen = POSITIONS[1]
    legal = _legal_set(fen)
    r = N.search_ex(fen, {"max_depth": 2, "tt_bits": 14})
    assert len(r["root_moves"]) == len(legal)
    assert set(r["root_moves"]) == legal
    assert r["best_move"] in legal
    assert r["depth"] >= 1
    assert 0.0 <= r["root_entropy"] <= 1.0
    assert 0.0 <= r["root_disagreement"] <= 1.0
    # best root score matches reported score
    best_idx = r["root_moves"].index(r["best_move"])
    assert r["root_scores"][best_idx] == r["score"]


def test_search_ex_policy_ordering_and_pruning_legal(loaded):
    fen = POSITIONS[2]
    legal = _legal_set(fen)
    for cfg in [
        {"max_depth": 3, "policy_ordering": True},
        {"max_depth": 3, "policy_ordering": True, "policy_topk": 4,
         "policy_prune_min_depth": 2, "policy_prune_max_ply": 4},
    ]:
        cfg.update({"tt_bits": 14, "refine_root_moves": 4, "root_refine_margin": 100})
        r = N.search_ex(fen, cfg)
        assert r["best_move"] in legal
        idx = r["root_moves"].index(r["best_move"])
        assert r["root_scores"][idx] == r["score"]
        assert r["nodes"] > 0 and r["elapsed"] > 0


def test_uncertainty_extension_and_verification(loaded):
    fen = POSITIONS[0]
    base = N.search_ex(fen, {"max_depth": 2, "tt_bits": 14})
    assert base["verify_extra"] == 0
    verified = N.search_ex(fen, {
        "max_depth": 2, "tt_bits": 14, "verify_enabled": True,
        "verify_extra_depth": 2, "verify_entropy_thresh": 0.0,
        "verify_disagreement_thresh": 0.0,
    })
    assert verified["verify_extra"] == 2
    assert verified["depth"] >= base["depth"] + 1
    assert 0.0 <= verified["root_uncertainty"] <= 1.0
    ext = N.search_ex(fen, {
        "max_depth": 3, "tt_bits": 14, "uncertainty_ext": True,
        "entropy_thresh": 0.0, "uncertainty_max_ext": 1, "uncertainty_max_ply": 8,
    })
    base3 = N.search_ex(fen, {"max_depth": 3, "tt_bits": 14})
    assert ext["best_move"] in _legal_set(fen)
    assert ext["nodes"] >= base3["nodes"]


def test_ensemble_disagreement(loaded):
    values = []
    for fen in POSITIONS:
        u = N.uncertainty_fen(fen)
        assert 0.0 <= u["entropy"] <= 1.0
        assert 0.0 <= u["disagreement"] <= 1.0
        assert abs(float(u["wdl"].sum()) - 1.0) < 1e-3
        values.append(u["disagreement"])
    assert max(values) > 0.0


def test_gumbel_and_puct_root_search(loaded):
    fen = POSITIONS[2]
    legal = _legal_set(fen)
    r_g = N.gumbel_search(fen, mode=1, top_k=5, sims=24, seed=7)
    r_p = N.gumbel_search(fen, mode=0, top_k=5, sims=24, seed=7)
    r_g2 = N.gumbel_search(fen, mode=1, top_k=5, sims=24, seed=7)
    for r in (r_g, r_p):
        assert r["best_move"] in legal
        assert r["n_candidates"] == len(legal)
        assert set(r["moves"]) == legal
        assert abs(sum(r["priors"]) - 1.0) < 1e-3
        assert 0.0 <= r["root_entropy"] <= 1.0
        assert r["sims_used"] <= 24
    assert r_g["best_move"] == r_g2["best_move"]
    assert sum(r_p["visit_probs"]) == pytest.approx(1.0, abs=1e-5)
    # Gumbel only simulates the top-k candidates
    assert sum(1 for v in r_g["visit_probs"] if v > 0) <= 5


def test_position_type_helpers_consistent():
    import chess

    for fen in POSITIONS:
        label = type_label_board(B.Board(fen))
        assert type_label_chess(chess.Board(fen)) == label
        assert position_type_from_fen(fen) == label
        assert 0 <= label < len(TYPE_NAMES)


def test_style_evaluator_policy_and_type(loaded):
    ev = StyleEvaluator(str(STYLE))
    for fen in POSITIONS:
        bd = B.Board(fen)
        probs = ev.human_policy(bd)
        legal = set(legal_policy_map(bd).values())
        assert set(probs) == legal
        assert sum(probs.values()) == pytest.approx(1.0, abs=1e-5)
        assert all(0.0 <= p <= 1.0 for p in probs.values())
        idx, name, tp = ev.position_type(bd)
        assert name == TYPE_NAMES[idx]
        assert tp.sum() == pytest.approx(1.0, abs=1e-4)


def test_human_dataset_manifest():
    m = json.loads(MANIFEST.read_text())
    assert m["license"] == "CC0-1.0"
    assert m["positions"] > 0 and m["games"] > 0
    d = np.load(DATASET)
    assert d["feats"].shape[0] == len(d["move_idx"]) == len(d["fens"])
    assert len(d["legal_offsets"]) == len(d["move_idx"]) + 1
    assert set(np.unique(d["split_id"])).issubset({0, 1, 2})
    # game grouping: no game id appears in more than one split
    pairs = {}
    for gid, sid in zip(d["game_id"].tolist(), d["split_id"].tolist()):
        pairs.setdefault(gid, set()).add(sid)
    assert all(len(s) == 1 for s in pairs.values())


def test_style_metrics_and_judged_relevance():
    sm = json.loads(STYLE_METRICS.read_text())
    assert sm["test"]["policy_recall_at_5"] > sm["test"]["policy_top1"]
    assert sm["test"]["type_accuracy"] > 0.5
    # A larger model should be better than chance on held-out human moves.
    assert sm["test"]["policy_top1"] > 0.1


def test_hybrid_margin_guarantee_and_explanation(loaded):
    for margin in (10, 40):
        eng = HybridEngine(str(PRIMARY), str(STYLE), str(SECOND),
                           search_config={"max_depth": 2, "tt_bits": 14},
                           objective_margin_cp=margin, style_weight=1.0,
                           risk_aversion=0.5, refine_root_moves=32)
        for fen in POSITIONS[:3]:
            bd = B.Board(fen)
            r = eng.analyze(bd)
            assert r["move"] in set(bd.legal_moves())
            assert r["objective_loss_cp"] <= margin
            assert all(c["within_margin"] for c in r["candidates"])
            assert r["explanation"].startswith(r["uci"])
            assert r["type_name"] in TYPE_NAMES
            assert len(r["candidates"]) >= 1
            obj_only = HybridEngine(str(PRIMARY), str(STYLE), str(SECOND),
                                    search_config={"max_depth": 2, "tt_bits": 14},
                                    objective_margin_cp=margin, style_weight=0.0,
                                    risk_aversion=0.0, refine_root_moves=32)
            ro = obj_only.analyze(bd)
            assert ro["objective_loss_cp"] <= margin


INDEX_DB = ROOT / "artifacts/phase3/human_index.sqlite"


def test_position_index_artifact_and_cursor_pagination():
    from novazero import position_index as PI

    d = np.load(DATASET)
    stats = PI.index_stats(str(INDEX_DB))
    assert stats["positions"] == len(d["move_idx"])
    assert stats["games"] == len(np.unique(d["game_id"]))
    # update on the already-complete index is an idempotent no-op
    r = PI.update_index(str(DATASET), str(INDEX_DB))
    assert r["updated_games"] == 0 and r["updated_positions"] == 0
    # keyset cursor pagination over a filtered ranked query
    seen = set()
    total = 0
    cursor = None
    pages = 0
    while True:
        res = PI.search_human_moves(str(INDEX_DB), type_label=4, cursor=cursor, limit=50)
        for item in res["results"]:
            assert item["move_idx"] not in seen
            seen.add(item["move_idx"])
            total += item["count"]
        pages += 1
        cursor = res["next_cursor"]
        if cursor is None:
            break
    assert pages > 1
    assert total == stats["by_type"][4]
    # ranking is monotone by count desc within each page
    res = PI.search_human_moves(str(INDEX_DB), type_label=0, ply_min=0, ply_max=40, limit=10)
    counts = [x["count"] for x in res["results"]]
    assert counts == sorted(counts, reverse=True)
    assert res["total_positions"] > 0


def test_position_index_incremental_updates(tmp_path):
    from novazero import position_index as PI

    d = np.load(DATASET)
    games = np.unique(d["game_id"])
    g_a = games[:3]
    g_b = games[3:6]
    parts = []
    for k, gs in enumerate((g_a, g_b)):
        mask = np.isin(d["game_id"], gs)
        p = tmp_path / f"part{k}.npz"
        np.savez(
            p,
            game_id=d["game_id"][mask],
            ply=d["ply"][mask],
            type_label=d["type_label"][mask],
            move_idx=d["move_idx"][mask],
        )
        parts.append((p, int(mask.sum()), len(gs)))
    db = tmp_path / "idx.sqlite"
    r1 = PI.update_index(str(parts[0][0]), str(db))
    assert r1["updated_games"] == parts[0][2]
    assert r1["total_positions"] == parts[0][1]
    r1b = PI.update_index(str(parts[0][0]), str(db))
    assert r1b["updated_games"] == 0 and r1b["total_positions"] == parts[0][1]
    r2 = PI.update_index(str(parts[1][0]), str(db))
    assert r2["updated_games"] == parts[1][2]
    assert r2["total_positions"] == parts[0][1] + parts[1][1]
    r2b = PI.update_index(str(parts[1][0]), str(db))
    assert r2b["updated_games"] == 0
    q = PI.search_human_moves(str(db), limit=5)
    assert q["total_positions"] == parts[0][1] + parts[1][1]
    assert len(q["results"]) > 0
