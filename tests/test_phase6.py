import random

import chess
import pytest

from novazero import board as B
from novazero.uci import UCIEngine, _play_uci_moves

DIVERSE_FENS = [
    B.START_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
    "4k3/8/8/8/8/8/p7/4K3 b - - 0 1",
    "8/8/8/8/8/8/6k1/4K2R w K - 0 1",
    "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
    "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
]


def _assert_parity(fen, plies, seed):
    rng = random.Random(seed)
    bd = B.Board(fen)
    cb = chess.Board(fen)
    for ply in range(plies):
        ours = {B.move_uci(m) for m in bd.legal_moves()}
        theirs = {m.uci() for m in cb.legal_moves}
        assert ours == theirs, f"{fen} ply {ply}: {ours ^ theirs}"
        assert bd.fen() == cb.fen()
        if not ours:
            break
        u = rng.choice(sorted(ours))
        bd.make_uci(u)
        cb.push_uci(u)


@pytest.mark.parametrize("fen", DIVERSE_FENS)
def test_diverse_legal_positions_match_python_chess(fen):
    _assert_parity(fen, 35, seed=hash(fen) & 0xFFFF)
    cb = chess.Board(fen)
    ours = {B.move_uci(m) for m in B.Board(fen).legal_moves()}
    assert ours == {m.uci() for m in cb.legal_moves}


def test_castling_rights_track_e1_e8_home_squares():
    for fen in [
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    ]:
        bd = B.Board(fen)
        cb = chess.Board(fen)
        for uci in sorted(m.uci() for m in cb.legal_moves):
            b2 = B.Board(fen)
            c2 = chess.Board(fen)
            b2.make_uci(uci)
            c2.push_uci(uci)
            assert b2.fen() == c2.fen(), uci
            assert b2.castling == (
                (B.WK if c2.has_kingside_castling_rights(chess.WHITE) else 0)
                | (B.WQ if c2.has_queenside_castling_rights(chess.WHITE) else 0)
                | (B.BK if c2.has_kingside_castling_rights(chess.BLACK) else 0)
                | (B.BQ if c2.has_queenside_castling_rights(chess.BLACK) else 0)
            ), uci


@pytest.mark.parametrize("fen,aliases,canonical", [
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", ["e1g1", "e1h1"], "e1g1"),
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", ["e1c1", "e1a1"], "e1c1"),
    ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", ["e8g8", "e8h8"], "e8g8"),
    ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", ["e8c8", "e8a8"], "e8c8"),
])
def test_uci_castling_aliases(fen, aliases, canonical):
    bd = B.Board(fen)
    moves = {B.uci_to_move(a, bd) for a in aliases}
    assert len(moves) == 1
    assert B.move_uci(moves.pop()) == canonical


def test_uci_promotion_suffix_variants():
    fen = "4k3/P7/8/8/8/8/8/4K3 w - - 0 1"
    bd = B.Board(fen)
    for suffix in ("q", "r", "b", "n"):
        low = B.uci_to_move(f"a7a8{suffix}", bd)
        up = B.uci_to_move(f"a7a8{suffix.upper()}", bd)
        assert low == up
        assert low in bd.legal_moves()
        c = B.Board(fen)
        c.make_uci(f"a7a8{suffix}")
        assert c.piece_at(B.parse_sq("a8")) == B.PIECE_CHARS.index(suffix.upper())
    with pytest.raises(ValueError):
        B.uci_to_move("a7a8k", bd)
    with pytest.raises(ValueError):
        B.uci_to_move("a7a8x", bd)
    with pytest.raises(ValueError):
        B.uci_to_move("a7a", bd)
    with pytest.raises(ValueError):
        B.uci_to_move("a7i8q", bd)
    with pytest.raises(ValueError):
        B.uci_to_move("e2e4x", B.Board())


def test_uci_en_passant_and_uci_engine_position():
    fen = "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3"
    bd = B.Board(fen)
    mv = B.uci_to_move("e5f6", bd)
    assert mv in bd.legal_moves()
    bd.make_move(mv)
    cb = chess.Board(fen)
    cb.push_uci("e5f6")
    assert bd.fen() == cb.fen()

    eng = object.__new__(UCIEngine)
    eng.board = B.Board()
    eng._position(["startpos", "moves", "e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"])
    cb = chess.Board()
    for u in ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"]:
        cb.push_uci(u)
    assert eng.board.fen() == cb.fen()

    eng._position(["fen", *"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1".split(), "moves", "e1h1"])
    cb = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    cb.push_uci("e1g1")
    assert eng.board.fen() == cb.fen()

    eng._position(["fen", *"4k3/P7/8/8/8/8/8/4K3 w - - 0 1".split(), "moves", "a7a8n"])
    cb = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    cb.push_uci("a7a8n")
    assert eng.board.fen() == cb.fen()

    eng._position(["fen", *fen.split(), "moves", "e5f6"])
    cb = chess.Board(fen)
    cb.push_uci("e5f6")
    assert eng.board.fen() == cb.fen()

    bd2 = B.Board()
    _play_uci_moves(bd2, ["e2e4", "e7e5", "g1f3"])
    cb2 = chess.Board()
    for u in ["e2e4", "e7e5", "g1f3"]:
        cb2.push_uci(u)
    assert bd2.fen() == cb2.fen()
    _play_uci_moves(bd2, ["e2e9", "b8c6"])
    assert bd2.fen() == cb2.fen()


def test_uci_budget_edge_cases():
    eng = object.__new__(UCIEngine)
    eng.board = B.Board()
    eng.move_overhead_ms = 5.0
    eng.movetime_ms = 0.0
    assert eng._budget(["depth", "4"]) == (None, 4, None, False)
    assert eng._budget(["nodes", "500", "depth", "3"]) == (None, 3, 500, False)
    budget, depth, nodes, infinite = eng._budget(["movetime", "1000"])
    assert abs(budget - 0.995) < 1e-9 and depth is None and nodes is None and not infinite
    budget, depth, nodes, infinite = eng._budget(
        ["wtime", "60000", "btime", "60000", "winc", "1000", "binc", "1000", "movestogo", "20"]
    )
    assert 3.0 < budget < 3.5 and depth is None and nodes is None and not infinite
    budget, depth, nodes, infinite = eng._budget(["wtime", "1000", "btime", "1000"])
    assert budget >= 0.001 and infinite is False


def test_train_checkpoint_resume_and_seed_reproducibility(tmp_path):
    import yaml
    import numpy as np
    from novazero.train import train

    base_train = {
        "batch_size": 128, "epochs": 1, "lr": 1e-3, "weight_decay": 0.0,
        "wdl_weight": 1.0, "policy_weight": 1.0, "train_policy": True,
        "grad_clip": 1.0, "amp": False, "max_steps": 4, "log_every": 4,
        "checkpoint_every": 1, "warmup_frac": 0.0,
    }
    base = {
        "seed": 7, "device": "cpu", "num_threads": 2,
        "data": {"out_dir": "artifacts/phase5/data_gm_v4", "prepared": True},
        "model": {"features": 41601, "H": 16, "H2": 16},
    }

    def run(name, train_overrides):
        cfg = {**base, "train": {**base_train, **train_overrides, "out_dir": str(tmp_path / name)}}
        p = tmp_path / f"{name}.yaml"
        p.write_text(yaml.safe_dump(cfg))
        return train(str(p))

    cont = run("cont", {})
    cont2 = run("cont2", {})
    first = run("first", {"max_steps": 2})
    resumed = run("resumed", {"resume_from": str(tmp_path / "first" / "checkpoint_step.pt")})

    a = np.load(cont["export_path"])
    for other in (cont2, resumed):
        b = np.load(other["export_path"])
        assert set(a.files) == set(b.files)
        for k in a.files:
            np.testing.assert_allclose(a[k], b[k], atol=1e-6, rtol=0)
    assert cont["final_val"]["wdl_logloss"] == resumed["final_val"]["wdl_logloss"]
    assert first["steps"] == 2 and resumed["steps"] == 4
    assert resumed["resumed_from"] == str(tmp_path / "first" / "checkpoint_step.pt")


def test_time_control_normalization_classes():
    from novazero.gm_broadcast_data import normalize_time_control

    assert normalize_time_control("40/5400+30:1800+30", "")[0] == "classical"
    assert normalize_time_control("900+10", "")[0] == "rapid"
    assert normalize_time_control("3+2", "")[0] == "blitz"
    assert normalize_time_control("1.30 + 30 sec increment", "")[0] == "bullet"
    assert normalize_time_control("", "FIDE World Blitz Championship") == ("blitz", "event_keyword")
    assert normalize_time_control(None, "Open tournament") == ("unspecified", "none")


def test_union_builder_removes_eval_clusters_and_duplicate_fens(tmp_path):
    import numpy as np
    from novazero.phase6_union_data import build

    def make_split(path, fens, seed):
        n = len(fens)
        rng = np.random.default_rng(seed)
        np.savez(
            path,
            features=rng.integers(0, 10, size=(n, 4)).astype(np.int16),
            feat_len=np.full(n, 2, dtype=np.int64),
            wdl=np.eye(3, dtype=np.float32)[rng.integers(0, 3, size=n)],
            pol_idx=np.zeros((n, 2), dtype=np.int32),
            pol_prob=np.ones((n, 2), dtype=np.float32) / 2,
            pol_len=np.full(n, 2, dtype=np.int64),
            fens=np.asarray(fens, dtype="U80"),
            side=np.zeros(n, dtype=np.int8),
            ply=np.zeros(n, dtype=np.int16),
            game_hash=np.arange(n, dtype=np.uint64) + seed * 100,
        )

    v4, gm = tmp_path / "v4", tmp_path / "gm"
    v4.mkdir(), gm.mkdir()
    (v4 / "manifest.json").write_text("{}")
    (gm / "manifest.json").write_text("{}")
    make_split(v4 / "train.npz", ["8/8/8/8/8/8/8/K6k w - - 0 1", "8/8/8/8/8/8/8/K6k b - - 0 1"], 1)
    make_split(v4 / "val.npz", ["8/8/8/8/8/8/7k/K7 w - - 0 1"], 2)
    make_split(v4 / "test.npz", ["8/8/8/8/8/8/6k1/K7 w - - 0 1"], 3)
    make_split(gm / "train.npz", [
        "8/8/8/8/8/8/8/K6k w - - 0 1",  # duplicate FEN from v4 train -> dropped
        "8/8/8/8/8/8/8/K6k b - - 0 1",  # duplicate FEN from v4 train -> dropped
        "8/8/8/8/8/8/7k/K7 w - - 5 12",  # same cluster as v4 val -> dropped
        "8/8/8/8/8/8/6k1/K7 w - - 3 9",  # same cluster as v4 test -> dropped
        "8/8/8/8/8/8/3k4/K7 w - - 0 1",  # clean gm row -> kept
    ], 4)
    make_split(gm / "val.npz", ["8/8/8/8/8/8/2k5/K7 w - - 0 1"], 5)
    make_split(gm / "test.npz", ["8/8/8/8/8/8/k7/K7 w - - 0 1"], 6)

    manifest = build({
        "revision": "unit-test-union", "v4_dir": str(v4), "gm_dir": str(gm),
        "out_dir": str(tmp_path / "union"),
    })
    assert manifest["counts"]["union_train"] == 3
    assert manifest["counts"]["gm_train_dropped_duplicate_fen"] == 2
    assert manifest["counts"]["gm_train_dropped_blocked_cluster"] == 2
    assert manifest["counts"]["union_val"] == 2
    assert manifest["clean"] is True


def test_style_and_model_eval_mask_out_of_range_legacy_features(tmp_path):
    import numpy as np
    from novazero.encoding import NUM_POLICY
    from novazero.features import NUM_FEATURES, extract_features
    from novazero.model_eval import ModelEvaluator
    from novazero.style import StyleEvaluator

    fen = "7K/8/8/8/8/8/8/1q5k w - - 0 1"
    bd = B.Board(fen)
    feats = extract_features(bd)
    assert any(f >= NUM_FEATURES for f in feats)
    valid = [f for f in feats if f < NUM_FEATURES]
    rng = np.random.default_rng(0)

    style_path = tmp_path / "style.npz"
    np.savez(
        style_path,
        emb=rng.normal(size=(NUM_FEATURES + 1, 4)).astype(np.float32),
        b0=rng.normal(size=4).astype(np.float32),
        w1=rng.normal(size=(4, 4)).astype(np.float32),
        b1=rng.normal(size=4).astype(np.float32),
        w_type=rng.normal(size=(4, 5)).astype(np.float32),
        b_type=rng.normal(size=5).astype(np.float32),
        w_pol=rng.normal(size=(4, NUM_POLICY)).astype(np.float32),
        b_pol=rng.normal(size=NUM_POLICY).astype(np.float32),
    )
    style = StyleEvaluator(str(style_path))
    probs = style.position_type(bd)[2]
    assert probs.shape == (5,) and abs(float(probs.sum()) - 1.0) < 1e-6
    p_full, lg_full = style.forward_features(feats)
    p_valid, lg_valid = style.forward_features(valid)
    np.testing.assert_allclose(p_full, p_valid)
    np.testing.assert_allclose(lg_full, lg_valid)

    model_path = tmp_path / "model.npz"
    np.savez(
        model_path,
        emb=rng.normal(size=(NUM_FEATURES + 1, 4)).astype(np.float32),
        b0=rng.normal(size=4).astype(np.float32),
        w1=rng.normal(size=(4, 4)).astype(np.float32),
        b1=rng.normal(size=4).astype(np.float32),
        w_wdl=rng.normal(size=(4, 3)).astype(np.float32),
        b_wdl=rng.normal(size=3).astype(np.float32),
        w_pol=rng.normal(size=(4, NUM_POLICY)).astype(np.float32),
        b_pol=rng.normal(size=NUM_POLICY).astype(np.float32),
    )
    ev = ModelEvaluator(str(model_path))
    assert ev.feature_version == 1
    w_full, pol_full = ev.forward_features(feats)
    w_valid, pol_valid = ev.forward_features(valid)
    np.testing.assert_allclose(w_full, w_valid)
    np.testing.assert_allclose(pol_full, pol_valid)
    assert abs(float(ev.wdl(bd).sum()) - 1.0) < 1e-6


def test_build_data_card_supports_union_and_legacy_manifests(tmp_path):
    import json
    from novazero.train import build_data_card

    union_dir = tmp_path / "union"
    union_dir.mkdir()
    union_manifest = {
        "revision": "nova-union-v3",
        "counts": {"union_train": 10},
        "v4_dir": "artifacts/phase5/data_gm_v4",
        "gm_dir": "artifacts/phase6/gm_broadcast_v3",
        "splits": {"train": 10},
    }
    (union_dir / "manifest.json").write_text(json.dumps(union_manifest))
    card = build_data_card(union_manifest, str(union_dir))
    assert card["dataset"] == "nova-union-v3"
    assert card["revision"] == "nova-union-v3"
    assert card["splits"] == {"train": 10}
    assert card["counts"] == {"union_train": 10}
    assert card["v4_dir"].endswith("data_gm_v4")

    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    legacy_manifest = {
        "config": {"dataset_id": "legacy-ds", "revision": "rev-1"},
        "parquet_sha256": "abc",
        "splits": {"train": 2},
    }
    (legacy_dir / "manifest.json").write_text(json.dumps(legacy_manifest))
    legacy = build_data_card(legacy_manifest, str(legacy_dir))
    assert legacy["dataset"] == "legacy-ds"
    assert legacy["revision"] == "rev-1"
    assert legacy["parquet_sha256"] == "abc"

    gm_dir = tmp_path / "gm"
    gm_dir.mkdir()
    gm_manifest = {
        "revision": "nova-gm-broadcast-v3",
        "dataset": {"id": "Lichess/tournament-chess-games"},
        "sources": {"files": [{"file": "a.parquet", "sha256": "deadbeef"}]},
        "splits": {"train": 3},
    }
    (gm_dir / "manifest.json").write_text(json.dumps(gm_manifest))
    gm = build_data_card(gm_manifest, str(gm_dir))
    assert gm["dataset"] == "Lichess/tournament-chess-games"
    assert gm["source_sha256"] == {"a.parquet": "deadbeef"}
