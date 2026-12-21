"""Deterministic 100-opening suite for the Phase 14 vs Maia-2 Rapid 2000 benchmark.

The first 50 lines are the frozen NovaZero-vs-Maia opening bank
(benchmarks/maia/openings.py). The remaining 50 are additional named mainlines
covering the same opening families (1.e4, 1.d4, flank), validated with
python-chess. Each opening is played twice per model: once with NovaZero as
White and once as Black, giving 100 white + 100 black = 200 games.
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_REPO_ROOT / "benchmarks" / "maia"))
from openings import OPENING_BANK  # noqa: E402

BANK_NAMES = [
    "Ruy Lopez, Morphy",
    "Giuoco Piano",
    "Scotch",
    "Four Knights",
    "Vienna",
    "Italian, Giuoco Pianissimo",
    "Petrov",
    "King's Gambit",
    "Ponziani",
    "King's Indian Attack setup",
    "Najdorf",
    "Classical Sicilian",
    "Dragon",
    "Taimanov/French var",
    "Alapin",
    "Closed Sicilian",
    "French, Steinitz",
    "Winawer",
    "Tarrasch",
    "Caro-Kann classical",
    "Caro-Kann advance",
    "Scandinavian",
    "Pirc",
    "Alekhine",
    "QGD classical",
    "Semi-Slav",
    "Slav main",
    "QGA",
    "Tarrasch defence",
    "Catalan-ish",
    "QGA main line",
    "London",
    "QGD with Bf4",
    "Nimzo-Indian Rubinstein",
    "Queen's Indian",
    "Dutch (via 1.d4 e6)",
    "KID classical",
    "Grunfeld exchange setup",
    "KID fianchetto",
    "Nimzo classical",
    "Benoni-ish",
    "Dutch Leningrad/stone",
    "semi-Tarrasch structure",
    "English reversed dragon",
    "English symmetrical",
    "Reti vs QGD",
    "Reti KID setup",
    "Ruy Berlin-ish",
    "Benoni mainstream",
    "English, four knights",
]
assert len(OPENING_BANK) == 50 and len(BANK_NAMES) == 50

EXTRA_OPENINGS = [
    ("Ruy Lopez, Exchange", ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5c6", "d7c6"]),
    ("Ruy Lopez, Closed", ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1", "f8e7"]),
    ("Italian, d3", ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "d2d3", "g8f6"]),
    ("Hungarian Defence", ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8e7"]),
    ("Philidor", ["e2e4", "e7e5", "g1f3", "d7d6", "d2d4", "g8f6"]),
    ("Philidor, exchange", ["e2e4", "e7e5", "g1f3", "d7d6", "d2d4", "e5d4"]),
    ("Vienna Gambit", ["e2e4", "e7e5", "b1c3", "b8c6", "f2f4", "e5f4"]),
    ("Danish Gambit", ["e2e4", "e7e5", "d2d4", "e5d4", "c2c3", "d4c3"]),
    ("Scotch Gambit", ["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4", "c2c3", "d4c3"]),
    ("Ponziani, 2...d5", ["e2e4", "e7e5", "c2c3", "d7d5", "e4d5", "d8d5"]),
    ("Sicilian Taimanov", ["e2e4", "c7c5", "g1f3", "e7e6", "d2d4", "c5d4", "f3d4", "b8c6", "b1c3", "d8c7"]),
    ("Sicilian Rossolimo-ish", ["e2e4", "c7c5", "g1f3", "b8c6", "f1b5", "g7g6"]),
    ("Sicilian Rossolimo", ["e2e4", "c7c5", "g1f3", "b8c6", "f1b5", "e7e6"]),
    ("Sicilian Kan", ["e2e4", "c7c5", "g1f3", "e7e6", "d2d4", "c5d4", "f3d4", "d7d6"]),
    ("Sicilian c3", ["e2e4", "c7c5", "g1f3", "d7d6", "c2c3", "g8f6"]),
    ("Closed Sicilian 2", ["e2e4", "c7c5", "b1c3", "e7e5", "g2g3", "g8f6"]),
    ("Sicilian g3", ["e2e4", "c7c5", "g2g3", "b8c6", "f1g2", "g7g6"]),
    ("Smith-Morra Gambit", ["e2e4", "c7c5", "d2d4", "c5d4", "c2c3", "g8f6"]),
    ("French Advance", ["e2e4", "e7e6", "d2d4", "d7d5", "e4e5", "c7c5", "c2c3", "b8c6"]),
    ("French Tarrasch 2", ["e2e4", "e7e6", "d2d4", "d7d5", "b1d2", "c7c5", "e4e5", "b8c6"]),
    ("French KID", ["e2e4", "e7e6", "g1f3", "d7d5", "b1c3", "g8f6", "e4e5", "f6d7"]),
    ("French c4", ["e2e4", "e7e6", "d2d4", "d7d5", "c2c4", "c7c6"]),
    ("Caro-Kann Two Knights", ["e2e4", "c7c6", "g1f3", "d7d5", "b1c3", "c8g4"]),
    ("Caro-Kann Karpov", ["e2e4", "c7c6", "d2d3", "d7d5", "b1d2", "e7e5"]),
    ("Caro-Kann Panov", ["e2e4", "c7c6", "d2d4", "d7d5", "e4d5", "c6d5", "c2c4", "g8f6"]),
    ("Pirc 2", ["e2e4", "d7d6", "d2d4", "g8f6", "b1c3", "g7g6"]),
    ("Pirc 3", ["e2e4", "g7g6", "d2d4", "f8g7", "g1f3", "d7d6"]),
    ("Nimzowitsch Defence", ["e2e4", "b8c6", "d2d4", "d7d5"]),
    ("Scandinavian 2", ["e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5a5", "g1f3", "g8f6"]),
    ("Alekhine Exchange", ["e2e4", "g8f6", "e4e5", "f6d5", "d2d4", "d7d6", "c2c4", "d5b6"]),
    ("QGD 2", ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "g1f3", "f8e7"]),
    ("QGD Bg5", ["d2d4", "d7d5", "c2c4", "e7e6", "g1f3", "g8f6", "c1g5", "f8e7"]),
    ("Slav e3", ["d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6", "e2e3", "c8f5"]),
    ("Slav 2", ["d2d4", "d7d5", "c2c4", "c7c6", "b1c3", "g8f6"]),
    ("QGA 2", ["d2d4", "d7d5", "c2c4", "d5c4", "g1f3", "g8f6", "e2e3", "e7e6", "f1c4", "c7c5"]),
    ("QGD with Bb4", ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "f8b4"]),
    ("London 2", ["d2d4", "d7d5", "c1f4", "g8f6", "e2e3", "e7e6"]),
    ("QGD 3", ["d2d4", "d7d5", "g1f3", "g8f6", "c2c4", "e7e6"]),
    ("Trompowsky-ish", ["d2d4", "d7d5", "g1f3", "g8f6", "c1g5", "c7c5"]),
    ("Colle", ["d2d4", "d7d5", "e2e3", "g8f6", "f1d3", "e7e6"]),
    ("Nimzo-Indian 2", ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4", "g1f3", "e8g8"]),
    ("Queen's Indian 2", ["d2d4", "g8f6", "c2c4", "e7e6", "g1f3", "b7b6", "g2g3", "c8b7"]),
    ("KID 2", ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "e8g8"]),
    ("KID 3", ["d2d4", "g8f6", "c2c4", "g7g6", "g1f3", "f8g7", "g2g3", "e8g8"]),
    ("Grunfeld 2", ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5", "c4d5", "f6d5", "e2e4", "d5c3"]),
    ("Benoni Modern", ["d2d4", "g8f6", "c2c4", "c7c5", "d4d5", "e7e6", "b1c3", "e6d5", "c4d5", "d7d6"]),
    ("Dutch 2", ["d2d4", "e7e6", "c2c4", "f7f5", "g2g3", "g8f6", "f1g2", "f8e7"]),
    ("Dutch 3", ["d2d4", "f7f5", "g1f3", "g8f6", "c2c4", "e7e6", "b1c3", "f8e7"]),
    ("semi-Tarrasch 2", ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "d7d5", "c1g5", "f8e7"]),
    ("English 2", ["c2c4", "e7e5", "b1c3", "g8f6", "g2g3", "d7d5"]),
]
assert len(EXTRA_OPENINGS) == 50


def opening_family(first_move: str) -> str:
    if first_move == "e2e4":
        return "1.e4"
    if first_move == "d2d4":
        return "1.d4"
    return "flank"


def build_openings() -> list[dict]:
    out = []
    for idx, (moves, name) in enumerate(zip(OPENING_BANK, BANK_NAMES)):
        out.append({
            "index": idx,
            "name": name,
            "family": opening_family(moves[0]),
            "moves": list(moves),
            "source": "frozen_bank",
        })
    for j, (name, moves) in enumerate(EXTRA_OPENINGS):
        out.append({
            "index": 50 + j,
            "name": name,
            "family": opening_family(moves[0]),
            "moves": list(moves),
            "source": "extended_suite",
        })
    return out


OPENINGS_100 = build_openings()
