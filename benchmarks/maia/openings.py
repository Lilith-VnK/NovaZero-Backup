"""Fixed, diverse opening bank for the NovaZero-vs-Maia progress benchmark.

50 named mainlines (4-10 plies each) covering 1.e4 and 1.d4 and flank openings.
The bank is frozen: every benchmark series uses the same lines, and game i
always uses line i % len(OPENING_BANK) with a fixed colour arrangement, so two
NovaZero versions are compared on identical positions and colours.
"""

OPENING_BANK = [
    # 1.e4 e5
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6"],          # Ruy Lopez, Morphy
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "c2c3", "g8f6"],          # Giuoco Piano
    ["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4", "f3d4", "g8f6"],          # Scotch
    ["e2e4", "e7e5", "g1f3", "b8c6", "b1c3", "g8f6", "d2d4", "e5d4"],          # Four Knights
    ["e2e4", "e7e5", "b1c3", "g8f6", "g1f3", "b8c6", "f1c4", "f8b4"],          # Vienna
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "b1c3", "g8f6"],          # Italian, Giuoco Pianissimo
    ["e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "d7d6", "e5f3", "b8c6"],          # Petrov
    ["e2e4", "e7e5", "f2f4", "e5f4", "g1f3", "g7g5", "f1c4", "g5g4"],          # King's Gambit
    ["e2e4", "e7e5", "g1f3", "b8c6", "c2c3", "g8f6", "d2d4", "e5d4"],          # Ponziani
    ["e2e4", "e7e5", "g1f3", "b8c6", "d2d3", "g8f6", "g2g3", "f8c5"],          # King's Indian Attack setup
    # Sicilian
    ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"],  # Najdorf
    ["e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "e7e5"],  # Classical
    ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "g7g6"],  # Dragon
    ["e2e4", "c7c5", "g1f3", "e7e6", "d2d4", "c5d4", "f3d4", "b8c6"],          # Taimanov/French var
    ["e2e4", "c7c5", "c2c3", "g8f6", "e4e5", "f6d5", "d2d4", "c5d4"],          # Alapin
    ["e2e4", "c7c5", "b1c3", "b8c6", "g2g3", "g7g6", "f1g2", "f8g7"],          # Closed Sicilian
    # French / Caro-Kann / others vs e4
    ["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "g8f6", "e4e5", "f6d7"],          # French, Steinitz
    ["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "f8b4", "e4e5", "c7c5"],          # Winawer
    ["e2e4", "e7e6", "d2d4", "d7d5", "b1d2", "g8f6", "e4d5", "f6d5"],          # Tarrasch
    ["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "c8f5"],          # Caro-Kann classical
    ["e2e4", "c7c6", "d2d4", "d7d5", "e4e5", "c8f5", "g1f3", "e7e6"],          # Caro-Kann advance
    ["e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5a5", "d2d4", "g8f6"],          # Scandinavian
    ["e2e4", "g7g6", "d2d4", "f8g7", "b1c3", "d7d6", "f1e2", "g8f6"],          # Pirc
    ["e2e4", "g8f6", "e4e5", "f6d5", "d2d4", "d7d6", "g1f3", "g7g6"],          # Alekhine
    # 1.d4 d5 complexes
    ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "c1g5", "f8e7"],          # QGD classical
    ["d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6", "b1c3", "e7e6"],          # Semi-Slav
    ["d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6", "b1c3", "d5c4"],          # Slav main
    ["d2d4", "d7d5", "c2c4", "d5c4", "g1f3", "g8f6", "e2e3", "e7e6"],          # QGA
    ["d2d4", "d7d5", "c2c4", "e7e6", "g1f3", "g8f6", "b1c3", "c7c5"],          # Tarrasch defence
    ["d2d4", "d7d5", "c2c4", "e7e6", "g1f3", "g8f6", "b2b3", "f8e7"],          # Catalan-ish
    ["d2d4", "d7d5", "c2c4", "d5c4", "g1f3", "g8f6", "d1a4", "c7c6"],          # QGA main line
    ["d2d4", "d7d5", "g1f3", "g8f6", "c1f4", "c7c5", "e2e3", "b8c6"],          # London
    ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "g1f3", "f8e7", "c1f4", "b8d7"],  # QGD with Bf4
    # Indian defences
    ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4", "e2e3", "b8c6"],          # Nimzo-Indian Rubinstein
    ["d2d4", "g8f6", "c2c4", "e7e6", "g1f3", "b7b6", "b1c3", "c8b7"],          # Queen's Indian
    ["d2d4", "e7e6", "c2c4", "f7f5", "g1f3", "g8f6", "g2g3", "f8e7"],          # Dutch (via 1.d4 e6)
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6"],          # KID classical
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5", "c4d5", "f6d5"],          # Grunfeld exchange setup
    ["d2d4", "g8f6", "c2c4", "g7g6", "g1f3", "f8g7", "b1c3", "d7d6", "e2e4", "e8g8"],  # KID fianchetto
    ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4", "d1c2", "e8g8"],          # Nimzo classical
    ["d2d4", "g8f6", "c2c4", "c7c5", "d4d5", "b8c6", "b1c3", "e7e6"],          # Benoni-ish
    ["d2d4", "f7f5", "g1f3", "g8f6", "g2g3", "e7e6", "f1g2", "f8e7"],          # Dutch Leningrad/stone
    ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "d7d5", "c4d5", "e6d5"],          # semi-Tarrasch structure
    # Flank openings
    ["c2c4", "e7e5", "b1c3", "g8f6", "g1f3", "b8c6", "g2g3", "d7d5"],          # English reversed dragon
    ["c2c4", "c7c5", "g1f3", "g8f6", "b1c3", "d7d6", "g2g3", "e7e5"],          # English symmetrical
    ["g1f3", "d7d5", "c2c4", "e7e6", "g2g3", "g8f6", "f1g2", "f8e7"],          # Reti vs QGD
    ["g1f3", "g8f6", "g2g3", "g7g6", "f1g2", "f8g7", "e1g1", "e8g8"],          # Reti KID setup
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "g8f6", "e1g1", "f6e4"],          # Ruy Berlin-ish
    ["d2d4", "g8f6", "c2c4", "c7c5", "d4d5", "e7e6", "b1c3", "e6d5"],          # Benoni mainstream
    ["c2c4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4", "f3d4", "g8f6"],          # English, four knights
]
