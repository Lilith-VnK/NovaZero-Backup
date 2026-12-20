"""Independent chess board, legal move generator and perft.

Board indexing: square = rank * 8 + file, a1 = 0, h8 = 63.
Pieces: 0 empty, 1 P, 2 N, 3 B, 4 R, 5 Q, 6 K; positive = white, negative = black.
Move encoding (int): from | (to << 6) | (promotion_type << 12); promotion_type 0 if none.
Castling is generated as king from->to (e1g1, e1c1, e8g8, e8c8).
"""

from __future__ import annotations

import random

WHITE = 1
BLACK = -1
PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = 1, 2, 3, 4, 5, 6
PIECE_CHARS = ".PNBRQK"
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

# castling right bits
WK, WQ, BK, BQ = 1, 2, 4, 8


def sq_name(sq: int) -> str:
    return "abcdefgh"[sq & 7] + "12345678"[sq >> 3]


def parse_sq(name: str) -> int:
    if len(name) != 2 or name[0] not in "abcdefgh" or name[1] not in "12345678":
        raise ValueError(f"invalid square: {name!r}")
    return ("12345678".index(name[1]) << 3) | "abcdefgh".index(name[0])


# Home squares used by castling generation and castling-right updates.
A1, E1, H1 = parse_sq("a1"), parse_sq("e1"), parse_sq("h1")
A8, E8, H8 = parse_sq("a8"), parse_sq("e8"), parse_sq("h8")


def move_from(m: int) -> int:
    return m & 63


def move_to(m: int) -> int:
    return (m >> 6) & 63


def move_prom(m: int) -> int:
    return (m >> 12) & 7


def make_move(from_sq: int, to_sq: int, prom: int = 0) -> int:
    return from_sq | (to_sq << 6) | (prom << 12)


def move_uci(m: int) -> str:
    s = sq_name(move_from(m)) + sq_name(move_to(m))
    p = move_prom(m)
    if p:
        s += PIECE_CHARS[p].lower()
    return s


def uci_to_move(uci: str, board: "Board | None" = None) -> int:
    uci = uci.strip()
    f, t = parse_sq(uci[0:2]), parse_sq(uci[2:4])
    prom = 0
    suffix = uci[4:]
    if len(suffix) > 1:
        raise ValueError(f"invalid UCI move: {uci!r}")
    if suffix:
        piece = suffix.upper()
        if piece not in "QRBN":
            raise ValueError(f"invalid promotion piece in UCI move: {uci!r}")
        prom = PIECE_CHARS.index(piece)
    if board is not None:
        # castling may be spelled with the king's destination or the rook's square
        p = board.piece_at(f)
        if p is not None and abs(p) == KING:
            target = board.piece_at(t)
            if target is not None and target == (ROOK if p > 0 else -ROOK):
                t = f + (2 if t > f else -2)
    return make_move(f, t, prom)


def _build_tables():
    knight = [[] for _ in range(64)]
    king = [[] for _ in range(64)]
    for sq in range(64):
        r, f = sq >> 3, sq & 7
        for dr, df in ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)):
            nr, nf = r + dr, f + df
            if 0 <= nr < 8 and 0 <= nf < 8:
                knight[sq].append(nr * 8 + nf)
        for dr in (-1, 0, 1):
            for df in (-1, 0, 1):
                if dr == 0 and df == 0:
                    continue
                nr, nf = r + dr, f + df
                if 0 <= nr < 8 and 0 <= nf < 8:
                    king[sq].append(nr * 8 + nf)
    return knight, king


KNIGHT_ATT, KING_ATT = _build_tables()
ROOK_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
BISHOP_DIRS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
QUEEN_DIRS = ROOK_DIRS + BISHOP_DIRS


class Board:
    __slots__ = ("board", "turn", "castling", "ep", "halfmove", "fullmove",
                 "king_sq", "_hash", "_hist")

    def __init__(self, fen: str = START_FEN):
        self.board = [0] * 64
        self.turn = WHITE
        self.castling = 0
        self.ep = -1
        self.halfmove = 0
        self.fullmove = 1
        self.king_sq = {WHITE: -1, BLACK: -1}
        self._hash = 0
        self._hist = []
        self._parse_fen(fen)

    # ---------- setup ----------
    def _parse_fen(self, fen: str):
        parts = fen.split()
        rows = parts[0].split("/")
        for r, row in enumerate(rows):
            rank = 7 - r
            f = 0
            for ch in row:
                if ch.isdigit():
                    f += int(ch)
                else:
                    color = WHITE if ch.isupper() else BLACK
                    pt = PIECE_CHARS.index(ch.upper())
                    sq = rank * 8 + f
                    self.board[sq] = color * pt
                    if pt == KING:
                        self.king_sq[color] = sq
                    f += 1
        self.turn = WHITE if parts[1] == "w" else BLACK
        self.castling = 0
        if len(parts) > 2 and parts[2] != "-":
            for ch, bit in (("K", WK), ("Q", WQ), ("k", BK), ("q", BQ)):
                if ch in parts[2]:
                    self.castling |= bit
        self.ep = parse_sq(parts[3]) if len(parts) > 3 and parts[3] != "-" else -1
        self.halfmove = int(parts[4]) if len(parts) > 4 else 0
        self.fullmove = int(parts[5]) if len(parts) > 5 else 1
        self._hist = []
        self._hash = self._compute_hash()

    def fen(self) -> str:
        rows = []
        for rank in range(7, -1, -1):
            row = ""
            empty = 0
            for f in range(8):
                p = self.board[rank * 8 + f]
                if p == 0:
                    empty += 1
                else:
                    if empty:
                        row += str(empty)
                        empty = 0
                    ch = PIECE_CHARS[abs(p)]
                    row += ch if p > 0 else ch.lower()
            if empty:
                row += str(empty)
            rows.append(row)
        cast = ""
        for bit, ch in ((WK, "K"), (WQ, "Q"), (BK, "k"), (BQ, "q")):
            if self.castling & bit:
                cast += ch
        ep_out = sq_name(self.ep) if self.ep >= 0 and self.has_legal_ep() else "-"
        return "/".join(rows) + " " + ("w" if self.turn == WHITE else "b") + " " + (cast or "-") + " " + \
            ep_out + f" {self.halfmove} {self.fullmove}"

    def has_legal_ep(self) -> bool:
        if self.ep < 0:
            return False
        turn = self.turn
        b = self.board
        frm_candidates = (self.ep - 9, self.ep - 7) if turn == WHITE else (self.ep + 9, self.ep + 7)
        for frm in frm_candidates:
            if 0 <= frm < 64 and b[frm] == turn * PAWN and abs((frm & 7) - (self.ep & 7)) == 1:
                m = make_move(frm, self.ep, 0)
                undo = self.make_move(m)
                safe = not self.is_attacked(self.king_sq[turn], -turn)
                self.unmake_move(m, undo)
                if safe:
                    return True
        return False

    def copy(self) -> "Board":
        b = Board.__new__(Board)
        b.board = self.board.copy()
        b.turn = self.turn
        b.castling = self.castling
        b.ep = self.ep
        b.halfmove = self.halfmove
        b.fullmove = self.fullmove
        b.king_sq = self.king_sq.copy()
        b._hash = self._hash
        b._hist = self._hist.copy()
        return b

    # ---------- hashing ----------
    def _compute_hash(self) -> int:
        h = self.turn == WHITE and Z_TURN or 0
        h ^= Z_CASTLE[self.castling]
        if self.ep >= 0:
            h ^= Z_EP[self.ep & 7]
        for sq, p in enumerate(self.board):
            if p:
                h ^= Z_PIECE[(p + 6) % 13][sq]
        return h

    def zobrist(self) -> int:
        return self._hash

    # ---------- attacks ----------
    def is_attacked(self, sq: int, by: int) -> bool:
        b = self.board
        # pawns
        if by == WHITE:
            r, f = sq >> 3, sq & 7
            if r > 0:
                if f > 0 and b[sq - 9] == PAWN:
                    return True
                if f < 7 and b[sq - 7] == PAWN:
                    return True
        else:
            r, f = sq >> 3, sq & 7
            if r < 7:
                if f > 0 and b[sq + 7] == -PAWN:
                    return True
                if f < 7 and b[sq + 9] == -PAWN:
                    return True
        for s in KNIGHT_ATT[sq]:
            if b[s] == by * KNIGHT:
                return True
        for s in KING_ATT[sq]:
            if b[s] == by * KING:
                return True
        r0, f0 = sq >> 3, sq & 7
        for dirs, p1, p2 in ((ROOK_DIRS, ROOK, QUEEN), (BISHOP_DIRS, BISHOP, QUEEN)):
            for dr, df in dirs:
                r, f = r0 + dr, f0 + df
                while 0 <= r < 8 and 0 <= f < 8:
                    p = b[r * 8 + f]
                    if p:
                        if p == by * p1 or p == by * p2:
                            return True
                        break
                    r += dr
                    f += df
        return False

    def in_check(self, color: int | None = None) -> bool:
        if color is None:
            color = self.turn
        return self.is_attacked(self.king_sq[color], -color)

    # ---------- move generation ----------
    def pseudo_moves(self) -> list[int]:
        moves: list[int] = []
        b = self.board
        turn = self.turn
        for sq in range(64):
            p = b[sq]
            if p == 0 or (p > 0) != (turn == WHITE):
                continue
            pt = abs(p)
            r, f = sq >> 3, sq & 7
            if pt == PAWN:
                forward = 8 if turn == WHITE else -8
                start_rank = 1 if turn == WHITE else 6
                prom_rank = 7 if turn == WHITE else 0
                nr = r + (1 if turn == WHITE else -1)
                if 0 <= nr < 8:
                    to = nr * 8 + f
                    if b[to] == 0:
                        if nr == prom_rank:
                            for pr in (QUEEN, ROOK, BISHOP, KNIGHT):
                                moves.append(make_move(sq, to, pr))
                        else:
                            moves.append(make_move(sq, to, 0))
                            if r == start_rank and b[(r + 2 * (1 if turn == WHITE else -1)) * 8 + f] == 0:
                                moves.append(make_move(sq, (r + 2 * (1 if turn == WHITE else -1)) * 8 + f, 0))
                    for df in (-1, 1):
                        nf = f + df
                        if 0 <= nf < 8:
                            to = nr * 8 + nf
                            tp = b[to]
                            if tp != 0 and (tp > 0) != (turn == WHITE):
                                if nr == prom_rank:
                                    for pr in (QUEEN, ROOK, BISHOP, KNIGHT):
                                        moves.append(make_move(sq, to, pr))
                                else:
                                    moves.append(make_move(sq, to, 0))
                            elif to == self.ep:
                                moves.append(make_move(sq, to, 0))
            elif pt == KNIGHT:
                for to in KNIGHT_ATT[sq]:
                    tp = b[to]
                    if tp == 0 or (tp > 0) != (turn == WHITE):
                        moves.append(make_move(sq, to, 0))
            elif pt == KING:
                for to in KING_ATT[sq]:
                    tp = b[to]
                    if tp == 0 or (tp > 0) != (turn == WHITE):
                        moves.append(make_move(sq, to, 0))
            else:
                dirs = ROOK_DIRS if pt == ROOK else BISHOP_DIRS if pt == BISHOP else QUEEN_DIRS
                for dr, df in dirs:
                    nr, nf = r + dr, f + df
                    while 0 <= nr < 8 and 0 <= nf < 8:
                        to = nr * 8 + nf
                        tp = b[to]
                        if tp == 0:
                            moves.append(make_move(sq, to, 0))
                        else:
                            if (tp > 0) != (turn == WHITE):
                                moves.append(make_move(sq, to, 0))
                            break
                        nr += dr
                        nf += df
        # castling (requires king and rook on home squares)
        if turn == WHITE and b[E1] == KING:
            if self.castling & WK and b[H1] == ROOK and b[5] == 0 and b[6] == 0 and not self.is_attacked(E1, BLACK) \
                    and not self.is_attacked(5, BLACK) and not self.is_attacked(6, BLACK):
                moves.append(make_move(E1, 6, 0))
            if self.castling & WQ and b[A1] == ROOK and b[1] == 0 and b[2] == 0 and b[3] == 0 \
                    and not self.is_attacked(E1, BLACK) and not self.is_attacked(3, BLACK) \
                    and not self.is_attacked(2, BLACK):
                moves.append(make_move(E1, 2, 0))
        elif turn == BLACK and b[E8] == -KING:
            if self.castling & BK and b[H8] == -ROOK and b[61] == 0 and b[62] == 0 \
                    and not self.is_attacked(E8, WHITE) and not self.is_attacked(61, WHITE) \
                    and not self.is_attacked(62, WHITE):
                moves.append(make_move(E8, 62, 0))
            if self.castling & BQ and b[A8] == -ROOK and b[57] == 0 and b[58] == 0 and b[59] == 0 \
                    and not self.is_attacked(E8, WHITE) and not self.is_attacked(59, WHITE) \
                    and not self.is_attacked(58, WHITE):
                moves.append(make_move(E8, 58, 0))
        return moves

    def legal_moves(self) -> list[int]:
        legal = []
        turn = self.turn
        for m in self.pseudo_moves():
            undo = self.make_move(m)
            if not self.is_attacked(self.king_sq[turn], -turn):
                legal.append(m)
            self.unmake_move(m, undo)
        return legal

    # ---------- make / unmake ----------
    def make_move(self, m: int):
        b = self.board
        frm, to, prom = move_from(m), move_to(m), move_prom(m)
        turn = self.turn
        piece = b[frm]
        pt = abs(piece)
        undo = (piece, b[to], self.castling, self.ep, self.halfmove, self.fullmove,
                self.king_sq[turn], None)
        h = self._hash
        # clear ep from previous state
        if self.ep >= 0:
            h ^= Z_EP[self.ep & 7]
        captured = b[to]
        ep_sq = self.ep
        if pt == PAWN and to == ep_sq and captured == 0 and (to & 7) != (frm & 7):
            cap_sq = to - 8 if turn == WHITE else to + 8
            captured = b[cap_sq]
            b[cap_sq] = 0
            h ^= Z_PIECE[(captured + 6) % 13][cap_sq]
            undo = (piece, captured) + undo[2:7] + (cap_sq,)
        if captured and ep_sq < 0:
            pass
        # move piece
        b[frm] = 0
        h ^= Z_PIECE[(piece + 6) % 13][frm]
        placed = piece
        if pt == PAWN and prom:
            placed = turn * prom
        b[to] = placed
        h ^= Z_PIECE[(placed + 6) % 13][to]
        if captured and undo[7] is None:
            h ^= Z_PIECE[(captured + 6) % 13][to]
        # castling rook move
        if pt == KING and abs(to - frm) == 2:
            if to > frm:
                rf, rt = frm + 3, frm + 1
            else:
                rf, rt = frm - 4, frm - 1
            rook = b[rf]
            b[rf] = 0
            b[rt] = rook
            h ^= Z_PIECE[(rook + 6) % 13][rf] ^ Z_PIECE[(rook + 6) % 13][rt]
        if pt == KING:
            self.king_sq[turn] = to
        # castling rights
        new_cast = self.castling
        if frm == E1 or to == E1:
            new_cast &= ~(WK | WQ)
        if frm == E8 or to == E8:
            new_cast &= ~(BK | BQ)
        if frm == A1 or to == A1:
            new_cast &= ~WQ
        if frm == H1 or to == H1:
            new_cast &= ~WK
        if frm == A8 or to == A8:
            new_cast &= ~BQ
        if frm == H8 or to == H8:
            new_cast &= ~BK
        if new_cast != self.castling:
            h ^= Z_CASTLE[self.castling] ^ Z_CASTLE[new_cast]
            self.castling = new_cast
        # ep square
        self.ep = -1
        if pt == PAWN and abs((to >> 3) - (frm >> 3)) == 2:
            self.ep = (frm + to) // 2
            h ^= Z_EP[self.ep & 7]
        # clocks
        if pt == PAWN or captured:
            self.halfmove = 0
        else:
            self.halfmove += 1
        if turn == BLACK:
            self.fullmove += 1
        self.turn = -turn
        h ^= Z_TURN
        self._hash = h
        self._hist.append(m)
        return undo

    def unmake_move(self, m: int, undo):
        b = self.board
        frm, to, prom = move_from(m), move_to(m), move_prom(m)
        piece, captured, castling, ep, halfmove, fullmove, ksq, cap_sq = undo
        self.turn = -self.turn
        turn = self.turn
        b[frm] = piece
        # remove piece / restore capture
        if cap_sq is not None:
            b[to] = 0
            b[cap_sq] = captured
        else:
            b[to] = captured
        if abs(piece) == KING and abs(to - frm) == 2:
            if to > frm:
                rf, rt = frm + 3, frm + 1
            else:
                rf, rt = frm - 4, frm - 1
            b[rf] = b[rt]
            b[rt] = 0
        self.castling = castling
        self.ep = ep
        self.halfmove = halfmove
        self.fullmove = fullmove
        self.king_sq[turn] = ksq
        self._hash = self._compute_hash()
        self._hist.pop()

    def make_uci(self, uci: str) -> bool:
        for m in self.legal_moves():
            if move_uci(m) == uci:
                self.make_move(m)
                return True
        return False

    def is_game_over(self) -> bool:
        return not self.legal_moves()

    def piece_at(self, sq: int) -> int:
        return self.board[sq]


# ---------- Zobrist tables (deterministic) ----------
_rng = random.Random(0x4E4F5641)
Z_PIECE = [[_rng.getrandbits(64) for _ in range(64)] for _ in range(13)]
Z_TURN = _rng.getrandbits(64)
Z_CASTLE = [_rng.getrandbits(64) for _ in range(16)]
Z_EP = [_rng.getrandbits(64) for _ in range(8)]


def perft(board: Board, depth: int) -> int:
    if depth == 0:
        return 1
    moves = board.legal_moves()
    if depth == 1:
        return len(moves)
    total = 0
    for m in moves:
        undo = board.make_move(m)
        total += perft(board, depth - 1)
        board.unmake_move(m, undo)
    return total


def divide(board: Board, depth: int) -> dict[str, int]:
    out = {}
    for m in board.legal_moves():
        undo = board.make_move(m)
        out[move_uci(m)] = perft(board, depth - 1)
        board.unmake_move(m, undo)
    return out


PERFT_SUITE = {
    "startpos": (START_FEN, [20, 400, 8902, 197281]),
    "kiwipete": ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", [48, 2039, 97862]),
    "pos3": ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", [14, 191, 2812, 43238]),
    "pos4": ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", [6, 264, 9467]),
    "pos5": ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", [44, 1486, 62379]),
    "pos6": ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", [46, 2079, 89890]),
}
