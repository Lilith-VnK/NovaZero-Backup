// NovaZero native board: mailbox position, legal move generation, FEN, Zobrist, perft.
// Encoding mirrors novazero/board.py: sq = rank*8 + file (a1 = 0); pieces +1..+6 white, -1..-6 black.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace nz {

constexpr int WHITE = 1;
constexpr int BLACK = -1;
constexpr int PAWN = 1, KNIGHT = 2, BISHOP = 3, ROOK = 4, QUEEN = 5, KING = 6;
constexpr int WK = 1, WQ = 2, BK = 4, BQ = 8;

inline int move_from(int m) { return m & 63; }
inline int move_to(int m) { return (m >> 6) & 63; }
inline int move_prom(int m) { return (m >> 12) & 7; }
inline int make_move_enc(int from, int to, int prom) { return from | (to << 6) | (prom << 12); }

struct Position {
    int8_t board[64];
    int turn;           // WHITE or BLACK
    int castling;
    int ep;             // -1 or square
    int halfmove;
    int fullmove;
    int king_sq[2];     // index 0 = white king, 1 = black king
    uint64_t hash;
};

struct Undo {
    int8_t piece;
    int8_t captured;
    int cap_sq;
    int castling, ep, halfmove, fullmove;
    int turn;
    int king_sq[2];
    uint64_t hash;
};

// ---------- attack tables ----------
struct AttackTables {
    uint64_t knight[64];
    uint64_t king[64];
    AttackTables() {
        static const int kdf[8][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
        static const int kif[8][2] = {{1, 1}, {1, 0}, {1, -1}, {0, -1}, {-1, -1}, {-1, 0}, {-1, 1}, {0, 1}};
        for (int sq = 0; sq < 64; ++sq) {
            int r = sq >> 3, f = sq & 7;
            uint64_t kn = 0, kg = 0;
            for (int i = 0; i < 8; ++i) {
                int nr = r + kdf[i][0], nf = f + kdf[i][1];
                if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) kn |= 1ULL << (nr * 8 + nf);
                nr = r + kif[i][0]; nf = f + kif[i][1];
                if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) kg |= 1ULL << (nr * 8 + nf);
            }
            knight[sq] = kn;
            king[sq] = kg;
        }
    }
};

inline const AttackTables& tables() {
    static AttackTables t;
    return t;
}

// ---------- Zobrist (splitmix64, deterministic) ----------
struct Zobrist {
    uint64_t piece[13][64];
    uint64_t turn, castle[16], ep[8];
    Zobrist() {
        uint64_t state = 0x4E4F564154415A45ULL;
        auto next = [&state]() {
            state += 0x9E3779B97F4A7C15ULL;
            uint64_t z = state;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        for (auto& row : piece) for (auto& v : row) v = next();
        turn = next();
        for (auto& v : castle) v = next();
        for (auto& v : ep) v = next();
    }
};

inline const Zobrist& Z() {
    static Zobrist z;
    return z;
}

inline int piece_index(int p) { return (p + 6) % 13; }
inline int king_idx(int color) { return color == WHITE ? 0 : 1; }

inline uint64_t compute_hash(const Position& pos) {
    uint64_t h = pos.turn == WHITE ? Z().turn : 0;
    h ^= Z().castle[pos.castling];
    if (pos.ep >= 0) h ^= Z().ep[pos.ep & 7];
    for (int sq = 0; sq < 64; ++sq)
        if (pos.board[sq]) h ^= Z().piece[piece_index(pos.board[sq])][sq];
    return h;
}

// ---------- FEN ----------
inline int parse_square_token(const char* s) {
    if (!s || s[0] == '-' || s[0] == 0) return -1;
    int f = s[0] - 'a', r = s[1] - '1';
    if (f < 0 || f > 7 || r < 0 || r > 7) return -1;
    return r * 8 + f;
}

inline void square_name(int sq, char* out) {
    out[0] = char('a' + (sq & 7));
    out[1] = char('1' + (sq >> 3));
    out[2] = 0;
}

inline bool set_fen(Position& pos, const std::string& fen) {
    std::memset(pos.board, 0, sizeof(pos.board));
    pos.castling = 0;
    pos.ep = -1;
    pos.halfmove = 0;
    pos.fullmove = 1;
    pos.king_sq[0] = pos.king_sq[1] = -1;
    std::vector<std::string> parts;
    {
        size_t start = 0;
        while (start <= fen.size()) {
            size_t sp = fen.find(' ', start);
            if (sp == std::string::npos) sp = fen.size();
            if (sp > start) parts.push_back(fen.substr(start, sp - start));
            start = sp + 1;
        }
    }
    if (parts.empty()) return false;
    int rank = 7, file = 0;
    for (char c : parts[0]) {
        if (c == '/') { rank--; file = 0; continue; }
        if (c >= '1' && c <= '8') { file += c - '0'; continue; }
        int p = 0;
        switch (c) {
            case 'P': p = PAWN; break; case 'N': p = KNIGHT; break; case 'B': p = BISHOP; break;
            case 'R': p = ROOK; break; case 'Q': p = QUEEN; break; case 'K': p = KING; break;
            case 'p': p = -PAWN; break; case 'n': p = -KNIGHT; break; case 'b': p = -BISHOP; break;
            case 'r': p = -ROOK; break; case 'q': p = -QUEEN; break; case 'k': p = -KING; break;
            default: return false;
        }
        if (rank < 0 || rank > 7 || file < 0 || file > 7) return false;
        int sq = rank * 8 + file;
        pos.board[sq] = (int8_t)p;
        if (p == KING) pos.king_sq[0] = sq;
        if (p == -KING) pos.king_sq[1] = sq;
        file++;
    }
    pos.turn = (parts.size() > 1 && parts[1] == "b") ? BLACK : WHITE;
    if (parts.size() > 2 && parts[2] != "-") {
        for (char c : parts[2]) {
            if (c == 'K') pos.castling |= WK;
            if (c == 'Q') pos.castling |= WQ;
            if (c == 'k') pos.castling |= BK;
            if (c == 'q') pos.castling |= BQ;
        }
    }
    if (parts.size() > 3) pos.ep = parse_square_token(parts[3].c_str());
    if (parts.size() > 4) pos.halfmove = std::stoi(parts[4]);
    if (parts.size() > 5) pos.fullmove = std::stoi(parts[5]);
    pos.hash = compute_hash(pos);
    return pos.king_sq[0] >= 0 && pos.king_sq[1] >= 0;
}

std::string to_fen(const Position& pos);

// ---------- attacks ----------
inline bool is_attacked(const Position& pos, int sq, int by) {
    const int8_t* b = pos.board;
    int r = sq >> 3, f = sq & 7;
    if (by == WHITE) {
        if (r > 0) {
            if (f > 0 && b[sq - 9] == PAWN) return true;
            if (f < 7 && b[sq - 7] == PAWN) return true;
        }
    } else {
        if (r < 7) {
            if (f > 0 && b[sq + 7] == -PAWN) return true;
            if (f < 7 && b[sq + 9] == -PAWN) return true;
        }
    }
    uint64_t kn = tables().knight[sq];
    while (kn) {
        int s = __builtin_ctzll(kn);
        kn &= kn - 1;
        if (b[s] == by * KNIGHT) return true;
    }
    uint64_t kg = tables().king[sq];
    while (kg) {
        int s = __builtin_ctzll(kg);
        kg &= kg - 1;
        if (b[s] == by * KING) return true;
    }
    static const int rd[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    static const int bd[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    for (int i = 0; i < 4; ++i) {
        int r2 = r + rd[i][0], f2 = f + rd[i][1];
        while (r2 >= 0 && r2 < 8 && f2 >= 0 && f2 < 8) {
            int p = b[r2 * 8 + f2];
            if (p) {
                if (p == by * ROOK || p == by * QUEEN) return true;
                break;
            }
            r2 += rd[i][0]; f2 += rd[i][1];
        }
        r2 = r + bd[i][0]; f2 = f + bd[i][1];
        while (r2 >= 0 && r2 < 8 && f2 >= 0 && f2 < 8) {
            int p = b[r2 * 8 + f2];
            if (p) {
                if (p == by * BISHOP || p == by * QUEEN) return true;
                break;
            }
            r2 += bd[i][0]; f2 += bd[i][1];
        }
    }
    return false;
}

inline bool in_check(const Position& pos, int color) {
    return is_attacked(pos, pos.king_sq[king_idx(color)], -color);
}

// ---------- pseudo/legal move generation ----------
inline int pseudo_moves(const Position& pos, int* moves) {
    const int8_t* b = pos.board;
    int turn = pos.turn;
    int n = 0;
    for (int sq = 0; sq < 64; ++sq) {
        int p = b[sq];
        if (p == 0 || (p > 0) != (turn == WHITE)) continue;
        int pt = p > 0 ? p : -p;
        int r = sq >> 3, f = sq & 7;
        if (pt == PAWN) {
            int dr = turn == WHITE ? 1 : -1;
            int start_rank = turn == WHITE ? 1 : 6;
            int prom_rank = turn == WHITE ? 7 : 0;
            int nr = r + dr;
            if (nr >= 0 && nr < 8) {
                int to = nr * 8 + f;
                if (b[to] == 0) {
                    if (nr == prom_rank) {
                        static const int prs[4] = {QUEEN, ROOK, BISHOP, KNIGHT};
                        for (int pr : prs) moves[n++] = make_move_enc(sq, to, pr);
                    } else {
                        moves[n++] = make_move_enc(sq, to, 0);
                        if (r == start_rank) {
                            int to2 = (r + 2 * dr) * 8 + f;
                            if (b[to2] == 0) moves[n++] = make_move_enc(sq, to2, 0);
                        }
                    }
                }
                for (int df : {-1, 1}) {
                    int nf = f + df;
                    if (nf < 0 || nf > 7) continue;
                    int to2 = nr * 8 + nf;
                    int tp = b[to2];
                    if (tp != 0 && (tp > 0) != (turn == WHITE)) {
                        if (nr == prom_rank) {
                            static const int prs[4] = {QUEEN, ROOK, BISHOP, KNIGHT};
                            for (int pr : prs) moves[n++] = make_move_enc(sq, to2, pr);
                        } else {
                            moves[n++] = make_move_enc(sq, to2, 0);
                        }
                    } else if (to2 == pos.ep) {
                        moves[n++] = make_move_enc(sq, to2, 0);
                    }
                }
            }
        } else if (pt == KNIGHT) {
            uint64_t att = tables().knight[sq];
            while (att) {
                int to = __builtin_ctzll(att);
                att &= att - 1;
                int tp = b[to];
                if (tp == 0 || (tp > 0) != (turn == WHITE)) moves[n++] = make_move_enc(sq, to, 0);
            }
        } else if (pt == KING) {
            uint64_t att = tables().king[sq];
            while (att) {
                int to = __builtin_ctzll(att);
                att &= att - 1;
                int tp = b[to];
                if (tp == 0 || (tp > 0) != (turn == WHITE)) moves[n++] = make_move_enc(sq, to, 0);
            }
        } else {
            static const int rd[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
            static const int bd[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
            if (pt == ROOK || pt == QUEEN) {
                for (int i = 0; i < 4; ++i) {
                    int nr2 = r + rd[i][0], nf2 = f + rd[i][1];
                    while (nr2 >= 0 && nr2 < 8 && nf2 >= 0 && nf2 < 8) {
                        int to = nr2 * 8 + nf2;
                        int tp = b[to];
                        if (tp == 0) moves[n++] = make_move_enc(sq, to, 0);
                        else {
                            if ((tp > 0) != (turn == WHITE)) moves[n++] = make_move_enc(sq, to, 0);
                            break;
                        }
                        nr2 += rd[i][0]; nf2 += rd[i][1];
                    }
                }
            }
            if (pt == BISHOP || pt == QUEEN) {
                for (int i = 0; i < 4; ++i) {
                    int nr2 = r + bd[i][0], nf2 = f + bd[i][1];
                    while (nr2 >= 0 && nr2 < 8 && nf2 >= 0 && nf2 < 8) {
                        int to = nr2 * 8 + nf2;
                        int tp = b[to];
                        if (tp == 0) moves[n++] = make_move_enc(sq, to, 0);
                        else {
                            if ((tp > 0) != (turn == WHITE)) moves[n++] = make_move_enc(sq, to, 0);
                            break;
                        }
                        nr2 += bd[i][0]; nf2 += bd[i][1];
                    }
                }
            }
        }
    }
    if (turn == WHITE && b[4] == KING) {
        if ((pos.castling & WK) && b[7] == ROOK && b[5] == 0 && b[6] == 0 &&
            !is_attacked(pos, 4, BLACK) && !is_attacked(pos, 5, BLACK) && !is_attacked(pos, 6, BLACK))
            moves[n++] = make_move_enc(4, 6, 0);
        if ((pos.castling & WQ) && b[0] == ROOK && b[1] == 0 && b[2] == 0 && b[3] == 0 &&
            !is_attacked(pos, 4, BLACK) && !is_attacked(pos, 3, BLACK) && !is_attacked(pos, 2, BLACK))
            moves[n++] = make_move_enc(4, 2, 0);
    } else if (turn == BLACK && b[60] == -KING) {
        if ((pos.castling & BK) && b[63] == -ROOK && b[61] == 0 && b[62] == 0 &&
            !is_attacked(pos, 60, WHITE) && !is_attacked(pos, 61, WHITE) && !is_attacked(pos, 62, WHITE))
            moves[n++] = make_move_enc(60, 62, 0);
        if ((pos.castling & BQ) && b[56] == -ROOK && b[57] == 0 && b[58] == 0 && b[59] == 0 &&
            !is_attacked(pos, 60, WHITE) && !is_attacked(pos, 59, WHITE) && !is_attacked(pos, 58, WHITE))
            moves[n++] = make_move_enc(60, 58, 0);
    }
    return n;
}

inline void make_move(Position& pos, int m, Undo& u) {
    int frm = move_from(m), to = move_to(m), prom = move_prom(m);
    int8_t* b = pos.board;
    int turn = pos.turn;
    int piece = b[frm];
    int pt = piece > 0 ? piece : -piece;
    u.piece = (int8_t)piece;
    u.captured = 0;
    u.cap_sq = -1;
    u.castling = pos.castling;
    u.ep = pos.ep;
    u.halfmove = pos.halfmove;
    u.fullmove = pos.fullmove;
    u.turn = pos.turn;
    u.king_sq[0] = pos.king_sq[0];
    u.king_sq[1] = pos.king_sq[1];
    u.hash = pos.hash;
    uint64_t h = pos.hash;
    if (pos.ep >= 0) h ^= Z().ep[pos.ep & 7];
    int captured = b[to];
    int ep_sq = pos.ep;
    if (pt == PAWN && to == ep_sq && captured == 0 && (to & 7) != (frm & 7)) {
        int cap_sq = turn == WHITE ? to - 8 : to + 8;
        captured = b[cap_sq];
        b[cap_sq] = 0;
        u.captured = (int8_t)captured;
        u.cap_sq = cap_sq;
        h ^= Z().piece[piece_index(captured)][cap_sq];
    } else if (captured) {
        u.captured = (int8_t)captured;
    }
    b[frm] = 0;
    h ^= Z().piece[piece_index(piece)][frm];
    int placed = piece;
    if (pt == PAWN && prom) placed = turn * prom;
    b[to] = (int8_t)placed;
    h ^= Z().piece[piece_index(placed)][to];
    if (captured && u.cap_sq < 0) h ^= Z().piece[piece_index(captured)][to];
    if (pt == KING && (to - frm == 2 || frm - to == 2)) {
        int rf, rt;
        if (to > frm) { rf = frm + 3; rt = frm + 1; } else { rf = frm - 4; rt = frm - 1; }
        int rook = b[rf];
        b[rf] = 0;
        b[rt] = (int8_t)rook;
        h ^= Z().piece[piece_index(rook)][rf] ^ Z().piece[piece_index(rook)][rt];
    }
    if (pt == KING) pos.king_sq[king_idx(turn)] = to;
    int new_cast = pos.castling;
    if (frm == 4 || to == 4) new_cast &= ~(WK | WQ);
    if (frm == 60 || to == 60) new_cast &= ~(BK | BQ);
    if (frm == 0 || to == 0) new_cast &= ~WQ;
    if (frm == 7 || to == 7) new_cast &= ~WK;
    if (frm == 56 || to == 56) new_cast &= ~BQ;
    if (frm == 63 || to == 63) new_cast &= ~BK;
    if (new_cast != pos.castling) {
        h ^= Z().castle[pos.castling] ^ Z().castle[new_cast];
        pos.castling = new_cast;
    }
    pos.ep = -1;
    if (pt == PAWN && ((to - frm == 16) || (frm - to == 16))) {
        pos.ep = (frm + to) / 2;
        h ^= Z().ep[pos.ep & 7];
    }
    if (pt == PAWN || captured) pos.halfmove = 0;
    else pos.halfmove += 1;
    if (turn == BLACK) pos.fullmove += 1;
    pos.turn = -turn;
    h ^= Z().turn;
    pos.hash = h;
}

inline void unmake_move(Position& pos, int m, const Undo& u) {
    int frm = move_from(m), to = move_to(m);
    int8_t* b = pos.board;
    b[frm] = u.piece;
    if (u.cap_sq >= 0) {
        b[to] = 0;
        b[u.cap_sq] = u.captured;
    } else {
        b[to] = u.captured;
    }
    int piece = u.piece;
    int pt = piece > 0 ? piece : -piece;
    if (pt == KING && (to - frm == 2 || frm - to == 2)) {
        int rf, rt;
        if (to > frm) { rf = frm + 3; rt = frm + 1; } else { rf = frm - 4; rt = frm - 1; }
        b[rf] = b[rt];
        b[rt] = 0;
    }
    pos.castling = u.castling;
    pos.ep = u.ep;
    pos.halfmove = u.halfmove;
    pos.fullmove = u.fullmove;
    pos.turn = u.turn;
    pos.king_sq[0] = u.king_sq[0];
    pos.king_sq[1] = u.king_sq[1];
    pos.hash = u.hash;
}

inline int legal_moves(const Position& pos, int* moves, int* scratch = nullptr) {
    int buf[256];
    int* tmp = scratch ? scratch : buf;
    int n = pseudo_moves(pos, tmp);
    int out = 0;
    Position copy = pos;
    for (int i = 0; i < n; ++i) {
        int m = tmp[i];
        Undo u;
        make_move(copy, m, u);
        if (!is_attacked(copy, copy.king_sq[king_idx(-copy.turn)], copy.turn)) {
            moves[out++] = m;
        }
        unmake_move(copy, m, u);
    }
    return out;
}

inline uint64_t perft(Position& pos, int depth) {
    if (depth == 0) return 1;
    int moves[256];
    int n = legal_moves(pos, moves);
    if (depth == 1) return (uint64_t)n;
    uint64_t total = 0;
    for (int i = 0; i < n; ++i) {
        Undo u;
        make_move(pos, moves[i], u);
        total += perft(pos, depth - 1);
        unmake_move(pos, moves[i], u);
    }
    return total;
}

inline std::string move_uci(int m) {
    char f[3], t[3];
    square_name(move_from(m), f);
    square_name(move_to(m), t);
    std::string s = std::string(f) + t;
    int pr = move_prom(m);
    if (pr == KNIGHT) s += 'n';
    else if (pr == BISHOP) s += 'b';
    else if (pr == ROOK) s += 'r';
    else if (pr == QUEEN) s += 'q';
    return s;
}

inline bool has_legal_ep(const Position& pos) {
    if (pos.ep < 0) return false;
    int turn = pos.turn;
    int cands[2];
    if (turn == WHITE) { cands[0] = pos.ep - 9; cands[1] = pos.ep - 7; }
    else { cands[0] = pos.ep + 9; cands[1] = pos.ep + 7; }
    for (int i = 0; i < 2; ++i) {
        int frm = cands[i];
        if (frm < 0 || frm >= 64) continue;
        if (pos.board[frm] != turn * PAWN) continue;
        int df = (frm & 7) - (pos.ep & 7);
        if (df != 1 && df != -1) continue;
        Position copy = pos;
        Undo u;
        make_move(copy, make_move_enc(frm, pos.ep, 0), u);
        if (!is_attacked(copy, copy.king_sq[king_idx(turn)], -turn)) return true;
    }
    return false;
}

inline std::string to_fen(const Position& pos) {
    std::string out;
    static const char* chars = ".PNBRQKpnbrqk";
    for (int rank = 7; rank >= 0; --rank) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            int p = pos.board[rank * 8 + f];
            if (p == 0) { empty++; continue; }
            if (empty) { out += char('0' + empty); empty = 0; }
            int idx = p > 0 ? p : 6 - p;
            out += chars[idx];
        }
        if (empty) out += char('0' + empty);
        if (rank > 0) out += '/';
    }
    out += pos.turn == WHITE ? " w " : " b ";
    std::string cast;
    if (pos.castling & WK) cast += 'K';
    if (pos.castling & WQ) cast += 'Q';
    if (pos.castling & BK) cast += 'k';
    if (pos.castling & BQ) cast += 'q';
    out += cast.empty() ? "-" : cast;
    out += ' ';
    if (pos.ep >= 0 && has_legal_ep(pos)) {
        char sq[3];
        square_name(pos.ep, sq);
        out += sq;
    } else {
        out += '-';
    }
    out += ' ' + std::to_string(pos.halfmove) + ' ' + std::to_string(pos.fullmove);
    return out;
}

}  // namespace nz
