// NovaZero Phase 13 experimental engine: board, move generation, make/unmake, SEE.
// Independent C++17 implementation; no code from other engines is copied.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

namespace nz15 {

enum Color { WHITE = 0, BLACK = 1 };
enum PieceType { NO_TYPE = 0, PAWN = 1, KNIGHT = 2, BISHOP = 3, ROOK = 4, QUEEN = 5, KING = 6 };

constexpr int PIECE_VALUE[7] = {0, 100, 320, 330, 500, 900, 20000};

// Squares: a1 = 0 .. h8 = 63. Pieces: 0 empty, +1..+6 white, -1..-6 black.
using Move = uint32_t;
constexpr Move MOVE_NONE = 0;
inline Move make_move(int from, int to, int promo = 0) {
    return (Move)from | ((Move)to << 6) | ((Move)promo << 12);
}
inline int move_from(Move m) { return (int)(m & 63); }
inline int move_to(Move m) { return (int)((m >> 6) & 63); }
inline int move_promo(Move m) { return (int)((m >> 12) & 7); }

inline uint64_t bit(int sq) { return 1ULL << sq; }
inline int lsb(uint64_t b) { return __builtin_ctzll(b); }
inline int popcount(uint64_t b) { return __builtin_popcountll(b); }
inline int piece_color(int pc) { return pc > 0 ? WHITE : BLACK; }
inline int piece_type(int pc) { return pc > 0 ? pc : -pc; }

inline uint64_t ray_attacks(int sq, uint64_t occ, int dr, int df) {
    uint64_t a = 0;
    int r = (sq >> 3) + dr, f = (sq & 7) + df;
    while (r >= 0 && r < 8 && f >= 0 && f < 8) {
        int s = r * 8 + f;
        a |= bit(s);
        if (occ & bit(s)) break;
        r += dr;
        f += df;
    }
    return a;
}
inline uint64_t bishop_attacks(int sq, uint64_t occ) {
    return ray_attacks(sq, occ, 1, 1) | ray_attacks(sq, occ, 1, -1) |
           ray_attacks(sq, occ, -1, 1) | ray_attacks(sq, occ, -1, -1);
}
inline uint64_t rook_attacks(int sq, uint64_t occ) {
    return ray_attacks(sq, occ, 1, 0) | ray_attacks(sq, occ, -1, 0) |
           ray_attacks(sq, occ, 0, 1) | ray_attacks(sq, occ, 0, -1);
}

struct Tables {
    uint64_t knight_att[64];
    uint64_t king_att[64];
    uint64_t pawn_att[2][64];
    uint64_t zob_piece[12][64];
    uint64_t zob_side;
    uint64_t zob_castle[16];
    uint64_t zob_ep[8];
    int lmr[64][64];
};

inline uint64_t splitmix(uint64_t& x) {
    x += 0x9e3779b97f4a7c15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline const Tables& tables() {
    static Tables t;
    static bool init = false;
    if (init) return t;
    init = true;
    for (int sq = 0; sq < 64; ++sq) {
        int r = sq >> 3, f = sq & 7;
        t.knight_att[sq] = 0;
        t.king_att[sq] = 0;
        for (const auto& d : std::array<std::pair<int, int>, 8>{{
                 {1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}}}) {
            int nr = r + d.first, nf = f + d.second;
            if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) t.knight_att[sq] |= bit(nr * 8 + nf);
        }
        for (const auto& d : std::array<std::pair<int, int>, 8>{{{1, 1}, {1, 0}, {1, -1}, {0, -1},
                                                                 {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}}}) {
            int nr = r + d.first, nf = f + d.second;
            if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) t.king_att[sq] |= bit(nr * 8 + nf);
        }
        t.pawn_att[WHITE][sq] = 0;
        t.pawn_att[BLACK][sq] = 0;
        if (r < 7) {
            if (f > 0) t.pawn_att[WHITE][sq] |= bit(sq + 7);
            if (f < 7) t.pawn_att[WHITE][sq] |= bit(sq + 9);
        }
        if (r > 0) {
            if (f > 0) t.pawn_att[BLACK][sq] |= bit(sq - 9);
            if (f < 7) t.pawn_att[BLACK][sq] |= bit(sq - 7);
        }
    }
    uint64_t seed = 0x1234abcd9876ULL;
    for (int p = 0; p < 12; ++p)
        for (int sq = 0; sq < 64; ++sq) t.zob_piece[p][sq] = splitmix(seed);
    t.zob_side = splitmix(seed);
    for (int i = 0; i < 16; ++i) t.zob_castle[i] = splitmix(seed);
    for (int i = 0; i < 8; ++i) t.zob_ep[i] = splitmix(seed);
    for (int d = 0; d < 64; ++d) {
        for (int m = 0; m < 64; ++m) {
            if (d < 1 || m < 1) t.lmr[d][m] = 0;
            else {
                double v = 0.75 + std::log((double)d) * std::log((double)m) / 2.25;
                t.lmr[d][m] = (int)(v + 0.5);
            }
        }
    }
    return t;
}

inline int piece_index(int pc) { return (piece_color(pc) * 6) + (piece_type(pc) - 1); }

struct AccDelta {
    int n_remove = 0, n_add = 0;
    int rem_pc[4], rem_sq[4], add_pc[4], add_sq[4];
    void remove_piece(int pc, int sq) {
        if (n_remove < 4) { rem_pc[n_remove] = pc; rem_sq[n_remove] = sq; n_remove++; }
    }
    void add_piece(int pc, int sq) {
        if (n_add < 4) { add_pc[n_add] = pc; add_sq[n_add] = sq; n_add++; }
    }
};

struct Undo {
    uint64_t key;
    int castling, ep, halfmove;
    int moved, captured, captured_sq;
    int rook_from, rook_to;
    int from, to, promo;
};

struct MoveList {
    Move moves[256];
    int n = 0;
    inline void add(Move m) { moves[n++] = m; }
};

struct Position {
    int8_t board[64];
    uint64_t by_type[2][7];
    uint64_t occ[2];
    uint64_t all;
    int side;
    int castling;  // 1=WK 2=WQ 4=BK 8=BQ
    int ep;        // -1 or square
    int halfmove;
    int fullmove;
    uint64_t key;

    Undo hist[1024];
    int hist_len = 0;
    uint64_t pos_keys[1024];
    int pos_key_len = 0;

    uint64_t compute_key() const {
        const Tables& t = tables();
        uint64_t k = 0;
        for (int sq = 0; sq < 64; ++sq)
            if (board[sq]) k ^= t.zob_piece[piece_index(board[sq])][sq];
        if (side == BLACK) k ^= t.zob_side;
        k ^= t.zob_castle[castling];
        if (ep >= 0) k ^= t.zob_ep[ep & 7];
        return k;
    }

    void clear() {
        std::memset(board, 0, sizeof(board));
        std::memset(by_type, 0, sizeof(by_type));
        occ[0] = occ[1] = 0;
        all = 0;
        side = WHITE;
        castling = 0;
        ep = -1;
        halfmove = 0;
        fullmove = 1;
        key = 0;
        hist_len = 0;
        pos_key_len = 0;
    }

    inline void put_piece(int sq, int pc) {
        board[sq] = (int8_t)pc;
        int c = piece_color(pc), t = piece_type(pc);
        by_type[c][t] |= bit(sq);
        occ[c] |= bit(sq);
        all |= bit(sq);
    }
    inline void remove_piece(int sq) {
        int pc = board[sq];
        if (!pc) return;
        int c = piece_color(pc), t = piece_type(pc);
        by_type[c][t] &= ~bit(sq);
        occ[c] &= ~bit(sq);
        all &= ~bit(sq);
        board[sq] = 0;
    }
    inline int king_sq(int c) const { return lsb(by_type[c][KING]); }

    bool set_fen(const std::string& fen) {
        clear();
        int rank = 7, file = 0, i = 0, n = (int)fen.size();
        for (; i < n && fen[i] != ' '; ++i) {
            char c = fen[i];
            if (c == '/') {
                rank--;
                file = 0;
            } else if (c >= '1' && c <= '8') {
                file += c - '0';
            } else {
                if (rank < 0 || rank > 7 || file > 7) return false;
                int pc = 0;
                switch (c) {
                    case 'P': pc = PAWN; break;
                    case 'N': pc = KNIGHT; break;
                    case 'B': pc = BISHOP; break;
                    case 'R': pc = ROOK; break;
                    case 'Q': pc = QUEEN; break;
                    case 'K': pc = KING; break;
                    case 'p': pc = -PAWN; break;
                    case 'n': pc = -KNIGHT; break;
                    case 'b': pc = -BISHOP; break;
                    case 'r': pc = -ROOK; break;
                    case 'q': pc = -QUEEN; break;
                    case 'k': pc = -KING; break;
                    default: return false;
                }
                put_piece(rank * 8 + file, pc);
                file++;
            }
        }
        if (i >= n) return false;
        while (i < n && fen[i] == ' ') ++i;
        if (i >= n) return false;
        side = (fen[i] == 'b') ? BLACK : WHITE;
        while (i < n && fen[i] != ' ') ++i;
        if (i < n) ++i;
        castling = 0;
        if (i < n && fen[i] != '-') {
            for (; i < n && fen[i] != ' '; ++i) {
                if (fen[i] == 'K') castling |= 1;
                else if (fen[i] == 'Q') castling |= 2;
                else if (fen[i] == 'k') castling |= 4;
                else if (fen[i] == 'q') castling |= 8;
            }
        }
        while (i < n && fen[i] != ' ') ++i;
        if (i < n) ++i;
        ep = -1;
        if (i < n && fen[i] != '-') {
            if (i + 1 < n && fen[i] >= 'a' && fen[i] <= 'h' && fen[i + 1] >= '1' && fen[i + 1] <= '8')
                ep = (fen[i + 1] - '1') * 8 + (fen[i] - 'a');
            while (i < n && fen[i] != ' ') ++i;
        }
        while (i < n && fen[i] != ' ') ++i;
        if (i < n) ++i;
        halfmove = 0;
        fullmove = 1;
        if (i < n) {
            halfmove = atoi(fen.c_str() + i);
            while (i < n && fen[i] != ' ') ++i;
            if (i < n) ++i;
            if (i < n) fullmove = atoi(fen.c_str() + i);
        }
        key = compute_key();
        hist_len = 0;
        pos_key_len = 0;
        pos_keys[pos_key_len++] = key;
        return true;
    }

    std::string to_fen() const {
        static const char* names = "PNBRQK";
        std::string out;
        for (int rank = 7; rank >= 0; --rank) {
            int empty = 0;
            for (int file = 0; file < 8; ++file) {
                int pc = board[rank * 8 + file];
                if (!pc) { empty++; continue; }
                if (empty) { out += char('0' + empty); empty = 0; }
                char c = names[piece_type(pc) - 1];
                if (pc < 0) c = (char)(c - 'A' + 'a');
                out += c;
            }
            if (empty) out += char('0' + empty);
            if (rank) out += '/';
        }
        out += side == WHITE ? " w " : " b ";
        if (!castling) out += '-';
        else {
            if (castling & 1) out += 'K';
            if (castling & 2) out += 'Q';
            if (castling & 4) out += 'k';
            if (castling & 8) out += 'q';
        }
        out += ' ';
        if (ep >= 0) { out += char('a' + (ep & 7)); out += char('1' + (ep >> 3)); }
        else out += '-';
        out += ' ' + std::to_string(halfmove) + ' ' + std::to_string(fullmove);
        return out;
    }

    bool attacked(int sq, int by) const {
        const Tables& t = tables();
        if (t.pawn_att[by ^ 1][sq] & by_type[by][PAWN]) return true;
        if (t.knight_att[sq] & by_type[by][KNIGHT]) return true;
        if (t.king_att[sq] & by_type[by][KING]) return true;
        uint64_t bq = by_type[by][BISHOP] | by_type[by][QUEEN];
        if (bq && (bishop_attacks(sq, all) & bq)) return true;
        uint64_t rq = by_type[by][ROOK] | by_type[by][QUEEN];
        if (rq && (rook_attacks(sq, all) & rq)) return true;
        return false;
    }
    bool in_check() const { return attacked(king_sq(side), side ^ 1); }

    bool is_repetition() const {
        int limit = std::min(halfmove, pos_key_len - 1);
        for (int i = pos_key_len - 3; i >= pos_key_len - 1 - limit && i >= 0; i -= 2)
            if (pos_keys[i] == key) return true;
        return false;
    }

    bool insufficient_material() const {
        uint64_t minor = by_type[WHITE][KNIGHT] | by_type[WHITE][BISHOP] |
                         by_type[BLACK][KNIGHT] | by_type[BLACK][BISHOP];
        uint64_t others = all & ~(by_type[WHITE][KING] | by_type[BLACK][KING] | minor);
        if (others) return false;
        int nm = popcount(by_type[WHITE][KNIGHT]) + popcount(by_type[WHITE][BISHOP]) +
                 popcount(by_type[BLACK][KNIGHT]) + popcount(by_type[BLACK][BISHOP]);
        if (nm <= 1) return true;
        if (popcount(by_type[WHITE][KNIGHT]) + popcount(by_type[BLACK][KNIGHT]) == 0) {
            uint64_t b = by_type[WHITE][BISHOP] | by_type[BLACK][BISHOP];
            bool same_color = true;
            int first = -1;
            while (b) {
                int s = lsb(b);
                b &= b - 1;
                int c = ((s >> 3) + (s & 7)) & 1;
                if (first < 0) first = c;
                else if (first != c) same_color = false;
            }
            if (same_color) return true;
        }
        return false;
    }

    bool is_draw() const { return halfmove >= 100 || insufficient_material(); }

    void generate_moves(MoveList& ml) const {
        const Tables& t = tables();
        const int us = side, them = us ^ 1;
        const uint64_t own = occ[us], enemy = occ[them];

        // Pawns.
        int up = us == WHITE ? 8 : -8;
        int start_rank = us == WHITE ? 1 : 6;
        int promo_rank = us == WHITE ? 6 : 1;
        uint64_t pawns = by_type[us][PAWN];
        while (pawns) {
            int sq = lsb(pawns);
            pawns &= pawns - 1;
            int r = sq >> 3, f = sq & 7;
            int to1 = sq + up;
            if (!board[to1]) {
                if (r == promo_rank) {
                    for (int pr : {QUEEN, ROOK, BISHOP, KNIGHT}) ml.add(make_move(sq, to1, pr));
                } else {
                    ml.add(make_move(sq, to1));
                    if (r == start_rank && !board[to1 + up]) ml.add(make_move(sq, to1 + up));
                }
            }
            for (int df : {-1, 1}) {
                int nf = f + df;
                if (nf < 0 || nf > 7) continue;
                int to = to1 + df;
                if (board[to] && piece_color(board[to]) == them) {
                    if (r == promo_rank) {
                        for (int pr : {QUEEN, ROOK, BISHOP, KNIGHT}) ml.add(make_move(sq, to, pr));
                    } else {
                        ml.add(make_move(sq, to));
                    }
                } else if (ep >= 0 && to == ep && !board[to]) {
                    ml.add(make_move(sq, to));
                }
            }
        }
        // Knights.
        uint64_t b = by_type[us][KNIGHT];
        while (b) {
            int sq = lsb(b);
            b &= b - 1;
            uint64_t a = t.knight_att[sq] & ~own;
            while (a) { int to = lsb(a); a &= a - 1; ml.add(make_move(sq, to)); }
        }
        // Bishops / rooks / queens.
        b = by_type[us][BISHOP];
        while (b) {
            int sq = lsb(b);
            b &= b - 1;
            uint64_t a = bishop_attacks(sq, all) & ~own;
            while (a) { int to = lsb(a); a &= a - 1; ml.add(make_move(sq, to)); }
        }
        b = by_type[us][ROOK];
        while (b) {
            int sq = lsb(b);
            b &= b - 1;
            uint64_t a = rook_attacks(sq, all) & ~own;
            while (a) { int to = lsb(a); a &= a - 1; ml.add(make_move(sq, to)); }
        }
        b = by_type[us][QUEEN];
        while (b) {
            int sq = lsb(b);
            b &= b - 1;
            uint64_t a = (bishop_attacks(sq, all) | rook_attacks(sq, all)) & ~own;
            while (a) { int to = lsb(a); a &= a - 1; ml.add(make_move(sq, to)); }
        }
        // King.
        b = by_type[us][KING];
        while (b) {
            int sq = lsb(b);
            b &= b - 1;
            uint64_t a = t.king_att[sq] & ~own;
            while (a) { int to = lsb(a); a &= a - 1; ml.add(make_move(sq, to)); }
        }
        // Castling.
        if (us == WHITE) {
            if ((castling & 1) && !(all & (bit(5) | bit(6))) &&
                (by_type[WHITE][ROOK] & bit(7)) && !attacked(4, BLACK) && !attacked(5, BLACK) && !attacked(6, BLACK))
                ml.add(make_move(4, 6));
            if ((castling & 2) && !(all & (bit(1) | bit(2) | bit(3))) &&
                (by_type[WHITE][ROOK] & bit(0)) && !attacked(4, BLACK) && !attacked(3, BLACK) && !attacked(2, BLACK))
                ml.add(make_move(4, 2));
        } else {
            if ((castling & 4) && !(all & (bit(61) | bit(62))) &&
                (by_type[BLACK][ROOK] & bit(63)) && !attacked(60, WHITE) && !attacked(61, WHITE) && !attacked(62, WHITE))
                ml.add(make_move(60, 62));
            if ((castling & 8) && !(all & (bit(57) | bit(58) | bit(59))) &&
                (by_type[BLACK][ROOK] & bit(56)) && !attacked(60, WHITE) && !attacked(59, WHITE) && !attacked(58, WHITE))
                ml.add(make_move(60, 58));
        }
    }

    // Returns false (position restored) if the move leaves own king in check.
    bool make(Move m, AccDelta* delta = nullptr) {
        int us = side, them = us ^ 1;
        int from = move_from(m), to = move_to(m), promo = move_promo(m);
        int pc = board[from];
        if (!pc || piece_color(pc) != us) return false;
        int pt = piece_type(pc);
        Undo& u = hist[hist_len];
        u.key = key;
        u.castling = castling;
        u.ep = ep;
        u.halfmove = halfmove;
        u.moved = pc;
        u.captured = 0;
        u.captured_sq = -1;
        u.rook_from = -1;
        u.rook_to = -1;
        u.from = from;
        u.to = to;
        u.promo = promo;

        int cap_sq = to;
        if (pt == PAWN && ep >= 0 && to == ep && board[to] == 0 && ((to & 7) != (from & 7)))
            cap_sq = to + (us == WHITE ? -8 : 8);
        int cap_pc = board[cap_sq];
        if (cap_pc) {
            u.captured = cap_pc;
            u.captured_sq = cap_sq;
            if (delta) delta->remove_piece(cap_pc, cap_sq);
            remove_piece(cap_sq);
        }
        if (pt == KING && std::abs((to & 7) - (from & 7)) == 2) {
            int rf, rt;
            if (to > from) {
                rf = (us == WHITE) ? 7 : 63;
                rt = (us == WHITE) ? 5 : 61;
            } else {
                rf = (us == WHITE) ? 0 : 56;
                rt = (us == WHITE) ? 3 : 59;
            }
            int rook_pc = board[rf];
            u.rook_from = rf;
            u.rook_to = rt;
            if (delta) {
                delta->remove_piece(rook_pc, rf);
                delta->add_piece(rook_pc, rt);
            }
            remove_piece(rf);
            put_piece(rt, rook_pc);
        }
        if (delta) delta->remove_piece(pc, from);
        remove_piece(from);
        int placed = promo ? (us == WHITE ? promo : -promo) : pc;
        put_piece(to, placed);
        if (delta) delta->add_piece(placed, to);

        if (pt == KING) castling &= (us == WHITE) ? ~3 : ~12;
        if (from == 0 || to == 0) castling &= ~2;
        if (from == 7 || to == 7) castling &= ~1;
        if (from == 56 || to == 56) castling &= ~8;
        if (from == 63 || to == 63) castling &= ~4;

        if (pt == PAWN && std::abs(to - from) == 16) ep = (from + to) / 2;
        else ep = -1;

        if (pt == PAWN || cap_pc) halfmove = 0;
        else halfmove++;
        if (us == BLACK) fullmove++;
        side = them;
        key = compute_key();

        if (attacked(king_sq(us), them)) {
            undo_apply(hist_len);
            return false;
        }
        hist_len++;
        pos_keys[pos_key_len++] = key;
        return true;
    }

    void undo_apply(int h) {
        const Undo& u = hist[h];
        side ^= 1;
        if (side == BLACK) fullmove--;
        remove_piece(u.to);
        put_piece(u.from, u.moved);
        if (u.captured) put_piece(u.captured_sq, u.captured);
        if (u.rook_from >= 0) {
            int rpc = board[u.rook_to];
            remove_piece(u.rook_to);
            put_piece(u.rook_from, rpc);
        }
        key = u.key;
        castling = u.castling;
        ep = u.ep;
        halfmove = u.halfmove;
    }

    void unmake_move() {
        undo_apply(hist_len - 1);
        hist_len--;
        pos_key_len--;
    }

    void make_null() {
        Undo& u = hist[hist_len];
        u.key = key;
        u.castling = castling;
        u.ep = ep;
        u.halfmove = halfmove;
        u.moved = 0;
        u.captured = 0;
        u.captured_sq = -1;
        u.rook_from = -1;
        u.rook_to = -1;
        u.from = u.to = 0;
        u.promo = 0;
        ep = -1;
        halfmove++;
        side ^= 1;
        key = compute_key();
        hist_len++;
        pos_keys[pos_key_len++] = key;
    }
    void unmake_null() {
        const Undo& u = hist[hist_len - 1];
        hist_len--;
        pos_key_len--;
        key = u.key;
        castling = u.castling;
        ep = u.ep;
        halfmove = u.halfmove;
        side ^= 1;
    }

    Move find_move(int from, int to, int promo) const {
        MoveList ml;
        generate_moves(ml);
        for (int i = 0; i < ml.n; ++i) {
            Move m = ml.moves[i];
            if (move_from(m) == from && move_to(m) == to && move_promo(m) == promo) return m;
        }
        return MOVE_NONE;
    }

    std::string move_to_uci(Move m) const {
        std::string s;
        s += char('a' + (move_from(m) & 7));
        s += char('1' + (move_from(m) >> 3));
        s += char('a' + (move_to(m) & 7));
        s += char('1' + (move_to(m) >> 3));
        int pr = move_promo(m);
        if (pr) s += "nbrq"[pr - 2];
        return s;
    }
};

inline int least_valuable_attacker(const Position& p, int sq, uint64_t occ, int color, int* from_sq) {
    const Tables& t = tables();
    uint64_t a = t.pawn_att[color ^ 1][sq] & p.by_type[color][PAWN] & occ;
    if (a) { *from_sq = lsb(a); return PAWN; }
    a = t.knight_att[sq] & p.by_type[color][KNIGHT] & occ;
    if (a) { *from_sq = lsb(a); return KNIGHT; }
    uint64_t b = bishop_attacks(sq, occ) & p.by_type[color][BISHOP] & occ;
    if (b) { *from_sq = lsb(b); return BISHOP; }
    uint64_t r = rook_attacks(sq, occ) & p.by_type[color][ROOK] & occ;
    if (r) { *from_sq = lsb(r); return ROOK; }
    uint64_t q = (bishop_attacks(sq, occ) | rook_attacks(sq, occ)) & p.by_type[color][QUEEN] & occ;
    if (q) { *from_sq = lsb(q); return QUEEN; }
    uint64_t k = t.king_att[sq] & p.by_type[color][KING] & occ;
    if (k) { *from_sq = lsb(k); return KING; }
    return 0;
}

inline int see(const Position& p, Move m) {
    int from = move_from(m), to = move_to(m);
    int mover = p.board[from];
    if (!mover) return 0;
    int us = piece_color(mover), pt = piece_type(mover);
    int gain[40];
    int d = 0;
    int cap = p.board[to] ? piece_type(p.board[to]) : ((pt == PAWN && to == p.ep) ? PAWN : 0);
    gain[0] = cap ? PIECE_VALUE[cap] : 0;
    int promo = move_promo(m);
    if (promo) gain[0] += PIECE_VALUE[promo] - PIECE_VALUE[PAWN];
    uint64_t occ = p.all ^ bit(from) ^ bit(to);
    int stm = us ^ 1;
    int cur_type = pt;
    while (true) {
        int fs = -1;
        int at = least_valuable_attacker(p, to, occ, stm, &fs);
        if (!at) break;
        d++;
        gain[d] = PIECE_VALUE[cur_type] - gain[d - 1];
        if (std::max(-gain[d - 1], gain[d]) < 0) break;
        occ ^= bit(fs);
        cur_type = at;
        stm ^= 1;
        if (cur_type == KING) break;
        if (d >= 38) break;
    }
    while (d > 0) {
        gain[d - 1] = -std::max(-gain[d - 1], gain[d]);
        d--;
    }
    return gain[0];
}

inline uint64_t perft(const Position& pos, int depth) {
    if (depth == 0) return 1;
    MoveList ml;
    pos.generate_moves(ml);
    uint64_t nodes = 0;
    Position next;
    for (int i = 0; i < ml.n; ++i) {
        next = pos;
        if (!next.make(ml.moves[i])) continue;
        nodes += perft(next, depth - 1);
    }
    return nodes;
}

}  // namespace nz15
