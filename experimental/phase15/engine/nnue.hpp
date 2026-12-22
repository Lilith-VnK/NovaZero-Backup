// NovaZero Phase 15 experimental engine: NNUE inference.
// Supports legacy Phase 13/14 models (NZ13HKP1 / NZ14NNU1) and Phase 15 models (NZ15NNU1):
//   layout 0: legacy perspective-split hybrid (1728 inputs)
//   layout 1: shared perspective hybrid (864 inputs)
//   layout 2: shared perspective hybrid, horizontally mirrored by own-king file (864 inputs)
//   layout 3: legacy hybrid + king-bucket piece-square (14016 inputs, NZ14)
//   layout 4: legacy per-king-bucket piece-square (nb = IN / 1536)
//   act 0: ReLU, 1: clipped ReLU (0..1), 2: squared clipped ReLU (SCReLU)
#pragma once

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "board.hpp"

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define NZ15_USE_AVX2 1
#endif

namespace nz15 {

constexpr int NNUE_FEAT_UNIT = 12 * 64;           // (own/opp x piece 6) x square 64
constexpr int NNUE_PARTS = 2 * NNUE_FEAT_UNIT;    // 1,536 features per king bucket
constexpr int NNUE_MAX_H = 256;
constexpr int NNUE_MAX_H2 = 64;

// King buckets: nb == 64 uses the exact king square, otherwise nb == 8 mirrors the file to a-d
// and splits by rank half (0-3 / 4-7). All values are taken after the perspective mirror.
inline int king_bucket(int persp, int king_sq, int nb) {
    int k = (persp == WHITE) ? king_sq : (king_sq ^ 56);
    if (nb == 64) return k;
    if (nb == 8) {
        int f = k & 7, r = k >> 3;
        return (r >= 4 ? 4 : 0) + (f < 4 ? f : 7 - f);
    }
    return k % nb;
}

constexpr int HYBRID_IN = 2 * 12 * 64 + 2 * 8 * 12;  // 1,728
constexpr int KBPS_UNIT = 8 * 12 * 64;               // 6,144 per perspective
constexpr int HYB2_IN = HYBRID_IN + 2 * KBPS_UNIT;   // 14,016
constexpr int SHARED_IN = 12 * 64 + 8 * 12;          // 864

inline int hybrid_base_feature(int persp, int pc, int sq) {
    int pt = piece_type(pc) - 1;
    int own = (piece_color(pc) == persp) ? 0 : 1;
    int s = (persp == WHITE) ? sq : (sq ^ 56);
    return persp * 768 + (own * 6 + pt) * 64 + s;
}

inline int hybrid_king_feature(int persp, int king_sq, int pc) {
    int pt = piece_type(pc) - 1;
    int own = (piece_color(pc) == persp) ? 0 : 1;
    int kb = king_bucket(persp, king_sq, 8);
    return 2 * 12 * 64 + persp * 96 + kb * 12 + (own * 6 + pt);
}

inline int kbps_feature(int persp, int king_sq, int pc, int sq) {
    int pt = piece_type(pc) - 1;
    int own = (piece_color(pc) == persp) ? 0 : 1;
    int kb = king_bucket(persp, king_sq, 8);
    int s = (persp == WHITE) ? sq : (sq ^ 56);
    return HYBRID_IN + persp * KBPS_UNIT + ((kb * 12 + own * 6 + pt) * 64 + s);
}

// persp: 0 = white, 1 = black. king_sq is the king of the perspective side in real board coords.
inline int nnue_feature(int persp, int king_sq, int pc, int sq, int nb) {
    int pt = piece_type(pc) - 1;
    int own = (piece_color(pc) == persp) ? 0 : 1;
    int k = king_bucket(persp, king_sq, nb);
    int s = (persp == WHITE) ? sq : (sq ^ 56);
    return persp * (nb * NNUE_FEAT_UNIT) + ((k * 12 + own * 6 + pt) * 64 + s);
}

// Shared-perspective features: weights are shared between white and black perspectives.
// With mirror = true the board is flipped horizontally when the perspective king sits on e-h.
inline int shared_base_feature(int persp, int king_sq, int pc, int sq, bool mirror) {
    int pt = piece_type(pc) - 1;
    int own = (piece_color(pc) == persp) ? 0 : 1;
    int s = (persp == WHITE) ? sq : (sq ^ 56);
    if (mirror) {
        int k = (persp == WHITE) ? king_sq : (king_sq ^ 56);
        if ((k & 7) >= 4) s ^= 7;
    }
    return (own * 6 + pt) * 64 + s;
}

inline int shared_king_feature(int persp, int king_sq, int pc) {
    int pt = piece_type(pc) - 1;
    int own = (piece_color(pc) == persp) ? 0 : 1;
    int kb = king_bucket(persp, king_sq, 8);
    return 768 + kb * 12 + (own * 6 + pt);
}

inline float apply_act(float x, int act) {
    if (act == 1) return x <= 0.0f ? 0.0f : (x >= 1.0f ? 1.0f : x);
    if (act == 2) {
        float c = x <= 0.0f ? 0.0f : (x >= 1.0f ? 1.0f : x);
        return c * c;
    }
    return x > 0.0f ? x : 0.0f;
}

struct NnueWeights {
    int IN = 0, H = 0, H2 = 0;
    int act = 0, layout = 0;
    float out_scale = 100.0f;
    std::vector<float> emb, b0, w1, b1, w2;
    float b2 = 0.0f;
    bool loaded = false;

    void init_zero() {
        IN = NNUE_PARTS;
        H = 128;
        H2 = 32;
        act = 0;
        layout = 4;
        out_scale = 100.0f;
        emb.assign((size_t)IN * H, 0.0f);
        b0.assign(H, 0.0f);
        w1.assign((size_t)H2 * H, 0.0f);
        b1.assign(H2, 0.0f);
        w2.assign(H2, 0.0f);
        b2 = 0.0f;
        loaded = false;
    }

    bool load(const std::string& path) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { init_zero(); return false; }
        char magic[8];
        int32_t ver = 0, in = 0, h = 0, h2 = 0, a = 0, lay = -1;
        float scale = 100.0f;
        bool ok = fread(magic, 1, 8, f) == 8 && fread(&ver, 4, 1, f) == 1 &&
                  fread(&in, 4, 1, f) == 1 && fread(&h, 4, 1, f) == 1 &&
                  fread(&h2, 4, 1, f) == 1 && fread(&scale, 4, 1, f) == 1;
        bool is15 = ok && std::memcmp(magic, "NZ15NNU1", 8) == 0;
        if (is15) {
            ok = fread(&a, 4, 1, f) == 1 && fread(&lay, 4, 1, f) == 1;
        } else if (ok && (std::memcmp(magic, "NZ13HKP1", 8) == 0 || std::memcmp(magic, "NZ14NNU1", 8) == 0)) {
            a = 0;
            if (in == HYBRID_IN) lay = 0;
            else if (in == HYB2_IN) lay = 3;
            else lay = 4;
        } else {
            ok = false;
        }
        bool shape_ok = false;
        if (lay == 0) shape_ok = (in == HYBRID_IN);
        else if (lay == 1 || lay == 2) shape_ok = (in == SHARED_IN);
        else if (lay == 3) shape_ok = (in == HYB2_IN);
        else if (lay == 4) shape_ok = (in > 0 && in % NNUE_PARTS == 0 && (in / NNUE_PARTS) >= 1 && (in / NNUE_PARTS) <= 64);
        if (!ok || ver != 1 || !shape_ok || h < 1 || h > NNUE_MAX_H || h2 < 1 || h2 > NNUE_MAX_H2 ||
            a < 0 || a > 2) {
            fclose(f);
            init_zero();
            return false;
        }
        IN = in; H = h; H2 = h2; out_scale = scale; act = a; layout = lay;
        emb.resize((size_t)IN * H);
        b0.resize(H);
        w1.resize((size_t)H2 * H);
        b1.resize(H2);
        w2.resize(H2);
        ok = fread(emb.data(), 4, emb.size(), f) == emb.size() &&
             fread(b0.data(), 4, b0.size(), f) == b0.size() &&
             fread(w1.data(), 4, w1.size(), f) == w1.size() &&
             fread(b1.data(), 4, b1.size(), f) == b1.size() &&
             fread(w2.data(), 4, w2.size(), f) == w2.size() &&
             fread(&b2, 4, 1, f) == 1;
        fclose(f);
        loaded = ok;
        if (!ok) init_zero();
        return ok;
    }
};

inline void nnue_add_row(float* a, const float* r, float sign, int n) {
#if NZ15_USE_AVX2
    __m256 s = _mm256_set1_ps(sign);
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        __m256 va = _mm256_loadu_ps(a + j);
        __m256 vr = _mm256_loadu_ps(r + j);
        _mm256_storeu_ps(a + j, _mm256_fmadd_ps(vr, s, va));
    }
    for (; j < n; ++j) a[j] += sign * r[j];
#else
    for (int j = 0; j < n; ++j) a[j] += sign * r[j];
#endif
}

inline float nnue_dot(const float* a, const float* b, int n) {
#if NZ15_USE_AVX2
    __m256 sum = _mm256_setzero_ps();
    int j = 0;
    for (; j + 8 <= n; j += 8) sum = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), sum);
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, sum);
    float s = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    for (; j < n; ++j) s += a[j] * b[j];
    return s;
#else
    float s = 0.0f;
    for (int j = 0; j < n; ++j) s += a[j] * b[j];
    return s;
#endif
}

inline void acc_add_piece(int persp, int king_sq, int pc, int sq, int nb, float sign, float* a, const NnueWeights& w) {
    int f0, f1;
    if (w.layout == 0) {
        f0 = hybrid_base_feature(persp, pc, sq);
        f1 = hybrid_king_feature(persp, king_sq, pc);
    } else if (w.layout == 1 || w.layout == 2) {
        f0 = shared_base_feature(persp, king_sq, pc, sq, w.layout == 2);
        f1 = shared_king_feature(persp, king_sq, pc);
    } else if (w.layout == 3) {
        f0 = hybrid_base_feature(persp, pc, sq);
        f1 = hybrid_king_feature(persp, king_sq, pc);
        int f2 = kbps_feature(persp, king_sq, pc, sq);
        nnue_add_row(a, &w.emb[(size_t)f0 * w.H], sign, w.H);
        nnue_add_row(a, &w.emb[(size_t)f1 * w.H], sign, w.H);
        nnue_add_row(a, &w.emb[(size_t)f2 * w.H], sign, w.H);
        return;
    } else {
        int f = nnue_feature(persp, king_sq, pc, sq, nb);
        nnue_add_row(a, &w.emb[(size_t)f * w.H], sign, w.H);
        return;
    }
    nnue_add_row(a, &w.emb[(size_t)f0 * w.H], sign, w.H);
    nnue_add_row(a, &w.emb[(size_t)f1 * w.H], sign, w.H);
}

inline void acc_refresh_one(float* a, const Position& pos, int persp, const NnueWeights& w) {
    std::memcpy(a, w.b0.data(), sizeof(float) * w.H);
    int ksq = pos.king_sq(persp);
    int nb = w.IN / NNUE_PARTS;
    for (int sq = 0; sq < 64; ++sq) {
        int pc = pos.board[sq];
        if (!pc) continue;
        acc_add_piece(persp, ksq, pc, sq, nb, 1.0f, a, w);
    }
}

inline void acc_refresh(float* a0, float* a1, const Position& pos, const NnueWeights& w) {
    acc_refresh_one(a0, pos, WHITE, w);
    acc_refresh_one(a1, pos, BLACK, w);
}

// pos_after is the position after the move that produced delta d.
inline void acc_apply_delta(float* dst0, float* dst1, const float* src0, const float* src1,
                            const AccDelta& d, const Position& pos_after, const NnueWeights& w) {
    bool king_moved[2] = {false, false};
    for (int i = 0; i < d.n_remove; ++i)
        if (piece_type(d.rem_pc[i]) == KING) king_moved[piece_color(d.rem_pc[i])] = true;
    for (int i = 0; i < d.n_add; ++i)
        if (piece_type(d.add_pc[i]) == KING) king_moved[piece_color(d.add_pc[i])] = true;
    float* dst[2] = {dst0, dst1};
    const float* src[2] = {src0, src1};
    for (int persp = 0; persp < 2; ++persp) {
        if (king_moved[persp]) {
            acc_refresh_one(dst[persp], pos_after, persp, w);
            continue;
        }
        std::memcpy(dst[persp], src[persp], sizeof(float) * w.H);
        int ksq = pos_after.king_sq(persp);
        int nb = w.IN / NNUE_PARTS;
        for (int i = 0; i < d.n_remove; ++i)
            acc_add_piece(persp, ksq, d.rem_pc[i], d.rem_sq[i], nb, -1.0f, dst[persp], w);
        for (int i = 0; i < d.n_add; ++i)
            acc_add_piece(persp, ksq, d.add_pc[i], d.add_sq[i], nb, 1.0f, dst[persp], w);
    }
}

inline float nnue_forward(const float* acc_persp, const NnueWeights& w) {
    alignas(64) float h1[NNUE_MAX_H];
    for (int j = 0; j < w.H; ++j) h1[j] = apply_act(acc_persp[j], w.act);
    float out = w.b2;
    for (int k = 0; k < w.H2; ++k) {
        float s = w.b1[k] + nnue_dot(&w.w1[(size_t)k * w.H], h1, w.H);
        out += w.w2[k] * apply_act(s, w.act);
    }
    return out * w.out_scale;
}

}  // namespace nz15
