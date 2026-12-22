// NovaZero Phase 12 experimental engine: 768-input perspective NNUE (float32, incremental).
#pragma once

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "board.hpp"

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define NZ12_USE_AVX2 1
#endif

namespace nz12 {

constexpr int NNUE_IN = 1536;  // 2 perspectives x (own/opponent 2 x piece 6 x square 64)
constexpr int NNUE_MAX_H = 256;
constexpr int NNUE_MAX_H2 = 64;

inline int nnue_feature(int persp, int pc, int sq) {
    int pt = piece_type(pc) - 1;
    int own = ((pc > 0 ? WHITE : BLACK) == persp) ? 0 : 1;
    int s = (persp == WHITE) ? sq : (sq ^ 56);
    return persp * 768 + own * 384 + pt * 64 + s;
}

struct NnueWeights {
    int IN = 0, H = 0, H2 = 0;
    float out_scale = 100.0f;
    std::vector<float> emb, b0, w1, b1, w2;
    float b2 = 0.0f;
    bool loaded = false;

    void init_zero() {
        IN = NNUE_IN;
        H = NNUE_MAX_H;
        H2 = 32;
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
        int32_t ver = 0, in = 0, h = 0, h2 = 0;
        float scale = 100.0f;
        bool ok = fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "NZ12NNUE", 8) == 0 &&
                  fread(&ver, 4, 1, f) == 1 && fread(&in, 4, 1, f) == 1 &&
                  fread(&h, 4, 1, f) == 1 && fread(&h2, 4, 1, f) == 1 &&
                  fread(&scale, 4, 1, f) == 1;
        if (!ok || ver != 1 || in != NNUE_IN || h < 1 || h > NNUE_MAX_H || h2 < 1 || h2 > NNUE_MAX_H2) {
            fclose(f);
            init_zero();
            return false;
        }
        IN = in; H = h; H2 = h2; out_scale = scale;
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
#if NZ12_USE_AVX2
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
#if NZ12_USE_AVX2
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

inline float clamp01(float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); }

inline void acc_add_piece(float* a0, float* a1, int pc, int sq, const NnueWeights& w, float sign) {
    int f0 = nnue_feature(WHITE, pc, sq);
    int f1 = nnue_feature(BLACK, pc, sq);
    nnue_add_row(a0, &w.emb[(size_t)f0 * w.H], sign, w.H);
    nnue_add_row(a1, &w.emb[(size_t)f1 * w.H], sign, w.H);
}

inline void acc_refresh(float* a0, float* a1, const Position& pos, const NnueWeights& w) {
    std::memcpy(a0, w.b0.data(), sizeof(float) * w.H);
    std::memcpy(a1, w.b0.data(), sizeof(float) * w.H);
    for (int sq = 0; sq < 64; ++sq)
        if (pos.board[sq]) acc_add_piece(a0, a1, pos.board[sq], sq, w, 1.0f);
}

inline void acc_apply_delta(float* dst0, float* dst1, const float* src0, const float* src1,
                            const AccDelta& d, const NnueWeights& w) {
    std::memcpy(dst0, src0, sizeof(float) * w.H);
    std::memcpy(dst1, src1, sizeof(float) * w.H);
    for (int i = 0; i < d.n_remove; ++i) acc_add_piece(dst0, dst1, d.rem_pc[i], d.rem_sq[i], w, -1.0f);
    for (int i = 0; i < d.n_add; ++i) acc_add_piece(dst0, dst1, d.add_pc[i], d.add_sq[i], w, 1.0f);
}

inline float nnue_forward(const float* acc_persp, const NnueWeights& w) {
    alignas(64) float h1[NNUE_MAX_H];
    for (int j = 0; j < w.H; ++j) h1[j] = acc_persp[j] > 0.0f ? acc_persp[j] : 0.0f;
    float out = w.b2;
    for (int k = 0; k < w.H2; ++k) {
        float s = w.b1[k] + nnue_dot(&w.w1[(size_t)k * w.H], h1, w.H);
        out += w.w2[k] * (s > 0.0f ? s : 0.0f);
    }
    return out * w.out_scale;
}

}  // namespace nz12
