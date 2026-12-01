/*
 * SSW33, AVX-512 implementation with TestU01 and PractRand drivers.
 *   State: a 1056-bit Weyl counter (33 words of 32 bits) and the step index r in {0..32}.
 *   Step r: selector s = word r (s = 0 is replaced by all ones); the other 32 words, in index order with r skipped,
 *   are matched to bits 0..31 of s; output = XOR of rotl(word j, K(j,r)) over the selected words, with
 *   K(j,r) = (5 + 7j + 9((r+j) mod 33)) mod 32; then word r += C[r] + carry (carry out of word 32 dropped).
 * Build: gcc -O3 -march=native ssw33_avx512.c -ltestu01 -lprobdist -lmylib -lm -o ssw33_avx512
 * Usage: ssw33_avx512 MODE [raw|rev] [seed] [arg]
 *   check | check0         vector kernel == scalar reference (check0 forces zero selectors)
 *   bench | bulk           ns per output (one call per output | whole buffers)
 *   small | crush          TestU01 SmallCrush | Crush
 *   crush#a-b | big#a-b    tests a..b of Crush | BigCrush
 *   stream                 raw 32-bit outputs to stdout (for PractRand: RNG_test stdin32)
 *   istream m              two streams 33*2^(32m) outputs apart, interleaved (m = -1: random distance)
 *   zeq log2N              count zero outputs and equal consecutive outputs among 2^log2N outputs
 *   dump                   first 40 outputs, in decimal
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <immintrin.h>
#include "TestU01.h"
#ifndef ROT
#define ROT 1
#endif
#define CYC 8                                   /* cycles per batch: 8 x 33 = 264 outputs (multiple of 8) */
#define NOUT (33 * CYC)
static uint32_t W[33] __attribute__((aligned(64))), C[33] __attribute__((aligned(64)));
static int32_t KR[33] __attribute__((aligned(64)));
static int32_t KT[33][48] __attribute__((aligned(64)));   /* step-dependent rotations K(j,r) = (5+7j+9((r+j) mod 33)) mod 32 */
static uint64_t sm;
static uint32_t buf[NOUT] __attribute__((aligned(64)));
static unsigned pos = NOUT;
static int REV = 0;
static uint64_t sm64(void) {
    uint64_t z = (sm += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static void seed(uint64_t x) {
    sm = x;
    for (int i = 0; i < 33; i++) { W[i] = (uint32_t)sm64(); C[i] = (uint32_t)sm64() | 1u; KR[i] = ROT ? (5 + 7 * i) & 31 : 0; }
    for (int r = 0; r < 33; r++) for (int j = 0; j < 48; j++) KT[r][j] = j < 33 ? (5 + 7 * j + 9 * ((r + j) % 33)) % 32 : 0;
    pos = NOUT;
}
static inline uint32_t rl(uint32_t v, int k) { return k ? (v << k) | (v >> (32 - k)) : v; }
static inline uint64_t selmask(uint32_t s, unsigned k) {   /* bit j (j != k) of the result = selector bit for counter j */
    uint64_t lo = (uint64_t)s & ((1ULL << k) - 1), hi = ((uint64_t)s >> k) << (k + 1);
    return lo | hi;
}
static void batch_ref(uint32_t *out) {
    uint32_t cy = 0;   /* carry from limb k-1 into limb k; limb 32's carry-out is discarded (mod 2^1056) */
    for (int c = 0; c < CYC; c++) for (unsigned k = 0; k < 33; k++) {
        uint64_t M = selmask(W[k] ? W[k] : 0xFFFFFFFFu, k); uint32_t x = 0;
        for (int j = 0; j < 33; j++) if (M >> j & 1) x ^= rl(W[j], KT[k][j]);
        out[33 * c + k] = x;
        uint64_t t = (uint64_t)W[k] + C[k] + cy; W[k] = (uint32_t)t; cy = (k == 32) ? 0 : (uint32_t)(t >> 32);
    }
}
static inline __m256i reduce8(__m512i v0, __m512i v1, __m512i v2, __m512i v3, __m512i v4, __m512i v5, __m512i v6, __m512i v7) {
    __m512i a = _mm512_xor_si512(_mm512_shuffle_i64x2(v0, v1, 0x44), _mm512_shuffle_i64x2(v0, v1, 0xEE));
    __m512i b = _mm512_xor_si512(_mm512_shuffle_i64x2(v2, v3, 0x44), _mm512_shuffle_i64x2(v2, v3, 0xEE));
    __m512i c = _mm512_xor_si512(_mm512_shuffle_i64x2(v4, v5, 0x44), _mm512_shuffle_i64x2(v4, v5, 0xEE));
    __m512i d = _mm512_xor_si512(_mm512_shuffle_i64x2(v6, v7, 0x44), _mm512_shuffle_i64x2(v6, v7, 0xEE));
    __m512i u0 = _mm512_xor_si512(_mm512_shuffle_i64x2(a, b, 0x88), _mm512_shuffle_i64x2(a, b, 0xDD));
    __m512i u1 = _mm512_xor_si512(_mm512_shuffle_i64x2(c, d, 0x88), _mm512_shuffle_i64x2(c, d, 0xDD));
    __m512i w = _mm512_xor_si512(_mm512_unpacklo_epi64(u0, u1), _mm512_unpackhi_epi64(u0, u1));
    w = _mm512_xor_si512(w, _mm512_shuffle_epi32(w, (_MM_PERM_ENUM)0xB1));
    __m256i r = _mm512_castsi512_si256(_mm512_maskz_compress_epi32(0x5555, w));
    return _mm256_permutexvar_epi32(_mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7), r);
}
static __attribute__((noinline)) void batch(uint32_t *out) {
    const __m512i k0 = _mm512_load_si512(KR), k1 = _mm512_load_si512(KR + 16);
    const __m512i c0 = _mm512_load_si512(C), c1 = _mm512_load_si512(C + 16);
    __m512i w0 = _mm512_load_si512(W), w1 = _mm512_load_si512(W + 16);
    uint32_t w32 = W[32]; const uint32_t c32 = C[32]; const int k32 = KR[32];
    uint32_t sel[33] __attribute__((aligned(64)));
    __m512i v32[CYC];                                 /* step-32 vectors of all cycles, reduced together at the end */
    for (int c = 0; c < CYC; c++) {
        _mm512_store_si512(sel, w0); _mm512_store_si512(sel + 16, w1); sel[32] = w32;
        /* next limbs: X + C_big over 33 limbs; carries by carry-lookahead on 33-bit masks */
        __m512i s0 = _mm512_add_epi32(w0, c0), s1 = _mm512_add_epi32(w1, c1); uint32_t s32 = w32 + c32;
        const __m512i ones = _mm512_set1_epi32(-1);
        uint64_t G = (uint64_t)_mm512_cmplt_epu32_mask(s0, w0) | (uint64_t)_mm512_cmplt_epu32_mask(s1, w1) << 16 | (uint64_t)(s32 < w32) << 32;
        uint64_t X = G | (uint64_t)_mm512_cmpeq_epi32_mask(s0, ones) | (uint64_t)_mm512_cmpeq_epi32_mask(s1, ones) << 16 | (uint64_t)(s32 == 0xFFFFFFFFu) << 32;
        uint64_t cin = (G + X) ^ X ^ G;                               /* bit j = carry into limb j */
        const __m512i one = _mm512_set1_epi32(1);
        const __m512i n0 = _mm512_mask_add_epi32(s0, (__mmask16)cin, s0, one), n1 = _mm512_mask_add_epi32(s1, (__mmask16)(cin >> 16), s1, one);
        const uint32_t n32 = s32 + (uint32_t)(cin >> 32 & 1);
        __m512i t0 = w0, t1 = w1;                   /* unrotated working state: lane k switches to its new value after step k */
        uint32_t *o = out + 33 * c;
        uint32_t fx[33] __attribute__((aligned(32)));
#define SEL(K) (sel[K] ? sel[K] : 0xFFFFFFFFu)      /* zero-selector fix */
#define STEP(K, V) do { const uint64_t M_ = selmask(SEL(K), K);                                                   \
            const __m512i x0_ = _mm512_rolv_epi32(t0, _mm512_load_si512(&KT[K][0])), x1_ = _mm512_rolv_epi32(t1, _mm512_load_si512(&KT[K][16])); \
            V = _mm512_xor_si512(_mm512_maskz_mov_epi32((__mmask16)M_, x0_), _mm512_maskz_mov_epi32((__mmask16)(M_ >> 16), x1_)); \
            fx[K] = (uint32_t)(0u - (uint32_t)((M_ >> 32) & 1)) & rl(w32, KT[K][32]);                            \
            if ((K) < 16) t0 = _mm512_mask_mov_epi32(t0, (__mmask16)(1u << ((K) & 15)), n0);                      \
            else if ((K) < 32) t1 = _mm512_mask_mov_epi32(t1, (__mmask16)(1u << ((K) & 15)), n1); } while (0)
#define OCT(B) do { __m512i a0, a1, a2, a3, a4, a5, a6, a7;                                                       \
            STEP((B) + 0, a0); STEP((B) + 1, a1); STEP((B) + 2, a2); STEP((B) + 3, a3);                           \
            STEP((B) + 4, a4); STEP((B) + 5, a5); STEP((B) + 6, a6); STEP((B) + 7, a7);                           \
            __m256i r_ = _mm256_xor_si256(reduce8(a0, a1, a2, a3, a4, a5, a6, a7), _mm256_loadu_si256((const __m256i *)(fx + (B)))); \
            _mm256_storeu_si256((__m256i *)(o + (B)), r_); } while (0)
        OCT(0); OCT(8); OCT(16); OCT(24);
        { const uint64_t M_ = selmask(SEL(32), 32);
          const __m512i x0_ = _mm512_rolv_epi32(t0, _mm512_load_si512(&KT[32][0])), x1_ = _mm512_rolv_epi32(t1, _mm512_load_si512(&KT[32][16]));
          v32[c] = _mm512_xor_si512(_mm512_maskz_mov_epi32((__mmask16)M_, x0_), _mm512_maskz_mov_epi32((__mmask16)(M_ >> 16), x1_)); }
#undef OCT
#undef STEP
#undef SEL
        w0 = n0; w1 = n1; w32 = n32;
    }
    /* step 32 of each cycle (counter 32 is the selector, so it contributes nothing there) */
    uint32_t t8[8] __attribute__((aligned(32)));
    _mm256_store_si256((__m256i *)t8, reduce8(v32[0], v32[1], v32[2], v32[3], v32[4], v32[5], v32[6], v32[7]));
    for (int c = 0; c < CYC; c++) out[33 * c + 32] = t8[c];
    _mm512_store_si512(W, w0); _mm512_store_si512(W + 16, w1); W[32] = w32;
}
static inline uint32_t gen(void) { if (__builtin_expect(pos == NOUT, 0)) { batch(buf); pos = 0; } return buf[pos++]; }
static inline uint32_t rev32(uint32_t x) {
    x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
    x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
    x = ((x >> 4) & 0x0F0F0F0Fu) | ((x & 0x0F0F0F0Fu) << 4);
    return __builtin_bswap32(x);
}
static unsigned int next32(void) { uint32_t x = gen(); return REV ? rev32(x) : x; }
static uint64_t xs[4] = {0x9E3779B97F4A7C15u, 0x243F6A8885A308D3u, 0xB7E151628AED2A6Bu, 0x6A09E667F3BCC909u};
static inline uint64_t rotl64(uint64_t v, int k) { return (v << k) | (v >> (64 - k)); }
static inline uint64_t xoshiro(void) { uint64_t r = rotl64(xs[0] + xs[3], 23) + xs[0], t = xs[1] << 17;
    xs[2] ^= xs[0]; xs[3] ^= xs[1]; xs[1] ^= xs[2]; xs[0] ^= xs[3]; xs[2] ^= t; xs[3] = rotl64(xs[3], 45); return r; }
int main(int argc, char **argv) {
    if (argc < 2) return 1;
    REV = argc > 2 && !strcmp(argv[2], "rev");
    uint64_t sd = argc > 3 ? strtoull(argv[3], 0, 0) : 0x1234567ULL;
    seed(sd);
    if (!strcmp(argv[1], "check") || !strcmp(argv[1], "check0")) { int Z_ = !strcmp(argv[1], "check0"); if (Z_) { W[0] = 0; W[7] = 0; W[32] = 0; }
        static uint32_t x[NOUT]; uint64_t h1 = 0, h2 = 0;
        for (int b = 0; b < 8000; b++) { batch(x); for (int q = 0; q < NOUT; q++) h1 = h1 * 1000003u + x[q]; }
        seed(sd); if (Z_) { W[0] = 0; W[7] = 0; W[32] = 0; }
        for (int b = 0; b < 8000; b++) { batch_ref(x); for (int q = 0; q < NOUT; q++) h2 = h2 * 1000003u + x[q]; }
        printf("ROT=%d: %s\n", ROT, h1 == h2 ? "AVX-512 == scalar reference (2.1M outputs)" : "MISMATCH"); return h1 != h2;
    }
    if (!strcmp(argv[1], "bench") || !strcmp(argv[1], "bulk") || !strcmp(argv[1], "xbench")) {
        int mode = !strcmp(argv[1], "bulk") ? 1 : !strcmp(argv[1], "xbench") ? 2 : 0;
        const long N = 600000000L; double best = 1e9; uint64_t acc = 0;
        for (int q = 0; q < 3; q++) {
            struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
            if (mode == 1) for (long n = 0; n < N; n += NOUT) { batch(buf); acc ^= buf[0]; }
            else if (mode == 2) for (long n = 0; n < N; n += 2) acc ^= xoshiro();
            else for (long n = 0; n < N; n++) acc ^= gen();
            clock_gettime(CLOCK_MONOTONIC, &t1);
            double t = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec); if (t < best) best = t;
        }
        printf("%-34s %6.3f ns per 32-bit output (acc %llx)\n", mode == 2 ? "xoshiro256++" : mode ? "ssw33 (batches)" : "ssw33 (one per call)",
               1e9 * best / N, (unsigned long long)acc); return 0;
    }
    if (!strcmp(argv[1], "istream")) {     /* istream raw|rev seed m : stream B = A advanced by 33*2^(32m) outputs (m = -1: random 1056-bit distance) */
        int m = argc > 4 ? atoi(argv[4]) : 16; static uint32_t WA[33], WB[33], ba[NOUT], bb[NOUT], ob[2 * NOUT];
        memcpy(WA, W, sizeof WA); uint32_t D[33] = {0};
        if (m >= 0) for (int j = m; j < 33; j++) D[j] = C[j - m];          /* Cbig << 32m  (mod 2^1056) */
        else {                                                             /* random q (1056 bits): D = q*Cbig mod 2^1056 */
            uint32_t q[33]; uint64_t T[33] = {0}; for (int j = 0; j < 33; j++) q[j] = (uint32_t)sm64();
            for (int i = 0; i < 33; i++) { uint64_t c = 0; for (int j = 0; i + j < 33; j++) { uint64_t t = (uint64_t)q[i] * C[j] + T[i + j] + c; T[i + j] = t & 0xFFFFFFFFu; c = t >> 32; } }
            for (int j = 0; j < 33; j++) D[j] = (uint32_t)T[j]; }
        uint64_t cy = 0; for (int j = 0; j < 33; j++) { uint64_t t = (uint64_t)WA[j] + D[j] + cy; WB[j] = (uint32_t)t; cy = t >> 32; }
        for (;;) {
            memcpy(W, WA, sizeof WA); batch(ba); memcpy(WA, W, sizeof WA);
            memcpy(W, WB, sizeof WB); batch(bb); memcpy(WB, W, sizeof WB);
            for (int q = 0; q < NOUT; q++) { ob[2 * q] = REV ? rev32(ba[q]) : ba[q]; ob[2 * q + 1] = REV ? rev32(bb[q]) : bb[q]; }
            if (fwrite(ob, 4, 2 * NOUT, stdout) != 2 * NOUT) return 0; }
    }
    if (!strcmp(argv[1], "zeq")) {                 /* zeq raw seed log2N : count zero outputs and adjacent equal outputs */
        int lg = argc > 4 ? atoi(argv[4]) : 36; uint64_t N = 1ULL << lg, z = 0, e = 0, ez[33] = {0}; uint32_t prev = 1; static uint32_t b[NOUT];
        for (uint64_t n = 0; n < N; n += NOUT) { batch(b); for (int q = 0; q < NOUT; q++) { z += b[q] == 0; if (b[q] == prev) { e++; ez[q % 33]++; } prev = b[q]; } }
        printf("N=2^%d zeros=%llu (uniform %.1f) adjacent_equal=%llu (uniform %.1f)\n", lg, (unsigned long long)z, N / 4294967296.0, (unsigned long long)e, N / 4294967296.0); return 0; }
    if (!strcmp(argv[1], "dump")) { for (int q = 0; q < 40; q++) printf("%u\n", next32()); return 0; }
    if (!strcmp(argv[1], "stream")) {
        static uint32_t ob[16384];
        for (;;) { for (int q = 0; q < 16384; q++) ob[q] = next32(); if (fwrite(ob, 4, 16384, stdout) != 16384) return 0; }
    }
    unif01_Gen *g = unif01_CreateExternGenBits(REV ? "ssw33-rev" : "ssw33-raw", next32);
    if (!strncmp(argv[1], "crush#", 6)) {          /* crush#a-b : Crush tests a..b (1..96) */
        int a = 1, b = 96; sscanf(argv[1] + 6, "%d-%d", &a, &b); static int Rep[200];
        for (int i = a; i <= b; i++) Rep[i] = 1; bbattery_RepeatCrush(g, Rep);
    } else if (!strncmp(argv[1], "big#", 4)) {            /* big#a-b : BigCrush tests a..b (1..106) */
        int a = 1, b = 106; sscanf(argv[1] + 4, "%d-%d", &a, &b); static int Rep[200];
        for (int i = a; i <= b; i++) Rep[i] = 1; bbattery_RepeatBigCrush(g, Rep);
    } else if (!strcmp(argv[1], "small")) bbattery_SmallCrush(g); else bbattery_Crush(g);
    unif01_DeleteExternGenBits(g);
    return 0;
}
