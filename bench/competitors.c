/* Head-to-head throughput of 32-bit outputs on one core, plus jump-ahead costs.
 * Generators: xoshiro256++, SplitMix64, PCG32 (XSH-RR), Philox4x32-10 (scalar and AVX-512 16-lane),
 * Squares32 (4 rounds), MT19937, MRG32k3a. 64-bit generators count as two 32-bit outputs per call.
 * Known-answer tests are checked before timing. */
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static inline uint64_t rotl64(uint64_t v, int k) { return (v << k) | (v >> (64 - k)); }
/* ---- xoshiro256++ ---- */
static uint64_t xs[4] = {0x9E3779B97F4A7C15u, 0x243F6A8885A308D3u, 0xB7E151628AED2A6Bu, 0x6A09E667F3BCC909u};
static inline uint64_t xoshiro(void) { uint64_t r = rotl64(xs[0] + xs[3], 23) + xs[0], t = xs[1] << 17;
    xs[2] ^= xs[0]; xs[3] ^= xs[1]; xs[1] ^= xs[2]; xs[0] ^= xs[3]; xs[2] ^= t; xs[3] = rotl64(xs[3], 45); return r; }
static void xoshiro_jump(void) {   /* reference jump(): 2^128 steps (Blackman & Vigna) */
    static const uint64_t J[] = {0x180ec6d33cfd0aba, 0xd5a61266f0c9392c, 0xa9582618e03fc9aa, 0x39abdc4529b1661c};
    uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int i = 0; i < 4; i++) for (int b = 0; b < 64; b++) { if (J[i] & 1ULL << b) { s0 ^= xs[0]; s1 ^= xs[1]; s2 ^= xs[2]; s3 ^= xs[3]; } xoshiro(); }
    xs[0] = s0; xs[1] = s1; xs[2] = s2; xs[3] = s3; }
/* ---- SplitMix64 ---- */
static uint64_t smx = 0x1234567;
static inline uint64_t splitmix(void) { uint64_t z = (smx += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }
/* ---- PCG32 (XSH-RR, 64-bit LCG state) ---- */
static uint64_t pst = 0x853c49e6748fea9bULL, pinc = 0xda3e39cb94b95bdbULL;
static inline uint32_t pcg32(void) { uint64_t o = pst; pst = o * 6364136223846793005ULL + pinc;
    uint32_t x = (uint32_t)(((o >> 18) ^ o) >> 27), r = (uint32_t)(o >> 59); return (x >> r) | (x << ((-r) & 31)); }
static void pcg_advance(uint64_t d) {  /* Brown's O(log d) LCG jump */
    uint64_t m = 6364136223846793005ULL, c = pinc, am = 1, ac = 0;
    while (d) { if (d & 1) { am *= m; ac = ac * m + c; } c = (m + 1) * c; m *= m; d >>= 1; }
    pst = am * pst + ac; }
/* ---- Philox4x32-10 ---- */
static inline void philox(const uint32_t c_[4], const uint32_t k_[2], uint32_t o[4]) {
    uint32_t c0 = c_[0], c1 = c_[1], c2 = c_[2], c3 = c_[3], k0 = k_[0], k1 = k_[1];
    for (int r = 0; r < 10; r++) {
        uint64_t p0 = (uint64_t)0xD2511F53u * c0, p1 = (uint64_t)0xCD9E8D57u * c2;
        uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0, n1 = (uint32_t)p1, n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1, n3 = (uint32_t)p0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3; k0 += 0x9E3779B9u; k1 += 0xBB67AE85u; }
    o[0] = c0; o[1] = c1; o[2] = c2; o[3] = c3; }
/* 16 Philox blocks in parallel: counters (ctr+i, 0, 0, 0) for i = 0..15, same key */
static inline void philox16(uint64_t ctr, uint32_t key0, uint32_t key1, uint32_t *out /* 64 words */) {
    __m512i c0 = _mm512_add_epi32(_mm512_set1_epi32((uint32_t)ctr), _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15));
    __m512i c1 = _mm512_set1_epi32((uint32_t)(ctr >> 32)), c2 = _mm512_setzero_si512(), c3 = _mm512_setzero_si512();
    __m512i k0 = _mm512_set1_epi32(key0), k1 = _mm512_set1_epi32(key1);
    const __m512i M0 = _mm512_set1_epi64(0xD2511F53u), M1 = _mm512_set1_epi64(0xCD9E8D57u);
    const __m512i W0 = _mm512_set1_epi32(0x9E3779B9u), W1 = _mm512_set1_epi32(0xBB67AE85u);
    for (int r = 0; r < 10; r++) {
        /* 32x32->64 products: even lanes directly, odd lanes after a 32-bit shift */
        __m512i pe0 = _mm512_mul_epu32(c0, M0), po0 = _mm512_mul_epu32(_mm512_srli_epi64(c0, 32), M0);
        __m512i pe2 = _mm512_mul_epu32(c2, M1), po2 = _mm512_mul_epu32(_mm512_srli_epi64(c2, 32), M1);
        __m512i lo0 = _mm512_mask_blend_epi32(0xAAAA, pe0, _mm512_slli_epi64(po0, 32)), hi0 = _mm512_mask_blend_epi32(0xAAAA, _mm512_srli_epi64(pe0, 32), po0);
        __m512i lo2 = _mm512_mask_blend_epi32(0xAAAA, pe2, _mm512_slli_epi64(po2, 32)), hi2 = _mm512_mask_blend_epi32(0xAAAA, _mm512_srli_epi64(pe2, 32), po2);
        __m512i n0 = _mm512_xor_si512(_mm512_xor_si512(hi2, c1), k0), n2 = _mm512_xor_si512(_mm512_xor_si512(hi0, c3), k1);
        c0 = n0; c1 = lo2; c2 = n2; c3 = lo0; k0 = _mm512_add_epi32(k0, W0); k1 = _mm512_add_epi32(k1, W1); }
    _mm512_storeu_si512(out, c0); _mm512_storeu_si512(out + 16, c1); _mm512_storeu_si512(out + 32, c2); _mm512_storeu_si512(out + 48, c3); }
/* ---- Squares32 (Widynski, four rounds) ---- */
static inline uint32_t squares32(uint64_t ctr, uint64_t key) { uint64_t x, y, z; y = x = ctr * key; z = y + key;
    x = x * x + y; x = (x >> 32) | (x << 32); x = x * x + z; x = (x >> 32) | (x << 32);
    x = x * x + y; x = (x >> 32) | (x << 32); return (uint32_t)((x * x + z) >> 32); }
/* ---- MT19937 ---- */
static uint32_t mt[624]; static int mti = 625;
static void mt_seed(uint32_t s) { mt[0] = s; for (mti = 1; mti < 624; mti++) mt[mti] = 1812433253u * (mt[mti - 1] ^ (mt[mti - 1] >> 30)) + mti; }
static inline uint32_t mt_next(void) {
    if (mti >= 624) { int k; uint32_t y;                     /* reference two-loop refill (Matsumoto & Nishimura) */
        for (k = 0; k < 624 - 397; k++) { y = (mt[k] & 0x80000000u) | (mt[k + 1] & 0x7fffffffu); mt[k] = mt[k + 397] ^ (y >> 1) ^ (-(y & 1) & 0x9908b0dfu); }
        for (; k < 623; k++) { y = (mt[k] & 0x80000000u) | (mt[k + 1] & 0x7fffffffu); mt[k] = mt[k + 397 - 624] ^ (y >> 1) ^ (-(y & 1) & 0x9908b0dfu); }
        y = (mt[623] & 0x80000000u) | (mt[0] & 0x7fffffffu); mt[623] = mt[396] ^ (y >> 1) ^ (-(y & 1) & 0x9908b0dfu); mti = 0; }
    uint32_t y = mt[mti++]; y ^= y >> 11; y ^= (y << 7) & 0x9d2c5680u; y ^= (y << 15) & 0xefc60000u; return y ^ (y >> 18); }
/* ---- MRG32k3a (L'Ecuyer 1999, floating-point implementation) ---- */
static double s10 = 12345, s11 = 12345, s12 = 12345, s20 = 12345, s21 = 12345, s22 = 12345;
static inline double mrg32k3a(void) {
    const double m1 = 4294967087.0, m2 = 4294944443.0, a12 = 1403580.0, a13n = 810728.0, a21 = 527612.0, a23n = 1370589.0;
    double p1 = a12 * s11 - a13n * s10; long k = (long)(p1 / m1); p1 -= k * m1; if (p1 < 0.0) p1 += m1; s10 = s11; s11 = s12; s12 = p1;
    double p2 = a21 * s22 - a23n * s20; k = (long)(p2 / m2); p2 -= k * m2; if (p2 < 0.0) p2 += m2; s20 = s21; s21 = s22; s22 = p2;
    return ((p1 > p2) ? (p1 - p2) : (p1 - p2 + m1)) * 2.328306549295727688e-10; }
#define BEST3(label, nout, ...) do { double best = 1e9; for (int q = 0; q < 3; q++) { double t0 = now(); __VA_ARGS__; double t = now() - t0; if (t < best) best = t; } \
        printf("%-30s %7.3f ns per 32-bit output   (sink %llx)\n", label, 1e9 * best / (double)(nout), (unsigned long long)sink); } while (0)
int main(void) {
    /* known-answer tests */
    { uint32_t o[4], c[4] = {0, 0, 0, 0}, k[2] = {0, 0}; philox(c, k, o);
      uint32_t c2[4] = {0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344}, k2[2] = {0xa4093822, 0x299f31d0}, o2[4]; philox(c2, k2, o2);
      printf("Philox KAT: %s\n", (o[0] == 0x6627e8d5 && o[3] == 0x9b00dbd8 && o2[0] == 0xd16cfe09 && o2[3] == 0x24126ea1) ? "OK" : "FAIL");
      uint32_t v[64], s[4]; philox16(5, 0x1234, 0x5678, v); uint32_t cc[4] = {5 + 9, 0, 0, 0}, kk[2] = {0x1234, 0x5678}; philox(cc, kk, s);
      printf("Philox AVX-512 == scalar: %s\n", (v[9] == s[0] && v[16 + 9] == s[1] && v[32 + 9] == s[2] && v[48 + 9] == s[3]) ? "OK" : "FAIL"); }
    mt_seed(5489); printf("MT19937 KAT: %s\n", mt_next() == 3499211612u ? "OK" : "FAIL");
    const long N = 400000000L; volatile uint64_t vs; uint64_t sink = 0;
    BEST3("xoshiro256++", N, for (long n = 0; n < N; n += 2) sink ^= xoshiro());
    BEST3("SplitMix64", N, for (long n = 0; n < N; n += 2) sink ^= splitmix());
    BEST3("PCG32 (XSH-RR)", N, for (long n = 0; n < N; n++) sink ^= pcg32());
    BEST3("Squares32 (4 rounds)", N, for (long n = 0; n < N; n++) sink ^= squares32((uint64_t)n, 0x548c9decbce65297ULL));
    BEST3("Philox4x32-10 scalar", N, { uint32_t o[4], c[4] = {0}, k[2] = {7, 9}; for (long n = 0; n < N; n += 4) { c[0] = (uint32_t)n; philox(c, k, o); sink ^= o[0] ^ o[1] ^ o[2] ^ o[3]; } });
    BEST3("Philox4x32-10 AVX-512 x16", N, { static uint32_t b[64]; for (long n = 0; n < N; n += 64) { philox16((uint64_t)n, 7, 9, b); for (int i = 0; i < 64; i += 16) sink ^= b[i]; } });
    BEST3("MT19937", N, for (long n = 0; n < N; n++) sink ^= mt_next());
    BEST3("MRG32k3a (double)", N / 4, for (long n = 0; n < N / 4; n++) sink ^= (uint64_t)(mrg32k3a() * 4294967296.0));
    /* jumps */
    { int R = 200000; double t0 = now(); for (int i = 0; i < R; i++) xoshiro_jump(); printf("xoshiro256++ jump(2^128):      %8.1f ns\n", (now() - t0) * 1e9 / R); }
    { int R = 2000000; double t0 = now(); for (int i = 0; i < R; i++) pcg_advance(0x9E3779B97F4A7C15ULL * (i + 1)); printf("PCG32 advance (any 64-bit d):  %8.1f ns\n", (now() - t0) * 1e9 / R); sink ^= pst; }
    vs = sink; (void)vs; return 0;
}
