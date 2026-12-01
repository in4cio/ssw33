/* Arbitrary-distance jump for xoshiro256 (F2-linear engine) via polynomial arithmetic:
 *   P(x) = characteristic polynomial (found by Berlekamp-Massey on one state bit),
 *   r(x) = x^d mod P(x) by square-and-multiply with PCLMUL products and GF(2) Barrett reduction,
 *   new state = sum_i r_i T^i(state)  (256 engine steps, as in the reference jump()).
 * Checks: jump(d) == stepping d times for small d; jump(2^128) == reference jump(). */
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
typedef struct { uint64_t w[4]; } p256;          /* polynomial of degree < 256 */
typedef struct { uint64_t w[8]; } p512;
static inline uint64_t rotl64(uint64_t v, int k) { return (v << k) | (v >> (64 - k)); }
static uint64_t s[4];
static inline void step(void) { uint64_t t = s[1] << 17; s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl64(s[3], 45); }
static p512 mul(const p256 *a, const p256 *b) {     /* 16 carry-less 64x64 products */
    p512 r = {{0}};
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) {
        __m128i p = _mm_clmulepi64_si128(_mm_set_epi64x(0, (long long)a->w[i]), _mm_set_epi64x(0, (long long)b->w[j]), 0);
        r.w[i + j] ^= (uint64_t)_mm_cvtsi128_si64(p); r.w[i + j + 1] ^= (uint64_t)_mm_extract_epi64(p, 1); }
    return r; }
static p256 P_low, MU;                              /* P = x^256 + P_low ; MU = floor(x^512 / P) (degree 256: x^256 + MU) */
static p256 reduce(const p512 *a) {                 /* Barrett: q = floor(H * mu / x^256), r = a - q*P */
    p256 H = {{a->w[4], a->w[5], a->w[6], a->w[7]}};
    p512 t = mul(&H, &MU);                          /* H * (MU part); the x^256 * H part adds H to the quotient */
    p256 q = {{t.w[4] ^ H.w[0], t.w[5] ^ H.w[1], t.w[6] ^ H.w[2], t.w[7] ^ H.w[3]}};
    p512 qp = mul(&q, &P_low);                      /* q*P = q*x^256 + q*P_low; only the low 256 bits matter */
    p256 r = {{a->w[0] ^ qp.w[0], a->w[1] ^ qp.w[1], a->w[2] ^ qp.w[2], a->w[3] ^ qp.w[3]}};
    return r; }
static p256 xpow(uint64_t dhi, uint64_t dlo) {     /* x^d mod P for d < 2^128 */
    p256 r = {{1, 0, 0, 0}}; int started = 0;
    for (int b = 127; b >= 0; b--) {
        if (started) { p512 t = mul(&r, &r); r = reduce(&t); }
        int bit = b >= 64 ? (dhi >> (b - 64)) & 1 : (dlo >> b) & 1;
        if (bit) { if (!started) { started = 1; r.w[0] = 2; } else { /* multiply by x */
                uint64_t c = 0; for (int i = 0; i < 4; i++) { uint64_t n = r.w[i] >> 63; r.w[i] = (r.w[i] << 1) | c; c = n; }
                if (c) for (int i = 0; i < 4; i++) r.w[i] ^= P_low.w[i]; } }
    }
    if (!started) { r.w[0] = 1; }
    return r; }
static void apply(const p256 *r) {
    uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int i = 0; i < 4; i++) for (int b = 0; b < 64; b++) { if (r->w[i] >> b & 1) { a0 ^= s[0]; a1 ^= s[1]; a2 ^= s[2]; a3 ^= s[3]; } step(); }
    s[0] = a0; s[1] = a1; s[2] = a2; s[3] = a3; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(void) {
    /* Berlekamp-Massey on 512 bits of state bit s[0] bit 0 */
    uint64_t init[4] = {0x9E3779B97F4A7C15u, 0x243F6A8885A308D3u, 0xB7E151628AED2A6Bu, 0x6A09E667F3BCC909u};
    memcpy(s, init, 32); uint8_t seq[512]; for (int i = 0; i < 512; i++) { seq[i] = s[0] & 1; step(); }
    uint8_t C[600] = {1}, B[600] = {1}, T[600]; int L = 0, m = 1;
    for (int n = 0; n < 512; n++) { int d = seq[n]; for (int i = 1; i <= L; i++) d ^= C[i] & seq[n - i];
        if (!d) { m++; continue; } memcpy(T, C, sizeof C); for (int i = 0; i + m < 600; i++) C[i + m] ^= B[i];
        if (2 * L <= n) { L = n + 1 - L; memcpy(B, T, sizeof T); m = 1; } else m++; }
    printf("Berlekamp-Massey degree: %d\n", L);
    /* connection polynomial C(x) = 1 + c1 x + ... + cL x^L ; characteristic polynomial P(x) = x^L C(1/x) */
    memset(&P_low, 0, sizeof P_low); for (int i = 0; i < L; i++) if (C[L - i]) P_low.w[i / 64] |= 1ULL << (i % 64);
    /* MU = floor(x^512 / P): long division, bitwise */
    { uint64_t R[9] = {0}; R[8] = 1; /* x^512 */ p256 q = {{0}};
      for (int i = 512; i >= 256; i--) { if (R[i / 64] >> (i % 64) & 1) { int sh = i - 256; if (sh < 256) q.w[sh / 64] |= 1ULL << (sh % 64);
              R[i / 64] ^= 1ULL << (i % 64); for (int j = 0; j < 256; j++) if (P_low.w[j / 64] >> (j % 64) & 1) R[(j + sh) / 64] ^= 1ULL << ((j + sh) % 64); } }
      MU = q; /* quotient = x^256 + MU (the x^256 term is handled implicitly in reduce) */ MU.w[0] ^= 0; }
    /* the bit at position 256 of the quotient is the implicit leading term; clear nothing else */
    /* check 1: jump(d) == stepping d */
    int ok = 1;
    for (uint64_t d = 1; d < 3000; d += 97) { memcpy(s, init, 32); for (uint64_t i = 0; i < d; i++) step(); uint64_t ref[4]; memcpy(ref, s, 32);
        memcpy(s, init, 32); p256 r = xpow(0, d); apply(&r); if (memcmp(ref, s, 32)) { ok = 0; printf("fail d=%llu\n", (unsigned long long)d); } }
    /* check 2: jump(2^128) == reference jump() */
    { static const uint64_t J[] = {0x180ec6d33cfd0aba, 0xd5a61266f0c9392c, 0xa9582618e03fc9aa, 0x39abdc4529b1661c};
      memcpy(s, init, 32); p256 jr = {{J[0], J[1], J[2], J[3]}}; apply(&jr); uint64_t ref[4]; memcpy(ref, s, 32);
      memcpy(s, init, 32); p256 r = {{2, 0, 0, 0}}; for (int k = 0; k < 128; k++) { p512 t = mul(&r, &r); r = reduce(&t); } apply(&r); if (memcmp(ref, s, 32)) ok = 0;
      printf("x^(2^128) mod P == published jump polynomial: %s\n", memcmp(&r, J, 32) ? "NO" : "yes"); }
    printf("arbitrary jump correctness: %s\n", ok ? "OK" : "FAIL");
    int R = 20000; volatile uint64_t sink = 0; double t0 = now();
    for (int i = 0; i < R; i++) { p256 r = xpow(0, 0x9E3779B97F4A7C15ULL * (i + 1)); sink ^= r.w[i & 3]; }
    double tp = (now() - t0) * 1e6 / R; t0 = now();
    for (int i = 0; i < R; i++) { p256 r = xpow(0x7F4A7C159E3779B9ULL * (i + 1), 0x9E3779B97F4A7C15ULL * (i + 1)); sink ^= r.w[i & 3]; }
    double tp128 = (now() - t0) * 1e6 / R; t0 = now();
    p256 r = xpow(0, 12345); for (int i = 0; i < R; i++) apply(&r);
    double ta = (now() - t0) * 1e6 / R;
    printf("x^d mod P, 64-bit d: %.2f us; 128-bit d: %.2f us; applying the polynomial: %.3f us\n", tp, tp128, ta);
    return 0; }
