/* SSW33 portable reference implementation (no SIMD).  33 x 32-bit digits of a 1056-bit Weyl sequence.
 * Step r: s = digit r (0 -> all ones); out = XOR over the other digits j selected by the bits of s
 * of rotl(digit j, K(j,r)); then digit r += C[r] + carry (carry out of digit 32 is dropped).
 * usage: ssw33 dump seed | ssw33 bench */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef struct { uint32_t W[33], C[33]; uint32_t cy; unsigned r; } ssw33_t;
static uint8_t K[33][33];
static inline uint32_t rotl32(uint32_t v, unsigned k) { return (v << k) | (v >> ((32 - k) & 31)); }
static void ssw33_init_tables(void) { for (int r = 0; r < 33; r++) for (int j = 0; j < 33; j++) K[r][j] = (5 + 7 * j + 9 * ((r + j) % 33)) % 32; }
static inline uint32_t ssw33_next(ssw33_t *g) {
    unsigned r = g->r; uint32_t s = g->W[r], x = 0;
    if (!s) s = 0xFFFFFFFFu;                                   /* zero-selector rule */
    while (s) {                                                /* bit b selects digit b (b < r) or b+1 (b >= r) */
        unsigned b = (unsigned)__builtin_ctz(s), j = b + (b >= r);
        x ^= rotl32(g->W[j], K[r][j]); s &= s - 1; }
    uint64_t t = (uint64_t)g->W[r] + g->C[r] + g->cy;          /* digit r advances; carry ripples to digit r+1 */
    g->W[r] = (uint32_t)t; g->cy = (r == 32) ? 0 : (uint32_t)(t >> 32); g->r = (r == 32) ? 0 : r + 1;
    return x; }
static uint64_t sm;
static uint64_t sm64(void) { uint64_t z = (sm += 0x9E3779B97F4A7C15ULL); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }
static void ssw33_seed(ssw33_t *g, uint64_t x) { sm = x; for (int i = 0; i < 33; i++) { g->W[i] = (uint32_t)sm64(); g->C[i] = (uint32_t)sm64() | 1u; } g->cy = 0; g->r = 0; }
int main(int argc, char **argv) {
    ssw33_init_tables(); ssw33_t g; ssw33_seed(&g, argc > 2 ? strtoull(argv[2], 0, 0) : 0x1234567ULL);
    if (argc > 1 && !strcmp(argv[1], "dump")) { for (int i = 0; i < 40; i++) printf("%u\n", ssw33_next(&g)); return 0; }
    const long N = 100000000L; double best = 1e9; uint32_t acc = 0;
    for (int q = 0; q < 3; q++) { struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a);
        for (long n = 0; n < N; n++) acc ^= ssw33_next(&g);
        clock_gettime(CLOCK_MONOTONIC, &b); double t = (b.tv_sec - a.tv_sec) + 1e-9 * (b.tv_nsec - a.tv_nsec); if (t < best) best = t; }
    printf("SSW33 portable scalar: %.3f ns per 32-bit output (acc %08x)\n", 1e9 * best / N, acc); return 0; }
