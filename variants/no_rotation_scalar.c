/*
 * Scalar variant without rotations and without carries (33 independent 32-bit Weyl sequences selecting each other).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "TestU01.h"
static uint32_t W[33], C[33];
static unsigned k = 0, cyc = 0, rr = 0, U = 1;
static uint64_t sm;
static int REV = 0;
static uint64_t sm64(void) {
    uint64_t z = (sm += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static void seed(uint64_t x) {
    const char *e; U = (e = getenv("U")) ? (unsigned)atoi(e) : 1;
    sm = x;
    for (int i = 0; i < 33; i++) { W[i] = (uint32_t)sm64(); C[i] = (uint32_t)sm64() | 1u; }
    k = 0; cyc = 0; rr = 0;
}
static inline uint32_t gen(void) {
    const uint32_t s = W[k];
    uint32_t x = 0; unsigned b = 0;
    for (unsigned j = 0; j < 33; j++) {
        if (j == k) continue;
        x ^= W[j] & (0u - ((s >> b) & 1u));      /* branch-free: counter j if bit b is set */
        b++;
    }
    if (U == 1) W[k] += C[k];
    else if (++cyc == U) { cyc = 0; W[rr] += C[rr]; rr = rr == 32 ? 0 : rr + 1; }
    k = k == 32 ? 0 : k + 1;
    return x;
}
static inline uint32_t rev32(uint32_t x) {
    x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
    x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
    x = ((x >> 4) & 0x0F0F0F0Fu) | ((x & 0x0F0F0F0Fu) << 4);
    return __builtin_bswap32(x);
}
static unsigned int next32(void) { uint32_t x = gen(); return REV ? rev32(x) : x; }
int main(int argc, char **argv) {
    if (argc < 2) return 1;
    REV = argc > 2 && !strcmp(argv[2], "rev");
    seed(argc > 3 ? strtoull(argv[3], 0, 0) : 0x1234567ULL);
    if (!strcmp(argv[1], "bench")) {
        const long N = 200000000L; double best = 1e9; uint32_t acc = 0;
        for (int q = 0; q < 3; q++) {
            struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
            for (long n = 0; n < N; n++) acc ^= gen();
            clock_gettime(CLOCK_MONOTONIC, &t1);
            double t = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec); if (t < best) best = t;
        }
        printf("sel33 U=%u (scalar)  %6.3f ns per output (acc %08x)\n", U, 1e9 * best / N, acc); return 0;
    }
    if (!strcmp(argv[1], "stream")) {
        static uint32_t ob[16384];
        for (;;) { for (int q = 0; q < 16384; q++) ob[q] = next32(); if (fwrite(ob, 4, 16384, stdout) != 16384) return 0; }
    }
    unif01_Gen *g = unif01_CreateExternGenBits(REV ? "sel33-rev" : "sel33-raw", next32);
    if (!strcmp(argv[1], "small")) bbattery_SmallCrush(g); else bbattery_Crush(g);
    unif01_DeleteExternGenBits(g);
    return 0;
}
