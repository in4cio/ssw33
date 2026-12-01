/* Exhaustive full-period enumeration of the scaled-down generator: w-bit limbs, L = w+1 limbs.
 * Variants: ZF = zero-selector fix (selector 0 -> all ones); SR = step-dependent rotations
 *   K(j,r) = (5 + 7j + 9*((r+j) mod L)) mod w   (else K(j) = (5+7j) mod w).
 * Reports: 1-D counts (zero vs others), adjacent-equal frequency, TV distance of the 2-D distribution
 * of consecutive outputs, and whether the output sequence has period P (checks P/p for primes p | P).
 * usage: tiny w ZF SR seed */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
static int w, L, ZF, SR; static uint32_t MSK, C[16], K[16][16];
static inline uint32_t rl(uint32_t v, int k) { k %= w; return k ? ((v << k) | (v >> (w - k))) & MSK : v; }
static uint32_t out_at(const uint32_t *V, int r) {    /* output of step r for limb vector V */
    uint32_t s = V[r], x = 0; if (ZF && !s) s = MSK;
    for (int j = 0, b = 0; j < L; j++) { if (j == r) continue; if (s >> b++ & 1) x ^= rl(V[j], K[j][r]); }
    return x;
}
int main(int argc, char **argv) {
    w = atoi(argv[1]); ZF = atoi(argv[2]); SR = atoi(argv[3]); uint64_t sd = argc > 4 ? strtoull(argv[4], 0, 0) : 1;
    L = w + 1; MSK = (1u << w) - 1; srand48(sd);
    uint32_t W[16]; for (int j = 0; j < L; j++) { W[j] = lrand48() & MSK; C[j] = (lrand48() & MSK) | 1; }
    for (int j = 0; j < L; j++) for (int r = 0; r < L; r++) K[j][r] = SR ? (5 + 7 * j + 9 * ((r + j) % L)) % w : (5 + 7 * j) % w;
    uint64_t P = (uint64_t)L << (w * L); uint64_t ncell = 1ull << (2 * w), nval = 1ull << w;
    uint64_t *c1 = calloc(nval, 8), *c2 = calloc(ncell, 8); uint64_t eq = 0, evenpar = 0;
    uint32_t *seq = NULL; int store = P <= (1ull << 28); if (store) seq = malloc(P * 4);
    uint32_t prev = 0, first = 0; uint32_t cy = 0;
    for (uint64_t p = 0; p < P; p++) {
        int r = p % L; if (r == 0) cy = 0;
        uint32_t y = out_at(W, r);
        uint64_t t = (uint64_t)W[r] + C[r] + cy; W[r] = t & MSK; cy = (r == L - 1) ? 0 : (uint32_t)(t >> w);
        c1[y]++; if (p) { c2[((uint64_t)prev << w) | y]++; eq += prev == y; evenpar += !(__builtin_popcount(prev ^ y) & 1); } else first = y;
        prev = y; if (store) seq[p] = y;
    }
    c2[((uint64_t)prev << w) | first]++; eq += prev == first;           /* wrap-around pair: the sequence is periodic */
    double tv1 = 0, tv2 = 0;
    for (uint64_t v = 0; v < nval; v++) { double d = (double)c1[v] / P - 1.0 / nval; tv1 += d < 0 ? -d : d; }
    for (uint64_t v = 0; v < ncell; v++) { double d = (double)c2[v] / P - 1.0 / ncell; tv2 += d < 0 ? -d : d; }
    uint64_t oth_min = ~0ull, oth_max = 0; for (uint64_t v = 1; v < nval; v++) { if (c1[v] < oth_min) oth_min = c1[v]; if (c1[v] > oth_max) oth_max = c1[v]; }
    printf("w=%d L=%d ZF=%d SR=%d P=%llu | count(0)=%llu others %llu..%llu | P(adjacent equal)*2^w=%.4f | TV1=%.3e TV2=%.3e",
           w, L, ZF, SR, (unsigned long long)P, (unsigned long long)c1[0], (unsigned long long)oth_min, (unsigned long long)oth_max,
           (double)eq / P * nval, tv1 / 2, tv2 / 2);
    if (store) {                                                        /* minimal output period: check P/p for each prime p | P */
        uint64_t n = P; int ok = 1;
        for (uint64_t p = 2; p <= n; p++) if (n % p == 0) { while (n % p == 0) n /= p;
            uint64_t d = P / p; int same = 1; for (uint64_t i = 0; i < P && same; i++) same = seq[i] == seq[(i + d) % P];
            if (same) ok = 0; }
        printf(" | output period %s P", ok ? "==" : "<");
    }
    printf(" | P(even parity of y^y')-1/2 = %.5f (2^-(w+2) = %.5f)\n", (double)evenpar / (P - 1) - 0.5, 1.0 / (1 << (w + 2))); return 0;
}
