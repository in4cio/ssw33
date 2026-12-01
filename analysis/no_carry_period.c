/* sel33 (ROT=1) period and jump-ahead check.
 * State = (W[0..32], step k). After n full cycles W[j] = W0[j] + n*C[j] (mod 2^32), independent of outputs.
 * Position p = 33*q + r: W[j] = W0[j] + (q + (j < r)) * C[j], next step uses selector k = r.  */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
static uint32_t W0[33], C[33]; static int KR[33];
static uint64_t sm;
static uint64_t sm64(void) {
    uint64_t z = (sm += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31);
}
static inline uint32_t rl(uint32_t v, int k) { return k ? (v << k) | (v >> (32 - k)) : v; }
typedef struct { uint32_t W[33]; unsigned k; } st_t;
static void jump_to(st_t *s, uint64_t p) {               /* O(33): set state to absolute position p */
    uint64_t q = p / 33; unsigned r = p % 33;
    for (int j = 0; j < 33; j++) s->W[j] = W0[j] + (uint32_t)(q + (j < (int)r)) * C[j];
    s->k = r;
}
static uint32_t next(st_t *s) {
    unsigned k = s->k; uint32_t sel = s->W[k], x = 0;
    for (int j = 0, b = 0; j < 33; j++) { if (j == (int)k) continue; if (sel >> b++ & 1) x ^= rl(s->W[j], KR[j]); }
    s->W[k] += C[k]; s->k = (k == 32) ? 0 : k + 1; return x;
}
int main(int argc, char **argv) {
    sm = argc > 1 ? strtoull(argv[1], 0, 0) : 0x1234567ULL;
    for (int i = 0; i < 33; i++) { W0[i] = (uint32_t)sm64(); C[i] = (uint32_t)sm64() | 1u; KR[i] = (5 + 7 * i) & 31; }
    st_t a, b;
    /* 1. jump == stepping */
    jump_to(&a, 0); int bad = 0;
    for (uint64_t i = 0; i < 5000000; i++) { if (i % 99991 == 0) { jump_to(&b, i); for (int t = 0; t < 50; t++) { st_t c = b; (void)c; }
            st_t c = a; if (next(&c) != next(&b)) bad++; } next(&a); }
    printf("jump vs stepping (5e6 steps, 51 probes): %s\n", bad ? "MISMATCH" : "OK");
    /* timing of an arbitrary jump */
    struct timespec t0, t1; volatile uint32_t sink = 0; clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < 1000000; i++) { jump_to(&b, 0x9E3779B97F4A7C15ULL * (i + 1) >> 20); sink ^= b.W[i % 33]; }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("jump time: %.1f ns per arbitrary jump\n", ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / 1e6);
    /* 2. period: P = 33*2^32. Output period divides P; rule out the maximal proper divisors P/2, P/3, P/11 */
    const uint64_t P = 33ULL << 32; const uint64_t cand[4] = { P, P / 2, P / 3, P / 11 }; const char *nm[4] = { "P", "P/2", "P/3", "P/11" };
    for (int c = 0; c < 4; c++) {
        uint64_t eq = 0, N = 1000000, start = 123456789;
        jump_to(&a, start); jump_to(&b, start + cand[c]);
        for (uint64_t i = 0; i < N; i++) eq += next(&a) == next(&b);
        printf("offset %-5s = %14llu outputs: %llu / %llu equal\n", nm[c], (unsigned long long)cand[c], (unsigned long long)eq, (unsigned long long)N);
    }
    return 0;
}
