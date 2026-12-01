# SSW33: a self-selecting multi-word Weyl generator

SSW33 is a pseudorandom number generator for simulation. Its state is a 1056-bit Weyl counter, split into 33 words of 32 bits, together with a step index. The words take turns as selector: at step *r*, word *r* chooses through its 32 bits which of the other 32 words are rotated and combined by exclusive-or to form the 32-bit output. Word *r* is then advanced, and its carry ripples into the next word.

Proved properties:

- The period is exactly 33·2¹⁰⁵⁶ outputs.
- Over the period, every 32-bit value appears exactly equally often.
- The state at any position has a closed form, so a jump of any length costs one multi-precision multiplication (0.1–0.9 µs).

SSW33 passes SmallCrush, Crush and BigCrush (TestU01), and PractRand to 512 GB, in both bit orders. A vectorised implementation produces one output every 2.3 ns on one AVX-512 core. **It is not a cryptographic generator.**

This repository holds the code, analysis programs and complete test logs behind the paper

> Pedro R. M. Inácio, *SSW33: a self-selecting multi-word Weyl generator with exact period, exact one-dimensional uniformity and constant-time jump-ahead*, submitted to Mathematics and Computers in Simulation.

## Minimal use

`src/ssw33_portable.c` is a complete, dependency-free implementation:

```c
ssw33_t g;
ssw33_init_tables();
ssw33_seed(&g, 0x5EED7E00);        /* 66 draws from SplitMix64: words of X0 and odd words of C */
uint32_t x = ssw33_next(&g);
```

## Building

TestU01 is needed for the test drivers.

```sh
make TU01=/path/to/testu01   # builds everything into bin/
make TU01=/path/to/testu01 check
```

The `check` target verifies that the AVX-512 kernel equals the scalar reference, including forced zero selectors, and that the portable and AVX-512 versions produce identical output.

## Layout

| Path | Contents |
|---|---|
| `src/ssw33_portable.c` | Portable C implementation (Listing 1 of the paper) |
| `src/ssw33_avx512.c` | AVX-512 implementation, with TestU01, PractRand, stream and targeted-count drivers (modes listed in the file header) |
| `variants/no_corrections_avx512.c` | SSW33 without the zero-selector rule and without step-dependent rotations |
| `variants/no_carry_avx512.c` | 33 independent 32-bit Weyl words, i.e. no carries (`-DROT=0`: also no rotations) |
| `variants/no_rotation_scalar.c` | Scalar variant without rotations and without carries |
| `analysis/ssw33_model.py` | Exact big-integer model: cross-checks the C output, jumps, and the period offsets P, P/2, P/3, P/11 |
| `analysis/no_corrections_model.py` | The same model for the variant without the two corrections |
| `analysis/small_enumeration.c` | Exhaustive full-period enumeration for w = 4 and 5 (Table 1) |
| `analysis/small_enumeration_parity.c` | The same, with the parity bias of consecutive outputs (Proposition 1(ii)) |
| `analysis/no_carry_period.c` | Period 33·2³² of the variant without carries |
| `analysis/jump_timing.c` | Jump-ahead correctness and timing |
| `bench/competitors.c` | Throughput of xoshiro256++, SplitMix64, PCG32, Philox4x32-10 (scalar and AVX-512), Squares32, MT19937, MRG32k3a, with known-answer tests |
| `bench/xoshiro_jump.c` | Arbitrary-distance jump for xoshiro256++ (Berlekamp–Massey, carry-less multiplication, Barrett reduction) |
| `scripts/summarize_testu01.py` | Flags, hard failures and pooled Kolmogorov–Smirnov test over TestU01 logs |
| `scripts/fig_streams.py` | Figure 1, built from the stream logs |
| `scripts/queue_worker.sh` | The job queue used to run the campaigns |
| `logs/` | Every TestU01 and PractRand log used in the paper (below) |

## From paper to logs

| Paper | Logs |
|---|---|
| Table 4, SmallCrush / Crush / BigCrush | `logs/ssw33/small_*`, `crush_*`, `big_<seed>_<order>_<tests>.txt` |
| Table 4, PractRand | `logs/ssw33/pr_raw.txt`, `pr_rev.txt` |
| Re-runs of flagged BigCrush tests (Section 6) | `logs/ssw33_reruns/` |
| Table 3, zero and equal-pair counts | `logs/targeted_counts/` (`sel33c_*` = no corrections, `sel33d_*` = SSW33) |
| Figure 1, interleaved streams | `logs/ssw33/istream_m*.txt`, `logs/variants/no_corrections_streams/` |
| Table 2, ablation | `logs/variants/` |

Log files keep the internal names used while running: `sel33d` is SSW33, `sel33c` the variant without the two corrections, `sel33v` the variant without carries, and `sel33` the scalar variant without rotations. "raw" is the natural bit order, and "rev" has the 32 bits reversed.

Test seeds:

- PractRand and BigCrush: 0x5EED7E00 and 0x1234567;
- SmallCrush, Crush and the targeted re-runs: small integers (see file names).

Seeds are expanded with SplitMix64.

## Citation

See `CITATION.cff`.

## Licence

MIT; see `LICENSE`.
