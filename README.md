# n_queens

CUDA solver for exact N-Queens counting using the $D_4$ constellation
decomposition, a depth-indexed 16-byte reload stack, and preemptible
slice scheduling.

## Versions

- `main` v3.0: int4/PTX solver (previous baseline).
- `faf-cuda-reload` v4: $D_4$ constellation + depth-indexed reload kernel +
  preemptible slice scheduler (this branch).

## Usage

```bash
cd src && bash compile.sh
./src/n_queens <N> [preset_queens]   # N in [6,28], preset_queens default 6
```

The production preset is 6 for $N=20$--21, 7 for $22\le N\le27$, and 8 for
the $N=28$ campaign.  `NQ_BLOCK`, `NQ_K`, and `NQ_SLICE` override the
per-$N$ block size, queue depth, and slice budget.

## Single-GPU results

Kernel time (ms) on one RTX 4090; the last two columns are speedups over the
v3.0 int4/PTX solver and the $D_4$ capture solver.

| N | v3.0 (int4/PTX) | $D_4$ capture | v4 reload (depth-indexed) | vs v3.0 | vs $D_4$ |
|---:|---:|---:|---:|---:|---:|
| 17 | 126 | 136 | 137 | 0.92x | 0.99x |
| 18 | 181 | 196 | 179 | 1.01x | 1.09x |
| 19 | 566 | 443 | 306 | 1.85x | 1.45x |
| 20 | 3307 | 2417 | 1218 | 2.72x | 1.98x |
| 21 | 25337 | 18720 | 8669 | 2.92x | 2.16x |
| 22 | 216740 | 155871 | 73793 | 2.94x | 2.11x |

Production uses the reload solver from $N=20$.

## Eight-GPU end-to-end results

Wall-clock time (seconds unless noted) including host-side generation,
preset expansion, transfer, kernel, and reduction.

| N | preset / block | 8x5090 | 8x4090 | v3.0 (8x5090) | speedup |
|---:|:---:|---:|---:|---:|---:|
| 20 | r6 / 128 | 1.69 s | 2.17 s | 2.15 s | 1.27x |
| 21 | r6 / 32 | 3.85 s | 4.03 s | 4.91 s | 1.28x |
| 22 | r7 / 64 | 14.7 s | 16.5 s | 29.1 s | 1.98x |
| 23 | r7 / 64 | 77.1 s | 98.9 s | 232.7 s | 3.02x |
| 24 | r7 / 32 | 666 s | 867 s | 2205 s | 3.31x |
| 25 | r7 / 96 | 6551 s | 8573 s | 21880 s | 3.34x |
| 26 | r7 / 96 | ~66000 s (est.) | --- | 218592 s | ~3.31x |
| 27 | r7 / 32 | 8.54 d | --- | 28.4 d | 3.33x |
| 28 | r8 / 64 | 25.2 d on 32 RTX 5090 (4 groups of 8; 4 parts x 4 chunks) | | | |

Notes:
- $N=26$ r7 is estimated from the $N=25$ and $N=27$ r7 runs.
- The measured $N=26$ control used the $N=28$ binary/configuration
  (r8, four parts, four chunks) on one group of eight RTX 5090 GPUs and
  reproduced the known count in 20.6 hours.

## Exact results for the large boards

- $N=26$: 20.6 hours (same-configuration control; exact count
  `22317699616364044`).
- $N=27$: 8.54 days on eight RTX 5090 GPUs (r7; exact count
  `234907967154122528`), 3.33x faster than the 28.4-day main v3.0 (int4/PTX) run.
- $N=28$: 25.2 days on 32 RTX 5090 GPUs (four independent groups of eight;
  r8; exact count
  `2564269152506723832`).

## Citation

If you are interested, please cite our previous paper:

> Guangchao Yao and Yali Li. *High-Performance N-Queens Solver on GPU:
> Iterative DFS with Zero Bank Conflicts.* arXiv:2511.12009, 2025.
> <https://arxiv.org/abs/2511.12009>
