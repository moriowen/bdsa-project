# Experiment 2 results: F1 against budget

F1 is LongBench word overlap (0 to 100), not correctness. Delta = method minus FullKV from the same Slurm task (same GPU), paired bootstrap 95% interval.

| Level | Method | Answers | F1 | Delta vs FullKV | 95% interval | Same tokens as FullKV | Bytes matched | Mean prefill MiB |
|---|---|---:|---:|---:|---|---:|---:|---:|
| 50% | FullKV | 92 | 47.18 | | | | | |
| 50% | snapkv | 92 | 47.39 | +0.21 | -1.8 to +2.2 | 69 | 92 | 296.75 |
| 50% | pyramidkv | 92 | 46.83 | -0.34 | -2.5 to +1.5 | 79 | 92 | 296.74 |
| 50% | adakv | 92 | 47.25 | +0.07 | -1.7 to +1.8 | 77 | 92 | 296.7 |
| 50% | headkv | 92 | 46.44 | -0.74 | -2.9 to +0.9 | 81 | 0 | 269.08 |
| 25% | FullKV | 92 | 47.52 | | | | | |
| 25% | snapkv | 92 | 46.41 | -1.11 | -3.6 to +1.4 | 60 | 92 | 148.38 |
| 25% | pyramidkv | 92 | 46.64 | -0.89 | -3.5 to +1.3 | 62 | 92 | 148.39 |
| 25% | adakv | 92 | 47.69 | +0.17 | -2.0 to +2.4 | 62 | 92 | 148.33 |
| 25% | headkv | 92 | 48.96 | +1.44 | -0.7 to +3.5 | 67 | 92 | 148.38 |
| 10% | FullKV | 92 | 47.52 | | | | | |
| 10% | snapkv | 92 | 48.43 | +0.91 | -2.6 to +4.8 | 53 | 92 | 59.35 |
| 10% | pyramidkv | 92 | 47.93 | +0.41 | -3.4 to +4.5 | 53 | 92 | 59.35 |
| 10% | adakv | 92 | 48.93 | +1.41 | -1.9 to +5.1 | 55 | 92 | 59.29 |
| 10% | headkv | 92 | 47.54 | +0.02 | -2.8 to +2.7 | 57 | 92 | 59.35 |
| 5% | FullKV | 92 | 47.52 | | | | | |
| 5% | snapkv | 92 | 47.81 | +0.29 | -3.4 to +4.3 | 51 | 92 | 29.67 |
| 5% | pyramidkv | 92 | 48.24 | +0.72 | -3.3 to +4.9 | 50 | 84 | 29.66 |
| 5% | adakv | 92 | 47.06 | -0.46 | -4.2 to +3.6 | 52 | 78 | 29.63 |
| 5% | headkv | 92 | 47.52 | -0.00 | -3.5 to +3.4 | 52 | 92 | 29.67 |
| 2.5% | FullKV | 92 | 47.18 | | | | | |
| 2.5% | snapkv | 92 | 45.81 | -1.36 | -5.7 to +3.1 | 45 | 92 | 14.84 |
| 2.5% | pyramidkv | 92 | 45.79 | -1.38 | -5.2 to +2.3 | 46 | 73 | 14.84 |
| 2.5% | adakv | 92 | 44.54 | -2.63 | -7.3 to +2.1 | 42 | 57 | 14.78 |
| 2.5% | headkv | 92 | 46.32 | -0.85 | -4.5 to +2.7 | 50 | 92 | 14.83 |
| 1% | FullKV | 92 | 47.52 | | | | | |
| 1% | snapkv | 92 | 38.45 | -9.07 | -14.2 to -4.2 | 32 | 92 | 5.94 |
| 1% | pyramidkv | 92 | 36.46 | -11.06 | -16.5 to -6.1 | 31 | 41 | 5.92 |
| 1% | adakv | 92 | 39.15 | -8.37 | -13.8 to -3.0 | 32 | 28 | 5.89 |
| 1% | headkv | 92 | 45.57 | -1.95 | -6.4 to +2.5 | 49 | 86 | 5.96 |

## FullKV in each task against the completed 16 MiB run

| Level | GPU | Identical answers |
|---|---|---:|
| 50% | NVIDIA A100-PCIE-40GB | 92 / 92 |
| 25% | NVIDIA L40S | 90 / 92 |
| 10% | NVIDIA L40S | 90 / 92 |
| 5% | NVIDIA L40S | 90 / 92 |
| 2.5% | NVIDIA A100-PCIE-40GB | 92 / 92 |
| 1% | NVIDIA L40S | 90 / 92 |

## Method pairs (A minus B)

| Level | Pair | All questions | Matched bytes only | Settled |
|---|---|---|---|---|
| 50% | snapkv - pyramidkv | +0.55 (-1.6 to +2.8, n=92) | +0.55 (-1.6 to +2.8, n=92) | yes |
| 50% | snapkv - adakv | +0.13 (-0.8 to +1.1, n=92) | +0.13 (-0.8 to +1.1, n=92) | yes |
| 50% | snapkv - headkv | +0.95 (-0.7 to +2.9, n=92) | n < 10 | yes |
| 50% | pyramidkv - adakv | -0.42 (-2.8 to +1.8, n=92) | -0.42 (-2.8 to +1.8, n=92) | yes |
| 50% | pyramidkv - headkv | +0.40 (-1.2 to +2.2, n=92) | n < 10 | yes |
| 50% | adakv - headkv | +0.81 (-0.8 to +2.8, n=92) | n < 10 | yes |
| 25% | snapkv - pyramidkv | -0.22 (-2.6 to +2.3, n=92) | -0.22 (-2.6 to +2.3, n=92) | yes |
| 25% | snapkv - adakv | -1.28 (-3.3 to +0.5, n=92) | -1.28 (-3.3 to +0.5, n=92) | yes |
| 25% | snapkv - headkv | -2.55 (-5.0 to -0.1, n=92) | -2.55 (-5.0 to -0.1, n=92) | yes |
| 25% | pyramidkv - adakv | -1.06 (-3.4 to +0.9, n=92) | -1.06 (-3.4 to +0.9, n=92) | yes |
| 25% | pyramidkv - headkv | -2.32 (-4.9 to -0.1, n=92) | -2.32 (-4.9 to -0.1, n=92) | yes |
| 25% | adakv - headkv | -1.27 (-3.4 to +0.9, n=92) | -1.27 (-3.4 to +0.9, n=92) | yes |
| 10% | snapkv - pyramidkv | +0.50 (-1.7 to +2.8, n=92) | +0.50 (-1.7 to +2.8, n=92) | yes |
| 10% | snapkv - adakv | -0.50 (-1.7 to +0.7, n=92) | -0.50 (-1.7 to +0.7, n=92) | yes |
| 10% | snapkv - headkv | +0.89 (-2.3 to +4.5, n=92) | +0.89 (-2.3 to +4.5, n=92) | yes |
| 10% | pyramidkv - adakv | -1.00 (-3.2 to +1.0, n=92) | -1.00 (-3.2 to +1.0, n=92) | yes |
| 10% | pyramidkv - headkv | +0.39 (-3.1 to +4.2, n=92) | +0.39 (-3.1 to +4.2, n=92) | yes |
| 10% | adakv - headkv | +1.39 (-1.5 to +4.8, n=92) | +1.39 (-1.5 to +4.8, n=92) | yes |
| 5% | snapkv - pyramidkv | -0.43 (-1.5 to +0.6, n=92) | -0.47 (-1.6 to +0.7, n=84) | yes |
| 5% | snapkv - adakv | +0.75 (-0.3 to +1.9, n=92) | +0.89 (-0.4 to +2.3, n=78) | yes |
| 5% | snapkv - headkv | +0.29 (-2.2 to +3.5, n=92) | +0.29 (-2.2 to +3.5, n=92) | yes |
| 5% | pyramidkv - adakv | +1.18 (+0.1 to +2.5, n=92) | +1.19 (-0.2 to +2.7, n=71) | no |
| 5% | pyramidkv - headkv | +0.72 (-2.0 to +4.0, n=92) | +0.81 (-2.2 to +4.4, n=84) | yes |
| 5% | adakv - headkv | -0.46 (-3.2 to +2.9, n=92) | -0.35 (-3.5 to +3.5, n=78) | yes |
| 2.5% | snapkv - pyramidkv | +0.02 (-2.4 to +3.0, n=92) | +0.03 (-3.0 to +3.8, n=73) | yes |
| 2.5% | snapkv - adakv | +1.27 (-0.2 to +3.0, n=92) | +0.24 (-1.4 to +2.0, n=57) | yes |
| 2.5% | snapkv - headkv | -0.51 (-3.5 to +2.8, n=92) | -0.51 (-3.5 to +2.8, n=92) | yes |
| 2.5% | pyramidkv - adakv | +1.25 (-2.0 to +4.0, n=92) | -0.98 (-5.8 to +2.5, n=54) | yes |
| 2.5% | pyramidkv - headkv | -0.53 (-2.7 to +1.6, n=92) | +0.35 (-2.1 to +2.7, n=73) | yes |
| 2.5% | adakv - headkv | -1.78 (-5.1 to +1.8, n=92) | +1.55 (-2.6 to +6.7, n=57) | yes |
| 1% | snapkv - pyramidkv | +1.99 (-0.4 to +5.1, n=92) | +1.01 (-0.6 to +3.2, n=41) | yes |
| 1% | snapkv - adakv | -0.70 (-4.1 to +2.3, n=92) | +0.51 (-3.7 to +4.0, n=28) | yes |
| 1% | snapkv - headkv | -7.12 (-11.8 to -2.8, n=92) | -5.70 (-10.4 to -1.3, n=86) | yes |
| 1% | pyramidkv - adakv | -2.69 (-6.9 to +0.8, n=92) | -1.87 (-7.6 to +3.0, n=16) | yes |
| 1% | pyramidkv - headkv | -9.11 (-13.9 to -4.8, n=92) | -8.14 (-14.8 to -2.4, n=40) | yes |
| 1% | adakv - headkv | -6.42 (-10.2 to -2.7, n=92) | -4.96 (-10.3 to +0.3, n=28) | no |

## Critical budget (smallest level still token-identical to FullKV at that level and above)

| Method | above 50% | 50 | 25 | 10 | 5 | 2.5 | 1 | Non-monotone | rho length | rho answer position | rho occurrences |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| snapkv | 23 | 10 | 7 | 3 | 5 | 15 | 29 | 4 | -0.213 | 0.179 | 0.23 |
| pyramidkv | 13 | 17 | 10 | 4 | 5 | 15 | 28 | 5 | -0.219 | 0.148 | 0.232 |
| adakv | 15 | 16 | 8 | 3 | 9 | 13 | 28 | 6 | -0.165 | 0.064 | 0.23 |
| headkv | 11 | 14 | 10 | 7 | 3 | 2 | 45 | 7 | -0.304 | 0.004 | 0.113 |

- Tolerance index: 0 = needs more than 50%, 6 = still identical at 1%. Positive Spearman = higher feature value tolerates smaller budgets. Correlations only.
- 60 pairwise intervals per table; about 3 can exclude zero by chance.
