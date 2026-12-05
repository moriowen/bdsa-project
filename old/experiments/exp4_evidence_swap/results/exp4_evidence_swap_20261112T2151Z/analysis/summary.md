# Experiment 4: evidence swap per case

F1 is LongBench word overlap (0 to 100). 'Restored' = token-identical to FullKV's answer. Random = 5 swaps that evict the same rows but insert random positions the method did not keep.

| Case | Reproduces | FullKV F1 | Method F1 | Evidence F1 | Random F1 (mean; range) | Evidence restored | Random restored | Effect (F1 >= FullKV, no random does) | Evidence slots kept / inserted / total |
|---|---|---:|---:|---:|---|---|---:|---|---|
| adakv-001 (#1) | yes | 80.0 | 36.4 | 80.0 | 36.4 (36.4 to 36.4) | yes | 0/5 | yes | 1992 / 12019 / 14336 |
| adakv-030 (#30) | yes | 100.0 | 61.5 | 90.9 | 51.0 (35.3 to 66.7) | no | 0/5 | no | 2482 / 17315 / 22784 |
| adakv-050 (#50) | yes | 53.7 | 25.0 | 57.9 | 23.0 (18.2 to 27.6) | no | 0/5 | yes | 1798 / 16390 / 19456 |
| adakv-065 (#65) | yes | 34.5 | 66.7 | 51.6 | 66.7 (66.7 to 66.7) | no | 0/5 | no | 1087 / 9342 / 10496 |
| adakv-078 (#78) | yes | 92.3 | 50.0 | 58.8 | 31.6 (0.0 to 46.2) | no | 0/5 | no | 281 / 25650 / 34816 |
| headkv-001 (#1) | yes | 80.0 | 15.4 | 62.5 | 3.1 (0.0 to 15.4) | no | 0/5 | no | 2705 / 4819 / 14336 |
| headkv-034 (#34) | yes | 25.0 | 18.2 | 19.0 | 18.4 (18.2 to 19.0) | no | 0/5 | no | 2688 / 13627 / 40192 |
| headkv-050 (#50) | yes | 53.7 | 34.5 | 53.7 | 26.2 (21.4 to 27.6) | no | 0/5 | yes | 1123 / 4415 / 9728 |
| headkv-065 (#65) | yes | 34.5 | 58.8 | 55.2 | 42.7 (32.0 to 58.8) | no | 0/5 | no | 1591 / 4297 / 10496 |
| headkv-078 (#78) | yes | 92.3 | 31.6 | 83.3 | 31.9 (31.6 to 33.3) | no | 0/5 | no | 690 / 12604 / 30464 |
| pyramidkv-001 (#1) | yes | 80.0 | 18.2 | 62.5 | 10.9 (0.0 to 18.2) | no | 0/5 | no | 1341 / 12131 / 14336 |
| pyramidkv-050 (#50) | yes | 53.7 | 25.0 | 62.9 | 25.0 (25.0 to 25.0) | no | 0/5 | yes | 586 / 8926 / 9728 |
| pyramidkv-063 (#63) | yes | 41.4 | 44.4 | 66.7 | 59.6 (31.6 to 66.7) | no | 0/5 | no | 527 / 12321 / 13568 |
| pyramidkv-065 (#65) | yes | 34.5 | 66.7 | 41.2 | 66.7 (66.7 to 66.7) | no | 0/5 | no | 661 / 9547 / 10496 |
| pyramidkv-078 (#78) | yes | 92.3 | 33.3 | 58.8 | 3.3 (0.0 to 16.7) | no | 0/5 | no | 78 / 18354 / 20992 |
| snapkv-001 (#1) | yes | 80.0 | 36.4 | 62.5 | 36.4 (36.4 to 36.4) | no | 0/5 | no | 1811 / 12781 / 14592 |
| snapkv-030 (#30) | yes | 100.0 | 72.7 | 100.0 | 34.1 (27.3 to 37.5) | no | 0/5 | yes | 1176 / 13160 / 14336 |
| snapkv-050 (#50) | yes | 53.7 | 25.0 | 73.3 | 24.7 (23.5 to 25.0) | no | 0/5 | yes | 683 / 9045 / 9728 |
| snapkv-056 (#56) | yes | 25.0 | 25.0 | 23.5 | 25.0 (25.0 to 25.0) | no | 0/5 | no | 1576 / 7384 / 8960 |
| snapkv-078 (#78) | yes | 92.3 | 40.0 | 90.9 | 37.8 (0.0 to 50.0) | no | 0/5 | no | 107 / 20885 / 20992 |

Cases complete: 20 of 20. Evidence effect by F1: 6. By exact restoration: 1. Identity reproduced the stored answer in 20 cases.
