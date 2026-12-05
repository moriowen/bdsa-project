GPUs: NVIDIA A40, NVIDIA H200, NVIDIA L40S. Missing answers: 0. Errors: 0.

Exact match (%) per cell. Columns: budget level as % of the prompt. FullKV is uncompressed.

| Cell | FullKV | SnapKV 1% | SnapKV 2.5% | SnapKV 10% | PyramidKV 1% | PyramidKV 2.5% | PyramidKV 10% | Ada-SnapKV 1% | Ada-SnapKV 2.5% | Ada-SnapKV 10% | HeadKV-R2 1% | HeadKV-R2 2.5% | HeadKV-R2 10% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| needles_1_last | 100 | 96 | 96 | 98 | 96 | 96 | 100 | 96 | 96 | 100 | 96 | 98 | 100 |
| needles_1_first | 98 | 92 | 98 | 98 | 90* | 98 | 96 | 80* | 96 | 96 | 98 | 98 | 96 |
| needles_4_last | 18 | 0* | 28 | 46* | 0* | 30 | 50* | 0* | 24 | 48* | 46* | 50* | 34* |
| needles_4_first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 2 |
| needles_16_last | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| needles_16_first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| needles_32_last | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| needles_32_first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| multihop_last | 40 | 30* | 36 | 40 | 26* | 38 | 40 | 26* | 34 | 40 | 38 | 38 | 40 |
| multihop_first | 8 | 0* | 4 | 8 | 0* | 4 | 10 | 0* | 4 | 4 | 8 | 8 | 8 |
| neardup_last | 98 | 94 | 98 | 98 | 94 | 98 | 98 | 92 | 98 | 98 | 98 | 98 | 98 |
| neardup_first | 72 | 58 | 62 | 64 | 58* | 66 | 74 | 42* | 62 | 66 | 68 | 66 | 76 |

\* the 95% paired-bootstrap interval of (method − FullKV) excludes zero.

Needle recall (%): share of codes in the answer. * marks a recall interval that excludes zero.

| Cell | FullKV | SnapKV 1% | SnapKV 2.5% | SnapKV 10% | PyramidKV 1% | PyramidKV 2.5% | PyramidKV 10% | Ada-SnapKV 1% | Ada-SnapKV 2.5% | Ada-SnapKV 10% | HeadKV-R2 1% | HeadKV-R2 2.5% | HeadKV-R2 10% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| needles_1_last | 100 | 96 | 96 | 98 | 96 | 96 | 100 | 96 | 96 | 100 | 96 | 98 | 100 |
| needles_1_first | 98 | 92 | 98 | 98 | 90* | 98 | 96 | 80* | 96 | 96 | 98 | 98 | 96 |
| needles_4_last | 74 | 41* | 72 | 83* | 34* | 74 | 82* | 28* | 65* | 82* | 84* | 86* | 80* |
| needles_4_first | 36 | 6* | 28* | 26* | 4* | 28* | 27* | 3* | 22* | 28* | 36 | 38 | 32 |
| needles_16_last | 53 | 3* | 10* | 38* | 2* | 10* | 49 | 3* | 7* | 46* | 18* | 46* | 57 |
| needles_16_first | 43 | 0* | 11* | 18* | 0* | 9* | 22* | 0* | 4* | 18* | 11* | 21* | 37* |
| needles_32_last | 58 | 1* | 4* | 21* | 1* | 3* | 28* | 1* | 4* | 29* | 6* | 19* | 48* |
| needles_32_first | 53 | 0* | 4* | 13* | 0* | 3* | 12* | 0* | 2* | 14* | 5* | 11* | 41* |
