GPUs: NVIDIA A40, NVIDIA H200, NVIDIA L40S. Missing answers: 0. Errors: 0.

Exact match (%) per cell. Columns: budget level as % of the prompt. FullKV is uncompressed.

| Cell | FullKV | SnapKV 1% | SnapKV 2.5% | SnapKV 10% | PyramidKV 1% | PyramidKV 2.5% | PyramidKV 10% | Ada-SnapKV 1% | Ada-SnapKV 2.5% | Ada-SnapKV 10% | HeadKV-R2 1% | HeadKV-R2 2.5% | HeadKV-R2 10% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| needles_4_last | 24 | 2* | 44* | 66* | 0* | 60* | 70* | 0* | 32 | 54* | 56* | 70* | 50* |
| needles_4_first | 22 | 0* | 2* | 34 | 0* | 2* | 48* | 0* | 0* | 28 | 6* | 22 | 44* |
| needles_16_last | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| needles_16_first | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| needles_32_last | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| needles_32_first | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

\* the 95% paired-bootstrap interval of (method − FullKV) excludes zero.

Needle recall (%): share of codes in the answer. * marks a recall interval that excludes zero.

| Cell | FullKV | SnapKV 1% | SnapKV 2.5% | SnapKV 10% | PyramidKV 1% | PyramidKV 2.5% | PyramidKV 10% | Ada-SnapKV 1% | Ada-SnapKV 2.5% | Ada-SnapKV 10% | HeadKV-R2 1% | HeadKV-R2 2.5% | HeadKV-R2 10% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| needles_4_last | 80 | 48* | 82 | 92* | 40* | 88* | 92* | 46* | 70* | 88* | 89* | 92* | 87* |
| needles_4_first | 74 | 10* | 42* | 74 | 10* | 47* | 80 | 4* | 31* | 70 | 48* | 67 | 82* |
| needles_16_last | 71 | 6* | 15* | 58* | 6* | 16* | 67 | 6* | 12* | 67 | 24* | 59* | 67 |
| needles_16_first | 75 | 1* | 9* | 30* | 0* | 10* | 37* | 0* | 5* | 29* | 11* | 28* | 63* |
| needles_32_last | 64 | 2* | 5* | 28* | 2* | 4* | 37* | 2* | 5* | 35* | 8* | 24* | 52* |
| needles_32_first | 70 | 1* | 3* | 14* | 1* | 3* | 15* | 0* | 2* | 14* | 3* | 9* | 46* |
