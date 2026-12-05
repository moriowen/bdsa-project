| Method | Differing answers | Worse than FullKV | Same | Better | Unclear |
|---|---:|---:|---:|---:|---:|
| SnapKV | 43 | 13 | 25 | 3 | 2 |
| PyramidKV | 43 | 12 | 22 | 4 | 5 |
| Ada-SnapKV | 46 | 16 | 25 | 3 | 2 |
| HeadKV-R2 | 41 | 10 | 26 | 2 | 3 |

Worse-than-FullKV cases (AI pre-label) with the evidence check:

| Case | FullKV → method | Evidence kind | Evidence tokens | Union coverage | Head-level retention | In the 20 candidates |
|---|---|---|---:|---:|---:|---|
| snapkv-001 | correct → incorrect | sentence | 56 | 1.00 | 0.12 | yes |
| pyramidkv-001 | correct → incorrect | sentence | 56 | 0.96 | 0.09 | yes |
| adakv-001 | correct → incorrect | sentence | 56 | 1.00 | 0.14 | yes |
| headkv-001 | correct → incorrect | sentence | 56 | 1.00 | 0.19 | yes |
| snapkv-014 | correct → incomplete | sentence | 18 | 1.00 | 0.11 |  |
| pyramidkv-014 | correct → incomplete | sentence | 18 | 1.00 | 0.12 |  |
| adakv-014 | correct → incomplete | sentence | 18 | 1.00 | 0.16 |  |
| headkv-014 | correct → incomplete | sentence | 18 | 1.00 | 0.25 |  |
| snapkv-030 | correct → incomplete | sentence | 35 | 0.94 | 0.11 | yes |
| adakv-030 | correct → incorrect | sentence | 35 | 0.97 | 0.13 | yes |
| snapkv-034 | incomplete → incorrect | sentence | 33 | 0.52 | 0.01 |  |
| pyramidkv-034 | incomplete → incorrect | sentence | 33 | 0.85 | 0.01 |  |
| adakv-034 | incomplete → incorrect | sentence | 33 | 0.79 | 0.01 |  |
| headkv-034 | incomplete → incorrect | sentence | 33 | 0.79 | 0.01 | yes |
| snapkv-048 | incomplete → incorrect | sentence | 22 | 0.95 | 0.09 |  |
| pyramidkv-048 | incomplete → incorrect | sentence | 22 | 0.91 | 0.06 |  |
| adakv-048 | incomplete → incorrect | sentence | 22 | 1.00 | 0.11 |  |
| snapkv-049 | incomplete → incorrect | sentence | 15 | 1.00 | 0.02 |  |
| pyramidkv-049 | incomplete → incorrect | sentence | 15 | 0.93 | 0.02 |  |
| adakv-049 | incomplete → incorrect | sentence | 15 | 1.00 | 0.01 |  |
| snapkv-050 | correct → incorrect | sentence | 27 | 1.00 | 0.08 | yes |
| pyramidkv-050 | correct → incorrect | sentence | 27 | 1.00 | 0.07 | yes |
| adakv-050 | correct → incorrect | sentence | 27 | 1.00 | 0.09 | yes |
| headkv-050 | correct → incorrect | sentence | 27 | 1.00 | 0.12 | yes |
| adakv-055 | correct → incomplete | sentence | 19 | 1.00 | 0.15 |  |
| snapkv-056 | correct → incorrect | sentence | 31 | 1.00 | 0.16 | yes |
| pyramidkv-063 | correct → incorrect | sentence | 13 | 0.77 | 0.04 | yes |
| snapkv-065 | correct → incomplete | sentence | 20 | 1.00 | 0.18 |  |
| pyramidkv-065 | correct → incomplete | sentence | 20 | 1.00 | 0.15 | yes |
| adakv-065 | correct → incomplete | sentence | 20 | 1.00 | 0.20 | yes |
| headkv-065 | correct → incomplete | sentence | 20 | 1.00 | 0.24 | yes |
| pyramidkv-070 | correct → incorrect | sentence | 6 | 0.00 | 0.00 |  |
| adakv-070 | correct → incorrect | sentence | 6 | 0.50 | 0.00 |  |
| headkv-070 | correct → incorrect | sentence | 6 | 1.00 | 0.00 |  |
| adakv-075 | incomplete → incorrect | sentence | 12 | 1.00 | 0.15 |  |
| headkv-075 | incomplete → incorrect | sentence | 12 | 1.00 | 0.20 |  |
| adakv-076 | correct → incorrect | sentence | 24 | 0.42 | 0.00 |  |
| snapkv-078 | correct → incorrect | sentence | 26 | 1.00 | 0.10 | yes |
| pyramidkv-078 | correct → incorrect | sentence | 26 | 1.00 | 0.09 | yes |
| adakv-078 | correct → incorrect | sentence | 26 | 1.00 | 0.13 | yes |
| headkv-078 | correct → incorrect | sentence | 26 | 1.00 | 0.19 | yes |
| snapkv-083 | correct → incomplete | sentence | 35 | 1.00 | 0.11 |  |
| adakv-083 | correct → incomplete | sentence | 35 | 1.00 | 0.13 |  |
| headkv-083 | correct → incomplete | sentence | 35 | 1.00 | 0.17 |  |
| snapkv-086 | correct → incorrect | sentence | 21 | 1.00 | 0.08 |  |
| pyramidkv-086 | correct → incorrect | sentence | 21 | 1.00 | 0.08 |  |
| adakv-086 | correct → incorrect | sentence | 21 | 1.00 | 0.10 |  |
| headkv-086 | correct → incorrect | sentence | 21 | 1.00 | 0.15 |  |
| snapkv-087 | incomplete → incorrect | sentence | 52 | 1.00 | 0.12 |  |
| pyramidkv-087 | incomplete → incorrect | sentence | 52 | 1.00 | 0.11 |  |
| adakv-087 | incomplete → incorrect | sentence | 52 | 1.00 | 0.14 |  |

Worse cases: 51. Head-level evidence retention below 0.5: 51. Of the 20 Phase candidates, 20 are pre-labeled worse.

Retention by comparison group (mean head-level retention of the evidence tokens):

- worse: 0.104 (n=51)
- same: 0.121 (n=98)
- better: 0.354 (n=12)
- unclear: 0.120 (n=12)

Within-question comparison (questions with both worse and same methods):

| Question | Mean retention, worse | Mean retention, same |
|---|---:|---:|
| #30 | 0.116 | 0.131 |
| #48 | 0.089 | 0.145 |
| #55 | 0.148 | 0.146 |
| #56 | 0.164 | 0.202 |
| #63 | 0.041 | 0.069 |
| #75 | 0.176 | 0.124 |
| #76 | 0.003 | 0.007 |
| #87 | 0.122 | 0.173 |

Worse methods kept less evidence than same methods in 6 of 8 questions.
