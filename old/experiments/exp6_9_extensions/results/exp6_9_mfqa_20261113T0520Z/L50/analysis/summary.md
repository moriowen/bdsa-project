Errors: 0.

## multifieldqa_en (qa_f1_score, n = 92, GPUs: NVIDIA H200)

Mean score. Brackets: difference against FullKV, then against the reference variant where one exists. * = 95% paired-bootstrap interval excludes zero.

| Variant | 50% |
|---|---:|
| FullKV | 47.6 |
| snapkv | 47.8 (+0.2) |
| adakv | 47.5 (-0.2; vs adakv_uniform -0.3) |
| headkv | 46.7 (-0.9) |
| streamingllm | 35.2 (-12.5*; vs snapkv -12.6*) |
| h2o | 47.5 (-0.2; vs snapkv -0.3) |
| adakv_uniform | 47.8 (+0.2; vs snapkv +0.0) |
| headkv_shuffled | 45.5 (-2.2; vs headkv -1.3) |

