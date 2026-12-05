Errors: 0.

## multifieldqa_en (qa_f1_score, n = 92, GPUs: NVIDIA H200)

Mean score. Brackets: difference against FullKV, then against the reference variant where one exists. * = 95% paired-bootstrap interval excludes zero.

| Variant | 1% |
|---|---:|
| FullKV | 47.6 |
| snapkv | 38.8 (-8.8*) |
| adakv | 38.8 (-8.9*; vs adakv_uniform -0.0) |
| headkv | 45.9 (-1.7) |
| streamingllm | 24.7 (-22.9*; vs snapkv -14.1*) |
| h2o | 30.1 (-17.6*; vs snapkv -8.8*) |
| adakv_uniform | 38.8 (-8.8*; vs snapkv +0.0) |
| headkv_shuffled | 28.7 (-18.9*; vs headkv -17.2*) |

