Errors: 0.

## multifieldqa_en (qa_f1_score, n = 92, GPUs: NVIDIA H200)

Mean score. Brackets: difference against FullKV, then against the reference variant where one exists. * = 95% paired-bootstrap interval excludes zero.

| Variant | 2.5% |
|---|---:|
| FullKV | 47.6 |
| snapkv | 45.4 (-2.2) |
| adakv | 44.4 (-3.2; vs adakv_uniform -1.0) |
| headkv | 46.7 (-1.0) |
| streamingllm | 27.3 (-20.3*; vs snapkv -18.1*) |
| h2o | 34.4 (-13.3*; vs snapkv -11.1*) |
| adakv_uniform | 45.4 (-2.2; vs snapkv +0.0) |
| headkv_shuffled | 35.5 (-12.2*; vs headkv -11.2*) |

