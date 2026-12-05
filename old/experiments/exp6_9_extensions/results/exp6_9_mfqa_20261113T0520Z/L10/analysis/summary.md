Errors: 0.

## multifieldqa_en (qa_f1_score, n = 92, GPUs: NVIDIA H200)

Mean score. Brackets: difference against FullKV, then against the reference variant where one exists. * = 95% paired-bootstrap interval excludes zero.

| Variant | 10% |
|---|---:|
| FullKV | 47.6 |
| snapkv | 48.7 (+1.1) |
| adakv | 48.0 (+0.3; vs adakv_uniform -0.7) |
| headkv | 47.2 (-0.5) |
| streamingllm | 30.4 (-17.2*; vs snapkv -18.3*) |
| h2o | 39.2 (-8.5*; vs snapkv -9.5*) |
| adakv_uniform | 48.7 (+1.1; vs snapkv +0.0) |
| headkv_shuffled | 42.6 (-5.0*; vs headkv -4.5*) |

