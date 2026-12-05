Errors: 0.

## multifieldqa_en (qa_f1_score, n = 92, GPUs: NVIDIA H200)

Mean score. Brackets: difference against FullKV, then against the reference variant where one exists. * = 95% paired-bootstrap interval excludes zero.

| Variant | 25% |
|---|---:|
| FullKV | 47.6 |
| snapkv | 46.6 (-1.0) |
| adakv | 47.5 (-0.2; vs adakv_uniform +0.8) |
| headkv | 48.7 (+1.1) |
| streamingllm | 31.3 (-16.3*; vs snapkv -15.3*) |
| h2o | 42.8 (-4.8*; vs snapkv -3.8*) |
| adakv_uniform | 46.6 (-1.0; vs snapkv +0.0) |
| headkv_shuffled | 46.6 (-1.0; vs headkv -2.1) |

