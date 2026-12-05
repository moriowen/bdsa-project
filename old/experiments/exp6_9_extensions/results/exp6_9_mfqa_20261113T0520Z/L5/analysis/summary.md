Errors: 0.

## multifieldqa_en (qa_f1_score, n = 92, GPUs: NVIDIA A40)

Mean score. Brackets: difference against FullKV, then against the reference variant where one exists. * = 95% paired-bootstrap interval excludes zero.

| Variant | 5% |
|---|---:|
| FullKV | 48.3 |
| snapkv | 47.9 (-0.5) |
| adakv | 48.3 (-0.0; vs adakv_uniform +0.5) |
| headkv | 48.6 (+0.2) |
| streamingllm | 27.4 (-20.9*; vs snapkv -20.5*) |
| h2o | 36.6 (-11.7*; vs snapkv -11.2*) |
| adakv_uniform | 47.9 (-0.5; vs snapkv +0.0) |
| headkv_shuffled | 43.0 (-5.4; vs headkv -5.6*) |

