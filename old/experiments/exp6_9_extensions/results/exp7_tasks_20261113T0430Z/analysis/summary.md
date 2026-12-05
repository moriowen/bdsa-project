Errors: 0.

## hotpotqa (qa_f1_score, n = 200, GPUs: NVIDIA L40S)

Mean score. Brackets: difference against FullKV, then against the reference variant where one exists. * = 95% paired-bootstrap interval excludes zero.

| Variant | 10% | 2.5% | 1% |
|---|---:|---:|---:|
| FullKV | 49.1 | | |
| snapkv | 48.5 (-0.6) | 48.1 (-0.9) | 46.5 (-2.6*) |
| pyramidkv | 48.6 (-0.5) | 48.1 (-0.9) | 45.9 (-3.1*) |
| adakv | 48.8 (-0.2) | 48.7 (-0.4) | 45.1 (-4.0*) |
| headkv | 48.1 (-1.0*) | 48.7 (-0.4) | 47.9 (-1.1) |
| streamingllm | 43.7 (-5.3*; vs snapkv -4.8*) | 42.5 (-6.6*; vs snapkv -5.6*) | 40.3 (-8.7*; vs snapkv -6.2*) |
| h2o | 45.1 (-4.0*; vs snapkv -3.4*) | 45.3 (-3.8*; vs snapkv -2.9*) | 43.1 (-5.9*; vs snapkv -3.4*) |

## gov_report (rouge_score, n = 100, GPUs: NVIDIA A40, NVIDIA L40S)

Mean score. Brackets: difference against FullKV, then against the reference variant where one exists. * = 95% paired-bootstrap interval excludes zero.

| Variant | 10% | 2.5% | 1% |
|---|---:|---:|---:|
| FullKV | 30.9 | | |
| snapkv | 24.6 (-6.3*) | 20.9 (-10.0*) | 18.0 (-13.0*) |
| pyramidkv | 24.1 (-6.8*) | 20.8 (-10.1*) | 18.0 (-13.0*) |
| adakv | 24.7 (-6.3*) | 21.1 (-9.8*) | 19.3 (-11.6*) |
| headkv | 26.1 (-4.9*) | 22.0 (-9.0*) | 19.9 (-11.1*) |
| streamingllm | 22.7 (-8.2*; vs snapkv -1.9*) | 17.8 (-13.1*; vs snapkv -3.1*) | 15.8 (-15.1*; vs snapkv -2.1*) |
| h2o | 27.4 (-3.6*; vs snapkv +2.8*) | 23.5 (-7.4*; vs snapkv +2.6*) | 21.9 (-9.0*; vs snapkv +4.0*) |

## passage_retrieval_en (retrieval_score, n = 200, GPUs: NVIDIA L40S)

Mean score. Brackets: difference against FullKV, then against the reference variant where one exists. * = 95% paired-bootstrap interval excludes zero.

| Variant | 10% | 2.5% | 1% |
|---|---:|---:|---:|
| FullKV | 73.5 | | |
| snapkv | 73.5 (+0.0) | 72.5 (-1.0) | 72.0 (-1.5) |
| pyramidkv | 73.5 (+0.0) | 72.5 (-1.0) | 72.5 (-1.0) |
| adakv | 73.5 (+0.0) | 73.0 (-0.5) | 72.0 (-1.5) |
| headkv | 74.0 (+0.5) | 73.0 (-0.5) | 73.0 (-0.5) |
| streamingllm | 72.0 (-1.5; vs snapkv -1.5) | 73.0 (-0.5; vs snapkv +0.5) | 72.0 (-1.5; vs snapkv +0.0) |
| h2o | 69.0 (-4.5*; vs snapkv -4.5*) | 60.0 (-13.5*; vs snapkv -12.5*) | 67.5 (-6.0*; vs snapkv -4.5*) |

## lcc (code_sim_score, n = 200, GPUs: NVIDIA L40S)

Mean score. Brackets: difference against FullKV, then against the reference variant where one exists. * = 95% paired-bootstrap interval excludes zero.

| Variant | 10% | 2.5% | 1% |
|---|---:|---:|---:|
| FullKV | 60.6 | | |
| snapkv | 60.9 (+0.3) | 56.7 (-3.9*) | 49.7 (-10.9*) |
| pyramidkv | 57.5 (-3.0*) | 54.9 (-5.7*) | 47.7 (-12.9*) |
| adakv | 62.0 (+1.4) | 55.4 (-5.2*) | 50.2 (-10.3*) |
| headkv | 63.6 (+3.1*) | 57.7 (-2.9) | 49.8 (-10.8*) |
| streamingllm | 59.5 (-1.1; vs snapkv -1.4) | 53.1 (-7.5*; vs snapkv -3.6*) | 46.8 (-13.8*; vs snapkv -2.8*) |
| h2o | 53.7 (-6.9*; vs snapkv -7.2*) | 46.0 (-14.6*; vs snapkv -10.7*) | 41.7 (-18.9*; vs snapkv -8.0*) |

