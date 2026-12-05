Errors: 0.

## needles_4_both (exact match, n = 50, GPUs: NVIDIA H200, NVIDIA L40S)

Mean score. Brackets: difference against FullKV, then against the reference variant where one exists. * = 95% paired-bootstrap interval excludes zero.

| Variant | 10% | 2.5% | 1% |
|---|---:|---:|---:|
| FullKV | 30.0 | | |
| snapkv | 74.0 (+44.0*; vs first +40.0*; recall 94) | 46.0 (+16.0; vs first +44.0*; recall 84) | 2.0 (-28.0*; vs first +2.0; recall 52) |
| pyramidkv | 78.0 (+48.0*; vs first +30.0*; recall 94) | 52.0 (+22.0*; vs first +50.0*; recall 84) | 0.0 (-30.0*; vs first +0.0; recall 47) |
| adakv | 70.0 (+40.0*; vs first +42.0*; recall 92) | 22.0 (-8.0; vs first +22.0*; recall 68) | 0.0 (-30.0*; vs first +0.0; recall 44) |
| headkv | 46.0 (+16.0; vs first +2.0; recall 87) | 52.0 (+22.0*; vs first +30.0*; recall 84) | 42.0 (+12.0; vs first +36.0*; recall 75) |

## neardup_both (exact match, n = 50, GPUs: NVIDIA H200)

Mean score. Brackets: difference against FullKV, then against the reference variant where one exists. * = 95% paired-bootstrap interval excludes zero.

| Variant | 10% | 2.5% | 1% |
|---|---:|---:|---:|
| FullKV | 96.0 | | |
| snapkv | 96.0 (+0.0; vs first +32.0*; recall 96) | 96.0 (+0.0; vs first +34.0*; recall 96) | 94.0 (-2.0; vs first +36.0*; recall 94) |
| pyramidkv | 96.0 (+0.0; vs first +22.0*; recall 96) | 96.0 (+0.0; vs first +30.0*; recall 96) | 96.0 (+0.0; vs first +38.0*; recall 96) |
| adakv | 96.0 (+0.0; vs first +30.0*; recall 96) | 96.0 (+0.0; vs first +34.0*; recall 96) | 96.0 (+0.0; vs first +54.0*; recall 96) |
| headkv | 96.0 (+0.0; vs first +20.0*; recall 96) | 96.0 (+0.0; vs first +30.0*; recall 96) | 96.0 (+0.0; vs first +28.0*; recall 96) |

## multihop_both (exact match, n = 50, GPUs: NVIDIA L40S)

Mean score. Brackets: difference against FullKV, then against the reference variant where one exists. * = 95% paired-bootstrap interval excludes zero.

| Variant | 10% | 2.5% | 1% |
|---|---:|---:|---:|
| FullKV | 48.0 | | |
| snapkv | 48.0 (+0.0; vs first +40.0*; recall 48) | 40.0 (-8.0; vs first +36.0*; recall 40) | 16.0 (-32.0*; vs first +16.0*; recall 16) |
| pyramidkv | 50.0 (+2.0; vs first +40.0*; recall 50) | 42.0 (-6.0; vs first +38.0*; recall 42) | 18.0 (-30.0*; vs first +18.0*; recall 18) |
| adakv | 48.0 (+0.0; vs first +44.0*; recall 48) | 32.0 (-16.0*; vs first +28.0*; recall 32) | 8.0 (-40.0*; vs first +8.0*; recall 8) |
| headkv | 52.0 (+4.0; vs first +44.0*; recall 52) | 52.0 (+4.0; vs first +44.0*; recall 52) | 48.0 (+0.0; vs first +40.0*; recall 48) |

## needles_32_both (exact match, n = 50, GPUs: NVIDIA L40S)

Mean score. Brackets: difference against FullKV, then against the reference variant where one exists. * = 95% paired-bootstrap interval excludes zero.

| Variant | 10% | 2.5% | 1% |
|---|---:|---:|---:|
| FullKV | 0.0 | | |
| snapkv | 0.0 (+0.0; vs first +0.0; recall 16) | 0.0 (+0.0; vs first +0.0; recall 7) | 0.0 (+0.0; vs first +0.0; recall 2) |
| pyramidkv | 0.0 (+0.0; vs first +0.0; recall 25) | 0.0 (+0.0; vs first +0.0; recall 6) | 0.0 (+0.0; vs first +0.0; recall 3) |
| adakv | 0.0 (+0.0; vs first +0.0; recall 20) | 0.0 (+0.0; vs first +0.0; recall 5) | 0.0 (+0.0; vs first +0.0; recall 2) |
| headkv | 0.0 (+0.0; vs first +0.0; recall 51) | 0.0 (+0.0; vs first +0.0; recall 17) | 0.0 (+0.0; vs first +0.0; recall 7) |

## needles_16_both (exact match, n = 50, GPUs: NVIDIA A40, NVIDIA L40S)

Mean score. Brackets: difference against FullKV, then against the reference variant where one exists. * = 95% paired-bootstrap interval excludes zero.

| Variant | 10% | 2.5% | 1% |
|---|---:|---:|---:|
| FullKV | 0.0 | | |
| snapkv | 0.0 (+0.0; vs first +0.0; recall 36) | 0.0 (+0.0; vs first +0.0; recall 14) | 0.0 (+0.0; vs first +0.0; recall 8) |
| pyramidkv | 2.0 (+2.0; vs first +2.0; recall 52) | 0.0 (+0.0; vs first +0.0; recall 14) | 0.0 (+0.0; vs first +0.0; recall 7) |
| adakv | 0.0 (+0.0; vs first +0.0; recall 40) | 0.0 (+0.0; vs first +0.0; recall 13) | 0.0 (+0.0; vs first +0.0; recall 8) |
| headkv | 0.0 (+0.0; vs first +0.0; recall 69) | 0.0 (+0.0; vs first +0.0; recall 36) | 0.0 (+0.0; vs first +0.0; recall 18) |

## needles_1_both (exact match, n = 50, GPUs: NVIDIA H200, NVIDIA L40S)

Mean score. Brackets: difference against FullKV, then against the reference variant where one exists. * = 95% paired-bootstrap interval excludes zero.

| Variant | 10% | 2.5% | 1% |
|---|---:|---:|---:|
| FullKV | 100.0 | | |
| snapkv | 98.0 (-2.0; vs first +0.0; recall 98) | 98.0 (-2.0; vs first +0.0; recall 98) | 98.0 (-2.0; vs first +6.0; recall 98) |
| pyramidkv | 98.0 (-2.0; vs first +2.0; recall 98) | 98.0 (-2.0; vs first +0.0; recall 98) | 98.0 (-2.0; vs first +8.0; recall 98) |
| adakv | 98.0 (-2.0; vs first +2.0; recall 98) | 98.0 (-2.0; vs first +2.0; recall 98) | 98.0 (-2.0; vs first +18.0*; recall 98) |
| headkv | 98.0 (-2.0; vs first +2.0; recall 98) | 98.0 (-2.0; vs first +0.0; recall 98) | 98.0 (-2.0; vs first +0.0; recall 98) |

