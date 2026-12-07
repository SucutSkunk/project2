# seed 반복 요약 (ps_seeds5_desktop)

평균 ± 표준편차(ddof=1). 시간은 같은 GPU끼리만 비교합니다.

| group | GPU | seeds | Val Macro F1 | 범위 | 16~30 epoch F1 | best epoch | 수렴 epoch | 오답 | 모든 seed 오답 | 학습 파라미터 | epoch당 학습 초 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| scratch5 | NVIDIA GeForce RTX 4070 SUPER | 5 | 0.8868 ± 0.0027 | 0.8831~0.8901 | 0.8675 ± 0.0052 | 27.6 ± 2.5 | 15.6 ± 3.1 | 193.6 ± 5.1 | 52 | 11,179,077 | 7.82 ± 0.02 |
| full5 | NVIDIA GeForce RTX 4070 SUPER | 5 | 0.9395 ± 0.0029 | 0.9351~0.9424 | 0.9297 ± 0.0020 | 23.6 ± 7.2 | 5.4 ± 4.0 | 103.4 ± 4.8 | 31 | 11,179,077 | 7.88 ± 0.13 |
| full3 | NVIDIA GeForce RTX 4070 SUPER | 3 | 0.9414 ± 0.0012 | 0.9402~0.9424 | 0.9310 ± 0.0013 | 25.7 ± 7.5 | 7.3 ± 4.2 | 100.3 ± 1.5 | 38 | 11,179,077 | 7.92 ± 0.17 |

## 클래스별 F1 (seed 평균 ± 표준편차)

| group | dress | jacket | pants | skirt | top |
|---|---|---|---|---|---|
| scratch5 | 0.915 ± 0.017 | 0.838 ± 0.008 | 0.950 ± 0.007 | 0.922 ± 0.003 | 0.808 ± 0.012 |
| full5 | 0.951 ± 0.003 | 0.924 ± 0.011 | 0.969 ± 0.006 | 0.959 ± 0.010 | 0.895 ± 0.011 |
| full3 | 0.951 ± 0.003 | 0.927 ± 0.013 | 0.970 ± 0.007 | 0.959 ± 0.014 | 0.900 ± 0.012 |

## run별

| group | run | seed | GPU | best epoch | Val Macro F1 | 16~30 F1 | 수렴 epoch | 오답 |
|---|---|---|---|---|---|---|---|---|
| scratch5 | 20261203-225913_scratch_base_desktop | 42 | NVIDIA GeForce RTX 4070 SUPER | 29 | 0.8901 | 0.8743 | 19 | 188 |
| scratch5 | 20261207-133824_ps_scratch_s43_desktop | 43 | NVIDIA GeForce RTX 4070 SUPER | 24 | 0.8853 | 0.8669 | 13 | 197 |
| scratch5 | 20261207-134334_ps_scratch_s44_desktop | 44 | NVIDIA GeForce RTX 4070 SUPER | 30 | 0.8869 | 0.8694 | 19 | 194 |
| scratch5 | 20261207-134840_ps_scratch_s45_desktop | 45 | NVIDIA GeForce RTX 4070 SUPER | 29 | 0.8886 | 0.8673 | 13 | 189 |
| scratch5 | 20261207-135347_ps_scratch_s46_desktop | 46 | NVIDIA GeForce RTX 4070 SUPER | 26 | 0.8831 | 0.8598 | 14 | 200 |
| full5 | 20261204-112616_transfer_full_desktop | 42 | NVIDIA GeForce RTX 4070 SUPER | 30 | 0.9415 | 0.9296 | 4 | 100 |
| full5 | 20261204-162755_transfer_full_s43_desktop | 43 | NVIDIA GeForce RTX 4070 SUPER | 17 | 0.9424 | 0.9314 | 12 | 99 |
| full5 | 20261204-163312_transfer_full_s44_desktop | 44 | NVIDIA GeForce RTX 4070 SUPER | 30 | 0.9402 | 0.9320 | 6 | 102 |
| full5 | 20261207-135853_ps_full_s45_desktop | 45 | NVIDIA GeForce RTX 4070 SUPER | 26 | 0.9384 | 0.9274 | 2 | 105 |
| full5 | 20261207-140359_ps_full_s46_desktop | 46 | NVIDIA GeForce RTX 4070 SUPER | 15 | 0.9351 | 0.9281 | 3 | 111 |
| full3 | 20261204-112616_transfer_full_desktop | 42 | NVIDIA GeForce RTX 4070 SUPER | 30 | 0.9415 | 0.9296 | 4 | 100 |
| full3 | 20261204-162755_transfer_full_s43_desktop | 43 | NVIDIA GeForce RTX 4070 SUPER | 17 | 0.9424 | 0.9314 | 12 | 99 |
| full3 | 20261204-163312_transfer_full_s44_desktop | 44 | NVIDIA GeForce RTX 4070 SUPER | 30 | 0.9402 | 0.9320 | 6 | 102 |
