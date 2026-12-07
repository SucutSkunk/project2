# seed 반복 요약 (ps_aug_split_desktop)

평균 ± 표준편차(ddof=1). 시간은 같은 GPU끼리만 비교합니다.

| group | GPU | seeds | Val Macro F1 | 범위 | 16~30 epoch F1 | best epoch | 수렴 epoch | 오답 | 모든 seed 오답 | 학습 파라미터 | epoch당 학습 초 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full3 | NVIDIA GeForce RTX 4070 SUPER | 3 | 0.9414 ± 0.0012 | 0.9402~0.9424 | 0.9310 ± 0.0013 | 25.7 ± 7.5 | 7.3 ± 4.2 | 100.3 ± 1.5 | 38 | 11,179,077 | 7.92 ± 0.17 |
| rot | NVIDIA GeForce RTX 4070 SUPER | 3 | 0.9361 ± 0.0007 | 0.9354~0.9369 | 0.9248 ± 0.0013 | 25.7 ± 3.5 | 6.7 ± 1.2 | 109.7 ± 1.5 | 43 | 11,179,077 | 10.50 ± 0.06 |
| gray | NVIDIA GeForce RTX 4070 SUPER | 3 | 0.9403 ± 0.0012 | 0.9393~0.9416 | 0.9299 ± 0.0014 | 23.7 ± 5.5 | 6.0 ± 3.5 | 102.3 ± 2.1 | 48 | 11,179,077 | 7.80 ± 0.02 |

## 클래스별 F1 (seed 평균 ± 표준편차)

| group | dress | jacket | pants | skirt | top |
|---|---|---|---|---|---|
| full3 | 0.951 ± 0.003 | 0.927 ± 0.013 | 0.970 ± 0.007 | 0.959 ± 0.014 | 0.900 ± 0.012 |
| rot | 0.946 ± 0.009 | 0.926 ± 0.001 | 0.963 ± 0.003 | 0.948 ± 0.004 | 0.898 ± 0.002 |
| gray | 0.951 ± 0.010 | 0.929 ± 0.008 | 0.965 ± 0.005 | 0.953 ± 0.001 | 0.904 ± 0.002 |

## run별

| group | run | seed | GPU | best epoch | Val Macro F1 | 16~30 F1 | 수렴 epoch | 오답 |
|---|---|---|---|---|---|---|---|---|
| full3 | 20261204-112616_transfer_full_desktop | 42 | NVIDIA GeForce RTX 4070 SUPER | 30 | 0.9415 | 0.9296 | 4 | 100 |
| full3 | 20261204-162755_transfer_full_s43_desktop | 43 | NVIDIA GeForce RTX 4070 SUPER | 17 | 0.9424 | 0.9314 | 12 | 99 |
| full3 | 20261204-163312_transfer_full_s44_desktop | 44 | NVIDIA GeForce RTX 4070 SUPER | 30 | 0.9402 | 0.9320 | 6 | 102 |
| rot | 20261207-130342_ps_full_rot_desktop | 42 | NVIDIA GeForce RTX 4070 SUPER | 26 | 0.9354 | 0.9234 | 6 | 111 |
| rot | 20261207-131009_ps_full_rot_s43_desktop | 43 | NVIDIA GeForce RTX 4070 SUPER | 22 | 0.9361 | 0.9253 | 8 | 110 |
| rot | 20261207-131633_ps_full_rot_s44_desktop | 44 | NVIDIA GeForce RTX 4070 SUPER | 29 | 0.9369 | 0.9258 | 6 | 108 |
| gray | 20261207-132301_ps_full_gray_desktop | 42 | NVIDIA GeForce RTX 4070 SUPER | 29 | 0.9393 | 0.9283 | 4 | 104 |
| gray | 20261207-132809_ps_full_gray_s43_desktop | 43 | NVIDIA GeForce RTX 4070 SUPER | 18 | 0.9416 | 0.9304 | 10 | 100 |
| gray | 20261207-133317_ps_full_gray_s44_desktop | 44 | NVIDIA GeForce RTX 4070 SUPER | 24 | 0.9401 | 0.9308 | 4 | 103 |
