# 데이터 점검 기록

데이터에 대해 **실제로 확인한 사실**만 적습니다. 새로 확인한 내용은 날짜와 함께 해당 절에 추가합니다.
Test는 봉인 상태이므로, test 행은 ID 비교와 `class_counts.csv`의 개수 외에는 다루지 않습니다.

## 1. 데이터 구조

- 경로: `fashion_dataset/` (Git에는 올리지 않음)
  - `metadata.csv`: 이미지별 메타데이터 (UTF-8 BOM, `encoding="utf-8-sig"`)
  - `class_mapping.csv`: `target_id` ↔ 클래스 이름
  - `class_counts.csv`: 클래스·분할별 이미지 수와 상품 수
  - `images/{train,val,test}/*.jpg`
- 출처: Fashion200K (Han et al., ICCV 2017)에서 상품 겹침과 중복을 정리하고 일부만 선택한 교육용 데이터

`metadata.csv` 컬럼:

| 컬럼 | 설명 | 모델 입력 |
|---|---|---|
| `image_id` | 이미지 식별자 | 금지 |
| `image_path` | `fashion_dataset/` 기준 상대 경로 | 금지 |
| `split` | 현재 분할 (train/val/test) | - |
| `target_id` | 정답 라벨 (0~4) | 정답 |
| `category`, `class_name_ko` | 클래스 이름 (영/한) | 금지 |
| `subcategory` | 세부 카테고리 (31개) | 금지 |
| `product_id`, `group_id` | 상품 식별자 | 금지 |
| `original_split` | Fashion200K 원본 분할 | - |
| `width`, `height`, `file_size_bytes` | 이미지 크기 정보 | - |
| `image_source`, `crop_applied` | 수집 경로, Crop 여부 | - |

## 2. 분할별 규모

| 분할 | 이미지 | 상품 |
|---|---|---|
| Train | 8,523 | 4,996 |
| Val | 1,722 | 1,000 |
| Test | 2,597 | 1,499 |
| 합계 | 12,842 | 7,495 |

클래스별 이미지 수 (`class_counts.csv` 기준):

| 클래스 | Train | Val | Test |
|---|---|---|---|
| 0 dress | 1,736 | 346 | 533 |
| 1 jacket | 1,615 | 331 | 502 |
| 2 pants | 1,670 | 340 | 503 |
| 3 skirt | 1,834 | 362 | 558 |
| 4 top | 1,668 | 343 | 501 |

상품 수는 클래스마다 Train 약 1,000개, Val 200개, Test 약 300개입니다.

## 3. 점검 결과 (2026-12-02, 메타데이터 기준)

- 파일 누락 0건, `image_id` 중복 0건, `image_path`의 폴더와 `split` 불일치 0건 (test 포함 전체 분할. CLAUDE.md의 허용 항목인 메타데이터 무결성 점검)
- `product_id`/`group_id`가 여러 분할에 걸친 경우 0건
- Val 1,722장은 모두 원본 train에서 분리됨 (`original_split=train`)
- train/val 10,245장 모두 이미 Crop됨 (`crop_applied=1`), `image_source`는 모두 `url` (train/val 행만 집계)
  - 이 Crop은 검출 결과로 잘라낸 영역이라 부정확할 수 있습니다 (출처: 데이터셋 안내 `fashion_dataset/README.md`. 직접 확인한 사실은 아님). 의류 잘림, 배경, 착용 사진의 오류 사례는 STEP 6에서 분석합니다.
- 상품 설명과 검출 점수는 운영자용으로 분리되어 `metadata.csv`에 없습니다 (출처: `fashion_dataset/README.md`). 잘림 여부는 이미지를 직접 보거나 크기·비율 같은 메타데이터로 판단해야 합니다.

아래 통계는 **train/val 행만** 사용했습니다 (이미지 10,245장, 상품 5,996개, 메타데이터 값만 사용, 재현: `python -m scripts.check_metadata`). 처음에는 test 행을 포함해 계산했으나 격리 규칙에 따라 다시 계산했습니다 (`decisions.md` 2026-12-02 기록).

- 상품당 이미지: 2장인 상품 4,249개, 1장인 상품 1,747개
- 이미지 크기:
  - 너비 63~384px, 중앙값 189
  - 높이 79~384px, 중앙값 384
  - 가로/세로 비율 0.20~2.04, 중앙값 0.57 (세로로 긴 이미지가 많음)

subcategory별 이미지 수 (train/val 합계, 31개):

| 클래스 | subcategory (이미지 수) |
|---|---|
| dress | casual_and_day_dresses 351, cocktail_dresses 383, gowns 324, maxi_and_long_dresses 343, mini_and_short_dresses 335, prom_and_formal_dresses 346 |
| jacket | blazers_and_suit_jackets 279, casual_jackets 459, denim_jackets 163, fur_jackets 130, leather_jackets 409, padded_and_down_jackets 225, waistcoats_and_gilets 281 |
| pants | cargo_pants 70, cropped_pants 360, full_length_pants 228, harem_pants 73, leggings 371, skinny_pants 293, straight-leg_pants 254, wide-leg_and_palazzo_pants 361 |
| skirt | knee_length_skirts 697, maxi_skirts 446, mid_length_skirts 587, mini_skirts 466 |
| top | blouses 348, long_sleeved_tops 411, shirts 292, short_sleeve_tops 378, sleeveless_and_tank_tops 321, t-shirts 261 |

- `cargo_pants`(70장)와 `harem_pants`(73장)는 표본이 적어 세부 유형별 성능을 해석할 때 주의가 필요합니다.
- 이 절에서 test 행을 포함한 항목은 파일 누락·`image_id` 중복·폴더와 `split` 불일치, 분할 간 ID 겹침뿐이며, 모두 CLAUDE.md의 허용 범위입니다. 이미지 내용은 보지 않았습니다.

## 4. EDA 결과 (STEP 2)

2026-12-03, **train/val 10,245장만** 사용했습니다. 재현: `python -m scripts.eda` (seed 42).
- 분포 그림(사진 없음): `outputs/figures/eda_size_by_class.png`, `outputs/figures/eda_brightness_by_class.png`
- 사진 그리드(Git 제외): `outputs/samples/eda/`. 그리드는 표시용 비율 유지 축소와 회색 패딩을 썼고, 학습 전처리와는 관계가 없습니다.
- [수치]는 스크립트로 전수 계산한 값이고, [육안]은 그리드를 보고 판단한 것(1인, 표본)입니다. [육안] 항목은 전체로 일반화하지 않습니다.

### 4.1 이미지와 메타데이터 대응, 채널 [수치]
- 10,245장 모두 파일을 열 수 있었고, 실제 크기와 CSV의 `width`/`height` 불일치는 0건입니다.
- PIL mode는 전부 `RGB`(10,245장)입니다. 흑백(L)·CMYK·RGBA는 없습니다. `convert("RGB")`는 안전장치로만 남기면 됩니다.

### 4.2 클래스 불균형 [수치]
- 이미지 수의 최대/최소 비율: train 1.136 (skirt 1,834 / jacket 1,615), val 1.094. 클래스별 상품 수는 train 998~1,000, val 200으로 같습니다.
- 클래스 사이의 이미지 수 차이는 상품당 이미지 수 차이에서 옵니다. 상품당 평균 이미지 수는 skirt 1.83, dress 1.74, pants·top 1.68, jacket 1.62입니다.
- 불균형이 작아서 재표집이나 가중치를 꼭 써야 할 근거는 없습니다.

### 4.3 해상도와 종횡비 [수치]
클래스별 Q1 / 중앙값 / Q3:

| 클래스 | 너비 | 높이 | 종횡비(w/h) | 가로>세로 비율 |
|---|---|---|---|---|
| dress | 133 / 157 / 183 | 365 / 384 / 384 | 0.36 / 0.44 / 0.52 | 0.2% |
| jacket | 198 / 246 / 280 | 345 / 384 / 384 | 0.61 / 0.69 / 0.76 | 1.7% |
| pants | 136 / 149 / 169 | 384 / 384 / 384 | 0.37 / 0.41 / 0.47 | 0.0% |
| skirt | 169 / 198 / 240 | 280 / 364 / 384 | 0.52 / 0.63 / 0.80 | 5.7% |
| top | 204 / 251 / 287 | 332 / 384 / 384 | 0.62 / 0.71 / 0.80 | 6.0% |

- 긴 변이 384px인 이미지는 65.5%입니다. 원본이 긴 변 384px 기준으로 저장된 것으로 보입니다.
- **종횡비가 클래스마다 크게 다릅니다.** dress·pants는 좁고 길고(중앙값 0.41~0.44), jacket·top은 넓습니다(0.69~0.71). skirt는 그 사이이고 퍼짐이 가장 큽니다.
  - 비율 유지 Resize + Padding을 쓰면 패딩 폭에 종횡비 정보가 남아서, 모델이 실루엣 비율을 단서로 쓸 수 있습니다. 옷 모양에서 나오는 정당한 정보이지만, Crop 품질에 따라 달라지는 단서이기도 합니다. → 가설은 `decisions.md` 2026-12-03 기록 참고
- 짧은 변이 100px 미만인 이미지는 91장이고, 그중 dress가 57장입니다. 대부분 긴 드레스·가운이 좁게 잘린 경우입니다(최소 77×384).

### 4.4 밝기와 배경 [수치 + 육안]
| 클래스 | 평균 밝기 | 테두리 밝기 | 테두리 흰색 비율 | 흰 배경 대리 지표 |
|---|---|---|---|---|
| dress | 141.7 | 210.6 | 0.575 | 6.1% |
| jacket | 123.6 | 186.7 | 0.514 | 0.9% |
| pants | 133.6 | 199.3 | 0.505 | 0.9% |
| skirt | 128.7 | 190.7 | 0.456 | 1.3% |
| top | 155.1 | 193.4 | 0.471 | 3.0% |

- 정의: 밝기는 그레이스케일(L) 0~255. 테두리는 짧은 변의 5% 폭이고, 흰색은 L ≥ 235입니다. 흰 배경 대리 지표는 테두리의 90% 이상이 흰색인 이미지 비율입니다(전체 2.5%, train 2.6%, val 2.0%).
- top이 가장 밝고 jacket이 가장 어둡습니다. 흰 셔츠·블라우스와 가죽·패딩 재킷 같은 색 차이로 보입니다 [육안 해석].
- 밝기 분포 (`eda_brightness_by_class.png` 왼쪽, 수치는 `summary.txt` [4]):

  | 클래스 | 밝기 중앙값 | 밝음(≥200) 비율 | 어두움(<100) 비율 |
  |---|---|---|---|
  | dress | 134.0 | 17.2% | 25.7% |
  | jacket | 112.2 | 9.2% | 37.4% |
  | pants | 122.3 | 13.9% | 27.6% |
  | skirt | 119.6 | 15.0% | 38.6% |
  | top | 157.1 | **29.3%** | 20.4% |

  - 대부분 클래스는 80–120 근처에 봉우리가 하나 있습니다. top만 215–225 근처에 두 번째 봉우리가 있습니다. skirt의 봉우리(70–80)가 가장 어둡습니다.
  - Crop된 이미지라 옷이 화면 대부분을 차지하므로, 이 밝기는 주로 옷 색을 반영한다고 봅니다 [해석]. → 가설 H4 (`decisions.md` 2026-12-03 기록)
- 테두리 흰색 비율 분포 (같은 그림 오른쪽): 모든 클래스에서 0 근처에 막대가 있습니다(테두리가 전부 옷이나 몸). dress는 0.75–0.85 쪽으로 치우쳐 있고(여백이 많음), skirt는 0.3–0.45에 넓게 퍼져 있습니다(꽉 잘림).
- [육안] 배경은 거의 모두 흰색이나 밝은 단색의 스튜디오 배경입니다. 실외나 복잡한 배경은 그리드에서 드물었습니다(가운 1장 등).
- [육안] 흰 배경 대리 지표가 1인 그룹(클래스별 8장, 40장)은 대부분 사람이 없는 상품 단독 사진(고스트 마네킹이나 평면 촬영)이었습니다. 지표가 0인 그룹은 대부분 착용 사진이었습니다. 다만 Crop이 옷에 딱 맞아 테두리에 옷이 걸리면 단독 사진도 0이 되므로, **이 지표는 단독 사진의 일부만 잡습니다**(재현율이 낮음).

### 4.5 상품 단독 사진과 착용 사진 [육안, 표본 60장]
무작위 60장(seed 44, train 52 / val 8)을 큰 그리드로 보고 분류했습니다(`grid_bg_check_big*.jpg`, 목록은 `bg_check_sample.csv`).
- 신체(손·팔·다리·얼굴·목)가 보이는 착용 사진 31장, 상품 단독 11장, 판단 불가 18장(신체가 안 보이지만 착용으로 보이는 레깅스·바지 클로즈업 등)
- **착용 사진에는 다른 옷이 함께 찍힌 경우가 많습니다.** 재킷 안의 상의, 스커트 위의 상의, 블라우스 아래의 바지 등 최소 8장에서 대상 외 의류가 보였습니다. 이미지 하나에 여러 클래스의 옷이 들어가는 경우입니다(`규칙.md` "착용 사진 다중 의류 가설", STEP 6 검증 대상).
- 1인이 저해상도로 본 결과이고 표본도 작아서 비율은 참고만 합니다.

### 4.6 Crop으로 잘린 사례 [육안]
`grid_crop_suspects.jpg` (종횡비 극단값, 짧은 변 최소, 높이 200 미만인 dress)
- 종횡비 최대 쪽(가로로 긴 이미지)은 대부분 skirt·top이 위아래로 잘린 띠 모양입니다. 예를 들어 미니스커트 밑단만 보이거나(136×79) 크롭탑 가슴 부분만 보입니다. 옷의 길이 정보가 거의 없습니다.
- 종횡비 최소 쪽은 긴 가운과 와이드 바지가 좁게 잘린 경우입니다(77~88px × 384). 옷 전체는 남아 있습니다.
- 짧은 변 최소 쪽에는 옷 일부만 남은 사례가 있습니다. 바지 한쪽 다리(68×189), 상의 리본 부분(74×92) 등입니다.
- 높이 200 미만인 dress 중에는 반팔 티셔츠와 스커트를 함께 입은 것처럼 보이는 이미지가 있습니다(같은 상품의 2장으로 보임). 라벨 오류로 확정하지 않고, STEP 3의 라벨 확인 후보로 넘깁니다.
- 거의 완전히 흰 이미지 1장: `fashion_a9d8ca254e8567978a68e3dd` (train, skirt, 밝기 255, 표준편차 0). 표준편차가 15 미만인 이미지는 117장입니다. 손상·빈 이미지 점검은 STEP 3에서 합니다.

### 4.7 subcategory와 혼동 쌍 가설 확인 [수치 + 육안]
subcategory별 종횡비 중앙값과 흰 배경 비율은 `outputs/samples/eda/summary.txt` [5]에 있습니다. 눈에 띄는 것:
- skirt 안에서도 종횡비가 크게 다릅니다: mini_skirts 0.885, knee_length 0.671, mid_length 0.562, maxi_skirts 0.445. maxi_skirts의 종횡비는 pants(0.37~0.44)와 거의 같습니다.
- top의 sleeveless_and_tank_tops(0.590)와 jacket의 waistcoats_and_gilets(0.584)는 각 클래스 안에서 가장 좁고, 서로 값이 비슷합니다.

README 1.3 혼동 쌍 가설 (`grid_pair_*.jpg`, subcategory별 무작위 10장, seed 43, 1인 육안):

판단의 "기각할 근거 없음"은 가설이 **확인됐다는 뜻이 아닙니다.** 표본에서 가설과 맞지 않는 모습을 보지 못했다는 뜻입니다. 비슷함의 기준을 정하지 않았고, 비슷하지 않은 사례도 세지 않았습니다. 사람 눈에 비슷한 것과 모델이 헷갈리는 것은 다를 수 있으므로, 검증은 STEP 6에서 Val Confusion Matrix의 해당 셀과 subcategory별 오류율로 합니다.

| 혼동 쌍 | 관찰 [육안] | 판단 |
|---|---|---|
| top ↔ dress (blouses, long_sleeved_tops ↔ mini_and_short_dresses) | 무늬·소재·소매는 비슷합니다. 차이는 주로 **길이**(상의는 골반, 원피스는 허벅지 아래)입니다. long_sleeved_tops에 상·하의 세트처럼 보이는 사례가 1장 있었습니다. | 기각할 근거 없음 (근거: 표본 육안만. 종횡비는 blouses 0.716, mini_and_short_dresses 0.518로 오히려 다름). 밑단이 잘리면 구분 단서가 사라질 수 있습니다. |
| pants ↔ skirt (wide-leg_and_palazzo ↔ maxi_skirts) | 실루엣(세로로 길고 넓음)과 종횡비가 매우 비슷합니다. 대부분은 다리 사이의 갈라짐으로 구분되지만, 트임이 있는 맥시스커트는 다리가 드러납니다. | 기각할 근거 없음 (근거: 표본 육안 + 종횡비 중앙값 maxi_skirts 0.445, pants 0.37~0.44). 네 쌍 중 겉모습이 가장 비슷해 보였습니다. |
| top ↔ jacket (sleeveless_and_tank_tops, shirts ↔ waistcoats_and_gilets, casual_jackets) | 조끼·질레는 소매가 없어 민소매 상의와 비슷하고, 대부분 긴소매 상의 위에 입은 착용 사진입니다. 체크 셔츠는 셔츠형 재킷과 비슷해 보입니다. | 기각할 근거 없음 (근거: 표본 육안 + 종횡비 중앙값 sleeveless_and_tank_tops 0.590, waistcoats_and_gilets 0.584). 이미지에 다른 상의가 함께 보이는 것이 혼동을 키울 수 있습니다. |
| dress ↔ skirt (Crop 부정확) | 위아래가 잘린 skirt 띠 이미지는 확인했습니다. 상반신이 잘려 skirt처럼 보이는 dress는 이번 표본에서 직접 보지 못했습니다. | 판단 보류 (표본에서 해당 사례를 보지 못함). STEP 6 오분류에서 확인합니다. |

- subcategory 그리드(`grid_sub_*.jpg`)에서 클래스 정의와 크게 어긋나는 subcategory는 없었습니다. 개별 이미지 수준의 경계 사례(티셔츠 원피스처럼 보이는 긴 상의, 운동복 상의처럼 보이는 maxi_and_long_dresses 1장)는 있었고, 이것도 라벨 오류로 확정하지 않습니다.

## 5. 품질 점검 결과 (STEP 3)

- (STEP 3에서 작성)
