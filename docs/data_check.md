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

- (STEP 2에서 작성)

## 5. 품질 점검 결과 (STEP 3)

- (STEP 3에서 작성)
