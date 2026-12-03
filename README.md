# 패션 상품 이미지 의류 유형 분류 (ResNet18 Scratch vs Transfer)

패션 상품 이미지를 5개 의류 유형(dress, jacket, pants, skirt, top)으로 분류합니다. 같은 ResNet18로 Scratch 학습과 Transfer Learning을 비교하고, 오분류 분석과 VLM 보조 분석을 거쳐 개선 실험을 한 뒤 최종 모델을 선정합니다.

> 작성 중입니다. 각 절은 해당 STEP을 마치면 채웁니다. 모든 수치는 실제 실행 결과입니다.

## 목차
1. 목적
2. 데이터
3. EDA
4. 전처리
5. 두 방식의 조건과 비교
6. 오류 분석
7. VLM 분석
8. 개선 실험
9. 최종 모델
10. Test 결과
11. 한계
12. 실행 방법

## 1. 목적

출처 표시: **[문서]** 과제·데이터셋 문서, **[집계]** `metadata.csv` 집계(`docs/data_check.md` 3절), **[가설]** 학습 전 추론. 가설은 이미지를 보기 전에 세운 것입니다. STEP 2 EDA에서 확인한 결과는 3절에 있고, 오류 관련 가설은 STEP 6에서 Val로 검증합니다.

### 1.1 Target과 활용 목적
- Target: `metadata.csv`의 `target_id`(0~4). 입력은 이미지 한 장뿐이고, `category`·`subcategory`·`product_id`·파일 경로는 입력에 쓰지 않습니다. [문서]
- 활용 목적: 상품 등록 시 카테고리 추천, 잘못 등록된 카테고리의 검수 보조 [문서]

### 1.2 클래스
| id | 클래스 | 일반적 의미 [가설] | 포함된 subcategory [집계] |
|---|---|---|---|
| 0 | dress (원피스) | 상의와 하의가 이어진 한 벌 | casual_and_day, cocktail, gowns, maxi_and_long, mini_and_short, prom_and_formal |
| 1 | jacket (재킷) | 다른 옷 위에 겹쳐 입는 아우터 | blazers_and_suit, casual, denim, fur, leather, padded_and_down, waistcoats_and_gilets |
| 2 | pants (바지) | 다리가 나뉜 하의 | cargo, cropped, full_length, harem, leggings, skinny, straight-leg, wide-leg_and_palazzo |
| 3 | skirt (스커트) | 다리가 나뉘지 않은 하의 | knee_length, maxi, mid_length, mini |
| 4 | top (상의) | 겹쳐 입지 않는 상의 | blouses, long_sleeved_tops, shirts, short_sleeve_tops, sleeveless_and_tank_tops, t-shirts |

- jacket에는 소매가 없는 `waistcoats_and_gilets`(281장)가, pants에는 `leggings`와 `wide-leg_and_palazzo_pants`가 포함됩니다. [집계] 이름상 다른 클래스와 경계가 가까운 유형입니다. [가설]

### 1.3 예상 혼동 관계
| 혼동 쌍 | 출처 | 관련 가능성이 있는 subcategory [가설] |
|---|---|---|
| top ↔ dress | [문서] | blouses, long_sleeved_tops ↔ mini_and_short_dresses |
| pants ↔ skirt | [문서] | wide-leg_and_palazzo_pants ↔ maxi_skirts |
| top ↔ jacket | [문서] | sleeveless_and_tank_tops, shirts ↔ waistcoats_and_gilets, casual_jackets |
| dress ↔ skirt | [가설] | Crop이 부정확해 상반신이 잘린 경우 (데이터셋 안내의 "Crop 부정확 가능"에서 추론) |

### 1.4 중요한 오류
- **특정 클래스를 계속 못 맞히는 오류**를 중요한 오류로 봅니다. 한 카테고리에서 추천과 검수를 쓸 수 없게 만들기 때문입니다. 판정은 Macro F1과 클래스별 Recall로 합니다.
- 어떤 오류를 깊게 분석할지는 STEP 6에서 Val 결과를 보고 정하고, 그 근거를 기록합니다. 분석 후보는 1.3의 혼동 쌍, 사진 조건(잘림·배경·착용 사진), 세부 유형(subcategory)입니다.
- threshold로 예측을 보류하는 방식은 과제 범위 밖이므로, 확신이 낮은 예측의 처리는 한계 절에서만 다룹니다.

### 1.5 평가 지표 (학습 전 확정)
- 핵심: **Macro F1**. 특정 클래스의 저하가 평균에 묻히지 않게 클래스별 성능을 같은 비중으로 반영합니다.
- 보조: Accuracy, 클래스별 Precision/Recall/F1, Confusion Matrix
- 모델 비교·오류 분석·개선 판단은 Validation으로만 하고, Test는 최종 모델 확정 뒤 1회만 평가합니다.

## 2. 데이터

자세한 내용과 재현 방법은 `docs/data_check.md` 1~3절에 있습니다.

### 2.1 출처와 이용 조건
- Fashion200K (Han et al., ICCV 2017)에서 상품 겹침과 중복을 정리하고 일부만 고른 교육용 데이터입니다. [문서]
- 원본 이미지의 이용·재배포 조건에 따라 이 저장소에는 이미지와 데이터셋 사진이 들어간 그림을 올리지 않습니다.

### 2.2 구성
- `metadata.csv`(이미지별 메타데이터, `encoding="utf-8-sig"`), `class_mapping.csv`, `class_counts.csv`, `images/{train,val,test}/*.jpg`
- 클래스별 폴더가 없으므로 `metadata.csv`의 `image_path`와 `target_id`를 읽는 **CSV 기반 Dataset**을 씁니다.
- 정답은 `target_id`(0~4)입니다. `category`, `subcategory`, `product_id`/`group_id`, 파일 경로는 모델 입력에 쓰지 않습니다. `subcategory`는 분석에만 씁니다.

### 2.3 분할별 규모 (제공 분할 그대로 사용)
| 분할 | 이미지 | 상품 |
|---|---|---|
| Train | 8,523 | 4,996 |
| Val | 1,722 | 1,000 |
| Test | 2,597 | 1,499 |

| 클래스 | Train | Val | Test |
|---|---|---|---|
| 0 dress | 1,736 | 346 | 533 |
| 1 jacket | 1,615 | 331 | 502 |
| 2 pants | 1,670 | 340 | 503 |
| 3 skirt | 1,834 | 362 | 558 |
| 4 top | 1,668 | 343 | 501 |

- Test 수치는 `class_counts.csv`에 있는 개수를 그대로 인용한 것입니다.
- 상품 수는 클래스마다 train 약 1,000개, val 200개, test 약 300개입니다. train/val 기준으로 상품당 이미지는 1~2장입니다(2장인 상품 4,249개, 1장인 상품 1,747개).

### 2.4 점검 결과 [집계]
- 파일 누락, `image_id` 중복, 경로 폴더와 `split` 불일치: 모두 0건 (test 포함 메타데이터 무결성 점검)
- `product_id`/`group_id`가 여러 분할에 걸친 경우: 0건. 상품 단위로 분할되어 있습니다. 같은 착용 모델이나 브랜드가 분할을 넘나드는지는 보장되지 않으므로 STEP 3에서 검토합니다.
- Val은 모두 Fashion200K 원본 train에서 분리됐습니다. train/val 이미지는 모두 이미 Crop된 상태입니다(`crop_applied=1`).

### 2.5 Test 격리
- Test는 최종 모델을 확정하기 전까지 봉인합니다. EDA, 학습, 튜닝, 오류 분석, VLM 분석에 쓰지 않습니다.
- 최종 평가는 `scripts/final_test.py`에서 1회만 합니다. 데이터 로딩 함수(`src/data.py`)는 기본값으로 train/val만 반환합니다.

## 3. EDA

train/val 10,245장만 사용했습니다. 자세한 수치와 그림 경로는 `docs/data_check.md` 4절에 있습니다. 재현: `python -m scripts.eda`

- 채널은 전부 RGB이고, 클래스 불균형은 이미지 수 기준 최대/최소 1.136(train)입니다. 클래스별 상품 수는 같습니다.
- 종횡비(w/h) 중앙값이 클래스마다 크게 다릅니다: pants 0.41, dress 0.44, skirt 0.63, jacket 0.69, top 0.71. maxi_skirts(0.445)는 pants와 비슷합니다.
- 배경은 거의 모두 밝은 단색의 스튜디오 배경입니다. 착용 사진이 많고(표본 60장 중 31장), 착용 사진에는 대상 외 의류가 함께 찍힌 경우가 있습니다. [육안, 표본]
- Crop으로 길이 정보가 잘린 skirt·top 이미지, 거의 흰 이미지 1장, 라벨 확인 후보가 있습니다. → STEP 3 품질 점검
- 1.3절의 혼동 쌍 중 세 쌍은 표본 육안 비교(subcategory별 10장)에서 가설을 기각할 근거를 찾지 못했습니다. 확인된 것은 아니며 STEP 6에서 Val로 검증합니다. pants↔skirt(와이드 팬츠 ↔ 맥시스커트)가 가장 비슷해 보였고, dress↔skirt는 판단을 보류했습니다.
- 이 관찰에서 나온 오류 가설(종횡비 단서, 다중 의류, 길이 잘림, 밝기 단서)은 STEP 6에서 Val로 검증합니다 (`docs/decisions.md` 2026-12-03).

![class-wise size distribution](outputs/figures/eda_size_by_class.png)

## 12. 실행 방법

데이터셋은 저장소에 포함되지 않습니다 (Fashion200K 이용 조건). `fashion_dataset/`을 저장소 루트에 두세요.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.check_metadata
```
