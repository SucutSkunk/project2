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
- `product_id`/`group_id`가 여러 분할에 걸친 경우: 0건. 상품 단위로 분할되어 있습니다(`group_id`와 `product_id`는 1:1). 같은 착용 모델이나 브랜드가 분할을 넘나드는지는 보장되지 않고, ID가 달라도 같은 상품으로 추정되는 이미지가 있습니다. 대응 없이 한계로 둡니다(4.1절).
- Val은 모두 Fashion200K 원본 train에서 분리됐습니다. train/val 이미지는 모두 이미 Crop된 상태입니다(`crop_applied=1`).

### 2.5 Test 격리
- Test는 최종 모델을 확정하기 전까지 봉인합니다. EDA, 학습, 튜닝, 오류 분석, VLM 분석에 쓰지 않습니다.
- 최종 평가는 `scripts/final_test.py`에서 1회만 합니다. 데이터 로딩 함수(`src/data.py`)는 기본값으로 train/val만 반환합니다.

## 3. EDA

train/val 10,245장만 사용했습니다. 자세한 수치와 그림 경로는 `docs/data_check.md` 4절에 있습니다. 재현: `python -m scripts.eda`

- 채널은 전부 RGB이고, 클래스 불균형은 이미지 수 기준 최대/최소 1.136(train)입니다. 클래스별 상품 수는 같습니다.
- 종횡비(w/h) 중앙값이 클래스마다 크게 다릅니다: pants 0.41, dress 0.44, skirt 0.63, jacket 0.69, top 0.71. maxi_skirts(0.445)는 pants와 비슷합니다.
- 배경은 거의 모두 밝은 단색의 스튜디오 배경입니다. 착용 사진이 많고(표본 60장 중 31장), 착용 사진에는 대상 외 의류가 함께 찍힌 경우가 있습니다. [육안, 표본]
- Crop으로 길이 정보가 잘린 skirt·top 이미지, 거의 흰 이미지 1장, 라벨 확인 후보가 있습니다. → STEP 3 품질 점검(4.1절)
- 1.3절의 혼동 쌍 중 세 쌍은 표본 육안 비교(subcategory별 10장)에서 가설을 기각할 근거를 찾지 못했습니다. 확인된 것은 아니며 STEP 6에서 Val로 검증합니다. pants↔skirt(와이드 팬츠 ↔ 맥시스커트)가 가장 비슷해 보였고, dress↔skirt는 판단을 보류했습니다.
- 이 관찰에서 나온 오류 가설(종횡비 단서, 다중 의류, 길이 잘림, 밝기 단서)은 STEP 6에서 Val로 검증합니다 (`docs/decisions.md` 2026-12-03).

![class-wise size distribution](outputs/figures/eda_size_by_class.png)

## 4. 전처리

train/val만 사용했습니다. 자세한 수치는 `docs/data_check.md` 5절, 결정과 근거는 `docs/decisions.md` 2026-12-03 기록에 있습니다. 데이터셋 사진이 들어간 그리드는 저장소에 올리지 않습니다.

### 4.1 데이터 품질 점검
| 항목 | 결과 | 처리 |
|---|---|---|
| 손상(디코딩 실패·크기 불일치) | 0건 | – |
| 완전 중복(MD5) | 0건 | – |
| 거의 단색 이미지 | 1장 (train skirt, 거의 흰색) | 그대로 둠 |
| 저대비(표준편차 < 15) | 117장 (train 102, val 15). 대부분 흰 배경 위의 흰색·연한 옷 [육안] | 손상이 아니라 어려운 사례로 보고 그대로 둠. STEP 6에서 val 15장의 오류율 확인 |
| 라벨 경계 사례 | dress 3장 (train). 상·하의처럼 보이기도 함 | 2인 육안 판정 "판단하기 어려움". 라벨 오류로 확정하지 않고 그대로 둠 |
| ID가 다른 거의 같은 사진 | val↔train 3쌍(판단 보류 1쌍), val의 0.2% | 그대로 둠. STEP 6 해석에 참고 |

- 제공된 라벨과 분할은 바꾸지 않습니다. 이미지를 제외하거나 학습 데이터를 줄이지 않습니다.
- dress에는 겉모습 기준의 정의가 없습니다. 라벨은 판매 카테고리일 가능성이 높습니다(추정). 1.2절의 정의는 가설입니다.
- ID가 다른 유사 이미지는 ImageNet ResNet18 임베딩의 코사인 유사도로 찾았습니다. 같은 `product_id`인 두 사진의 유사도(중앙값 0.887)가 가장 가까운 다른 상품(0.904)보다 낮습니다. 그래서 이 방법으로는 **거의 같은 사진만** 찾을 수 있고, 다른 각도로 찍은 같은 옷이나 색상 변형은 구분되지 않습니다.
- 사람·브랜드 교차는 메타데이터에 정보가 없고 분할도 바꿀 수 없어서 검토하지 않았습니다. 이 두 가지 때문에 Val·Test 성능은 새 상품에 대한 성능보다 다소 낙관적일 수 있습니다(11절 한계에 작성 예정).

### 4.2 입력 전처리 (`src/transforms.py`)
| | Train | Val / Test |
|---|---|---|
| 증강 | `RandomHorizontalFlip(0.5)`, `ColorJitter(밝기·대비·채도 0.1, hue 0)` | 없음 |
| 크기 조정 | 비율 유지 Resize(긴 변 224) + 가운데 **흰색 Padding** → 224×224 | 같음 |
| 정규화 | ImageNet mean/std (`ResNet18_Weights.DEFAULT`에서 값만 가져옴) | 같음 |

- `weights.transforms()`의 CenterCrop은 쓰지 않습니다. 세로로 긴 이미지(종횡비 중앙값 0.57)의 위아래를 약 50% 잘라 밑단·목선이 사라지기 때문입니다.
- 증강은 Padding보다 먼저 적용합니다. 반대로 하면 ColorJitter가 흰 여백의 색까지 바꿉니다.
- 검증: 무작위 200장의 출력은 모두 3×224×224이고, 증강 후에도 Padding 영역 최솟값이 255입니다. train/val 전수에서 `ResizePad` 출력의 내용 영역이 원본 전체 축소본과 다른(잘린) 이미지는 0장입니다(CenterCrop을 넣는 음성 대조에서는 전부 검출). 그리드에서도 밑단·목선·발목이 남은 것을 확인했습니다[육안].
- Dataset(`src/dataset.py`)은 `(이미지, target_id)`만 반환합니다. test 행이 있으면 `allow_test=True`일 때만 만들어집니다.

### 4.3 Padding 색: 흰색
Padding이 맞닿는 이미지 가장자리의 밝기(L, 0~255)는 중앙값 215.6입니다. 각 후보 색과 가장자리의 밝기 차이는 다음과 같습니다.

| 후보 | 밝기 차이 중앙값 | 차이 ≥ 100인 이미지 |
|---|---|---|
| **흰색 (255)** | **39.4** | **6.5%** |
| ImageNet mean 회색 | 98.6 | 48.0% |
| 검정 (0) | 215.6 | 99.2% |

- 검정·회색은 이미지 폭을 드러내는 세로 경계선을 만들어, 종횡비가 지름길 단서가 될 위험(H1)을 키울 수 있습니다. 배경이 순백은 아니지만 대부분 밝아서, 흰색이 경계가 가장 덜 도드라집니다.
- **색마다 학습해서 Val 점수로 고르지 않았습니다.**
  - 종횡비 단서는 val에서도 통하므로, 점수가 높은 색이 지름길을 더 쓰는 색일 수 있습니다.
  - 색에 따른 차이가 seed 노이즈보다 작을 가능성이 큽니다.
  - Scratch와 Transfer를 비교하려면 기준 전처리를 먼저 고정해야 합니다.
- 한계: Padding의 폭(= 종횡비)은 색과 관계없이 남습니다(Padding 비율 pants 0.57, dress 0.55, top 0.29). H1은 STEP 6에서 Val로 검증하고, 확인되면 STEP 8에서 Padding 색이나 크기 조정 방식을 단일 요인 실험으로 비교합니다.

## 12. 실행 방법

데이터셋은 저장소에 포함되지 않습니다 (Fashion200K 이용 조건). `fashion_dataset/`을 저장소 루트에 두세요.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.check_metadata
```

모든 스크립트는 저장소 루트에서 실행하고, train/val만 읽습니다. 그림과 요약은 `outputs/samples/`(Git 제외)에 저장됩니다.

| 스크립트 | 내용 | STEP |
|---|---|---|
| `scripts.check_metadata` | 메타데이터 요약 (분할·상품·크기) | 1 |
| `scripts.eda` | EDA 수치와 그리드 | 2 |
| `scripts.quality_check` | 손상·완전 중복·저대비 점검 | 3 |
| `scripts.padding_check` | Padding 색 근거 (가장자리 밝기) | 3 |
| `scripts.preprocess_check` | 전처리·증강 검증과 그리드 | 3 |
| `scripts.similarity_check` | 임베딩 유사도 점검 (GPU 권장) | 3 |

```powershell
.\.venv\Scripts\python.exe -m scripts.similarity_check
```
