# 강의 노트 종합 — 프로젝트 2 사용 범위

강의 「이미지 분석」 1~5장을 요약하고, 각 내용을 **패션 의류 5종 분류 프로젝트**(ResNet18 고정, Val 기준 선택, Test 1회)에 맞춰 판정한 결과입니다.

판정 기호: ✅ 사용 / ⚠️ 조건부·선택 / ❌ 범위 밖·금지

## 파일 목록

| 파일 | 포함 내용 | 주 연결 STEP |
|---|---|---|
| `1장_이미지_데이터와_전처리.md` | 참고: Dataset·DataLoader / 1강 픽셀·채널·입력 조건 / 2강 전처리·증강·분할·누수 | 2, 3, 4, 8 |
| `2장_CNN과_CV_태스크.md` | 1강 CNN, Scratch/FE/FT / 2강 분류 입출력·Softmax / 3강 탐지·세그 (근거만) | 1, 4, 5, 6 |
| `3장_평가와_오류분석.md` | 1강 IoU·mAP·Dice (지표 논리만) / 2강 오류 분석·개선 / 복습: CV 대표 Task | 1, 6, 8, 9 |
| `4장_임베딩과_군집화.md` | 1강 임베딩·유사도 / 2강 K-Means·프로파일링 | 2, 3, 6 |
| `5장_VLM.md` | 1강 VLM 개념·프롬프트 / 2강 API·구조화·검증 / 복습: VLM | 7 |

각 파일 안에서는 강의별로 `핵심 내용 → 우리 프로젝트에 적용할 때 달라지는 점 → (강의 코드 주의) → 프로젝트 범위 판정` 순서를 유지합니다.

---

## 1. 사용 범위 한눈에 보기

### ✅ 사용 (핵심)
| 영역 | 기법 | STEP |
|---|---|---|
| 데이터 | CSV 기반 Dataset (`utf-8-sig`, train/val 기본, `include_test=True`일 때만 test) | 2~4 |
| 전처리 | `convert("RGB")`, **비율 유지 Resize + Padding → 224**, ImageNet mean/std, train/eval transform 분리 | 3 |
| 증강 (Train만) | HorizontalFlip, 약한 ColorJitter | 3~5 |
| 모델 | ResNet18 Scratch / FE (**BN 통계 고정**) / Partial FT / Full FT, `fc → 5` | 4, 5 |
| 학습 | CrossEntropy, 학습 대상만 optimizer에, `model.eval()` + `inference_mode()` 평가 | 4, 5 |
| 평가 | Macro F1 (핵심), Accuracy, 클래스별 P/R/F1, Confusion Matrix, 손실 곡선, 시간, 파라미터 수 | 전체 |
| 오류 분석 | 혼동 쌍, 조건·subcategory별 **오류율**, softmax 확률·margin, 확률 높은 오답 → 라벨 오류 **후보** | 6 |
| 임베딩 | Train↔Val 유사 이미지 점검, 오분류 사례의 최근접 train 이웃 | 3, 6 |
| 군집 | K-Means 프로파일링 (군집 × 클래스·subcategory), 군집별 val 오류율 | 2, 6 |
| 개선 | 관찰된 오류 → 단일 요인 실험, 같은 Val로 전후 비교, 기록 양식 | 8 |
| VLM | Blind 구조화 질문 (Pydantic), 3단계 검증, 필드별 VLM 오류율 | 7 |

### ⚠️ 조건부 / 선택
| 기법 | 조건 |
|---|---|
| `weights.transforms()` (Resize 256 + CenterCrop), 정사각 강제 Resize | 기본값 아님. 전처리 비교 실험(STEP 8)으로만 |
| 작은 회전·이동, 약한 Crop (scale ≥ 0.85), RandomGrayscale | 증강 실험 후보. 밑단·소매가 남는지 직접 확인 |
| 차등 학습률 (parameter group) | 쓰면 바뀐 조건으로 기록 |
| Train 내부 재표집, class/sample weight | 관찰된 오류와 연결될 때만 |
| `StratifiedGroupKFold` / `GroupShuffleSplit` | 학습 데이터를 줄이는 실험에서 상품 단위 추출용으로만 |
| Calibration, PR 곡선/AP, ImageNet zero-shot 예측 | 보조 분석 |
| 사전학습 vs Fine-tuned 임베딩 비교 | 해석 보강 |
| Silhouette Score | 참고용 |
| 대량 VLM 태깅 (예: 착용 여부) | 비용·이용 조건 확인 후 |

### ❌ 범위 밖 / 금지
- 다른 backbone, 직접 설계한 CNN, MLP, 임베딩 + 별도 분류기 (kNN·LR), VLM을 분류기로 사용
- 객체 탐지·세그멘테이션 모델, IoU·mAP·Dice, 탐지 → Crop → 분류 파이프라인
- 새로 분할하기 (`random_split`, Stratified 재분할), 외부 데이터 추가
- 강한 `RandomResizedCrop`, 상하 반전, 큰 회전 (라벨 보존 위반 가능)
- 확률 threshold로 예측 보류
- 군집 번호·`category`·`subcategory`·`product_id`·경로를 모델 입력으로 사용
- **test 이미지의 EDA·임베딩·군집·VLM·예측** (최종 1회 평가 전까지)

---

## 2. 노트에서 나온 주요 결정과 주의점

1. **`weights.transforms()`를 그대로 쓰지 않습니다.** CenterCrop이 세로로 긴 이미지(비율 중앙값 0.57)의 위아래를 약 절반 자를 수 있습니다. 정규화 값만 가져옵니다. → 1장
2. **FE의 BN 고정은 `requires_grad=False`만으로는 안 됩니다.** backbone BN을 eval로 유지하고 running_mean이 변하지 않았는지 확인합니다. → 2장 1강
3. **착용 사진의 다중 의류**(라벨은 한 상품, 화면에는 여러 의류)를 핵심 오류 가설 후보로 둡니다. EDA 태깅 → 오류율 비교 → VLM으로 보강합니다. → 2장 2·3강, 3장 2강, 5장 1강
4. **조건별 비교는 건수가 아니라 비율로** 하고, 교란 요인을 확인하며, 한 클래스가 오르면 다른 클래스도 봅니다. → 3장 2강
5. **임베딩·군집·VLM은 분석 도구**입니다. 모델 구조나 입력을 바꾸지 않습니다. → 4장, 5장
6. **VLM은 blind 질문 + 선택지형 스키마**로 운영하고, 응답 자체도 사람이 대조해 신뢰도를 기록합니다. → 5장

## 3. 강의에 없지만 노트에 보강 후보로 적은 것
실제로 쓰게 되면 출처와 한계를 따로 기록합니다.
- Grad-CAM (주목 영역) — 2장 3강
- 다중 seed 반복 (평균 ± 편차) — 3장 2강
- perceptual hash 중복 점검 — 4장 1강
- t-SNE / UMAP 시각화 — 4장 2강

## 4. 강의 코드의 알려진 오류
| 위치 | 문제 |
|---|---|
| 1장 참고 3-3 | `__getitem__` 안에 transform 정의가 잘못 들어감 |
| 1장 참고 6-1 | `SimpleCNN` 미완성 (`nn.` 누락, `nn.Linear(~)`, `self.network` 없음), epoch 안에서 DataLoader를 다시 만들어 shuffle이 사라짐 |
| 1장 1강 2-3절 | 설명용 메모가 코드 안에 있음, `unsqueeze` 다음에 `squeeze`가 있어 결과와 불일치 |
| 5장 2강 1절 | `system` 메시지 딕셔너리가 닫히지 않은 문법 오류 |
