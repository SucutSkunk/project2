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

## 12. 실행 방법

데이터셋은 저장소에 포함되지 않습니다 (Fashion200K 이용 조건). `fashion_dataset/`을 저장소 루트에 두세요.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.check_metadata
```
