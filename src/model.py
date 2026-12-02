"""STEP 4·5: ResNet18 생성.

- scratch: resnet18(weights=None), 전체 학습
- transfer: ResNet18_Weights.DEFAULT, FE / Partial FT / Full FT 중 선택
  - FE: 파라미터 고정 → fc 교체 → backbone BN eval 유지, running_mean 불변 확인
- 출력층 5클래스, 학습 가능한 파라미터 수 반환
"""
