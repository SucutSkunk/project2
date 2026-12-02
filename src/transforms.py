"""STEP 3: 전처리와 증강.

- 공통: 비율 유지 Resize + Padding → 224×224, ResNet18_Weights.DEFAULT의 mean/std만 사용 (CenterCrop 금지)
- Train 전용 증강: HorizontalFlip, 약한 ColorJitter
- Val/Test: 고정 전처리
"""
