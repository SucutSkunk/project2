"""STEP 4·5: ResNet18 생성.

- scratch: resnet18(weights=None), 전체 학습
- transfer: ResNet18_Weights.DEFAULT, FE / Partial FT / Full FT 중 선택 (STEP 5에서 구현)
  - FE: 파라미터 고정 → fc 교체 → backbone BN eval 유지, running_mean 불변 확인
- 출력층 5클래스, 학습 가능한 파라미터 수 반환
"""
from torch import nn
from torchvision.models import resnet18

NUM_CLASSES = 5


def build_model(mode: str = "scratch", num_classes: int = NUM_CLASSES) -> nn.Module:
    if mode == "scratch":
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    raise NotImplementedError(f"mode={mode!r}는 아직 없습니다 (transfer는 STEP 5에서 추가).")


def count_params(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
