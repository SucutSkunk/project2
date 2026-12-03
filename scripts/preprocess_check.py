"""STEP 3 전처리 검증 (train/val만).

실행: python -m scripts.preprocess_check

확인 항목
1. 출력 크기 3×224×224, Padding 영역이 증강 후에도 흰색(255)인지 (무작위 200장)
2. 이미지가 잘리지 않았는지: Padding을 뺀 내용 영역 = 원본 전체를 축소한 크기인지
3. 그리드: 원본 | Val 전처리 | Train 증강 4회. 밑단·목선이 남는지, 증강 강도가 적당한지 육안 확인
   대상: 클래스별 무작위 1장(seed 42) + 가장 세로로 긴 2장 + 가로로 긴 1장 + 정사각형 1장

산출물: outputs/samples/preprocess/summary.txt, grid_preprocess.jpg (Git 제외)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src.data import CLASS_NAMES, DATA_ROOT, load_metadata
from src.dataset import FashionDataset
from src.transforms import SIZE, build_transform, denormalize

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "samples" / "preprocess"
SEED = 42
N_CHECK = 200
N_AUG = 4

_log: list[str] = []


def log(*args):
    line = " ".join(str(a) for a in args)
    print(line)
    _log.append(line)


def content_box(w: int, h: int):
    s = SIZE / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    left, top = (SIZE - nw) // 2, (SIZE - nh) // 2
    return left, top, nw, nh


def pad_mask(w: int, h: int) -> np.ndarray:
    left, top, nw, nh = content_box(w, h)
    m = np.ones((SIZE, SIZE), dtype=bool)
    m[top:top + nh, left:left + nw] = False
    return m


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    df = load_metadata()
    t_val, t_train = build_transform(train=False), build_transform(train=True)
    log("[0] Val transform:", t_val)
    log("    Train transform:", t_train)

    # 1·2. 무작위 표본 수치 점검
    sample = df.sample(N_CHECK, random_state=SEED).reset_index(drop=True)
    ds_val = FashionDataset(sample, t_val)
    ds_tr = FashionDataset(sample, t_train)
    shapes, pad_min_val, pad_min_tr, cropped = set(), 255.0, 255.0, 0
    for i in range(N_CHECK):
        w, h = int(sample.at[i, "width"]), int(sample.at[i, "height"])
        left, top, nw, nh = content_box(w, h)
        if max(nw, nh) != SIZE or nw > SIZE or nh > SIZE:
            cropped += 1
        m = pad_mask(w, h)
        for ds, name in ((ds_val, "val"), (ds_tr, "train")):
            x, _ = ds[i]
            shapes.add(tuple(x.shape))
            if m.any():
                px = denormalize(x).numpy()[:, m] * 255
                if name == "val":
                    pad_min_val = min(pad_min_val, float(px.min()))
                else:
                    pad_min_tr = min(pad_min_tr, float(px.min()))
    log(f"\n[1] 무작위 {N_CHECK}장 (seed {SEED})")
    log("    출력 크기:", shapes)
    log(f"    Padding 영역 최소 픽셀값: val {pad_min_val:.1f}, train 증강 {pad_min_tr:.1f} (255에 가까우면 흰색 유지)")
    log(f"    내용 영역이 원본 전체 축소가 아닌 이미지(잘림 가능): {cropped}")

    # 3. 그리드
    rng = np.random.default_rng(SEED)
    rows = []
    for c, name in enumerate(CLASS_NAMES):
        sub = df[df["target_id"] == c]
        rows.append((f"{name} random", sub.iloc[rng.integers(len(sub))]))
    aspect = df["width"] / df["height"]
    for k, idx in enumerate(aspect.nsmallest(2).index):
        rows.append((f"tallest {k + 1}", df.loc[idx]))
    rows.append(("widest", df.loc[aspect.idxmax()]))
    sq = df[df["width"] == df["height"]]
    if len(sq):
        rows.append(("square", sq.iloc[0]))

    ncol = 2 + N_AUG
    fig, axes = plt.subplots(len(rows), ncol, figsize=(ncol * 1.9, len(rows) * 2.1))
    log("\n[2] 그리드 대상")
    for r, (label, row) in enumerate(rows):
        with Image.open(DATA_ROOT / row["image_path"]) as im:
            orig = im.convert("RGB")
        panels = [np.asarray(orig), denormalize(t_val(orig)).permute(1, 2, 0).numpy()]
        panels += [denormalize(t_train(orig)).permute(1, 2, 0).numpy() for _ in range(N_AUG)]
        titles = [f"{label}\n{row['width']}x{row['height']}", "val"] + [f"train aug {k + 1}" for k in range(N_AUG)]
        for c, (p, t) in enumerate(zip(panels, titles)):
            ax = axes[r, c]
            ax.imshow(p)
            ax.set_title(t, fontsize=7)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():  # 패널 경계를 보이게 해 흰 Padding 범위를 구분
                s.set_edgecolor("#999999")
        log(f"    {label}: {row['image_id']} ({CLASS_NAMES[int(row['target_id'])]}, {row['split']}, {row['width']}x{row['height']})")
    fig.tight_layout()
    out = OUT_DIR / "grid_preprocess.jpg"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    log(f"\n[3] 그리드 → {out.relative_to(ROOT)}")
    (OUT_DIR / "summary.txt").write_text("\n".join(_log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
