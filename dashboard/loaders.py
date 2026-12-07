"""대시보드용 데이터 로딩 (제출 시점 결과만, Val + 이미 기록된 Test 지표).

- run 결과: outputs/runs/<run_id>/{config,env,metrics}.json, history.csv, val_predictions.csv
- Test: outputs/final_test/metrics.json (STEP 9에서 1회 평가한 집계 지표만. Test 이미지·예측 사례는 읽지 않음)
- 사진: fashion_dataset/이 있으면 Val 이미지 경로만 씀 (src.data.load_metadata 기본값 = train/val)
- 제출 이후 사후 실험 run(이름에 `_ps_`)은 제외합니다.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "outputs" / "runs"
FINAL_TEST = ROOT / "outputs" / "final_test" / "metrics.json"
FIGURES = ROOT / "outputs" / "figures"
DATA_ROOT = ROOT / "fashion_dataset"
CLASSES = ["dress", "jacket", "pants", "skirt", "top"]

FINAL_RUN = "20261204-112616_transfer_full_desktop"
SCRATCH_RUN = "20261204-111459_scratch_base_laptop"
MAIN_RUNS = {  # README 5절의 대표 run
    "Scratch (노트북)": SCRATCH_RUN,
    "Transfer FE (데스크탑)": "20261204-111545_transfer_fe_desktop",
    "Transfer Partial (데스크탑)": "20261204-112107_transfer_partial_desktop",
    "Transfer Full (데스크탑, 최종)": FINAL_RUN,
}
GROUP_LABELS = {
    "scratch_base": "Scratch",
    "scratch_wd": "Scratch + weight decay 1e-4",
    "transfer_fe": "Transfer FE",
    "transfer_partial": "Transfer Partial",
    "transfer_full": "Transfer Full (기준)",
    "transfer_full_square": "Full + 강제 Resize",
    "transfer_full_crop": "Full + 약한 Crop",
    "transfer_full_wd": "Full + weight decay 1e-4",
    "transfer_full_ls": "Full + label smoothing 0.1",
    "transfer_full_ls005": "Full + label smoothing 0.05",
    "transfer_full_rotgray": "Full + 회전·Grayscale",
}
DEVICE_LABELS = {"desktop": "데스크탑", "laptop": "노트북"}


def _read_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _group_of(name: str) -> str:
    parts = name.split("_")
    if parts[-1].startswith("s") and parts[-1][1:].isdigit():
        parts = parts[:-1]
    return "_".join(parts)


def convergence_epoch(hist: pd.DataFrame) -> int:
    """Val Macro F1이 최고값 −0.01 안에 처음 들어간 epoch (README 5.3절 정의)."""
    best = hist["val_macro_f1"].max()
    return int(hist.loc[hist["val_macro_f1"] >= best - 0.01, "epoch"].iloc[0])


@st.cache_data(show_spinner="run 결과를 읽는 중")
def load_runs() -> pd.DataFrame:
    rows = []
    for d in sorted(RUNS.iterdir()):
        if "_ps_" in d.name or not (d / "metrics.json").exists() or not (d / "config.json").exists():
            continue
        cfg, env, met = _read_json(d / "config.json"), _read_json(d / "env.json"), _read_json(d / "metrics.json")
        hist = pd.read_csv(d / "history.csv")
        group = _group_of(cfg["name"])
        rows.append({
            "run": d.name,
            "group": GROUP_LABELS.get(group, group),
            "device": DEVICE_LABELS.get(env.get("device"), env.get("device")),
            "gpu": env.get("gpu"),
            "seed": cfg.get("seed"),
            "best_epoch": met["best_epoch"],
            "conv_epoch": convergence_epoch(hist),
            "macro_f1": met["val"]["macro_f1"],
            "accuracy": met["val"]["accuracy"],
            "trainable": met["trainable_params"],
            "sec_per_epoch": met["time"]["train_sec_per_epoch_mean_excl_first"],
            "total_min": met["time"]["total_sec"] / 60,
            **{f"f1_{c}": met["val"]["per_class"][c]["f1"] for c in CLASSES},
        })
    return pd.DataFrame(rows)


@st.cache_data
def load_history(run: str) -> pd.DataFrame:
    return pd.read_csv(RUNS / run / "history.csv")


@st.cache_data
def load_val_predictions(run: str) -> pd.DataFrame:
    return pd.read_csv(RUNS / run / "val_predictions.csv")


@st.cache_data
def load_val_metrics(run: str) -> dict:
    return _read_json(RUNS / run / "metrics.json")["val"]


@st.cache_data
def load_test_metrics() -> dict:
    return _read_json(FINAL_TEST)


@st.cache_data
def val_image_paths() -> pd.Series | None:
    """Val 이미지 경로 (image_id → 절대 경로). 데이터셋이 없으면 None."""
    if not (DATA_ROOT / "metadata.csv").exists():
        return None
    from src.data import load_metadata  # train/val만 반환

    meta = load_metadata(DATA_ROOT)
    val = meta[meta["split"] == "val"]
    assert (val["split"] != "test").all()
    return val.set_index("image_id")["image_path"].map(lambda p: str(DATA_ROOT / p))


def confusion_long(cm: np.ndarray) -> pd.DataFrame:
    """ECharts heatmap용 긴 형식: 예측(x), 정답(y), 장수, 정답 행 기준 비율."""
    rows = []
    for i, t in enumerate(CLASSES):
        total = cm[i].sum()
        for j, p in enumerate(CLASSES):
            rows.append({"pred": p, "true": t, "n": int(cm[i, j]), "row_share": cm[i, j] / total})
    return pd.DataFrame(rows)


def confusion_from_predictions(pred: pd.DataFrame) -> np.ndarray:
    cm = np.zeros((5, 5), dtype=int)
    for t, p in zip(pred["label"], pred["pred"]):
        cm[t, p] += 1
    return cm


def heatmap_spec(long: pd.DataFrame, max_n: int) -> dict:
    return {
        "tooltip": {"position": "top"},
        "grid": {"left": 70, "right": 20, "top": 20, "bottom": 70},
        "dataset": {"source": long[["pred", "true", "n"]]},
        "xAxis": {"type": "category", "data": CLASSES, "name": "예측", "nameLocation": "middle", "nameGap": 30},
        "yAxis": {"type": "category", "data": CLASSES[::-1], "name": "정답", "nameLocation": "middle", "nameGap": 55},
        "visualMap": {"min": 0, "max": max_n, "dimension": 2, "show": False,
                      "inRange": {"color": ["#eef3fc", "#6f95e0"]}},
        "series": [{
            "type": "heatmap",
            "encode": {"x": "pred", "y": "true", "value": "n", "tooltip": ["true", "pred", "n"]},
            "label": {"show": True},
        }],
    }
