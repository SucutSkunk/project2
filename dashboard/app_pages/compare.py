import pandas as pd
import streamlit as st

from dashboard.loaders import CLASSES, FINAL_RUN, MAIN_RUNS, SCRATCH_RUN, load_history, load_runs

st.caption("모든 수치는 Val(1,722장) 기준입니다. 시간은 같은 GPU에서 잰 run끼리만 비교합니다.")
runs = load_runs().set_index("run")

# 학습 곡선
with st.container(border=True):
    st.markdown("**학습 곡선**")
    with st.container(horizontal=True, vertical_alignment="bottom"):
        metric = st.segmented_control(
            "지표", ["Val Macro F1", "Val loss", "Train loss"], default="Val Macro F1", required=True, key="curve_metric",
        )
        picked = st.pills("run", list(MAIN_RUNS), selection_mode="multi",
                          default=["Scratch (노트북)", "Transfer Full (데스크탑, 최종)"], key="curve_runs")
    col = {"Val Macro F1": "val_macro_f1", "Val loss": "val_loss", "Train loss": "train_loss"}[metric]
    if not picked:
        st.info("비교할 run을 하나 이상 고르세요.")
    else:
        wide = pd.DataFrame({"epoch": range(1, 31)})
        for name in picked:
            h = load_history(MAIN_RUNS[name])
            wide[name] = h.set_index("epoch")[col].reindex(wide["epoch"]).to_numpy()
        wide["epoch"] = wide["epoch"].astype(str)
        st.echarts_chart(
            {
                "legend": {},
                "tooltip": {"trigger": "axis", "valueFormatter": "%.4f"},
                "dataset": {"source": wide},
                "xAxis": {"type": "category", "name": "epoch"},
                "yAxis": {"type": "value", "scale": True},
                "series": [{"type": "line", "name": n, "encode": {"x": "epoch", "y": n}, "showSymbol": False} for n in picked],
            },
            height=340, key="curve_chart",
            alt=f"epoch별 {metric}. Transfer Full은 4 epoch 안에 수렴하고 Scratch는 20 epoch 이후 정체",
        )
        st.caption("Scratch는 21~23 epoch 이후 Val loss가 오르고 F1이 떨어졌습니다. Full은 Val loss가 1 epoch 최저 이후 오르내렸지만 Val F1이 내려가는 추세는 없었습니다(오답 과신 신호).")

# 대표 run 표
with st.container(border=True):
    st.markdown("**대표 run 비교**")
    tbl = runs.loc[list(MAIN_RUNS.values()), ["device", "trainable", "best_epoch", "conv_epoch", "macro_f1", "accuracy", "sec_per_epoch", "gpu"]]
    tbl.index = list(MAIN_RUNS)
    st.dataframe(
        tbl,
        column_config={
            "device": "기기",
            "trainable": st.column_config.NumberColumn("학습 파라미터", format="localized"),
            "best_epoch": "best epoch",
            "conv_epoch": st.column_config.NumberColumn("수렴 epoch", help="Val F1이 최고값 −0.01 안에 처음 들어간 epoch"),
            "macro_f1": st.column_config.NumberColumn("Val Macro F1", format="%.4f"),
            "accuracy": st.column_config.NumberColumn("Val Acc", format="%.4f"),
            "sec_per_epoch": st.column_config.NumberColumn("epoch당 학습 초", format="%.1f", help="첫 epoch 제외. 같은 GPU끼리만 비교"),
            "gpu": "GPU",
        },
        alt="대표 run 4개의 학습 파라미터, 수렴 epoch, Val Macro F1 비교",
    )
    st.caption("FE와 Partial·Full은 학습 범위와 backbone 학습률(1e-4)이 함께 다릅니다. Scratch(노트북)와 Full(데스크탑)은 기기가 달라 시간은 비교하지 않습니다.")

# 클래스별 F1
with st.container(border=True):
    st.markdown("**클래스별 F1: Scratch vs Transfer Full**")
    per = pd.DataFrame({
        "class": CLASSES,
        "Scratch": [runs.loc[SCRATCH_RUN, f"f1_{c}"] for c in CLASSES],
        "Transfer Full": [runs.loc[FINAL_RUN, f"f1_{c}"] for c in CLASSES],
    })
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis", "valueFormatter": "%.3f"},
            "dataset": {"source": per},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "min": 0.7, "max": 1.0},
            "series": [{"type": "bar", "name": "Scratch"}, {"type": "bar", "name": "Transfer Full"}],
        },
        height=320, alt="다섯 클래스 모두 Transfer Full이 높고 jacket·top에서 차이가 가장 큼",
    )

# seed 반복
with st.container(border=True):
    st.markdown("**seed 반복 (같은 설정, seed 42·43·44)**")
    grp = (runs[runs["group"].isin(["Transfer Full (기준)", "Transfer Partial"])]
           .groupby(["group", "device"])
           .agg(n=("seed", "size"), mean=("macro_f1", "mean"), std=("macro_f1", "std"), lo=("macro_f1", "min"), hi=("macro_f1", "max"))
           .reset_index())
    st.dataframe(
        grp,
        hide_index=True,
        column_config={
            "group": "설정", "device": "기기", "n": "seed 수",
            "mean": st.column_config.NumberColumn("평균", format="%.4f"),
            "std": st.column_config.NumberColumn("표준편차", format="%.4f"),
            "lo": st.column_config.NumberColumn("최소", format="%.4f"),
            "hi": st.column_config.NumberColumn("최대", format="%.4f"),
        },
        alt="Transfer Full과 Partial의 seed 3개 반복 Val Macro F1 평균과 범위",
    )
    st.caption("Full은 두 기기 모두 0.941 안팎이고 기기 간 평균 차이는 0.0001입니다. Partial보다 평균이 약간 높고 seed에 덜 흔들려 Full을 대표로 유지했습니다.")
