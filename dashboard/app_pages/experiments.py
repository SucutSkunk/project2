import pandas as pd
import streamlit as st

from dashboard.loaders import load_runs

st.caption("모든 수치는 Val 기준입니다. 실험마다 학습 조건 하나(회전+Grayscale만 둘)를 바꿔 같은 기기의 기준 run과 비교했고, 3 seed 실험의 교체 조건은 결과를 보기 전에 정했습니다.")

with st.container(border=True):
    st.markdown("**실험 정리** (README 8.4절)")
    summary = pd.DataFrame(
        [
            ["강제 Resize", "종횡비 지름길(H1)", "노트북 3 seed 쌍", "0.9405 vs 0.9413", "미채택: 같은 성능, 과신 약간 큼"],
            ["약한 Crop", "잘린·근접 사진", "두 기기 각 1쌍", "−0.004 ~ −0.005", "미채택: 잘린 사진 오류 그대로, jacket→top 증가"],
            ["weight decay 1e-4", "Full의 과신", "데스크탑 3 seed 쌍", "0.9393 vs 0.9414", "미채택: 교체 조건 ②③ 불만족"],
            ["label smoothing 0.1", "Full의 과신", "데스크탑 3 seed 쌍", "0.9464 vs 0.9414", "미채택: 과소 확신, ECE 악화"],
            ["label smoothing 0.05", "0.1의 과소 확신", "데스크탑 3 seed 쌍", "0.9462 vs 0.9414", "미채택: ECE 조건 (seed 42)"],
            ["회전 + Grayscale", "변형 강건성", "노트북 3 seed 쌍", "0.9356 vs 0.9412", "미채택: 깨끗한 Val 기준 미달"],
        ],
        columns=["실험", "겨냥한 관찰", "비교", "Val Macro F1", "결정"],
    )
    st.table(summary.set_index("실험"), alt="개선 실험 6가지의 비교 방식, Val Macro F1, 채택 여부. 모두 미채택")
    st.caption("label smoothing은 F1·Val loss·과신 오답을 분명히 개선했습니다. 보정(ECE)까지 기준으로 삼지 않았다면 채택했을 설정입니다.")

runs = load_runs()
with st.container(border=True):
    st.markdown("**seed별 Val Macro F1** (같은 기기의 기준과 나란히)")
    device = st.segmented_control("기기", ["데스크탑", "노트북"], default="데스크탑", required=True, key="exp_device")
    sub = runs[(runs["device"] == device) & runs["group"].str.startswith(("Transfer Full", "Full +"))]
    order = ["Transfer Full (기준)"] + sorted(g for g in sub["group"].unique() if g != "Transfer Full (기준)")
    pts = sub[["group", "macro_f1", "seed"]].copy()
    pts["seed"] = pts["seed"].astype(str)
    st.echarts_chart(
        {
            "tooltip": {"trigger": "item", "formatter": "{@group}<br/>seed {@seed}: {@macro_f1}"},
            "grid": {"left": 190, "right": 30},
            "dataset": {"source": pts},
            "xAxis": {"type": "value", "scale": True, "name": "Val Macro F1"},
            "yAxis": {"type": "category", "data": order[::-1]},
            "series": [{"type": "scatter", "encode": {"x": "macro_f1", "y": "group"}, "symbolSize": 12}],
        },
        height=60 + 50 * len(order), key=f"exp_scatter_{device}",
        alt=f"{device}에서 돌린 설정별 seed당 Val Macro F1. 대부분 기준과 0.94 근처에서 겹침",
    )
    agg = (sub.groupby("group").agg(n=("seed", "size"), mean=("macro_f1", "mean"), std=("macro_f1", "std"))
           .reindex(order).reset_index())
    st.dataframe(
        agg, hide_index=True,
        column_config={
            "group": "설정", "n": "seed 수",
            "mean": st.column_config.NumberColumn("평균", format="%.4f"),
            "std": st.column_config.NumberColumn("표준편차", format="%.4f"),
        },
        alt=f"{device} 설정별 Val Macro F1 평균과 표준편차",
    )
    st.caption("seed가 1개인 설정은 표준편차가 비어 있습니다. 성능은 0.94 근처에서 거의 움직이지 않았고, 남은 오류는 정보가 없는 근접·잘린 사진과 경계에 있는 jacket↔top·top↔dress 의류가 중심입니다.")
