import pandas as pd
import streamlit as st

from dashboard.loaders import FIGURES, FINAL_RUN, SCRATCH_RUN, load_runs, load_test_metrics

runs = load_runs().set_index("run")
test = load_test_metrics()
final, scratch = runs.loc[FINAL_RUN], runs.loc[SCRATCH_RUN]

st.markdown(
    "패션 상품 이미지 한 장으로 의류 유형 5종(dress, jacket, pants, skirt, top)을 분류합니다. "
    "같은 ResNet18로 **Scratch 학습**과 **Transfer Learning**을 비교하고, 오분류 분석과 VLM 보조 분석, "
    "개선 실험을 거쳐 최종 모델을 Validation으로 정한 뒤 Test로 1회 평가했습니다."
)

with st.container(horizontal=True):
    st.metric("최종 모델 Val Macro F1", f"{final.macro_f1:.4f}", border=True,
              help="Transfer Full, seed 42, 데스크탑. best epoch 선택에 Val을 썼으므로 약간 낙관적일 수 있습니다.")
    st.metric("Test Macro F1 (1회 평가)", f"{test['macro_f1']:.4f}", border=True,
              help="STEP 9에서 최종 모델을 확정한 뒤 1회만 평가했습니다. 이후 재튜닝하지 않았습니다.")
    st.metric("Scratch Val Macro F1", f"{scratch.macro_f1:.4f}", border=True,
              help="Scratch 대표 run (노트북, seed 42).")
    st.metric("수렴 epoch (Full / Scratch)", f"{final.conv_epoch} / {scratch.conv_epoch}", border=True,
              help="Val Macro F1이 최고값 −0.01 안에 처음 들어간 epoch. 학습 파라미터 수는 둘 다 11,179,077개입니다.")

left, right = st.columns([3, 2])
with left:
    with st.container(border=True):
        st.markdown("**진행 과정**")
        st.mermaid_chart(
            """flowchart LR
    A[문제 정의<br/>Macro F1 확정] --> B[EDA·품질 점검<br/>train/val만]
    B --> C[전처리<br/>비율 유지 + 흰색 Padding]
    C --> D[Scratch 학습]
    C --> E[Transfer FE / Partial / Full]
    D --> F[비교·오류 분석<br/>Val]
    E --> F
    F --> G[VLM 보조 분석<br/>가설 도출용]
    G --> H[개선 실험 6가지]
    H --> I[최종 모델 선정<br/>Val]
    I --> J[Test 1회 평가]""",
            alt="문제 정의부터 Test 1회 평가까지 10단계 진행 과정",
        )
with right:
    with st.container(border=True):
        st.markdown("**데이터 규모** (제공 분할 그대로)")
        counts = pd.DataFrame(
            {"Train": [1736, 1615, 1670, 1834, 1668], "Val": [346, 331, 340, 362, 343], "Test": [533, 502, 503, 558, 501]},
            index=pd.Index(["dress", "jacket", "pants", "skirt", "top"], name="클래스"),
        )
        counts.loc["합계"] = counts.sum()
        st.table(counts, alt="클래스별 Train·Val·Test 이미지 수, 합계 8,523·1,722·2,597장")
        st.caption("Test 수는 class_counts.csv에 있는 개수를 인용한 것입니다. 상품 단위로 분할되어 있고, 분할 간 product_id 겹침은 0건입니다.")

with st.container(border=True):
    st.markdown("**핵심 결론**")
    st.markdown(
        f"""
- **Transfer Full이 Scratch보다 낫습니다.** Val Macro F1 {final.macro_f1:.4f} vs {scratch.macro_f1:.4f}, 다섯 클래스 모두 높고 jacket·top 차이가 큽니다. 기기와 backbone 학습률이 달라 차이 전부를 사전학습 가중치 효과로 단정하지는 않습니다.
- **남은 오류의 중심은 jacket↔top 경계와 잘린·근접 사진**입니다. 같은 상품의 다른 사진은 맞힌 오답이 많아, 상품 종류보다 사진 단위 조건에서 오류가 생긴다고 봤습니다.
- **개선 실험 6가지는 모두 미채택**했습니다. label smoothing은 F1을 올렸지만 미리 정한 보정(ECE) 조건을 만족하지 못했습니다.
- **Test Macro F1 {test['macro_f1']:.4f}**로 Val보다 {final.macro_f1 - test['macro_f1']:.3f} 낮고, 가장 큰 혼동은 Val과 같은 jacket→top입니다.
"""
    )

with st.container(border=True):
    st.markdown("**EDA: 클래스별 이미지 크기·종횡비** (train/val)")
    st.image(str(FIGURES / "eda_size_by_class.png"),
             alt="클래스별 이미지 크기와 종횡비 분포, pants·dress는 세로로 길고 top·jacket은 상대적으로 넓음")
    st.caption("종횡비 중앙값: pants 0.41, dress 0.44, skirt 0.63, jacket 0.69, top 0.71. 이 차이가 지름길 단서가 될 수 있다는 가설(H1)을 STEP 6에서 확인했습니다.")
