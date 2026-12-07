import numpy as np
import pandas as pd
import streamlit as st

from dashboard.loaders import CLASSES, FINAL_RUN, confusion_long, heatmap_spec, load_runs, load_test_metrics, load_val_metrics

test = load_test_metrics()
val = load_val_metrics(FINAL_RUN)
final = load_runs().set_index("run").loc[FINAL_RUN]

st.warning(
    "Test는 최종 모델을 확정한 뒤 1회만 평가했고(2026-12-05), 결과를 보고 재튜닝하지 않았습니다. "
    "모델 비교와 선정은 모두 Val로 했습니다. 이 페이지는 집계 지표만 보여주며 Test 사진은 다루지 않습니다.",
    title="Test 사용 원칙", icon=":material/lock:",
)

left, right = st.columns([2, 3])
with left:
    with st.container(border=True, height="stretch"):
        st.markdown("**최종 모델: Transfer Learning, Full Fine-tuning, seed 42**")
        st.table(
            {
                "backbone": "ResNet18 (ResNet18_Weights.DEFAULT), 출력층 5개, 전체 층 학습",
                "학습 파라미터": f"{final.trainable:,}",
                "최적화": "Adam, fc lr 1e-3 / backbone lr 1e-4, batch 32, 30 epoch",
                "전처리": "비율 유지 Resize(긴 변 224) + 흰색 Padding, ImageNet mean/std",
                "Train 증강": "HorizontalFlip 0.5, ColorJitter 0.1",
                "체크포인트": f"best epoch {final.best_epoch} (Val Macro F1 최고)",
                "환경": final.gpu,
            },
            border="horizontal", alt="최종 모델 설정 요약",
        )
with right:
    with st.container(border=True, height="stretch"):
        st.markdown("**Val vs Test**")
        with st.container(horizontal=True):
            st.metric("Test Macro F1", f"{test['macro_f1']:.4f}", f"{test['macro_f1'] - val['macro_f1']:+.4f}",
                      delta_description="Val 대비", border=True)
            st.metric("Test Accuracy", f"{test['accuracy']:.4f}", f"{test['accuracy'] - val['accuracy']:+.4f}",
                      delta_description="Val 대비", border=True)
            st.metric("Test 장수", f"{test['n']:,}", border=True)
        per = pd.DataFrame({
            "class": CLASSES,
            "Val F1": [val["per_class"][c]["f1"] for c in CLASSES],
            "Test F1": [test["per_class"][c]["f1"] for c in CLASSES],
        })
        st.echarts_chart(
            {
                "legend": {},
                "tooltip": {"trigger": "axis", "valueFormatter": "%.3f"},
                "dataset": {"source": per},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "min": 0.8, "max": 1.0},
                "series": [{"type": "bar", "name": "Val F1"}, {"type": "bar", "name": "Test F1"}],
            },
            height=280, alt="클래스별 F1은 Val과 Test에서 비슷하고 jacket이 Test에서 가장 많이 낮아짐",
        )

with st.container(border=True):
    st.markdown("**Test Confusion Matrix** (행: 정답, 열: 예측)")
    cm = np.array(test["confusion_matrix"])
    st.echarts_chart(heatmap_spec(confusion_long(cm), int(cm.max())), height=380,
                     alt="Test Confusion Matrix, 가장 큰 혼동은 jacket→top 47장과 top→jacket 28장")
    st.caption("오류 패턴은 Val과 같습니다. 가장 큰 혼동은 jacket→top(정답 jacket의 9.4%, Val 6.0%)과 top→jacket(5.6%)입니다. Test 오답의 42%가 확신도 0.95 이상입니다.")

with st.container(border=True):
    st.markdown("**한계** (README 11절 요약)")
    st.markdown(
        """
- **데이터:** ID가 다른 같은 상품으로 보이는 사진이 Val에 3~4장 있었고, 다른 각도의 같은 옷·색상 변형·사람·브랜드 교차는 확인하지 못했습니다. Val·Test 성능은 처음 보는 상품에 대한 성능보다 낙관적일 수 있습니다. 라벨은 판매 카테고리일 가능성이 높아, 겉모습과 어긋나는 사진이 오류인지 기준 차이인지 구분할 수 없습니다.
- **실험 설계:** 조건마다 seed 3개라 표준편차 추정이 거칩니다. 두 기기를 썼으므로 시간은 같은 기기 쌍으로만 비교했습니다. label smoothing 0.05와 STEP 8 추가 분석은 앞선 Val 결과를 본 뒤 정했습니다.
- **분석 도구:** 조건·시점 태그는 하위 에이전트 판단이고 사람 검토는 일부만 했습니다. VLM은 38장 표본이고 가설 도출용입니다. Grad-CAM의 주목 영역은 원인의 증거가 아닙니다.
- **확신도:** 최종 모델은 오답의 상당수가 높은 확신으로 틀리므로, 확신도가 낮은 예측만 사람이 검수하는 방식으로는 오답의 절반 가까이를 놓칩니다.
"""
    )
