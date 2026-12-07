import pandas as pd
import streamlit as st

from dashboard.loaders import (
    CLASSES, FINAL_RUN, SCRATCH_RUN, confusion_from_predictions, confusion_long, heatmap_spec,
    load_val_metrics, load_val_predictions, val_image_paths,
)

st.caption("Val만 씁니다. 오분류 사례만으로 라벨 오류를 확정하지 않습니다.")
RUN_CHOICES = {"Transfer Full (최종)": FINAL_RUN, "Scratch": SCRATCH_RUN}
name = st.segmented_control("run", list(RUN_CHOICES), default="Transfer Full (최종)", required=True, key="err_run")
run = RUN_CHOICES[name]
pred = load_val_predictions(run)
met = load_val_metrics(run)
cm = confusion_from_predictions(pred)

left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.markdown(f"**Confusion Matrix** ({name}, 행: 정답, 열: 예측)")
        st.echarts_chart(heatmap_spec(confusion_long(cm), int(cm.max())), height=380, key="cm_chart",
                         alt=f"{name} Val Confusion Matrix, 대각선 외에는 jacket과 top 사이 혼동이 가장 많음")
with right:
    with st.container(border=True):
        st.markdown("**클래스별 성능**")
        per = pd.DataFrame(met["per_class"]).T.reset_index(names="class")
        st.dataframe(
            per, hide_index=True,
            column_config={
                "class": "클래스",
                "precision": st.column_config.NumberColumn("Precision", format="%.3f"),
                "recall": st.column_config.NumberColumn("Recall", format="%.3f"),
                "f1": st.column_config.ProgressColumn("F1", min_value=0.7, max_value=1.0, format="%.3f"),
                "support": st.column_config.NumberColumn("장수", format="%d"),
            },
            alt=f"{name} 클래스별 Precision, Recall, F1",
        )
        st.metric("Macro F1 / Accuracy", f"{met['macro_f1']:.4f} / {met['accuracy']:.4f}")
        pairs = pd.DataFrame([(CLASSES[t], CLASSES[p], int(cm[t, p])) for t in range(5) for p in range(5) if t != p],
                             columns=["정답", "예측", "장수"]).sort_values("장수", ascending=False).head(6)
        st.markdown("**혼동 쌍 상위 6개**")
        st.dataframe(pairs, hide_index=True, alt="가장 많이 틀린 정답→예측 쌍 6개")

with st.container(border=True):
    st.markdown("**오분류 사례 살펴보기**")
    wrong = pred[pred["label"] != pred["pred"]].copy()
    wrong["pair"] = wrong["label"].map(dict(enumerate(CLASSES))) + " → " + wrong["pred"].map(dict(enumerate(CLASSES)))
    order = wrong["pair"].value_counts()
    with st.container(horizontal=True, vertical_alignment="bottom"):
        pair = st.selectbox("정답 → 예측", list(order.index), format_func=lambda p: f"{p} ({order[p]}장)", key="err_pair")
        sort = st.segmented_control("정렬", ["확신 높은 순", "확신 낮은 순"], default="확신 높은 순", required=True, key="err_sort")
    sub = wrong[wrong["pair"] == pair].sort_values("top1_prob", ascending=(sort == "확신 낮은 순"))
    st.caption(f"{len(sub)}장. 확신도 0.95 이상인 오답: {(sub['top1_prob'] >= 0.95).sum()}장")
    paths = val_image_paths()
    if paths is None:
        st.info("fashion_dataset/이 없어 사진은 표시하지 않습니다. 사진은 저장소에 올리지 않으며, 데이터셋을 저장소 루트에 두면 로컬에서 볼 수 있습니다.",
                icon=":material/image_not_supported:")
    else:
        show = sub.head(10)
        cols = st.columns(5)
        for k, r in enumerate(show.itertuples()):
            with cols[k % 5]:
                st.image(paths[r.image_id], width="stretch",
                         caption=f"확신 {r.top1_prob:.2f}",
                         alt=f"Val 오답 사례: 정답 {CLASSES[r.label]}, 예측 {CLASSES[r.pred]}")
        st.caption("Val 사진만 보여주며 상위 10장까지입니다. 잘린·근접 사진과 겉모습이 경계에 있는 옷이 많습니다.")
    st.dataframe(
        sub[["image_id", "top1_prob", "margin"]].assign(top2=sub["top2_class"].map(dict(enumerate(CLASSES)))),
        hide_index=True,
        column_config={
            "top1_prob": st.column_config.NumberColumn("확신도", format="%.3f"),
            "margin": st.column_config.NumberColumn("1·2순위 차이", format="%.3f"),
            "top2": "2순위 클래스",
        },
        alt=f"{pair} 오답 목록과 확신도",
    )
