"""패션 상품 의류 유형 분류 프로젝트 대시보드 (제출 시점 결과).

실행 (저장소 루트에서): streamlit run dashboard/streamlit_app.py
- 수치는 모두 저장소에 커밋된 실행 결과 파일에서 읽습니다.
- 모델 비교·오류 분석은 Val만 씁니다. Test는 STEP 9에서 1회 평가한 집계 지표만 보여줍니다.
- 데이터셋 사진은 fashion_dataset/이 있을 때만 로컬에서 읽어 보여주고, 저장소에는 올리지 않습니다.
"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="의류 유형 분류 대시보드", page_icon=":material/checkroom:", layout="wide")

PAGES = Path(__file__).resolve().parent / "app_pages"
page = st.navigation(
    [
        st.Page(PAGES / "overview.py", title="개요", icon=":material/home:", default=True,
                help="목적, 데이터 규모, 진행 과정과 핵심 결과를 한눈에 봅니다."),
        st.Page(PAGES / "compare.py", title="Scratch vs Transfer", icon=":material/compare_arrows:",
                help="대표 run의 학습 곡선, 클래스별 F1, 학습 효율과 seed 반복 결과를 비교합니다 (Val)."),
        st.Page(PAGES / "errors.py", title="오류 분석", icon=":material/troubleshoot:",
                help="Val Confusion Matrix, 혼동 쌍, 오분류 사례를 run별로 살펴봅니다."),
        st.Page(PAGES / "experiments.py", title="개선 실험", icon=":material/science:",
                help="STEP 8 개선 실험 여섯 가지의 seed별 결과와 채택 여부를 봅니다 (Val)."),
        st.Page(PAGES / "final.py", title="최종 모델과 Test", icon=":material/verified:",
                help="최종 모델 설정, Test 1회 평가 결과, 한계를 정리합니다."),
    ],
    position="top",
)
st.title(page.title, icon=page.icon, anchor=False)
page.run()
st.divider()
st.caption("제출 시점(태그 submission-2026-12-07) 결과만 다룹니다. 수치 출처: outputs/runs/, outputs/analysis/, outputs/final_test/, README.md")
