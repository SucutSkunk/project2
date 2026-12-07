"""사후 2: 유사 상품을 뺀 Val 민감도 분석 (Val만, 학습·GPU 없음).

STEP 3 `similarity_check`의 val → train 최근접 유사도(outputs/samples/similarity/pairs_val_train.csv, Git 제외)를 읽어,
유사도가 기준값 t 이상인 Val 사진을 뺐을 때 각 run의 Macro F1이 어떻게 바뀌는지 봅니다.
t는 사전 등록(docs/post_submission.md)에서 0.97 / 0.95 / 0.90으로 고정했습니다.
유사도가 높은 사진은 원래 쉬운(전형적인) 사진일 수도 있으므로, 차이는 누수 효과의 상한으로 해석합니다.

실행: python -m scripts.ps_near_dup
산출물: outputs/analysis/ps_near_dup/ (subset_f1.csv, class_counts.csv, err_by_band.csv, summary.txt)
"""
import io
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from scripts.analyze_val import md_table, val_meta
from src.data import CLASS_NAMES

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "analysis" / "ps_near_dup"
PAIRS = ROOT / "outputs" / "samples" / "similarity" / "pairs_val_train.csv"
THRESHOLDS = [0.97, 0.95, 0.90]
R = "outputs/runs/"
RUNS = {
    "final (full s42 desktop)": "20261204-112616_transfer_full_desktop",
    "full s43 desktop": "20261204-162755_transfer_full_s43_desktop",
    "full s44 desktop": "20261204-163312_transfer_full_s44_desktop",
    "full s42 laptop": "20261204-141933_transfer_full_laptop",
    "full s43 laptop": "20261204-162739_transfer_full_s43_laptop",
    "full s44 laptop": "20261204-164320_transfer_full_s44_laptop",
    "scratch s42 desktop": "20261203-225913_scratch_base_desktop",
    "scratch s42 laptop": "20261204-111459_scratch_base_laptop",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = val_meta()
    pairs = pd.read_csv(PAIRS, encoding="utf-8-sig")
    nn = pairs[pairs["a_split"] == "val"].drop_duplicates("a_id").set_index("a_id")
    assert set(nn.index) == set(meta.index), "모든 Val 사진에 최근접 유사도가 있어야 합니다"
    sim = nn["sim"].reindex(meta.index)
    nn_same = (nn["a_label"] == nn["b_label"]).reindex(meta.index)

    rows, band_rows = [], []
    for name, run in RUNS.items():
        p = pd.read_csv(ROOT / R / run / "val_predictions.csv").set_index("image_id").reindex(meta.index)
        assert p["label"].notna().all() and (p["label"] == meta["target_id"]).all()
        full_f1 = f1_score(p["label"], p["pred"], average="macro")
        rows.append({"run": name, "subset": "all", "n": len(p), "macro_f1": full_f1,
                     "acc": accuracy_score(p["label"], p["pred"]), "d_f1": 0.0})
        for t in THRESHOLDS:
            for kind, m in [(f"sim<{t}", sim < t), (f"sim>={t}", sim >= t)]:
                s = p[m]
                f1 = f1_score(s["label"], s["pred"], average="macro", labels=sorted(s["label"].unique()))  # 부분집합에 있는 클래스만
                rows.append({"run": name, "subset": kind, "n": len(s), "macro_f1": f1,
                             "acc": accuracy_score(s["label"], s["pred"]), "d_f1": f1 - full_f1})
        bands = pd.cut(sim, [0, 0.85, 0.90, 0.95, 0.97, 1.0], right=False)
        err = (p["pred"] != p["label"]).groupby(bands, observed=False).agg(["size", "mean"])
        for b, r in err.iterrows():
            band_rows.append({"run": name, "band": str(b), "n": int(r["size"]), "err_rate": r["mean"]})

    res = pd.DataFrame(rows).round(4)
    res.to_csv(OUT / "subset_f1.csv", index=False, encoding="utf-8-sig")
    bands = pd.DataFrame(band_rows).round(4)
    bands.to_csv(OUT / "err_by_band.csv", index=False, encoding="utf-8-sig")

    cnt = {"all": meta["target_id"].value_counts().sort_index()}
    for t in THRESHOLDS:
        cnt[f"sim<{t}"] = meta.loc[sim < t, "target_id"].value_counts().reindex(range(5), fill_value=0)
    cnt = pd.DataFrame(cnt).T.rename(columns=dict(enumerate(CLASS_NAMES)))
    cnt.to_csv(OUT / "class_counts.csv", encoding="utf-8-sig")

    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"Val {len(meta)}장, 최근접 train 유사도 중앙값 {sim.median():.3f}, 최근접 라벨 일치 {nn_same.mean():.3f}")
        print("\n## 기준값별로 뺀 장수와 클래스 구성")
        print(md_table(cnt.reset_index().rename(columns={"index": "subset"})))
        print("\n## run별 Macro F1 (d_f1 = 부분집합 - 전체)")
        wide = res.pivot(index="run", columns="subset", values="macro_f1").reindex(list(RUNS))
        cols = ["all"] + [f"sim<{t}" for t in THRESHOLDS] + [f"sim>={t}" for t in THRESHOLDS]
        print(md_table(wide[cols].reset_index()))
        full6 = [k for k in RUNS if k.startswith("full") or k.startswith("final")]
        d = res[res["run"].isin(full6)].pivot(index="run", columns="subset", values="d_f1")
        print("\n## Full 6 run의 d_f1 평균 ± 표준편차")
        for t in THRESHOLDS:
            c = f"sim<{t}"
            print(f"- {c}: {d[c].mean():+.4f} ± {d[c].std(ddof=1):.4f} (범위 {d[c].min():+.4f} ~ {d[c].max():+.4f})")
        print("\n## 유사도 구간별 오류율 (최종 모델)")
        print(md_table(bands[bands["run"] == "final (full s42 desktop)"].drop(columns="run")))
        fin = res[(res["run"] == "final (full s42 desktop)") & (res["subset"] == "sim<0.95")].iloc[0]
        verdict = "0.005 넘게 낮지 않음 → 부풀었을 가능성 작음" if fin["d_f1"] >= -0.005 else "0.005 넘게 낮음 → 한계 문구 강화"
        print(f"\n## 사전 등록 판단: 최종 모델 sim<0.95 Macro F1 {fin['macro_f1']:.4f} (d {fin['d_f1']:+.4f}, n {int(fin['n'])}) → {verdict}")
    text = buf.getvalue()
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
