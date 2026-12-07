"""사후 1: Train jacket·top 시점(앞/뒷모습) 분포 (Train만, GPU 없음). 방법은 `scripts/view_check.py`(Val)와 같습니다.

실행:
  python -m scripts.ps_train_view sheets    # 시트·템플릿 (번호만, 정답·클래스 없음)
  python -m scripts.ps_train_view analyze   # tags_part_{A,B,C}.csv → 클래스별 시점 비율과 Val 비교

표본: Train jacket·top 각 300장 (이미지 단위, seed 20261207) → 두 클래스를 섞어 번호를 붙임
  no 0~19 공통(3명 모두 태깅, 일치율·다수결), no 20~599 A/B/C 3등분
태그 기준: outputs/analysis/step8_view/tagging_guide.md (변경 없음)
산출물: outputs/analysis/ps_train_view/ (view_key.csv, view_template.csv, view_tags.csv, view_share.csv, summary.txt)
  시트(사진 포함, Git 제외): outputs/samples/tagging/ps_train_view/{common,A,B,C}_XX.jpg
태그는 분석에만 씁니다. 모델 입력이나 라벨로 쓰지 않습니다.
"""
import argparse
import io
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analyze_val import md_table, save_sheet
from src.data import CLASS_NAMES, load_metadata

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "analysis" / "ps_train_view"
SHEETS = ROOT / "outputs" / "samples" / "tagging" / "ps_train_view"
VAL_TAGS = ROOT / "outputs" / "analysis" / "step8_view" / "view_tags.csv"
SEED, N_PER_CLASS, N_COMMON = 20261207, 300, 20
PARTS = ["A", "B", "C"]
VIEWS = ["front", "back", "side", "detail"]
JACKET, TOP = CLASS_NAMES.index("jacket"), CLASS_NAMES.index("top")


def train_meta() -> pd.DataFrame:
    df = load_metadata()  # train/val만
    assert (df["split"] != "test").all()
    return df[df["split"] == "train"].set_index("image_id")


def build_key() -> pd.DataFrame:
    meta = train_meta()
    rng = np.random.default_rng(SEED)
    ids = []
    for c in (JACKET, TOP):
        pool = np.sort(meta.index[meta["target_id"] == c].to_numpy())
        ids.extend(rng.choice(pool, size=N_PER_CLASS, replace=False))
    ids = np.array(ids)
    rng.shuffle(ids)
    key = pd.DataFrame({"no": np.arange(len(ids)), "image_id": ids})
    rest = len(ids) - N_COMMON
    bounds = [N_COMMON + rest * i // 3 for i in range(4)]
    key["part"] = "common"
    for p, lo, hi in zip(PARTS, bounds[:-1], bounds[1:]):
        key.loc[(key["no"] >= lo) & (key["no"] < hi), "part"] = p
    return key


def cmd_sheets(args):
    OUT.mkdir(parents=True, exist_ok=True)
    SHEETS.mkdir(parents=True, exist_ok=True)
    key = build_key()
    key[["no", "image_id"]].to_csv(OUT / "view_key.csv", index=False, encoding="utf-8-sig")
    key[["no", "part"]].assign(view="", unsure="", note="").to_csv(OUT / "view_template.csv", index=False, encoding="utf-8-sig")
    paths = train_meta()["image_path"]
    n = 0
    for part in ["common"] + PARTS:
        sub = key[key["part"] == part]
        for k in range(0, len(sub), 20):
            save_sheet(sub.iloc[k:k + 20], paths, SHEETS / f"{part}_{k // 20 + 1:02d}.jpg")
            n += 1
    print(key["part"].value_counts().reindex(["common"] + PARTS).to_dict(), f"시트 {n}장 → {SHEETS}")


def load_parts():
    key = build_key().set_index("no")
    frames = {}
    for p in PARTS:
        t = pd.read_csv(OUT / f"tags_part_{p}.csv", encoding="utf-8-sig").fillna({"unsure": 0, "note": ""})
        t["view"] = t["view"].astype(str).str.strip().str.lower()
        bad = t.loc[~t["view"].isin(VIEWS), "no"].tolist()
        assert not bad, f"{p}: 허용되지 않은 view 값 no={bad}"
        want = set(key.index[key["part"].isin(["common", p])])
        assert set(t["no"]) == want, f"{p}: 담당 번호 불일치 (빠짐 {sorted(want - set(t['no']))[:10]}, 추가 {sorted(set(t['no']) - want)[:10]})"
        frames[p] = t.set_index("no")
    common = pd.DataFrame({p: frames[p].loc[key.index[key["part"] == "common"], "view"] for p in PARTS})
    common["majority"] = common.apply(lambda r: r.value_counts().index[0] if r.value_counts().iloc[0] >= 2 else "split", axis=1)
    rows = []
    for no, r in key.iterrows():
        if r["part"] == "common":
            v = common.loc[no, "majority"]
            uns = int(v == "split" or any(int(frames[p].loc[no, "unsure"] or 0) for p in PARTS))
            if v == "split":
                v = common.loc[no, "A"]
        else:
            f = frames[r["part"]].loc[no]
            v, uns = f["view"], int(f["unsure"] or 0)
        rows.append({"no": no, "image_id": r["image_id"], "part": r["part"], "view": v, "unsure": uns})
    return pd.DataFrame(rows), common


def share_table(df: pd.DataFrame, split: str) -> pd.DataFrame:
    rows = []
    for cls, g in df.groupby("cls"):
        n = len(g)
        for v in VIEWS:
            k = int((g["view"] == v).sum())
            p = k / n
            se = np.sqrt(p * (1 - p) / n)
            rows.append({"split": split, "cls": cls, "view": v, "n_cls": n, "k": k, "share": p,
                         "ci95_lo": max(p - 1.96 * se, 0), "ci95_hi": min(p + 1.96 * se, 1),
                         "n_unsure": int(g.loc[g["view"] == v, "unsure"].sum())})
    return pd.DataFrame(rows)


def cmd_analyze(args):
    tags, common = load_parts()
    meta = train_meta()
    tags["cls"] = meta["target_id"].reindex(tags["image_id"]).map(dict(enumerate(CLASS_NAMES))).to_numpy()
    assert tags["cls"].isin(["jacket", "top"]).all()
    val = pd.read_csv(VAL_TAGS, encoding="utf-8-sig")
    from scripts.analyze_val import val_meta
    val["cls"] = val_meta()["target_id"].reindex(val["image_id"]).map(dict(enumerate(CLASS_NAMES))).to_numpy()

    tr, va = share_table(tags, "train"), share_table(val, "val")
    tr_s = share_table(tags[tags["unsure"] == 0], "train_sure")
    va_s = share_table(val[val["unsure"] == 0], "val_sure")
    allt = pd.concat([tr, va, tr_s, va_s]).round(4)
    allt.to_csv(OUT / "view_share.csv", index=False, encoding="utf-8-sig")
    tags.to_csv(OUT / "view_tags.csv", index=False, encoding="utf-8-sig")

    buf = io.StringIO()
    with redirect_stdout(buf):
        all3 = (common[PARTS].nunique(axis=1) == 1).mean()
        pair = {f"{a}-{b}": (common[a] == common[b]).mean() for i, a in enumerate(PARTS) for b in PARTS[i + 1:]}
        print(f"## 공통 {len(common)}장 일치율\n3명 모두 일치 {all3:.2f}, " + ", ".join(f"{k} {v:.2f}" for k, v in pair.items())
              + f", 3명 모두 다름 {int((common['majority'] == 'split').sum())}장")
        print(md_table(common.reset_index()))
        for title, a, b in [("전체 태그", tr, va), ("unsure 제외", tr_s, va_s)]:
            m = a.merge(b, on=["cls", "view"], suffixes=("_train", "_val"))
            m = m[["cls", "view", "k_train", "n_cls_train", "share_train", "ci95_lo_train", "ci95_hi_train", "k_val", "n_cls_val", "share_val"]]
            print(f"\n## Train 표본 vs Val 전체 ({title})")
            print(md_table(m.round(4)))
        print("\n## 사전 등록 판단 (전체 태그, back)")
        for cls in ["jacket", "top"]:
            r = tr[(tr["cls"] == cls) & (tr["view"] == "back")].iloc[0]
            v = va[(va["cls"] == cls) & (va["view"] == "back")].iloc[0]
            if r["ci95_hi"] < v["share"]:
                verdict = "Train 구간이 Val 비율보다 완전히 아래 → 'Train에 적어서' 지지"
            else:
                verdict = "Train 구간이 Val 비율을 포함하거나 위 → 'Train에 적어서' 지지 안 됨"
            print(f"- {cls}: Train back {r['share']:.3f} (95% {r['ci95_lo']:.3f}~{r['ci95_hi']:.3f}, {r['k']}/{r['n_cls']}) vs Val {v['share']:.3f} ({v['k']}/{v['n_cls']}) → {verdict}")
    text = buf.getvalue()
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("sheets").set_defaults(func=cmd_sheets)
    sp.add_parser("analyze").set_defaults(func=cmd_analyze)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
