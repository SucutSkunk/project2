"""train/val 메타데이터 요약 (data_check.md 3절 수치의 출처).

실행: python -m scripts.check_metadata
"""
from src.data import load_metadata

df = load_metadata()  # train/val만
print("rows", len(df), df["split"].value_counts().to_dict())
print("products", df["product_id"].nunique())
print("crop_applied", df["crop_applied"].value_counts().to_dict())
print("image_source", df["image_source"].value_counts().to_dict())

ar = df["width"] / df["height"]
for name, s in [("width", df["width"]), ("height", df["height"]), ("aspect", ar)]:
    print(name, round(s.min(), 2), round(s.median(), 2), round(s.max(), 2))

print("images_per_product", df.groupby("product_id").size().value_counts().sort_index().to_dict())

sub = df.groupby(["category", "subcategory"]).size()
for cat, g in sub.groupby(level=0):
    print(cat, ", ".join(f"{s} {n}" for (_, s), n in g.items()))
