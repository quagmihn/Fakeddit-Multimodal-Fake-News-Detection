import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(".")
meta = joblib.load(BASE_DIR / "models" / "preprocessor.pkl")  # đổi thành checkpoints/ nếu file ở đó
val_df = pd.read_csv(BASE_DIR / "data" / "processed" / "val.csv")

print("1. Class names:", meta.get("class_names"))
print("2. Meta cols  :", meta.get("meta_cols"))
print("3. Phân bố nhãn val.csv:\n", val_df["label_id"].value_counts())

# In ra 3 mẫu Real (label_id == 1) trong val.csv để lấy đúng mẫu này nhập thử vào app
real_samples = val_df[val_df["label_id"] == 1].head(3)
cols_to_show = [c for c in [meta["text_col"], "rel_image_path", "score", "num_comments", "upvote_ratio", "label_id"] if c in val_df.columns]
print("\n4. 3 mẫu REAL chuẩn từ val.csv để test đối chứng:")
print(real_samples[cols_to_show].to_string(index=False))