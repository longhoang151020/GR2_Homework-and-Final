import pandas as pd
import sys
from pathlib import Path
DIR_BASE = Path(__file__).parent.parent.resolve()
if str(DIR_BASE) not in sys.path:
    sys.path.insert(0, str(DIR_BASE))
from src.preprocessing.text_preprocessed import normalized_text  # sửa lại đường dẫn import cho đúng

df = pd.read_csv("/mnt/data/sudent_feedback_sentiment/student-feedback-sentiment/data/train/train.csv", encoding="utf-8")
print(df["sentence"].head(3).tolist())          # 1. dữ liệu gốc có chữ không?

out = normalized_text(df["sentence"])
print(type(out))                                 # 2. kiểu trả về
print(out.head(3) if hasattr(out, "head") else out)

print(normalized_text(df["sentence"].iloc[0]))   # 3. thử với 1 chuỗi