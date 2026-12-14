"""
File này dùng để làm sạch dữ liệu như xóa duplicate và các dữ liệu không hợp lệ 
"""

import unicodedata
import re

def fix_missing(df):

    df = df.copy()

    required_cols = ["sentence", "sentiment"]

    missing = df[required_cols].isna().any(axis=1)

    if missing.any():
        print(f"=== Phát hiện {missing.sum()} dòng thiếu dữ liệu ===")

        df = df.dropna(subset=required_cols)

        print("=== Đã xóa các dòng thiếu dữ liệu bắt buộc ===")
    else:
        print("=== Không tìm thấy missing ở cột bắt buộc ===")
    return df

def de_dup(x):
    x = unicodedata.normalize('NFC', str(x))
    x = re.sub(r'[^\w\s]', ' ', x)       # bỏ dấu câu
    x = re.sub(r'\s+', ' ', x).strip()
    return x

def check_dup(train,val,test):
    for d in (train, val, test):
        d['key'] = d['sentence'].apply(de_dup)

    splits = {'train': train, 'val': val, 'test': test}
    keys = {k: set(v['key']) for k, v in splits.items()}

    # Thêm cặp val-test mà đoạn code của bạn chưa có
    pairs = [('train', 'val'), ('train', 'test'), ('val', 'test')]
    for a, b in pairs:
        inter = keys[a] & keys[b]
        n_rows_b = splits[b]['key'].isin(inter).sum()
        print(f"{a}-{b}: {len(inter)} khóa chung | {n_rows_b} dòng của {b} ({n_rows_b/len(splits[b])*100:.2f}%)")

def remove_internal_dup(df, name):

    before = len(df)

    # Chỉ loại bỏ câu trùng nếu sentiment giống nhau
    df = df.drop_duplicates(
        subset=["key", "sentiment"],
        keep="first"
    )

    print(
        f"{name}: Đã xóa {before - len(df)} dòng duplicate nội bộ"
    )

    return df

def check_label_conflict(df):

    conflicts = (
        df.groupby("key")["sentiment"]
        .nunique()
    )

    conflicts = conflicts[conflicts > 1]

    print(
        f"=== Có {len(conflicts)} câu có sentiment mâu thuẫn ==="
    )

    return conflicts

def fix_dup(train,val,test): 

    train = train.copy()
    val = val.copy()
    test = test.copy()

    # Tạo khóa duplicate
    for df in (train, val, test):
        df["key"] = df["sentence"].apply(de_dup)

    check_dup(train,val,test)

    print("\n========== LABEL CONFLICT ==========")

    for name, df in {
    "train": train,
    "val": val,
    "test": test
        }.items():

        print(f"\n{name.upper()}")
        check_label_conflict(df)



    train = remove_internal_dup(train, "Train")
    val = remove_internal_dup(val, "Validation")
    test = remove_internal_dup(test, "Test")

    # ----------------------------------
    # B. Cross-split duplicate
    # ----------------------------------

    val_keys = set(val["key"])
    test_keys = set(test["key"])

    # Giữ Validation và Test, loại bản trùng ở Train
    before = len(train)

    train = train[
        ~train["key"].isin(val_keys | test_keys)
    ].copy()

    print(
        f"\nTrain: Đã loại {before - len(train)} dòng "
        "trùng với Validation/Test"
    )

    # Nếu Validation trùng Test:
    # Giữ Test, loại bản trùng khỏi Validation
    before = len(val)

    val = val[
        ~val["key"].isin(test_keys)
    ].copy()

    print(
        f"Validation: Đã loại {before - len(val)} dòng "
        "trùng với Test"
    )

    # ----------------------------------
    # C. Hoàn tất
    # ----------------------------------

    for df in (train, val, test):
        df.drop(columns=["key"], inplace=True)

        df.reset_index(drop=True, inplace=True)

    return train, val, test






