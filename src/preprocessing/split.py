from __future__ import annotations
import pandas as pd
import re
import unicodedata
from pathlib import Path
from typing import Tuple, Dict, List, Any


def normalize_for_leakage(text: str, mask_id: bool = True) -> str:
    """
    Chuẩn hóa nhẹ văn bản để phát hiện near-duplicate leakage.

    Args:
        text: Câu gốc (có thể chứa wzjwz*, dấu câu, chữ hoa).
        mask_id: True -> thay wzjwz* bằng wzjwz_id (dùng cho leakage detection).
                 False -> giữ nguyên wzjwz* (dùng cho debug/trace).

    Returns:
        Chuỗi đã chuẩn hóa: NFC, lowercase, mask_id, punctuation->space, collapse whitespace.
    """
    # Kiểm tra dữ liệu
    if not isinstance(text, str):
        raise TypeError(f"Input text must be a string, got {type(text).__name__}")
    # 1. Chuẩn hóa Unicode NFC và chuyển về chữ thường
    text = unicodedata.normalize("NFC", text).lower()

    # 2. Nếu mask_id=True: thay wzjwz + số bằng wzjwz_id
    if mask_id:
        text = re.sub(r"\bwzjwz\d*\b", "wzjwz_id", text)

    # 3. Thay thế dấu câu và gạch dưới bằng khoảng trắng (không xóa hẳn để tránh dính từ)
    # Pattern: không phải word-char (\w), không phải whitespace (\s), HOẶC là underscore _
    text = re.sub(r"[^\w\s]|_", " ", text)

    # 4. Gom nhiều khoảng trắng liên tiếp thành 1, strip 2 đầu
    text = re.sub(r"\s+", " ", text).strip()

    return text


def analyze_internal_duplicates(df: pd.DataFrame, mask_id: bool = True, text_column: str = "sentence") -> Dict[str, Any]:
    """
    Phân tích các bản ghi trùng lặp nội bộ trong DataFrame
    Args:
        df: DataFrame chứa dữ liệu
        text_column: Tên cột chứa văn bản cần kiểm tra trùng lặp
        mask_id: Có mask wzjwz* hay không (True -> mask, False -> giữ nguyên)
    Returns:
        dict: Xem docstring chi tiết bên dưới
    """
    # Validation mask_id: phải là bool
    if not isinstance(mask_id, bool):
        raise TypeError(f"mask_id must be bool, got {type(mask_id).__name__}")

    # Kiểm tra dữ liệu đầu vào
    required_cols = {text_column, "sentiment", "topic"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu các cột: {missing}")

    # Tạo cột chuẩn hóa tạm thời
    df_temp = df.copy()
    df_temp["norm_sentence"] = df_temp[text_column].apply(lambda x: normalize_for_leakage(x, mask_id=mask_id))

    # Lọc tất cả dòng trùng (keep = false)
    mask_trung = df_temp["norm_sentence"].duplicated(keep=False)
    duplicate_rows = df_temp[mask_trung].sort_values("norm_sentence")

    # Gom nhóm
    grouped = duplicate_rows.groupby("norm_sentence")
    duplicate_groups = {key: group for key, group in grouped}

    # Thống kê
    num_groups = len(grouped)
    num_conflict_sentiment = sum(group["sentiment"].nunique() > 1 for _, group in grouped)
    num_conflict_topic = sum(group["topic"].nunique() > 1 for _, group in grouped)

    return {
        "duplicate_rows": duplicate_rows,
        "duplicate_groups": duplicate_groups,
        "num_groups": num_groups,
        "num_conflict_sentiment": num_conflict_sentiment,
        "num_conflict_topic": num_conflict_topic,
        "mask_id": mask_id,
        "total_rows": len(df),
        "total_duplicates": len(duplicate_rows),
    }


def analyze_cross_set_leakage(train_df, val_df, test_df, mask_id: bool = True, text_column: str = "sentence") -> Dict[str, Any]:
    """
    Phát hiện near duplicates giữa các tập train/val/test
    Args:
        train_df: DataFrame tập train
        val_df: DataFrame tập validation
        test_df: DataFrame tập test
        text_column: Tên cột chứa văn bản cần kiểm tra trùng lặp
        mask_id: Có mask wzjwz* hay không (True -> mask, False -> giữ nguyên)
    Returns:
        dict: Xem docstring chi tiết bên dưới
    """
    # Validation mask id
    if not isinstance(mask_id, bool):
        raise TypeError(f"mask_id must be bool, got {type(mask_id).__name__}")

    # Validation
    required_cols = {text_column, "sentiment", "topic"}
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Tập {name} thiếu các cột: {missing}")

    # Chuẩn hóa văn bản
    train_norm = train_df[text_column].apply(lambda x: normalize_for_leakage(x, mask_id=mask_id))
    val_norm = val_df[text_column].apply(lambda x: normalize_for_leakage(x, mask_id=mask_id))
    test_norm = test_df[text_column].apply(lambda x: normalize_for_leakage(x, mask_id=mask_id))

    # Set & unique overlap
    set_train = set(train_norm)
    set_val = set(val_norm)
    set_test = set(test_norm)
    overlap_train_val = set_train & set_val
    overlap_train_test = set_train & set_test
    overlap_val_test = set_val & set_test
    overlap_train_val_test = set_train & set_val & set_test

    # Leaked rows
    val_leaked_mask = val_norm.isin(set_train)
    test_leaked_mask = test_norm.isin(set_train)
    val_leaked_rows = int(val_leaked_mask.sum())
    test_leaked_rows = int(test_leaked_mask.sum())

    # Rate tính an toàn
    val_rate_pct = round(val_leaked_rows / len(val_df) * 100, 2) if len(val_df) > 0 else 0.0
    test_rate_pct = round(test_leaked_rows / len(test_df) * 100, 2) if len(test_df) > 0 else 0.0

    # Label maps từ Train
    train_sentiment_map = train_df.groupby(train_norm)["sentiment"].apply(set)
    train_topic_map = train_df.groupby(train_norm)["topic"].apply(set)

    # Lọc leaked Df và thêm cột norm
    val_leaked_df = val_df[val_leaked_mask].copy()
    val_leaked_df["norm"] = val_norm[val_leaked_mask]
    test_leaked_df = test_df[test_leaked_mask].copy()
    test_leaked_df["norm"] = test_norm[test_leaked_mask]

    # Đếm xung đột nhãn
    val_conflict_sentiment = sum(
        row["sentiment"] not in train_sentiment_map.get(row["norm"], set())
        for _, row in val_leaked_df.iterrows()
    )
    val_conflict_topic = sum(
        row["topic"] not in train_topic_map.get(row["norm"], set())
        for _, row in val_leaked_df.iterrows()
    )
    test_conflict_sentiment = sum(
        row["sentiment"] not in train_sentiment_map.get(row["norm"], set())
        for _, row in test_leaked_df.iterrows()
    )
    test_conflict_topic = sum(
        row["topic"] not in train_topic_map.get(row["norm"], set())
        for _, row in test_leaked_df.iterrows()
    )

    # Leak rate per class
    leak_rate_per_class = {}
    for label in [0, 1, 2]:
        label_name = {0: "negative", 1: "neutral", 2: "positive"}[label]

        # Validation
        total_val = (val_df["sentiment"] == label).sum()
        leaked_val = ((val_df["sentiment"] == label) & val_leaked_mask).sum()
        rate_val = leaked_val / total_val * 100 if total_val > 0 else 0.0

        # Test
        total_test = (test_df["sentiment"] == label).sum()
        leaked_test = ((test_df["sentiment"] == label) & test_leaked_mask).sum()
        rate_test = leaked_test / total_test * 100 if total_test > 0 else 0.0

        leak_rate_per_class[label_name] = {
            "val": {"total": int(total_val), "leaked": int(leaked_val), "rate_pct": round(rate_val, 2)},
            "test": {"total": int(total_test), "leaked": int(leaked_test), "rate_pct": round(rate_test, 2)},
        }

    # Distribution comparison
    test_leak_dist = test_leaked_df["sentiment"].value_counts(normalize=True).sort_index() * 100
    val_leak_dist = val_leaked_df["sentiment"].value_counts(normalize=True).sort_index() * 100
    val_orig_dist = val_df["sentiment"].value_counts(normalize=True).sort_index() * 100
    test_orig_dist = test_df["sentiment"].value_counts(normalize=True).sort_index() * 100


    return {
    "unique_overlaps": {
        "train_val": int(len(overlap_train_val)),
        "train_test": int(len(overlap_train_test)),
        "val_test": int(len(overlap_val_test)),
        "train_val_test": int(len(overlap_train_val_test)),
    },
    "leaked_rows": {
        "val": val_leaked_rows,
        "test": test_leaked_rows,
        "val_rate_pct": val_rate_pct,
        "test_rate_pct": test_rate_pct,
    },
    "label_conflicts": {
        "val_sentiment": val_conflict_sentiment,
        "test_sentiment": test_conflict_sentiment,
        "val_topic": val_conflict_topic,
        "test_topic": test_conflict_topic,
    },
    "leak_rate_per_class": leak_rate_per_class,
    "distribution_comparison": {
        "val": {
            "leaked": {int(k): round(float(v), 2) for k, v in val_leak_dist.items()},
            "original": {int(k): round(float(v), 2) for k, v in val_orig_dist.items()},
        },
        "test": {
            "leaked": {int(k): round(float(v), 2) for k, v in test_leak_dist.items()},
            "original": {int(k): round(float(v), 2) for k, v in test_orig_dist.items()},
        },
    },
    "mask_id_used": mask_id,
    }


def remove_train_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    text_col: str = "sentence",
    mask_id: bool = True,
) -> Dict[str, Any]:
    """
    Loại bỏ leakage khỏi Train dựa trên Val & Test.
    Ưu tiên: Test → Validation → Train (Train nhường chỗ cho Val & Test).
    Returns
    -------
    dict: {
        "train_clean": pd.DataFrame,
        "removed_df": pd.DataFrame,
        "statistics": {...},
        "protected_norms_count": int,
        "mask_id_used": bool,
    }
    """

    # Validation mask_id: phải là bool
    if not isinstance(mask_id, bool):
        raise TypeError(f"mask_id must be bool, got {type(mask_id).__name__}")

    # Validation: kiểm tra 3 df có cột text_col, sentiment, topic
    required_cols = {text_col, "sentiment", "topic"}
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Tập {name} thiếu các cột: {missing}")

    # 1. Chuẩn hóa câu trong Validation và Test bằng normalize_for_leakage()
    val_norm = val_df[text_col].apply(lambda x: normalize_for_leakage(x, mask_id=mask_id))
    test_norm = test_df[text_col].apply(lambda x: normalize_for_leakage(x, mask_id=mask_id))

    # 2. Tạo tập hợp câu cần bảo vệ từ Validation và Test (ưu tiên Test -> Val)
    protected_norms = set(test_norm) | set(val_norm)

    # 3. Chuẩn hóa câu trong Train
    train_norm = train_df[text_col].apply(lambda x: normalize_for_leakage(x, mask_id=mask_id))

    # 4. Tạo Boolean mask để giữ lại các dòng không trùng với protected_norms
    # keep = True cho dòng KHÔNG xuất hiện trong Test hoặc Validation
    keep_mask = ~train_norm.isin(protected_norms)

    # 5. Tạo Train sau lọc và DataFrame các dòng bị loại
    train_clean = train_df[keep_mask].copy().reset_index(drop=True)
    removed_df = train_df[~keep_mask].copy().reset_index(drop=True)

    # 6. Báo cáo kết quả
    original_count = len(train_df)
    removed_count = len(removed_df)
    remaining_count = len(train_clean)

    statistics = {
        "original_rows": original_count,
        "removed_rows": removed_count,
        "remaining_rows": remaining_count,
        "removal_rate_pct": round(removed_count / original_count * 100, 2) if original_count > 0 else 0.0,
    }

    return {
        "train_clean": train_clean,
        "removed_df": removed_df,
        "statistics": statistics,
        "protected_norms_count": len(protected_norms),
        "mask_id_used": mask_id,
    }