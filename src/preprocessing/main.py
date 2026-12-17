import re
import sys
import pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from clean import clean_text
from vn_tokenize import *
from src.preprocessing.split import normalize_for_leakage, remove_train_leakage
from split import analyze_internal_duplicates, analyze_cross_set_leakage

if __name__ == "__main__":
    # Test hợp lệ
    valid_tests = [
        ("  câu   bình   thường  ", "câu bình thường"),
        ("câu\tcó\nnhiều\twhitespace", "câu có nhiều whitespace"),
        ("  đầu và cuối  ", "đầu và cuối"),
        ("", ""),
        ("bình thường", "bình thường"),
    ]

    invalid_tests = [123, None, ["câu"]]

    print("=== TEST HỢP LỆ ===")
    for inp, expected in valid_tests:
        try:
            out = clean_text(inp)
            status = "✓ PASS" if out == expected else "✗ FAIL"
            print(f"{status} | Input: {repr(inp)} | Output: {repr(out)}")
        except Exception as e:
            print(f"✗ ERROR | Input: {repr(inp)} | {type(e).__name__}: {e}")

    print("\n=== TEST KHÔNG HỢP LỆ (mong đợi TypeError) ===")
    for inp in invalid_tests:
        try:
            out = clean_text(inp)
            print(f"✗ FAIL | Input: {repr(inp)} | Output: {repr(out)}")
        except TypeError as e:
            print(f"✓ PASS | Input: {repr(inp)} | TypeError: {e}")
        except Exception as e:
            print(f"✗ WRONG ERROR | Input: {repr(inp)} | {type(e).__name__}: {e}")

    print("=" * 60)
    print("TEST 1: Normal case")
    print("=" * 60)
    train_sample = [
        "giảng viên rất nhiệt tình",
        "sinh viên học khoa học dữ liệu",
        "giảng viên dạy hay",
        "không tốt",
        "",
        "   ",
    ]
    vocab = build_vocabulary(train_sample, min_freq=1)
    print(f"Vocab size: {len(vocab)}")
    print(f"<PAD>: {vocab['<PAD>']}, <UNK>: {vocab['<UNK>']}")
    for token, idx in list(vocab.items())[:15]:
        print(f"  {token}: {idx}")

    print("\n" + "=" * 60)
    print("TEST 2: min_freq=2 (lọc token hiếm)")
    print("=" * 60)
    vocab2 = build_vocabulary(train_sample, min_freq=2)
    print(f"Vocab size: {len(vocab2)}")
    for token, idx in list(vocab2.items())[:15]:
        print(f"  {token}: {idx}")

    print("\n" + "=" * 60)
    print("TEST 3: train_texts rỗng")
    print("=" * 60)
    vocab_empty = build_vocabulary([], min_freq=1)
    print(f"Vocab size: {len(vocab_empty)}")
    print(f"Keys: {list(vocab_empty.keys())}")
    assert vocab_empty == {"<PAD>": 0, "<UNK>": 1}
    print("✓ PASS: Chỉ có <PAD> và <UNK>")

    print("\n" + "=" * 60)
    print("TEST 4: min_freq validation (phải >= 1, int, không phải bool)")
    print("=" * 60)

    # min_freq = 0 -> ValueError
    try:
        build_vocabulary(train_sample, min_freq=0)
        print("✗ FAIL: min_freq=0 should raise ValueError")
    except ValueError as e:
        print(f"✓ PASS: min_freq=0 -> ValueError: {e}")

    # min_freq = -1 -> ValueError
    try:
        build_vocabulary(train_sample, min_freq=-1)
        print("✗ FAIL: min_freq=-1 should raise ValueError")
    except ValueError as e:
        print(f"✓ PASS: min_freq=-1 -> ValueError: {e}")

    # min_freq = 1.5 (float) -> TypeError
    try:
        build_vocabulary(train_sample, min_freq=1.5)
        print("✗ FAIL: min_freq=1.5 should raise TypeError")
    except TypeError as e:
        print(f"✓ PASS: min_freq=1.5 -> TypeError: {e}")

    # min_freq = True (bool) -> TypeError
    try:
        build_vocabulary(train_sample, min_freq=True)
        print("✗ FAIL: min_freq=True should raise TypeError")
    except TypeError as e:
        print(f"✓ PASS: min_freq=True -> TypeError: {e}")

    # min_freq = "1" (string) -> TypeError
    try:
        build_vocabulary(train_sample, min_freq="1")
        print("✗ FAIL: min_freq='1' should raise TypeError")
    except TypeError as e:
        print(f"✓ PASS: min_freq='1' -> TypeError: {e}")

    # min_freq = 1 (valid) -> PASS
    try:
        vocab_valid = build_vocabulary(train_sample, min_freq=1)
        print(f"✓ PASS: min_freq=1 valid, vocab size: {len(vocab_valid)}")
    except Exception as e:
        print(f"✗ FAIL: min_freq=1 should not raise: {e}")

    print("\n" + "=" * 60)
    print("TEST tokenize_bilstm")
    print("=" * 60)

    # Vocab test (từ TEST 1)
    test_vocab = {
        "<PAD>": 0, "<UNK>": 1,
        "giảng_viên": 2, "dạy": 3, "dữ_liệu": 4, "hay": 5,
        "học": 6, "khoa_học": 7, "không": 8, "nhiệt_tình": 9,
        "rất": 10, "sinh_viên": 11, "tốt": 12
    }

    test_cases = [
        # (input_text, expected_output_or_error)
        ("giảng viên rất nhiệt tình", [2, 10, 9]),
        ("giảng viên xyzabc", [2, 1]),  # "xyzabc" chắc chắn OOV -> <UNK>=1
        ("", []),
        ("   ", []),
        (123, "TypeError"),
        ("test", "TypeError"),  # vocab sai kiểu
        ("test", "ValueError"),  # vocab thiếu <UNK>
    ]

    for tc in test_cases:
        inp = tc[0]
        expected = tc[1]

        # Chuẩn bị vocab cho từng case
        if inp == "test" and expected == "TypeError":
            test_vocab_invalid = []  # không phải dict
            vocab_to_use = test_vocab_invalid
        elif inp == "test" and expected == "ValueError":
            test_vocab_no_unk = {"<PAD>": 0}  # thiếu <UNK>
            vocab_to_use = test_vocab_no_unk
        else:
            vocab_to_use = test_vocab

        try:
            out = tokenize_bilstm(inp, vocab_to_use)
            if expected == "TypeError":
                print(f"✗ FAIL | Input: {repr(inp)} | Output: {out} | Mong đợi: TypeError")
            elif expected == "ValueError":
                print(f"✗ FAIL | Input: {repr(inp)} | Output: {out} | Mong đợi: ValueError")
            else:
                status = "✓ PASS" if out == expected else "✗ FAIL"
                print(f"{status} | Input: {repr(inp)} | Output: {out} | Expected: {expected}")
        except TypeError as e:
            if expected == "TypeError":
                print(f"✓ PASS | Input: {repr(inp)} | TypeError: {e}")
            else:
                print(f"✗ WRONG ERROR | Input: {repr(inp)} | TypeError: {e}")
        except ValueError as e:
            if expected == "ValueError":
                print(f"✓ PASS | Input: {repr(inp)} | ValueError: {e}")
            else:
                print(f"✗ WRONG ERROR | Input: {repr(inp)} | ValueError: {e}")
        except Exception as e:
            print(f"✗ ERROR | Input: {repr(inp)} | {type(e).__name__}: {e}")
        print()
    # TEST tokenize_phobert
    print("\n" + "=" * 60)
    print("TEST tokenize_phobert")
    print("=" * 60)

    # Load PhoBERT tokenizer
    try:
        phobert_tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base")
        print("✓ Loaded PhoBERT tokenizer")
    except Exception as e:
        print(f"✗ Cannot load PhoBERT tokenizer: {e}")
        phobert_tokenizer = None

    if phobert_tokenizer:
        phobert_test_cases = [
            "giảng viên rất nhiệt tình",
            "sinh viên học khoa học dữ liệu",
            "không tốt",
            "",
            "   ",
        ]

        for tc in phobert_test_cases:
            try:
                result = tokenize_phobert(tc, phobert_tokenizer)
                print(f"\nInput: {repr(tc)}")
                print(f"  input_ids: {result['input_ids']}")
                print(f"  attention_mask: {result['attention_mask']}")
                print(f"  num_tokens: {len(result['input_ids'])}")
            except Exception as e:
                print(f"✗ ERROR | Input: {repr(tc)} | {type(e).__name__}: {e}")

        # Test error cases
        print("\n--- Error cases ---")

            # tokenizer không hợp lệ (string)
        try:
            tokenize_phobert("test", "not_a_tokenizer")
            print("✗ FAIL: invalid tokenizer (string) should raise TypeError")
        except TypeError as e:
            print(f"✓ PASS: invalid tokenizer (string) -> TypeError: {e}")

        # tokenizer không hợp lệ (int)
        try:
            tokenize_phobert("test", 123)
            print("✗ FAIL: invalid tokenizer (int) should raise TypeError")
        except TypeError as e:
            print(f"✓ PASS: invalid tokenizer (int) -> TypeError: {e}")

        # tokenizer không hợp lệ (None)
        try:
            tokenize_phobert("test", None)
            print("✗ FAIL: invalid tokenizer (None) should raise TypeError")
        except TypeError as e:
            print(f"✓ PASS: invalid tokenizer (None) -> TypeError: {e}")

        # tokenizer hợp lệ (callable) -> không raise
        try:
            result = tokenize_phobert("test", phobert_tokenizer)
            print(f"✓ PASS: valid tokenizer accepted, num_tokens: {len(result['input_ids'])}")
        except Exception as e:
            print(f"✗ FAIL: valid tokenizer should not raise: {e}")

    print("\n" + "=" * 60)
    print("TẤT CẢ TEST HOÀN TẤT")
    print("=" * 60)

    # Test TypeError
    try:
        normalize_for_leakage(123)
        print("✗ Should raise TypeError for int")
    except TypeError as e:
        print(f"✓ TypeError for int: {e}")

    try:
        normalize_for_leakage(None)
        print("✗ Should raise TypeError for None")
    except TypeError as e:
        print(f"✓ TypeError for None: {e}")

    try:
        normalize_for_leakage(float('nan'))
        print("✗ Should raise TypeError for NaN")
    except TypeError as e:
        print(f"✓ TypeError for NaN: {e}")

    # Test normal cases still work
    print("Normal cases:")
    print(f"  'WZJWZ123 tốt.' -> '{normalize_for_leakage('WZJWZ123 tốt.')}'")
    print(f"  'Giảng viên, rất hay.' -> '{normalize_for_leakage('Giảng viên, rất hay.')}'")

# Test analyze_internal_duplicates with missing columns
    print("\n" + "=" * 60)
    print("TEST analyze_internal_duplicates với cột bị thiếu")
    print("=" * 60)
    data = {
    "sentence": [
        "Thầy dạy hay.",           # 0
        "Thầy dạy hay.",           # 1 (trùng 0, sentiment khác)
        "Giáo trình tốt.",         # 2
        "Giáo trình tốt.",         # 3 (trùng 2, topic khác)
        "Câu duy nhất.",           # 4 (không trùng)
        "Thầy dạy hay.",           # 5 (trùng 0,1)
        "Khác hoàn toàn.",         # 6
        "Khác hoàn toàn.",         # 7 (trùng 6)
    ],
    "sentiment": [2, 0, 1, 1, 2, 2, 0, 0],  # nhóm 0: sentiment 2,0,2 → conflict
    "topic":      [0, 0, 1, 2, 0, 0, 1, 1],  # nhóm 2: topic 1,2 → conflict
    }
    df_full = pd.DataFrame({
        "sentence": ["a", "a", "b"],
        "sentiment": [0, 1, 0],
        "topic": [0, 0, 1],
    })

    test_cases_missing = [
        (df_full.drop(columns=["sentence"]), "sentence"),
        (df_full.drop(columns=["sentiment"]), "sentiment"),
        (df_full.drop(columns=["topic"]), "topic"),
    ]
    df_test = pd.DataFrame(data)
    result = analyze_internal_duplicates(df_test, mask_id=False)
    for df_missing, missing_col in test_cases_missing:
        try:
            analyze_internal_duplicates(df_missing, mask_id=False)
            print(f"❌ FAIL | Thiếu '{missing_col}' → Không raise ValueError")
        except ValueError as e:
            if missing_col in str(e):
                print(f"✅ PASS | Thiếu '{missing_col}' → ValueError: {e}")
            else:
                print(f"⚠️  PARTIAL | Thiếu '{missing_col}' → ValueError nhưng message sai: {e}")
        except Exception as e:
            print(f"❌ FAIL | Thiếu '{missing_col}' → Exception sai loại: {type(e).__name__}:{e}")
    # Test đủ cột (sanity)
    try:
        analyze_internal_duplicates(df_full, mask_id=False)
        print("✅ PASS | Đủ 3 cột → Chạy bình thường")
    except Exception as e:
        print(f"❌ FAIL | Đủ 3 cột → Lỗi: {e}")
    print("=== KẾT QUẢ TEST ===")
    print(f"Tổng dòng: {result['total_rows']}")
    print(f"Số dòng trùng: {result['total_duplicates']}")
    print(f"Số nhóm trùng: {result['num_groups']}")
    print(f"Xung đột sentiment: {result['num_conflict_sentiment']}")
    print(f"Xung đột topic: {result['num_conflict_topic']}")
    print("\n--- duplicate_rows ---")
    print(result["duplicate_rows"][["sentence", "sentiment", "topic", "norm_sentence"]])
    print("\n--- duplicate_groups keys ---")
    print(list(result["duplicate_groups"].keys()))

# ============================================================
# TEST analyze_cross_set_leakage
# ============================================================
print("\n" + "=" * 60)
print("TEST analyze_cross_set_leakage")
print("=" * 60)

def build_test_data():
    train_df = pd.DataFrame({
        "sentence": [
            "Thầy dạy hay.",
            "Giáo trình tốt.",
            "Phòng học sạch.",
            "WZJWZ123 nhiệt tình.",
            "Câu chỉ có ở Train.",
            "Câu chỉ có ở Train."
        ],
        "sentiment": [2, 2, 1, 2, 0, 0],
        "topic": [0, 1, 2, 0, 0, 0]
    })

    val_df = pd.DataFrame({
        "sentence": [
            "thầy dạy hay !",
            "Giáo trình tốt.",
            "WZJWZ456 nhiệt tình.",
            "Câu mới Validation.",
            "Câu mới Validation."
        ],
        "sentiment": [0, 2, 2, 1, 1],
        "topic": [0, 2, 0, 1, 1]
    })

    test_df = pd.DataFrame({
        "sentence": [
            "Thầy dạy hay",
            "Phòng học sạch !",
            "Câu chỉ có ở Test.",
            "Câu mới Test."
        ],
        "sentiment": [2, 1, 0, 2],
        "topic": [0, 2, 0, 0]
    })
    return train_df, val_df, test_df


def run_cross_leakage_tests():
    train_df, val_df, test_df = build_test_data()

    # Test 1: normalize & unique overlap
    print("\n--- Test 1: normalize & unique overlap ---")
    result = analyze_cross_set_leakage(train_df, val_df, test_df, mask_id=True)

    assert result["unique_overlaps"]["train_val"] == 3, \
        f"train_val overlap: {result['unique_overlaps']['train_val']} != 3"
    assert result["unique_overlaps"]["train_test"] == 2, \
        f"train_test overlap: {result['unique_overlaps']['train_test']} != 2"
    assert result["unique_overlaps"]["val_test"] == 1, \
        f"val_test overlap: {result['unique_overlaps']['val_test']} != 1"
    print("✅ unique_overlaps PASS")
    print(f"   train_val: {result['unique_overlaps']['train_val']}")
    print(f"   train_test: {result['unique_overlaps']['train_test']}")
    print(f"   val_test: {result['unique_overlaps']['val_test']}")

    # Test 2: leaked rows
    print("\n--- Test 2: leaked rows ---")
    assert result["leaked_rows"]["val"] == 3, \
        f"val leaked rows: {result['leaked_rows']['val']} != 3"
    assert result["leaked_rows"]["test"] == 2, \
        f"test leaked rows: {result['leaked_rows']['test']} != 2"
    print("✅ leaked_rows PASS")
    print(f"   val: {result['leaked_rows']['val']} ({result['leaked_rows']['val_rate_pct']}%)")
    print(f"   test: {result['leaked_rows']['test']} ({result['leaked_rows']['test_rate_pct']}%)")

    # Test 3: label conflicts
    print("\n--- Test 3: label conflicts ---")
    assert result["label_conflicts"]["val_sentiment"] == 1, \
        f"val sentiment conflict: {result['label_conflicts']['val_sentiment']} != 1"
    assert result["label_conflicts"]["val_topic"] == 1, \
        f"val topic conflict: {result['label_conflicts']['val_topic']} != 1"
    assert result["label_conflicts"]["test_sentiment"] == 0, \
        f"test sentiment conflict: {result['label_conflicts']['test_sentiment']} != 0"
    assert result["label_conflicts"]["test_topic"] == 0, \
        f"test topic conflict: {result['label_conflicts']['test_topic']} != 0"
    print("✅ label_conflicts PASS")
    print(f"   val_sentiment: {result['label_conflicts']['val_sentiment']}")
    print(f"   val_topic: {result['label_conflicts']['val_topic']}")
    print(f"   test_sentiment: {result['label_conflicts']['test_sentiment']}")
    print(f"   test_topic: {result['label_conflicts']['test_topic']}")

    # Test 4: leak rate per class
    print("\n--- Test 4: leak rate per class ---")
    lrc = result["leak_rate_per_class"]

    # Validation
    assert lrc["negative"]["val"]["total"] == 1
    assert lrc["negative"]["val"]["leaked"] == 1
    assert lrc["negative"]["val"]["rate_pct"] == 100.0

    assert lrc["neutral"]["val"]["total"] == 2
    assert lrc["neutral"]["val"]["leaked"] == 0
    assert lrc["neutral"]["val"]["rate_pct"] == 0.0

    assert lrc["positive"]["val"]["total"] == 2
    assert lrc["positive"]["val"]["leaked"] == 2
    assert lrc["positive"]["val"]["rate_pct"] == 100.0

    # Test
    assert lrc["negative"]["test"]["total"] == 1
    assert lrc["negative"]["test"]["leaked"] == 0
    assert lrc["negative"]["test"]["rate_pct"] == 0.0

    assert lrc["neutral"]["test"]["total"] == 1
    assert lrc["neutral"]["test"]["leaked"] == 1
    assert lrc["neutral"]["test"]["rate_pct"] == 100.0

    assert lrc["positive"]["test"]["total"] == 2
    assert lrc["positive"]["test"]["leaked"] == 1
    assert lrc["positive"]["test"]["rate_pct"] == 50.0

    print("✅ leak_rate_per_class PASS")
    for label in ["negative", "neutral", "positive"]:
        print(f"   {label}: val={lrc[label]['val']['rate_pct']}%, test={lrc[label]['test']['rate_pct']}%")

    # Test 5: distribution comparison
    print("\n--- Test 5: distribution comparison ---")
    dc = result["distribution_comparison"]

    # Validation leaked
    assert round(dc["val"]["leaked"][0], 2) == 33.33
    assert round(dc["val"]["leaked"][2], 2) == 66.67

    # Validation original
    assert round(dc["val"]["original"][0], 2) == 20.0
    assert round(dc["val"]["original"][1], 2) == 40.0
    assert round(dc["val"]["original"][2], 2) == 40.0

    # Test leaked
    assert round(dc["test"]["leaked"][1], 2) == 50.0
    assert round(dc["test"]["leaked"][2], 2) == 50.0

    # Test original
    assert round(dc["test"]["original"][0], 2) == 25.0
    assert round(dc["test"]["original"][1], 2) == 25.0
    assert round(dc["test"]["original"][2], 2) == 50.0

    print("✅ distribution_comparison PASS")
    print(f"   val leaked: {dc['val']['leaked']}")
    print(f"   val original: {dc['val']['original']}")
    print(f"   test leaked: {dc['test']['leaked']}")
    print(f"   test original: {dc['test']['original']}")

    # Test 6: input validation
    print("\n--- Test 6: input validation ---")
    try:
        analyze_cross_set_leakage(train_df.drop(columns=["sentence"]), val_df, test_df)
        assert False
    except ValueError as e:
        assert "sentence" in str(e)
    print("✅ missing sentence PASS")

    try:
        analyze_cross_set_leakage(train_df, val_df.drop(columns=["sentiment"]), test_df)
        assert False
    except ValueError as e:
        assert "sentiment" in str(e)
    print("✅ missing sentiment PASS")

    try:
        analyze_cross_set_leakage(train_df, val_df, test_df.drop(columns=["topic"]))
        assert False
    except ValueError as e:
        assert "topic" in str(e)
    print("✅ missing topic PASS")

    # Empty DataFrame
    empty = pd.DataFrame(columns=["sentence", "sentiment", "topic"])
    result_empty = analyze_cross_set_leakage(empty, empty, empty)
    assert result_empty["unique_overlaps"]["train_val"] == 0
    assert result_empty["leaked_rows"]["val"] == 0
    print("✅ empty DataFrame PASS")

    # Test 7: immutability
    print("\n--- Test 7: immutability ---")
    train_orig = train_df.copy()
    val_orig = val_df.copy()
    test_orig = test_df.copy()

    analyze_cross_set_leakage(train_df, val_df, test_df, mask_id=True)

    pd.testing.assert_frame_equal(train_df, train_orig)
    pd.testing.assert_frame_equal(val_df, val_orig)
    pd.testing.assert_frame_equal(test_df, test_orig)
    print("✅ immutability PASS")

    # Test 8: mask_id validation with empty DataFrames
    print("\n--- Test 8: mask_id validation (empty DF) ---")
    empty = pd.DataFrame(columns=["sentence", "sentiment", "topic"])
    try:
        analyze_cross_set_leakage(empty, empty, empty, mask_id="True")  # string
        assert False
    except TypeError as e:
        assert "mask_id must be bool" in str(e)
    print("✅ mask_id string PASS")

    try:
        analyze_cross_set_leakage(empty, empty, empty, mask_id=1)  # int
        assert False
    except TypeError as e:
        assert "mask_id must be bool" in str(e)
    print("✅ mask_id int PASS")

    # Test 9: train_val_test overlap
    print("\n--- Test 9: train_val_test overlap ---")
    train_df, val_df, test_df = build_test_data()
    result = analyze_cross_set_leakage(train_df, val_df, test_df, mask_id=True)
    assert result["unique_overlaps"]["train_val_test"] == 1, \
        f"train_val_test overlap: {result['unique_overlaps']['train_val_test']} != 1"
    print("✅ train_val_test overlap PASS")
    print(f"   train_val_test: {result['unique_overlaps']['train_val_test']}")

    print("\n" + "=" * 60)
    print("🎉 ALL CROSS LEAKAGE TESTS PASSED")
    print("=" * 60)


run_cross_leakage_tests()


# ============================================================
# TEST remove_train_leakage
# ============================================================
print("\n" + "=" * 60)
print("TEST remove_train_leakage - BASIC TESTS")
print("=" * 60)

# Dữ liệu Train
train_df = pd.DataFrame({
    "sentence": [
        "Thầy dạy hay.",
        "Giáo trình tốt.",
        "Phòng học sạch.",
        "WZJWZ123 nhiệt tình.",
        "Câu chỉ có ở Train.",
        "Câu chỉ có ở Train."
    ],
    "sentiment": [2, 2, 1, 2, 0, 0],
    "topic": [0, 1, 2, 0, 0, 0]
})

# Dữ liệu Validation
val_df = pd.DataFrame({
    "sentence": [
        "thầy dạy hay !",
        "Giáo trình tốt.",
        "WZJWZ456 nhiệt tình.",
        "Câu mới Validation."
    ],
    "sentiment": [0, 2, 2, 1],
    "topic": [0, 2, 0, 1]
})

# Dữ liệu Test
test_df = pd.DataFrame({
    "sentence": [
        "Thầy dạy hay",
        "Phòng học sạch !",
        "Câu chỉ có ở Test."
    ],
    "sentiment": [2, 1, 0],
    "topic": [0, 2, 0]
})

# Lưu bản sao để kiểm tra tính toàn vẹn
train_original = train_df.copy(deep=True)
val_original = val_df.copy(deep=True)
test_original = test_df.copy(deep=True)

result = remove_train_leakage(
    train_df=train_df,
    val_df=val_df,
    test_df=test_df,
    mask_id=True
)

# Test 1: Số dòng
assert result["statistics"]["original_rows"] == 6
assert result["statistics"]["removed_rows"] == 4
assert result["statistics"]["remaining_rows"] == 2
print("✅ Test 1: Số dòng PASS")

# Test 2: Removal rate
assert result["statistics"]["removal_rate_pct"] == 66.67
print("✅ Test 2: Removal rate PASS")

# Test 3: Các câu bị loại
expected_removed = {
    "thầy dạy hay",
    "giáo trình tốt",
    "phòng học sạch",
    "wzjwz id nhiệt tình"
}

actual_removed = set(
    result["removed_df"]["sentence"].apply(
        lambda x: normalize_for_leakage(x, mask_id=True)
    )
)

assert actual_removed == expected_removed
print("✅ Test 3: Các câu bị loại PASS")

# Test 4: Các câu còn lại
expected_remaining = {"câu chỉ có ở train"}

actual_remaining = set(
    result["train_clean"]["sentence"].apply(
        lambda x: normalize_for_leakage(x, mask_id=True)
    )
)

assert actual_remaining == expected_remaining
assert len(result["train_clean"]) == 2
print("✅ Test 4: Các câu còn lại PASS")

# Test 5: Không thay đổi dữ liệu gốc
pd.testing.assert_frame_equal(train_df, train_original)
pd.testing.assert_frame_equal(val_df, val_original)
pd.testing.assert_frame_equal(test_df, test_original)
print("✅ Test 5: Không thay đổi dữ liệu gốc PASS")

# Test 6: Kiểm tra metadata
assert result["protected_norms_count"] == 6
assert result["mask_id_used"] is True
print("✅ Test 6: Metadata PASS")

print("\n" + "=" * 60)
print("🎉 ALL BASIC TESTS PASSED")
print("=" * 60)


# ============================================================
# TEST remove_train_leakage - VALIDATION & EDGE CASES
# ============================================================
print("\n" + "=" * 60)
print("TEST remove_train_leakage - VALIDATION & EDGE CASES")
print("=" * 60)

# Test: Thiếu sentence trong Train
try:
    remove_train_leakage(
        train_df.drop(columns=["sentence"]), val_df, test_df
    )
    print("❌ FAIL | Thiếu sentence → Không raise ValueError")
except ValueError as e:
    if "sentence" in str(e):
        print(f"✅ PASS | Thiếu sentence → ValueError: {e}")
    else:
        print(f"⚠️ PARTIAL | Thiếu sentence → ValueError nhưng message sai: {e}")
except Exception as e:
    print(f"❌ FAIL | Thiếu sentence → Exception sai loại: {type(e).__name__}: {e}")

# Test: Thiếu sentiment trong Validation
try:
    remove_train_leakage(
        train_df, val_df.drop(columns=["sentiment"]), test_df
    )
    print("❌ FAIL | Thiếu sentiment → Không raise ValueError")
except ValueError as e:
    if "sentiment" in str(e):
        print(f"✅ PASS | Thiếu sentiment → ValueError: {e}")
    else:
        print(f"⚠️ PARTIAL | Thiếu sentiment → ValueError nhưng message sai: {e}")
except Exception as e:
    print(f"❌ FAIL | Thiếu sentiment → Exception sai loại: {type(e).__name__}: {e}")

# Test: Thiếu topic trong Test
try:
    remove_train_leakage(
        train_df, val_df, test_df.drop(columns=["topic"])
    )
    print("❌ FAIL | Thiếu topic → Không raise ValueError")
except ValueError as e:
    if "topic" in str(e):
        print(f"✅ PASS | Thiếu topic → ValueError: {e}")
    else:
        print(f"⚠️ PARTIAL | Thiếu topic → ValueError nhưng message sai: {e}")
except Exception as e:
    print(f"❌ FAIL | Thiếu topic → Exception sai loại: {type(e).__name__}: {e}")

# Test: DataFrame rỗng (cả ba tập rỗng, đủ cột)
empty = pd.DataFrame(columns=["sentence", "sentiment", "topic"])
result_empty = remove_train_leakage(empty, empty, empty)
assert result_empty["statistics"]["original_rows"] == 0
assert result_empty["statistics"]["removed_rows"] == 0
assert result_empty["statistics"]["remaining_rows"] == 0
assert result_empty["protected_norms_count"] == 0
print("✅ PASS | DataFrame rỗng (cả ba tập) → Chạy bình thường")

# Test: mask_id không phải bool (string) với DataFrame rỗng
try:
    remove_train_leakage(empty, empty, empty, mask_id="True")
    print("❌ FAIL | mask_id='True' (string) → Không raise TypeError")
except TypeError as e:
    if "mask_id must be bool" in str(e):
        print(f"✅ PASS | mask_id='True' → TypeError: {e}")
    else:
        print(f"⚠️ PARTIAL | mask_id='True' → TypeError nhưng message sai: {e}")
except Exception as e:
    print(f"❌ FAIL | mask_id='True' → Exception sai loại: {type(e).__name__}: {e}")

# Test: mask_id không phải bool (int) với DataFrame rỗng
try:
    remove_train_leakage(empty, empty, empty, mask_id=1)
    print("❌ FAIL | mask_id=1 (int) → Không raise TypeError")
except TypeError as e:
    if "mask_id must be bool" in str(e):
        print(f"✅ PASS | mask_id=1 → TypeError: {e}")
    else:
        print(f"⚠️ PARTIAL | mask_id=1 → TypeError nhưng message sai: {e}")
except Exception as e:
    print(f"❌ FAIL | mask_id=1 → Exception sai loại: {type(e).__name__}: {e}")

# Test: Train không có leakage (các câu Train độc lập)
train_no_leak = pd.DataFrame({
    "sentence": ["Câu độc lập 1", "Câu độc lập 2"],
    "sentiment": [2, 0],
    "topic": [0, 1]
})
val_no_leak = pd.DataFrame({
    "sentence": ["Câu Validation"],
    "sentiment": [1],
    "topic": [2]
})
test_no_leak = pd.DataFrame({
    "sentence": ["Câu Test"],
    "sentiment": [2],
    "topic": [0]
})
result_no_leak = remove_train_leakage(train_no_leak, val_no_leak, test_no_leak)
assert result_no_leak["statistics"]["removed_rows"] == 0
assert result_no_leak["statistics"]["remaining_rows"] == 2
print("✅ PASS | Train không có leakage → Không xóa dòng nào")

# Test: Train toàn leakage (mọi câu Train đều xuất hiện ở Val/Test)
train_full_leak = pd.DataFrame({
    "sentence": ["Trùng Val", "Trùng Test"],
    "sentiment": [2, 0],
    "topic": [0, 1]
})
val_full_leak = pd.DataFrame({
    "sentence": ["Trùng Val"],
    "sentiment": [1],
    "topic": [2]
})
test_full_leak = pd.DataFrame({
    "sentence": ["Trùng Test"],
    "sentiment": [2],
    "topic": [0]
})
result_full_leak = remove_train_leakage(train_full_leak, val_full_leak, test_full_leak)
assert result_full_leak["statistics"]["removed_rows"] == 2
assert result_full_leak["statistics"]["remaining_rows"] == 0
print("✅ PASS | Train toàn leakage → Train còn 0 dòng")

print("\n" + "=" * 60)
print("🎉 ALL VALIDATION & EDGE CASE TESTS PASSED")
print("=" * 60)