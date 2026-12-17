"""Test edge cases for remove_train_leakage and related functions."""
import pandas as pd
import sys
sys.path.insert(0, '/home/minduwcs/Workspace/GR2_Homework-and-Final/src')

from preprocessing.split import (
    normalize_for_leakage,
    analyze_internal_duplicates,
    analyze_cross_set_leakage,
    remove_train_leakage,
)


def make_df(sentences, sentiments, topics):
    """Helper to create a DataFrame with required columns."""
    return pd.DataFrame({
        "sentence": sentences,
        "sentiment": sentiments,
        "topic": topics,
    })


def test_missing_sentence_train():
    """Test 1: Thiếu cột sentence trong Train -> ValueError"""
    print("\n=== Test 1: Thiếu cột sentence trong Train ===")
    train_df = pd.DataFrame({"sentiment": [0, 1], "topic": [1, 2]})
    val_df = make_df(["a", "b"], [0, 1], [1, 2])
    test_df = make_df(["c", "d"], [0, 1], [1, 2])
    
    try:
        remove_train_leakage(train_df, val_df, test_df)
        print("FAIL: Expected ValueError but no exception raised")
        return False
    except ValueError as e:
        if "sentence" in str(e):
            print(f"PASS: ValueError raised - {e}")
            return True
        else:
            print(f"FAIL: Wrong ValueError message - {e}")
            return False
    except Exception as e:
        print(f"FAIL: Wrong exception type - {type(e).__name__}: {e}")
        return False


def test_missing_sentiment_val():
    """Test 2: Thiếu cột sentiment trong Validation -> ValueError"""
    print("\n=== Test 2: Thiếu cột sentiment trong Validation ===")
    train_df = make_df(["a", "b"], [0, 1], [1, 2])
    val_df = pd.DataFrame({"sentence": ["x", "y"], "topic": [1, 2]})
    test_df = make_df(["c", "d"], [0, 1], [1, 2])
    
    try:
        remove_train_leakage(train_df, val_df, test_df)
        print("FAIL: Expected ValueError but no exception raised")
        return False
    except ValueError as e:
        if "sentiment" in str(e):
            print(f"PASS: ValueError raised - {e}")
            return True
        else:
            print(f"FAIL: Wrong ValueError message - {e}")
            return False
    except Exception as e:
        print(f"FAIL: Wrong exception type - {type(e).__name__}: {e}")
        return False


def test_missing_topic_test():
    """Test 3: Thiếu cột topic trong Test -> ValueError"""
    print("\n=== Test 3: Thiếu cột topic trong Test ===")
    train_df = make_df(["a", "b"], [0, 1], [1, 2])
    val_df = make_df(["x", "y"], [0, 1], [1, 2])
    test_df = pd.DataFrame({"sentence": ["c", "d"], "sentiment": [0, 1]})
    
    try:
        remove_train_leakage(train_df, val_df, test_df)
        print("FAIL: Expected ValueError but no exception raised")
        return False
    except ValueError as e:
        if "topic" in str(e):
            print(f"PASS: ValueError raised - {e}")
            return True
        else:
            print(f"FAIL: Wrong ValueError message - {e}")
            return False
    except Exception as e:
        print(f"FAIL: Wrong exception type - {type(e).__name__}: {e}")
        return False


def test_empty_dataframes():
    """Test 4: DataFrame rỗng, cả 3 tập rỗng nhưng đủ cột -> Chạy bình thường"""
    print("\n=== Test 4: DataFrame rỗng, đủ cột ===")
    train_df = make_df([], [], [])
    val_df = make_df([], [], [])
    test_df = make_df([], [], [])
    
    try:
        result = remove_train_leakage(train_df, val_df, test_df)
        if result["train_clean"].empty and result["removed_df"].empty:
            print("PASS: Empty DataFrames handled correctly")
            return True
        else:
            print(f"FAIL: Unexpected result - train_clean: {len(result['train_clean'])}, removed: {len(result['removed_df'])}")
            return False
    except Exception as e:
        print(f"FAIL: Exception raised - {type(e).__name__}: {e}")
        return False


def test_mask_id_string_true():
    """Test 5: mask_id="True" (string) với DataFrame rỗng -> TypeError"""
    print("\n=== Test 5: mask_id='True' (string) ===")
    train_df = make_df([], [], [])
    val_df = make_df([], [], [])
    test_df = make_df([], [], [])
    
    try:
        remove_train_leakage(train_df, val_df, test_df, mask_id="True")
        print("FAIL: Expected TypeError but no exception raised")
        return False
    except TypeError as e:
        if "mask_id must be bool" in str(e):
            print(f"PASS: TypeError raised - {e}")
            return True
        else:
            print(f"FAIL: Wrong TypeError message - {e}")
            return False
    except Exception as e:
        print(f"FAIL: Wrong exception type - {type(e).__name__}: {e}")
        return False


def test_mask_id_int():
    """Test 6: mask_id=1 (int) với DataFrame rỗng -> TypeError"""
    print("\n=== Test 6: mask_id=1 (int) ===")
    train_df = make_df([], [], [])
    val_df = make_df([], [], [])
    test_df = make_df([], [], [])
    
    try:
        remove_train_leakage(train_df, val_df, test_df, mask_id=1)
        print("FAIL: Expected TypeError but no exception raised")
        return False
    except TypeError as e:
        if "mask_id must be bool" in str(e):
            print(f"PASS: TypeError raised - {e}")
            return True
        else:
            print(f"FAIL: Wrong TypeError message - {e}")
            return False
    except Exception as e:
        print(f"FAIL: Wrong exception type - {type(e).__name__}: {e}")
        return False


def test_no_leakage():
    """Test 7: Train không có leakage - Các câu Train độc lập -> Không xóa dòng nào"""
    print("\n=== Test 7: Train không có leakage ===")
    train_df = make_df(["câu train 1", "câu train 2", "câu train 3"], [0, 1, 2], [1, 2, 1])
    val_df = make_df(["câu val 1", "câu val 2"], [0, 1], [1, 2])
    test_df = make_df(["câu test 1", "câu test 2"], [1, 2], [2, 1])
    
    try:
        result = remove_train_leakage(train_df, val_df, test_df)
        if len(result["train_clean"]) == 3 and len(result["removed_df"]) == 0:
            print(f"PASS: No rows removed - train_clean: {len(result['train_clean'])}, removed: {len(result['removed_df'])}")
            return True
        else:
            print(f"FAIL: Unexpected removal - train_clean: {len(result['train_clean'])}, removed: {len(result['removed_df'])}")
            return False
    except Exception as e:
        print(f"FAIL: Exception raised - {type(e).__name__}: {e}")
        return False


def test_full_leakage():
    """Test 8: Train toàn leakage - Mọi câu Train đều xuất hiện ở Val/Test -> Train còn 0 dòng"""
    print("\n=== Test 8: Train toàn leakage ===")
    # Train sentences also appear in val and test
    train_df = make_df(["câu chung 1", "câu chung 2"], [0, 1], [1, 2])
    val_df = make_df(["câu chung 1"], [0], [1])
    test_df = make_df(["câu chung 2"], [1], [2])
    
    try:
        result = remove_train_leakage(train_df, val_df, test_df)
        if len(result["train_clean"]) == 0 and len(result["removed_df"]) == 2:
            print(f"PASS: All train rows removed - train_clean: {len(result['train_clean'])}, removed: {len(result['removed_df'])}")
            return True
        else:
            print(f"FAIL: Unexpected result - train_clean: {len(result['train_clean'])}, removed: {len(result['removed_df'])}")
            return False
    except Exception as e:
        print(f"FAIL: Exception raised - {type(e).__name__}: {e}")
        return False


def run_all_tests():
    """Run all test cases and report summary."""
    tests = [
        ("Thiếu sentence (Train)", test_missing_sentence_train),
        ("Thiếu sentiment (Val)", test_missing_sentiment_val),
        ("Thiếu topic (Test)", test_missing_topic_test),
        ("DataFrame rỗng, đủ cột", test_empty_dataframes),
        ("mask_id='True' (string)", test_mask_id_string_true),
        ("mask_id=1 (int)", test_mask_id_int),
        ("Train không leakage", test_no_leakage),
        ("Train toàn leakage", test_full_leakage),
    ]
    
    results = []
    for name, test_fn in tests:
        try:
            result = test_fn()
            results.append((name, result))
        except Exception as e:
            print(f"ERROR in {name}: {type(e).__name__}: {e}")
            results.append((name, False))
    
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    passed = 0
    for name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"  {status}: {name}")
        if result:
            passed += 1
    print(f"\nTotal: {passed}/{len(results)} passed")
    
    return passed == len(results)


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)