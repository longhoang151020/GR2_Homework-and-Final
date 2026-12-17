"""Test edge cases for analyze_cross_set_leakage function."""
import pandas as pd
import sys
sys.path.insert(0, '/home/minduwcs/Workspace/GR2_Homework-and-Final/src')

from preprocessing.split import analyze_cross_set_leakage


def make_df(sentences, sentiments, topics):
    """Helper to create a DataFrame with required columns."""
    return pd.DataFrame({
        "sentence": sentences,
        "sentiment": sentiments,
        "topic": topics,
    })


def test_analyze_missing_sentence_train():
    """Test: Thiếu cột sentence trong Train -> ValueError"""
    print("\n=== Test: Thiếu cột sentence trong Train (analyze_cross_set_leakage) ===")
    train_df = pd.DataFrame({"sentiment": [0, 1], "topic": [1, 2]})
    val_df = make_df(["a", "b"], [0, 1], [1, 2])
    test_df = make_df(["c", "d"], [0, 1], [1, 2])
    
    try:
        analyze_cross_set_leakage(train_df, val_df, test_df)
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


def test_analyze_mask_id_string_true():
    """Test: mask_id="True" (string) với DataFrame rỗng -> TypeError"""
    print("\n=== Test: mask_id='True' (string) (analyze_cross_set_leakage) ===")
    train_df = make_df([], [], [])
    val_df = make_df([], [], [])
    test_df = make_df([], [], [])
    
    try:
        analyze_cross_set_leakage(train_df, val_df, test_df, mask_id="True")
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


def test_analyze_mask_id_int():
    """Test: mask_id=1 (int) với DataFrame rỗng -> TypeError"""
    print("\n=== Test: mask_id=1 (int) (analyze_cross_set_leakage) ===")
    train_df = make_df([], [], [])
    val_df = make_df([], [], [])
    test_df = make_df([], [], [])
    
    try:
        analyze_cross_set_leakage(train_df, val_df, test_df, mask_id=1)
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


def test_analyze_empty_dataframes():
    """Test: DataFrame rỗng, cả 3 tập rỗng nhưng đủ cột -> Chạy bình thường"""
    print("\n=== Test: DataFrame rỗng, đủ cột (analyze_cross_set_leakage) ===")
    train_df = make_df([], [], [])
    val_df = make_df([], [], [])
    test_df = make_df([], [], [])
    
    try:
        result = analyze_cross_set_leakage(train_df, val_df, test_df)
        if result["leaked_rows"]["val"] == 0 and result["leaked_rows"]["test"] == 0:
            print("PASS: Empty DataFrames handled correctly")
            return True
        else:
            print(f"FAIL: Unexpected result - {result['leaked_rows']}")
            return False
    except Exception as e:
        print(f"FAIL: Exception raised - {type(e).__name__}: {e}")
        return False


def run_all_tests():
    """Run all test cases and report summary."""
    tests = [
        ("Thiếu sentence (Train)", test_analyze_missing_sentence_train),
        ("mask_id='True' (string)", test_analyze_mask_id_string_true),
        ("mask_id=1 (int)", test_analyze_mask_id_int),
        ("DataFrame rỗng, đủ cột", test_analyze_empty_dataframes),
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
    print("SUMMARY - analyze_cross_set_leakage")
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