"""Test edge cases for analyze_internal_duplicates function."""
import pandas as pd
import sys
sys.path.insert(0, '/home/minduwcs/Workspace/GR2_Homework-and-Final/src')

from preprocessing.split import analyze_internal_duplicates


def make_df(sentences, sentiments, topics):
    """Helper to create a DataFrame with required columns."""
    return pd.DataFrame({
        "sentence": sentences,
        "sentiment": sentiments,
        "topic": topics,
    })


def test_internal_missing_sentence():
    """Test: Thiếu cột sentence -> ValueError"""
    print("\n=== Test: Thiếu cột sentence (analyze_internal_duplicates) ===")
    df = pd.DataFrame({"sentiment": [0, 1], "topic": [1, 2]})
    
    try:
        analyze_internal_duplicates(df)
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


def test_internal_mask_id_string_true():
    """Test: mask_id="True" (string) -> TypeError"""
    print("\n=== Test: mask_id='True' (string) (analyze_internal_duplicates) ===")
    df = make_df([], [], [])
    
    try:
        analyze_internal_duplicates(df, mask_id="True")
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


def test_internal_mask_id_int():
    """Test: mask_id=1 (int) -> TypeError"""
    print("\n=== Test: mask_id=1 (int) (analyze_internal_duplicates) ===")
    df = make_df([], [], [])
    
    try:
        analyze_internal_duplicates(df, mask_id=1)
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


def test_internal_empty_dataframe():
    """Test: DataFrame rỗng nhưng đủ cột -> Chạy bình thường"""
    print("\n=== Test: DataFrame rỗng, đủ cột (analyze_internal_duplicates) ===")
    df = make_df([], [], [])
    
    try:
        result = analyze_internal_duplicates(df)
        if result["total_rows"] == 0 and result["total_duplicates"] == 0:
            print("PASS: Empty DataFrame handled correctly")
            return True
        else:
            print(f"FAIL: Unexpected result - {result}")
            return False
    except Exception as e:
        print(f"FAIL: Exception raised - {type(e).__name__}: {e}")
        return False


def run_all_tests():
    """Run all test cases and report summary."""
    tests = [
        ("Thiếu sentence", test_internal_missing_sentence),
        ("mask_id='True' (string)", test_internal_mask_id_string_true),
        ("mask_id=1 (int)", test_internal_mask_id_int),
        ("DataFrame rỗng, đủ cột", test_internal_empty_dataframe),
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
    print("SUMMARY - analyze_internal_duplicates")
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