import re
def clean_text(text: str) -> str:
    """
    Chuẩn hóa khoảng trắng trong câu.
    Args:
        text (str): câu đầu vào.
    Returns:
        str: câu đã chuẩn hóa.
    """
    # Kiểm tra kiểu dữ liệu
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")
    
    # Loại bỏ khoảng trắng thừa ở đầu và cuối câu
    results = text.strip()

    # Gộp nhiều khoảng trắng liên tiếp thành một khoảng trắng duy nhất
    results = re.sub(r'\s+', ' ', results)
    return results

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