"""
Module tokenization cho BiLSTM và PhoBERT.
Chứa: segment_text, build_vocabulary, tokenize_bilstm, tokenize_phobert
"""
import underthesea
from typing import List
from collections import Counter
from typing import List, Dict
from transformers import AutoTokenizer

def segment_text(text: str) -> List[str]:
    """
    Phân đoạn câu tiếng Việt thành danh sách từ (word segmentation).
    Args:
        text: Câu đầu vào (str)
    Returns:
        Danh sách các từ đã phân đoạn (list[str]).
        Từ ghép nhiều âm tiết được nối bằng dấu _.
    Raises:
        TypeError: Nếu text không phải str.
    """
    # Kiểm tra kiểu dữ liệu
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")
    
    # Xử lý chuỗi rỗng
    if text.strip() == "":
        return []
    
    # Phân đoạn bằng underthesea
    segmented_text = underthesea.word_tokenize(text, format="text")
    
    # Tách thành list
    tokens = segmented_text.split()
    return tokens


# Placeholder cho các hàm sau
def build_vocabulary(train_texts: List[str], min_freq: int = 1):
    """Xây dựng vocabulary từ train texts. <PAD>=0, <UNK>=1."""
    raise NotImplementedError

def tokenize_bilstm(text: str, vocab: dict) -> List[int]:
    """Chuyển câu thành list token IDs theo BiLSTM vocab."""
    raise NotImplementedError

def tokenize_phobert(text: str, tokenizer):
    """Tokenization cho PhoBERT. Trả về input_ids, attention_mask."""
    raise NotImplementedError

def build_vocabulary(train_texts: List[str], min_freq: int = 1) -> Dict[str, int]:
    """Xây dựng vocabulary từ train cho BiLSTM.
    Args:
        train_texts: Danh sách câu huấn luyện (list[str])
        min_freq: Tần suất tối thiểu để giữ từ trong vocab
    Returns:
        vocab: dict mapping từ -> index (0: <PAD>, 1: <UNK>)
    """
    # Kiểm tra kiểu dữ liệu
    if not isinstance(train_texts, list):
        raise TypeError(f"train_texts must be list, got {type(train_texts).__name__}")
    
    if not isinstance(min_freq, int) or isinstance(min_freq, bool):
        raise TypeError(f"min_freq must be int, got {type(min_freq).__name__}")
    
    # Kiểm tra giá trị
    if min_freq < 1:
        raise ValueError(f"min_freq must be >= 1, got {min_freq}")

    # Tạo bộ đếm từ
    word_counts = Counter()

    # Đếm token
    for text in train_texts:
        tokens = segment_text(text)
        for token in tokens:
            word_counts[token] += 1
    
    # Tạo vocab với token đặc biệt
    vocab = {"<PAD>": 0, "<UNK>": 1}
    next_id = 2
    
    # Lọc và sắp xếp
    filtered = [(token, count) for token, count in word_counts.items() if count >= min_freq]
    filtered.sort(key=lambda x: (-x[1], x[0]))  # Giảm dần theo tần suất, tăng dần theo từ

    # Gán ID
    for token, count in filtered:
        vocab[token] = next_id
        next_id += 1
    return vocab

def tokenize_bilstm(text: str, vocab: Dict[str, int]) -> List[int]:
    """
    Chuyển câu thành list token IDs theo BiLSTM vocab
    Args:
        text: Câu tiếng Việt đầu vào (str)
        vocab: Dictionary ánh xạ token -> ID (phải có <PAD>=0, <UNK>=1
    Returns:
        Danh sách Token IDs (list[int]). Token không có trong vocab -> ID 1 (<UNK>)
    Raises:
        TypeError: Nếu text không phải str hoặc vocab không phải dict
        ValueError: Nếu vocab không có <PAD> hoặc <UNK> với ID đúng
    """
    # VIỆC 1: Kiểm tra đầu vào
    if not isinstance(text, str):
        raise TypeError(f"Expected str for text, got {type(text).__name__}")
    
    if not isinstance(vocab, dict):
        raise TypeError(f"Expected dict for vocab, got {type(vocab).__name__}")
    
    if vocab.get("<PAD>") != 0:
        raise ValueError("Vocab must have <PAD> with ID 0")
    
    if vocab.get("<UNK>") != 1:
        raise ValueError("Vocab must have <UNK> with ID 1")
    
    # Xử lý chuỗi rỗng
    if text.strip() == "":
        return []
    # Phân đoạn câu
    tokens = segment_text(text)

    # Lấy ID của UNK
    unk_id = vocab["<UNK>"]

    # Chuyển token thành ID
    token_ids = []
    for token in tokens:
        token_id = vocab.get(token, unk_id)
        token_ids.append(token_id)
    return token_ids

def tokenize_phobert(text: str, tokenizer) -> Dict[str, List[int]]:
    """
    Tokenization cho PhoBERT sử dụng pretrained tokenizer.
    Tái sử dụng segment_text() để đồng nhất Word Segmentation.
    Args:
        text: Câu tiếng Việt đã được làm sạch (str)
        tokenizer: Pretrained tokenizer từ vinai/phobert-base (có method encode)
    Returns:
        Dict chứa:
            - "input_ids": List[int] - ID của các token (có special tokens)
            - "attention_mask": List[int] - 1 cho token thực, 0 cho padding
    Raises:
        TypeError: Nếu text không phải str hoặc tokenizer không hợp lệ
    """
    # Kiểm tra đầu vào
    if not isinstance(text, str):
        raise TypeError(f"Expected str for text, got {type(text).__name__}")
    
    # Kiểm tra tokenizer hợp lệ: phải callable (có __call__)
    if not callable(tokenizer):
        raise TypeError("Invalid tokenizer: must be callable (HuggingFace tokenizer)")
    
    # Xử lý chuỗi rỗng
    if text.strip() == "":
        return {"input_ids": [], "attention_mask": []}
    
    # Word Segmentation
    tokens = segment_text(text)
    
    # Ghép token thành văn bản
    segmented_text = " ".join(tokens)
    
    # Tokenization bằng PhoBERT pretrained tokenizer
    # add_special_tokens=True: thêm <s> (ID=0) và </s> (ID=2)
    # return_tensors=None: trả về list Python thay vì tensor
    encoded = tokenizer(
    segmented_text,
    add_special_tokens=True,
    return_tensors=None
    )
    return {
    "input_ids": encoded["input_ids"],
    "attention_mask": encoded["attention_mask"]
    }

if __name__ == "__main__":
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