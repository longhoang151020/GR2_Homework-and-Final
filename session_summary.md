# TÓM TẮT TIẾN ĐỘ SESSION - UIT-VSFC EDA

**Ngày**: 2026-12-15  
**Project**: Sentiment Analysis UIT-VSFC (BiLSTM + PhoBERT)  
**Phase**: EDA Verification (Trục 3, 4, 5) - Đang thực hiện

---

## ✅ ĐÃ HOÀN THÀNH

### 1. Đọc & Phân tích EDA.ipynb gốc
- Hiểu rõ 5 trục vấn đề từ Captain
- Trục 1 & 2: **Đã xong** trong EDA (Cell 26, 31) - dedup, leakage, normalize_for_leakage()

### 2. Trục 3 - Cell 3A: PhoBERT Tokenizer Test
**Vị trí**: Sau Cell 15, trước markdown "Tổng kết EDA"

**Code đã chạy**:
```python
tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base")
tokens_person = tokenizer.tokenize("<person>")
segmented = underthesea.word_tokenize("cô giảng_viên dạy rất hay", format="text")
tokens_gv = tokenizer.tokenize(segmented)
```

**Kết quả quan trọng**:
| Input | Tokens | Note |
|-------|--------|------|
| `<person>` | `['per@@', 'son']` | 2 subword tiếng Anh vô nghĩa |
| `giảng_viên` | `['giảng_viên']` | **1 token duy nhất** - có sẵn trong vocab PhoBERT! |

**Kết luận**: `giảng_viên` **tận dụng pretrain embedding tối đa**, `<person>` thì KHÔNG.

### 3. Quyết định đã đồng thuận
| Vấn đề | Quyết định |
|--------|------------|
| `wzjwz*` → ? | `"giảng_viên"` (VN word, không OOV) |
| `doubledot` (::) | PhoBERT: giữ nguyên (ngữ pháp); BiLSTM: xóa |
| BiLSTM level | `word` (underthesea word_tokenize) |
| Truncate | Head + Tail (giữ vế sau "nhưng/tuy nhiên") |

---

## 🔄 ĐANG THỰC HIỆN - TRỤC 3 TIẾP THEO

### Cell 3B: Sample doubledot & colon* (Đang chờ Captain chạy)
**Mục đích**: 
- Xem 15 câu `doubledot` → xác nhận là dấu hai chấm ngữ pháp
- Xem 15 câu `colon*` → kiểm tra mapping cảm xúc

**Pseudocode đã gửi**: Lọc `str.contains(r':{2,}')` và `str.contains(r'\bcolon[a-z]+\b')`, in 15 sample each.

---

## 📋 KẾ HOẠCH CÒN LẠI (EDA Verification)

### Trục 3 (Preprocessing Bias)
| Cell | Nội dung | Status |
|------|----------|--------|
| 3A | PhoBERT tokenizer test | ✅ Done |
| 3B | Sample doubledot & colon* | ⏳ Đang làm |
| 3C | Ablation clean_phobert vs clean_bilstm trên val | ⏳ Chờ |

### Trục 4 (Phân phối & Spurious Correlation)
| Cell | Nội dung |
|------|----------|
| 4A | Boxplot độ dài theo sentiment (0,1,2) |
| 4B | Boxplot độ dài theo topic (0,1,2,3) |
| 4C | Sample 13 câu positive/facility + positive/training_program |
| 4D | TF-IDF / Log-odds ratio per sentiment (underthesea + stopwords VN) |
| 4E | Histogram zoom [0, 60] |

### Trục 5 (Tính hợp lệ kết luận)
| Cell | Nội dung |
|------|----------|
| 5A | Noise check trên val_df & test_df (uppercase, emoji, wzjwz, colon, doubledot) |
| 5B | Variance Macro F1 bootstrap 1000 lần (quantify risk 73 neutral samples) |

---

## 🎯 NEXT STEP

1. Captain chạy **Cell 3B** → gửi output
2. Tôi review → pseudocode **Cell 3C** (ablation)
3. Tiếp tục Trục 4, 5 lần lượt

---

## 📁 FILES THAM CHIẾU
- `src/preprocessing/EDA.ipynb` - Notebook chính (đang thêm cells)
- `eda_critique_plan.md` - Kế hoạch chi tiết 5 trục


## 2026-12-18 - Hoàn thành Preprocessing: Data Leakage

### 1. Công việc hoàn thành

Hoàn thành `src/preprocessing/split.py` với các chức năng:

- `normalize_for_leakage()`: Chuẩn hóa câu phục vụ phát hiện leakage.
- `analyze_internal_duplicates()`: Phân tích câu trùng lặp bên trong từng tập dữ liệu.
- `analyze_cross_set_leakage()`: Phân tích leakage giữa Train, Validation và Test.
- `remove_train_leakage()`: Loại bỏ các dòng leakage khỏi Train.

### 2. Nguyên tắc xử lý dữ liệu

- Thứ tự ưu tiên: Test → Validation → Train.
- Sử dụng Exact Match sau chuẩn hóa.
- Hỗ trợ chuẩn hóa ID ẩn danh thông qua `mask_id`.
- Ghi nhận riêng các trường hợp xung đột sentiment và topic.
- Chỉ loại bỏ dữ liệu trùng khỏi Train.
- Không chỉnh sửa dữ liệu gốc hoặc xóa dữ liệu Validation/Test.

### 3. Kiểm thử

- `analyze_internal_duplicates()`: Các test đã PASS.
- `analyze_cross_set_leakage()`: 9 sub-tests PASS.
- `remove_train_leakage()`: 6 basic tests và 8 validation/edge-case tests PASS.
- Kiểm tra tính toàn vẹn dữ liệu đầu vào: PASS.
- Kiểm tra DataFrame rỗng và kiểu dữ liệu `mask_id`: PASS.

Đã sửa expected value của `protected_norms_count` từ 5 thành 6 theo kết quả tính toán tập hợp.

### 4. Thay đổi cấu trúc

- Đổi tên `src/preprocessing/tokenize.py` thành `src/preprocessing/vn_tokenize.py` để tránh trùng tên và làm rõ chức năng.
- Bổ sung `src/preprocessing/main.py`.
- Bổ sung các file kiểm thử edge cases.

### 5. Trạng thái hiện tại

- EDA: Hoàn thành.
- Text cleaning: Hoàn thành.
- Vietnamese tokenization: Hoàn thành.
- Data leakage analysis and removal: Hoàn thành.
- Tiếp theo: Triển khai `src/datasets.py` cho BiLSTM và PhoBERT.

### 6. Ghi chú

Chưa triển khai Dataset, DataLoader hoặc chuyển đổi dữ liệu đầu vào cho mô hình trong phiên này.
