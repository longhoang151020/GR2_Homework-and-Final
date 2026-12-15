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