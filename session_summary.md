# TÓM TẮT TIẾN ĐỘ SESSION - UIT-VSFC EDA

**Ngày**: 2026-12-18
**Project**: Sentiment Analysis UIT-VSFC (BiLSTM + PhoBERT)
**Phase**: Model Development Complete - Pipeline End-to-End

---

## ✅ ĐÃ HOÀN THÀNH (Phiên làm việc 2026-12-18)

### 1. Xây dựng Pipeline Hoàn Chỉnh (7 Chặng)

| Chặng | File(s) | Nội dung chính | Status |
|-------|---------|----------------|--------|
| **1. Dataset** | `src/datasets.py` | BiLSTMDataset & PhoBERTDataset, validation đầy đủ (columns, missing, label domains, index validation int/numpy.int64, loại bool) | ✅ PASS |
| **2. Collator** | `src/collators.py` | BiLSTMCollator (pad=0), PhoBERTCollator (pad_token_id=1), dynamic padding, attention_mask, factory function | ✅ PASS |
| **3. BiLSTM Model** | `src/models/bilstm.py` | Embedding(256) → BiLSTM(2 layers, bidirectional, hidden=256) → Shared repr(512) → 2 Heads (Sentiment 3, Topic 4), ~3.9M params | ✅ PASS |
| **4. PhoBERT Model** | `src/models/phobert.py` | Load vinai/phobert-base (use_fast=False), 3 pooling (cls/mean/max), freeze_encoder + gradual unfreeze, ~135M params | ✅ PASS |
| **5. Training** | `src/train.py` | Full pipeline: config YAML, DataLoader, Model, Optimizer (AdamW, 2 LR groups cho PhoBERT), Scheduler, Loss (λₛLₛ+λₜLₜ), checkpoint save/load, early stopping, history tracking | ✅ PASS |
| **6. Evaluation** | `src/evaluate.py` | Metrics (Acc, Macro F1/P/R per-class), Confusion matrix, Classification report, Plotting (CM, history curves), Save results to JSON/PNG | ✅ PASS |
| **7. Config & Results** | `configs/bilstm.yaml`, `configs/phobert.yaml` | 2 configs riêng (BiLSTM: epochs=30, LR=1e-3; PhoBERT: epochs=10, encoder_LR=2e-6, head_LR=2e-5), Results structure tự tạo (checkpoints/, figures/, tables/, logs/) | ✅ PASS |

### 2. Kiểm Tra Toàn Bộ (All 7 Stages PASS)

| Stage | Kết quả | Bằng chứng chính |
|-------|---------|------------------|
| 1. Data & EDA | PASS | 11426/1583/3166 samples, 0 missing, labels valid, 0 cross-set leakage |
| 2. Preprocessing | PASS | Tất cả functions + edge cases tested (clean, tokenize, split, leakage removal) |
| 3. Dataset & Collator | PASS | Output format đúng, dynamic padding, attention_mask, index validation |
| 4. Models | PASS | Forward, gradients, pooling strategies, freeze/unfreeze all work |
| 5. Training | PASS | 2 epochs BiLSTM: Val Loss 0.696→0.648, checkpoint save/load verified |
| 6. Evaluation | PASS | Test: Sentiment Acc 89.1%, Topic Acc 86.8%, plots saved |
| 7. Integration | PASS | End-to-end 2 epochs + eval + checkpoint cycle hoàn toàn chạy được |

### 3. Kết Quả Model BiLSTM (Checkpoint Epoch 2)

| Task | Accuracy | Macro F1 | Note |
|------|----------|----------|------|
| **Sentiment** (3 classes) | **89.10%** | 67.32% | Neutral thấp (18.96%) do ít sample (167) |
| **Topic** (4 classes) | **86.83%** | 74.49% | Others thấp (41.60%) do ít sample (159) |

### 4. Git Commits (7 commits pushed to origin/Duwcs/Pre-Eda)

| Commit | Hash | Message |
|--------|------|---------|
| 1 | `68088a73` | Chặng 2: Collators |
| 2 | `7894e3ed` | Chặng 1: Datasets |
| 3 | `6b8ba21e` | Chặng 3: BiLSTM Model |
| 4 | `c1a29c3c` | Chặng 4: PhoBERT Model |
| 5 | `ec492001` | Chặng 5: Training Pipeline |
| 6 | `abab7430` | Chặng 6: Evaluation Script |
| 7 | `41c09767` | Chặng 6-7: Configs & Results |

### 5. Cấu Trúc Kết Quả Tự Động

```
results/
├── checkpoints/
│   ├── bilstm/ (bilstm_best.pt, bilstm_latest.pt)
│   └── phobert/
├── figures/ (confusion matrices, training history)
├── tables/ (metrics JSON, classification reports)
└── logs/ (config YAML, history JSON, summary)
```

---

## 📋 LỊCH SỬ PHIÊN TRƯỚC (2026-12-15 → 2026-12-17)

### EDA Verification (Trục 1-5)
- ✅ Trục 1 & 2: Dedup, leakage, normalize_for_leakage() - Done
- ✅ Trục 3A: PhoBERT tokenizer test - `giảng_viên` 1 token, `<person>` 2 subword vô nghĩa
- ✅ Quyết định: `wzjwz*` → `giảng_viên`, `doubledot` PhoBERT giữ/BiLSTM xóa, BiLSTM level=word, Truncate Head+Tail

### Preprocessing (Hoàn thành trước phiên này)
- `src/preprocessing/split.py`: normalize_for_leakage, analyze_internal_duplicates, analyze_cross_set_leakage, remove_train_leakage
- `src/preprocessing/vn_tokenize.py`: segment_text, build_vocabulary, tokenize_bilstm, tokenize_phobert
- Test coverage: 100% functions + edge cases

---

## 🎯 NEXT STEPS (Khi có GPU)

1. **Train đầy đủ BiLSTM**: `device: "cuda"` trong configs/bilstm.yaml → 30 epochs
2. **Train đầy đủ PhoBERT**: `device: "cuda"` trong configs/phobert.yaml → 10 epochs
3. **So sánh 2 models**: Metrics, confusion matrices, training curves
4. **Error analysis**: Neutral sentiment, Others topic - cần augment/data balancing
5. **Hyperparameter tuning**: Loss weights, LR, pooling strategy, max_len

---

## 📁 FILES THAM CHIẾU MỚI
- `src/datasets.py`, `src/collators.py`, `src/models/bilstm.py`, `src/models/phobert.py`
- `src/train.py`, `src/evaluate.py`
- `configs/bilstm.yaml`, `configs/phobert.yaml`
- `results/checkpoints/bilstm/bilstm_best.pt` (epoch 2, val_loss=0.6477)

---

## ⚠️ LƯU Ý QUAN TRỌNG
- **Môi trường hiện tại**: CPU only (CUDA not available) - BiLSTM ~35s/epoch, PhoBERT ~5-10p/epoch
- **Để chạy GPU**: Chỉ cần đổi `"device": "cuda"` trong configs/*.yaml
- **Class imbalance**: Neutral (sentiment) và Others (topic) có F1 thấp do support ít → cân nhắc weighted loss hoặc oversampling

## Ablation Study: Multi-task Learning

### 1. Mục tiêu

Đánh giá ảnh hưởng của Multi-task Learning đối với hai nhiệm vụ:
- Sentiment Classification: 3 classes.
- Topic Classification: 4 classes.

So sánh PhoBERT Multi-task với hai mô hình Single-task.

### 2. Thiết kế thực nghiệm

| Experiment | Task Mode | Model |
|---|---|---|
| Baseline | Multi-task | PhoBERT |
| Experiment 1 | Sentiment-only | PhoBERT |
| Experiment 2 | Topic-only | PhoBERT |

Các yếu tố được giữ cố định:
- Dataset và preprocessing.
- Train/Validation split.
- Pretrained model: vinai/phobert-base.
- Random seed: 42.
- Pooling: CLS.
- Max sequence length: 256.
- Batch size: 8.
- Gradient accumulation: 2.
- Mixed precision: FP16.
- Encoder learning rate: 2e-6.
- Head learning rate: 2e-5.
- Weight decay: 0.01.
- Dropout: 0.1.

Single-task chỉ tính loss trên task tương ứng.
Multi-task sử dụng weighted sum loss.

Early stopping theo validation loss của task đang huấn luyện.

### 3. Validation Results

| Metric | Multi-task | Sentiment-only | Topic-only |
|---|---:|---:|---:|
| Validation Loss | 0.5386 | 0.2337 | 0.3318 |
| Sentiment Macro F1 | 0.8461 | 0.8228 | N/A |
| Topic Macro F1 | 0.7968 | N/A | 0.7930 |
| Best Epoch | 8 | 4 | 4 |

Validation samples: 1,583.

### 4. Phân tích

Multi-task Learning đạt kết quả cao hơn Single-task trên cả hai nhiệm vụ:

- Sentiment Macro F1 tăng 2.33 percentage points.
- Topic Macro F1 tăng 0.38 percentage points.

Kết quả cho thấy Multi-task Learning có lợi thế trong thực nghiệm này, đặc biệt đối với Sentiment Classification.

Chưa quan sát thấy Negative Transfer trên hai chỉ số Macro F1 được đánh giá.

### 5. Hạn chế thực nghiệm

- Baseline Multi-task hoàn thành 10 epochs.
- Hai thí nghiệm Single-task chỉ chạy được 7/10 epochs.
- Quá trình Single-task bị gián đoạn bởi lỗi Provider API, không phải Early Stopping.
- Best checkpoint của cả hai Single-task được ghi nhận tại epoch 4.
- Vì vậy, kết quả Single-task được sử dụng để so sánh dựa trên best checkpoint hiện có, nhưng quá trình huấn luyện chưa hoàn tất theo cấu hình ban đầu.
- Chỉ sử dụng Validation Set để so sánh Ablation.
- Test Set không được sử dụng để lựa chọn mô hình hoặc điều chỉnh hyperparameters.

### 6. Validation Artifacts

Các file metrics được lưu tại `results/tables/`:

- `phobert_multitask_validation_metrics.json`
- `phobert_sentiment_validation_metrics.json`
- `phobert_topic_validation_metrics.json`

Checkpoints:

- `results/checkpoints/phobert/phobert_best.pt`
- `results/checkpoints/phobert/sentiment/phobert_best.pt`
- `results/checkpoints/phobert/topic/phobert_best.pt`

### 7. Kết luận

Trong phạm vi thực nghiệm hiện tại, PhoBERT Multi-task đạt Macro F1 cao hơn hai mô hình Single-task trên cả Sentiment và Topic Classification.

Kết quả ủng hộ việc sử dụng Multi-task Learning cho bài toán phân loại đồng thời cảm xúc và chủ đề trên UIT-VSFC. Tuy nhiên, cần lưu ý giới hạn về thời gian huấn luyện của hai thí nghiệm Single-task khi diễn giải kết quả.