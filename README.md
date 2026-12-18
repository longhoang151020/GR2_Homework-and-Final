# UIT-VSFC Sentiment Analysis - BiLSTM & PhoBERT Multi-task Learning

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15+-red.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.40+-yellow.svg)](https://huggingface.co/docs/transformers)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Multi-task Sentiment & Topic Classification** trên tập dữ liệu UIT-VSFC (Vietnamese Students' Feedback Corpus) sử dụng BiLSTM và PhoBERT.

---

## 📋 Tổng Quan

Dự án xây dựng pipeline hoàn chỉnh cho bài toán **Multi-task Learning** với 2 nhiệm vụ:
- **Sentiment Classification**: 3 classes (Negative=0, Neutral=1, Positive=2)
- **Topic Classification**: 4 classes (Facilities=0, Training Program=1, Lecturer=2, Others=3)

Hai kiến trúc được triển khai và so sánh:
| Model | Kiến Thức | Parameters | Đặc Điểm |
|-------|-----------|------------|----------|
| **BiLSTM** | From scratch | ~3.9M | Embedding → BiLSTM → 2 Heads |
| **PhoBERT** | Pre-trained (vinai/phobert-base) | ~135M | Fine-tune encoder + 2 Heads |

---

## 🏗️ Kiến Trúc Hệ Thống

```
src/
├── datasets.py           # Dataset classes (BiLSTMDataset, PhoBERTDataset)
├── collators.py          # Dynamic padding collators
├── models/
│   ├── bilstm.py         # BiLSTM multi-task model
│   └── phobert.py        # PhoBERT multi-task model
├── train.py              # Training pipeline
├── evaluate.py           # Evaluation & metrics
└── preprocessing/
    ├── vn_tokenize.py    # Vietnamese tokenization (underthesea + vocab)
    ├── clean.py          # Text cleaning
    └── split.py          # Data leakage detection & removal
```

### Model Architectures

**BiLSTM:**
```
Input IDs → Embedding(256) → BiLSTM(2 layers, bidirectional, hidden=256)
                                          ↓
                              Shared Representation (512 = 256×2)
                              ↙                       ↘
                    Sentiment Head(3)           Topic Head(4)
```

**PhoBERT:**
```
Input IDs + Attention Mask → PhoBERT Encoder (12 layers, hidden=768)
                                        ↓
                              Pooling (CLS/Mean/Max)
                                        ↓
                              Shared Representation (768)
                              ↙                       ↘
                    Sentiment Head(3)           Topic Head(4)
```

---

## 📊 Dữ Liệu - UIT-VSFC

| Split | Samples | Sentiment Distribution | Topic Distribution |
|-------|---------|------------------------|-------------------|
| Train | 11,426  | Neg: 5,325, Neu: 458, Pos: 5,643 | Fac: 8,166, TP: 2,201, Lec: 497, Oth: 562 |
| Val   | 1,583   | Balanced               | Balanced          |
| Test  | 3,166   | Balanced               | Balanced          |

**Preprocessing Applied:**
- Vietnamese word segmentation (underthesea)
- Text cleaning (whitespace, punctuation normalization)
- Data leakage removal (80 samples removed from train)
- ID masking (`WZJWZ*` → `wzjwz id`)

---

## 🚀 Cài Đặt

### Yêu Cầu
- Python 3.10+
- CUDA 11.8+ (cho GPU training)
- 8GB+ RAM (16GB+ khuyến nghị cho PhoBERT)

### Cài Đặt Dependencies

```bash
# Clone repository
git clone https://github.com/longhoang151020/GR2_Homework-and-Final.git
cd GR2_Homework-and-Final

# Tạo virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# Cài đặt packages
pip install -r requirements.txt

# Hoặc cài đặt riêng cho GPU (CUDA 12.1)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers scikit-learn pandas matplotlib seaborn underthesea pyyaml tqdm
```

---

## ⚙️ Cấu Hình

### BiLSTM (`configs/bilstm.yaml`)
```yaml
general:
  seed: 42
  epochs: 30
  batch_size: 32
  exp_name: "bilstm_multitask"
  data_dir: "data"
  results_dir: "results"
  device: "cuda"  # đổi "cpu" nếu không có GPU

model:
  model_type: "bilstm"
  vocab_size: 10000      # sẽ ghi đè bởi vocab thực tế
  embedding_dim: 256
  hidden_size: 256
  num_layers: 2
  dropout: 0.3
  num_sentiment_classes: 3
  num_topic_classes: 4
  pad_idx: 0
  bidirectional: true
  min_freq: 1

optimizer:
  learning_rate: 1e-3
  weight_decay: 1e-4

loss:
  sentiment_weight: 1.0
  topic_weight: 1.0

training:
  early_stopping: true
  patience: 5
  max_grad_norm: 1.0
  scheduler:
    enabled: true
    factor: 0.5
    patience: 3
    min_lr: 1e-6

sequence:
  max_len: 128
```

### PhoBERT (`configs/phobert.yaml`)
```yaml
general:
  seed: 42
  epochs: 10
  batch_size: 16
  exp_name: "phobert_multitask"
  device: "cuda"

model:
  model_type: "phobert"
  model_name: "vinai/phobert-base"
  use_fast_tokenizer: false
  num_sentiment_classes: 3
  num_topic_classes: 4
  dropout: 0.1
  pooling_strategy: "cls"     # "cls" | "mean" | "max"
  freeze_encoder: false       # true = feature extraction, false = fine-tune

optimizer:
  learning_rate: 2e-5          # head LR
  encoder_learning_rate: 2e-6  # encoder LR (thường nhỏ hơn 10x)
  head_learning_rate: 2e-5
  weight_decay: 0.01

training:
  early_stopping: true
  patience: 3
  max_grad_norm: 1.0
```

---

## 🏃‍♂️ Chạy Thử Nghiệm

### 1. Train BiLSTM
```bash
# Train từ đầu
python src/train.py --config configs/bilstm.yaml

# Resume từ checkpoint
python src/train.py --config configs/bilstm.yaml
# (tự động load results/checkpoints/bilstm/bilstm_latest.pt nếu có)
```

### 2. Train PhoBERT
```bash
python src/train.py --config configs/phobert.yaml
```

### 3. Evaluate trên Test Set
```bash
# Evaluate BiLSTM (dùng best checkpoint)
python src/evaluate.py --config configs/bilstm.yaml

# Evaluate PhoBERT
python src/evaluate.py --config configs/phobert.yaml

# Evaluate với checkpoint cụ thể
python src/evaluate.py --config configs/bilstm.yaml --checkpoint results/checkpoints/bilstm/bilstm_best.pt
```

### 4. Chạy Đầy Đủ Pipeline (Train + Eval)
```bash
# Script chạy tự động train rồi evaluate
python src/train.py --config configs/bilstm.yaml && python src/evaluate.py --config configs/bilstm.yaml
```

---

## 📈 Kết Quả (BiLSTM - Epoch 2, CPU)

| Metric | Sentiment | Topic |
|--------|-----------|-------|
| **Accuracy** | **89.10%** | **86.83%** |
| Macro F1 | 67.32% | 74.49% |
| Macro Precision | 74.96% | 76.73% |
| Macro Recall | 66.23% | 74.08% |

**Per-class F1 (Sentiment):**
- Negative: 91.10% (support=1,409)
- Neutral: 18.96% (support=167) ⚠️
- Positive: 91.89% (support=1,590)

**Per-class F1 (Topic):**
- Facilities: 92.54% (support=2,290)
- Training Program: 73.82% (support=572)
- Lecturer: 90.00% (support=145)
- Others: 41.60% (support=159) ⚠️

> ⚠️ **Lưu ý**: Neutral (sentiment) và Others (topic) có F1 thấp do class imbalance (support ít). Cần cân nhắc weighted loss hoặc oversampling khi train đầy đủ.

---

## 📁 Cấu Trúc Kết Quả

Kết quả được tự động lưu vào thư mục `results/`:

```
results/
├── checkpoints/
│   ├── bilstm/
│   │   ├── bilstm_best.pt      # Best validation loss
│   │   └── bilstm_latest.pt    # Latest epoch
│   └── phobert/
│       ├── phobert_best.pt
│       └── phobert_latest.pt
├── figures/
│   ├── {exp_name}_sentiment_cm.png    # Confusion matrix
│   ├── {exp_name}_topic_cm.png
│   └── {exp_name}_training_history.png # Loss/Acc curves
├── tables/
│   ├── {exp_name}_test_metrics.json        # All metrics
│   └── {exp_name}_classification_reports.json # sklearn reports
└── logs/
    ├── {exp_name}_config.yaml      # Config used
    ├── {exp_name}_history.json     # Per-epoch history
    └── {exp_name}_summary.json     # Final summary
```

---

## 🔧 Các Lệnh Hữu Ích

```bash
# Xem training history
cat results/logs/bilstm_multitask_history.json | python -m json.tool

# Xem test metrics
cat results/tables/bilstm_multitask_test_metrics.json | python -m json.tool

# Tensorboard (nếu thêm logging)
tensorboard --logdir results/logs/

# Kiểm tra GPU
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"}')"
```

---

## 📝 Git History

Dự án được phát triển theo 7 commits trên nhánh `Duwcs/Pre-Eda`:

| # | Commit | Message |
|---|--------|---------|
| 1 | `68088a73` | Chặng 2: Collators |
| 2 | `7894e3ed` | Chặng 1: Datasets |
| 3 | `6b8ba21e` | Chặng 3: BiLSTM Model |
| 4 | `c1a29c3c` | Chặng 4: PhoBERT Model |
| 5 | `ec492001` | Chặng 5: Training Pipeline |
| 6 | `abab7430` | Chặng 6: Evaluation Script |
| 7 | `41c09767` | Chặng 6-7: Configs & Results |

---

## 🎯 Roadmap

- [x] Pipeline end-to-end (Data → Model → Train → Eval)
- [x] BiLSTM & PhoBERT implementations
- [x] Dynamic padding, multi-task loss, checkpointing
- [x] Evaluation với metrics đầy đủ + visualization
- [ ] **Train đầy đủ trên GPU** (30 epochs BiLSTM, 10 epochs PhoBERT)
- [ ] **So sánh chi tiết** 2 models (metrics, speed, memory)
- [ ] **Class imbalance handling** (weighted loss, focal loss, oversampling)
- [ ] **Hyperparameter tuning** (Optuna/Ray Tune)
- [ ] **Ensemble** BiLSTM + PhoBERT
- [ ] **Deployment** (FastAPI/Streamlit demo)

---

## 🤝 Contributing

1. Fork repository
2. Tạo feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Mở Pull Request

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

---

## 🙏 Acknowledgments

- **UIT-VSFC Dataset**: Vietnamese Students' Feedback Corpus
- **PhoBERT**: `vinai/phobert-base` by VinAI Research
- **underthesea**: Vietnamese NLP toolkit
- **Hugging Face Transformers**: Pre-trained models & utilities

---

## 📞 Contact

**Author**: Long Hoang  
**GitHub**: [@longhoang151020](https://github.com/longhoang151020)  
**Project**: [GR2_Homework-and-Final](https://github.com/longhoang151020/GR2_Homework-and-Final)

---

> ⭐ Nếu project hữu ích, hãy cho một star để ủng hộ!