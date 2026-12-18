# UIT-VSFC Sentiment Analysis: BiLSTM & PhoBERT Multi-task Learning

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.40+-yellow.svg)](https://huggingface.co/docs/transformers)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A Vietnamese Natural Language Processing project for **joint Sentiment and Topic Classification** using BiLSTM and PhoBERT on the UIT-VSFC dataset.

---

## 1. Project Overview

This project implements an end-to-end Multi-task Learning pipeline for Vietnamese student feedback classification.

Two classification tasks are performed simultaneously:

- **Sentiment Classification:** 3 classes (Negative, Neutral, Positive).
- **Topic Classification:** 4 classes (Lecturer, Training Program, Facilities, Others).

Two model architectures are implemented and compared:

| Model | Architecture | Parameters | Description |
|---|---|---:|---|
| BiLSTM | Embedding + BiLSTM | ~3.9M | Trained from scratch |
| PhoBERT | Pre-trained Transformer | ~135.6M | Fine-tuned `vinai/phobert-base` |

The project also includes an Ablation Study to investigate the effect of Multi-task Learning compared with independent Single-task models.

## 2. Dataset

**UIT-VSFC (Vietnamese Students' Feedback Corpus)**

The dataset contains Vietnamese student feedback with sentiment and topic annotations.

### Dataset Splits

| Split | Samples |
|---|---:|
| Train | 11,426 |
| Validation | 1,583 |
| Test | 3,166 |
| **Total** | **16,175** |

### Label Mapping

**Sentiment Classification**

| Label ID | Class |
|---:|---|
| 0 | Negative |
| 1 | Neutral |
| 2 | Positive |

**Topic Classification**

| Label ID | Class |
|---:|---|
| 0 | Lecturer |
| 1 | Training Program |
| 2 | Facilities |
| 3 | Others |

### Preprocessing

- Vietnamese word segmentation using `underthesea`.
- Text cleaning and whitespace normalization.
- Punctuation normalization.
- ID masking and normalization.
- Internal duplicate analysis and cross-split leakage detection.
- Removal of 80 training samples identified during leakage analysis.

## 3. Model Architectures

### BiLSTM Multi-task Model

```text
Input IDs
    |
Embedding (256)
    |
BiLSTM (2 layers, bidirectional, hidden=256)
    |
Shared Representation (512)
    |-----------------------|
    |                       |
Sentiment Head          Topic Head
(3 classes)             (4 classes)
```

### PhoBERT Multi-task Model

```text
Input IDs + Attention Mask
    |
PhoBERT Encoder (12 layers, hidden=768)
    |
Pooling (CLS / Mean / Max)
    |
Shared Representation (768)
    |-----------------------|
    |                       |
Sentiment Head          Topic Head
(3 classes)             (4 classes)
```

The PhoBERT implementation supports three task modes:

- `multitask`: Both classification heads are active.
- `sentiment`: Only the sentiment head is active.
- `topic`: Only the topic head is active.

## 4. Multi-task Learning

The Multi-task model learns both classification tasks through a shared representation.

The total training loss is calculated using a weighted sum:

```text
L_total = w_sentiment * L_sentiment
        + w_topic * L_topic
```

Single-task experiments calculate loss only for their corresponding active task.

This design allows the project to investigate whether jointly learning sentiment and topic representations improves classification performance.

## 5. Experimental Results

All final test metrics below are obtained from the held-out Test Set using the selected best checkpoints.

### 5.1 BiLSTM vs PhoBERT

| Metric | Task | BiLSTM | PhoBERT |
|---|---|---:|---:|
| Accuracy | Sentiment | 88.50% | **93.49%** |
| Macro F1 | Sentiment | 68.59% | **80.56%** |
| Macro Precision | Sentiment | 71.05% | **85.55%** |
| Macro Recall | Sentiment | 67.65% | **77.87%** |
| Accuracy | Topic | 87.74% | **88.91%** |
| Macro F1 | Topic | 75.88% | **78.20%** |
| Macro Precision | Topic | 79.02% | **81.00%** |
| Macro Recall | Topic | 73.65% | **76.59%** |

PhoBERT outperforms BiLSTM on both classification tasks, with a particularly notable improvement in Sentiment Macro F1.

### 5.2 PhoBERT Per-class F1

**Sentiment Classification**

| Class | F1-score | Support |
|---|---:|---:|
| Negative | 95.55% | 1,409 |
| Neutral | 50.94% | 167 |
| Positive | 95.21% | 1,590 |

**Topic Classification**

| Class | F1-score | Support |
|---|---:|---:|
| Lecturer | 93.90% | 2,290 |
| Training Program | 77.30% | 572 |
| Facilities | 92.73% | 145 |
| Others | 48.85% | 159 |

The Neutral and Others classes remain challenging, indicating the impact of class imbalance and limited minority-class samples.

### 5.3 Ablation Study: Multi-task vs Single-task

The Ablation Study compares three PhoBERT experiments:

| Experiment | Task Mode | Best Epoch |
|---|---|---:|
| Baseline | Multi-task | 8 |
| Experiment 1 | Sentiment-only | 4 |
| Experiment 2 | Topic-only | 4 |

**Validation Results**

| Metric | Multi-task | Sentiment-only | Topic-only |
|---|---:|---:|---:|
| Validation Loss | 0.5386 | 0.2337 | 0.3318 |
| Sentiment Macro F1 | **84.61%** | 82.28% | N/A |
| Topic Macro F1 | **79.68%** | N/A | 79.30% |

Multi-task improvements over the corresponding Single-task experiments:

- Sentiment Macro F1: +2.33 percentage points.
- Topic Macro F1: +0.38 percentage points.

Within this experiment, Multi-task Learning achieves higher Macro F1 on both tasks. The improvement is more pronounced for Sentiment Classification.

**Experimental limitation:** Both Single-task training runs were interrupted by a Provider API timeout after 7 of the configured 10 epochs. This was not an Early Stopping event. Their best checkpoints were saved at epoch 4 and used for validation comparison. The results should therefore be interpreted with this training limitation in mind.

The held-out Test Set was not used for Ablation model selection or hyperparameter tuning.

## 6. Visualizations

Training curves, confusion matrices and classification reports are saved under `results/`.

### PhoBERT Multi-task

**Training History**

![PhoBERT Multi-task Training History](results/figures/phobert_multitask_training_history.png)

**Sentiment Confusion Matrix**

![PhoBERT Sentiment Confusion Matrix](results/figures/phobert_multitask_sentiment_cm.png)

**Topic Confusion Matrix**

![PhoBERT Topic Confusion Matrix](results/figures/phobert_multitask_topic_cm.png)

## 7. Project Structure

```text
.
├── app/
│   └── app.py
├── configs/
│   ├── bilstm.yaml
│   ├── phobert.yaml
│   ├── phobert_sentiment.yaml
│   └── phobert_topic.yaml
├── src/
│   ├── models/
│   │   ├── bilstm.py
│   │   └── phobert.py
│   ├── preprocessing/
│   │   ├── clean.py
│   │   ├── main.py
│   │   ├── split.py
│   │   └── vn_tokenize.py
│   ├── collators.py
│   ├── datasets.py
│   ├── evaluate.py
│   └── train.py
├── results/
│   ├── figures/
│   ├── logs/
│   └── tables/
├── README.md
└── requirements.txt
```

## 8. Installation

### Requirements

- Python 3.10+
- PyTorch 2.x
- CUDA-compatible GPU recommended for PhoBERT fine-tuning.
- 16GB RAM recommended.

### Setup

```bash
# Clone repository
git clone https://github.com/longhoang151020/GR2_Homework-and-Final.git
cd GR2_Homework-and-Final

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

The first PhoBERT run downloads the pre-trained `vinai/phobert-base` model from Hugging Face.

## 9. Training

### Train BiLSTM

```bash
python src/train.py --config configs/bilstm.yaml
```

### Train PhoBERT Multi-task

```bash
python src/train.py --config configs/phobert.yaml
```

### Train PhoBERT Single-task

```bash
# Sentiment-only
python src/train.py --config configs/phobert_sentiment.yaml

# Topic-only
python src/train.py --config configs/phobert_topic.yaml
```

Training configurations are stored in `configs/`.

The training pipeline supports checkpointing, validation, early stopping and training history logging.

## 10. Evaluation

### Evaluate on Test Set

```bash
# BiLSTM
python src/evaluate.py --config configs/bilstm.yaml

# PhoBERT Multi-task
python src/evaluate.py --config configs/phobert.yaml
```

### Evaluate on Validation Set

```bash
# Multi-task
python src/evaluate.py --config configs/phobert.yaml --split validation

# Sentiment-only
python src/evaluate.py \
    --config configs/phobert_sentiment.yaml \
    --checkpoint results/checkpoints/phobert/sentiment/phobert_best.pt \
    --split validation

# Topic-only
python src/evaluate.py \
    --config configs/phobert_topic.yaml \
    --checkpoint results/checkpoints/phobert/topic/phobert_best.pt \
    --split validation
```

The default evaluation split is `test`.

### Evaluation Metrics

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Per-class Precision, Recall and F1-score
- Confusion Matrix

## 11. Results and Artifacts

The pipeline automatically saves experiment outputs under `results/`.

```text
results/
├── checkpoints/
│   ├── bilstm/
│   └── phobert/
│       ├── sentiment/
│       └── topic/
├── figures/
├── logs/
└── tables/
```

Important artifacts:

- `results/logs/`: Training configurations, epoch histories and summaries.
- `results/figures/`: Training curves and confusion matrices.
- `results/tables/`: Test metrics, classification reports and Validation Ablation metrics.

Validation metrics:

- `phobert_multitask_validation_metrics.json`
- `phobert_sentiment_validation_metrics.json`
- `phobert_topic_validation_metrics.json`

Test metrics:

- `bilstm_multitask_test_metrics.json`
- `phobert_multitask_test_metrics.json`

## 12. Local Demo (Streamlit)

Chạy ứng dụng demo local với Streamlit để dự đoán Sentiment và Topic trên câu tiếng Việt.

### Chạy Local Demo

```bash
# Cài đặt dependencies
pip install -r requirements.txt

# Chạy Streamlit
streamlit run app/app.py
```

### Tính năng

- **Model selector:** Chọn giữa BiLSTM và PhoBERT.
- **Nhập câu tiếng Việt:** Nhập phản hồi sinh viên vào text area.
- **Hiển thị kết quả:** Sentiment (Negative/Neutral/Positive) và Topic (Lecturer/Program/Facilities/Others).
- **Confidence và probabilities:** Hiển thị độ tin cậy và phân bố xác suất của mỗi lớp.
- **Thông tin model:** Số tham số, kiến trúc, device, vocab size...
- **Cache model:** Model được cache bằng `@st.cache_resource` để tránh load lại mỗi lần dự đoán.
- **Dự đoán hàng loạt:** Tải lên file CSV chứa cột `sentence` để dự đoán nhiều câu cùng lúc.

### Lưu ý

- BiLSTM (~3.9M params) chạy tốt trên CPU.
- PhoBERT (~135M params) khuyến nghị chạy trên GPU (RTX 3050 4GB+).
- Checkpoint PhoBERT lớn (~1.6GB), cần thời gian nạp lần đầu.

---

## 13. Limitations and Future Work

### Limitations

- Class imbalance affects Neutral sentiment and Others topic classification.
- Single-task Ablation runs were interrupted before reaching the configured maximum epochs.
- PhoBERT has substantially more parameters and higher computational requirements than BiLSTM.
- Results are based on one experimental seed.

### Future Work

- Improve minority-class performance using class weighting or sampling strategies.
- Repeat experiments with multiple random seeds.
- Investigate task-specific representations and loss weighting.
- Optimize inference latency and memory usage.
- Improve deployment and user-facing inference interface.

---

## 14. License

### Limitations

- Class imbalance affects Neutral sentiment and Others topic classification.
- Single-task Ablation runs were interrupted before reaching the configured maximum epochs.
- PhoBERT has substantially more parameters and higher computational requirements than BiLSTM.
- Results are based on one experimental seed.

### Future Work

- Improve minority-class performance using class weighting or sampling strategies.
- Repeat experiments with multiple random seeds.
- Investigate task-specific representations and loss weighting.
- Optimize inference latency and memory usage.
- Improve deployment and user-facing inference interface.

## 13. License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.

## 14. Acknowledgments

- **UIT-VSFC:** Vietnamese Students' Feedback Corpus.
- **PhoBERT:** `vinai/phobert-base` by VinAI Research.
- **underthesea:** Vietnamese NLP toolkit.
- **Hugging Face Transformers:** Pre-trained model infrastructure.

## 15. Contact

**Author:** Long Hoang

**GitHub:** [@longhoang151020](https://github.com/longhoang151020)

**Repository:** [GR2_Homework-and-Final](https://github.com/longhoang151020/GR2_Homework-and-Final)
