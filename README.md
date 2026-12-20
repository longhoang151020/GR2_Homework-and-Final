# Phân loại cảm xúc phản hồi sinh viên: BiLSTM và PhoBERT trên UIT-VSFC

Đồ án học phần Học sâu, Nhóm 02, Trường Đại học Sài Gòn. Giảng viên hướng dẫn: TS. Đỗ Như Tài.

Bài toán phân loại mỗi câu phản hồi tiếng Việt của sinh viên vào một trong ba nhãn: tiêu cực, trung tính, tích cực. Nhóm so sánh BiLSTM huấn luyện từ đầu với PhoBERT (`vinai/phobert-base`) tinh chỉnh, cả hai cài đặt bằng PyTorch.

## Kết quả trên tập test (3.166 câu)

| Chỉ số | BiLSTM | PhoBERT |
|---|---|---|
| Accuracy | 89,73% | 93,97% |
| Macro-F1 | 76,17% | 83,64% |
| F1 tiêu cực | 92,14% | 95,70% |
| F1 trung tính | 43,92% | 59,72% |
| F1 tích cực | 92,46% | 95,51% |

Kết quả các thí nghiệm ablation nằm trong `results/ablation/`, tổng hợp ở `results/ablation/ablation_results.csv`. File `GHI_CHU_ABLATION.md` ghi kết quả chạy lại các thí nghiệm ablation và những chỗ khác với chương 9 của báo cáo.

## Liên kết

- GitHub: https://github.com/longhoang151020/GR2_Homework-and-Final
- Notebook huấn luyện PhoBERT trên Kaggle, có file mô hình đã tinh chỉnh ở tab Output: https://www.kaggle.com/code/longhoang151020/notebookf17fe8d0e0
- Nhật ký thực nghiệm (Google Sheets): https://docs.google.com/spreadsheets/d/1tLovnOOJWuWvxT6SdTctEwHfXz6UrhYX8bbTzXcXQ-4/edit?usp=sharing
- Bộ dữ liệu UIT-VSFC: có sẵn trong `data/raw/`, hoặc tải lại bằng `scripts/download_data.py`

## Tải mô hình PhoBERT

File `models/phobert/model.safetensors` nặng khoảng 540 MB nên không có trong bản nộp. Các file tokenizer và cấu hình trong `models/phobert/` vẫn được giữ lại. Cách lấy mô hình:

1. Mở notebook Kaggle ở trên, vào tab Output và tải `phobert_result.zip`.
2. Giải nén vào thư mục gốc của dự án, để file nằm đúng ở `models/phobert/model.safetensors`.

Mô hình BiLSTM nhỏ (4,4 MB) nên có sẵn trong `models/bilstm/`.

## Cài đặt

Cần Python 3.10 trở lên.

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Chạy lại thực nghiệm

Dữ liệu gốc đã có trong `data/raw/`. Nếu thiếu, chạy `python scripts/download_data.py`.

Chạy các notebook trong `notebooks/` theo thứ tự:

| Notebook | Nội dung | Kết quả ghi ra |
|---|---|---|
| `01_eda.ipynb` | Phân tích khám phá dữ liệu, 16 mục | `results/figures/eda`, `results/tables/eda` |
| `02_preprocessing.ipynb` | Làm sạch, bỏ trùng, tách từ, xây từ điển | `data/processed/` |
| `03_train_bilstm.ipynb` | Huấn luyện và đánh giá BiLSTM | `models/bilstm/`, `results/metrics_bilstm.json` |
| `04_train_phobert_kaggle.ipynb` | Tinh chỉnh PhoBERT trên GPU Kaggle (có bản `_colab` cho Google Colab) | `models/phobert/`, `results/metrics_phobert.json` |
| `05_compare_models.ipynb` | So sánh hai mô hình | `results/tables/model_comparison.csv` |

Thí nghiệm ablation chạy bằng script, từ thư mục gốc:

```
python scripts/prepare_ablation_data.py
python scripts/train_ablation.py --name full
python scripts/train_ablation.py --name seed1 --seed 1
python scripts/train_ablation.py --name seed2 --seed 2
python scripts/train_ablation.py --name uni --bidir 0
python scripts/train_ablation.py --name pool_last --pool last
python scripts/train_ablation.py --name pool_mean --pool mean
python scripts/train_ablation.py --name pool_max --pool max
python scripts/train_ablation.py --name nodropout --dropout 0
python scripts/train_ablation.py --name noseg --col clean
python scripts/train_ablation.py --name nonorm --data nonorm
python scripts/train_ablation.py --name nodedup --data nodedup
python scripts/train_ablation.py --name noweight --weight none
python scripts/train_ablation.py --name balanced --weight balanced
python scripts/summarize_ablation.py
python scripts/ablation_phobert_inference.py
```

`prepare_ablation_data.py` tạo dữ liệu cho các biến thể trong `data/ablation/`. Các hàm làm sạch, so trùng, tách từ và xây từ điển dùng chung nằm trong `scripts/preprocessing_utils.py`. Mỗi lần huấn luyện BiLSTM mất khoảng 5 đến 7 phút trên CPU. Script PhoBERT chỉ dự đoán bằng mô hình đã tinh chỉnh, cần có `models/phobert/model.safetensors`.

Mọi thí nghiệm dùng seed 42, trừ hai lần chạy thêm với seed 1 và 2 để đo độ dao động. Cấu hình huấn luyện được lưu cùng mô hình, trong `models/bilstm/config.json` và `models/phobert/train_config.json`.

## Ứng dụng demo

```
streamlit run streamlit_app/app.py
```

Ứng dụng mở ở http://localhost:8501, gồm các trang: dự đoán một câu, dự đoán hàng loạt từ file CSV/TXT, so sánh hai mô hình và khám phá dữ liệu. File mẫu để thử nằm ở `streamlit_app/samples/phan_hoi_mau.csv`.

Nếu chưa có mô hình PhoBERT, ứng dụng vẫn chạy với BiLSTM.

## Cấu trúc thư mục

```
streamlit_app/        ứng dụng Streamlit
data/raw/             dữ liệu gốc UIT-VSFC
data/processed/       dữ liệu sau tiền xử lý và từ điển
data/processed_binary/ dữ liệu cho thử nghiệm hai nhãn
data/ablation/        dữ liệu cho các thí nghiệm ablation
models/bilstm/        BiLSTM đã huấn luyện
models/phobert/       tokenizer và cấu hình PhoBERT (trọng số tải riêng)
models/binary/        BiLSTM của thử nghiệm hai nhãn
notebooks/            notebook 01 đến 05
results/              metrics, bảng, hình; results/ablation, results/binary
scripts/              tải dữ liệu và chạy ablation
```

## Nguồn tham khảo và công cụ

- Dữ liệu: UIT-VSFC (Nguyen và cộng sự, KSE 2018).
- Mô hình tiền huấn luyện: `vinai/phobert-base` (Nguyen & Nguyen, 2020), tải qua Hugging Face Transformers.
- Tách từ: underthesea.
- Công cụ AI: nhóm dùng trợ lý AI (Claude, Antigravity) để hỗ trợ viết một phần code, gồm ứng dụng Streamlit và các script ablation, cùng việc soát lỗi tài liệu. Kết quả đều được nhóm chạy và kiểm tra lại.
