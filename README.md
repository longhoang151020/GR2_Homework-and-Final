# Student Feedback Sentiment Classification

BiLSTM vs PhoBERT trên UIT-VSFC (PyTorch). Phân loại 3 lớp: tiêu cực / trung tính / tích cực (dùng trọng số lớp cho nhãn trung tính).

## Cấu trúc

```
scripts/download_data.py        tải dữ liệu (Google Drive) -> data/raw/*.csv
notebooks/01_eda.ipynb          EDA 16 mục
notebooks/02_preprocessing.ipynb tiền xử lý -> data/processed/
notebooks/03_train_bilstm.ipynb huấn luyện BiLSTM -> models/bilstm/
notebooks/04_train_phobert.ipynb huấn luyện PhoBERT -> models/phobert/
notebooks/04_train_phobert_kaggle.ipynb, 04_train_phobert_colab.ipynb  bản chạy trên Kaggle, Colab
notebooks/05_compare_models.ipynb so sánh hai mô hình
app/app.py                      demo Streamlit
results/                        bảng, hình, metrics
results/binary/, models/binary/, data/processed_binary/  kết quả bản 2 nhãn cũ
```

## Chạy

```bash
pip install -r requirements.txt
python scripts/download_data.py      # bỏ qua nếu đã có data/raw/*.csv
cd notebooks                          # chạy lần lượt 01 -> 05
cd .. && streamlit run app/app.py
```

PhoBERT tải `vinai/phobert-base` từ Hugging Face. Nếu đã tải sẵn về máy, đặt vào `pretrained/phobert-base/`
hoặc đặt biến môi trường `PHOBERT_PATH`. Số epoch: biến môi trường `PHOBERT_EPOCHS` (mặc định 3, bản Kaggle/Colab mặc định 4).
Trên Colab: tải cả thư mục dự án lên, `%cd` vào `notebooks/`, chọn GPU rồi chạy 04.

## Model PhoBERT

`models/phobert/model.safetensors` (515 MB) được nén và chia thành `model.safetensors.gz.partXX` (< 100 MB) do giới hạn của GitHub. Sau khi clone, chạy:

```bash
python scripts/model_parts.py merge
```
