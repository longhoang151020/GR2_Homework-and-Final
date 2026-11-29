# Mã nguồn BTL02 - Nhận diện cảm xúc khuôn mặt trên FER2013

Môn Học sâu, Khoa Toán - Ứng dụng, Trường Đại học Sài Gòn.

## Phân công

| Thành viên | MSSV | Phần việc | File phụ trách |
|---|---|---|---|
| Nguyễn Hoàng Long (nhóm trưởng) | 3123580022 | Đọc và kiểm tra dữ liệu, chia tập, CNN cơ sở, thí nghiệm lật ngang (TN01, TN02), vòng lặp huấn luyện, gom bài nộp | `main.py`, `common.py`, `src/data.py`, `FaceCNN` trong `src/models.py`, `pilot` và `train` trong `src/training.py`, `configs/TN01.json`, `configs/TN02.json` |
| Đường Minh Đức | 3123580010 | VGG16 khởi tạo ngẫu nhiên và ImageNet (TN03, TN04), so sánh tốc độ học, quy tắc chọn checkpoint | `FaceVGG` và `imagenet_state` trong `src/models.py`, `select` trong `src/training.py`, `configs/TN03.json`, `configs/TN04.json` |
| Hà Tuấn Duy | 3123580006 | Đánh giá trên PrivateTest, phân tích lỗi, hình bộ lọc | `src/metrics.py`, `src/evaluation.py`, `src/figures.py`, thư mục `results/` |
| Lê Phước Thành | 3123580045 | Viết báo cáo, làm slide và nhật ký thực nghiệm, tổng hợp sản phẩm | Báo cáo Word, slide thuyết trình, nhật ký thực nghiệm (Excel) |

Mỗi file `.py` đều ghi tên người phụ trách ở đầu file. Trường `owner` trong từng file cấu hình cũng cho biết ai chạy thí nghiệm đó.

## Cấu trúc thư mục

```text
04_Code/
  main.py              chạy các bước bằng dòng lệnh
  common.py            nhãn, đường dẫn, hàm đọc/ghi
  requirements.txt
  configs/             TN01.json ... TN04.json
  src/
    data.py            đọc CSV, tách tập, chuẩn hóa
    models.py          FaceCNN, FaceVGG
    training.py        pilot, train, select
    metrics.py         ma trận nhầm lẫn, accuracy, macro-F1
    evaluation.py      đánh giá PrivateTest
    figures.py         vẽ hình
  runs/                log và checkpoint của từng lần chạy (config.json, run.json, epochs.csv, best.pt)
  results/
    tables/            bảng CSV dùng trong báo cáo
    figures/           hình PNG
    private/           kết quả trên PrivateTest
    data_audit.json    số ảnh từng tập, SHA-256 của CSV
    budget.json        thời gian đo được ở bước pilot
    selection.json     checkpoint được chọn và 4 ứng viên
    filters.json       thông tin hình bộ lọc
  data/                đặt fer2013.csv vào đây
```

## Cài đặt

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Nhóm chạy trên MacBook CPU arm64, 4 luồng, Python 3.14.7, PyTorch 2.14.0, torchvision 0.29.0. Mã tự chọn CUDA hoặc MPS nếu có. Số luồng CPU đặt bằng biến `FER_THREADS` (mặc định 4).

Tệp `fer2013.csv` không nằm trong bài nộp vì dung lượng lớn. Tải từ Kaggle rồi đặt vào `data/fer2013.csv` (xem `data/DOC_TRUOC.txt`).

## Chạy lại

Đánh giá lại checkpoint đã chọn (không cần huấn luyện):

```bash
python main.py prepare --csv data/fer2013.csv
python main.py evaluate --output results/chay_lai
```

Chạy lại toàn bộ 4 thí nghiệm:

```bash
python main.py prepare --csv data/fer2013.csv
python main.py pilot
python main.py train TN01
python main.py train TN02
python main.py train TN03
python main.py train TN04
python main.py select
python main.py evaluate
python main.py figures
```

Mỗi lần `train` tạo một thư mục mới trong `runs/` với tên gồm mã thí nghiệm và thời điểm bắt đầu (UTC). Muốn chọn lại đúng 4 lần chạy của nhóm:

```bash
python main.py select --runs TN01_20261127T095027544957Z TN02_20261127T095115998967Z TN03_20261127T095204116777Z TN04_20261127T145737878794Z
```

Thời gian tham khảo trên máy của nhóm: mỗi epoch CNN khoảng 4 giây, mỗi epoch VGG16 khoảng 5,5 phút.

## Thiết lập thí nghiệm

| Mã | Mô hình | Thay đổi | Batch | Learning rate | Epoch |
|---|---|---|---:|---:|---:|
| TN01 | CNN cơ sở | không lật ảnh | 128 | 0,001 | 12 |
| TN02 | CNN cơ sở | lật ngang p = 0,5 | 128 | 0,001 | 12 |
| TN03 | VGG16 | khởi tạo ngẫu nhiên | 32 | 0,0001 | 4 |
| TN04 | VGG16 | khởi tạo ImageNet | 32 | 0,0001 | 4 |

Cả 4 cấu hình dùng seed 2026, AdamW, weight decay 0,01, cross-entropy, không early stopping. Checkpoint của mỗi cấu hình là epoch có macro-F1 cao nhất trên PublicTest. PrivateTest chỉ dùng một lần sau khi đã chọn xong mô hình.

Lần chạy `TN04_20261127T101301227022Z` bị dừng trước khi xong epoch 1 nên không có checkpoint. Nhóm giữ lại log của lần này và chạy TN04 lại từ đầu.

## Kết quả

| Mã | Epoch chọn | Accuracy PublicTest | Macro-F1 PublicTest |
|---|---:|---:|---:|
| TN01 | 11 | 54,08% | 0,4625 |
| TN02 | 11 | 53,66% | 0,4758 |
| TN03 | 4 | 56,23% | 0,4617 |
| TN04 | 4 | 65,84% | 0,6175 |

Mô hình chọn là TN04 (VGG16 ImageNet, epoch 4). Trên PrivateTest: đúng 2.379/3.589 ảnh, accuracy 66,29%, macro-F1 0,6342.
