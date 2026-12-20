# Ghi chú về phần ablation (chương 9 của báo cáo)

Sau khi nộp báo cáo, nhóm chạy lại toàn bộ thí nghiệm ablation bằng code trong thư mục `scripts/` để kiểm tra. Chương 5, bảng 19 và mục 9.7 (PhoBERT) ra khớp với báo cáo. Riêng các bảng 36, 37 và 38 (ablation BiLSTM) ra khác, nên nhóm ghi lại số liệu mới ở đây. Mọi con số trong file này lấy từ thư mục `results/ablation/`.

## Cách chạy lại

Chạy từ thư mục gốc của dự án:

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

Mỗi lần train BiLSTM mất khoảng 5 đến 7 phút trên CPU. Script PhoBERT không train lại, chỉ dự đoán bằng mô hình trong `models/phobert`, mất khoảng 15 phút. Các hàm làm sạch, tạo khóa so trùng, tách từ và xây từ điển nằm trong `scripts/preprocessing_utils.py`. Phụ lục D của báo cáo ghi lệnh chạy ở thư mục gốc, còn bản nộp kèm đặt các script trong `scripts/`.

## Phần khớp với báo cáo

Cấu hình BiLSTM đầy đủ với seed 42 đạt accuracy 89,70%, macro-F1 76,15% và F1 trung tính 43,92% trên tập test. Mô hình tốt nhất ở epoch 9 và dừng sau 12 epoch. Báo cáo ở mục 5.6 ghi 89,73%, 76,17% và 43,92%.

Macro-F1 trên tập validation khi thử các cách đặt trọng số lớp (bảng 19):

| Cách đặt trọng số | Báo cáo | Chạy lại |
|---|---|---|
| Không dùng trọng số | 81,06% | 81,06% |
| Căn bậc hai | 81,40% | 81,54% |
| Balanced | 80,76% | 80,74% |

Ablation lúc dự đoán của PhoBERT (bảng 39) ra đúng từng con số: 94,00% accuracy, 83,82% macro-F1 và 60,21% F1 trung tính với đầu vào như lúc huấn luyện. Đưa câu chưa tách từ vào làm macro-F1 còn 79,32%. Các thống kê token cũng giống báo cáo: trung bình 13,48 token, 30 câu (0,95%) dài hơn 48 token và tỷ lệ token lạ 0,02%. Chỉ có một chỗ khác nhỏ: khi cắt còn 32 token, có 3 câu đổi nhãn chứ không phải 2, còn tổng số câu đúng vẫn là 2.976.

## Phần khác với báo cáo: ablation BiLSTM

Mục 9.1 của báo cáo đã ghi rằng số liệu chương 9 lấy từ một lần chạy lại trên máy khác, có macro-F1 test 76,56%, lệch với chương 5. Lần chạy này cho cấu hình đầy đủ khớp với chương 5. Tuy vậy, BiLSTM trên bộ dữ liệu này khá nhạy với seed, nên các biến thể ra khác với bảng 37 và 38.

Kết quả cấu hình đầy đủ với ba seed (thay cho bảng 36):

| Seed | Val macro-F1 | Test accuracy | Test macro-F1 | F1 trung tính | Epoch tốt nhất |
|---|---|---|---|---|---|
| 42 | 81,54% | 89,70% | 76,15% | 43,92% | 9 |
| 1 | 82,96% | 89,73% | 75,98% | 43,43% | 12 |
| 2 | 82,32% | 90,46% | 77,65% | 47,38% | 13 |
| Trung bình ± độ lệch chuẩn | 82,27 ± 0,71 | 89,97 ± 0,43 | 76,59 ± 0,92 | 44,91 ± 2,16 | |

Macro-F1 test dao động từ 75,98% đến 77,65%, cách nhau 1,67 điểm. Báo cáo ghi khoảng 1,1 điểm.

Kết quả từng biến thể, so với cấu hình đầy đủ seed 42 (thay cho bảng 37 và 38):

| Cấu hình | Số tham số | Từ điển | Val macro-F1 | Test macro-F1 | F1 trung tính | Chênh lệch (chạy lại) | Chênh lệch (báo cáo) |
|---|---|---|---|---|---|---|---|
| Đầy đủ | 1.148.923 | 2.071 | 81,54% | 76,15% | 43,92% | – | – |
| LSTM một chiều | 716.027 | 2.071 | 80,62% | 76,19% | 45,28% | +0,04 | +0,12 |
| Gộp bằng trạng thái cuối | 1.148.155 | 2.071 | 81,62% | 77,16% | 46,15% | +1,01 | +0,62 |
| Chỉ mean pooling | 1.148.155 | 2.071 | 82,19% | 76,72% | 44,98% | +0,57 | −0,50 |
| Chỉ max pooling | 1.148.155 | 2.071 | 81,82% | 78,26% | 49,40% | +2,11 | −0,59 |
| Bỏ dropout | 1.148.923 | 2.071 | 81,40% | 75,63% | 44,08% | −0,52 | −0,30 |
| Bỏ tách từ | 1.039.923 | 1.526 | 81,50% | 76,17% | 44,38% | +0,02 | −1,91 |
| Bỏ chuẩn hóa văn bản | 1.149.723 | 2.075 | 81,90% | 76,46% | 44,03% | +0,31 | −1,07 |
| Bỏ loại trùng, xung đột nhãn và rò rỉ | 1.149.723 | 2.075 | 79,04% | 74,50% | 41,61% | −1,65 | −0,48 |
| Không dùng trọng số lớp | 1.148.923 | 2.071 | 81,06% | 73,92% | 37,04% | −2,23 | −3,11 |
| Trọng số balanced | 1.148.923 | 2.071 | 80,74% | 75,85% | 43,21% | −0,30 | −0,35 |

Hình `results/figures/ablation_bilstm.png` vẽ lại hình 10 theo số mới.

## Kết luận sau khi chạy lại

Bỏ trọng số lớp vẫn là thay đổi làm kết quả giảm nhiều nhất. Macro-F1 test giảm 2,23 điểm và F1 trung tính giảm từ 43,92% xuống 37,04%, vượt khoảng dao động giữa các seed. Bỏ bước loại trùng, xung đột nhãn và rò rỉ làm macro-F1 giảm 1,65 điểm, gần bằng khoảng dao động 1,67 điểm, nên chỉ có thể nói bước này có thể có ích. Nó cũng làm macro-F1 validation giảm 2,50 điểm.

Ở lần chạy này, bỏ tách từ (+0,02) và bỏ chuẩn hóa (+0,31) gần như không làm thay đổi kết quả của BiLSTM. Kết luận trong báo cáo rằng tách từ đóng góp rõ cho BiLSTM vì vậy không được lần chạy này xác nhận. Đọc hai chiều, cách gộp trạng thái ẩn và dropout cũng chỉ làm kết quả thay đổi trong phạm vi dao động. Max pooling cho macro-F1 test cao nhất (78,26%), nhưng mỗi biến thể mới chạy một seed, nên nhóm chưa coi đây là kết quả chắc chắn.

Với PhoBERT, đưa câu chưa tách từ vào mô hình đã tinh chỉnh vẫn làm macro-F1 test giảm 4,49 điểm (từ 83,82% xuống 79,32%). Tách từ đúng cách lúc dự đoán vì vậy vẫn cần thiết với PhoBERT.

Câu trả lời cho RQ3 sau khi chạy lại: với BiLSTM, trọng số lớp là thành phần có tác dụng rõ nhất. Các thay đổi còn lại nằm trong hoặc sát mức dao động do đổi seed, nên cần chạy thêm nhiều seed cho từng biến thể mới kết luận được. Với PhoBERT, tách từ lúc dự đoán là bắt buộc, còn chuẩn hóa văn bản và giới hạn độ dài gần như không ảnh hưởng.
