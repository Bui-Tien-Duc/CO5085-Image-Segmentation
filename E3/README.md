# E3 LSTM và GRU trên Fashion MNIST

Bùi Tiến Đức · MSSV 2680018 · CO5085

## Phương pháp và cấu hình

Đã hoàn thành kiểm tra mô hình, huấn luyện và đánh giá test LSTM và GRU. Mỗi ảnh xám 28×28 thành chuỗi 28 bước theo hàng từ trên xuống, mỗi bước có 28 đặc trưng. Cả hai mô hình một chiều, hidden size 128, một tầng. Hidden state cuối qua Linear 10 lớp.

Dùng chung Fashion-MNIST và split E1–E2 gồm 54.000 train, 6.000 validation và 10.000 test. Chuẩn hóa pixel/255 với mean 0.2858857184540482 và std 0.3529602921170978 tính từ train. Adam learning rate 0.001, weight decay 0, batch 64, 10 epochs, seed 42, float32, không augmentation. Chọn checkpoint bằng validation Accuracy cao nhất, hòa giữ epoch sớm nhất. Cả hai best checkpoint ở epoch 9.

## Kết quả

| Mô hình | Test Accuracy | Test Macro-F1 | Tham số |
|---|---:|---:|---:|
| MLP E1 | 88,40% | 88,31% | 235.146 |
| CNN E1 | 91,28% | 91,26% | 206.922 |
| LSTM E3 | 89,05% | 88,92% | 82.186 |
| GRU E3 | 89,75% | 89,69% | 61.962 |

Validation Accuracy LSTM 89,47%, GRU 90,07%. Tổng thời gian vòng lặp train LSTM 60,88 giây, GRU 55,42 giây trên RTX 3050 Ti Laptop GPU, chưa gồm validation và lưu checkpoint.

GRU cao hơn LSTM 0,70 điểm phần trăm test Accuracy, dùng ít hơn 24,6% tham số và train nhanh hơn khoảng 9% trong lượt đo. GRU cao hơn MLP 1,35 điểm phần trăm và thấp hơn CNN 1,53 điểm phần trăm Accuracy, đồng thời dùng ít hơn khoảng 70% tham số so với CNN.

Recall lớp Shirt của LSTM là 63,5%, GRU 69,9%. GRU nhầm 139 ảnh Shirt thành T-shirt/top và 127 ảnh Coat thành Pullover. Cấu trúc chuỗi giúp mô hình tổng hợp thông tin giữa các hàng, nhưng số liệu hiện tại chưa trực tiếp đo khả năng học phụ thuộc dài hạn. Kết quả giới hạn ở một seed và 10 epochs.

- [Bảng so sánh](results/evaluation_final/comparison_with_e1.csv)
- [Báo cáo có hình](results/evaluation_final/E3_report.html)
- [Đường cong học](results/evaluation_final/training_curves.png)
- [Confusion matrix GRU](results/evaluation_final/gru/confusion_matrix.png)
- [Ảnh lỗi GRU](results/evaluation_final/gru/error_examples.png)
- [PDF chung E1–E3](../reports/exercises.pdf)
- [Hai checkpoint đã phát hành](https://github.com/Bui-Tien-Duc/CO5085-Image-Segmentation/releases/tag/e3-fashionmnist-v1)

SHA256 LSTM `76162f28e8118905cf1547e956a0bce05c038b581483b7472067cbb32af1ba3a`.

SHA256 GRU `608d09ad9499ed7e20defb85ede346524c29ce3fc97cc0f0aca0b0754f24d66c`.

## Lệnh chạy

Chạy tại gốc repository với môi trường A1/.venv. Dùng thư mục kết quả mới khi tái lập.

```powershell
.\A1\.venv\Scripts\python.exe -u .\E3\check_e3.py --output .\E3esults\model_check_v2.json
.\A1\.venv\Scripts\python.exe -u .\E3	rain_e3.py --variant lstm --epochs 10 --batch-size 64 --model-check .\E3esults\model_check_v2.json --output .\E3esults\lstm_v2
.\A1\.venv\Scripts\python.exe -u .\E3	rain_e3.py --variant gru --epochs 10 --batch-size 64 --model-check .\E3esults\model_check_v2.json --output .\E3esults\gru_v2
```

Resume dùng đúng lệnh train và thêm `--resume`. JSON kiểm tra và source hash phải khớp. Script đánh giá hiện đọc cố định hai lượt `lstm_v1` và `gru_v1`; cần đặt các checkpoint công bố cùng config/history/summary vào đúng thư mục đó khi đánh giá lại.

```powershell
.\A1\.venv\Scripts\python.exe -u .\E3\evaluate_e3.py --output .\E3esults\evaluation_review_v2
```

Baseline MLP/CNN trong script đánh giá lấy từ kết quả E1 đã xác minh, cùng split. Script lưu trạng thái đánh giá và SHA256 checkpoint để đối chiếu.

## Phạm vi học thuật

AI hỗ trợ chuẩn bị code và biên tập nội dung. Người thực hiện cần rà soát, hiểu và bảo vệ được code cùng số liệu theo quy định môn học. Phạm vi thực nghiệm E3 là LSTM và GRU trên chuỗi hàng.
