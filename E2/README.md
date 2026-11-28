# E2 — Multi-Head Self-Attention và tokenization

Bùi Tiến Đức · MSSV 2680018 · CO5085

## Dữ liệu và cấu hình

Fashion-MNIST, 10 lớp, ảnh xám 28×28. Dùng chung split E1 gồm 54.000 ảnh train, 6.000 validation và 10.000 test. Mean 0.2858857184540482 và std 0.3529602921170978 được tính từ train sau khi chia pixel cho 255. Không augmentation.

SHA256 split `Exercises/splits/fashion_mnist_seed42.npz` là `fb9fbd556d6e05d04035db8851b5ebf1c0441424cf953e624dac0a13a706514a`.

Mô hình có embedding 64, 4 heads, 2 encoder blocks, FFN 128, Dropout 0, learned positional embedding, LayerNorm và mean pooling. Huấn luyện 10 epochs, batch 64, Adam learning rate 0.001, weight decay 0, seed 42, float32. Chọn checkpoint theo validation accuracy cao nhất, hòa thì giữ epoch sớm nhất.

## Phương pháp và kiểm tra

Custom MSA dùng Linear để tạo Q/K/V, chia heads, tính softmax(QKᵀ/√d), nhân V, ghép heads và chiếu đầu ra. Bản đối chiếu dùng `nn.MultiheadAttention`.

Patch 7×7 tạo 16 token, mỗi token 49 pixel. Rows tạo 28 token, mỗi token 28 pixel. Kiểm tra cùng trọng số đã đối chiếu đầu ra, gradient đầu vào, gradient tham số trên CPU float64 và CUDA float32. Kiểm tra thứ tự token, forward/backward và nạp checkpoint đều đạt. Xem [kết quả kiểm tra](results/msa_check_v1.json).

## Kết quả

| Cấu hình | Best epoch | Val Accuracy | Test Accuracy | Test Macro-F1 | Tham số | Train (giây) |
|---|---:|---:|---:|---:|---:|---:|
| Custom patch 7×7 | 9 | 88,12% | 86,85% | 86,87% | 71.946 | 97,44 |
| PyTorch patch 7×7 | 8 | 88,07% | 86,90% | 86,79% | 71.946 | 91,61 |
| Custom rows | 8 | 88,50% | 88,15% | 87,93% | 71.370 | 92,40 |

Thời gian là tổng vòng lặp train 10 epochs, đo trên RTX 3050 Ti Laptop GPU, chưa gồm validation và lưu checkpoint.

Custom và PyTorch patch chênh 0,05 điểm phần trăm test Accuracy, tương ứng 5 ảnh. Custom có Macro-F1 cao hơn khoảng 0,07 điểm phần trăm. PyTorch có thời gian train thấp hơn khoảng 6% trong lượt đo này.

Rows tăng 1,30 điểm phần trăm Accuracy và 1,07 điểm phần trăm Macro-F1 so với custom patch. Tuy nhiên recall lớp Shirt của rows là 56,10%, thấp hơn custom patch 64,40%. Rows nhầm 164 ảnh Shirt thành T-shirt/top và 123 ảnh thành Coat. So với CNN E1 (91,28%), rows thấp hơn 3,13 điểm phần trăm Accuracy và dùng 71.370 tham số so với 206.922.

Kết quả chỉ từ một seed và 10 epochs. CUDA memory-efficient attention có cảnh báo về tính xác định, nên cùng seed chưa bảo đảm kết quả giống từng bit. Các kết quả cho thấy hiệu quả trong cấu hình đã đo, phạm vi tổng quát cần thêm thực nghiệm.

- [Bảng kết quả gốc](results/evaluation_final/comparison.csv)
- [Đường cong học](results/evaluation_final/training_curves.png)
- [Confusion matrix rows](results/evaluation_final/custom_rows/confusion_matrix.png)
- [Ảnh lỗi rows](results/evaluation_final/custom_rows/error_examples.png)
- [Metrics từng lớp rows](results/evaluation_final/custom_rows/classification_report.csv)

## Tái lập trên Windows PowerShell

Môi trường thực nghiệm PyTorch 2.11.0+cu128, Python trong `A1/.venv`. Chạy tại gốc repository. Dữ liệu cần có sẵn trong `Exercises/data` cùng split và dataset summary của E1.

```powershell
.\A1\.venv\Scripts\python.exe -u .\E2\check_msa.py --help
.\A1\.venv\Scripts\python.exe -u .\E2\train_e2.py --variant custom_patch7 --epochs 10 --batch-size 64 --output .\E2\results\custom_patch7_v2
.\A1\.venv\Scripts\python.exe -u .\E2\train_e2.py --variant pytorch_patch7 --epochs 10 --batch-size 64 --output .\E2\results\pytorch_patch7_v2
.\A1\.venv\Scripts\python.exe -u .\E2\train_e2.py --variant custom_rows --epochs 10 --batch-size 64 --output .\E2\results\custom_rows_v2
```

Script train yêu cầu JSON kiểm tra MSA đạt và khớp source hash. Khi kiểm tra lại, dùng đường dẫn JSON mới qua `check_msa.py --output`, rồi truyền đường dẫn đó bằng `train_e2.py --msa-check`. Resume dùng đúng lệnh train ban đầu kèm `--resume`. SHA256 dùng bytes nguồn, vì vậy code Python trong E2 được lưu LF qua `.gitattributes`.

Đánh giá các checkpoint đã công bố theo ba thư mục `_v1` bằng lệnh sau. `evaluate_e2.py` hiện đọc cố định ba lượt `_v1`. Đánh giá các lượt tên khác cần điều chỉnh đường dẫn lượt chạy trong script trước khi thực hiện.

```powershell
.\A1\.venv\Scripts\python.exe -u .\E2\evaluate_e2.py --output .\E2\results\evaluation_review_v2
```

## Checkpoint và báo cáo

Ba checkpoint đã được đánh giá nằm tại `results/custom_patch7_v1/best.pt`, `results/pytorch_patch7_v1/best.pt`, `results/custom_rows_v1/best.pt` trên máy thực nghiệm. Ba checkpoint đã phát hành tại [Release E2](https://github.com/Bui-Tien-Duc/CO5085-Image-Segmentation/releases/tag/e2-fashionmnist-v1). SHA256 của cả ba asset đã đối chiếu khớp với kết quả đánh giá test. SHA256 checkpoint được ghi trong từng `results/evaluation_final/<variant>/test_metrics.json`.

[PDF chung E1–E3](../reports/exercises.pdf) hiện có kết quả E1 và E2, cùng trạng thái chuẩn bị E3. Báo cáo HTML thực nghiệm đang có trong `results/evaluation_final/E2_report.html`.

## Tài liệu

- PyTorch MultiheadAttention https://docs.pytorch.org/docs/2.11/generated/torch.nn.MultiheadAttention.html

Việc sử dụng AI hỗ trợ chuẩn bị code và biên tập nội dung cần được khai báo trong báo cáo theo quy định môn học. Người thực hiện cần rà soát, giải thích và bảo vệ được code cùng số liệu thực nghiệm.

