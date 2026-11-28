# Protocol thực nghiệm E1–E3

Bùi Tiến Đức · MSSV 2680018 · CO5085

Protocol mô tả cấu hình đã sử dụng cho các lượt thực nghiệm E1–E3 được công bố.

## Dữ liệu và tiền xử lý

- Fashion-MNIST dùng chung cho E1, E2 và E3, gồm 10 lớp ảnh xám 28×28.
- Chia 60.000 ảnh train chính thức thành 54.000 train và 6.000 validation với seed 42. Đánh giá trên 10.000 ảnh test chính thức sau khi chốt cấu hình.
- Chỉ số split lưu tại `Exercises/splits/fashion_mnist_seed42.npz` với SHA256 `fb9fbd556d6e05d04035db8851b5ebf1c0441424cf953e624dac0a13a706514a`.
- Chia pixel cho 255, sau đó chuẩn hóa với mean `0.2858857184540482` và std `0.3529602921170978`, tính từ 54.000 ảnh train.
- Giữ ảnh 28×28. Các lượt E1–E3 đã công bố dùng tiền xử lý trên và không augmentation.
- Thống kê và phân bố lớp lưu tại `Exercises/results/dataset_summary.json` và `Exercises/results/class_distribution.csv`.

## Huấn luyện và chọn checkpoint

- Mỗi cấu hình chạy 10 epochs, batch size 64, seed 42, Adam learning rate 0.001 và weight decay 0.
- Vòng lặp PyTorch gồm forward, CrossEntropyLoss, backward và optimizer.step. Loss nhận logits trực tiếp.
- Chọn `best.pt` theo validation Accuracy cao nhất. Nếu hòa, giữ epoch sớm nhất.
- Dùng checkpoint đã chọn để đánh giá test. Báo cáo Accuracy, Macro-F1, số tham số, đường cong học, confusion matrix và các ảnh lỗi.
- E2 và E3 lưu `last.pt` kèm optimizer, lịch sử và RNG để resume từ epoch đã hoàn thành. Epoch đang chạy khi gián đoạn được lặp lại.
- Cấu hình từng lượt lưu trong `config.json`, lịch sử trong `history.csv`, trạng thái trong `summary.json`.

## E1

So sánh Softmax trên ảnh flatten, MLP và CNN. Có lượt đối chứng MLP với Dropout 0,5. Test Accuracy lần lượt là 84,23%, 88,40%, 91,28% và 87,31%. Kết quả chi tiết nằm trong `E1/results/evaluation_final`.

## E2

Ba cấu hình gồm `custom_patch7`, `pytorch_patch7` và `custom_rows`. Patch 7×7 tạo 16 token có 49 pixel mỗi token. Rows tạo 28 token có 28 pixel mỗi token.

Embedding 64, 4 heads, 2 encoder blocks, FFN 128, Dropout 0, positional embedding học được, LayerNorm và mean pooling. Đã kiểm tra custom/PyTorch cùng trọng số và đầu vào, đối chiếu đầu ra, gradient đầu vào và gradient tham số trên CPU float64 và CUDA float32. Kiểm tra thứ tự token và checkpoint reload đạt.

Test Accuracy lần lượt 86,85%, 86,90% và 88,15%. Kết quả chi tiết nằm trong `E2/results/evaluation_final`.

## E3

Ảnh thành chuỗi 28 hàng từ trên xuống, mỗi bước có 28 đặc trưng. LSTM và GRU một chiều, hidden size 128, một tầng. Hidden state cuối qua Linear 10 lớp.

Cả hai checkpoint tốt nhất tại epoch 9. Test Accuracy LSTM 89,05%, GRU 89,75%. So sánh với MLP và CNN E1 trên cùng split. Kết quả chi tiết nằm trong `E3/results/evaluation_final`.

## Tái lập và phạm vi kết luận

Môi trường thực nghiệm dùng PyTorch 2.11.0+cu128 và NVIDIA GeForce RTX 3050 Ti Laptop GPU. E2 và E3 dùng float32, tắt AMP. Các lượt chỉ dùng một seed và 10 epochs. Một số phép toán CUDA có thể phát sinh cảnh báo về tính xác định, nên cùng seed chưa bảo đảm kết quả giống từng bit.

Thời gian E2/E3 là tổng vòng lặp train, chưa gồm validation và lưu checkpoint. So sánh thời gian chỉ áp dụng cho môi trường và lượt đo đã ghi nhận.

Checkpoint được công bố trong GitHub Releases. SHA256 được ghi trong các file test metrics. Code E2/E3 dùng quy tắc xuống dòng LF để giữ source hash ổn định. README từng bài chứa lệnh kiểm tra, train, resume và evaluate.

Báo cáo chung tại `reports/exercises.pdf` có khai báo hỗ trợ AI. Người thực hiện cần tự rà soát nội dung và bảo vệ được code, phương pháp và số liệu theo quy định môn học.
