# Bài tập E1–E3 môn CO5085

Bùi Tiến Đức · MSSV 2680018

Đã hoàn thành huấn luyện và đánh giá test E1–E3 trên Fashion-MNIST. Dùng chung split 54.000 ảnh train, 6.000 validation và 10.000 test, seed 42. Checkpoint được chọn theo validation Accuracy cao nhất, hòa thì giữ epoch sớm nhất.

| Bài | Nội dung | Kết quả test |
|---|---|---|
| E1 | Softmax, MLP, CNN, MLP Dropout | CNN Accuracy 91,28%, Macro-F1 91,26% |
| E2 | Custom/PyTorch MSA, patch và rows | Custom rows Accuracy 88,15%, Macro-F1 87,93% |
| E3 | LSTM và GRU trên chuỗi hàng | GRU Accuracy 89,75%, Macro-F1 89,69% |

- [Code và kết quả E1](../E1/README.md)
- [Code và kết quả E2](../E2/README.md)
- [Code và kết quả E3](../E3/README.md)
- [Báo cáo PDF chung](../reports/exercises.pdf)
- [Protocol thực nghiệm](PROTOCOL.md)
- [Thống kê dữ liệu](results/dataset_summary.json)

Các kết quả thuộc cấu hình một seed và 10 epochs. Cần đọc bảng kết quả đầy đủ, phân tích từng lớp và hạn chế trong báo cáo chung. AI hỗ trợ chuẩn bị code và biên tập nội dung. Người thực hiện cần rà soát, hiểu và bảo vệ được code cùng số liệu theo quy định môn học.


## Nguồn dữ liệu

Fashion-MNIST: Han Xiao, Kashif Rasul và Roland Vollgraf, Zalando Research, 2017. [Repository chính thức](https://github.com/zalandoresearch/fashion-mnist) công bố giấy phép MIT; giữ thông báo bản quyền và giấy phép khi phân phối lại nội dung thuộc giấy phép này. Split train/validation nội bộ và chuẩn hóa được mô tả trong [PROTOCOL.md](PROTOCOL.md).

Đề E1–E3 không bắt buộc video. Báo cáo chung và code từng bài là sản phẩm chính. External Attention và Recurrent Attention Unit là hướng đọc mở rộng, chưa có thực nghiệm tái hiện được xác nhận.
