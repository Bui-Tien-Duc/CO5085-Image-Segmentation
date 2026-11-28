# E3 LSTM và GRU trên Fashion MNIST

Bùi Tiến Đức · 2680018 · CO5085

## Phạm vi

Ảnh trở thành chuỗi 28 hàng từ trên xuống, mỗi hàng 28 đặc trưng. LSTM và GRU một chiều dùng hidden size 128, một tầng, hidden state cuối qua Linear 10 lớp. Không Dropout. Dùng split E1 gồm 54.000 train, 6.000 validation và normalization train đã lưu. Script train chỉ mở partition train của Fashion-MNIST.

Cấu hình dự kiến Adam 0.001, batch 64, 10 epochs, seed 42, float32, weight decay 0. Chọn checkpoint theo validation Accuracy cao nhất, hòa giữ epoch sớm nhất. Cùng hidden size tạo số tham số khác nhau giữa LSTM và GRU, cần báo cáo số tham số thực tế cùng kết quả.

Code đã kiểm tra cú pháp. Các kiểm tra PyTorch/GPU cần chạy trên máy thực nghiệm.

## Chạy tại gốc dự án

Giải nén gói để có E3/models.py, E3/check_e3.py và E3/train_e3.py. Dùng môi trường A1/.venv hiện có.

```powershell
.\A1\.venv\Scripts\python.exe -u .\E3\check_e3.py
.\A1\.venv\Scripts\python.exe -u .\E3\train_e3.py --variant lstm --smoke --output .\E3\results\lstm_smoke_v1
.\A1\.venv\Scripts\python.exe -u .\E3\train_e3.py --variant gru --smoke --output .\E3\results\gru_smoke_v1
```

Đợi E3 CHECK và cả hai SMOKE CHECK đạt trước khi chạy chính thức. Nếu một bước lỗi, kiểm tra log tại bước đó.

```powershell
.\A1\.venv\Scripts\python.exe -u .\E3\train_e3.py --variant lstm --epochs 10 --batch-size 64 --output .\E3\results\lstm_v1
.\A1\.venv\Scripts\python.exe -u .\E3\train_e3.py --variant gru --epochs 10 --batch-size 64 --output .\E3\results\gru_v1
```

Chạy tuần tự. Nếu gián đoạn, dùng đúng lệnh cùng thư mục và thêm --resume. Script phục hồi epoch đã hoàn thành cùng optimizer và RNG. Epoch đang chạy khi ngắt sẽ được lặp lại. last.pt là trạng thái gốc, các file summary/history/best được xuất lại từ trạng thái đó khi resume. Giữ nguyên code, cấu hình và JSON kiểm tra trong thời gian train.

Checkpoint có config, epoch và model. Lượt hoàn thành có summary status completed và checkpoint_reload ok. Kết quả smoke chỉ kiểm tra pipeline. Sau hai lượt chính thức, gửi config.json, history.csv và summary.json để chuẩn bị đánh giá test. Baseline dùng MLP/CNN E1 đã đánh giá.

Chương E3 sẽ bổ sung bảng Accuracy, Macro-F1, số tham số, thời gian, đường cong và phân tích lỗi trong reports/exercises.pdf sau thực nghiệm. Quy định môn học yêu cầu khai báo hỗ trợ AI và người nộp hiểu, bảo vệ được code cùng số liệu.
