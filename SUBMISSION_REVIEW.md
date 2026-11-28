# Rà soát hồ sơ CO5085 ngày 28/11/2026

Đối chiếu assignment1-vne, assignment2-vne và exercise-vne-1 với nhánh main tại commit 127be41. Đây là kiểm tra hồ sơ kỹ thuật, không xác nhận điểm hoặc việc tiếp nhận bài sau hạn.

| Phần | Bằng chứng hiện có | Phần cần lưu ý |
|---|---|---|
| A1 | ResNet-18 scratch/head/partial/full và ViT head; config/history/test metrics; Word/PDF; năm checkpoint qua Releases | Video chỉ khuyến nghị, chưa tìm thấy video A1. Một seed, 10 epochs; chưa có số đo bộ nhớ thống nhất |
| A2 | U-Net và UNet++; test mIoU/Dice; paper; Word/PDF; video MP4 và checkpoint UNet++ qua Releases | Chưa tìm thấy checkpoint U-Net trong assets công khai. Không khẳng định giấy phép ảnh CamVid từ license repo code |
| E1 | Softmax/MLP/CNN và Dropout; test metrics, hình và bốn checkpoint | Một seed; không tuyên bố tái lập đầy đủ paper Dropout |
| E2 | Custom/PyTorch MSA, patch/rows; kiểm tra tương đương; kết quả và ba checkpoint | Hai tokenization đáp ứng mức tối thiểu; External Attention chưa thực hiện |
| E3 | LSTM/GRU cùng chuỗi hàng; so sánh MLP/CNN E1; kết quả và hai checkpoint | Không cần cách biểu diễn thứ hai khi đã so LSTM/GRU cùng biểu diễn; RAU chưa thực hiện |
| PDF chung | reports/exercises.pdf đã có trên repository | Giữ đây là PDF chung E1–E3; các PDF A1/A2 riêng vẫn được liên kết |

## Video và sản phẩm

- [Video A2 đã phát hành](https://github.com/Bui-Tien-Duc/CO5085-Image-Segmentation/releases/tag/Video-a2-camvid-v1): A2_Demo_UNet_UNetPP_Bui_Tien_Duc_2680018.mp4, 42.273.636 bytes, trạng thái uploaded. Kiểm tra metadata chưa bao gồm nghe/xem toàn bộ video.
- A1 chỉ khuyến nghị video; E1–E3 không bắt buộc video trong đề đã đối chiếu.
- GitHub Actions của commit 127be41: pages build and deployment completed/success.
- Có 15 checkpoint công khai: A1 năm, E1 bốn, E2 ba, E3 hai, A2 UNet++ một.

## Những chỉnh sửa trong gói này

1. Sửa hai bảng phụ README A1 bị thiếu tiêu đề cột trainable.
2. Đồng bộ trạng thái protocol A1 với năm cấu hình đã chạy, giữ rõ ma trận tám cấu hình là kế hoạch ban đầu.
3. Xóa câu mâu thuẫn về PDF chung trên website; thêm tên hai giảng viên theo đề.
4. Bổ sung nguồn CamVid gốc, phân biệt 32 lớp gốc với bản dùng 11 lớp, thêm link tải video trực tiếp.
5. Bổ sung nguồn Fashion-MNIST chính thức và giấy phép MIT của kho chính thức.

## Việc người thực hiện cần kiểm tra

- Xem PDF qua website và phát video A2 để kiểm tra hình, âm thanh, nội dung; chưa kết luận chất lượng video chỉ từ metadata.
- Nếu muốn người khác tái lập baseline U-Net, công bố đúng A2/results/best_unet.pt đã đánh giá lên Release và ghi SHA256. Không lấy last.pt hoặc checkpoint của lượt mới thay thế. Không cần train lại.
- Rà lại khai báo AI đúng mức hỗ trợ thực tế và tự kiểm tra code, số liệu; đề không cho nộp sản phẩm phần lớn do AI tạo.
- Hồ sơ đăng ký nhóm trên LMS và việc tiếp nhận bài sau hạn cần người học tự xác nhận; không kiểm chứng được từ repository.

## Nguồn chính thức

- MedMNIST: https://medmnist.com/ — PathMNIST theo CC BY 4.0, đã có trong README A1; không phải mục còn thiếu hoàn toàn.
- Fashion-MNIST: https://github.com/zalandoresearch/fashion-mnist — MIT trong kho chính thức.
- CamVid: https://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/ — nguồn gốc và citation; chưa xác nhận giấy phép tiêu chuẩn cụ thể từ trang đã đọc.

Không thay đổi số liệu, script train/evaluate hoặc checkpoint trong gói này. Không cần chạy lại thực nghiệm.
