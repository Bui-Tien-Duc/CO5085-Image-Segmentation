# Protocol A1.1

Tài liệu giữ kế hoạch A1.1 và cập nhật phạm vi A1.2 đã thực hiện ngày 28/11/2026. Ma trận tám cấu hình bên dưới là kế hoạch ban đầu; kết quả đã công bố gồm năm cấu hình.

## Dữ liệu
PathMNIST 28×28 RGB, 9 lớp; train 89996, validation 10004, test 7180. License CC BY 4.0. Nguồn https://medmnist.com/ ; file chính thức https://zenodo.org/records/10519652/files/pathmnist.npz?download=1 . MD5 dự kiến a8b06965200029087d5bd730944a56c1. Giữ nguyên split. Chín lớp thấp hơn mức ưu tiên ≥10 của đề; giải thích trong báo cáo. Không đổi dataset sau A1.1 nếu chưa được phép theo đề.

## Mô hình và preprocessing dự kiến
- CNN: torchvision ResNet-18, ResNet18_Weights.IMAGENET1K_V1.
- ViT: google/vit-base-patch16-224, đầu ra 9 lớp.
- Resize trực tiếp 224×224, bilinear; train lật ngang p=0.5; val/test không augmentation ngẫu nhiên.
- ResNet: mean [0.485,0.456,0.406], std [0.229,0.224,0.225].
- ViT: mean [0.5,0.5,0.5], std [0.5,0.5,0.5]; kiểm tra lại processor của checkpoint khi hiện thực.
- Dùng cùng preprocessing cho bản scratch tương ứng. Không gọi normalization khác nhau là hoàn toàn cùng đầu vào.
- Nguồn và recipe pretraining khác nhau có thể ảnh hưởng so sánh; không quy mọi chênh lệch cho kiến trúc.

## Ma trận thí nghiệm
| Chế độ | ResNet-18 | ViT-Base/16 | LR dự kiến |
|---|---|---|---|
| Scratch | Ngẫu nhiên, train toàn bộ | Ngẫu nhiên, train toàn bộ | 1e-4 |
| Pretrained head | fc | classifier | 1e-3 |
| Pretrained partial | layer4 + fc | 2 encoder block cuối + layernorm cuối + classifier | 1e-5 |
| Pretrained full | Toàn bộ | Toàn bộ | 1e-5 |

AdamW, weight_decay=0.01, CrossEntropyLoss, LR cố định; batch=2, dự kiến 10 epochs/cấu hình; AMP trên CUDA; num_workers=0. Seed=42 cho random, NumPy, torch và DataLoader. Ngân sách 10 epochs chưa bảo đảm hội tụ. Nếu cần thay đổi chỉ dùng validation và lưu cấu hình mới trước đánh giá test.

Với head-only và partial CNN, các module backbone bị freeze giữ ở eval để BatchNorm không cập nhật running statistics. Kiểm tra requires_grad, gradient và số tham số trainable cho từng chế độ. Scratch không nạp pretrained.

## Đánh giá
Chọn validation Macro-F1 cao nhất; tie-break validation loss thấp hơn. F1 trên đủ 9 lớp với zero_division=0. Sau chốt cấu hình đánh giá toàn bộ test: Accuracy, Macro-F1, confusion matrix, lỗi điển hình. Ghi thời gian train tách tải model và VRAM cấp phát bằng cùng phương pháp; số tham số tổng/trainable. Không lấy test để chọn LR, epochs hoặc checkpoint.

## Phạm vi A1.2 đã thực hiện

Đã huấn luyện và đánh giá năm cấu hình trên split PathMNIST nêu trên:

| Cấu hình | Test Accuracy | Test Macro-F1 | Tham số trainable |
|---|---:|---:|---:|
| ResNet-18 scratch | 86,04% | 78,89% | 11.181.129 |
| ResNet-18 head | 82,77% | 76,20% | 4.617 |
| ResNet-18 partial | 86,00% | 80,04% | 8.398.345 |
| ResNet-18 full | 86,60% | 78,32% | 11.181.129 |
| ViT head | 90,24% | 85,92% | 6.921 |

Mỗi cấu hình 10 epochs, một seed. Chọn checkpoint bằng validation Macro-F1, hòa thì dùng validation loss thấp hơn. Thời gian công bố là tổng train và validation; không đồng nhất với thời gian chỉ vòng lặp train của E2/E3. Không có số liệu VRAM đo thống nhất cho cả năm cấu hình để kết luận về bộ nhớ.

ResNet-18 đã có scratch và ba chế độ pretrained: head, partial, full. ViT scratch/partial/full là phạm vi mở rộng chưa thực hiện. Learning rate và nguồn pretrained khác nhau; không quy toàn bộ chênh lệch cho kiến trúc hoặc pretraining. Không tái lập đầy đủ paper gốc.

- [Kết quả, môi trường và lệnh tái lập](README.md)
- [Báo cáo A1.2](../reports/A1_2_Bui_Tien_Duc_2680018.pdf)
- [Nguồn dữ liệu MedMNIST và điều kiện CC BY 4.0](https://medmnist.com/)

Các file kiểm tra pipeline chỉ là minh chứng kỹ thuật ban đầu, không thay thế kết quả đánh giá đầy đủ. Detection là bài thực hành riêng, không thuộc so sánh A1.
