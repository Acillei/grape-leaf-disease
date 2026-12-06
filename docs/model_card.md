# MODEL CARD: HỆ MÔ HÌNH ĐỐI CHỨNG NHẬN DIỆN BỆNH LÁ NHO (M0 – M3)

## 1. Thông tin chung & Mục đích thiết kế
- **Tên hệ mô hình:** Bộ 4 mô hình đối chứng thực nghiệm phân loại ảnh lá nho thuộc 4 lớp (`Black rot`, `Esca`, `Healthy`, `Leaf blight`).
- **Phạm vi nghiên cứu:** Xây dựng theo Giao thức **Protocol v1.1** (Dự án 10 – PPNCKH trong Khoa học Tự nhiên) nhằm so sánh công bằng giữa học máy truyền thống sử dụng đặc trưng thủ công và mạng nơ-ron tích chập (CNN) trên cùng quy trình chia tập chống rò rỉ.
- **Mục đích sử dụng phù hợp:** Nghiên cứu học thuật, đánh giá phương pháp luận và sàng lọc hỗ trợ ban đầu trên ảnh lá nho tách nền chuẩn hóa (`128 × 128` RGB).
- **Chống chỉ định:** Không sử dụng để chẩn đoán bệnh học tự động ngoài vườn nho thực địa hoặc thay thế khuyến nghị sử dụng thuốc bảo vệ thực vật của chuyên gia nông học.

## 2. Kiến trúc và Cấu hình các mô hình (`M0 – M3`)
- **M0 – Dummy Classifier (Đối chứng ngẫu nhiên):** Chiến lược `uniform`, dự đoán ngẫu nhiên đều 4 lớp ($P = 0,25$), không sử dụng đặc trưng ảnh.
- **M1 – SVM-RBF trên đặc trưng thủ công (Cấu hình thắng `C02`):**
  - *Đầu vào:* Vector 122 chiều trích xuất từ ảnh RGB `128 × 128` gồm: **HSV** (54 chiều: mean, SD và histogram 16 bin/kênh), **GLCM** (40 chiều: 5 đại lượng trên 32 mức xám, khoảng cách 1–2, 4 hướng) và **Uniform LBP** (28 chiều: $(P=8, R=1)$ và $(P=16, R=2)$).
  - *Bộ phân loại:* Chuẩn hóa `StandardScaler` học riêng trên tập Train từng fold $\rightarrow$ `SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced')`.
- **M2 – Custom CNN huấn luyện từ đầu (Cấu hình thắng `C01`):**
  - *Kiến trúc:* 3 khối `Conv2D(32/64/128, kernel 3×3, ReLU, He normal)` + `MaxPooling2D(2×2)` $\rightarrow$ `GlobalAveragePooling2D` $\rightarrow$ `Dropout(0.3)` $\rightarrow$ `Dense(4, softmax)`. Tổng **93.764 tham số**; chuẩn hóa pixel `[0, 1]`; huấn luyện bằng Adam (`LR=0,001`), batch 32, trọng số lớp cân bằng, refit `14 epoch`.
- **M3 – MobileNetV2 Học chuyển giao (Cấu hình thắng `C01`):**
  - *Kiến trúc:* Backbone `MobileNetV2` tiền huấn luyện trên ImageNet (`alpha=1.0`, đóng băng toàn bộ 2.257.984 tham số) $\rightarrow$ `GlobalAveragePooling2D` $\rightarrow$ `Dropout(0.3)` $\rightarrow$ `Dense(4, softmax)` (**5.124 tham số cập nhật**, tổng 2.263.108 tham số); chuẩn hóa pixel `[-1, 1]`; Adam (`LR=0,001`), refit `15 epoch`.

## 3. Hiệu năng định lượng & Chi phí tính toán (Tập Test độc lập – 812 ảnh)

| Mô hình | Accuracy (3 seed) | Macro-F1 (3 seed) | Macro-F1 Seed 42 (95% CI) | Số lỗi Test (Seed 42) | Fit Refit (s) | Median Latency (ms) | File (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M0** | 25,94% | 24,81% | 25,07% `[22,16–27,77]` | — | 0,0008 | 0,23 | 0,00059 |
| **M1** | 98,28% | 98,42% | 98,42% `[97,45–99,30]` | 14 / 812 | 0,306 (+cache) | 18,08 | 0,92 |
| **M2** | 91,75% | 92,48% | 92,26% `[88,85–95,11]` | 66 / 812 | 33,94 | 2,61 | 1,12 |
| **M3** | **98,44%** | **98,74%** | **98,81%** `[98,07–99,48]` | **12 / 812** | 32,20 | 7,41 | 9,24 |

*Ghi chú môi trường:* Thời gian refit được tính trung bình trên ba seed (42, 123, 2026). Độ trễ và dung lượng mô hình được báo cáo tại seed 42. Độ trễ được đo với batch size = 1, warm-up 20 ảnh, trong môi trường Google Colab sử dụng GPU NVIDIA Tesla T4.

Đối với M1, độ trễ bao gồm trích xuất 122 đặc trưng trên CPU, chuẩn hóa và dự đoán. Thời gian refit của M1 chưa bao gồm chi phí tạo bộ nhớ đệm đặc trưng. M0 không sử dụng thông tin ảnh đầu vào nên độ trễ của M0 chỉ mang tính tham chiếu.

## 4. Phân tích lỗi, Khả năng diễn giải & Giới hạn
- **Phân tích lỗi:** Tại seed 42, M1, M2 và M3 lần lượt có 14, 66 và 12 dự đoán sai trên 812 ảnh Test. Cặp lớp Esca và Black rot có sự nhầm lẫn đáng chú ý, đặc biệt ở M2 với 34/66 lỗi (51,52%) là ảnh Esca bị dự đoán thành Black rot. Nguyên nhân cụ thể của sự nhầm lẫn chưa được kiểm chứng bằng thực nghiệm chuyên biệt.
- **Khả năng diễn giải (XAI trên 20 ảnh Test):** KernelSHAP trên M1 ghi nhận giá trị tuyệt đối SHAP trung bình của nhóm HSV là 0,01074, tiếp theo là GLCM (0,00916) và LBP (0,00819). Grad-CAM trên M2 (lưới 32 × 32) và M3 (lưới 4 × 4) cho phép quan sát các vùng ảnh liên quan đến dự đoán. Một số bản đồ nhiệt bao phủ vùng có biểu hiện tổn thương, trong khi một số khác mở rộng sang vùng lá xanh, cuống hoặc phông nền. Các kết quả chỉ mang tính diễn giải mô tả, không chứng minh quan hệ nhân quả hoặc khả năng định vị chính xác vùng bệnh.
- **Rủi ro khái quát hóa:** Hiệu năng cao trên PlantVillage chưa được kiểm chứng trên ảnh chụp ngoài thực địa; không có mặt nạ tổn thương chuẩn để định lượng độ chính xác định vị của Grad-CAM.
- **Giới hạn thực nghiệm:** Kết quả phụ thuộc vào giao thức phân chia dữ liệu, kích thước ảnh 128 × 128, ngân sách huấn luyện và môi trường phần cứng đã sử dụng. Nghiên cứu chưa được tái lập toàn trình trong một môi trường độc lập. Kết quả không đủ cơ sở để khẳng định một mô hình vượt trội trong mọi điều kiện sử dụng.
