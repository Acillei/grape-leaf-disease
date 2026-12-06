# DATA CARD: TẬP DỮ LIỆU NHẬN DIỆN BỆNH LÁ NHO (PLANTVILLAGE SUBSET)

## 1. Thông tin tổng quan & Nguồn gốc
- **Tên tập dữ liệu:** Grape Leaf Disease Subset (trích xuất từ `mohanty/PlantVillage`).
- **Nguồn truy xuất:** Hugging Face Hub (`https://huggingface.co/datasets/mohanty/PlantVillage`), cấu hình `color`, mã phiên bản khóa cứng (revision): `9e97599868962bd0079b8db4b7f1efa9185fa1e7`.
- **Tài liệu khoa học gốc:** Hughes & Salathé (2015), *arXiv:1511.08060*; Mohanty et al. (2016), *Frontiers in Plant Science*.
- **Giấy phép sử dụng:** `CC BY-SA 3.0` (theo hồ sơ công bố tại kho nguồn Hugging Face).
- **Mục đích sử dụng trong đề tài:** Đánh giá thực nghiệm có đối chứng hiệu năng phân loại, khả năng diễn giải (XAI) và chi phí tính toán giữa học máy truyền thống (`SVM-RBF`) và mạng nơ-ron tích chập (`Custom CNN`, `MobileNetV2`).

## 2. Quy mô, Cấu trúc & Phân phối lớp
- **Định dạng ảnh:** Ảnh màu RGB, kích thước gốc `256 × 256` pixel; được chuẩn hóa kích thước bằng nội suy song tuyến (`bilinear`) về `128 × 128` pixel trước khi đưa vào mô hình, **không áp dụng tăng cường dữ liệu (Data Augmentation)**.
- **Tổng số mẫu hợp lệ sau kiểm tra chất lượng (QC):** **4.062 ảnh** (4.062 mã băm `SHA-256` duy nhất, không có ảnh lỗi giải mã hoặc xung đột nhãn).
- **Phân phối dữ liệu theo từng tập (Protocol v1.1):**


| Mã nhãn | Tên lớp | Tổng số ảnh | Tỷ lệ (%) | Development | Test | Tập con XAI khóa |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 0 | Black rot | 1.180 | 29,05% | 936 | 244 | 40 |
| 1 | Esca (Black Measles) | 1.383 | 34,05% | 1.115 | 268 | 40 |
| 2 | Healthy | 423 | 10,41% | 339 | 84 | 40 |
| 3 | Leaf blight | 1.076 | 26,49% | 860 | 216 | 40 |
| **Tổng** | **4 lớp** | **4.062** | **100%** | **3.250** | **812** | **160** |


## 3. Quy trình kiểm soát chất lượng & Chống rò rỉ dữ liệu
- **Phát hiện trùng lặp & Gom nhóm lá:** Kết hợp định danh `leaf_id` từ metadata nguồn với mã băm `SHA-256` và băm cảm nhận `pHash 64-bit` (khoảng cách Hamming ≤ 6). Trong 57 cặp ứng viên gần trùng: 4 cặp cùng nhãn (Hamming ≤ 4) được tự động gom nhóm, 4 cặp gom sau rà soát trực quan, 24 cặp tách riêng và 25 cặp xử lý xung đột. Toàn bộ 4.062 ảnh được gom thành **1.326 nhóm ảnh (group_id)**. Các nhóm được xác định dựa trên metadata và kết quả kiểm tra ảnh gần trùng, không đồng nghĩa với 1.326 cá thể lá độc lập về mặt sinh học.

- **Chiến lược chia tập:** Sử dụng `StratifiedGroupKFold` (`random_state=42`) chia nguyên vẹn theo `group_id` thành 3.250 ảnh Development (1.061 nhóm) và 812 ảnh Test độc lập (265 nhóm). Giao tập `image_id`, `group_id` và `SHA-256` giữa Development và Test bằng rỗng. 
Tập Test được khóa trong quá trình lựa chọn cấu hình và đánh giá chéo trên Development. Các cấu hình cuối cùng được xác định trước khi đánh giá trên Test. Benchmark chính thức ghi nhận 75 lượt fit CV, 12 lượt refit và 12 lượt đánh giá Test.

## 4. Giới hạn dữ liệu & Lưu ý đạo đức
- **Điều kiện thu thập phòng thí nghiệm:** Ảnh được chụp trên nền xám/tím đồng nhất dưới ánh sáng kiểm soát; không đại diện trực tiếp cho điều kiện thực địa tại vườn nho (nền phức tạp, lá chồng chéo, biến thiên ánh sáng tự nhiên).

- **Khuyết thiếu metadata lớp Healthy:** Toàn bộ 423 ảnh thuộc lớp Healthy không có leaf_id được xác minh từ nguồn. Quy trình kiểm tra ảnh gần trùng bằng pHash giúp giảm nguy cơ rò rỉ, nhưng không bảo đảm loại bỏ hoàn toàn khả năng các ảnh thuộc cùng một lá xuất hiện ở những nhóm khác nhau.

- **Hạn chế nhãn:** Bộ dữ liệu chỉ có nhãn phân loại cấp độ toàn ảnh, không có mặt nạ phân đoạn vùng tổn thương (`lesion segmentation mask`) hay thông tin giai đoạn tiến triển bệnh.
