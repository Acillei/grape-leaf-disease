# Model Card

## Phạm vi

Bốn mô hình được đánh giá trên bốn lớp bệnh lá nho với Macro-F1 là chỉ số chính. Mục đích là so sánh phương pháp học máy truyền thống trên đặc trưng thủ công với CNN, không phải công cụ chẩn đoán y sinh/nông nghiệp tự động.

## Mô hình

- **M0 DummyClassifier:** baseline uniform, dùng để xác định mức ngẫu nhiên.
- **M1 SVM-RBF:** đặc trưng HSV, GLCM và LBP, tổng 122 chiều; siêu tham số lấy từ cấu hình C01, không tuning.
- **M2 Custom CNN:** kiến trúc CNN đã duyệt, huấn luyện theo C01, không augmentation.
- **M3 MobileNetV2:** backbone ImageNet đóng băng và classifier head theo C01; kết quả được so sánh mô tả với M1.

Seed nghiên cứu là 42, 123 và 2026; Benchmark chính thức ghi nhận 87 lượt fit và 12 lượt Test. XAI gồm KernelSHAP cho mô hình đặc trưng và Grad-CAM cho CNN trên 20 ảnh Test, 5 ảnh mỗi lớp.

## Kết quả

Macro-F1 Test trung bình tính từ CSV chính thức là M0 24,81%, M1 98,42%, M2 92,48% và M3 98,74%. Benchmark có 87 fit và 12 đánh giá Test; Pilot partial được lưu riêng, có `official_result: false`.

H1 về ưu thế Macro-F1 của M2 so với M1 không được dữ liệu thực nghiệm ủng hộ. M3 chỉ được diễn giải mô tả; không tuyên bố khác biệt có ý nghĩa thống kê với M1.

## Rủi ro và giới hạn

PlantVillage có thể không đại diện cho ảnh thực địa. Sai lệch nền, điều kiện chụp và phân bố lớp có thể làm hiệu năng giảm ngoài miền dữ liệu. Grad-CAM/SHAP là công cụ diễn giải hỗ trợ, không chứng minh quan hệ nhân quả. Mô hình không thay thế chuyên gia hoặc quy trình kiểm định độc lập.
