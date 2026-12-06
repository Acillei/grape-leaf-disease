# Data Card

## Dataset

Nguồn là [mohanty/PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage), configuration `color`, revision `9e97599868962bd0079b8db4b7f1efa9185fa1e7`. Giấy phép công bố: CC BY-SA 3.0. Snapshot cục bộ được ghi nhận 4.062 ảnh thuộc bốn lớp: Black rot 1.180, Esca 1.383, Healthy 423 và Leaf blight 1.076.

## Tiền xử lý và grouping

Ảnh được kiểm tra khả năng giải mã, kích thước và image ID. Mỗi ảnh có SHA-256; pHash 64-bit dùng để phát hiện gần trùng. Union-Find gom các ảnh có leaf_id hợp lệ, SHA-256 trùng tuyệt đối, hoặc pHash cùng nhãn với Hamming không quá 4. Ứng viên Hamming 5–6 và xung đột khác nhãn được giữ trong log/contact sheet để duyệt, không tự xóa. leaf_id dạng fallback không được xem là metadata lá gốc.

## Chia dữ liệu

Holdout Test khóa gồm 812 ảnh và 265 nhóm; Development gồm 3.250 ảnh. Holdout dùng StratifiedGroupKFold 5-fold với shuffle và random_state 42, chọn fold đầu tiên. Development CV dùng 5 fold với seed 42, 123 và 2026. XAI sử dụng 20 ảnh Test, 5 ảnh/lớp. Không augmentation.

## Leakage control

Đã kiểm tra overlap giữa Test và Development theo image_id, group_id và SHA-256; các manifest khớp cả `checksums.sha256` và `results/benchmark/environment.json`. Mỗi fold CV của ba seed 42, 123 và 2026 không có giao nhóm train/validation.

## Hạn chế và thiên lệch

PlantVillage là dữ liệu ảnh lá được thu thập trong điều kiện tương đối kiểm soát. Nền, ánh sáng, góc chụp, giống cây và cách gán nhãn có thể tạo bias. Hiệu năng trên bộ này không bảo đảm khi triển khai ở vườn nho thực địa, nơi có che khuất, nền phức tạp, bệnh đồng thời và chất lượng ảnh không đồng đều. Kết quả chỉ hỗ trợ nghiên cứu, không thay thế chuyên gia.
