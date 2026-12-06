# Đánh giá mô hình nhận diện bệnh lá nho

Mã nguồn phục vụ đề tài **Đánh giá thực nghiệm hiệu năng và khả năng diễn giải của mạng nơ-ron tích chập (CNN) so với học máy truyền thống trên đặc trưng thủ công trong nhận diện bệnh lá nho**. Repository tuân thủ Protocol Freeze v1.1.

## Mục tiêu

So sánh Macro-F1 và khả năng diễn giải của bốn mô hình trên bốn lớp bệnh lá nho, với chia dữ liệu theo nhóm để hạn chế rò rỉ giữa cùng lá/trùng ảnh.

## Dữ liệu và giao thức

- Dataset: [mohanty/PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage), configuration `color`.
- Revision khóa: `9e97599868962bd0079b8db4b7f1efa9185fa1e7`.
- Giấy phép công bố: CC BY-SA 3.0.
- Lớp: Black rot, Esca, Healthy, Leaf blight.
- Tổng: 4.062 ảnh; Development: 3.250; Test khóa: 812.
- Nhóm: 1.326; nhóm Test: 265.
- Holdout: StratifiedGroupKFold 5-fold, shuffle=True, random_state=42; CV Development dùng 5-fold với seed 42, 123, 2026.
- Không augmentation; chỉ số chính là Macro-F1.

Các số đếm trên được đối chiếu với manifest và khớp: Black rot 1.180, Esca 1.383, Healthy 423, Leaf blight 1.076. Benchmark và XAI chính thức hiện có trong `results/benchmark/` và `results/xai/`.

## Mô hình

- M0: DummyClassifier.
- M1: SVM-RBF trên HSV + GLCM + LBP, tổng 122 đặc trưng.
- M2: Custom CNN.
- M3: MobileNetV2 với backbone ImageNet đóng băng.

Benchmark chính thức gồm 87 lượt fit và 12 lượt đánh giá Test; `completion.json` COMPLETE và `test_gate.json` GO. Macro-F1 Test trung bình tính lại từ `test_metrics.csv`: M0 24,81%; M1 98,42%; M2 92,48%; M3 98,74%. XAI dùng KernelSHAP và Grad-CAM trên 20 ảnh Test, 5 ảnh mỗi lớp. H1 về ưu thế M2 so với M1 không được dữ liệu thực nghiệm ủng hộ; khoảng tin cậy của M2−M1 là [-0,0944; -0,0343], và M3 chỉ so sánh mô tả, không tuyên bố khác biệt có ý nghĩa thống kê với M1.

## Cấu trúc

```
scripts/       mã chuẩn bị dữ liệu, pilot, benchmark và XAI
configs/       cấu hình C01
manifests/     manifest khóa, review decisions và checksum
results/       QC, GO/NO-GO và kết quả theo giai đoạn
artifacts/     bản ghi pilot/dữ liệu hiện có
docs/          Data Card, Model Card và tài liệu giao thức
tests/         kiểm thử đơn vị
01_Data_Preparation.ipynb
02_Experiments_and_XAI.ipynb
```

Ảnh gốc, cache, checkpoint/trọng số lớn, ZIP sao lưu, token và credential không thuộc repository.

## Cài đặt

```powershell
python -m pip install -r requirements.txt
```

Môi trường Benchmark được ghi trong `results/benchmark/environment.json`: TensorFlow 2.21.0, scikit-learn 1.6.1, scikit-image 0.25.2, NumPy 2.4.6, Pillow 11.3.0 và GPU Tesla T4.
`requirements.txt` cung cấp dải dependency để tái lập; không phải lockfile đầy đủ cho toàn bộ môi trường Benchmark. Các phiên bản xác minh chính thức nằm trong `environment.json`.

## Chuẩn bị dữ liệu

Notebook [01_Data_Preparation.ipynb](./01_Data_Preparation.ipynb) khóa revision qua Hugging Face Hub, chạy QC/deduplication, dùng `manifests/review_decisions.csv`, kiểm tra checksum và leakage. Không tải lại qua `main` khi đã có revision SHA.

Có thể chạy script:

```powershell
python scripts/task04_manifest.py --source-csv <hf-color-export.csv> --dataset-revision 9e97599868962bd0079b8db4b7f1efa9185fa1e7 --out-root .
```

## Pilot, Benchmark và XAI

Pilot một fold seed 42:

```powershell
python scripts/run_pilot.py --manifest manifests/cv_seed_42.csv --config configs/C01.json --out-dir results/pilot_reproduced
```

Benchmark (chỉ chạy lại khi chủ động muốn tái lập, không cần nếu dùng kết quả đã có):

```powershell
python scripts/run_benchmark.py --out-dir results/benchmark_reproduced
```

XAI (không huấn luyện lại; dùng model/cache và benchmark đã có):

```powershell
python scripts/run_xai.py --benchmark results/benchmark --out-dir results/xai_reproduced
```

Chỉ chạy huấn luyện khi có manifest Development hợp lệ và không dùng Test để tuning. Để tái sử dụng kết quả, đọc các CSV/JSON/NPZ/weights đã lưu trong thư mục kết quả; không cần huấn luyện lại. Các Pilot partial được giữ riêng và không được gộp vào Benchmark chính thức.

## Hạn chế

PlantVillage chủ yếu là ảnh có kiểm soát, nền và điều kiện thu thập có thể tạo bias. Kết quả có thể không khái quát trực tiếp sang ảnh thực địa, nhiều giống cây, ánh sáng, nền và mức độ bệnh khác nhau. Mô hình không thay thế chuyên gia chẩn đoán.

## Liên kết

- Dataset: https://huggingface.co/datasets/mohanty/PlantVillage
- GitHub: https://github.com/Acillei/grape-leaf-disease
- Benchmark: https://drive.google.com/drive/folders/1Y5eaz1kKHQzuIzfuoMAYBB53g1jGn5Or
- XAI: https://drive.google.com/drive/folders/1CeZJpp-SsWNzyuYTfVGjJOn8CK5l0jns

Kết quả đã được tải về, chuẩn hóa thư mục và kiểm tra. Để chạy lại XAI mà không huấn luyện, khôi phục `development_features.npy` và các checkpoint seed 42 của M1/M2/M3 từ Google Drive vào đúng cấu trúc `results/benchmark/` trước khi chạy. `feature_cache.json` là metadata thực nghiệm và được giữ trong gói; không dùng kết quả tái lập để ghi đè `results/benchmark/` hoặc `results/xai/`. Không có thao tác commit/push tự động trong repository này.
