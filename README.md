# Nhận diện bệnh lá nho bằng học máy và học sâu

**Đánh giá thực nghiệm hiệu năng và khả năng diễn giải của mạng nơ-ron tích chập (CNN) so với học máy truyền thống trên đặc trưng thủ công trong nhận diện bệnh lá nho.**

Dự án 10 — Học phần Phương pháp nghiên cứu trong Khoa học Tự nhiên.

Trường Đại học Sư phạm – Đại học Đà Nẵng, 2026.

---

## 1. Tổng quan

Nghiên cứu đánh giá và so sánh hiệu năng phân loại, chi phí tính toán và khả năng diễn giải của các phương pháp học máy truyền thống và học sâu trong bài toán nhận diện bệnh lá nho.

Bốn mô hình được thực nghiệm trên cùng một giao thức đánh giá:

| Mô hình | Phương pháp |
|---|---|
| M0 | DummyClassifier – Baseline |
| M1 | SVM-RBF kết hợp đặc trưng HSV, GLCM và LBP |
| M2 | Custom CNN |
| M3 | MobileNetV2 – Transfer Learning |

## 2. Dữ liệu nghiên cứu

- **Dataset:** PlantVillage.
- **Nguồn:** https://huggingface.co/datasets/mohanty/PlantVillage
- **Configuration:** color.
- **Giấy phép được công bố:** CC BY-SA 3.0.
- **Revision:** `9e97599868962bd0079b8db4b7f1efa9185fa1e7`

### Phân bố dữ liệu

| Lớp | Số lượng ảnh |
|---|---:|
| Black rot | 1.180 |
| Esca | 1.383 |
| Healthy | 423 |
| Leaf blight | 1.076 |
| **Tổng cộng** | **4.062** |

### Thiết kế thực nghiệm

- Development: 3.250 ảnh.
- Test: 812 ảnh.
- Tổng số nhóm ảnh: 1.326.
- Group-aware Cross-validation: 5-fold.
- Random seeds: 42, 123, 2026.
- Chỉ số đánh giá chính: Macro-F1.
- Kiểm soát rò rỉ dữ liệu bằng SHA-256, pHash và grouping.

## 3. Kết quả thực nghiệm

Benchmark chính thức gồm 87 lượt fit và 12 lượt đánh giá trên tập Test.

| Mô hình | Accuracy | Macro-F1 |
|---|---:|---:|
| M0 – DummyClassifier | 25,94% | 24,81% |
| M1 – SVM-RBF | 98,28% | 98,42% |
| M2 – Custom CNN | 91,75% | 92,48% |
| M3 – MobileNetV2 | **98,44%** | **98,74%** |

Các giá trị được tính trung bình trên ba seed thực nghiệm.

### Kết quả kiểm định thống kê

- So sánh: M2 − M1.
- Chênh lệch Macro-F1 tại seed 42: −6,16 điểm phần trăm.
- Khoảng tin cậy 95%: [−9,44; −3,43] điểm phần trăm.
- Kiểm định hoán vị ghép cặp một phía: p = 1,0.

Kết quả thực nghiệm không ủng hộ giả thuyết CNN tự xây dựng vượt trội hơn SVM-RBF. MobileNetV2 đạt Macro-F1 trung bình cao nhất, tuy nhiên sự khác biệt với SVM chỉ được đánh giá dưới góc độ mô tả.

## 4. Explainable AI (XAI)

Nghiên cứu sử dụng hai phương pháp diễn giải:

- **KernelSHAP:** Phân tích đóng góp của các đặc trưng HSV, GLCM và LBP đối với SVM.
- **Grad-CAM:** Trực quan hóa các vùng ảnh có ảnh hưởng tích cực đến dự đoán của CNN.

Phân tích được thực hiện trên 20 ảnh Test, gồm 5 ảnh thuộc mỗi lớp.

Kết quả XAI mang tính diễn giải mô tả, không chứng minh quan hệ nhân quả hoặc độ chính xác định vị vùng bệnh.

## 5. Cấu trúc repository

- `scripts/` – Mã nguồn Python.
- `configs/` – Cấu hình thực nghiệm.
- `manifests/` – Manifest dữ liệu và phân chia tập.
- `docs/` – Hồ sơ dữ liệu và tài liệu nghiên cứu.
- `results/` – Kết quả và báo cáo kiểm tra dữ liệu.
- `artifacts/` – Sản phẩm trung gian.
- `tests/` – Kiểm thử mã nguồn.
- `01_data_preparation.ipynb` – Notebook chuẩn bị dữ liệu.
- `02_experiments_and_xai.ipynb` – Notebook Benchmark và XAI.
- `requirements.txt` – Danh sách thư viện.

Repository đã được đồng bộ mã nguồn, manifest và các artifact công khai cần thiết cho tái lập nghiên cứu.

## 6. Hướng dẫn chạy thực tế

Cài đặt môi trường:

```powershell
python -m pip install -r requirements.txt
```

Chuẩn bị dữ liệu và QC qua notebook [01_data_preparation.ipynb](./01_data_preparation.ipynb). Notebook khóa revision dataset và ghi output tại `results/data_preparation_reproduced/`, không ghi đè manifest chính thức.

Pilot một fold:

```powershell
python scripts/run_pilot.py --manifest manifests/cv_seed_42.csv --config configs/C01.json --out-dir results/pilot_reproduced
```

Benchmark tái lập vào thư mục mới:

```powershell
python scripts/run_benchmark.py --out-dir results/benchmark_reproduced
```

XAI tái lập, không ghi đè kết quả chính thức:

```powershell
python scripts/run_xai.py --benchmark results/benchmark --out-dir results/xai_reproduced
```

Trước khi chạy XAI không huấn luyện lại, khôi phục `development_features.npy` và checkpoint seed 42 của M1/M2/M3 từ kho lưu trữ được cấp quyền vào `results/benchmark/`. Không đưa ảnh thô, weights hoặc credential vào repository.

## 7. Môi trường thực nghiệm

| Thành phần | Phiên bản |
|---|---|
| GPU | NVIDIA Tesla T4 |
| TensorFlow | 2.21.0 |
| NumPy | 2.4.6 |
| scikit-learn | 1.6.1 |
| scikit-image | 0.25.2 |
| Pillow | 11.3.0 |

Tệp requirements.txt cung cấp danh sách dependency, không phải lockfile đầy đủ của toàn bộ môi trường thực nghiệm.

## 8. Kết quả và sản phẩm nghiên cứu

- [Kết quả Benchmark](https://drive.google.com/drive/folders/1Y5eaz1kKHQzuIzfuoMAYBB53g1jGn5Or)
- [Kết quả SHAP và Grad-CAM](https://drive.google.com/drive/folders/1CeZJpp-SsWNzyuYTfVGjJOn8CK5l0jns)
- [Data Manifests](./manifests/)
- [Data Card](./docs/data_card.md)
- [PlantVillage Dataset](https://huggingface.co/datasets/mohanty/PlantVillage)

Các tài nguyên trên Google Drive có thể yêu cầu quyền truy cập.

## 9. Hạn chế nghiên cứu

- Dữ liệu PlantVillage chủ yếu được thu thập trong điều kiện tương đối kiểm soát.
- Chưa đánh giá khả năng khái quát hóa trên dữ liệu thực địa.
- Chưa đánh giá định lượng khả năng định vị vùng bệnh của Grad-CAM.
- Chưa kiểm chứng tái lập toàn trình trong môi trường độc lập.
- Mô hình phục vụ mục đích nghiên cứu, không thay thế chuyên gia chẩn đoán bệnh cây.

## 10. Tài liệu tham khảo tiêu biểu

1. Mohanty, Hughes & Salathé (2016). Using Deep Learning for Image-Based Plant Disease Detection. https://doi.org/10.3389/fpls.2016.01419
2. Padol & Yadav (2016). SVM classifier based grape leaf disease detection. https://doi.org/10.1109/CASP.2016.7746160
3. Lundberg & Lee (2017). A Unified Approach to Interpreting Model Predictions.
4. Selvaraju et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. https://doi.org/10.1109/ICCV.2017.74


## 11. Hồ sơ sản phẩm nghiên cứu

| Thành phần | Nội dung |
|---|---|
| 01_TieuLuan | Tiểu luận nghiên cứu |
| 02_BaoCao | Slide báo cáo PPTX và PDF |
| 03_SanPhamNghienCuu | Mã nguồn, Data Card, Model Card, kết quả thực nghiệm và demo |

### Liên kết sản phẩm

- [Hồ sơ nộp bài](https://drive.google.com/drive/folders/1cF75PQVfpxEKyjoFMxNRjSsleo2JjEFT)
- [Kho mã nguồn GitHub](https://github.com/Acillei/grape-leaf-disease)
- [Kết quả Benchmark](https://drive.google.com/drive/folders/18NBXgfj0ej3zDfGslBPutY5PzVsFE2m6)
- [Kết quả XAI](https://drive.google.com/drive/folders/1jDCCPj61t9-Nk1XE03QJ-nG5UwSbMb2w)
- [Model Card](https://drive.google.com/drive/folders/1OViQaa_9GbIQGwsekX3UInWig5FItL2f)
- [Notebook demo và dữ liệu](https://drive.google.com/drive/folders/1aIasXGrJiRCGpIGS5qVg2zo3NCiJOClh)
- [Video demo](https://drive.google.com/file/d/1Qiku4dD5k6qIltawwu6vvsvZNbflqn5_/view)


## 12. Hướng dẫn chạy Notebook Demo

1. Tải `03_demo.ipynb` và `DA10_Demo_Data.zip`
   từ thư mục Demo.
2. Mở notebook bằng Google Colab.
3. Upload `DA10_Demo_Data.zip` vào môi trường
   Colab, giữ nguyên tên file.
4. Chọn Runtime → Run all.

Notebook demo sử dụng kết quả thực nghiệm đã lưu
để kiểm tra và trực quan hóa dữ liệu, không yêu cầu
huấn luyện lại mô hình hoặc sử dụng GPU.
