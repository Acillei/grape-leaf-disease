# Đánh giá thực nghiệm hiệu năng và khả năng diễn giải của CNN so với học máy truyền thống trên đặc trưng thủ công trong nhận diện bệnh lá nho

Kho lưu trữ mã nguồn, hồ sơ quản trị dữ liệu và kết quả thực nghiệm của **Dự án 10** — Học phần *Phương pháp nghiên cứu trong Khoa học Tự nhiên* (Trường Đại học Sư phạm – Đại học Đà Nẵng).

- **Sinh viên thực hiện:** Nguyễn Thị Hoàng Anh (MSSV: `3120225007` – Lớp `25CNTT3`)
- **Giảng viên hướng dẫn:** PGS.TS Trần Văn Hưng
- **Kho mã nguồn GitHub:** https://github.com/Acillei/grape-leaf-disease
- **Thư mục Benchmark (Google Drive):** https://drive.google.com/drive/folders/1Y5eaz1kKHQzuIzfuoMAYBB53g1jGn5Or
- **Thư mục Kết quả XAI (Google Drive):** https://drive.google.com/drive/folders/1CeZJpp-SsWNzyuYTfVGjJOn8CK5l0jns
- **Video Demo (3 phút):** `[Chèn link Google Drive / YouTube Video Demo tại đây]`

---

## 1. Cấu trúc thư mục

```text
grape-leaf-disease/
├── 01_Notebook_Code/          # Notebook Colab tái lập toàn bộ pipeline và mã nguồn Python
├── 02_Data_Manifests/         # Manifest phân chia tập (holdout, 5-fold x 3 seed, XAI subset) và checksum SHA-256
├── 03_DMP_Metadata/           # Data_Card.md, Model_Card.md, Protocol_v1_1.pdf, environment.json
├── 04_Results/                # benchmark.csv (99 lượt), cv_summary.csv, test_metrics.csv, statistics.csv, latency.csv, XAI/
├── requirements.txt           # Danh sách thư viện và phiên bản thực nghiệm
└── README.md                  # Tài liệu hướng dẫn này
