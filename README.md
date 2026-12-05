# Grape leaf disease model comparison — data/pilot handoff

Repo hiện chưa có dữ liệu, notebook, script hay cấu hình nghiên cứu trước đó. Bộ khung này chỉ chuẩn bị dữ liệu và pilot; không thay đổi giao thức, không sinh kết quả nghiên cứu chính thức và không chốt cách chia tập.

## Nguồn dữ liệu theo protocol freeze v1.0

- Dataset: Hugging Face `mohanty/PlantVillage`, configuration **color**.
- Các lớp giữ lại: `Black rot`, `Esca`, `Leaf blight`, `Healthy` (tương ứng tên thư mục PlantVillage `Grape___Black_rot`, `Grape___Esca`, `Grape___Leaf_blight`, `Grape___healthy`).
- Nguồn: <https://huggingface.co/datasets/mohanty/PlantVillage>.
- Giấy phép được công bố trong repository: **CC BY-SA 3.0**. Kiểm tra lại tệp LICENSE/README của snapshot tải về trước khi dùng để công bố.
- Revision: **chưa có trong workspace**. Khi chạy TASK-04, bắt buộc truyền commit SHA bằng `--dataset-revision`.

## TASK-04 freeze

Pipeline mới nằm ở [scripts/task04_manifest.py](./scripts/task04_manifest.py). Pipeline dùng Union-Find cho `leaf_id` hợp lệ, SHA-256 trùng, pHash-64 cùng nhãn với Hamming ≤4; Hamming 5–6 tạo contact sheet; xung đột nhãn được ghi lại. Holdout là fold đầu của `StratifiedGroupKFold(5, shuffle=True, random_state=42)`, CV development dùng seed 42/123/2026, XAI lấy 40 ảnh/lớp từ Test với seed 2026, không augmentation. Các file đầu ra nằm trong `manifests/` và `results/`.

## Chạy chuẩn bị dữ liệu

`prepare_data.py` là script legacy của lần bàn giao trước, không tạo các split theo protocol freeze. Để tạo sản phẩm TASK-04, dùng lệnh sau:

```powershell
python scripts/task04_manifest.py `
  --source-csv <hf-color-export.csv> `
  --dataset-revision <commit-sha> `
  --out-root .
```

Lệnh trên tạo `manifests/`, `results/` và contact sheet khi có dữ liệu thật. Nếu thiếu source CSV hoặc revision, trạng thái phải là `NO_GO`.

```powershell
python scripts/prepare_data.py `
  --dataset-root <path-to-PlantVillage>/color `
  --dataset-version <tag-or-commit> `
  --out-dir artifacts/data
```

Lệnh tạo manifest có các cột `path`, `label`, `leaf_id`, `leaf_id_fallback`, `sha256`, `group_id`, `near_duplicate_candidate`, cùng bảng đếm trước/sau lọc và provenance. `group_id` gom tối thiểu theo SHA-256; các ứng viên gần trùng chỉ được đánh dấu để kiểm tra, không bị xóa. Do chưa có metadata lá, `leaf_id` được đánh dấu fallback.

## Pilot

```powershell
python scripts/run_pilot.py `
  --manifest artifacts/data/manifest.csv `
  --config <approved-config.json> `
  --out-dir artifacts/pilot
```

Script chỉ chạy khi có development split hợp lệ và cấu hình đã có sẵn. Nếu thiếu một trong hai, chạy:

```powershell
python scripts/run_pilot.py --smoke --out-dir artifacts/pilot
```

Smoke test không phải kết quả chính thức. Pilot chính thức (nếu đủ điều kiện) chỉ là **một fold, seed 42**, theo thứ tự Dummy, SVM-RBF, Custom CNN, rồi MobileNetV2 nếu cấu hình đã có. Không có vòng tinh chỉnh và không chạy 84 lượt.

## Chuẩn bị GitHub/Colab

- [requirements.txt](./requirements.txt) chứa dependency cho Colab.
- [.gitignore](./.gitignore) loại trừ dữ liệu ảnh, cache, môi trường ảo, token/credential, log, archive và model weights; không xóa file thực tế.
- [TASK_04_Data_Preparation_v2.ipynb](./TASK_04_Data_Preparation_v2.ipynb) là notebook Colab hiện hành: chỉ clone/cập nhật GitHub, khóa revision SHA qua Hugging Face Hub API, cài thư viện, tải dataset, chạy TASK-04 và tạo ZIP tải về `/content`. Notebook không kết nối hoặc ghi Google Drive. [TASK_04_Data_Preparation.ipynb](./TASK_04_Data_Preparation.ipynb) được giữ lại để đối chiếu lịch sử.
- Notebook dùng URL chính thức `https://github.com/Acillei/grape-leaf-disease.git`, không tạo `REPO_DIR` trước khi clone, và có hàm recovery ZIP. Nếu cần duyệt contact sheet, tạo CSV `path_a,path_b,decision` với quyết định `merge`, `separate` hoặc `conflict_resolved`, rồi chạy lại pipeline với `--review-csv`.
- Mỗi giai đoạn quan trọng đều tạo ZIP checkpoint. Người dùng tự tải ZIP về máy tính và tự nộp lên Google Drive nếu cần.

GitHub repository dự kiến: `grape-leaf-disease`. Sau khi tạo repository trống trên GitHub, chạy cục bộ:

```powershell
git remote add origin https://github.com/<OWNER>/grape-leaf-disease.git
git add .
git commit -m "Prepare TASK-04 Colab pipeline"
git branch -M main
git push -u origin main
```

Các lệnh push trên chưa được chạy bởi agent.

`scripts/prepare_data.py` và `scripts/run_pilot.py` là code legacy của bàn giao trước; pipeline protocol hiện hành là `scripts/task04_manifest.py`. Unit tests tách biệt nằm trong `tests/test_task04_manifest.py` và chỉ dùng ảnh tạm.

## Trạng thái bàn giao ban đầu

Vì workspace ban đầu trống và chưa có dataset/config/split được duyệt, chưa có số ảnh thực tế, chưa có fold hợp lệ và chưa có kết quả mô hình. Các file trong `artifacts/` chỉ là log/trạng thái bàn giao, không phải kết quả nghiên cứu.
