# Đồ án chuyên ngành 2: Nhận diện gương mặt kết hợp ảnh albedo và bản đồ pháp tuyến bằng học sâu

Mã nguồn nhận diện khuôn mặt 1:N tập đóng từ cặp albedo–bản đồ pháp tuyến (normal map) thu bằng photometric stereo, trên bộ dữ liệu Photometric_DB (Photoface). Trọng tâm là ảnh truy vấn chụp khác ngày với ảnh đăng ký.

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `training/faceid/` | Thư viện chính: đọc dữ liệu, tiền xử lý pháp tuyến, mô hình hai nhánh, hàm mất mát, sampler, huấn luyện, đánh giá, suy luận |
| `training/configs/` | Cấu hình JSON từng lần chạy; `catalog.json` của mỗi nhóm ghi SHA-256 |
| `training/notebooks/` | Notebook Google Colab, mã và cấu hình nhúng sẵn |
| `training/tools/` | Script sinh notebook, trích embedding, so sánh, đóng gói |
| `training/tests/` | Kiểm thử đơn vị |
| `datasets/*.py` | Kiểm tra toàn vẹn và thống kê bộ dữ liệu |

## Mô hình chính: C1

Albedo và pháp tuyến (224×224) đi qua hai nhánh ConvNeXt Small riêng, đặc trưng được nối rồi chiếu thành embedding 256 chiều chuẩn hóa L2. Hàm mất mát là triplet batch-hard + SupCon với bộ nhớ liên batch XBM. Cấu hình: `training/configs/contrastive/C1_small_contrastive_align.json`.

## Các thí nghiệm

| # | Nội dung | Notebook (`training/notebooks/`) |
|---|---|---|
| 1 | Hàm mất mát, backbone, sampler (B0, A, B, U) | `Train_2D_3D*.ipynb`, `experiments/`, `improvements/` |
| 2 | Sampler phủ dữ liệu, ArcFace + metric loss (M0–M5) | `metric_improvements/`, `final/01` |
| 3 | Học tương phản (C1, C1B) | `contrastive/06`, `final/05`, `evaluation/11` |
| 4 | Ablation đầu vào và hàm mất mát (C1A, C1N, C1O, C1TD, C1SD, C1PD) | `contrastive/07`, `08`, `15`, `20`–`22` |
| 5 | Phân tích lỗi, chất lượng ảnh đăng ký | `evaluation/11` |
| 6 | So sánh FR huấn luyện sẵn, ảnh mờ | `final/02`, `contrastive/14`, `23`, `24` |
| 7 | Khởi tạo từ DigiFace-1M (C1P2D) | `contrastive/25`, `26` |
| 8 | Học đa nhiệm trên protocol v5 (C1V5\*) | `contrastive/34`, `35` |

## Kết quả chính

| Mô hình | Tập đánh giá | Rank-1 |
|---|---|---:|
| C1 | Validation 2, khác ngày, mọi cách chọn ảnh đăng ký (2.116 phép thử) | 94,29% |
| C1P2D (khởi tạo DigiFace-1M) | Validation 2 | 97,32% |
| C1V5P2D, C1V5MT | Test protocol v5, epoch 25 cố định trước (288 probe) | 277/288 (96,18%) |
| InsightFace `w600k_r50`, mốc tham chiếu | Test protocol v5 | 287/288 (99,65%) |

## Chạy

- **Colab:** xem [training/README.md](training/README.md), mục "Chạy trên Colab".
- **Cục bộ:**

```powershell
cd training
python -m pip install torch torchvision -r requirements-cloud.txt
python -m pytest tests
```

Repo không chứa dữ liệu Photoface, checkpoint hay thư mục `artifacts/` (manifest chia tập, landmark, kết quả chạy). Khi thiếu `artifacts/`, 30 kiểm thử liên quan tới dựng notebook và so sánh kết quả sẽ báo `FileNotFoundError`; chép `artifacts/` vào thư mục gốc để chạy đủ.

`training/configs/` và `training/tools/` giữ nguyên danh mục cấu hình đầy đủ để không làm sai mã băm trong `catalog.json`, nên có cả một số cấu hình không dùng trong báo cáo Đồ án chuyên ngành 2.

## Giấy phép

Mô hình InsightFace (`w600k_r50`, `glintr100`) chỉ được dùng cho nghiên cứu phi thương mại.
