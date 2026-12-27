# Huấn luyện và đánh giá

Mã huấn luyện, đánh giá và notebook Colab cho bài toán nhận diện gương mặt 1:N từ ảnh albedo và bản đồ pháp tuyến (normal map) thu bằng photometric stereo (bộ dữ liệu Photoface).

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `faceid/` | Đọc dữ liệu, tiền xử lý, căn chỉnh landmark, tăng cường dữ liệu, mô hình hai nhánh, hàm mất mát, sampler, huấn luyện, đánh giá, suy luận |
| `tools/` | Dựng notebook, trích bank embedding, so sánh kết quả, đóng gói mô hình, đo tốc độ |
| `configs/` | Cấu hình JSON của từng lần chạy, chia theo nhóm thí nghiệm |
| `notebooks/` | Notebook chạy trên Google Colab |
| `tests/` | Kiểm thử đơn vị |

## Giao thức dữ liệu

Các tập train, validation và test không chung danh tính. Protocol v2 được dùng từ nhóm U trở đi:

| Tập | Người | Phiên |
|---|---:|---:|
| Train | 317 | 2.371 |
| Validation | 35 | 250 (35 gallery, 215 probe, trong đó 178 probe khác ngày) |
| Test | 68 | 356 |

Protocol v3 giữ nguyên train, test và tập người. v3 chỉ thay 10/35 ảnh đăng ký của validation bằng phiên đạt tiêu chí chất lượng (miệng khép, nhìn thẳng, không bị che). v3 được báo cáo song song với v2, không dùng để chọn mô hình.

Toàn bộ việc chọn mô hình chỉ dựa trên validation. Test được niêm phong và chưa được chấm.

## Các nhóm thí nghiệm

| Nhóm | Notebook | Nội dung |
|---|---|---|
| B0 | `notebooks/Train_2D_3D_Colab.ipynb` | ConvNeXt Tiny hai nhánh, cross-entropy (protocol v1) |
| A, B | `notebooks/experiments/` | ArcFace, Triplet, SupCon; ConvNeXt Tiny/Small, Swin-T (protocol v1) |
| U | `notebooks/improvements/` | Protocol v2; sampler cân bằng, learning rate, weight decay |
| M | `notebooks/metric_improvements/` | ArcFace kết hợp Triplet/SupCon trên cặp khác ngày |
| Final | `notebooks/final/` | Ensemble, ghép điểm với FR, chọn và khóa mô hình |
| C | `notebooks/contrastive/` | Học tương phản Triplet + SupCon, ablation, nén mô hình, fine-tune FR |
| Đánh giá | `notebooks/evaluation/` | Chấm lại mọi mô hình trên validation v2 và v3 |
| FR | `notebooks/final/02_*`, `notebooks/contrastive/14_*`, `23_*`, `24_*` | FR InsightFace không huấn luyện lại, fine-tune trên từng phương thức, kiểm tra lại và độ bền khi ảnh mờ |

Bảng thí nghiệm theo báo cáo nằm ở `README.md` gốc của repo.

## Mô hình chính: C1

- Hai nhánh ConvNeXt Small (normal, albedo), khởi tạo ImageNet, nối đặc trưng thành embedding 256 chiều chuẩn hóa L2.
- Hàm mất mát: Triplet batch-hard + SupCon, có bộ nhớ XBM 2048 embedding.
- Batch P×K = 8 người × 4 ảnh, ưu tiên positive khác ngày.
- Ảnh được căn chỉnh theo 5 điểm landmark và tăng cường bảo toàn tính chất vật lý của vector pháp tuyến. Trọng số được làm mượt bằng EMA 0,999.
- Huấn luyện 25 epoch, chọn checkpoint theo Rank-1 validation khác ngày.
- Nhận diện: cosine giữa embedding probe và embedding gallery.
- Cấu hình: `configs/contrastive/C1_small_contrastive_align.json`.

Rank-1 validation (số probe đúng):

| Mô hình | v2 khác ngày /178 | v2 toàn bộ /215 | v3 khác ngày /178 |
|---|---:|---:|---:|
| M0 (ArcFace) | 164 | 200 | 166 |
| **C1** | **174 (97,75%)** | **211** | **174** |
| C1B (seed khác) | 174 | 211 | 175 |
| C1A (chỉ albedo) | 171 | 208 | 173 |
| C1N (chỉ normal) | 165 | 202 | 171 |
| C7 (che mắt/miệng, chuẩn hóa albedo) | 172 | 209 | 175 |
| FR InsightFace w600k_r50 (tham chiếu) | 178 | 215 | 178 |

Mô hình FR được huấn luyện trên dữ liệu web và chỉ dùng làm mốc tham chiếu, không phải mô hình được chọn.

## Chạy trên Colab

1. Tải 6 tệp dữ liệu `faceid_paired_*.zip` lên `MyDrive/cloud`. Có thể dùng thay bằng 42 ZIP gốc của Photoface, đặt `ORIGINAL_ARCHIVES_ROOT`.
2. Mở notebook cần chạy và bật GPU. Mã nguồn được nhúng sẵn trong notebook. Notebook kiểm tra SHA256 của mã, manifest và dữ liệu trước khi chạy.
3. Chạy thử một epoch với `STOP_AFTER_EPOCHS = 1`. Sau đó đặt `STOP_AFTER_EPOCHS = None` và chạy lại, notebook tự tiếp tục từ `last.pt`.

Kết quả được ghi vào `MyDrive/DATN/`: checkpoint, `metrics.jsonl`, bank embedding và báo cáo JSON.

## Chạy cục bộ

```powershell
cd training
python -m pip install torch torchvision -r requirements-cloud.txt
python -m pytest tests
python -m faceid.train --config configs/smoke_arcface_cpu.json --stop-after-epochs 1
```

Các notebook được sinh từ script trong `tools/`, ví dụ `python -m tools.build_contrastive_notebook --overwrite-unexecuted`. Builder từ chối ghi đè notebook đã có output.

## Giấy phép

Mô hình InsightFace (`w600k_r50`, `glintr100`) chỉ được dùng cho nghiên cứu phi thương mại. Repo không chứa dữ liệu Photoface.
