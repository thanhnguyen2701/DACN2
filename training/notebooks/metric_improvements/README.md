# Nhóm M: ArcFace kết hợp Triplet / SupCon

| Run | Hàm mất mát | Batch | Đối chứng |
|---|---|---:|---|
| M0 | ArcFace | 4 | — |
| M1 | ArcFace + 0,1 × Triplet | 4 | M0 |
| M2 | ArcFace + 0,1 × SupCon | 4 | M0 |
| M3 | ArcFace | 8 | — |
| M4 | ArcFace + 0,1 × Triplet | 8 | M3 |
| M5 | ArcFace + 0,1 × SupCon | 8 | M3 |

Chung: ConvNeXt Small hai nhánh, protocol v2, ảnh 224, embedding 256, seed 20261005, 20 epoch. Triplet batch-hard dùng khoảng cách Euclidean bình phương, margin 0,2. SupCon dùng τ = 0,07.

## Lấy mẫu

Mỗi batch 4 gồm 2 phiên từ luồng duyệt toàn bộ dữ liệu và 1 cặp cùng người khác ngày. Batch 8 gồm 4 phiên và 2 cặp của hai người khác nhau. Mỗi epoch duyệt đủ 2.371 phiên. ArcFace tính trên mọi mẫu. Loss metric chỉ tính trên anchor có positive khác ngày và có negative trong batch. Các mẫu cùng người cùng ngày không bị coi là negative.

## Notebook

- `00_Validate_Metric_Learning.ipynb`: kiểm tra sampler của cả 6 cấu hình qua 20 epoch, gồm độ phủ, cặp khác ngày, chuỗi batch trùng giữa các đối chứng, và loss/gradient trên mô hình nhỏ. Không cần GPU.
- `M0`–`M5`: huấn luyện. Mỗi notebook chạy preflight trước để chặn huấn luyện khi cấu hình hoặc manifest bị thay đổi.
- `99_Compare_Metric_Improvements.ipynb`: tổng hợp và so sánh trên validation.

Kết quả tốt nhất của nhóm là M0: 164/178 probe khác ngày trên validation v2 (92,13%).

## Tái tạo

```powershell
python -m tools.build_metric_improvement_notebooks --overwrite-unexecuted
python -m tools.validate_metric_delivery
```
