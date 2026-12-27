# Nhóm U: protocol v2 và điều chỉnh huấn luyện

## Protocol v2

Validation được chia lại theo nhóm danh tính, để phân bố metadata (giới tính, râu, kính, tư thế, ánh sáng, biểu cảm) của probe khác ngày gần với test hơn. Tỷ trọng tối đa của một người trong validation khác ngày giảm từ 22,57% xuống 8,99%. Test giữ nguyên.

| Tập | v1 | v2 |
|---|---:|---:|
| Train | 317 người / 2.096 phiên | 317 người / 2.371 phiên |
| Validation | 35 người / 525 phiên | 35 người / 250 phiên |
| Probe validation khác ngày | 452 | 178 |
| Test | 68 người / 356 phiên | giữ nguyên |

Checkpoint được chọn theo macro Rank-1 validation khác ngày. Không tiếp tục huấn luyện từ checkpoint của nhóm A, B, vì một số người validation v2 từng nằm trong train v1.

## Các run

| Run | Đối chứng | Thay đổi |
|---|---|---|
| U0 | — | ConvNeXt Small + ArcFace, batch 4 xáo trộn |
| U1 | U0 | Sampler cân bằng theo danh tính |
| U2 | U1 | Learning rate backbone/head giảm còn 1e-5/1e-4 |
| U3 | U2 | Weight decay tăng từ 0,01 lên 0,05 |

Các thiết lập còn lại như nhóm A, B: ảnh 224, embedding 256, seed 20261005, 20 epoch. `00_Compare_Improvements.ipynb` tổng hợp kết quả.

## Tái tạo

```powershell
python -m faceid.balanced_protocol --source <protocol v1> --metadata <Photometric_DB_Full>/cleaned_metadata.csv --output <thư mục ra> --seed 20261005 --validation-ids 35 --min-multi-day 27 --restarts 12 --proposals 16000
python -m tools.build_improvement_notebooks --overwrite-unexecuted
python -m tools.compare_improvements --catalog configs/improvements/catalog.json --runs-root <thư mục run> --output <thư mục kết quả>
```
