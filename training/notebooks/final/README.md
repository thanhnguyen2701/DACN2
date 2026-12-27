# Giai đoạn chọn mô hình (protocol v2)

> Repo này chỉ giữ notebook dùng trong báo cáo Đồ án chuyên ngành 2. Notebook 03 và 04 không có ở đây.

Các notebook nhúng cùng một gói mã `faceid_final_runtime.zip`. Gói này gồm `faceid`, các tool cần thiết, `configs/final`, manifest protocol v2, kết quả đo trục normal và landmark 5 điểm. Kết quả được ghi vào `MyDrive/DATN/final/`.

| # | Notebook | Nội dung |
|---|---|---|
| 01 | `01_Embeddings_Ensemble_TTA_Colab.ipynb` | Trích embedding M0–M5 (kèm lật ảnh), thử ensemble |
| 02 | `02_FR_Albedo_Fusion_Colab.ipynb` | FR InsightFace trên albedo và ghép điểm với mô hình tự huấn luyện |
| 03 | `03_Train_F1_Augment_EMA_Colab.ipynb` | ArcFace + tăng cường dữ liệu + EMA |
| 04 | `04_Train_F2_Aligned_Colab.ipynb` | Như F1, thêm căn chỉnh landmark |
| 05 | `05_Final_Select_Test_Package_Colab.ipynb` | Đăng ký quy tắc chọn, khóa mô hình, hiệu chỉnh ngưỡng, đóng gói |

## Quy tắc chọn và niêm phong test

- Notebook 05 ghi `preregistration.json` trước khi so sánh ứng viên, sau đó ghi `selection_lock.json`. Cả hai tệp không ghi đè được.
- Quy tắc chọn: Rank-1 khác ngày cao nhất trên validation. Nếu bằng nhau, xét lần lượt Rank-1 leave-one-out trên train, lề tối thiểu chuẩn hóa lớn hơn, số nguồn ít hơn.
- Các hàm trong `faceid.final_selection` và `faceid.fusion` từ chối split test. `RUN_TEST = False`, nên test chưa được chấm.
- Vòng chọn cuối (`selection_v3`) khóa C1. Gói phát hành là `release/v1.1`.

## Dữ liệu cần lưu ý

| Phiên (train) | Vấn đề |
|---|---|
| `2175/2007-12-04_13-53-02` | Không có khuôn mặt, landmark bị đặt lên vật nền |
| `1220/2007-12-05_13-45-12` | Tay che mặt |
| `2184/2007-12-04_12-17-45` | Mặt quay nghiêng mạnh |

Các phiên này được giữ nguyên để manifest protocol v2 không đổi. Chúng chỉ thuộc tập train.

## Tạo lại notebook

```powershell
python -m tools.build_final_notebooks --overwrite-unexecuted
```

Mô hình InsightFace (`w600k_r50`, `glintr100`) chỉ dùng cho nghiên cứu phi thương mại.
