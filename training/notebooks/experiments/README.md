# Nhóm A, B: so sánh hàm mất mát và backbone (protocol v1)

Protocol v1: train 317 người / 2.096 phiên, validation 35 người, test 68 người. Mọi run dùng hai nhánh normal và albedo, ảnh 224×224, embedding 256, khởi tạo ImageNet, seed 20261005, 20 epoch (đóng băng backbone 2 epoch đầu), learning rate backbone/head 3e-5/3e-4, weight decay 0,01, AMP.

| Run | Notebook | Backbone | Hàm mất mát | Dữ liệu train |
|---|---|---|---|---|
| B0 | `../Train_2D_3D_Colab.ipynb` | ConvNeXt Tiny | Cross-entropy | FULL317 |
| A1 | `A1_tiny_arcface_full_Colab.ipynb` | ConvNeXt Tiny | ArcFace (s = 64, m = 0,5) | FULL317 |
| A2 | `A2_tiny_arcface_multi_Colab.ipynb` | ConvNeXt Tiny | ArcFace | MULTI173 |
| A3 | `A3_tiny_triplet_multi_Colab.ipynb` | ConvNeXt Tiny | Triplet batch-hard, margin 0,2 | MULTI173 |
| A4 | `A4_tiny_supcon_multi_Colab.ipynb` | ConvNeXt Tiny | SupCon, τ = 0,07 | MULTI173 |
| B1 | `B1_small_arcface_full_Colab.ipynb` | ConvNeXt Small | ArcFace | FULL317 |
| B2 | `B2_swin_t_arcface_full_Colab.ipynb` | Swin-T | ArcFace | FULL317 |

- FULL317: toàn bộ 317 người, batch 4 xáo trộn.
- MULTI173: 173 người có ít nhất hai phiên, sampler P4×K2 (batch 8). A2 là đối chứng ArcFace cho A3/A4 trên cùng tập dữ liệu và sampler.

`00_Compare_Experiments.ipynb` đọc log các run trên Drive và vẽ bảng, đồ thị so sánh. Notebook này không cần GPU.

## Dữ liệu

Notebook dùng 6 tệp `faceid_paired_*.zip` trong `MyDrive/cloud`. Có thể dùng thay bằng 42 ZIP gốc của Photoface:

```python
ORIGINAL_ARCHIVES_ROOT = Path('/content/drive/MyDrive/Photometric_DB_Full_zips')
EXISTING_DATA_ROOT = None
```

Khi đó notebook chỉ giải nén 5.954 tệp NPY có trong manifest (khoảng 12,8 GB) và kiểm tra CRC, SHA256 của từng tệp.

## Tạo lại notebook

```powershell
python -m tools.build_experiment_notebooks --overwrite-unexecuted
python -m tools.compare_experiments --catalog configs/experiments/catalog.json --runs-root <thư mục run> --output <thư mục kết quả>
```

Tài liệu: [ArcFace](https://arxiv.org/abs/1801.07698), [FaceNet](https://arxiv.org/abs/1503.03832), [SupCon](https://arxiv.org/abs/2004.11362).
