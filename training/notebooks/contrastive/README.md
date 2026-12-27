# Nhóm C: học tương phản (Triplet + SupCon)

> Repo này chỉ giữ notebook dùng trong báo cáo Đồ án chuyên ngành 2. Các notebook 09, 10, 12, 13, 16–19, 27–33, 36–39 và bản C6 của notebook 06 được nhắc bên dưới không có ở đây.

Mọi đánh giá dùng validation protocol v2 (178 probe khác ngày, 215 probe toàn bộ). Protocol v3 được báo cáo song song. Test được niêm phong (`monitor_test = false`).

## Cấu hình chung

- Hai nhánh normal và albedo, đã căn chỉnh theo landmark.
- Triplet batch-hard + SupCon, bộ nhớ XBM 2048 embedding.
- Batch 32 = 8 người × 4 ảnh, ưu tiên positive khác ngày. Người chỉ có một phiên dùng hai lần tăng cường khác nhau làm positive.
- Tăng cường bảo toàn tính chất vật lý của vector pháp tuyến, EMA 0,999.
- 25 epoch, chọn checkpoint theo `validation.cross_day_closed_set.rank1`.

## Các run

| Run | Notebook | Khác với C1 | v2 khác ngày /178 | v3 khác ngày /178 |
|---|---|---|---:|---:|
| **C1** | `06_Train_C_Contrastive_Colab.ipynb` | ConvNeXt Small, seed 20261022 | **174** | **174** |
| C1B | `06_..._C1B.ipynb` | Seed 20261023 | 174 | 175 |
| C5 | `06_...` (`RUN_ID = 'C5'`) | Embedding 512, chưng cất từ FR | 172 | 170 |
| C6 | `06_..._C6.ipynb` | Swin-T, như C5 | 172 | 170 |
| C1A | `07_Ablation_C1A_Albedo_Only_Colab.ipynb` | Chỉ albedo | 171 | 173 |
| C1N | `08_Ablation_C1N_Normal_Only_Colab.ipynb` | Chỉ normal | 165 | 171 |
| C7 | `09_Train_C7_Occlusion_AlbedoNorm_Colab.ipynb` | Che mắt/miệng (p = 0,3), chuẩn hóa độ sáng albedo | 172 | 175 |
| C7B | `10_Train_C7B_Occlusion_AlbedoNorm_SeedB_Colab.ipynb` | Như C7, seed 20261023 | 174 | 178 |
| C1O | `15_Ablation_C1O_Singles_Negative_Colab.ipynb` | Người một ảnh chỉ làm negative (batch 6×4 + 8 ảnh) | 172 | 168 |
| C1T | `16_Ablation_C1T_Triplet_Only_Colab.ipynb` | Như C1O, chỉ triplet | 172 | 171 |
| C1S | `17_Ablation_C1S_SupCon_Only_Colab.ipynb` | Như C1O, chỉ SupCon | 171 | 169 |
| C1P | `18_Ablation_C1P_Pairwise_Contrastive_Colab.ipynb` | Như C1O, chỉ contrastive loss theo cặp (ngưỡng cosine 0,5) | 169 | 169 |
| C1TD | `20_Ablation_C1TD_Triplet_Only_SinglesPositive_Colab.ipynb` | Chỉ triplet, người một ảnh làm positive như C1 | 167 | 169 |
| C1SD | `21_Ablation_C1SD_SupCon_Only_SinglesPositive_Colab.ipynb` | Chỉ SupCon, người một ảnh làm positive như C1 | 176 | 174 |
| C1PD | `22_Ablation_C1PD_Pairwise_SinglesPositive_Colab.ipynb` | Chỉ contrastive loss theo cặp, người một ảnh làm positive như C1 | 172 | 174 |
| **C1P2D** | `26_Train_C1P2D_DigiFace_Init_Colab.ipynb` | Hai nhánh khởi tạo từ backbone tiền huấn luyện trên DigiFace (NB25), epoch chọn 8; validation 2: 97,32% | **176** | **176** |
| FRC | `19_Train_FRC_FR_DualBranch_Colab.ipynb` | Công thức C1, hai nhánh là FR w600k_r50 (normal + albedo), đầu vào khung ArcFace 112×112 | 178 (epoch 1) | 178 |

Ở C5/C6, mô hình FR w600k_r50 đóng băng được dùng làm mô hình thầy. FR chọn negative khó cho batch và cung cấp tín hiệu chưng cất quan hệ và chưng cất embedding. Khi suy luận chỉ dùng embedding của mô hình học trò. Tệp embedding của FR (`fr_teacher_train_w600k_r50.npz`) được đặt ở `MyDrive/DATN/final/assets/` và được kiểm tra SHA256 trước khi dùng.

C1 là mô hình chính, được khóa theo quy tắc chọn đăng ký trước. Chênh lệch giữa các biến thể học tương phản không có ý nghĩa thống kê (McNemar, p ≥ 0,125).

Ở C1O, C1T, C1S và C1P, 144/317 người chỉ có một phiên không làm anchor và không có positive, chỉ làm negative cho người khác. So sánh C1 với C1O để thấy tác động của quy tắc này, so sánh C1O với ba run còn lại để thấy tác động của hàm mất mát.

C1TD, C1SD và C1PD dùng hàm mất mát của C1T, C1S và C1P nhưng giữ cách tạo batch của C1: người một phiên được lặp với các lần tăng cường khác nhau và làm positive. Mỗi run chỉ khác C1 ở hàm mất mát, và chỉ khác run cũ cùng tên ở cách dùng người một phiên. Bản tương ứng của C1O chính là C1. Kết quả của C1O/C1T/C1S/C1P giữ nguyên. Bảng so sánh mới nằm ở `reports/20_loss_ablation_singles_positive.*` và `reports/20_loss_ablation_validation_allpairs/`.

## Các notebook khác

- `12_Overnight_Queue_E1_E2_Colab.ipynb`: chạy E1/E1B/E2/E2B. Đây là C1/C1B/C7/C7B có thêm positive khác biểu cảm và dropout phương thức 0,15. Không run nào vượt run gốc (v2: 174/170/168/168).
- `13_Speed_Pruning_Colab.ipynb`: nén C1 bằng FP16, tỉa MLP 25%/50% kèm chưng cất, xuất ONNX và INT8. Quy tắc chấp nhận: không giảm quá 1 probe so với C1 và đạt ít nhất 170/178. Mã nén nằm trong `faceid/compress.py`.
- `14_FR_Finetune_Normal_vs_Albedo_Colab.ipynb`: fine-tune FR w600k_r50 với learning rate thấp (1e-5), một lần trên normal map và một lần trên albedo, để so sánh dữ liệu 3D với 2D.
  - Số epoch được chọn bằng kiểm định chéo 4 phần theo danh tính trên 317 người train, dừng sau 3 epoch không cải thiện.
  - So sánh bằng McNemar cho Rank-1 và cho open-set (FPIR 1%).
  - Mã nằm trong `faceid/fr_finetune.py`.
- `19_Train_FRC_FR_DualBranch_Colab.ipynb`: FRC dùng đúng pipeline train của C1 (`faceid.train`). Có hai chỗ khác:
  - Backbone `fr_w600k_r50`: mạng ONNX dựng lại bằng torch (`faceid/fr_finetune.OnnxFaceNet`). BatchNorm giữ thống kê gốc.
  - Tiền xử lý `arcface112_v1`: giống notebook 02/14, tức khung ArcFace 5 điểm 112×112 và albedo xám chia phân vị 99.
  - Trước khi train, notebook kiểm tra từng nhánh ở epoch 0 phải bằng FR gốc. Cuối notebook chấm thêm trên validation 2 (`tools/allpairs_validation.py`).

- `23_FR_Recheck_v2_v3_Validation2_Colab.ipynb`: chạy lại độc lập FR albedo, FR normal và FRC trên validation v2, v3 và validation 2. Mô hình FR được tải từ GitHub InsightFace và so SHA-256; điểm được chấm bằng mã viết riêng trong notebook. Kết quả ghi ở `reports/23_fr_recheck.{json,md}`.
  - Đã chạy ngày 08/11/2026 trên CPU. SHA-256 của zip và ONNX khớp bản chính thức. Embedding tính lại khớp các bank cũ (cos ≥ 0,9998).
  - v2 và v3: cả ba mô hình đạt 178/178 khác ngày, 215/215 toàn bộ.
  - Validation 2 (khác ngày): FR albedo đúng 2116/2116 phép thử ở mọi cấu hình gallery, trung bình 100%. FR normal và FRC đúng 2113/2116, trung bình 99,96%.
  - Kiểm tra đối chứng: khi xáo nhãn gallery, cả ba rơi về mức ngẫu nhiên (4,6 / 6,5 / 6,9 trên 178).

- `27_Marigold_Pseudo_Normals_Colab.ipynb`: Marigold-normals v1.1 sinh pháp tuyến giả từ ảnh 2D. Chỉ dùng validation; test không được đọc.
  - Phần 1: sai số góc so với pháp tuyến photometric stereo trên 250 phiên validation. Có mốc mặt phẳng, phép bỏ độ nghiêng tổng thể và kiểm tra cả 48 hoán vị trục.
  - Phần 2: FR `w600k_r50` trên pháp tuyến giả, chấm v2, v3 và validation 2. So hai cách ghép: giả–giả và probe giả với gallery thật.
  - Phần 3 (`RUN_DIGIFACE = True`): sinh pháp tuyến giả cho DigiFace, lưu dạng uint8 theo định dạng NPY Photoface, mỗi người một `.npz`. Chạy tiếp được nếu bị ngắt giữa chừng.
  - Đã chạy 01–02/12/2026 trên T4 (bản có output là bản ở đây). Sai số góc 25,1° (trung vị 23,4°) so với 35,6° của mặt phẳng, bỏ độ nghiêng còn 20,1°. FR trên pháp tuyến giả: giả–giả 171/178 (v2), validation 2 89,82%; probe giả với gallery thật 161/178, validation 2 86,69%. Phần 3 dừng ở 1301/2000 người (20,8 s/người), chạy tiếp được.
- `28_Train_C1V4_Protocol_v4_Val100_Colab.ipynb`: C1V4 = công thức C1 giữ nguyên, huấn luyện lại trên protocol v4 (không có test; validation 100 người / 633 probe, 511 khác ngày; train 320 người).
  - Đã chạy 02–03/12/2026, epoch chọn 24/25: khác ngày **448/511 (87,67%)**, toàn bộ 568/633 (89,73%), EER 3,91%. 35 người cũ 171/178 (C1 trên v2: 174/178), 65 người mới 295/333.
- `29_Train_C1V4E_Emotion_Adversary_Protocol_v4_Colab.ipynb`: C1V4E = C1V4 + đầu đoán biểu cảm qua lớp đảo gradient (trọng số 1,0, hệ số tăng tới 0,5; nhãn `artifacts/final_selection/attribute_labels.csv`). Mốc so sánh là C1V4 trên cùng validation; chạy trên tài khoản Drive có `C1V4_best.npz`. Có luồng dọn checkpoint mồ côi trên Drive (`CLEAN_ROOT_ORPHANS`).
  - Đã chạy 03/12/2026, epoch chọn 25/25: khác ngày 418/511 (81,80%), **kém C1V4 có ý nghĩa** (McNemar 47 so với 17, p = 0,0002). Biểu cảm còn đọc được từ embedding tăng từ 70,9% lên 74,5%, tức đầu đối kháng không xóa được biểu cảm.
- `30_Train_C1V4R_Capture_Shift_Protocol_v4_Colab.ipynb`: chống lệch giữa hai đợt chụp (12/2007–6/2008 và 6/2009–2/2010). Lỗi của C1V4 khi probe khác đợt với ảnh đăng ký là 26/104, cùng đợt là 37/407. Một notebook cho ba run, chọn bằng `RUN_ID`:
  - `C1V4R2` (chạy trước): R1 cộng sampler theo đợt. Người có ảnh ở cả hai đợt được lấy xen kẽ đợt trong K = 4 và xuất hiện gấp đôi mỗi vòng. Nhờ đó nhóm có positive khác đợt tăng từ 7% lên 20%.
  - `C1V4R1`: ablation của R2, không có sampler theo đợt. Run này chuẩn hóa cả train lẫn validation: albedo chia median vùng mặt, normal được xoay để pháp tuyến trung bình trùng trục sâu (`face_mean_frame`). Góc giữa hai đợt giảm từ 29–32° xuống dưới 1°. Augmentation chỉ dùng khi train, gồm gain/gamma albedo, thu nhỏ, làm mờ, co giãn độ nổi normal 0,7–1,4× và nhiễu góc normal.
  - `C1V4R2B`: R2 với seed B. Ensemble R3 là trung bình cosine của R2 và R2B với trọng số bằng nhau. Ô cuối tự chấm R3 và so sánh McNemar với C1V4.
  - Đã chạy 03–04/12/2026. Chuẩn hóa khung normal đưa góc lệch giữa hai đợt từ 32,1° về 0°. Kết quả khác ngày:
    - R2: 452/511 (88,45%), chọn epoch 21;
    - R1: 453/511 (88,65%), chọn epoch 24;
    - R2B: 464/511 (90,80%), chọn epoch 18;
    - **R3: 462/511 (90,41%)**;
    - mốc so sánh C1V4: 448/511.
  - McNemar so với C1V4: R1 p = 0,58, R2 p = 0,68, R2B p = 0,036, R3 p = 0,081. R3 so với R2: p = 0,013.
  - Sampler theo đợt không có tác dụng (R2 so với R1: 14/15, p = 1). Riêng seed đã làm lệch 12 probe (R2 so với R2B).
  - Lỗi khác đợt: C1V4 26/104; R1 23; R2 23; R2B 16; R3 19.
  - Notebook có output ở đây là lượt chạy cuối (`C1V4R2B`). Kết quả của R2/R1 nằm trong `drive_results_20261204/`.
- `31_Train_C1V4B_Seed_B_Protocol_v4_Colab.ipynb`: C1V4B là C1V4 chỉ đổi seed thành 20261023, trùng seed của R2B. Nhờ đó mỗi công thức có hai seed: {C1V4, C1V4B} và {C1V4R2, C1V4R2B}. Cần notebook này vì R2 và R2B lệch nhau 12 probe chỉ do seed.
  - Phép so sánh chính, cố định trước: ensemble mốc C1V4 + C1V4B so với R3, bằng McNemar. Notebook cũng báo trung bình ± độ lệch của hai seed, trung bình epoch 21–25 và các cặp cùng seed. Kết quả ghi vào `reports/31_seed_paired_comparison.json`.
  - Chạy trên tài khoản Drive có bank của C1V4, C1V4R2 và C1V4R2B.
  - **Kết quả (05/12/2026):**
    - C1V4B: 449/511 (87,87%), chọn epoch 25. Mốc rất ổn định theo seed: so với C1V4 là 17/18 probe bất đồng, p = 1.
    - Ensemble mốc: 452/511. R3: 462/511.
    - **Phép so sánh chính: 16 so với 26 probe bất đồng, p = 0,16, chưa có ý nghĩa thống kê.**
    - Trung bình công thức: mốc 87,77% ± 0,14, R2 89,63% ± 1,66 (+1,9 điểm). Ở epoch 21–25: 87,46% so với 89,02%.
    - Cặp cùng seed: seed A +4 (p = 0,68), seed B +15 (p = 0,017).
- `32_Train_C1V4P2D_DigiFace_Init_Protocol_v4_Colab.ipynb`: khởi tạo cả hai backbone từ DigiFace (đúng `backbone_init.pt` của notebook 25, kiểm SHA256), trên protocol v4. Lý do: ở v2, C1P2D giảm khoảng 65% lỗi khác ngày của C1 trên validation 2 (cách tính chặt 192 → 67), trong khi R2 chỉ thêm khoảng 2 điểm.
  - C1V4P2D = C1V4 + khởi tạo DigiFace; C1V4R2P2D = C1V4R2 + khởi tạo DigiFace. Cả hai dùng seed A, chỉ khác mốc của mình ở hai khóa `backbone_init_*`.
  - Phép so sánh chính, cố định trước: C1V4P2D so với C1V4, bằng McNemar. Thêm C1V4R2P2D so với C1V4R2 và C1V4P2D, ensemble P2D so với R3, lỗi khác đợt, lỗi hạng 2–3, số lỗi "cứng" (27 probe cả C1V4, C1V4B, C1V4R2, C1V4R2B đều sai) được sửa. Kết quả ghi vào `reports/32_<RUN_ID>_digiface_v4.json`.
  - Chạy `RUN_ID='C1V4P2D'` trước, rồi `'C1V4R2P2D'`, trên tài khoản Drive có `pretrain/digiface_convnext_small/` và bank của notebook 28–31.
  - C1V4P2D xong ngày 05/12/2026: chọn epoch 17, khác ngày **487/511 (95,30%)**, toàn bộ 607/633, EER 2,66%; so với C1V4 48/9 probe bất đồng, p = 1,5 × 10⁻⁷. 35 người cũ 176/178, 65 người mới 316/333.
  - C1V4R2P2D xong (12:05 ngày 05/12): 493/511 (96,48%), so với C1V4P2D 8/2, p = 0,11. Ensemble P2D 490/511. Bản notebook trong repo là bản đã chạy (run cuối C1V4R2P2D).
- `33_Summary_Table_Protocol_v4.ipynb`: bảng tổng hợp mọi run protocol v4 (notebook 28 đến mới nhất). Notebook tự tìm các thư mục `DATN/final/runs/C1V4*`, nên run mới tự xuất hiện. Mọi số được tính lại từ bank `banks/<RUN_ID>_best.npz`: khác ngày kèm CI Wilson, toàn bộ, EER, TAR@FAR1%, lỗi khác đợt, lỗi hạng 2–3, nhóm 35 người cũ và 65 người mới, trung bình epoch 21–25, lỗi cứng được sửa, McNemar so với C1V4. Có thêm các ensemble mốc, R3, P2D và FR albedo nếu có bank. Run chưa xong hiện số tạm từ `metrics.jsonl`. Notebook không cần gói runtime: chạy trên Colab (tự mount Drive) hoặc ở máy với Google Drive for desktop (`G:/My Drive`, đổi bằng biến môi trường `DRIVE_ROOT`). Đầu ra `reports/33_v4_summary.{csv,md,json}`, `33_v4_summary_table.png`, `33_v4_learning_curves.png` (đổi thư mục bằng `V4_SUMMARY_OUT`). Sinh lại bằng `python -m tools.build_v4_summary_notebook` (thêm `--force` để ghi đè bản đã chạy).
  - Bản trong repo đã chạy ở máy ngày 07/12/2026, sau khi notebook 32 xong: 12 dòng (8 run, 3 ensemble, FR). Tốt nhất là C1V4R2P2D 493/511 (96,48%); FR 511/511. Đầu ra chép vào `artifacts/final_selection/drive_results_20261205/reports/33/`.
- `34_Train_C1V5R2P2D_MTL_Protocol_v5_Colab.ipynb`: protocol v5 là cách chia train/test của một đồ án trước trên cùng dữ liệu, dùng theo yêu cầu của thầy để có mốc so sánh. Test có 68 người, 288 probe (157 khác ngày) và trùng từng byte với test v2. Train có 352 người / 2.621 phiên. Không có validation: `validation_*.csv` là bản sao của `test_*.csv`. Số chính là **epoch 25**, cố định trước khi chạy; `best.pt` (chọn trên test) chỉ là số lạc quan. Protocol được sinh bằng `python -m faceid.v5_protocol`, ghi vào `artifacts/experiments/protocol_v5`.
  - Chọn run bằng `RUN_ID`, theo thứ tự:
    1. C1V5R2P2D (mặc định)
    2. C1V5MT: thêm hai đầu MLP đoán kính và cảm xúc trên embedding.
    3. C1V5MTD: tách đặc trưng thuộc tính bằng attention SPP + CBAM ở cuối mỗi backbone; nhánh nhận dạng dùng F − F_attr.
    4. Tùy chọn: C1V5P2D, C1V5R2, C1V5.
  - Hai run multi-task dùng CE cân bằng lớp và trọng số bất định Kendall, không đảo gradient. Nhãn lấy từ `protocol_v5/attribute_labels.csv`.
  - Đầu ra:
    - `banks/<RUN_ID>_last.npz`
    - `reports/34_<RUN_ID>_attributes.json`: balanced accuracy của kính và cảm xúc trên 356 phiên test.
    - `reports/34_v5_summary.{md,json,png}`: bảng các run, InsightFace và McNemar.
  - Mốc InsightFace `w600k_r50` (`python -m tools.v5_fr_reference`): albedo 287/288, normal 286/288, gộp 287/288; khác ngày 157/157.
- `35_Summary_All_Results_Protocol_v4_v5.ipynb`: tổng hợp mọi kết quả từ protocol v4 đến nay (notebook 28–34), tính lại từ bank trên Drive như notebook 33 (dùng lại hàm chấm của 33, thêm AUC và Rank-5). v4: các run `C1V4*` (`_best.npz`), ba ensemble, FR albedo. v5: các run `C1V5*` ở epoch 25 (`_last.npz`, số chính) kèm epoch tốt nhất trên test (lạc quan), FR từ `v5_fr_reference.json`, độ chính xác cân bằng của đầu thuộc tính. Thêm bảng tổng quan công thức × protocol (chỉ so trong cùng cột), dòng thời gian theo notebook, các McNemar chính (đánh dấu phép so sánh cố định trước) và lỗi còn lại chung cho mọi run. Không cần gói runtime; chạy trên Colab hoặc ở máy với Google Drive for desktop. Đầu ra `reports/35_overview.{csv,md,png}`, `35_v4.csv`, `35_v5.csv`, `35_timeline.csv`, `35_key_tests.csv`, `35_summary.{md,json}`, `35_learning_curves.png` (đổi thư mục bằng `OVERALL_SUMMARY_OUT`). Sinh lại bằng `python -m tools.build_overall_summary_notebook`.
  - Bản trong repo đã chạy ở máy ngày 12/12/2026, đầu ra ghi vào `DATN/final/reports/35_*` (có cả dòng FR v4 và v5): số khớp notebook 33 và 34. v4 tốt nhất C1V4R2P2D 493/511 (96,48%); v5 tốt nhất C1V5P2D và C1V5MT cùng 277/288 (96,18%) ở epoch 25; C1V5 → C1V5P2D +12 probe, p = 0,023 (thăm dò).
- `36_Train_C1V5MTS_Scratch_MTL_Protocol_v5_Colab.ipynb`: protocol v5 như notebook 34, nhưng **không pretrain**: cả hai nhánh ConvNeXt Small khởi tạo ngẫu nhiên, không ImageNet, không DigiFace.
  - Chọn run bằng `RUN_ID`:
    1. C1V5MTS (mặc định): C1V5 không pretrain, thêm hai đầu kính và cảm xúc trên embedding dùng chung (như C1V5MT).
    2. C1V5S: C1V5 không pretrain, không có đầu thuộc tính. Dùng làm đối chứng để tách riêng tác dụng của đa nhiệm.
  - So với C1V5: `pretrained=false`; `freeze_epochs=0` và `unfreeze_warmup_epochs=0` (đóng băng một backbone ngẫu nhiên là vô nghĩa); `backbone_lr=3e-4` thay vì 3e-5. Không dùng công thức R2.
  - So sánh cố định trước khi chạy: C1V5MTS vs C1V5S, C1V5S vs C1V5, C1V5MTS vs C1V5, C1V5MTS vs C1V5MT.
  - Đầu ra:
    - `reports/36_<RUN_ID>_attributes.json`, `36_<RUN_ID>_normal_frame.json`
    - `reports/36_v5_scratch_summary.{md,json,png}`: đọc mọi bank `C1V5*` có trên Drive.
- `38_Train_C1V5R2MTR_Reference_MTL_ImageNet_Protocol_v5_Colab.ipynb`: protocol v5, **học đa nhiệm theo sơ đồ của đồ án tham chiếu**, khởi tạo **ImageNet** (không DigiFace). Hai câu hỏi: kết quả có phải chỉ nhờ DigiFace không, và đa nhiệm có giúp không.
  - Sơ đồ đa nhiệm (`attribute_heads.mode = "disentangle"`, `"adversarial": true`): trên bản đồ đặc trưng cuối của mỗi nhánh, 5 khối attention lần lượt tách kính → râu → cảm xúc → tư thế → giới tính. Mỗi phần tách ra vào một đầu phân loại; sau mỗi bước, phần còn lại qua GRL (hệ số 1) vào một đầu đối kháng đoán thuộc tính vừa tách. Tổng 10 loss phụ, trọng số bất định được học.
  - Chọn run bằng `RUN_ID`:
    1. C1V5R2MTR (mặc định): C1V5R2 + đa nhiệm trên. Config chỉ khác C1V5R2 ở `attribute_heads`, `attribute_labels_path`.
    2. C1V5MTR (tùy chọn): C1V5 (không R2) + cùng đa nhiệm.
  - So sánh cố định trước khi chạy: C1V5R2MTR vs C1V5R2 (chính), C1V5R2MTR vs C1V5R2P2D, C1V5R2P2D vs C1V5R2, C1V5MTR vs C1V5.
  - Đầu ra: `reports/38_<RUN_ID>_attributes.json` (có cả độ chính xác của đầu đối kháng: 50% = thuộc tính đã bị xóa khỏi phần còn lại), `38_<RUN_ID>_normal_frame.json`, `38_v5_mtl_reference_summary.{md,json,png}`.
  - Kết quả (21/12): C1V5R2MTR **sụp** sau khi mở backbone, 114/288 so với 271/288 của C1V5R2 (gradient đảo không bị chặn; khoảng cách positive/negative về 0). Xem notebook 39.
- `39_Train_C1V5R2MTC_Confusion_MTL_ImageNet_Protocol_v5_Colab.ipynb`: protocol v5, làm lại notebook 38 để không sụp. Giữ 5 đầu thuộc tính tách tuần tự, C1V5R2, ImageNet.
  - Đối kháng có chặn (`"adversarial": {"attributes": ["Spectacles", "Emotion", "Pose"], "loss": "confusion", "weight": 0.3}`): đầu đối kháng học trên phần còn lại đã tách gradient; đặc trưng nhận confusion loss đẩy dự đoán về phân phối đều (≥ ln 2), không GRL. Trọng số tăng theo lịch DANN từ lúc mở backbone (0 khi đóng băng). Không đối kháng giới tính/râu. Đối kháng không nằm trong trọng số bất định.
  - RUN_ID: C1V5R2MTC. Config chỉ khác C1V5R2 ở `attribute_heads`, `attribute_labels_path`.
  - Lượt đầu `STOP_AFTER_EPOCHS=5`, xem ô "Kiểm tra ổn định theo epoch" (chuẩn gradient, khoảng cách negative, độ chính xác đầu đối kháng); tiêu chí không sụp ghi trước: epoch 25 có khoảng cách negative > 0,5 và Rank-1 ≥ 250/288.
  - So sánh cố định trước khi chạy: C1V5R2MTC vs C1V5R2 (chính), vs C1V5R2MTR, vs C1V5R2P2D; C1V5R2P2D vs C1V5R2.
  - Đầu ra: `reports/39_<RUN_ID>_attributes.json`, `39_<RUN_ID>_normal_frame.json`, `39_v5_mtl_confusion_summary.{md,json,png}`.
- Kết quả tải về và phân tích lỗi của 27–29: `artifacts/final_selection/drive_results_20261203/` (README ở đó). Kết quả của 30: `artifacts/final_selection/drive_results_20261204/`. Kết quả của 31, 32 và 33: `artifacts/final_selection/drive_results_20261205/`.

## Tạo lại notebook

```powershell
python -m tools.make_contrastive_configs
python -m tools.build_contrastive_notebook --overwrite-unexecuted
python -m tools.build_contrastive_notebook --loss-ablations  # chỉ ghi notebook 15–18, không đụng notebook đã chạy
python -m tools.build_contrastive_notebook --protocol-v5-mtl-confusion  # chỉ ghi notebook 39 (C1V5R2MTC)
python -m tools.build_contrastive_notebook --fr-contrastive  # chỉ ghi notebook 19 (FRC)
python -m tools.build_contrastive_notebook --singles-positive  # chỉ ghi notebook 20–22 (C1TD/C1SD/C1PD)
python -m tools.build_fr_recheck_notebook  # notebook 23 (chạy lại ba mô hình FR)
python -m tools.build_speed_notebook
python -m tools.build_fr_finetune_notebook
python -m tools.build_validation_report_notebook
python -m tools.build_marigold_notebook  # notebook 27 (Marigold)
python -m tools.make_contrastive_configs && python -m tools.build_contrastive_notebook --protocol-v4  # notebook 28 (C1V4)
python -m tools.make_contrastive_configs && python -m tools.build_contrastive_notebook --emotion-adversary  # notebook 29 (C1V4E)
python -m tools.make_contrastive_configs && python -m tools.build_contrastive_notebook --capture-shift  # notebook 30 (C1V4R1/R2/R2B)
python -m tools.make_contrastive_configs && python -m tools.build_contrastive_notebook --baseline-seed-b  # notebook 31 (C1V4B)
python -m tools.make_contrastive_configs && python -m tools.build_contrastive_notebook --digiface-v4  # notebook 32 (C1V4P2D/C1V4R2P2D)
python -m faceid.v5_protocol && python -m tools.v5_fr_reference  # protocol v5 + mốc InsightFace
python -m tools.make_contrastive_configs && python -m tools.build_contrastive_notebook --protocol-v5  # notebook 34 (C1V5*)
python -m tools.build_overall_summary_notebook  # notebook 35 (tổng hợp v4 + v5)
python -m tools.make_contrastive_configs && python -m tools.build_contrastive_notebook --protocol-v5-scratch  # notebook 36 (C1V5MTS/C1V5S)
python -m tools.make_contrastive_configs && python -m tools.build_contrastive_notebook --protocol-v5-mtl-reference  # notebook 38 (C1V5R2MTR/C1V5MTR)
```
