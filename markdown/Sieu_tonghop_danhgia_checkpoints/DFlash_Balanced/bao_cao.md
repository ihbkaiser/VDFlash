# Báo cáo chẩn đoán DFlash Balanced

**Trạng thái INCOMPLETE.** Bản tổng hợp ngày 05/12/2026. Ô kết quả trống dành cho phép đo còn thiếu. Bảng lịch sử giữ nguyên phiên nguồn và cỡ mẫu. CI trong các bảng chuẩn là 95%.

## 1. Checkpoint và scorecard

**Phiên bản** Phase 2, step 6375. **Cấu hình** DFlash depth 3 · layers [1, 9, 17, 25, 33] · block 16. **Target** Qwen2.5-VL-3B-Instruct. [Báo cáo gốc](../../Baocao_DFlash_4Config_20261029/bao_cao_dflash_3layer_balanced_1_9_17_25_33.md) · [Danh mục checkpoint](../../../HF_checkpoint.md)

| Nhóm | Mục tiêu | Ca tái dùng | Ca cần bù |
| --- | --- | --- | --- |
| 1A · VDC50 | 1200 | 400 | 800 |
| 1B · Zero timing | 200 | 0 | 200 |
| 1A-FA | 300 | 100 | 200 |
| 1B · attention | 1200 | 0 | 1200 |
| 2 · replay (cặp) | 200 | 100 | 100 |
| 3 · held-out | 2100 | 1400 | 700 |

| Tiêu chí | Kết quả | Bằng chứng |
| --- | --- | --- |
| C1 · Chịu Cut | PARTIAL | 0/4 budget có cận dưới Δτ effective vượt −0,05. |
| C2 · Sử dụng visual |  |  |
| C3 · Context dài và vị trí | OBSERVED | Tỷ số τ dài/400 và hazard theo slot ở mục 8. |
| C4 · Tăng tốc thực tế | OBSERVED | Cận dưới ESR vượt 1× ở 2/2 ô đã đo (13K Full, 25K Full). |
| C5 · Chất lượng và output contract | OBSERVED | Điểm tác vụ và parity theo phiên ở mục 7. Biên chất lượng chưa xác lập. |

## 2. Thiết lập và chất lượng dữ liệu

Ma trận mục tiêu dùng VDC50 với 50 video ở mỗi mốc 400/3K/13K/25K và selector temporal_spatial. Ở các lượt DFlash tháng 12, held-out giữ SDPA, max token mặc định 128 cho VDC/VideoChair/VidHalluc và 64 cho MVBench. ESR dùng tổng thời gian sinh AR/spec, DSR dùng decode timer AR/spec. Tau chỉ tính trên vòng verify hợp lệ. Bảng tính lại dùng bootstrap theo video, 2.000 lần lấy mẫu, seed 20261204.

| GPU | Backend | Torch | CUDA | Max token | Lượt nguồn |
| --- | --- | --- | --- | --- | --- |
| NVIDIA RTX A4000 | sdpa | 2.5.1+cu121 | 12.1 | 64 | mvbench |
| NVIDIA GeForce RTX 3090 | vdflash_fa | 2.5.1+cu121 | 12.1 | 128 | vdc50_13000_fa, vdc50_25000_fa |
| NVIDIA GeForce RTX 3090 | sdpa | 2.5.1+cu121 | 12.1 | 128 | vdc50_13000_sdpa, vdc50_25000_sdpa |
| NVIDIA RTX A4000 | sdpa | 2.5.1+cu121 | 12.1 | 128 | vdc50_3000_sdpa, vdc50_400_sdpa, videochair, vidhalluc |

| Frames trong config | Min pixels | Max pixels |
| --- | --- | --- |
| 12 | 200704 | 200704 |

Pixel và frame ở bảng này là giá trị mặc định trong run config. Budget VDC dùng calibration theo từng mẫu. Mỗi arm tương thích có sẵn Target AR ghép trong phiên nguồn.

[Provenance, hash cấu hình và manifest](provenance.json) · [Đối chiếu điều kiện tái dùng](../../RA_SOAT_TAI_SU_DUNG_CHAN_DOAN_5_CHECKPOINT_20261205.md)

## 3. Nhóm 1A · Visual retention

**Câu hỏi.** Giảm context của drafter ảnh hưởng thế nào đến acceptance, tốc độ và KV khi target vẫn nhận full video?

| Budget | Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | Visual giữ, TB | Draft KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Full | 50 | 1.545 [1.451, 1.649] | 2.545 [2.451, 2.649] | 1.677 [1.625, 1.731] | 1.804 [1.733, 1.882] | 22.0% | 398.7 | 1.68 |
| 400 | Ret75 |  |  |  |  |  |  |  |  |
| 400 | Ret50 |  |  |  |  |  |  |  |  |
| 400 | Ret25 |  |  |  |  |  |  |  |  |
| 400 | Ret10 |  |  |  |  |  |  |  |  |
| 400 | Cut | 50 | 1.439 [1.343, 1.541] | 2.439 [2.343, 2.541] | 1.620 [1.568, 1.675] | 1.736 [1.663, 1.812] | 22.0% | 0.0 | 0.51 |
| 3000 | Full | 50 | 1.402 [1.330, 1.484] | 2.402 [2.330, 2.484] | 1.119 [1.101, 1.138] | 1.227 [1.191, 1.265] | 28.0% | 3082.0 | 9.57 |
| 3000 | Ret75 |  |  |  |  |  |  |  |  |
| 3000 | Ret50 |  |  |  |  |  |  |  |  |
| 3000 | Ret25 |  |  |  |  |  |  |  |  |
| 3000 | Ret10 |  |  |  |  |  |  |  |  |
| 3000 | Cut | 50 | 1.310 [1.240, 1.382] | 2.310 [2.240, 2.382] | 1.102 [1.082, 1.121] | 1.190 [1.154, 1.226] | 28.0% | 0.0 | 0.54 |
| 13000 | Full | 50 | 1.264 [1.210, 1.316] | 2.264 [2.210, 2.316] | 0.762 [0.753, 0.771] | 0.527 [0.513, 0.540] | 14.0% | 13362.2 | 39.69 |
| 13000 | Ret75 |  |  |  |  |  |  |  |  |
| 13000 | Ret50 |  |  |  |  |  |  |  |  |
| 13000 | Ret25 |  |  |  |  |  |  |  |  |
| 13000 | Ret10 |  |  |  |  |  |  |  |  |
| 13000 | Cut | 50 | 1.185 [1.121, 1.249] | 2.185 [2.121, 2.249] | 0.754 [0.743, 0.764] | 0.516 [0.500, 0.531] | 14.0% | 0.0 | 0.54 |
| 25000 | Full | 50 | 1.250 [1.197, 1.302] | 2.250 [2.197, 2.302] | 0.719 [0.711, 0.728] | 0.366 [0.356, 0.377] | 20.0% | 24678.6 | 72.83 |
| 25000 | Ret75 |  |  |  |  |  |  |  |  |
| 25000 | Ret50 |  |  |  |  |  |  |  |  |
| 25000 | Ret25 |  |  |  |  |  |  |  |  |
| 25000 | Ret10 |  |  |  |  |  |  |  |  |
| 25000 | Cut | 50 | 1.232 [1.163, 1.298] | 2.232 [2.163, 2.298] | 0.720 [0.710, 0.730] | 0.367 [0.356, 0.379] | 20.0% | 0.0 | 0.53 |

### Paired contrasts trong cùng phiên

| Budget | Contrast | N | Δ τ proposal | Δ τ effective | Δ ESR × | Δ DSR × |
| --- | --- | --- | --- | --- | --- | --- |
| 400 | Cut − Full | 50 | -0.106 [-0.144, -0.071] | -0.106 [-0.144, -0.071] | -0.057 [-0.078, -0.038] | -0.068 [-0.094, -0.045] |
| 400 | Ret10 − Full |  |  |  |  |  |
| 400 | Ret10 − Cut |  |  |  |  |  |
| 3000 | Cut − Full | 50 | -0.092 [-0.132, -0.051] | -0.092 [-0.132, -0.051] | -0.017 [-0.027, -0.006] | -0.037 [-0.055, -0.018] |
| 3000 | Ret10 − Full |  |  |  |  |  |
| 3000 | Ret10 − Cut |  |  |  |  |  |
| 13000 | Cut − Full | 50 | -0.078 [-0.117, -0.040] | -0.078 [-0.117, -0.040] | -0.008 [-0.014, -0.003] | -0.011 [-0.019, -0.003] |
| 13000 | Ret10 − Full |  |  |  |  |  |
| 13000 | Ret10 − Cut |  |  |  |  |  |
| 25000 | Cut − Full | 50 | -0.019 [-0.071, 0.033] | -0.019 [-0.071, 0.033] | 0.001 [-0.006, 0.007] | 0.001 [-0.007, 0.009] |
| 25000 | Ret10 − Full |  |  |  |  |  |
| 25000 | Ret10 − Cut |  |  |  |  |  |

### Sweep lưu trữ tháng 11

DSR của các lượt dưới đây để trống vì thiếu decode timer của AR.

| Budget | Arm | N | τ proposal | τ effective | ESR × | DSR × |
| --- | --- | --- | --- | --- | --- | --- |
| 400 | Cut | 50 | 1.448 [1.351, 1.554] | 2.439 [2.342, 2.546] | 1.678 [1.624, 1.733] |  |
| 400 | Full | 50 | 1.543 [1.445, 1.646] | 2.534 [2.437, 2.637] | 1.730 [1.679, 1.786] |  |
| 400 | Ret10 | 50 | 1.492 [1.401, 1.596] | 2.483 [2.392, 2.588] | 1.708 [1.658, 1.762] |  |
| 3000 | Cut | 50 | 1.292 [1.224, 1.359] | 2.283 [2.216, 2.349] | 1.135 [1.115, 1.155] |  |
| 3000 | Full | 50 | 1.373 [1.306, 1.443] | 2.364 [2.298, 2.435] | 1.149 [1.129, 1.170] |  |
| 3000 | Ret10 | 50 | 1.345 [1.278, 1.416] | 2.335 [2.268, 2.406] | 1.149 [1.129, 1.170] |  |
| 13000 | Cut | 50 | 1.180 [1.115, 1.243] | 2.172 [2.108, 2.234] | 0.761 [0.751, 0.772] |  |
| 13000 | Full | 50 | 1.254 [1.200, 1.307] | 2.245 [2.192, 2.298] | 0.771 [0.762, 0.780] |  |
| 13000 | Ret10 | 50 | 1.282 [1.223, 1.339] | 2.275 [2.215, 2.331] | 0.779 [0.770, 0.788] |  |
| 25000 | Cut | 50 | 1.221 [1.159, 1.282] | 2.213 [2.152, 2.273] | 0.726 [0.717, 0.736] |  |
| 25000 | Full | 50 | 1.244 [1.193, 1.295] | 2.236 [2.186, 2.286] | 0.725 [0.716, 0.734] |  |
| 25000 | Ret10 | 50 | 1.299 [1.244, 1.355] | 2.290 [2.235, 2.347] | 0.735 [0.727, 0.744] |  |

#### Sweep lịch sử H200 · N=50 mỗi budget

| Budget | `full` (100%) | `retained_75` (75%) | `retained_50` (50%) | `retained_25` (25%) | `cut` (0%) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **400 tokens** | 2.464 [2.399, 2.530] | 2.466 [2.397, 2.535] | **2.476** [2.408, 2.546] | 2.447 [2.374, 2.516] | 2.457 [2.379, 2.535] |
| **3,000 tokens** | **2.412** [2.352, 2.477] | 2.396 [2.338, 2.457] | 2.392 [2.334, 2.456] | 2.371 [2.314, 2.431] | 2.311 [2.247, 2.379] |
| **13,000 tokens** | 2.245 [2.192, 2.298] | 2.255 [2.205, 2.306] | **2.283** [2.230, 2.338] | 2.273 [2.219, 2.329] | 2.232 [2.168, 2.296] |
| **25,000 tokens** | 2.259 [2.208, 2.309] | **2.299** [2.235, 2.365] | **2.298** [2.246, 2.353] | 2.287 [2.228, 2.348] | 2.279 [2.222, 2.341] |

[Nguồn lịch sử](../../Baocao_DFlash_4Config_20261029/bao_cao_dflash_3layer_balanced_1_9_17_25_33.md)

![F1 · Visual cut and position](figures/F1_visual_cut.png)

[PDF](figures/F1_visual_cut.pdf)

![F2 · Retention sweep](figures/F2_retention.png)

[PDF](figures/F2_retention.pdf)

## 4. Nhóm 1A-FA · Tốc độ triển khai

**Câu hỏi.** Tại 13K và 25K, arm nào tăng tốc trên backend triển khai? Các lượt DFlash hiện có trong bảng dùng FA trên RTX 3090. Latency theo thành phần được báo bằng giây.

| Budget | Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | AR s | Spec s | Prefill s | Select s | Draft s | Verify s | KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 13000 | Full | 50 | 1.225 [1.163, 1.293] | 2.225 [2.163, 2.293] | 1.039 [1.029, 1.049] | 1.146 [1.112, 1.181] | 16.0% | 5.884 | 5.674 | 3.942 | 0.000 | 0.189 | 1.527 | 39.69 |
| 13000 | Ret10 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 13000 | Cut |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 25000 | Full | 50 | 1.248 [1.198, 1.297] | 2.248 [2.198, 2.297] | 1.009 [1.004, 1.014] | 1.070 [1.045, 1.095] | 10.0% | 10.238 | 10.150 | 8.062 | 0.000 | 0.225 | 1.847 | 72.84 |
| 25000 | Ret10 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 25000 | Cut |  |  |  |  |  |  |  |  |  |  |  |  |  |

Cận dưới ESR vượt 1× ở 2/2 ô đã đo (13K Full, 25K Full). Đường 1× đánh dấu mức hòa vốn.

| Lượt FA | Peak allocated GiB của lượt |
| --- | --- |
| vdc50_13000_fa | 12.32 |
| vdc50_25000_fa | 14.94 |

Peak allocated lấy từ summary cấp lượt. Với campaign có nhiều checkpoint, giá trị áp dụng cho cả lượt.

![F4 · ESR, DSR, latency components and KV](figures/F4_timing.png)

[PDF](figures/F4_timing.pdf)

## 5. Nhóm 1B · VisualCut và attention

**Câu hỏi.** Giá trị feature visual và số vị trí visual ảnh hưởng riêng thế nào? Zero giữ vị trí và triệt giá trị. Cut bỏ các vị trí visual ở drafter. Các số Sparrow dưới đây lấy từ capture eager. ESR/DSR để dành cho timing sạch đủ điều kiện ghép.

| Budget | Arm | N capture | τ proposal | τ effective | ESR × | DSR × | Visual mass | Visual density | Generated mass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Full |  |  |  |  |  |  |  |  |
| 400 | Zero |  |  |  |  |  |  |  |  |
| 400 | Cut |  |  |  |  |  |  |  |  |
| 400 | Ret75 |  |  |  |  |  |  |  |  |
| 400 | Ret50 |  |  |  |  |  |  |  |  |
| 400 | Ret25 |  |  |  |  |  |  |  |  |
| 3000 | Full |  |  |  |  |  |  |  |  |
| 3000 | Zero |  |  |  |  |  |  |  |  |
| 3000 | Cut |  |  |  |  |  |  |  |  |
| 3000 | Ret75 |  |  |  |  |  |  |  |  |
| 3000 | Ret50 |  |  |  |  |  |  |  |  |
| 3000 | Ret25 |  |  |  |  |  |  |  |  |
| 13000 | Full |  |  |  |  |  |  |  |  |
| 13000 | Zero |  |  |  |  |  |  |  |  |
| 13000 | Cut |  |  |  |  |  |  |  |  |
| 13000 | Ret75 |  |  |  |  |  |  |  |  |
| 13000 | Ret50 |  |  |  |  |  |  |  |  |
| 13000 | Ret25 |  |  |  |  |  |  |  |  |
| 25000 | Full |  |  |  |  |  |  |  |  |
| 25000 | Zero |  |  |  |  |  |  |  |  |
| 25000 | Cut |  |  |  |  |  |  |  |  |
| 25000 | Ret75 |  |  |  |  |  |  |  |  |
| 25000 | Ret50 |  |  |  |  |  |  |  |  |
| 25000 | Ret25 |  |  |  |  |  |  |  |  |

| Budget | Zero − Full · Δτ effective | Cut − Full · Δτ effective | Zero − Cut · Δτ effective |
| --- | --- | --- | --- |
| 400 |  |  |  |
| 3000 |  |  |  |
| 13000 |  |  |  |
| 25000 |  |  |  |

#### VisualCut và Zero trên H200

| Budget | Contrast | $\Delta \tau_{\text{effective}}$ [95% CI] | $\Delta$ TPS [95% CI] | Ý nghĩa Thống kê |
| :--- | :--- | :--- | :--- | :--- |
| **400** | `cut - full` | -0.007 [-0.058, +0.052] | -1.9 [-4.4, +0.8] | CI chứa 0 (Cut và Full tương đương) |
| | `zero - full` | **-0.058** [-0.102, -0.012] | -5.1 [-6.9, -3.2] | **Zero làm giảm hiệu năng có ý nghĩa** |
| **3,000** | `cut - full` | **-0.101** [-0.146, -0.055] | -3.3 [-4.8, -1.8] | **Giảm rõ rệt (Visual features mang thông tin thiết yếu)** |
| | `zero - full` | **-0.091** [-0.151, -0.023] | -3.6 [-5.4, -1.5] | **Giảm rõ rệt** |
| **13,000** | `cut - full` | -0.013 [-0.058, +0.034] | +0.3 [-0.7, +1.1] | CI chứa 0 (Bão hòa thông tin visual) |
| | `zero - full` | **-0.065** [-0.107, -0.021] | -1.0 [-1.7, -0.4] | **Zero làm suy giảm hiệu năng** |
| **25,000** | `cut - full` | **+0.020** [-0.027, +0.065] | +0.4 [-0.0, +0.8] | **Cut nhỉnh hơn Full (Khử hiện tượng dilution)** |
| | `zero - full` | **-0.095** [-0.133, -0.057] | -0.1 [-0.4, +0.2] | **Zero tệ nhất (Nhiễu context nghiêm trọng)** |

[Nguồn lịch sử](../../Baocao_DFlash_4Config_20261029/bao_cao_dflash_3layer_balanced_1_9_17_25_33.md)

#### Mass và density trên H200

| Budget (Tokens) | Prompt Visual Mass | Prompt Text Mass (Question) | Generated Text Mass (Đã Sinh) | Current Draft Block (Causal) | Tổng Mass | Mật Độ Generated Text / Visual | Mật Độ Question / Visual |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **400** | 0.138 (13.8%) | 0.160 (16.0%) | **0.484 (48.4%)** | 0.217 (21.7%) | **1.000** | **35.4x** | 2.2x |
| **3,000** | 0.275 (27.5%) | 0.130 (13.0%) | **0.413 (41.3%)** | 0.182 (18.2%) | **1.000** | **140.3x** | 12.8x |
| **13,000** | **0.481 (48.1%)** | 0.145 (14.5%) | 0.241 (24.1%) | 0.133 (13.3%) | **1.000** | **751.9x** | 38.6x |
| **25,000** | **0.479 (47.9%)** | 0.161 (16.1%) | 0.234 (23.4%) | 0.127 (12.7%) | **1.000** | **1,835.7x** | 74.7x |

[Nguồn lịch sử](../../Baocao_DFlash_4Config_20261029/bao_cao_dflash_3layer_balanced_1_9_17_25_33.md)

#### Visual mass theo tầng trên H200

| Budget | Layer 0 (Input Projection) | Layer 1 (Middle Representation) | Layer 2 (Output Classifier) |
| :--- | :--- | :--- | :--- |
| **400 tokens** | 0.066 (6.6%) | 0.172 (17.2%) | **0.177 (17.7%)** |
| **3,000 tokens** | 0.172 (17.2%) | 0.318 (31.8%) | **0.335 (33.5%)** |
| **13,000 tokens** | 0.306 (30.6%) | 0.550 (55.0%) | **0.582 (58.2%)** |
| **25,000 tokens** | 0.352 (35.2%) | **0.568 (56.8%)** | 0.511 (51.1%) |

[Nguồn lịch sử](../../Baocao_DFlash_4Config_20261029/bao_cao_dflash_3layer_balanced_1_9_17_25_33.md)

## 6. Nhóm 2 · Fixed-trajectory replay

**Câu hỏi.** Full và Cut thay đổi proposal thế nào trên cùng greedy trajectory và lịch anchor? Bảng timing cung cấp bối cảnh sinh tự do tại cùng budget. Replay và timing giữ hai quỹ đạo nguồn.

| Budget | Arm | N tự do | τ proposal | τ effective | ESR × | DSR × | Parity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Full | 50 | 1.545 [1.451, 1.649] | 2.545 [2.451, 2.649] | 1.677 [1.625, 1.731] | 1.804 [1.733, 1.882] | 22.0% |
| 400 | Cut | 50 | 1.439 [1.343, 1.541] | 2.439 [2.343, 2.541] | 1.620 [1.568, 1.675] | 1.736 [1.663, 1.812] | 22.0% |
| 3000 | Full | 50 | 1.402 [1.330, 1.484] | 2.402 [2.330, 2.484] | 1.119 [1.101, 1.138] | 1.227 [1.191, 1.265] | 28.0% |
| 3000 | Cut | 50 | 1.310 [1.240, 1.382] | 2.310 [2.240, 2.382] | 1.102 [1.082, 1.121] | 1.190 [1.154, 1.226] | 28.0% |
| 13000 | Full | 50 | 1.264 [1.210, 1.316] | 2.264 [2.210, 2.316] | 0.762 [0.753, 0.771] | 0.527 [0.513, 0.540] | 14.0% |
| 13000 | Cut | 50 | 1.185 [1.121, 1.249] | 2.185 [2.121, 2.249] | 0.754 [0.743, 0.764] | 0.516 [0.500, 0.531] | 14.0% |
| 25000 | Full | 50 | 1.250 [1.197, 1.302] | 2.250 [2.197, 2.302] | 0.719 [0.711, 0.728] | 0.366 [0.356, 0.377] | 20.0% |
| 25000 | Cut | 50 | 1.232 [1.163, 1.298] | 2.232 [2.163, 2.298] | 0.720 [0.710, 0.730] | 0.367 [0.356, 0.379] | 20.0% |

| Budget | N cặp gốc | JSD bit | Top-1 changed | Hit@1 Full | Hit@1 Cut | Δ Hit@1 | Δ Hit@1 slot 1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 400 |  |  |  |  |  |  |  |
| 3000 | 50 |  |  |  |  |  |  |
| 13000 |  |  |  |  |  |  |  |
| 25000 | 50 |  |  |  |  |  |  |

Bản lịch sử 02/11 có giới hạn 256 token. Số liệu bên dưới giữ đúng provenance của bản đó.

#### Replay Full/Cut lịch sử · 50 video mỗi budget

| Visual budget | JSD [CI 95%], bit | Top-1 changed | Top-100 overlap | Entropy full / cut, bit | Target-hit@1 full → cut; Δ [CI 95%] |
|---:|---:|---:|---:|---:|---:|
| 400 | 0,0526 [0,0448; 0,0619] | 24,0% | 85,2% | 5,294 / 5,298 | 21,97% → 21,23%; −0,74 điểm [−1,05; −0,45] |
| 3.000 | 0,0766 [0,0713; 0,0819] | 33,7% | 79,7% | 5,536 / 5,546 | 19,73% → 19,24%; −0,49 điểm [−0,71; −0,27] |
| 13.000 | 0,1187 [0,1121; 0,1254] | 43,0% | 72,1% | 5,748 / 5,766 | 18,81% → 18,87%; +0,06 điểm [−0,30; +0,44] |
| 25.000 | 0,1522 [0,1451; 0,1590] | 49,6% | 67,4% | 5,820 / 5,752 | 18,31% → 19,02%; +0,71 điểm [+0,36; +1,06] |

[Nguồn lịch sử](../../DFlash_VisualCut_Distribution_20261102/final_report.md)

## 7. Nhóm 3 · Chất lượng và held-out

**Câu hỏi.** Full, Ret10 và Cut thay đổi điểm tác vụ, parity và tốc độ so với AR thế nào? Các ca quá ngắn có thể có timing và điểm chất lượng. N có τ đếm các ca có vòng verify hợp lệ.

### VideoChair

| Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR | Tokens spec | Lệch đầu tiên, TB | N có τ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | 100 | 1.493 [1.428, 1.563] | 2.493 [2.428, 2.563] | 1.323 [1.293, 1.354] | 1.496 [1.445, 1.551] | 22.0% | 116.3 | 117.4 | 41.1 | 100 |
| Ret10 |  |  |  |  |  |  |  |  |  |  |
| Cut | 100 | 1.389 [1.325, 1.454] | 2.389 [2.325, 2.454] | 1.291 [1.263, 1.319] | 1.440 [1.392, 1.488] | 22.0% | 116.3 | 117.4 | 41.1 | 100 |

| Arm | Metric | N | Target AR | Spec | Spec − AR |
| --- | --- | --- | --- | --- | --- |
| Full | rouge_l_max | 100 | 0.145 [0.135, 0.154] | 0.142 [0.134, 0.151] | -0.002 [-0.007, 0.001] |
| Full | gt_object_recall | 100 | 0.160 [0.148, 0.173] | 0.162 [0.150, 0.175] | 0.001 [-0.003, 0.007] |
| Full | novel_content_word_ratio | 100 | 0.830 [0.810, 0.848] | 0.834 [0.816, 0.851] | 0.004 [-0.003, 0.012] |
| Ret10 | rouge_l_max |  |  |  |  |
| Ret10 | gt_object_recall |  |  |  |  |
| Ret10 | novel_content_word_ratio |  |  |  |  |
| Cut | rouge_l_max | 100 | 0.145 [0.135, 0.154] | 0.142 [0.134, 0.151] | -0.002 [-0.007, 0.001] |
| Cut | gt_object_recall | 100 | 0.160 [0.148, 0.173] | 0.162 [0.150, 0.175] | 0.001 [-0.003, 0.007] |
| Cut | novel_content_word_ratio | 100 | 0.830 [0.810, 0.848] | 0.834 [0.816, 0.851] | 0.004 [-0.003, 0.012] |

### VidHalluc

| Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR | Tokens spec | Lệch đầu tiên, TB | N có τ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | 100 | 0.985 [0.881, 1.105] | 1.985 [1.881, 2.105] | 1.031 [1.015, 1.047] | 1.268 [1.192, 1.346] | 92.0% | 13.9 | 14.3 | 12.6 | 97 |
| Ret10 |  |  |  |  |  |  |  |  |  |  |
| Cut | 100 | 1.018 [0.891, 1.156] | 2.018 [1.891, 2.156] | 1.035 [1.019, 1.051] | 1.307 [1.229, 1.388] | 92.0% | 13.9 | 14.3 | 12.6 | 97 |

| Arm | Metric | N | Target AR | Spec | Spec − AR |
| --- | --- | --- | --- | --- | --- |
| Full | accuracy | 100 | 0.810 [0.730, 0.890] | 0.810 [0.730, 0.890] | 0.000 [0.000, 0.000] |
| Ret10 | accuracy |  |  |  |  |
| Cut | accuracy | 100 | 0.810 [0.730, 0.890] | 0.810 [0.730, 0.890] | 0.000 [0.000, 0.000] |

### MVBench

| Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR | Tokens spec | Lệch đầu tiên, TB | N có τ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | 500 | 0.625 [0.534, 0.722] | 1.625 [1.534, 1.722] | 0.989 [0.984, 0.995] | 0.798 [0.765, 0.835] | 100.0% | 4.1 | 4.1 |  | 218 |
| Ret10 |  |  |  |  |  |  |  |  |  |  |
| Cut | 500 | 0.849 [0.754, 0.942] | 1.849 [1.754, 1.942] | 1.001 [0.995, 1.006] | 0.904 [0.863, 0.947] | 100.0% | 4.1 | 4.1 |  | 218 |

| Arm | Metric | N | Target AR | Spec | Spec − AR |
| --- | --- | --- | --- | --- | --- |
| Full | accuracy | 500 | 0.642 [0.600, 0.685] | 0.642 [0.600, 0.685] | 0.000 [0.000, 0.000] |
| Ret10 | accuracy |  |  |  |  |
| Cut | accuracy | 500 | 0.642 [0.600, 0.685] | 0.642 [0.600, 0.685] | 0.000 [0.000, 0.000] |

[Kết quả scorer theo phiên](tables/heldout_quality_summary.csv) · [Điểm từng mẫu, lọc theo checkpoint](../../../results/checkpoint_diagnostics_reuse_20261205/heldout_quality_by_sample.csv)

![F6 · Paired held-out quality](figures/F6_heldout.png)

[PDF](figures/F6_heldout.pdf)

## 8. Insight bổ sung · Slot, draft iteration và text-state

### S1 · First rejection theo slot

Bảng minh họa slot 1 dùng Full và Cut, với risk set đếm số vòng đã tới slot. Bảng CSV giữ đủ các slot có trace.

| Budget | Arm | Video trong risk set | Block trong risk set | First reject | Hazard | Survival |
| --- | --- | --- | --- | --- | --- | --- |
| 400 | Full | 50 | 2154 | 682 | 0.317 | 0.683 |
| 400 | Cut | 50 | 2258 | 783 | 0.347 | 0.653 |
| 3000 | Full | 50 | 2398 | 827 | 0.345 | 0.655 |
| 3000 | Cut | 50 | 2491 | 891 | 0.358 | 0.642 |
| 13000 | Full | 50 | 2535 | 860 | 0.339 | 0.661 |
| 13000 | Cut | 50 | 2633 | 988 | 0.375 | 0.625 |
| 25000 | Full | 50 | 2535 | 856 | 0.338 | 0.662 |
| 25000 | Cut | 50 | 2567 | 941 | 0.367 | 0.633 |

![S1 · First-rejection hazard](figures/S1_slots.png)

[PDF](figures/S1_slots.pdf)

### S2 · Tiến trình sinh và attention theo tầng

| Budget dài | Arm | N ghép | τ effective dài / 400 |
| --- | --- | --- | --- |
| 13000 | Full | 50 | 0.905 [0.867, 0.942] |
| 13000 | Ret75 |  |  |
| 13000 | Ret50 |  |  |
| 13000 | Ret25 |  |  |
| 13000 | Ret10 |  |  |
| 13000 | Cut | 50 | 0.913 [0.871, 0.955] |
| 25000 | Full | 50 | 0.901 [0.862, 0.940] |
| 25000 | Ret75 |  |  |
| 25000 | Ret50 |  |  |
| 25000 | Ret25 |  |  |
| 25000 | Ret10 |  |  |
| 25000 | Cut | 50 | 0.931 [0.891, 0.972] |

![S2 · Acceptance by output progress](figures/S2_iterations.png)

[PDF](figures/S2_iterations.pdf)

[Bảng mọi slot](tables/draft_slot.csv) · [Bảng iteration tuyệt đối và theo đoạn](tables/draft_iteration.csv). Đếm số vòng hợp lệ và số video ở từng điểm. Các phần chưa có trace được để trống.

| Panel cần bổ sung | Kết quả |
| --- | --- |
| Latency từng vòng |  |
| Mass/density theo đoạn sinh |  |
| Ca minh họa và token ID theo slot |  |

### S3 · Can thiệp text-state

| Điều kiện | Feature audit | τ proposal | τ effective | ESR × | DSR × | Matched replay |
| --- | --- | --- | --- | --- | --- | --- |
| G × Full |  |  |  |  |  |  |
| G × Cut |  |  |  |  |  |  |
| A × Full |  |  |  |  |  |  |
| A × Cut |  |  |  |  |  |  |
| N × Full |  |  |  |  |  |  |
| N × Cut |  |  |  |  |  |  |

## 9. Diễn giải tổng hợp

Ở 25K trên SDPA, Cut − Full có Δτ effective **-0.019 [-0.071, 0.033]**, ΔESR **0.001 [-0.006, 0.007]** và ΔDSR **0.001 [-0.007, 0.009]** trên 50 video ghép.

Trong các ô FA đã đo, ESR trung bình cao nhất ở 13K Full, **1.039 [1.029, 1.049]×**, với DSR **1.146 [1.112, 1.181]×**.

| Kết luận cần bổ sung | Kết quả |
| --- | --- |
| Policy được chọn theo tiêu chí tốc độ/chất lượng |  |
| Bottleneck đã xác nhận |  |
| Kiểm định cơ chế bổ sung |  |

## 10. Giới hạn và kết luận

Kết luận giới hạn ở checkpoint, cohort, backend và GPU từng phiên. ESR/DSR của mỗi ô dùng AR cùng phiên. Exact parity là khớp toàn chuỗi greedy. Kết quả điểm tác vụ dùng thước đo riêng. Trạng thái INCOMPLETE theo coverage ở mục 1.

## 11. Phụ lục tái lập

| Hình theo template | File | Phạm vi |
| --- | --- | --- |
| F1 · Visual cut | [PDF](figures/F1_visual_cut.pdf) · [PNG](figures/F1_visual_cut.png) | Dữ liệu hiện có |
| F2 · Retention | [PDF](figures/F2_retention.pdf) · [PNG](figures/F2_retention.png) | Dữ liệu hiện có |
| F3 · Attention |  |  |
| F4 · Runtime | [PDF](figures/F4_timing.pdf) · [PNG](figures/F4_timing.png) | Dữ liệu hiện có |
| F5 · Replay |  |  |
| F6 · Held-out | [PDF](figures/F6_heldout.pdf) · [PNG](figures/F6_heldout.png) | Dữ liệu hiện có |
| S1 · Slot | [PDF](figures/S1_slots.pdf) · [PNG](figures/S1_slots.png) | Dữ liệu hiện có |
| S2 · Iteration | [PDF](figures/S2_iterations.pdf) · [PNG](figures/S2_iterations.png) | Dữ liệu hiện có |
| S3 · Text-state |  |  |

- [Provenance và hash cấu hình](provenance.json)
- [Coverage](tables/coverage.csv) · [Manifest ca còn thiếu](../../../results/checkpoint_diagnostics_report_pack_20261205/DFlash_Balanced_pending.jsonl)
- [Bảng bốn metric](tables/metrics_summary.csv) · [Paired contrasts](tables/paired_contrasts.csv)
- [Template](../../TEMPLATE_CHAN_DOAN_CHECKPOINT.md) · [Script dựng báo cáo và hình](../../../results/checkpoint_diagnostics_report_pack_20261205/build_reports.py)

- [Timing từng mẫu của checkpoint](../../../results/checkpoint_diagnostics_report_pack_20261205/DFlash_Balanced_timing_by_sample.jsonl)

| Lượt | Config nguồn | Raw JSONL |
| --- | --- | --- |
| mvbench | [run_config](../../../results/sparrow_e2_3b_eval_20261204/mvbench/run_config.json) | [samples](../../../results/sparrow_e2_3b_eval_20261204/mvbench/samples.jsonl) |
| vdc50_13000_fa | [run_config](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_fa/run_config.json) | [samples](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_fa/samples.jsonl) |
| vdc50_13000_sdpa | [run_config](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/run_config.json) | [samples](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) |
| vdc50_25000_fa | [run_config](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_fa/run_config.json) | [samples](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_fa/samples.jsonl) |
| vdc50_25000_sdpa | [run_config](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/run_config.json) | [samples](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) |
| vdc50_3000_sdpa | [run_config](../../../results/sparrow_e2_3b_eval_20261204/vdc50_3000_sdpa/run_config.json) | [samples](../../../results/sparrow_e2_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) |
| vdc50_400_sdpa | [run_config](../../../results/sparrow_e2_3b_eval_20261204/vdc50_400_sdpa/run_config.json) | [samples](../../../results/sparrow_e2_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) |
| videochair | [run_config](../../../results/sparrow_e2_3b_eval_20261204/videochair/run_config.json) | [samples](../../../results/sparrow_e2_3b_eval_20261204/videochair/samples.jsonl) |
| vidhalluc | [run_config](../../../results/sparrow_e2_3b_eval_20261204/vidhalluc/run_config.json) | [samples](../../../results/sparrow_e2_3b_eval_20261204/vidhalluc/samples.jsonl) |

Log campaign gốc · [gpu0.log](../../../results/sparrow_e2_3b_eval_20261204/logs/gpu0.log) · [gpu1.log](../../../results/sparrow_e2_3b_eval_20261204/logs/gpu1.log) · [gpu1_part1.log](../../../results/sparrow_e2_3b_eval_20261204/logs/gpu1_part1.log) · [gpu1_part2.log](../../../results/sparrow_e2_3b_eval_20261204/logs/gpu1_part2.log)

### Dựng lại từ repo root

```bash
MPLCONFIGDIR=/tmp/vdflash-report-pack python results/checkpoint_diagnostics_report_pack_20261205/build_reports.py
```

