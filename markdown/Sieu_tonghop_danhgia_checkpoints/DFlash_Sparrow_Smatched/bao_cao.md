# Báo cáo chẩn đoán DFlash Sparrow-Smatched

**Trạng thái INCOMPLETE.** Bản tổng hợp ngày 05/12/2026. Ô kết quả trống dành cho phép đo còn thiếu. Bảng lịch sử giữ nguyên phiên nguồn và cỡ mẫu. CI trong các bảng chuẩn là 95%.

## 1. Checkpoint và scorecard

**Phiên bản** Phase 2, step 6372. **Cấu hình** DFlash depth 3 · layers [1, 9, 17, 25, 33] · block 16 · IVSB L17 + Recursive-1. **Target** Qwen2.5-VL-3B-Instruct. [Báo cáo gốc](../../Baocao_Sparrow_Smatched_3B_20261204/bao_cao_sparrow_smatched_3b_20261204.md) · [Danh mục checkpoint](../../../HF_checkpoint.md)

| Nhóm | Mục tiêu | Ca tái dùng | Ca cần bù |
| --- | --- | --- | --- |
| 1A · VDC50 | 1200 | 1200 | 0 |
| 1B · Zero timing | 200 | 0 | 200 |
| 1A-FA | 300 | 300 | 0 |
| 1B · attention | 1200 | 600 | 600 |
| 2 · replay (cặp) | 200 | 200 | 0 |
| 3 · held-out | 2100 | 2100 | 0 |

| Tiêu chí | Kết quả | Bằng chứng |
| --- | --- | --- |
| C1 · Chịu Cut | PASS | 4/4 budget có cận dưới Δτ effective vượt −0,05. |
| C2 · Sử dụng visual | OBSERVED | Full/Zero/Cut trên capture và JSD/Hit@1 trên replay, mục 5–6. |
| C3 · Context dài và vị trí | OBSERVED | Tỷ số τ dài/400 và hazard theo slot ở mục 8. |
| C4 · Tăng tốc thực tế | OBSERVED | Cận dưới ESR vượt 1× ở 4/6 ô đã đo (13K Ret10, 13K Cut, 25K Ret10, 25K Cut). |
| C5 · Chất lượng và output contract | OBSERVED | Điểm tác vụ và parity theo phiên ở mục 7. Biên chất lượng chưa xác lập. |

## 2. Thiết lập và chất lượng dữ liệu

Ma trận mục tiêu dùng VDC50 với 50 video ở mỗi mốc 400/3K/13K/25K và selector temporal_spatial. Ở các lượt DFlash tháng 12, held-out giữ SDPA, max token mặc định 128 cho VDC/VideoChair/VidHalluc và 64 cho MVBench. ESR dùng tổng thời gian sinh AR/spec, DSR dùng decode timer AR/spec. Tau chỉ tính trên vòng verify hợp lệ. Bảng tính lại dùng bootstrap theo video, 2.000 lần lấy mẫu, seed 20261204.

| GPU | Backend | Torch | CUDA | Max token | Lượt nguồn |
| --- | --- | --- | --- | --- | --- |
| NVIDIA RTX A4000 | sdpa | 2.5.1+cu121 | 12.1 | 64 | mvbench |
| NVIDIA GeForce RTX 3090 | vdflash_fa | 2.5.1+cu121 | 12.1 | 128 | vdc50_13000_fa, vdc50_25000_fa |
| NVIDIA GeForce RTX 3090 | sdpa | 2.5.1+cu121 | 12.1 | 128 | vdc50_13000_sdpa, vdc50_25000_sdpa, vidhalluc |
| NVIDIA RTX A4000 | sdpa | 2.5.1+cu121 | 12.1 | 128 | vdc50_3000_sdpa, vdc50_400_sdpa, videochair |

| Frames trong config | Min pixels | Max pixels |
| --- | --- | --- |
| 12 | 200704 | 200704 |

Pixel và frame ở bảng này là giá trị mặc định trong run config. Budget VDC dùng calibration theo từng mẫu. Mỗi arm tương thích có sẵn Target AR ghép trong phiên nguồn.

VidHalluc trong phiên Smatched chạy trên 3090 và giữ AR của chính phiên đó. Hash AR chỉ trùng 90/100 mẫu khi đối chiếu phiên E2 trên A4000.

[Provenance, hash cấu hình và manifest](provenance.json) · [Đối chiếu điều kiện tái dùng](../../RA_SOAT_TAI_SU_DUNG_CHAN_DOAN_5_CHECKPOINT_20261205.md)

## 3. Nhóm 1A · Visual retention

**Câu hỏi.** Giảm context của drafter ảnh hưởng thế nào đến acceptance, tốc độ và KV khi target vẫn nhận full video?

| Budget | Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | Visual giữ, TB | Draft KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Full | 50 | 1.383 [1.318, 1.452] | 2.383 [2.318, 2.452] | 1.639 [1.593, 1.690] | 1.735 [1.680, 1.797] | 22.0% | 398.7 | 1.68 |
| 400 | Ret75 | 50 | 1.418 [1.344, 1.491] | 2.418 [2.344, 2.491] | 1.647 [1.597, 1.703] | 1.750 [1.690, 1.817] | 22.0% | 299.1 | 1.39 |
| 400 | Ret50 | 50 | 1.439 [1.365, 1.514] | 2.439 [2.365, 2.514] | 1.663 [1.616, 1.714] | 1.769 [1.711, 1.832] | 22.0% | 199.4 | 1.09 |
| 400 | Ret25 | 50 | 1.461 [1.382, 1.541] | 2.461 [2.382, 2.541] | 1.670 [1.622, 1.720] | 1.782 [1.720, 1.847] | 22.0% | 99.8 | 0.80 |
| 400 | Ret10 | 50 | 1.499 [1.410, 1.590] | 2.499 [2.410, 2.590] | 1.683 [1.637, 1.732] | 1.803 [1.738, 1.871] | 22.0% | 40.2 | 0.63 |
| 400 | Cut | 50 | 1.490 [1.405, 1.577] | 2.490 [2.405, 2.577] | 1.684 [1.633, 1.737] | 1.800 [1.732, 1.869] | 22.0% | 0.0 | 0.51 |
| 3000 | Full | 50 | 1.219 [1.156, 1.282] | 2.219 [2.156, 2.282] | 1.107 [1.089, 1.125] | 1.201 [1.169, 1.231] | 28.0% | 3082.0 | 9.57 |
| 3000 | Ret75 | 50 | 1.259 [1.193, 1.324] | 2.259 [2.193, 2.324] | 1.123 [1.103, 1.142] | 1.224 [1.189, 1.257] | 28.0% | 2311.5 | 7.31 |
| 3000 | Ret50 | 50 | 1.297 [1.228, 1.367] | 2.297 [2.228, 2.367] | 1.132 [1.113, 1.150] | 1.244 [1.209, 1.278] | 28.0% | 1541.0 | 5.05 |
| 3000 | Ret25 | 50 | 1.333 [1.262, 1.402] | 2.333 [2.262, 2.402] | 1.146 [1.126, 1.165] | 1.268 [1.232, 1.303] | 28.0% | 770.5 | 2.79 |
| 3000 | Ret10 | 50 | 1.379 [1.308, 1.452] | 2.379 [2.308, 2.452] | 1.162 [1.143, 1.181] | 1.297 [1.260, 1.334] | 28.0% | 308.6 | 1.44 |
| 3000 | Cut | 50 | 1.377 [1.305, 1.453] | 2.377 [2.305, 2.453] | 1.162 [1.142, 1.182] | 1.298 [1.260, 1.336] | 28.0% | 0.0 | 0.54 |
| 13000 | Full | 50 | 0.891 [0.838, 0.938] | 1.891 [1.838, 1.938] | 0.707 [0.697, 0.716] | 0.450 [0.438, 0.462] | 14.0% | 13362.2 | 39.69 |
| 13000 | Ret75 | 50 | 0.979 [0.927, 1.028] | 1.979 [1.927, 2.028] | 0.723 [0.714, 0.732] | 0.471 [0.459, 0.484] | 14.0% | 10021.7 | 29.90 |
| 13000 | Ret50 | 50 | 1.053 [1.001, 1.101] | 2.053 [2.001, 2.101] | 0.737 [0.728, 0.746] | 0.490 [0.477, 0.502] | 14.0% | 6681.1 | 20.11 |
| 13000 | Ret25 | 50 | 1.153 [1.100, 1.202] | 2.153 [2.100, 2.202] | 0.756 [0.746, 0.765] | 0.514 [0.500, 0.526] | 14.0% | 3340.6 | 10.33 |
| 13000 | Ret10 | 50 | 1.218 [1.162, 1.272] | 2.218 [2.162, 2.272] | 0.766 [0.756, 0.776] | 0.528 [0.513, 0.543] | 14.0% | 1336.4 | 4.45 |
| 13000 | Cut | 50 | 1.241 [1.183, 1.296] | 2.241 [2.183, 2.296] | 0.770 [0.760, 0.779] | 0.535 [0.520, 0.549] | 14.0% | 0.0 | 0.54 |
| 25000 | Full | 50 | 0.752 [0.703, 0.799] | 1.752 [1.703, 1.799] | 0.653 [0.644, 0.662] | 0.297 [0.289, 0.306] | 20.0% | 24678.6 | 72.84 |
| 25000 | Ret75 | 50 | 0.873 [0.824, 0.920] | 1.873 [1.824, 1.920] | 0.673 [0.664, 0.681] | 0.317 [0.308, 0.325] | 20.0% | 18508.9 | 54.76 |
| 25000 | Ret50 | 50 | 0.989 [0.940, 1.032] | 1.989 [1.940, 2.032] | 0.694 [0.686, 0.702] | 0.338 [0.329, 0.346] | 20.0% | 12339.3 | 36.68 |
| 25000 | Ret25 | 50 | 1.111 [1.069, 1.153] | 2.111 [2.069, 2.153] | 0.713 [0.706, 0.721] | 0.359 [0.351, 0.368] | 20.0% | 6169.6 | 18.61 |
| 25000 | Ret10 | 50 | 1.215 [1.162, 1.274] | 2.215 [2.162, 2.274] | 0.727 [0.719, 0.736] | 0.375 [0.366, 0.386] | 20.0% | 2468.5 | 7.77 |
| 25000 | Cut | 50 | 1.245 [1.184, 1.304] | 2.245 [2.184, 2.304] | 0.731 [0.722, 0.740] | 0.380 [0.370, 0.390] | 20.0% | 0.0 | 0.53 |

### Paired contrasts trong cùng phiên

| Budget | Contrast | N | Δ τ proposal | Δ τ effective | Δ ESR × | Δ DSR × |
| --- | --- | --- | --- | --- | --- | --- |
| 400 | Cut − Full | 50 | 0.107 [0.057, 0.163] | 0.107 [0.057, 0.163] | 0.045 [0.019, 0.073] | 0.065 [0.029, 0.103] |
| 400 | Ret10 − Full | 50 | 0.116 [0.062, 0.175] | 0.116 [0.062, 0.175] | 0.044 [0.022, 0.066] | 0.068 [0.035, 0.104] |
| 400 | Ret10 − Cut | 50 | 0.009 [-0.016, 0.036] | 0.009 [-0.016, 0.036] | -0.001 [-0.017, 0.013] | 0.003 [-0.015, 0.022] |
| 3000 | Cut − Full | 50 | 0.158 [0.117, 0.199] | 0.158 [0.117, 0.199] | 0.055 [0.044, 0.066] | 0.097 [0.076, 0.119] |
| 3000 | Ret10 − Full | 50 | 0.160 [0.118, 0.202] | 0.160 [0.118, 0.202] | 0.055 [0.044, 0.066] | 0.096 [0.075, 0.118] |
| 3000 | Ret10 − Cut | 50 | 0.001 [-0.024, 0.027] | 0.001 [-0.024, 0.027] | -0.000 [-0.007, 0.007] | -0.001 [-0.014, 0.013] |
| 13000 | Cut − Full | 50 | 0.350 [0.295, 0.407] | 0.350 [0.295, 0.407] | 0.063 [0.054, 0.073] | 0.084 [0.072, 0.097] |
| 13000 | Ret10 − Full | 50 | 0.326 [0.276, 0.377] | 0.326 [0.276, 0.377] | 0.060 [0.051, 0.069] | 0.078 [0.066, 0.090] |
| 13000 | Ret10 − Cut | 50 | -0.024 [-0.050, 0.001] | -0.024 [-0.050, 0.001] | -0.004 [-0.008, 0.001] | -0.006 [-0.012, -0.001] |
| 25000 | Cut − Full | 50 | 0.493 [0.417, 0.573] | 0.493 [0.417, 0.573] | 0.078 [0.068, 0.088] | 0.083 [0.072, 0.094] |
| 25000 | Ret10 − Full | 50 | 0.462 [0.394, 0.532] | 0.462 [0.394, 0.532] | 0.074 [0.064, 0.083] | 0.078 [0.067, 0.088] |
| 25000 | Ret10 − Cut | 50 | -0.030 [-0.067, 0.007] | -0.030 [-0.067, 0.007] | -0.004 [-0.008, 0.001] | -0.005 [-0.011, 0.001] |

![F1 · Visual cut and position](figures/F1_visual_cut.png)

[PDF](figures/F1_visual_cut.pdf)

![F2 · Retention sweep](figures/F2_retention.png)

[PDF](figures/F2_retention.pdf)

## 4. Nhóm 1A-FA · Tốc độ triển khai

**Câu hỏi.** Tại 13K và 25K, arm nào tăng tốc trên backend triển khai? Các lượt DFlash hiện có trong bảng dùng FA trên RTX 3090. Latency theo thành phần được báo bằng giây.

| Budget | Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | AR s | Spec s | Prefill s | Select s | Draft s | Verify s | KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 13000 | Full | 50 | 0.907 [0.852, 0.962] | 1.907 [1.852, 1.962] | 0.996 [0.986, 1.006] | 1.000 [0.972, 1.026] | 26.0% | 5.801 | 5.833 | 3.883 | 0.000 | 0.214 | 1.716 | 39.69 |
| 13000 | Ret10 | 50 | 1.231 [1.176, 1.283] | 2.231 [2.176, 2.283] | 1.050 [1.042, 1.057] | 1.177 [1.149, 1.202] | 14.0% | 5.801 | 5.532 | 3.877 | 0.004 | 0.149 | 1.485 | 4.45 |
| 13000 | Cut | 50 | 1.247 [1.184, 1.307] | 2.247 [2.184, 2.307] | 1.051 [1.042, 1.060] | 1.186 [1.155, 1.217] | 22.0% | 5.801 | 5.526 | 3.883 | 0.000 | 0.145 | 1.481 | 0.54 |
| 25000 | Full | 50 | 0.773 [0.713, 0.831] | 1.773 [1.713, 1.831] | 0.964 [0.955, 0.972] | 0.867 [0.838, 0.895] | 20.0% | 10.043 | 10.429 | 7.865 | 0.000 | 0.274 | 2.269 | 72.84 |
| 25000 | Ret10 | 50 | 1.247 [1.186, 1.310] | 2.247 [2.186, 2.310] | 1.020 [1.015, 1.026] | 1.120 [1.092, 1.150] | 20.0% | 10.043 | 9.847 | 7.864 | 0.004 | 0.152 | 1.810 | 7.77 |
| 25000 | Cut | 50 | 1.262 [1.206, 1.324] | 2.262 [2.206, 2.324] | 1.024 [1.019, 1.029] | 1.138 [1.111, 1.167] | 18.0% | 10.043 | 9.810 | 7.864 | 0.000 | 0.143 | 1.786 | 0.54 |

Cận dưới ESR vượt 1× ở 4/6 ô đã đo (13K Ret10, 13K Cut, 25K Ret10, 25K Cut). Đường 1× đánh dấu mức hòa vốn.

| Lượt FA | Peak allocated GiB của lượt |
| --- | --- |
| vdc50_13000_fa | 11.36 |
| vdc50_25000_fa | 13.99 |

Peak allocated lấy từ summary cấp lượt. Với campaign có nhiều checkpoint, giá trị áp dụng cho cả lượt.

![F4 · ESR, DSR, latency components and KV](figures/F4_timing.png)

[PDF](figures/F4_timing.pdf)

## 5. Nhóm 1B · VisualCut và attention

**Câu hỏi.** Giá trị feature visual và số vị trí visual ảnh hưởng riêng thế nào? Zero giữ vị trí và triệt giá trị. Cut bỏ các vị trí visual ở drafter. Các số Sparrow dưới đây lấy từ capture eager. ESR/DSR để dành cho timing sạch đủ điều kiện ghép.

| Budget | Arm | N capture | τ proposal | τ effective | ESR × | DSR × | Visual mass | Visual density | Generated mass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Full |  | 1.413 [1.346, 1.488] | 2.413 [2.346, 2.488] |  |  | 0.149 [0.141, 0.158] | 0.00037 [0.00035, 0.00040] | 0.429 [0.412, 0.442] |
| 400 | Zero |  | 1.525 [1.427, 1.624] | 2.525 [2.427, 2.624] |  |  | 0.034 [0.033, 0.036] | 0.00009 [0.00008, 0.00009] | 0.482 [0.464, 0.496] |
| 400 | Cut |  | 1.520 [1.419, 1.619] | 2.520 [2.419, 2.619] |  |  | 0.000 [0.000, 0.000] |  | 0.497 [0.479, 0.512] |
| 400 | Ret75 |  |  |  |  |  |  |  |  |
| 400 | Ret50 |  |  |  |  |  |  |  |  |
| 400 | Ret25 |  |  |  |  |  |  |  |  |
| 3000 | Full |  | 1.179 [1.124, 1.234] | 2.179 [2.124, 2.234] |  |  | 0.302 [0.291, 0.313] | 0.00010 [0.00009, 0.00010] | 0.367 [0.360, 0.375] |
| 3000 | Zero |  | 1.286 [1.220, 1.353] | 2.286 [2.220, 2.353] |  |  | 0.144 [0.142, 0.147] | 0.00005 [0.00005, 0.00005] | 0.463 [0.459, 0.467] |
| 3000 | Cut |  | 1.339 [1.273, 1.412] | 2.339 [2.273, 2.412] |  |  | 0.000 [0.000, 0.000] |  | 0.524 [0.520, 0.529] |
| 3000 | Ret75 |  |  |  |  |  |  |  |  |
| 3000 | Ret50 |  |  |  |  |  |  |  |  |
| 3000 | Ret25 |  |  |  |  |  |  |  |  |
| 13000 | Full |  | 0.891 [0.843, 0.936] | 1.891 [1.843, 1.936] |  |  | 0.455 [0.442, 0.468] | 0.00003 [0.00003, 0.00004] | 0.282 [0.270, 0.292] |
| 13000 | Zero |  | 1.092 [1.041, 1.150] | 2.092 [2.041, 2.150] |  |  | 0.291 [0.286, 0.296] | 0.00002 [0.00002, 0.00002] | 0.414 [0.409, 0.419] |
| 13000 | Cut |  | 1.187 [1.132, 1.240] | 2.187 [2.132, 2.240] |  |  | 0.000 [0.000, 0.000] |  | 0.534 [0.528, 0.539] |
| 13000 | Ret75 |  |  |  |  |  |  |  |  |
| 13000 | Ret50 |  |  |  |  |  |  |  |  |
| 13000 | Ret25 |  |  |  |  |  |  |  |  |
| 25000 | Full |  | 0.788 [0.733, 0.839] | 1.788 [1.733, 1.839] |  |  | 0.537 [0.523, 0.552] | 0.00002 [0.00002, 0.00002] | 0.235 [0.225, 0.244] |
| 25000 | Zero |  | 1.092 [1.031, 1.152] | 2.092 [2.031, 2.152] |  |  | 0.368 [0.363, 0.373] | 0.00001 [0.00001, 0.00002] | 0.385 [0.380, 0.391] |
| 25000 | Cut |  | 1.244 [1.183, 1.308] | 2.244 [2.183, 2.308] |  |  | 0.000 [0.000, 0.000] |  | 0.536 [0.530, 0.541] |
| 25000 | Ret75 |  |  |  |  |  |  |  |  |
| 25000 | Ret50 |  |  |  |  |  |  |  |  |
| 25000 | Ret25 |  |  |  |  |  |  |  |  |

| Budget | Zero − Full · Δτ effective | Cut − Full · Δτ effective | Zero − Cut · Δτ effective |
| --- | --- | --- | --- |
| 400 | 0.112 [0.059, 0.173] | 0.107 [0.054, 0.162] | 0.005 [-0.014, 0.024] |
| 3000 | 0.107 [0.070, 0.146] | 0.160 [0.122, 0.202] | -0.054 [-0.085, -0.022] |
| 13000 | 0.202 [0.160, 0.244] | 0.296 [0.252, 0.338] | -0.094 [-0.129, -0.059] |
| 25000 | 0.304 [0.228, 0.380] | 0.456 [0.388, 0.526] | -0.152 [-0.187, -0.116] |

Ba arm giữ một phần trong capture gốc dùng prefix. Các hàng đó giữ trong bảng nguồn với selector ghi rõ. Hình F3 dùng dữ liệu phiên capture. [Mass theo layer](tables/attention_mass_by_layer.csv) · [Capture summary](tables/attention_capture_summary.csv) · [Audit ghép trajectory](tables/attention_audit.csv)

| Budget | Arm | Layer 0 visual mass | Layer 1 | Layer 2 |
| --- | --- | --- | --- | --- |
| 400 | Full | 0.099 | 0.199 | 0.145 |
| 400 | Cut | 0.000 | 0.000 | 0.000 |
| 3000 | Full | 0.206 | 0.396 | 0.309 |
| 3000 | Cut | 0.000 | 0.000 | 0.000 |
| 13000 | Full | 0.361 | 0.546 | 0.466 |
| 13000 | Cut | 0.000 | 0.000 | 0.000 |
| 25000 | Full | 0.431 | 0.616 | 0.573 |
| 25000 | Cut | 0.000 | 0.000 | 0.000 |

![F3 · Attention by draft layer](figures/F3_attention.png)

[PDF](figures/F3_attention.pdf)

## 6. Nhóm 2 · Fixed-trajectory replay

**Câu hỏi.** Full và Cut thay đổi proposal thế nào trên cùng greedy trajectory và lịch anchor? Bảng timing cung cấp bối cảnh sinh tự do tại cùng budget. Replay và timing giữ hai quỹ đạo nguồn.

| Budget | Arm | N tự do | τ proposal | τ effective | ESR × | DSR × | Parity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Full | 50 | 1.383 [1.318, 1.452] | 2.383 [2.318, 2.452] | 1.639 [1.593, 1.690] | 1.735 [1.680, 1.797] | 22.0% |
| 400 | Cut | 50 | 1.490 [1.405, 1.577] | 2.490 [2.405, 2.577] | 1.684 [1.633, 1.737] | 1.800 [1.732, 1.869] | 22.0% |
| 3000 | Full | 50 | 1.219 [1.156, 1.282] | 2.219 [2.156, 2.282] | 1.107 [1.089, 1.125] | 1.201 [1.169, 1.231] | 28.0% |
| 3000 | Cut | 50 | 1.377 [1.305, 1.453] | 2.377 [2.305, 2.453] | 1.162 [1.142, 1.182] | 1.298 [1.260, 1.336] | 28.0% |
| 13000 | Full | 50 | 0.891 [0.838, 0.938] | 1.891 [1.838, 1.938] | 0.707 [0.697, 0.716] | 0.450 [0.438, 0.462] | 14.0% |
| 13000 | Cut | 50 | 1.241 [1.183, 1.296] | 2.241 [2.183, 2.296] | 0.770 [0.760, 0.779] | 0.535 [0.520, 0.549] | 14.0% |
| 25000 | Full | 50 | 0.752 [0.703, 0.799] | 1.752 [1.703, 1.799] | 0.653 [0.644, 0.662] | 0.297 [0.289, 0.306] | 20.0% |
| 25000 | Cut | 50 | 1.245 [1.184, 1.304] | 2.245 [2.184, 2.304] | 0.731 [0.722, 0.740] | 0.380 [0.370, 0.390] | 20.0% |

| Budget | N cặp gốc | JSD bit | Top-1 changed | Hit@1 Full | Hit@1 Cut | Δ Hit@1 | Δ Hit@1 slot 1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | 50 | 0.05561 [0.04597, 0.06700] | 0.26690 [0.24846, 0.28644] | 0.20549 | 0.21002 | 0.00453 [0.00170, 0.00741] | 0.017 [0.007, 0.027] |
| 3000 | 50 | 0.11259 [0.10452, 0.12051] | 0.42130 [0.40292, 0.43930] | 0.18293 | 0.19744 | 0.01450 [0.00998, 0.01913] | 0.030 [0.018, 0.041] |
| 13000 | 50 | 0.23856 [0.21954, 0.25746] | 0.58597 [0.56469, 0.60759] | 0.15030 | 0.18773 | 0.03743 [0.03205, 0.04338] | 0.081 [0.061, 0.102] |
| 25000 | 50 | 0.36026 [0.33331, 0.38852] | 0.69547 [0.67226, 0.71965] | 0.12705 | 0.18611 | 0.05905 [0.05180, 0.06675] | 0.131 [0.106, 0.156] |

Prefix survival, hazard và Hit@1 nằm trong [bảng replay theo slot](tables/replay_slots.csv). Risk set replay trong bảng này để trống vì bundle nguồn chỉ có aggregate ở từng slot.

![F5 · Fixed-trajectory replay](figures/F5_replay.png)

[PDF](figures/F5_replay.pdf)

## 7. Nhóm 3 · Chất lượng và held-out

**Câu hỏi.** Full, Ret10 và Cut thay đổi điểm tác vụ, parity và tốc độ so với AR thế nào? Các ca quá ngắn có thể có timing và điểm chất lượng. N có τ đếm các ca có vòng verify hợp lệ.

### VideoChair

| Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR | Tokens spec | Lệch đầu tiên, TB | N có τ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | 100 | 1.276 [1.220, 1.335] | 2.276 [2.220, 2.335] | 1.281 [1.253, 1.309] | 1.425 [1.381, 1.471] | 22.0% | 116.3 | 117.4 | 41.1 | 100 |
| Ret10 | 100 | 1.477 [1.410, 1.549] | 2.477 [2.410, 2.549] | 1.356 [1.324, 1.387] | 1.552 [1.498, 1.610] | 22.0% | 116.3 | 117.4 | 41.1 | 100 |
| Cut | 100 | 1.459 [1.392, 1.529] | 2.459 [2.392, 2.529] | 1.353 [1.320, 1.385] | 1.539 [1.488, 1.595] | 22.0% | 116.3 | 117.4 | 41.1 | 100 |

| Arm | Metric | N | Target AR | Spec | Spec − AR |
| --- | --- | --- | --- | --- | --- |
| Full | rouge_l_max | 100 | 0.145 [0.135, 0.154] | 0.142 [0.134, 0.151] | -0.002 [-0.007, 0.001] |
| Full | gt_object_recall | 100 | 0.160 [0.148, 0.173] | 0.162 [0.150, 0.175] | 0.001 [-0.003, 0.007] |
| Full | novel_content_word_ratio | 100 | 0.830 [0.810, 0.848] | 0.834 [0.816, 0.851] | 0.004 [-0.003, 0.012] |
| Ret10 | rouge_l_max | 100 | 0.145 [0.135, 0.154] | 0.142 [0.134, 0.151] | -0.002 [-0.007, 0.001] |
| Ret10 | gt_object_recall | 100 | 0.160 [0.148, 0.173] | 0.162 [0.150, 0.175] | 0.001 [-0.003, 0.007] |
| Ret10 | novel_content_word_ratio | 100 | 0.830 [0.810, 0.848] | 0.834 [0.816, 0.851] | 0.004 [-0.003, 0.012] |
| Cut | rouge_l_max | 100 | 0.145 [0.135, 0.154] | 0.142 [0.134, 0.151] | -0.002 [-0.007, 0.001] |
| Cut | gt_object_recall | 100 | 0.160 [0.148, 0.173] | 0.162 [0.150, 0.175] | 0.001 [-0.003, 0.007] |
| Cut | novel_content_word_ratio | 100 | 0.830 [0.810, 0.848] | 0.834 [0.816, 0.851] | 0.004 [-0.003, 0.012] |

### VidHalluc

| Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR | Tokens spec | Lệch đầu tiên, TB | N có τ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | 100 | 0.867 [0.758, 0.974] | 1.867 [1.758, 1.974] | 0.996 [0.985, 1.007] | 1.014 [0.959, 1.073] | 94.0% | 14.5 | 14.2 | 19.8 | 97 |
| Ret10 | 100 | 1.095 [0.997, 1.197] | 2.095 [1.997, 2.197] | 1.021 [1.009, 1.035] | 1.169 [1.097, 1.247] | 94.0% | 14.5 | 14.2 | 19.8 | 96 |
| Cut | 100 | 1.114 [1.009, 1.225] | 2.114 [2.009, 2.225] | 1.019 [1.007, 1.033] | 1.164 [1.093, 1.241] | 94.0% | 14.5 | 14.2 | 19.8 | 96 |

| Arm | Metric | N | Target AR | Spec | Spec − AR |
| --- | --- | --- | --- | --- | --- |
| Full | accuracy | 100 | 0.800 [0.720, 0.880] | 0.800 [0.720, 0.880] | 0.000 [0.000, 0.000] |
| Ret10 | accuracy | 100 | 0.800 [0.720, 0.880] | 0.800 [0.720, 0.880] | 0.000 [0.000, 0.000] |
| Cut | accuracy | 100 | 0.800 [0.720, 0.880] | 0.800 [0.720, 0.880] | 0.000 [0.000, 0.000] |

### MVBench

| Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR | Tokens spec | Lệch đầu tiên, TB | N có τ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | 500 | 0.712 [0.640, 0.795] | 1.712 [1.640, 1.795] | 0.996 [0.990, 1.002] | 0.842 [0.807, 0.880] | 100.0% | 4.1 | 4.1 |  | 218 |
| Ret10 | 500 | 0.726 [0.654, 0.799] | 1.726 [1.654, 1.799] | 1.008 [1.002, 1.013] | 0.929 [0.889, 0.973] | 100.0% | 4.1 | 4.1 |  | 218 |
| Cut | 500 | 0.815 [0.737, 0.889] | 1.815 [1.737, 1.889] | 1.009 [1.003, 1.014] | 0.939 [0.899, 0.984] | 100.0% | 4.1 | 4.1 |  | 218 |

| Arm | Metric | N | Target AR | Spec | Spec − AR |
| --- | --- | --- | --- | --- | --- |
| Full | accuracy | 500 | 0.642 [0.600, 0.685] | 0.642 [0.600, 0.685] | 0.000 [0.000, 0.000] |
| Ret10 | accuracy | 500 | 0.642 [0.600, 0.685] | 0.642 [0.600, 0.685] | 0.000 [0.000, 0.000] |
| Cut | accuracy | 500 | 0.642 [0.600, 0.685] | 0.642 [0.600, 0.685] | 0.000 [0.000, 0.000] |

[Kết quả scorer theo phiên](tables/heldout_quality_summary.csv) · [Điểm từng mẫu, lọc theo checkpoint](../../../results/checkpoint_diagnostics_reuse_20261205/heldout_quality_by_sample.csv)

![F6 · Paired held-out quality](figures/F6_heldout.png)

[PDF](figures/F6_heldout.pdf)

## 8. Insight bổ sung · Slot, draft iteration và text-state

### S1 · First rejection theo slot

Bảng minh họa slot 1 dùng Full và Cut, với risk set đếm số vòng đã tới slot. Bảng CSV giữ đủ các slot có trace.

| Budget | Arm | Video trong risk set | Block trong risk set | First reject | Hazard | Survival |
| --- | --- | --- | --- | --- | --- | --- |
| 400 | Full | 50 | 2260 | 762 | 0.337 | 0.663 |
| 400 | Cut | 50 | 2190 | 690 | 0.315 | 0.685 |
| 3000 | Full | 50 | 2593 | 947 | 0.365 | 0.635 |
| 3000 | Cut | 50 | 2425 | 795 | 0.328 | 0.672 |
| 13000 | Full | 50 | 3032 | 1314 | 0.433 | 0.567 |
| 13000 | Cut | 50 | 2564 | 895 | 0.349 | 0.651 |
| 25000 | Full | 50 | 3247 | 1596 | 0.492 | 0.508 |
| 25000 | Cut | 50 | 2545 | 898 | 0.353 | 0.647 |

![S1 · First-rejection hazard](figures/S1_slots.png)

[PDF](figures/S1_slots.pdf)

### S2 · Tiến trình sinh và attention theo tầng

| Budget dài | Arm | N ghép | τ effective dài / 400 |
| --- | --- | --- | --- |
| 13000 | Full | 50 | 0.801 [0.771, 0.830] |
| 13000 | Ret75 | 50 | 0.827 [0.797, 0.858] |
| 13000 | Ret50 | 50 | 0.850 [0.820, 0.883] |
| 13000 | Ret25 | 50 | 0.885 [0.853, 0.917] |
| 13000 | Ret10 | 50 | 0.900 [0.865, 0.936] |
| 13000 | Cut | 50 | 0.912 [0.877, 0.949] |
| 25000 | Full | 50 | 0.742 [0.715, 0.769] |
| 25000 | Ret75 | 50 | 0.783 [0.753, 0.811] |
| 25000 | Ret50 | 50 | 0.824 [0.794, 0.853] |
| 25000 | Ret25 | 50 | 0.868 [0.838, 0.898] |
| 25000 | Ret10 | 50 | 0.899 [0.863, 0.933] |
| 25000 | Cut | 50 | 0.915 [0.876, 0.955] |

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

Ở 25K trên SDPA, Cut − Full có Δτ effective **0.493 [0.417, 0.573]**, ΔESR **0.078 [0.068, 0.088]** và ΔDSR **0.083 [0.072, 0.094]** trên 50 video ghép.

Ở 25K, capture cho Zero − Cut bằng **-0.152 [-0.187, -0.116]** τ effective. Diễn giải trong đúng phiên capture. JSD và Hit@1 ở mục 6 mô tả phân phối trên quỹ đạo cố định.

Trong các ô FA đã đo, ESR trung bình cao nhất ở 13K Cut, **1.051 [1.042, 1.060]×**, với DSR **1.186 [1.155, 1.217]×**.

| Kết luận cần bổ sung | Kết quả |
| --- | --- |
| Policy được chọn theo tiêu chí tốc độ/chất lượng |  |
| Bottleneck đã xác nhận |  |
| Kiểm định cơ chế bổ sung |  |

## 10. Giới hạn và kết luận

Kết luận giới hạn ở checkpoint, cohort, backend và GPU từng phiên. ESR/DSR của mỗi ô dùng AR cùng phiên. Exact parity là khớp toàn chuỗi greedy. Kết quả điểm tác vụ dùng thước đo riêng. Trạng thái INCOMPLETE theo coverage ở mục 1.

Zero thiếu timing sạch. Attention ở các arm partial giữ provenance prefix. Capture và replay cần đối chiếu quỹ đạo trước khi ghép theo từng ca với free-run.

## 11. Phụ lục tái lập

| Hình theo template | File | Phạm vi |
| --- | --- | --- |
| F1 · Visual cut | [PDF](figures/F1_visual_cut.pdf) · [PNG](figures/F1_visual_cut.png) | Dữ liệu hiện có |
| F2 · Retention | [PDF](figures/F2_retention.pdf) · [PNG](figures/F2_retention.png) | Dữ liệu hiện có |
| F3 · Attention | [PDF](figures/F3_attention.pdf) · [PNG](figures/F3_attention.png) | Dữ liệu hiện có |
| F4 · Runtime | [PDF](figures/F4_timing.pdf) · [PNG](figures/F4_timing.png) | Dữ liệu hiện có |
| F5 · Replay | [PDF](figures/F5_replay.pdf) · [PNG](figures/F5_replay.png) | Dữ liệu hiện có |
| F6 · Held-out | [PDF](figures/F6_heldout.pdf) · [PNG](figures/F6_heldout.png) | Dữ liệu hiện có |
| S1 · Slot | [PDF](figures/S1_slots.pdf) · [PNG](figures/S1_slots.png) | Dữ liệu hiện có |
| S2 · Iteration | [PDF](figures/S2_iterations.pdf) · [PNG](figures/S2_iterations.png) | Dữ liệu hiện có |
| S3 · Text-state |  |  |

- [Provenance và hash cấu hình](provenance.json)
- [Coverage](tables/coverage.csv) · [Manifest ca còn thiếu](../../../results/checkpoint_diagnostics_report_pack_20261205/DFlash_Sparrow_Smatched_pending.jsonl)
- [Bảng bốn metric](tables/metrics_summary.csv) · [Paired contrasts](tables/paired_contrasts.csv)
- [Template](../../TEMPLATE_CHAN_DOAN_CHECKPOINT.md) · [Script dựng báo cáo và hình](../../../results/checkpoint_diagnostics_report_pack_20261205/build_reports.py)

- [Timing từng mẫu của checkpoint](../../../results/checkpoint_diagnostics_report_pack_20261205/DFlash_Sparrow_Smatched_timing_by_sample.jsonl)

| Lượt | Config nguồn | Raw JSONL |
| --- | --- | --- |
| mvbench | [run_config](../../../results/sparrow_smatched_3b_eval_20261204/mvbench/run_config.json) | [samples](../../../results/sparrow_smatched_3b_eval_20261204/mvbench/samples.jsonl) |
| vdc50_13000_fa | [run_config](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_fa/run_config.json) | [samples](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_fa/samples.jsonl) |
| vdc50_13000_sdpa | [run_config](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_sdpa/run_config.json) | [samples](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) |
| vdc50_25000_fa | [run_config](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_fa/run_config.json) | [samples](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_fa/samples.jsonl) |
| vdc50_25000_sdpa | [run_config](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_sdpa/run_config.json) | [samples](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) |
| vdc50_3000_sdpa | [run_config](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_3000_sdpa/run_config.json) | [samples](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) |
| vdc50_400_sdpa | [run_config](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_400_sdpa/run_config.json) | [samples](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) |
| videochair | [run_config](../../../results/sparrow_smatched_3b_eval_20261204/videochair/run_config.json) | [samples](../../../results/sparrow_smatched_3b_eval_20261204/videochair/samples.jsonl) |
| vidhalluc | [run_config](../../../results/sparrow_smatched_3b_eval_20261204/vidhalluc/run_config.json) | [samples](../../../results/sparrow_smatched_3b_eval_20261204/vidhalluc/samples.jsonl) |

Log campaign gốc · [analyze_final.log](../../../results/sparrow_smatched_3b_eval_20261204/logs/analyze_final.log) · [gpu0.log](../../../results/sparrow_smatched_3b_eval_20261204/logs/gpu0.log) · [gpu1.log](../../../results/sparrow_smatched_3b_eval_20261204/logs/gpu1.log)

### Dựng lại từ repo root

```bash
MPLCONFIGDIR=/tmp/vdflash-report-pack python results/checkpoint_diagnostics_report_pack_20261205/build_reports.py
```

