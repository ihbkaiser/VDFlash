# Báo cáo chẩn đoán DFlash Sparrow-E2

**Trạng thái INCOMPLETE.** Bản tổng hợp ngày 05/12/2026. Ô kết quả trống dành cho phép đo còn thiếu. Bảng lịch sử giữ nguyên phiên nguồn và cỡ mẫu. CI trong các bảng chuẩn là 95%.

## 1. Checkpoint và scorecard

**Phiên bản** Phase 2, step 6372. **Cấu hình** DFlash depth 3 · text layers [26, 28, 30, 32, 34] · visual layers [13, 15, 17, 19, 21] · block 16. **Target** Qwen2.5-VL-3B-Instruct. [Báo cáo gốc](../../Baocao_Sparrow_E2_3B_20261204/bao_cao_sparrow_e2_3b_20261204.md) · [Danh mục checkpoint](../../../HF_checkpoint.md)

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
| C4 · Tăng tốc thực tế | OBSERVED | Cận dưới ESR vượt 1× ở 5/6 ô đã đo (13K Full, 13K Ret10, 13K Cut, 25K Ret10, 25K Cut). |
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
| 400 | Full | 50 | 1.495 [1.401, 1.593] | 2.495 [2.401, 2.593] | 1.645 [1.595, 1.698] | 1.756 [1.689, 1.829] | 22.0% | 398.7 | 1.68 |
| 400 | Ret75 | 50 | 1.501 [1.407, 1.599] | 2.501 [2.407, 2.599] | 1.647 [1.601, 1.695] | 1.777 [1.705, 1.856] | 22.0% | 299.1 | 1.39 |
| 400 | Ret50 | 50 | 1.495 [1.399, 1.594] | 2.495 [2.399, 2.594] | 1.649 [1.597, 1.705] | 1.770 [1.696, 1.853] | 22.0% | 199.4 | 1.10 |
| 400 | Ret25 | 50 | 1.495 [1.400, 1.595] | 2.495 [2.400, 2.595] | 1.653 [1.600, 1.708] | 1.772 [1.699, 1.852] | 22.0% | 99.8 | 0.80 |
| 400 | Ret10 | 50 | 1.498 [1.402, 1.599] | 2.498 [2.402, 2.599] | 1.637 [1.585, 1.689] | 1.759 [1.692, 1.834] | 22.0% | 40.2 | 0.63 |
| 400 | Cut | 50 | 1.491 [1.400, 1.588] | 2.491 [2.400, 2.588] | 1.647 [1.597, 1.700] | 1.770 [1.700, 1.848] | 22.0% | 0.0 | 0.51 |
| 3000 | Full | 50 | 1.392 [1.316, 1.465] | 2.392 [2.316, 2.465] | 1.117 [1.098, 1.135] | 1.221 [1.185, 1.255] | 28.0% | 3082.0 | 9.57 |
| 3000 | Ret75 | 50 | 1.398 [1.323, 1.471] | 2.398 [2.323, 2.471] | 1.119 [1.099, 1.137] | 1.227 [1.192, 1.263] | 28.0% | 2311.5 | 7.31 |
| 3000 | Ret50 | 50 | 1.400 [1.328, 1.474] | 2.400 [2.328, 2.474] | 1.122 [1.102, 1.140] | 1.234 [1.198, 1.270] | 28.0% | 1541.0 | 5.05 |
| 3000 | Ret25 | 50 | 1.400 [1.326, 1.472] | 2.400 [2.326, 2.472] | 1.122 [1.104, 1.141] | 1.233 [1.197, 1.268] | 28.0% | 770.5 | 2.79 |
| 3000 | Ret10 | 50 | 1.409 [1.334, 1.485] | 2.409 [2.334, 2.485] | 1.126 [1.106, 1.146] | 1.238 [1.201, 1.275] | 28.0% | 308.6 | 1.44 |
| 3000 | Cut | 50 | 1.417 [1.342, 1.494] | 2.417 [2.342, 2.494] | 1.125 [1.106, 1.145] | 1.243 [1.205, 1.282] | 28.0% | 0.0 | 0.54 |
| 13000 | Full | 50 | 1.178 [1.117, 1.236] | 2.178 [2.117, 2.236] | 0.746 [0.736, 0.755] | 0.504 [0.490, 0.517] | 14.0% | 13362.2 | 39.69 |
| 13000 | Ret75 | 50 | 1.209 [1.146, 1.271] | 2.209 [2.146, 2.271] | 0.752 [0.741, 0.762] | 0.513 [0.498, 0.527] | 14.0% | 10021.7 | 29.90 |
| 13000 | Ret50 | 50 | 1.248 [1.181, 1.309] | 2.248 [2.181, 2.309] | 0.758 [0.748, 0.768] | 0.522 [0.507, 0.535] | 14.0% | 6681.1 | 20.11 |
| 13000 | Ret25 | 50 | 1.264 [1.204, 1.317] | 2.264 [2.204, 2.317] | 0.763 [0.753, 0.771] | 0.528 [0.514, 0.540] | 14.0% | 3340.6 | 10.33 |
| 13000 | Ret10 | 50 | 1.251 [1.193, 1.306] | 2.251 [2.193, 2.306] | 0.763 [0.754, 0.772] | 0.527 [0.514, 0.540] | 14.0% | 1336.4 | 4.45 |
| 13000 | Cut | 50 | 1.249 [1.190, 1.304] | 2.249 [2.190, 2.304] | 0.762 [0.752, 0.771] | 0.527 [0.512, 0.540] | 14.0% | 0.0 | 0.54 |
| 25000 | Full | 50 | 1.091 [1.041, 1.144] | 2.091 [2.041, 2.144] | 0.695 [0.686, 0.703] | 0.338 [0.330, 0.347] | 20.0% | 24678.6 | 72.84 |
| 25000 | Ret75 | 50 | 1.134 [1.083, 1.184] | 2.134 [2.083, 2.184] | 0.702 [0.694, 0.710] | 0.347 [0.338, 0.356] | 20.0% | 18508.9 | 54.76 |
| 25000 | Ret50 | 50 | 1.175 [1.125, 1.223] | 2.175 [2.125, 2.223] | 0.709 [0.701, 0.718] | 0.355 [0.346, 0.364] | 20.0% | 12339.3 | 36.69 |
| 25000 | Ret25 | 50 | 1.223 [1.171, 1.274] | 2.223 [2.171, 2.274] | 0.717 [0.709, 0.725] | 0.363 [0.354, 0.372] | 20.0% | 6169.6 | 18.61 |
| 25000 | Ret10 | 50 | 1.253 [1.191, 1.314] | 2.253 [2.191, 2.314] | 0.721 [0.713, 0.730] | 0.369 [0.359, 0.379] | 20.0% | 2468.5 | 7.77 |
| 25000 | Cut | 50 | 1.245 [1.186, 1.301] | 2.245 [2.186, 2.301] | 0.722 [0.713, 0.730] | 0.369 [0.359, 0.379] | 20.0% | 0.0 | 0.53 |

### Paired contrasts trong cùng phiên

| Budget | Contrast | N | Δ τ proposal | Δ τ effective | Δ ESR × | Δ DSR × |
| --- | --- | --- | --- | --- | --- | --- |
| 400 | Cut − Full | 50 | -0.004 [-0.023, 0.015] | -0.004 [-0.023, 0.015] | 0.002 [-0.012, 0.017] | 0.014 [-0.004, 0.033] |
| 400 | Ret10 − Full | 50 | 0.003 [-0.013, 0.018] | 0.003 [-0.013, 0.018] | -0.008 [-0.031, 0.011] | 0.003 [-0.026, 0.024] |
| 400 | Ret10 − Cut | 50 | 0.007 [-0.008, 0.021] | 0.007 [-0.008, 0.021] | -0.010 [-0.030, 0.008] | -0.011 [-0.049, 0.012] |
| 3000 | Cut − Full | 50 | 0.025 [-0.004, 0.057] | 0.025 [-0.004, 0.057] | 0.008 [0.000, 0.017] | 0.022 [0.008, 0.039] |
| 3000 | Ret10 − Full | 50 | 0.016 [-0.008, 0.043] | 0.016 [-0.008, 0.043] | 0.009 [0.001, 0.017] | 0.017 [0.004, 0.031] |
| 3000 | Ret10 − Cut | 50 | -0.009 [-0.024, 0.006] | -0.009 [-0.024, 0.006] | 0.001 [-0.005, 0.006] | -0.005 [-0.015, 0.003] |
| 13000 | Cut − Full | 50 | 0.071 [0.041, 0.102] | 0.071 [0.041, 0.102] | 0.016 [0.011, 0.021] | 0.023 [0.016, 0.030] |
| 13000 | Ret10 − Full | 50 | 0.073 [0.046, 0.101] | 0.073 [0.046, 0.101] | 0.017 [0.013, 0.022] | 0.023 [0.017, 0.029] |
| 13000 | Ret10 − Cut | 50 | 0.002 [-0.020, 0.024] | 0.002 [-0.020, 0.024] | 0.001 [-0.002, 0.005] | 0.001 [-0.004, 0.006] |
| 25000 | Cut − Full | 50 | 0.153 [0.120, 0.189] | 0.153 [0.120, 0.189] | 0.027 [0.023, 0.032] | 0.030 [0.025, 0.035] |
| 25000 | Ret10 − Full | 50 | 0.161 [0.127, 0.198] | 0.161 [0.127, 0.198] | 0.027 [0.022, 0.031] | 0.030 [0.025, 0.036] |
| 25000 | Ret10 − Cut | 50 | 0.008 [-0.012, 0.028] | 0.008 [-0.012, 0.028] | -0.001 [-0.003, 0.002] | 0.000 [-0.003, 0.003] |

![F1 · Visual cut and position](figures/F1_visual_cut.png)

[PDF](figures/F1_visual_cut.pdf)

![F2 · Retention sweep](figures/F2_retention.png)

[PDF](figures/F2_retention.pdf)

## 4. Nhóm 1A-FA · Tốc độ triển khai

**Câu hỏi.** Tại 13K và 25K, arm nào tăng tốc trên backend triển khai? Các lượt DFlash hiện có trong bảng dùng FA trên RTX 3090. Latency theo thành phần được báo bằng giây.

| Budget | Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | AR s | Spec s | Prefill s | Select s | Draft s | Verify s | KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 13000 | Full | 50 | 1.143 [1.079, 1.207] | 2.143 [2.079, 2.207] | 1.027 [1.017, 1.036] | 1.099 [1.067, 1.128] | 20.0% | 5.884 | 5.736 | 3.932 | 0.000 | 0.196 | 1.589 | 39.69 |
| 13000 | Ret10 | 50 | 1.231 [1.174, 1.285] | 2.231 [2.174, 2.285] | 1.046 [1.037, 1.054] | 1.166 [1.137, 1.194] | 12.0% | 5.884 | 5.631 | 3.932 | 0.002 | 0.155 | 1.523 | 4.45 |
| 13000 | Cut | 50 | 1.252 [1.197, 1.307] | 2.252 [2.197, 2.307] | 1.048 [1.040, 1.056] | 1.177 [1.148, 1.205] | 10.0% | 5.884 | 5.619 | 3.939 | 0.000 | 0.150 | 1.511 | 0.54 |
| 25000 | Full | 50 | 1.089 [1.040, 1.139] | 2.089 [2.040, 2.139] | 0.998 [0.993, 1.003] | 1.012 [0.988, 1.036] | 22.0% | 10.238 | 10.264 | 8.053 | 0.000 | 0.232 | 1.959 | 72.84 |
| 25000 | Ret10 | 50 | 1.271 [1.206, 1.336] | 2.271 [2.206, 2.336] | 1.018 [1.013, 1.023] | 1.117 [1.088, 1.147] | 26.0% | 10.238 | 10.061 | 8.055 | 0.003 | 0.153 | 1.831 | 7.77 |
| 25000 | Cut | 50 | 1.285 [1.219, 1.349] | 2.285 [2.219, 2.349] | 1.019 [1.014, 1.025] | 1.129 [1.096, 1.162] | 20.0% | 10.238 | 10.047 | 8.062 | 0.000 | 0.147 | 1.821 | 0.54 |

Cận dưới ESR vượt 1× ở 5/6 ô đã đo (13K Full, 13K Ret10, 13K Cut, 25K Ret10, 25K Cut). Đường 1× đánh dấu mức hòa vốn.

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
| 400 | Full |  | 1.502 [1.401, 1.608] | 2.502 [2.401, 2.608] |  |  | 0.071 [0.069, 0.074] | 0.00018 [0.00017, 0.00018] | 0.477 [0.460, 0.492] |
| 400 | Zero |  | 1.508 [1.413, 1.610] | 2.508 [2.413, 2.610] |  |  | 0.026 [0.025, 0.027] | 0.00007 [0.00006, 0.00007] | 0.483 [0.465, 0.498] |
| 400 | Cut |  | 1.516 [1.417, 1.617] | 2.516 [2.417, 2.617] |  |  | 0.000 [0.000, 0.000] |  | 0.495 [0.477, 0.510] |
| 400 | Ret75 |  |  |  |  |  |  |  |  |
| 400 | Ret50 |  |  |  |  |  |  |  |  |
| 400 | Ret25 |  |  |  |  |  |  |  |  |
| 3000 | Full |  | 1.353 [1.280, 1.434] | 2.353 [2.280, 2.434] |  |  | 0.185 [0.181, 0.189] | 0.00006 [0.00006, 0.00006] | 0.471 [0.467, 0.476] |
| 3000 | Zero |  | 1.355 [1.288, 1.421] | 2.355 [2.288, 2.421] |  |  | 0.089 [0.087, 0.092] | 0.00003 [0.00003, 0.00003] | 0.485 [0.481, 0.489] |
| 3000 | Cut |  | 1.375 [1.303, 1.456] | 2.375 [2.303, 2.456] |  |  | 0.000 [0.000, 0.000] |  | 0.526 [0.522, 0.530] |
| 3000 | Ret75 |  |  |  |  |  |  |  |  |
| 3000 | Ret50 |  |  |  |  |  |  |  |  |
| 3000 | Ret25 |  |  |  |  |  |  |  |  |
| 13000 | Full |  | 1.102 [1.046, 1.157] | 2.102 [2.046, 2.157] |  |  | 0.313 [0.307, 0.319] | 0.00002 [0.00002, 0.00002] | 0.426 [0.421, 0.432] |
| 13000 | Zero |  | 1.153 [1.101, 1.206] | 2.153 [2.101, 2.206] |  |  | 0.182 [0.177, 0.186] | 0.00001 [0.00001, 0.00001] | 0.464 [0.459, 0.470] |
| 13000 | Cut |  | 1.196 [1.142, 1.250] | 2.196 [2.142, 2.250] |  |  | 0.000 [0.000, 0.000] |  | 0.539 [0.534, 0.545] |
| 13000 | Ret75 |  |  |  |  |  |  |  |  |
| 13000 | Ret50 |  |  |  |  |  |  |  |  |
| 13000 | Ret25 |  |  |  |  |  |  |  |  |
| 25000 | Full |  | 1.098 [1.041, 1.162] | 2.098 [2.041, 2.162] |  |  | 0.390 [0.382, 0.397] | 0.00002 [0.00002, 0.00002] | 0.391 [0.385, 0.398] |
| 25000 | Zero |  | 1.191 [1.135, 1.248] | 2.191 [2.135, 2.248] |  |  | 0.237 [0.231, 0.241] | 0.00001 [0.00001, 0.00001] | 0.449 [0.443, 0.455] |
| 25000 | Cut |  | 1.255 [1.198, 1.320] | 2.255 [2.198, 2.320] |  |  | 0.000 [0.000, 0.000] |  | 0.543 [0.537, 0.549] |
| 25000 | Ret75 |  |  |  |  |  |  |  |  |
| 25000 | Ret50 |  |  |  |  |  |  |  |  |
| 25000 | Ret25 |  |  |  |  |  |  |  |  |

| Budget | Zero − Full · Δτ effective | Cut − Full · Δτ effective | Zero − Cut · Δτ effective |
| --- | --- | --- | --- |
| 400 | 0.007 [-0.023, 0.034] | 0.014 [-0.015, 0.038] | -0.008 [-0.024, 0.008] |
| 3000 | 0.002 [-0.040, 0.041] | 0.022 [-0.004, 0.049] | -0.021 [-0.046, 0.004] |
| 13000 | 0.051 [0.025, 0.078] | 0.094 [0.067, 0.121] | -0.043 [-0.064, -0.024] |
| 25000 | 0.092 [0.061, 0.124] | 0.156 [0.122, 0.191] | -0.064 [-0.091, -0.040] |

Ba arm giữ một phần trong capture gốc dùng prefix. Các hàng đó giữ trong bảng nguồn với selector ghi rõ. Hình F3 dùng dữ liệu phiên capture. [Mass theo layer](tables/attention_mass_by_layer.csv) · [Capture summary](tables/attention_capture_summary.csv) · [Audit ghép trajectory](tables/attention_audit.csv)

| Budget | Arm | Layer 0 visual mass | Layer 1 | Layer 2 |
| --- | --- | --- | --- | --- |
| 400 | Full | 0.056 | 0.100 | 0.061 |
| 400 | Cut | 0.000 | 0.000 | 0.000 |
| 3000 | Full | 0.191 | 0.223 | 0.139 |
| 3000 | Cut | 0.000 | 0.000 | 0.000 |
| 13000 | Full | 0.340 | 0.365 | 0.232 |
| 13000 | Cut | 0.000 | 0.000 | 0.000 |
| 25000 | Full | 0.400 | 0.473 | 0.294 |
| 25000 | Cut | 0.000 | 0.000 | 0.000 |

![F3 · Attention by draft layer](figures/F3_attention.png)

[PDF](figures/F3_attention.pdf)

## 6. Nhóm 2 · Fixed-trajectory replay

**Câu hỏi.** Full và Cut thay đổi proposal thế nào trên cùng greedy trajectory và lịch anchor? Bảng timing cung cấp bối cảnh sinh tự do tại cùng budget. Replay và timing giữ hai quỹ đạo nguồn.

| Budget | Arm | N tự do | τ proposal | τ effective | ESR × | DSR × | Parity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Full | 50 | 1.495 [1.401, 1.593] | 2.495 [2.401, 2.593] | 1.645 [1.595, 1.698] | 1.756 [1.689, 1.829] | 22.0% |
| 400 | Cut | 50 | 1.491 [1.400, 1.588] | 2.491 [2.400, 2.588] | 1.647 [1.597, 1.700] | 1.770 [1.700, 1.848] | 22.0% |
| 3000 | Full | 50 | 1.392 [1.316, 1.465] | 2.392 [2.316, 2.465] | 1.117 [1.098, 1.135] | 1.221 [1.185, 1.255] | 28.0% |
| 3000 | Cut | 50 | 1.417 [1.342, 1.494] | 2.417 [2.342, 2.494] | 1.125 [1.106, 1.145] | 1.243 [1.205, 1.282] | 28.0% |
| 13000 | Full | 50 | 1.178 [1.117, 1.236] | 2.178 [2.117, 2.236] | 0.746 [0.736, 0.755] | 0.504 [0.490, 0.517] | 14.0% |
| 13000 | Cut | 50 | 1.249 [1.190, 1.304] | 2.249 [2.190, 2.304] | 0.762 [0.752, 0.771] | 0.527 [0.512, 0.540] | 14.0% |
| 25000 | Full | 50 | 1.091 [1.041, 1.144] | 2.091 [2.041, 2.144] | 0.695 [0.686, 0.703] | 0.338 [0.330, 0.347] | 20.0% |
| 25000 | Cut | 50 | 1.245 [1.186, 1.301] | 2.245 [2.186, 2.301] | 0.722 [0.713, 0.730] | 0.369 [0.359, 0.379] | 20.0% |

| Budget | N cặp gốc | JSD bit | Top-1 changed | Hit@1 Full | Hit@1 Cut | Δ Hit@1 | Δ Hit@1 slot 1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | 50 | 0.00608 [0.00536, 0.00699] | 0.10206 [0.09468, 0.11037] | 0.21210 | 0.21142 | -0.00069 [-0.00273, 0.00136] | 0.002 [-0.003, 0.006] |
| 3000 | 50 | 0.02410 [0.02310, 0.02513] | 0.22211 [0.21330, 0.23115] | 0.19927 | 0.20274 | 0.00347 [0.00116, 0.00568] | 0.008 [0.001, 0.015] |
| 13000 | 50 | 0.07289 [0.06935, 0.07642] | 0.36745 [0.35610, 0.37861] | 0.17738 | 0.18679 | 0.00941 [0.00644, 0.01212] | 0.028 [0.017, 0.040] |
| 25000 | 50 | 0.11689 [0.11190, 0.12191] | 0.45866 [0.44430, 0.47290] | 0.16717 | 0.18443 | 0.01726 [0.01417, 0.02040] | 0.045 [0.034, 0.058] |

Prefix survival, hazard và Hit@1 nằm trong [bảng replay theo slot](tables/replay_slots.csv). Risk set replay trong bảng này để trống vì bundle nguồn chỉ có aggregate ở từng slot.

![F5 · Fixed-trajectory replay](figures/F5_replay.png)

[PDF](figures/F5_replay.pdf)

## 7. Nhóm 3 · Chất lượng và held-out

**Câu hỏi.** Full, Ret10 và Cut thay đổi điểm tác vụ, parity và tốc độ so với AR thế nào? Các ca quá ngắn có thể có timing và điểm chất lượng. N có τ đếm các ca có vòng verify hợp lệ.

### VideoChair

| Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR | Tokens spec | Lệch đầu tiên, TB | N có τ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | 100 | 1.436 [1.372, 1.503] | 2.436 [2.372, 2.503] | 1.305 [1.274, 1.335] | 1.456 [1.405, 1.508] | 22.0% | 116.3 | 117.4 | 41.1 | 100 |
| Ret10 | 100 | 1.457 [1.388, 1.528] | 2.457 [2.388, 2.528] | 1.307 [1.277, 1.339] | 1.473 [1.422, 1.528] | 22.0% | 116.3 | 117.4 | 41.1 | 100 |
| Cut | 100 | 1.445 [1.380, 1.514] | 2.445 [2.380, 2.514] | 1.307 [1.278, 1.338] | 1.468 [1.417, 1.520] | 22.0% | 116.3 | 117.4 | 41.1 | 100 |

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
| Full | 100 | 1.338 [1.179, 1.520] | 2.338 [2.179, 2.520] | 1.047 [1.030, 1.065] | 1.366 [1.281, 1.449] | 92.0% | 13.9 | 14.3 | 12.6 | 94 |
| Ret10 | 100 | 1.406 [1.235, 1.577] | 2.406 [2.235, 2.577] | 1.047 [1.031, 1.062] | 1.413 [1.326, 1.504] | 92.0% | 13.9 | 14.3 | 12.6 | 92 |
| Cut | 100 | 1.364 [1.201, 1.554] | 2.364 [2.201, 2.554] | 1.047 [1.031, 1.062] | 1.422 [1.331, 1.516] | 92.0% | 13.9 | 14.3 | 12.6 | 90 |

| Arm | Metric | N | Target AR | Spec | Spec − AR |
| --- | --- | --- | --- | --- | --- |
| Full | accuracy | 100 | 0.810 [0.730, 0.890] | 0.810 [0.730, 0.890] | 0.000 [0.000, 0.000] |
| Ret10 | accuracy | 100 | 0.810 [0.730, 0.890] | 0.810 [0.730, 0.890] | 0.000 [0.000, 0.000] |
| Cut | accuracy | 100 | 0.810 [0.730, 0.890] | 0.810 [0.730, 0.890] | 0.000 [0.000, 0.000] |

### MVBench

| Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR | Tokens spec | Lệch đầu tiên, TB | N có τ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | 500 | 0.979 [0.867, 1.087] | 1.979 [1.867, 2.087] | 0.999 [0.993, 1.006] | 0.930 [0.888, 0.979] | 100.0% | 4.1 | 4.1 |  | 211 |
| Ret10 | 500 | 1.167 [1.060, 1.278] | 2.167 [2.060, 2.278] | 1.003 [0.998, 1.009] | 0.982 [0.937, 1.034] | 100.0% | 4.1 | 4.1 |  | 208 |
| Cut | 500 | 1.237 [1.130, 1.355] | 2.237 [2.130, 2.355] | 1.007 [1.001, 1.012] | 0.989 [0.944, 1.041] | 100.0% | 4.1 | 4.1 |  | 206 |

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
| 400 | Full | 50 | 2192 | 719 | 0.328 | 0.672 |
| 400 | Cut | 50 | 2198 | 705 | 0.321 | 0.679 |
| 3000 | Full | 50 | 2414 | 808 | 0.335 | 0.665 |
| 3000 | Cut | 50 | 2387 | 777 | 0.326 | 0.674 |
| 13000 | Full | 50 | 2644 | 992 | 0.375 | 0.625 |
| 13000 | Cut | 50 | 2561 | 918 | 0.358 | 0.642 |
| 25000 | Full | 50 | 2731 | 1090 | 0.399 | 0.601 |
| 25000 | Cut | 50 | 2546 | 889 | 0.349 | 0.651 |

![S1 · First-rejection hazard](figures/S1_slots.png)

[PDF](figures/S1_slots.pdf)

### S2 · Tiến trình sinh và attention theo tầng

| Budget dài | Arm | N ghép | τ effective dài / 400 |
| --- | --- | --- | --- |
| 13000 | Full | 50 | 0.885 [0.852, 0.919] |
| 13000 | Ret75 | 50 | 0.897 [0.860, 0.932] |
| 13000 | Ret50 | 50 | 0.915 [0.878, 0.953] |
| 13000 | Ret25 | 50 | 0.921 [0.886, 0.959] |
| 13000 | Ret10 | 50 | 0.916 [0.881, 0.952] |
| 13000 | Cut | 50 | 0.916 [0.881, 0.951] |
| 25000 | Full | 50 | 0.851 [0.816, 0.884] |
| 25000 | Ret75 | 50 | 0.866 [0.831, 0.901] |
| 25000 | Ret50 | 50 | 0.886 [0.851, 0.921] |
| 25000 | Ret25 | 50 | 0.906 [0.869, 0.943] |
| 25000 | Ret10 | 50 | 0.918 [0.877, 0.958] |
| 25000 | Cut | 50 | 0.915 [0.878, 0.949] |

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

Ở 25K trên SDPA, Cut − Full có Δτ effective **0.153 [0.120, 0.189]**, ΔESR **0.027 [0.023, 0.032]** và ΔDSR **0.030 [0.025, 0.035]** trên 50 video ghép.

Ở 25K, capture cho Zero − Cut bằng **-0.064 [-0.091, -0.040]** τ effective. Diễn giải trong đúng phiên capture. JSD và Hit@1 ở mục 6 mô tả phân phối trên quỹ đạo cố định.

Trong các ô FA đã đo, ESR trung bình cao nhất ở 13K Cut, **1.048 [1.040, 1.056]×**, với DSR **1.177 [1.148, 1.205]×**.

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
- [Coverage](tables/coverage.csv) · [Manifest ca còn thiếu](../../../results/checkpoint_diagnostics_report_pack_20261205/DFlash_Sparrow_E2_pending.jsonl)
- [Bảng bốn metric](tables/metrics_summary.csv) · [Paired contrasts](tables/paired_contrasts.csv)
- [Template](../../TEMPLATE_CHAN_DOAN_CHECKPOINT.md) · [Script dựng báo cáo và hình](../../../results/checkpoint_diagnostics_report_pack_20261205/build_reports.py)

- [Timing từng mẫu của checkpoint](../../../results/checkpoint_diagnostics_report_pack_20261205/DFlash_Sparrow_E2_timing_by_sample.jsonl)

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

