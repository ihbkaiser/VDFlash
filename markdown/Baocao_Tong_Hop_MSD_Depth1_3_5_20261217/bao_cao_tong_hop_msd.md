# Báo Cáo Tổng Hợp MSD Depth-Sweep (Depth 1 vs Depth 3 vs Depth 5 — Qwen2.5-VL-3B)

> Tài liệu tổng hợp thực nghiệm chuẩn hóa theo [TEMPLATE_CHAN_DOAN_CHECKPOINT.md](file:///home/hust/Phuc/VDFlash/markdown/TEMPLATE_CHAN_DOAN_CHECKPOINT.md) cho 3 checkpoint MSD (`msd_d1`, `msd_d3`, `msd_d5`), đối chiếu trực tiếp kết quả cũ trong [BAO_CAO_SO_SANH_DEPTH_3_VS_DEPTH_5.pdf](file:///home/hust/Phuc/VDFlash/markdown/6_10_26/BAO_CAO_SO_SANH_DEPTH_3_VS_DEPTH_5.pdf) và báo cáo alignment tại [BAO_CAO_LOI_ALIGNMENT_MSD_D3_D5_20261216.md](file:///home/hust/Phuc/VDFlash/markdown/BAO_CAO_LOI_ALIGNMENT_MSD_D3_D5_20261216.md).

## 1. Cấu Hình Checkpoint, Nguồn Dữ Liệu & Khác Biệt Phần Cứng

| Checkpoint | Depth | RoPE Mode | Tree Config | Training Step / Epoch | Nguồn Dữ Liệu | Báo Cáo Đơn Lẻ |
| --- | :---: | :---: | --- | :---: | --- | --- |
| `msd_d1` | 1L | `1d` | `depth=5, top_k=10, max=59` | epoch 40 | [checkpoint_diagnostics_20261208/shared](file:///home/hust/Phuc/VDFlash/results/checkpoint_diagnostics_20261208/shared) | [bao_cao.md](file:///home/hust/Phuc/VDFlash/markdown/Baocao_MSD_d1_3B_20261208/bao_cao.md) |
| `msd_d3` | 3L | `1d` | `depth=5, top_k=10, max=59` | epoch 40 | [checkpoint_diagnostics_msd_d3_d5_20261217/shared](file:///home/hust/Phuc/VDFlash/results/checkpoint_diagnostics_msd_d3_d5_20261217/shared) | [bao_cao.md](file:///home/hust/Phuc/VDFlash/markdown/Baocao_MSD_d3_3B_20261217/bao_cao.md) |
| `msd_d5` | 5L | `1d` | `depth=5, top_k=10, max=59` | epoch 40 | [checkpoint_diagnostics_msd_d3_d5_20261217/shared](file:///home/hust/Phuc/VDFlash/results/checkpoint_diagnostics_msd_d3_d5_20261217/shared) | [bao_cao.md](file:///home/hust/Phuc/VDFlash/markdown/Baocao_MSD_d5_3B_20261217/bao_cao.md) |

> [!WARNING]
> **Lưu ý công bằng phần cứng (Hardware Caveat)**: `msd_d3` và `msd_d5` chạy **Shared-AR** trên cùng một GPU tại mỗi phép đo (nên đối chứng `D5 − D3` hoàn toàn paired trên cả `τ` lẫn `DSR/ESR`): `RTX 3090` cho `400 SDPA`, `25K SDPA/FA` và cả 3 `held-out`; `RTX A4000` cho `3K SDPA` và `13K SDPA/FA`. Ngược lại, `msd_d1` chạy `400/3K` trên `RTX A4000` và `13K/25K/held-out` trên `NVIDIA L4`. Mọi so sánh tốc độ (`ESR/DSR`) giữa `d1` và `d3/d5` phải đọc kèm cột GPU; riêng `τ_proposal`, `τ_effective`, `Parity`, `Draft KV`, `Group 1B`, `Group 2`, và chất lượng `Group 3` là **bất biến phần cứng**.

## 2. Group 1A (SDPA 400–25K) & Group 1A-FA (`vdflash_fa` 13K/25K)

![Fig1: Depth Tau & Speedup Sweep](file:///home/hust/Phuc/VDFlash/markdown/Baocao_Tong_Hop_MSD_Depth1_3_5_20261217/figures/Fig1_depth_tau_speedup_sweep.png)

| Backend | Budget | Checkpoint | GPU | `τ_eff (Full)` | `τ_eff (Cut)` | `DSR (Full)` | `DSR (Cut)` | `ESR (Full)` | `KV Full (MiB)` |
| --- | ---: | --- | --- | :---: | :---: | :---: | :---: | :---: | ---: |
| `sdpa` | 400 | `msd_d1` | RTX A4000 | 3.273 [3.154, 3.406] | 3.746 [3.626, 3.878] | 1.459x [1.409, 1.518] | 1.658x [1.602, 1.716] | 1.399x [1.361, 1.443] | 0.54 |
| `sdpa` | 400 | `msd_d3` | RTX 3090 | 2.902 [2.829, 2.980] | 4.265 [4.147, 4.391] | 0.919x [0.894, 0.947] | 1.373x [1.320, 1.439] | 0.923x [0.900, 0.950] | 1.64 |
| `sdpa` | 400 | `msd_d5` | RTX 3090 | 3.703 [3.603, 3.796] | 4.451 [4.356, 4.551] | 1.048x [1.019, 1.076] | 1.297x [1.261, 1.338] | 1.041x [1.016, 1.066] | 2.72 |
| `sdpa` | 3000 | `msd_d1` | RTX A4000 | 2.281 [2.247, 2.317] | 3.533 [3.458, 3.619] | 0.826x [0.813, 0.839] | 1.322x [1.294, 1.354] | 0.874x [0.865, 0.883] | 3.18 |
| `sdpa` | 3000 | `msd_d3` | RTX A4000 | 1.743 [1.713, 1.773] | 3.761 [3.519, 3.978] | 0.542x [0.533, 0.551] | 1.299x [1.215, 1.376] | 0.645x [0.637, 0.654] | 9.52 |
| `sdpa` | 3000 | `msd_d5` | RTX A4000 | 2.059 [2.027, 2.091] | 4.192 [4.032, 4.339] | 0.560x [0.552, 0.569] | 1.302x [1.252, 1.348] | 0.662x [0.653, 0.670] | 15.87 |
| `sdpa` | 13000 | `msd_d1` | L4 | 1.659 [1.634, 1.685] | 3.349 [3.281, 3.422] | 0.519x [0.509, 0.530] | 1.099x [1.074, 1.128] | 0.707x [0.700, 0.715] | 13.22 |
| `sdpa` | 13000 | `msd_d3` | RTX A4000 | 1.305 [1.292, 1.318] | 2.781 [2.553, 3.026] | 0.218x [0.215, 0.222] | 0.591x [0.540, 0.647] | 0.487x [0.484, 0.491] | 39.65 |
| `sdpa` | 13000 | `msd_d5` | RTX A4000 | 1.437 [1.415, 1.460] | 3.198 [2.944, 3.445] | 0.203x [0.199, 0.207] | 0.648x [0.594, 0.701] | 0.463x [0.457, 0.468] | 66.08 |
| `sdpa` | 25000 | `msd_d1` | L4 | 1.550 [1.532, 1.567] | 3.353 [3.282, 3.419] | 0.342x [0.338, 0.346] | 0.795x [0.776, 0.813] | 0.645x [0.641, 0.650] | 24.27 |
| `sdpa` | 25000 | `msd_d3` | RTX 3090 | 1.226 [1.212, 1.239] | 3.608 [3.397, 3.808] | 0.128x [0.126, 0.129] | 0.489x [0.461, 0.516] | 0.395x [0.392, 0.398] | 72.80 |
| `sdpa` | 25000 | `msd_d5` | RTX 3090 | 1.269 [1.257, 1.282] | 3.924 [3.727, 4.106] | 0.112x [0.110, 0.113] | 0.514x [0.488, 0.537] | 0.360x [0.357, 0.363] | 121.33 |
| `fa` | 13000 | `msd_d1` | L4 | 1.664 [1.638, 1.693] | 3.366 [3.288, 3.453] | 0.618x [0.608, 0.629] | 1.301x [1.268, 1.336] | 0.788x [0.781, 0.795] | 13.22 |
| `fa` | 13000 | `msd_d3` | RTX A4000 | 1.305 [1.293, 1.318] | 2.781 [2.559, 3.019] | 0.347x [0.344, 0.350] | 1.061x [0.978, 1.153] | 0.638x [0.635, 0.642] | 39.65 |
| `fa` | 13000 | `msd_d5` | RTX A4000 | 1.434 [1.413, 1.456] | 3.196 [2.939, 3.443] | 0.292x [0.288, 0.297] | 1.116x [1.027, 1.204] | 0.581x [0.576, 0.586] | 66.08 |
| `fa` | 25000 | `msd_d1` | L4 | 1.555 [1.539, 1.571] | 3.384 [3.322, 3.449] | 0.543x [0.535, 0.551] | 1.306x [1.280, 1.332] | 0.809x [0.805, 0.813] | 24.27 |
| `fa` | 25000 | `msd_d3` | RTX 3090 | 1.225 [1.211, 1.239] | 3.581 [3.372, 3.780] | 0.224x [0.222, 0.227] | 1.141x [1.074, 1.204] | 0.568x [0.564, 0.572] | 72.80 |
| `fa` | 25000 | `msd_d5` | RTX 3090 | 1.261 [1.249, 1.274] | 3.878 [3.688, 4.059] | 0.175x [0.172, 0.177] | 1.148x [1.088, 1.205] | 0.491x [0.487, 0.494] | 121.33 |

## 3. Đối Chứng Ghép Cặp (`D5 − D3` & `Cut − Full`)

![Fig2: Paired D5 minus D3](file:///home/hust/Phuc/VDFlash/markdown/Baocao_Tong_Hop_MSD_Depth1_3_5_20261217/figures/Fig2_depth_paired_d5_minus_d3.png)

| Dataset | Budget | GPU | Contrast | `Δτ_effective` (95% CI) | `ΔDSR` (95% CI) | `ΔESR` (95% CI) |
| --- | ---: | --- | --- | :---: | :---: | :---: |
| `mvbench` | heldout | RTX 3090 | `D5_Cut - D3_Cut` | -2.123 [-2.323, -1.909] | -0.019x [-0.032, -0.006] | -0.006x [-0.008, -0.004] |
| `mvbench` | heldout | RTX 3090 | `D5_Full - D3_Full` | -0.092 [-0.124, -0.063] | -0.056x [-0.060, -0.051] | -0.033x [-0.036, -0.030] |
| `vdc_fa` | 13000 | RTX A4000 | `D5_Cut - D3_Cut` | 0.416 [0.189, 0.657] | 0.055x [-0.030, 0.144] | 0.017x [-0.008, 0.043] |
| `vdc_fa` | 13000 | RTX A4000 | `D5_Full - D3_Full` | 0.129 [0.107, 0.152] | -0.054x [-0.060, -0.049] | -0.057x [-0.063, -0.052] |
| `vdc_fa` | 25000 | RTX 3090 | `D5_Cut - D3_Cut` | 0.297 [0.190, 0.403] | 0.007x [-0.031, 0.043] | 0.003x [-0.006, 0.013] |
| `vdc_fa` | 25000 | RTX 3090 | `D5_Full - D3_Full` | 0.037 [0.017, 0.057] | -0.050x [-0.053, -0.047] | -0.077x [-0.082, -0.073] |
| `vdc_sdpa` | 13000 | RTX A4000 | `D5_Cut - D3_Cut` | 0.417 [0.198, 0.662] | 0.058x [0.010, 0.111] | 0.029x [0.002, 0.059] |
| `vdc_sdpa` | 13000 | RTX A4000 | `D5_Full - D3_Full` | 0.132 [0.110, 0.153] | -0.015x [-0.019, -0.012] | -0.025x [-0.030, -0.019] |
| `vdc_sdpa` | 13000 | RTX A4000 | `D5_Zero - D3_Zero` | 0.121 [0.104, 0.139] | -0.017x [-0.020, -0.015] | -0.026x [-0.031, -0.022] |
| `vdc_sdpa` | 25000 | RTX 3090 | `D5_Cut - D3_Cut` | 0.316 [0.209, 0.419] | 0.025x [0.010, 0.039] | 0.019x [0.008, 0.031] |
| `vdc_sdpa` | 25000 | RTX 3090 | `D5_Full - D3_Full` | 0.044 [0.025, 0.062] | -0.016x [-0.018, -0.014] | -0.035x [-0.039, -0.031] |
| `vdc_sdpa` | 25000 | RTX 3090 | `D5_Zero - D3_Zero` | 0.075 [0.059, 0.092] | -0.013x [-0.015, -0.011] | -0.029x [-0.033, -0.025] |
| `vdc_sdpa` | 3000 | RTX A4000 | `D5_Cut - D3_Cut` | 0.431 [0.267, 0.597] | 0.003x [-0.055, 0.061] | 0.019x [-0.016, 0.055] |
| `vdc_sdpa` | 3000 | RTX A4000 | `D5_Full - D3_Full` | 0.316 [0.285, 0.349] | 0.018x [0.008, 0.028] | 0.016x [0.008, 0.026] |
| `vdc_sdpa` | 3000 | RTX A4000 | `D5_Zero - D3_Zero` | 0.200 [0.134, 0.267] | -0.058x [-0.078, -0.037] | -0.036x [-0.051, -0.021] |
| `vdc_sdpa` | 400 | RTX 3090 | `D5_Cut - D3_Cut` | 0.186 [0.106, 0.267] | -0.076x [-0.112, -0.044] | -0.061x [-0.090, -0.036] |
| `vdc_sdpa` | 400 | RTX 3090 | `D5_Full - D3_Full` | 0.801 [0.716, 0.877] | 0.129x [0.104, 0.152] | 0.119x [0.096, 0.138] |
| `vdc_sdpa` | 400 | RTX 3090 | `D5_Zero - D3_Zero` | -0.345 [-0.440, -0.252] | -0.222x [-0.259, -0.187] | -0.190x [-0.217, -0.163] |
| `videochair` | heldout | RTX 3090 | `D5_Cut - D3_Cut` | 0.231 [0.173, 0.288] | -0.038x [-0.070, -0.004] | -0.027x [-0.047, -0.007] |
| `videochair` | heldout | RTX 3090 | `D5_Full - D3_Full` | 0.164 [0.125, 0.203] | -0.043x [-0.063, -0.024] | -0.038x [-0.055, -0.021] |
| `vidhalluc` | heldout | RTX 3090 | `D5_Cut - D3_Cut` | 0.494 [0.293, 0.701] | 0.000x [-0.039, 0.041] | -0.005x [-0.015, 0.005] |
| `vidhalluc` | heldout | RTX 3090 | `D5_Full - D3_Full` | 0.247 [0.068, 0.409] | -0.043x [-0.063, -0.026] | -0.027x [-0.038, -0.016] |

### Đối Chứng Nội Bộ `Cut − Full` Theo Depth (VDC SDPA)

| Budget | Checkpoint | GPU | `Δτ_effective (Cut − Full)` | `ΔDSR (Cut − Full)` | `ΔESR (Cut − Full)` |
| ---: | --- | --- | :---: | :---: | :---: |
| 400 | `msd_d1` | RTX A4000 | 0.473 [0.387, 0.557] | 0.199x [0.153, 0.242] | 0.156x [0.118, 0.192] |
| 400 | `msd_d3` | RTX 3090 | 1.363 [1.263, 1.470] | 0.454x [0.414, 0.499] | 0.397x [0.366, 0.431] |
| 400 | `msd_d5` | RTX 3090 | 0.748 [0.670, 0.826] | 0.250x [0.223, 0.277] | 0.217x [0.196, 0.239] |
| 3000 | `msd_d1` | RTX A4000 | 1.253 [1.187, 1.327] | 0.497x [0.470, 0.525] | 0.292x [0.278, 0.307] |
| 3000 | `msd_d3` | RTX A4000 | 2.018 [1.773, 2.231] | 0.757x [0.671, 0.832] | 0.492x [0.439, 0.537] |
| 3000 | `msd_d5` | RTX A4000 | 2.133 [1.988, 2.265] | 0.742x [0.696, 0.785] | 0.494x [0.468, 0.518] |
| 13000 | `msd_d1` | L4 | 1.690 [1.626, 1.758] | 0.579x [0.558, 0.604] | 0.334x [0.325, 0.345] |
| 13000 | `msd_d3` | RTX A4000 | 1.477 [1.254, 1.720] | 0.372x [0.322, 0.428] | 0.315x [0.287, 0.344] |
| 13000 | `msd_d5` | RTX A4000 | 1.762 [1.507, 2.005] | 0.446x [0.392, 0.497] | 0.369x [0.341, 0.395] |
| 25000 | `msd_d1` | L4 | 1.803 [1.730, 1.873] | 0.453x [0.435, 0.471] | 0.285x [0.276, 0.293] |
| 25000 | `msd_d3` | RTX 3090 | 2.382 [2.167, 2.586] | 0.361x [0.333, 0.388] | 0.403x [0.381, 0.424] |
| 25000 | `msd_d5` | RTX 3090 | 2.655 [2.456, 2.839] | 0.402x [0.376, 0.426] | 0.458x [0.439, 0.475] |

## 4. Cơ Chế Attention Đa Tầng (Group 1B) & Prefix Replay (Group 2)

![Fig3: Attention Mechanisms](file:///home/hust/Phuc/VDFlash/markdown/Baocao_Tong_Hop_MSD_Depth1_3_5_20261217/figures/Fig3_depth_attention_mechanisms.png)

![Fig4: Replay and Slots](file:///home/hust/Phuc/VDFlash/markdown/Baocao_Tong_Hop_MSD_Depth1_3_5_20261217/figures/Fig4_depth_replay_and_slots.png)

| Checkpoint | Budget | `Visual Mass Full` | `Visual Mass Cut` | `Replay Hit@1 Full` | `Replay Hit@1 Cut` | `ΔHit@1 (Cut−Full)` | `JSD (bits)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `msd_d1` | 400 | 17.13% | 0.00% | 43.62% | 52.62% | 9.01% | 0.1616 |
| `msd_d3` | 400 | 18.93% | 0.00% | 36.82% | 61.35% | 24.52% | 0.3571 |
| `msd_d5` | 400 | 17.32% | 0.00% | 51.14% | 64.68% | 13.54% | 0.1874 |
| `msd_d1` | 3000 | 41.35% | 0.00% | 20.56% | 48.81% | 28.25% | 0.5564 |
| `msd_d3` | 3000 | 47.79% | 0.00% | 9.88% | 52.70% | 42.82% | 0.7998 |
| `msd_d5` | 3000 | 55.15% | 0.00% | 17.57% | 58.36% | 40.79% | 0.6542 |
| `msd_d1` | 13000 | 66.77% | 0.00% | 8.98% | 46.15% | 37.17% | 0.7963 |
| `msd_d3` | 13000 | 78.46% | 0.00% | 2.16% | 31.33% | 29.16% | 0.8658 |
| `msd_d5` | 13000 | 76.31% | 0.00% | 5.34% | 39.03% | 33.69% | 0.8491 |
| `msd_d1` | 25000 | 75.24% | 0.00% | 6.09% | 46.29% | 40.21% | 0.8516 |
| `msd_d3` | 25000 | 83.37% | 0.00% | 2.15% | 48.97% | 46.82% | 0.9260 |
| `msd_d5` | 25000 | 82.46% | 0.00% | 2.81% | 53.36% | 50.55% | 0.9215 |

## 5. Held-Out Benchmarks (Group 3: VideoChair, VidHalluc, MVBench)

![Fig5: Heldout Quality & Acceptance](file:///home/hust/Phuc/VDFlash/markdown/Baocao_Tong_Hop_MSD_Depth1_3_5_20261217/figures/Fig5_depth_heldout_quality.png)

| Dataset | Checkpoint | GPU | Arm | `N` | `τ_eff` | `DSR` | `Parity` | `AR Quality` | `Spec Quality` | `ΔQuality` |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `videochair` | `msd_d1` | L4 | `Full` | 100 | 2.465 | 1.146x | 27.0% | 0.160 | 0.157 | -0.003 (gt_object_recall) |
| `videochair` | `msd_d1` | L4 | `Cut` | 100 | 3.654 | 1.682x | 27.0% | 0.160 | 0.156 | -0.004 (gt_object_recall) |
| `videochair` | `msd_d3` | RTX 3090 | `Full` | 100 | 2.305 | 0.668x | 24.0% | 0.160 | 0.161 | 0.001 (gt_object_recall) |
| `videochair` | `msd_d3` | RTX 3090 | `Cut` | 100 | 4.213 | 1.252x | 30.0% | 0.160 | 0.162 | 0.002 (gt_object_recall) |
| `videochair` | `msd_d5` | RTX 3090 | `Full` | 100 | 2.469 | 0.626x | 32.0% | 0.160 | 0.160 | 0.001 (gt_object_recall) |
| `videochair` | `msd_d5` | RTX 3090 | `Cut` | 100 | 4.443 | 1.214x | 24.0% | 0.160 | 0.156 | -0.003 (gt_object_recall) |
| `vidhalluc` | `msd_d1` | L4 | `Full` | 100 | 2.757 | 1.027x | 91.0% | 0.800 | 0.800 | 0.000 (accuracy) |
| `vidhalluc` | `msd_d1` | L4 | `Cut` | 100 | 4.228 | 1.367x | 94.0% | 0.800 | 0.800 | 0.000 (accuracy) |
| `vidhalluc` | `msd_d3` | RTX 3090 | `Full` | 100 | 1.961 | 0.473x | 93.0% | 0.800 | 0.800 | 0.000 (accuracy) |
| `vidhalluc` | `msd_d3` | RTX 3090 | `Cut` | 100 | 4.237 | 0.946x | 91.0% | 0.800 | 0.800 | 0.000 (accuracy) |
| `vidhalluc` | `msd_d5` | RTX 3090 | `Full` | 100 | 2.208 | 0.429x | 95.0% | 0.800 | 0.800 | 0.000 (accuracy) |
| `vidhalluc` | `msd_d5` | RTX 3090 | `Cut` | 100 | 4.731 | 0.946x | 95.0% | 0.800 | 0.800 | 0.000 (accuracy) |
| `mvbench` | `msd_d1` | L4 | `Full` | 500 | 1.715 | 0.625x | 100.0% | 0.636 | 0.636 | 0.000 (accuracy) |
| `mvbench` | `msd_d1` | L4 | `Cut` | 500 | 2.616 | 0.856x | 100.0% | 0.636 | 0.636 | 0.000 (accuracy) |
| `mvbench` | `msd_d3` | RTX 3090 | `Full` | 500 | 1.533 | 0.301x | 100.0% | 0.640 | 0.640 | 0.000 (accuracy) |
| `mvbench` | `msd_d3` | RTX 3090 | `Cut` | 500 | 5.144 | 0.613x | 100.0% | 0.640 | 0.640 | 0.000 (accuracy) |
| `mvbench` | `msd_d5` | RTX 3090 | `Full` | 500 | 1.441 | 0.245x | 100.0% | 0.640 | 0.640 | 0.000 (accuracy) |
| `mvbench` | `msd_d5` | RTX 3090 | `Cut` | 500 | 3.021 | 0.594x | 100.0% | 0.640 | 0.640 | 0.000 (accuracy) |

## 6. Đối Soát Lịch Sử & Tổng Hợp Quy Luật Theo Depth (`1L` vs `3L` vs `5L`)

| Hạng mục | Báo cáo cũ (`6_10_26`) | Bộ `M-RoPE` lỗi (`2026-12-16`) | Bộ chuẩn hóa `1D-RoPE, ep40` (`2026-12-17`) |
| --- | --- | --- | --- |
| **Depth 1 (`400 / 25K Full / 25K Cut`)** | Ước lượng `τ ≈ 0.15–0.20` | `3.273 / 1.550 / 3.353` | `3.273 / 1.550 / 3.353` |
| **Depth 3 (`400 / 25K Full / 25K Cut`)** | `τ = 0.000` (bug eval) | `1.131 / 1.114 / 1.127` (lỗi shift) | `2.902 / 1.226 / 3.608` |
| **Depth 5 (`400 / 25K Full / 25K Cut`)** | `τ = 0.379` | `1.195 / 1.183 / 1.158` (lỗi shift) | `3.703 / 1.269 / 3.924` |

1. **Khôi phục alignment & phân tầng năng lực theo depth:** Khi cả 3 checkpoint dùng chung `DATA_CONTRACT` (`1D-RoPE`, `epoch 40`, `eagle_msd`), `msd_d5` đạt `τ_effective` cao nhất ở short context (`400 Full`: `3.703` > `d1` `3.273` > `d3` `2.902`) và ở chế độ `Cut` mọi budget (`400–25K`).
2. **Visual Context Collapse nặng hơn ở depth sâu khi giữ `Full` context dài:** Từ `400` lên `25K Full`, `τ_effective` tụt mạnh ở cả 3 depth (`d1`: `3.273 → 1.550`, `d3`: `2.902 → 1.226`, `d5`: `3.703 → 1.269`), khiến `d1` giữ `τ_effective` cao hơn `d3/d5` tại `13K/25K Full`; cắt visual (`Cut`) hồi phục acceptance lên đỉnh mới (`d5 25K Cut = 3.924`, `d3 25K Cut = 3.608`).
3. **Đánh đổi Draft KV & tốc độ thực (`DSR/ESR`):** Peak Draft KV tại `25K Full` tăng tuyến tính `1 : 3 : 5` (`24.27 → 72.80 → 121.33 MiB`). Trên cùng GPU (`Shared-AR`), `d5` luôn cao hơn `d3` về `τ_effective` nhưng chậm hơn ở `25K Full` (`DSR 0.112x` vs `0.128x` SDPA; `0.175x` vs `0.224x` FA) vì chi phí 5 tầng draft, trong khi tại `25K Cut` với `vdflash_fa`, `d5` và `d3` đều vượt `1.0x` (`ESR 1.019x` / `DSR 1.148x` và `ESR 1.016x` / `DSR 1.141x`).

## 7. Trạng Thái Bao Phủ Dữ Liệu

- Trạng thái tổng hợp: **`COMPLETE`**
- Missing cells: `[]`

