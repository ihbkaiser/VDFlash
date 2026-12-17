# Báo Cáo Tổng Hợp MSD Depth-Sweep (Depth 1 vs Depth 3 vs Depth 5 — Qwen2.5-VL-3B)

> Tài liệu tổng hợp thực nghiệm chuẩn hóa theo [TEMPLATE_CHAN_DOAN_CHECKPOINT.md](file:///home/hust/Phuc/VDFlash/markdown/TEMPLATE_CHAN_DOAN_CHECKPOINT.md) cho 3 checkpoint MSD (`msd_d1`, `msd_d3`, `msd_d5`), đối chiếu trực tiếp kết quả cũ trong [BAO_CAO_SO_SANH_DEPTH_3_VS_DEPTH_5.pdf](file:///home/hust/Phuc/VDFlash/markdown/6_10_26/BAO_CAO_SO_SANH_DEPTH_3_VS_DEPTH_5.pdf) và phát hiện weight alignment tại [BAO_CAO_LOI_ALIGNMENT_MSD_D3_D5_20261216.md](file:///home/hust/Phuc/VDFlash/markdown/BAO_CAO_LOI_ALIGNMENT_MSD_D3_D5_20261216.md).

## 1. Cấu Hình Checkpoint, Nguồn Dữ Liệu & Khác Biệt Phần Cứng

| Checkpoint | Depth | RoPE Mode | Tree Config | Training Step | Nguồn Dữ Liệu | Báo Cáo Đơn Lẻ |
| --- | :---: | :---: | --- | :---: | --- | --- |
| `msd_d1` | 1L | `1d` | `depth=5, top_k=10, max=59` | N/D | [shared](file:///home/hust/Phuc/VDFlash/results/checkpoint_diagnostics_20261208/shared) | [bao_cao.md](file:///home/hust/Phuc/VDFlash/markdown/Baocao_MSD_d1_3B_20261208/bao_cao.md) |
| `msd_d3` | 3L | `mrope` | `depth=5, top_k=10, max=59` | 80000 | [shared](file:///home/hust/Phuc/VDFlash/results/checkpoint_diagnostics_msd_d3_d5_20261216/shared) | [bao_cao.md](file:///home/hust/Phuc/VDFlash/markdown/Baocao_MSD_d3_3B_20261216/bao_cao.md) |
| `msd_d5` | 5L | `mrope` | `depth=5, top_k=10, max=59` | 48000 | [shared](file:///home/hust/Phuc/VDFlash/results/checkpoint_diagnostics_msd_d3_d5_20261216/shared) | [bao_cao.md](file:///home/hust/Phuc/VDFlash/markdown/Baocao_MSD_d5_3B_20261216/bao_cao.md) |

> [!WARNING]
> **Lưu ý công bằng phần cứng (Hardware Caveat)**: `msd_d3` và `msd_d5` chạy **Shared-AR** trên cùng một GPU tại mỗi budget (nên đối chứng `D5 − D3` hoàn toàn paired trên cả `τ` lẫn `DSR/ESR`). Ngược lại, `msd_d1` trước đó chạy `400/3K` trên `RTX A4000` và `13K/25K/heldout` trên `NVIDIA L4`. Mọi so sánh tốc độ (`ESR/DSR`) giữa `d1` và `d3/d5` phải đọc kèm cột GPU; riêng `τ_proposal`, `τ_effective`, `Parity`, `Draft KV`, `Group 1B`, `Group 2`, và chất lượng `Group 3` là **bất biến phần cứng**.

## 2. Group 1A (SDPA 400–25K) & Group 1A-FA (`vdflash_fa` 13K/25K)

![Fig1: Depth Tau & Speedup Sweep](file:///home/hust/Phuc/VDFlash/markdown/Baocao_Tong_Hop_MSD_Depth1_3_5_20261216/figures/Fig1_depth_tau_speedup_sweep.png)

| Backend | Budget | Checkpoint | GPU | `τ_eff (Full)` | `τ_eff (Cut)` | `DSR (Full)` | `DSR (Cut)` | `ESR (Full)` | `KV Full (MiB)` |
| --- | ---: | --- | --- | :---: | :---: | :---: | :---: | :---: | ---: |
| `sdpa` | 400 | `msd_d1` | RTX A4000 | 3.273 [3.154, 3.406] | 3.746 [3.626, 3.878] | 1.459x [1.409, 1.518] | 1.658x [1.602, 1.716] | 1.399x [1.361, 1.443] | 0.54 |
| `sdpa` | 400 | `msd_d3` | RTX A4000 | 1.131 [1.120, 1.140] | 1.151 [1.140, 1.163] | 0.446x [0.435, 0.459] | 0.461x [0.449, 0.475] | 0.470x [0.459, 0.485] | 1.64 |
| `sdpa` | 400 | `msd_d5` | RTX A4000 | 1.195 [1.181, 1.209] | 1.175 [1.164, 1.186] | 0.424x [0.413, 0.438] | 0.422x [0.411, 0.435] | 0.448x [0.436, 0.463] | 2.72 |
| `sdpa` | 3000 | `msd_d1` | RTX A4000 | 2.281 [2.247, 2.317] | 3.533 [3.458, 3.619] | 0.826x [0.813, 0.839] | 1.322x [1.294, 1.354] | 0.874x [0.865, 0.883] | 3.18 |
| `sdpa` | 3000 | `msd_d3` | RTX A4000 | 1.122 [1.112, 1.132] | 1.138 [1.127, 1.149] | 0.339x [0.336, 0.342] | 0.374x [0.370, 0.378] | 0.454x [0.450, 0.458] | 9.52 |
| `sdpa` | 3000 | `msd_d5` | RTX A4000 | 1.197 [1.183, 1.213] | 1.166 [1.155, 1.179] | 0.321x [0.315, 0.326] | 0.354x [0.349, 0.359] | 0.434x [0.428, 0.440] | 15.87 |
| `sdpa` | 13000 | `msd_d1` | L4 | 1.659 [1.634, 1.685] | 3.349 [3.281, 3.422] | 0.519x [0.509, 0.530] | 1.099x [1.074, 1.128] | 0.707x [0.700, 0.715] | 13.22 |
| `sdpa` | 13000 | `msd_d3` | RTX 3090 | 1.121 [1.112, 1.130] | 1.143 [1.134, 1.152] | 0.163x [0.162, 0.165] | 0.205x [0.203, 0.207] | 0.365x [0.363, 0.367] | 39.65 |
| `sdpa` | 13000 | `msd_d5` | RTX 3090 | 1.189 [1.178, 1.199] | 1.170 [1.160, 1.181] | 0.148x [0.146, 0.150] | 0.200x [0.198, 0.202] | 0.338x [0.336, 0.341] | 66.08 |
| `sdpa` | 25000 | `msd_d1` | L4 | 1.550 [1.532, 1.567] | 3.353 [3.282, 3.419] | 0.342x [0.338, 0.346] | 0.795x [0.776, 0.813] | 0.645x [0.641, 0.650] | 24.27 |
| `sdpa` | 25000 | `msd_d3` | RTX 3090 | 1.114 [1.105, 1.124] | 1.127 [1.117, 1.137] | 0.117x [0.116, 0.118] | 0.154x [0.152, 0.157] | 0.371x [0.369, 0.374] | 72.80 |
| `sdpa` | 25000 | `msd_d5` | RTX 3090 | 1.183 [1.170, 1.196] | 1.158 [1.145, 1.171] | 0.105x [0.104, 0.107] | 0.154x [0.152, 0.156] | 0.344x [0.341, 0.347] | 121.33 |
| `fa` | 13000 | `msd_d1` | L4 | 1.664 [1.638, 1.693] | 3.366 [3.288, 3.453] | 0.618x [0.608, 0.629] | 1.301x [1.268, 1.336] | 0.788x [0.781, 0.795] | 13.22 |
| `fa` | 13000 | `msd_d3` | RTX A4000 | 1.122 [1.112, 1.132] | 1.147 [1.137, 1.157] | 0.300x [0.298, 0.303] | 0.438x [0.434, 0.442] | 0.589x [0.584, 0.594] | 39.65 |
| `fa` | 13000 | `msd_d5` | RTX A4000 | 1.190 [1.178, 1.202] | 1.174 [1.162, 1.186] | 0.246x [0.244, 0.249] | 0.408x [0.405, 0.413] | 0.524x [0.519, 0.528] | 66.08 |
| `fa` | 25000 | `msd_d1` | L4 | 1.555 [1.539, 1.571] | 3.384 [3.322, 3.449] | 0.543x [0.535, 0.551] | 1.306x [1.280, 1.332] | 0.809x [0.805, 0.813] | 24.27 |
| `fa` | 25000 | `msd_d3` | RTX 3090 | 1.119 [1.110, 1.127] | 1.133 [1.122, 1.143] | 0.209x [0.207, 0.211] | 0.364x [0.360, 0.368] | 0.546x [0.543, 0.548] | 72.80 |
| `fa` | 25000 | `msd_d5` | RTX 3090 | 1.185 [1.174, 1.197] | 1.160 [1.148, 1.172] | 0.167x [0.165, 0.170] | 0.348x [0.344, 0.352] | 0.478x [0.475, 0.481] | 121.33 |

## 3. Đối Chứng Ghép Cặp (`D5 − D3` & `Cut − Full`)

![Fig2: Paired D5 minus D3](file:///home/hust/Phuc/VDFlash/markdown/Baocao_Tong_Hop_MSD_Depth1_3_5_20261216/figures/Fig2_depth_paired_d5_minus_d3.png)

| Dataset | Budget | GPU | Contrast | `Δτ_effective` (95% CI) | `ΔDSR` (95% CI) | `ΔESR` (95% CI) |
| --- | ---: | --- | --- | :---: | :---: | :---: |
| `mvbench` | heldout | RTX A4000 | `D5_Cut - D3_Cut` | 0.008 [0.004, 0.012] | -0.035x [-0.036, -0.034] | -0.017x [-0.019, -0.015] |
| `mvbench` | heldout | RTX A4000 | `D5_Full - D3_Full` | 0.022 [0.016, 0.028] | -0.050x [-0.051, -0.049] | -0.023x [-0.025, -0.021] |
| `vdc_fa` | 13000 | RTX A4000 | `D5_Cut - D3_Cut` | 0.027 [0.018, 0.037] | -0.030x [-0.034, -0.026] | -0.025x [-0.028, -0.022] |
| `vdc_fa` | 13000 | RTX A4000 | `D5_Full - D3_Full` | 0.068 [0.056, 0.080] | -0.054x [-0.056, -0.051] | -0.065x [-0.068, -0.062] |
| `vdc_fa` | 25000 | RTX 3090 | `D5_Cut - D3_Cut` | 0.028 [0.022, 0.034] | -0.016x [-0.019, -0.014] | -0.014x [-0.016, -0.012] |
| `vdc_fa` | 25000 | RTX 3090 | `D5_Full - D3_Full` | 0.066 [0.058, 0.075] | -0.042x [-0.043, -0.040] | -0.068x [-0.070, -0.065] |
| `vdc_sdpa` | 13000 | RTX 3090 | `D5_Cut - D3_Cut` | 0.027 [0.019, 0.035] | -0.005x [-0.006, -0.003] | -0.007x [-0.010, -0.005] |
| `vdc_sdpa` | 13000 | RTX 3090 | `D5_Full - D3_Full` | 0.068 [0.057, 0.078] | -0.015x [-0.017, -0.014] | -0.026x [-0.029, -0.024] |
| `vdc_sdpa` | 13000 | RTX 3090 | `D5_Zero - D3_Zero` | 0.017 [0.006, 0.028] | -0.022x [-0.023, -0.020] | -0.038x [-0.040, -0.035] |
| `vdc_sdpa` | 25000 | RTX 3090 | `D5_Cut - D3_Cut` | 0.031 [0.023, 0.039] | -0.000x [-0.002, 0.002] | -0.001x [-0.004, 0.003] |
| `vdc_sdpa` | 25000 | RTX 3090 | `D5_Full - D3_Full` | 0.069 [0.060, 0.078] | -0.012x [-0.013, -0.011] | -0.027x [-0.029, -0.025] |
| `vdc_sdpa` | 25000 | RTX 3090 | `D5_Zero - D3_Zero` | 0.018 [0.008, 0.027] | -0.017x [-0.018, -0.016] | -0.039x [-0.042, -0.037] |
| `vdc_sdpa` | 3000 | RTX A4000 | `D5_Cut - D3_Cut` | 0.029 [0.020, 0.038] | -0.020x [-0.024, -0.017] | -0.021x [-0.024, -0.017] |
| `vdc_sdpa` | 3000 | RTX A4000 | `D5_Full - D3_Full` | 0.075 [0.063, 0.088] | -0.019x [-0.023, -0.014] | -0.020x [-0.025, -0.015] |
| `vdc_sdpa` | 3000 | RTX A4000 | `D5_Zero - D3_Zero` | 0.042 [0.030, 0.053] | -0.028x [-0.032, -0.024] | -0.031x [-0.035, -0.026] |
| `vdc_sdpa` | 400 | RTX A4000 | `D5_Cut - D3_Cut` | 0.024 [0.011, 0.036] | -0.039x [-0.044, -0.033] | -0.040x [-0.046, -0.034] |
| `vdc_sdpa` | 400 | RTX A4000 | `D5_Full - D3_Full` | 0.065 [0.053, 0.077] | -0.022x [-0.027, -0.017] | -0.022x [-0.027, -0.017] |
| `vdc_sdpa` | 400 | RTX A4000 | `D5_Zero - D3_Zero` | 0.017 [0.003, 0.030] | -0.041x [-0.047, -0.034] | -0.041x [-0.047, -0.034] |
| `videochair` | heldout | RTX A4000 | `D5_Cut - D3_Cut` | 0.047 [0.040, 0.054] | -0.018x [-0.023, -0.013] | -0.020x [-0.024, -0.014] |
| `videochair` | heldout | RTX A4000 | `D5_Full - D3_Full` | 0.077 [0.069, 0.086] | -0.020x [-0.026, -0.015] | -0.021x [-0.027, -0.015] |
| `vidhalluc` | heldout | RTX A4000 | `D5_Cut - D3_Cut` | 0.018 [0.011, 0.028] | -0.031x [-0.033, -0.027] | -0.022x [-0.027, -0.017] |
| `vidhalluc` | heldout | RTX A4000 | `D5_Full - D3_Full` | 0.073 [0.053, 0.095] | -0.031x [-0.036, -0.025] | -0.028x [-0.033, -0.023] |

## 4. Cơ Chế Attention Đa Tầng (Group 1B) & Prefix Replay (Group 2)

![Fig3: Attention Mechanisms](file:///home/hust/Phuc/VDFlash/markdown/Baocao_Tong_Hop_MSD_Depth1_3_5_20261216/figures/Fig3_depth_attention_mechanisms.png)

![Fig4: Replay and Slots](file:///home/hust/Phuc/VDFlash/markdown/Baocao_Tong_Hop_MSD_Depth1_3_5_20261216/figures/Fig4_depth_replay_and_slots.png)

| Checkpoint | Budget | `Visual Mass Full` | `Visual Mass Cut` | `Replay Hit@1 Full` | `Replay Hit@1 Cut` | `ΔHit@1 (Cut−Full)` | `JSD (bits)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `msd_d1` | 400 | 17.13% | 0.00% | 43.62% | 52.62% | 9.01% | 0.1616 |
| `msd_d3` | 400 | 43.47% | 0.00% | 0.60% | 0.54% | -0.05% | 0.5814 |
| `msd_d5` | 400 | 26.12% | 0.00% | 1.39% | 0.77% | -0.63% | 0.4106 |
| `msd_d1` | 3000 | 41.35% | 0.00% | 20.56% | 48.81% | 28.25% | 0.5564 |
| `msd_d3` | 3000 | 54.46% | 0.00% | 0.54% | 0.69% | 0.15% | 0.6283 |
| `msd_d5` | 3000 | 32.11% | 0.00% | 1.34% | 0.61% | -0.73% | 0.4714 |
| `msd_d1` | 13000 | 66.77% | 0.00% | 8.98% | 46.15% | 37.17% | 0.7963 |
| `msd_d3` | 13000 | 63.58% | 0.00% | 0.44% | 0.60% | 0.16% | 0.6606 |
| `msd_d5` | 13000 | 37.26% | 0.00% | 1.62% | 0.60% | -1.02% | 0.4679 |
| `msd_d1` | 25000 | 75.24% | 0.00% | 6.09% | 46.29% | 40.21% | 0.8516 |
| `msd_d3` | 25000 | 64.97% | 0.00% | 0.43% | 0.65% | 0.23% | 0.6712 |
| `msd_d5` | 25000 | 38.55% | 0.00% | 1.33% | 0.50% | -0.83% | 0.4881 |

## 5. Held-Out Benchmarks (Group 3: VideoChair, VidHalluc, MVBench)

![Fig5: Heldout Quality & Acceptance](file:///home/hust/Phuc/VDFlash/markdown/Baocao_Tong_Hop_MSD_Depth1_3_5_20261216/figures/Fig5_depth_heldout_quality.png)

| Dataset | Checkpoint | GPU | Arm | `N` | `τ_eff` | `DSR` | `Parity` | `AR Quality` | `Spec Quality` | `ΔQuality` |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `videochair` | `msd_d1` | L4 | `Full` | 100 | 2.465 | 1.146x | 27.0% | 0.160 | 0.157 | -0.003 (gt_object_recall) |
| `videochair` | `msd_d1` | L4 | `Cut` | 100 | 3.654 | 1.682x | 27.0% | 0.160 | 0.156 | -0.004 (gt_object_recall) |
| `videochair` | `msd_d3` | RTX A4000 | `Full` | 100 | 1.127 | 0.392x | 24.0% | 0.160 | 0.153 | -0.007 (gt_object_recall) |
| `videochair` | `msd_d3` | RTX A4000 | `Cut` | 100 | 1.130 | 0.416x | 28.0% | 0.160 | 0.154 | -0.006 (gt_object_recall) |
| `videochair` | `msd_d5` | RTX A4000 | `Full` | 100 | 1.205 | 0.372x | 23.0% | 0.160 | 0.154 | -0.006 (gt_object_recall) |
| `videochair` | `msd_d5` | RTX A4000 | `Cut` | 100 | 1.177 | 0.398x | 22.0% | 0.160 | 0.154 | -0.006 (gt_object_recall) |
| `vidhalluc` | `msd_d1` | L4 | `Full` | 100 | 2.757 | 1.027x | 91.0% | 0.800 | 0.800 | 0.000 (accuracy) |
| `vidhalluc` | `msd_d1` | L4 | `Cut` | 100 | 4.228 | 1.367x | 94.0% | 0.800 | 0.800 | 0.000 (accuracy) |
| `vidhalluc` | `msd_d3` | RTX A4000 | `Full` | 100 | 1.138 | 0.347x | 95.0% | 0.810 | 0.810 | 0.000 (accuracy) |
| `vidhalluc` | `msd_d3` | RTX A4000 | `Cut` | 100 | 1.136 | 0.388x | 94.0% | 0.810 | 0.810 | 0.000 (accuracy) |
| `vidhalluc` | `msd_d5` | RTX A4000 | `Full` | 100 | 1.210 | 0.316x | 94.0% | 0.810 | 0.810 | 0.000 (accuracy) |
| `vidhalluc` | `msd_d5` | RTX A4000 | `Cut` | 100 | 1.154 | 0.357x | 94.0% | 0.810 | 0.810 | 0.000 (accuracy) |
| `mvbench` | `msd_d1` | L4 | `Full` | 500 | 1.715 | 0.625x | 100.0% | 0.636 | 0.636 | 0.000 (accuracy) |
| `mvbench` | `msd_d1` | L4 | `Cut` | 500 | 2.616 | 0.856x | 100.0% | 0.636 | 0.636 | 0.000 (accuracy) |
| `mvbench` | `msd_d3` | RTX A4000 | `Full` | 500 | 1.040 | 0.286x | 100.0% | 0.642 | 0.642 | 0.000 (accuracy) |
| `mvbench` | `msd_d3` | RTX A4000 | `Cut` | 500 | 1.036 | 0.377x | 100.0% | 0.642 | 0.642 | 0.000 (accuracy) |
| `mvbench` | `msd_d5` | RTX A4000 | `Full` | 500 | 1.062 | 0.236x | 100.0% | 0.642 | 0.642 | 0.000 (accuracy) |
| `mvbench` | `msd_d5` | RTX A4000 | `Cut` | 500 | 1.044 | 0.342x | 100.0% | 0.642 | 0.642 | 0.000 (accuracy) |

## 6. Đối Soát Pháp Y Với Báo Cáo Cũ (`6_10_26/BAO_CAO_SO_SANH_DEPTH_3_VS_DEPTH_5.pdf`)

| Hạng mục | Báo cáo cũ (06/10/2026) | Thực đo chuẩn hóa (Template 2026-12-16) | Nguyên nhân sai lệch |
| --- | --- | --- | --- |
| **Depth 3 `τ_effective` (VDC 25K Full)** | `τ = 0.000`, rơi 100% fallback (`延迟`/`用电`) | `1.114` (Full) | Code eval cũ dùng KV length sai + mất 1D/M-RoPE alignment & fallback bug |
| **Depth 3 Speedup (VDC)** | `5.09x` dù `τ = 0.000` | `DSR = 0.117x` (SDPA RTX 3090) | Báo cáo cũ mâu thuẫn vật lý: `τ=0` không thể nhanh gấp 5x nếu thực sự verify AR |
| **Depth 5 `τ_effective` (VDC 25K Full)** | `τ = 0.379` (VDC), `0.384` (VidHalluc) | `1.183` (Full) | Tree spec M-RoPE đúng + `training_state.pt` đúng khôi phục tỷ lệ accept thật của checkpoint |
| **Depth 1 baseline `τ_effective` (VDC 25K Full)** | Ước lượng `τ ≈ 0.15–0.20` | `1.550` (Full) | `msd_d1` được train đúng EAGLE-shift (1D RoPE) nên vượt xa cả `d3` lẫn `d5` |
| **Vì sao `d3`/`d5` vẫn thua `d1`** | Khẳng định `d5` là *Sweet Spot* | `d1` > `d5` > `d3` về `τ_eff` và `Hit@1` | Weight `d3`/`d5` bản thân bị lỗi shifted target alignment trong lúc train (`cos(h_t) ≈ 0.90–0.93`, chi tiết tại [BAO_CAO_LOI_ALIGNMENT_MSD_D3_D5_20261216.md](file:///home/hust/Phuc/VDFlash/markdown/BAO_CAO_LOI_ALIGNMENT_MSD_D3_D5_20261216.md)) |

## 7. Trạng Thái Bao Phủ Dữ Liệu

- Trạng thái tổng hợp: **`COMPLETE`**
- Missing cells: `[]`

