# Báo Cáo Khảo Sát & Chẩn Đoán Hành Vi Sparrow: Checkpoint `Sparrow-Smatched` (Qwen2.5-VL-3B, Phase 2 `step6372` (`sparrow-smatched` / `balanced` + IVSB L17 + Recursive-1))

> [!NOTE]
> **Lưu ý phạm vi & dữ liệu huấn luyện (`smatched`):** Báo cáo này tập trung duy nhất vào checkpoint **Sparrow-Smatched (Phase 2 `step6372`)** đối chiếu với `Target AR (Qwen2.5-VL-3B-Instruct)` qua các cấu hình ngữ cảnh visual (`Full 100%`, `Ret75/50/25/10%`, `Ret10_prefix`, `Zero`, `Cut 0%`). outputs-sparrow-dflash-3b Phase 2 (qwen25vl-3b-dflash-llava68k-sparrow-smatched-depth3, step6372) trains DFlash depth-3 on uniform layers [1, 9, 17, 25, 33] with dflash_sparrow=True, dflash_sparrow_ivsb=True (layer 17), and dflash_sparrow_recursive_steps=1 (weight=1.0). Archive did not bundle draft_config_phase2-sparrow-depth3.json; inference loads strict=True with configs/dflash_configs/balanced.json and identical target layers [1, 9, 17, 25, 33].

## 1. Scorecard 5 Tiêu Chí Hành Vi Sparrow Cho `Sparrow-Smatched`

| Tiêu chí | Tên | Kết luận |
| :--- | :--- | :---: |
| `C1_zero_visual_robustness` | Modality Decoupling (Cut ≈ Full) | **PASS** |
| `C2_visual_usage` | Visual Usage (Not Blindly Ignoring) | **PASS** |
| `C3_prefix_robustness` | Long-Context Prefix Robustness | **PARTIAL** |
| `C4_real_speedup_fa` | Real Speedup with vdflash_fa | **PASS** |
| `C5_heldout_generalization` | Held-Out Generalization & Quality | **PASS** |

## 2. Nhóm 1A: Hiệu Năng `Sparrow-Smatched` Trên `VDC50` Theo 4 Budget Visual (`sdpa`)

| Budget | Arm (`Sparrow-Smatched`) | N | `tau_proposal` (L_draft) | `tau_effective` (1+L_draft, 95% CI) | Parity vs AR | ESR (x) | DSR (x) | Draft KV (MiB) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 400 | `Smatched_Full` | 50 | 1.383 | 2.383 [2.314, 2.452] | 22.0% | 1.639 | 1.735 | 1.68 |
| 400 | `Smatched_Ret75` | 50 | 1.418 | 2.418 [2.343, 2.491] | 22.0% | 1.647 | 1.750 | 1.39 |
| 400 | `Smatched_Ret50` | 50 | 1.439 | 2.439 [2.363, 2.511] | 22.0% | 1.663 | 1.769 | 1.09 |
| 400 | `Smatched_Ret25` | 50 | 1.461 | 2.461 [2.383, 2.545] | 22.0% | 1.670 | 1.782 | 0.80 |
| 400 | `Smatched_Ret10` | 50 | 1.499 | 2.499 [2.417, 2.592] | 22.0% | 1.683 | 1.803 | 0.63 |
| 400 | `Smatched_Ret10_prefix` | 50 | 1.492 | 2.492 [2.405, 2.580] | 22.0% | 1.681 | 1.802 | 0.63 |
| 400 | `Smatched_Cut` | 50 | 1.490 | 2.490 [2.401, 2.576] | 22.0% | 1.684 | 1.800 | 0.51 |
| 3000 | `Smatched_Full` | 50 | 1.219 | 2.219 [2.154, 2.282] | 28.0% | 1.107 | 1.201 | 9.57 |
| 3000 | `Smatched_Ret75` | 50 | 1.259 | 2.259 [2.194, 2.324] | 28.0% | 1.123 | 1.224 | 7.31 |
| 3000 | `Smatched_Ret50` | 50 | 1.297 | 2.297 [2.228, 2.370] | 28.0% | 1.132 | 1.244 | 5.05 |
| 3000 | `Smatched_Ret25` | 50 | 1.333 | 2.333 [2.262, 2.405] | 28.0% | 1.146 | 1.268 | 2.79 |
| 3000 | `Smatched_Ret10` | 50 | 1.379 | 2.379 [2.308, 2.454] | 28.0% | 1.162 | 1.297 | 1.44 |
| 3000 | `Smatched_Ret10_prefix` | 50 | 1.346 | 2.346 [2.272, 2.416] | 28.0% | 1.152 | 1.280 | 1.44 |
| 3000 | `Smatched_Cut` | 50 | 1.377 | 2.377 [2.308, 2.451] | 28.0% | 1.162 | 1.298 | 0.54 |
| 13000 | `Smatched_Full` | 50 | 0.891 | 1.891 [1.842, 1.942] | 14.0% | 0.707 | 0.450 | 39.69 |
| 13000 | `Smatched_Ret75` | 50 | 0.979 | 1.979 [1.927, 2.031] | 14.0% | 0.723 | 0.471 | 29.90 |
| 13000 | `Smatched_Ret50` | 50 | 1.053 | 2.053 [2.002, 2.107] | 14.0% | 0.737 | 0.490 | 20.11 |
| 13000 | `Smatched_Ret25` | 50 | 1.153 | 2.153 [2.098, 2.204] | 14.0% | 0.756 | 0.514 | 10.33 |
| 13000 | `Smatched_Ret10` | 50 | 1.218 | 2.218 [2.161, 2.273] | 14.0% | 0.766 | 0.528 | 4.45 |
| 13000 | `Smatched_Cut` | 50 | 1.241 | 2.241 [2.181, 2.301] | 14.0% | 0.770 | 0.535 | 0.54 |
| 25000 | `Smatched_Full` | 50 | 0.752 | 1.752 [1.705, 1.799] | 20.0% | 0.653 | 0.297 | 72.84 |
| 25000 | `Smatched_Ret75` | 50 | 0.873 | 1.873 [1.826, 1.920] | 20.0% | 0.673 | 0.317 | 54.76 |
| 25000 | `Smatched_Ret50` | 50 | 0.989 | 1.989 [1.941, 2.035] | 20.0% | 0.694 | 0.338 | 36.68 |
| 25000 | `Smatched_Ret25` | 50 | 1.111 | 2.111 [2.066, 2.156] | 20.0% | 0.713 | 0.359 | 18.61 |
| 25000 | `Smatched_Ret10` | 50 | 1.215 | 2.215 [2.162, 2.273] | 20.0% | 0.727 | 0.375 | 7.77 |
| 25000 | `Smatched_Cut` | 50 | 1.245 | 2.245 [2.180, 2.309] | 20.0% | 0.731 | 0.380 | 0.53 |

### Paired Contrasts Nội Tại Của `Sparrow-Smatched` Trên `VDC50` (`Δτ_effective`, 95% CI)

| Budget | `Smatched_Cut - Smatched_Full` | `Smatched_Ret10 - Smatched_Full` | `Smatched_Ret10 - Smatched_Cut` | `Smatched_Ret10 - Prefix` |
| :---: | :---: | :---: | :---: | :---: |
| 400 | 0.107 [0.056, 0.163] | 0.116 [0.063, 0.174] | 0.009 [-0.016, 0.036] | 0.007 [-0.012, 0.026] |
| 3000 | 0.158 [0.119, 0.199] | 0.160 [0.119, 0.200] | 0.001 [-0.025, 0.026] | 0.033 [0.007, 0.057] |
| 13000 | 0.350 [0.295, 0.404] | 0.326 [0.279, 0.376] | -0.024 [-0.049, 0.003] | N/A |
| 25000 | 0.493 [0.414, 0.572] | 0.462 [0.394, 0.531] | -0.030 [-0.068, 0.008] | N/A |

## 3. Nhóm 1A-FA: Speedup Thực Tế Của `Sparrow-Smatched` Với `vdflash_fa` (`13K` & `25K`)

| Budget | Arm (`Sparrow-Smatched`) | `tau_effective` | ESR (x) | DSR (x) | Draft Forward (ms) | Draft KV (MiB) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 13000 | `Smatched_Full` | 1.907 [1.851, 1.964] | 0.996 [0.986, 1.006] | 1.000 [0.971, 1.028] | 214.5 | 39.69 |
| 13000 | `Smatched_Ret10` | 2.231 [2.178, 2.289] | 1.050 [1.042, 1.058] | 1.177 [1.152, 1.204] | 149.4 | 4.45 |
| 13000 | `Smatched_Cut` | 2.247 [2.184, 2.314] | 1.051 [1.041, 1.061] | 1.186 [1.153, 1.217] | 145.4 | 0.54 |
| 25000 | `Smatched_Full` | 1.773 [1.717, 1.831] | 0.964 [0.956, 0.972] | 0.867 [0.839, 0.894] | 274.5 | 72.84 |
| 25000 | `Smatched_Ret10` | 2.247 [2.184, 2.311] | 1.020 [1.015, 1.026] | 1.120 [1.090, 1.149] | 151.5 | 7.77 |
| 25000 | `Smatched_Cut` | 2.262 [2.203, 2.319] | 1.024 [1.019, 1.029] | 1.138 [1.110, 1.167] | 142.9 | 0.54 |

## 4. Nhóm 1B: Chẩn Đoán Cơ Chế `Sparrow-Smatched` — Value (`Zero`) vs Position (`Cut`) & Attention Theo Tầng

| Budget | `Zero - Full` (`Δτ_eff`) | `Cut - Full` (`Δτ_eff`) | `Zero - Cut` (Position Penalty) | `visual_mass` Full (L0 / L1 / L2) | `gen_target_hidden` (`Full -> Cut`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 400 | 0.112 [0.059, 0.173] | 0.107 [0.054, 0.162] | 0.005 [-0.014, 0.024] | 0.1495 (0.099 / 0.199 / 0.145) | 0.4288 -> 0.4968 |
| 3000 | 0.107 [0.070, 0.146] | 0.160 [0.122, 0.202] | -0.054 [-0.085, -0.022] | 0.3021 (0.206 / 0.396 / 0.309) | 0.3673 -> 0.5242 |
| 13000 | 0.202 [0.160, 0.244] | 0.296 [0.252, 0.338] | -0.094 [-0.129, -0.059] | 0.4550 (0.361 / 0.546 / 0.466) | 0.2817 -> 0.5336 |
| 25000 | 0.304 [0.228, 0.380] | 0.456 [0.388, 0.526] | -0.152 [-0.187, -0.116] | 0.5374 (0.431 / 0.616 / 0.573) | 0.2348 -> 0.5358 |

## 5. Nhóm 2: Fixed-Trajectory Distribution Replay Của `Sparrow-Smatched` (`200 Pairs`)

| Budget | `JSD(Full, Cut)` (bits) | `Top-1 Changed` | `Hit@1 Full` | `Hit@1 Cut` | `Δ Hit@1 (Cut - Full)` | `Δ Slot-1 Hit@1 (Cut - Full)` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 400 | 0.05561 [0.04597, 0.06700] | 26.69% | 0.2055 | 0.2100 | 0.0045 [0.0017, 0.0074] | 0.0169 [0.0070, 0.0274] |
| 3000 | 0.11259 [0.10452, 0.12051] | 42.13% | 0.1829 | 0.1974 | 0.0145 [0.0100, 0.0191] | 0.0296 [0.0181, 0.0413] |
| 13000 | 0.23856 [0.21954, 0.25746] | 58.60% | 0.1503 | 0.1877 | 0.0374 [0.0321, 0.0434] | 0.0812 [0.0606, 0.1021] |
| 25000 | 0.36026 [0.33331, 0.38852] | 69.55% | 0.1271 | 0.1861 | 0.0591 [0.0518, 0.0668] | 0.1306 [0.1056, 0.1559] |

## 6. Nhóm 3: Tổng Quát Hóa Của `Sparrow-Smatched` Trên Held-Out Benchmarks (vs `Target AR`)

| Dataset | Arm (`Sparrow-Smatched`) | N | `tau_effective` | ESR (x) | Parity vs AR | Chất lượng tác vụ (vs Target AR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| videochair | `Smatched_Full` | 100 | 2.276 [2.221, 2.333] | 1.281 [1.253, 1.309] | 22.0% | ROUGE-L 0.142 (AR 0.145), GT-Obj 0.162 (AR 0.160) |
| videochair | `Smatched_Ret10` | 100 | 2.477 [2.411, 2.548] | 1.356 [1.324, 1.387] | 22.0% | ROUGE-L 0.142 (AR 0.145), GT-Obj 0.162 (AR 0.160) |
| videochair | `Smatched_Cut` | 100 | 2.459 [2.391, 2.529] | 1.353 [1.321, 1.384] | 22.0% | ROUGE-L 0.142 (AR 0.145), GT-Obj 0.162 (AR 0.160) |
| vidhalluc | `Smatched_Full` | 100 | 1.867 [1.761, 1.975] | 0.996 [0.985, 1.007] | 94.0% | Acc 80.0% (AR 80.0%) |
| vidhalluc | `Smatched_Ret10` | 100 | 2.095 [1.997, 2.207] | 1.021 [1.008, 1.034] | 94.0% | Acc 80.0% (AR 80.0%) |
| vidhalluc | `Smatched_Cut` | 100 | 2.114 [2.011, 2.222] | 1.019 [1.006, 1.033] | 94.0% | Acc 80.0% (AR 80.0%) |
| mvbench | `Smatched_Full` | 500 | 1.712 [1.638, 1.792] | 0.996 [0.989, 1.003] | 100.0% | Acc 64.2% (AR 64.2%) |
| mvbench | `Smatched_Ret10` | 500 | 1.726 [1.651, 1.800] | 1.008 [1.002, 1.013] | 100.0% | Acc 64.2% (AR 64.2%) |
| mvbench | `Smatched_Cut` | 500 | 1.815 [1.735, 1.890] | 1.009 [1.003, 1.015] | 100.0% | Acc 64.2% (AR 64.2%) |

## 7. Kết Luận Hành Vi `Sparrow-Smatched` (`step6372`)

- **Đạt chuẩn kháng `Visual Cut` (Modality Decoupling):** Cắt 100% visual tokens (`Smatched_Cut`) không làm sụp đổ $\tau_{\text{eff}}$ ở bất kỳ budget nào (`400 → 25K`), đồng thời tăng rõ rệt ở `13K` (`+0.350`) và `25K` (`+0.493`) cùng trên held-out (`VideoChair/VidHalluc/MVBench`).
- **Hành vi ở trạng thái `Full 100%` khi visual rất dài (`13K–25K`):** `Smatched_Full` suy giảm từ `2.383` (`400`) xuống `1.752` (`25K`), với `visual_mass` đạt `53.7%`, `Zero - Full = +0.304` và `Zero - Cut = -0.152` tại `25K`.
- **Sweet Spot thực thi của `Sparrow-Smatched`:** Khi dùng `10%` retention (`Smatched_Ret10 = 2.215` ở `25K`) hoặc `0%` (`Smatched_Cut = 2.245`), `Sparrow-Smatched` giữ chất lượng tác vụ tương đương `Target AR`, giảm mạnh Draft KV (`72.84 -> 7.77 / 0.53 MiB`), và đạt `ESR = 1.020x` (`Smatched_Ret10`) / `1.024x` (`Smatched_Cut`) dưới `vdflash_fa` tại `25K`.

## 8. Hình Minh Họa (`Sparrow-Smatched`)

![fig1_visual_cut_and_value_vs_position](figures/fig1_visual_cut_and_value_vs_position.png)

![fig2_retention_sweep_curves](figures/fig2_retention_sweep_curves.png)

![fig3_attention_dilution_by_layer](figures/fig3_attention_dilution_by_layer.png)

![fig4_speedup_latency_and_kv](figures/fig4_speedup_latency_and_kv.png)

![fig5_replay_jsd_and_slot_hazard](figures/fig5_replay_jsd_and_slot_hazard.png)

![fig6_heldout_and_sparrow_scorecard](figures/fig6_heldout_and_sparrow_scorecard.png)

