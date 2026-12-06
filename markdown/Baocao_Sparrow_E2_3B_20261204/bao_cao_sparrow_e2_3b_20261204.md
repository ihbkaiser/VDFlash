# Báo Cáo Khảo Sát & Chẩn Đoán Hành Vi Sparrow: Checkpoint `Sparrow-E2` (Qwen2.5-VL-3B, Phase 2 `step6372`)

> [!NOTE]
> **Lưu ý phạm vi & dữ liệu huấn luyện (`sparrow-version2`):** Báo cáo này tập trung duy nhất vào checkpoint **Sparrow-E2 (Phase 2 `step6372`)** đối chiếu với `Target AR (Qwen2.5-VL-3B-Instruct)` qua các cấu hình ngữ cảnh visual (`Full 100%`, `Ret75/50/25/10%`, `Ret10_prefix`, `Zero`, `Cut 0%`). sparrow-version2 Phase 2 (step6372) ran with SKIP_PREFLIGHT=1 and SPECFORGE_LLAVA_PROMPT_PROFILE=legacy on llava_dflash_68k_clean_3b.jsonl (short legacy captions) because preflight_llava_caption.py hardcodes Qwen2.5-VL-7B-Instruct and >=1000 words.

## 1. Scorecard 5 Tiêu Chí Hành Vi Sparrow Cho `Sparrow-E2`

| Tiêu chí                    | Tên                                |    Kết luận    |
| :---------------------------- | :---------------------------------- | :---------------: |
| `C1_zero_visual_robustness` | Modality Decoupling (Cut ≈ Full)   |  **PASS**  |
| `C2_visual_usage`           | Visual Usage (Not Blindly Ignoring) |  **PASS**  |
| `C3_prefix_robustness`      | Long-Context Prefix Robustness      | **PARTIAL** |
| `C4_real_speedup_fa`        | Real Speedup with vdflash_fa        |  **PASS**  |
| `C5_heldout_generalization` | Held-Out Generalization & Quality   |  **PASS**  |

## 2. Nhóm 1A: Hiệu Năng `Sparrow-E2` Trên `VDC50` Theo 4 Budget Visual (`sdpa`)

| Budget | Arm (`Sparrow-E2`) | N | `tau_proposal` (L_draft) | `tau_effective` (1+L_draft, 95% CI) | Parity vs AR | ESR (x) | DSR (x) | Draft KV (MiB) |
| :----: | :------------------- | :-: | :------------------------: | :-----------------------------------: | :----------: | :-----: | :-----: | :------------: |
|  400  | `E2_Full`          | 50 |           1.495           |         2.495 [2.408, 2.595]         |    22.0%    |  1.645  |  1.756  |      1.68      |
|  400  | `E2_Ret75`         | 50 |           1.501           |         2.501 [2.408, 2.602]         |    22.0%    |  1.647  |  1.777  |      1.39      |
|  400  | `E2_Ret50`         | 50 |           1.495           |         2.495 [2.403, 2.592]         |    22.0%    |  1.649  |  1.770  |      1.10      |
|  400  | `E2_Ret25`         | 50 |           1.495           |         2.495 [2.401, 2.607]         |    22.0%    |  1.653  |  1.772  |      0.80      |
|  400  | `E2_Ret10`         | 50 |           1.498           |         2.498 [2.405, 2.605]         |    22.0%    |  1.637  |  1.759  |      0.63      |
|  400  | `E2_Ret10_prefix`  | 50 |           1.500           |         2.500 [2.402, 2.607]         |    22.0%    |  1.645  |  1.768  |      0.63      |
|  400  | `E2_Cut`           | 50 |           1.491           |         2.491 [2.398, 2.595]         |    22.0%    |  1.647  |  1.770  |      0.51      |
|  3000  | `E2_Full`          | 50 |           1.392           |         2.392 [2.315, 2.465]         |    28.0%    |  1.117  |  1.221  |      9.57      |
|  3000  | `E2_Ret75`         | 50 |           1.398           |         2.398 [2.324, 2.473]         |    28.0%    |  1.119  |  1.227  |      7.31      |
|  3000  | `E2_Ret50`         | 50 |           1.400           |         2.400 [2.326, 2.475]         |    28.0%    |  1.122  |  1.234  |      5.05      |
|  3000  | `E2_Ret25`         | 50 |           1.400           |         2.400 [2.326, 2.474]         |    28.0%    |  1.122  |  1.233  |      2.79      |
|  3000  | `E2_Ret10`         | 50 |           1.409           |         2.409 [2.333, 2.486]         |    28.0%    |  1.126  |  1.238  |      1.44      |
|  3000  | `E2_Ret10_prefix`  | 50 |           1.405           |         2.405 [2.331, 2.477]         |    28.0%    |  1.122  |  1.235  |      1.44      |
|  3000  | `E2_Cut`           | 50 |           1.417           |         2.417 [2.347, 2.492]         |    28.0%    |  1.125  |  1.243  |      0.54      |
| 13000 | `E2_Full`          | 50 |           1.178           |         2.178 [2.119, 2.239]         |    14.0%    |  0.746  |  0.504  |     39.69     |
| 13000 | `E2_Ret75`         | 50 |           1.209           |         2.209 [2.145, 2.272]         |    14.0%    |  0.752  |  0.513  |     29.90     |
| 13000 | `E2_Ret50`         | 50 |           1.248           |         2.248 [2.182, 2.314]         |    14.0%    |  0.758  |  0.522  |     20.11     |
| 13000 | `E2_Ret25`         | 50 |           1.264           |         2.264 [2.205, 2.322]         |    14.0%    |  0.763  |  0.528  |     10.33     |
| 13000 | `E2_Ret10`         | 50 |           1.251           |         2.251 [2.191, 2.307]         |    14.0%    |  0.763  |  0.527  |      4.45      |
| 13000 | `E2_Cut`           | 50 |           1.249           |         2.249 [2.192, 2.310]         |    14.0%    |  0.762  |  0.527  |      0.54      |
| 25000 | `E2_Full`          | 50 |           1.091           |         2.091 [2.037, 2.148]         |    20.0%    |  0.695  |  0.338  |     72.84     |
| 25000 | `E2_Ret75`         | 50 |           1.134           |         2.134 [2.081, 2.188]         |    20.0%    |  0.702  |  0.347  |     54.76     |
| 25000 | `E2_Ret50`         | 50 |           1.175           |         2.175 [2.125, 2.225]         |    20.0%    |  0.709  |  0.355  |     36.69     |
| 25000 | `E2_Ret25`         | 50 |           1.223           |         2.223 [2.169, 2.278]         |    20.0%    |  0.717  |  0.363  |     18.61     |
| 25000 | `E2_Ret10`         | 50 |           1.253           |         2.253 [2.191, 2.324]         |    20.0%    |  0.721  |  0.369  |      7.77      |
| 25000 | `E2_Cut`           | 50 |           1.245           |         2.245 [2.180, 2.308]         |    20.0%    |  0.722  |  0.369  |      0.53      |

### Paired Contrasts Nội Tại Của `Sparrow-E2` Trên `VDC50` (`Δτ_effective`, 95% CI)

| Budget |  `E2_Cut - E2_Full`  | `E2_Ret10 - E2_Full` | `E2_Ret10 - E2_Cut` | `E2_Ret10 - Prefix` |
| :----: | :--------------------: | :--------------------: | :--------------------: | :--------------------: |
|  400  | -0.004 [-0.023, 0.017] | 0.003 [-0.013, 0.018] | 0.007 [-0.007, 0.022] | -0.002 [-0.013, 0.010] |
|  3000  | 0.025 [-0.003, 0.056] | 0.016 [-0.009, 0.041] | -0.009 [-0.024, 0.007] | 0.003 [-0.007, 0.015] |
| 13000 |  0.071 [0.038, 0.101]  |  0.073 [0.043, 0.103]  | 0.002 [-0.020, 0.024] |          N/A          |
| 25000 |  0.153 [0.120, 0.187]  |  0.161 [0.126, 0.196]  | 0.008 [-0.012, 0.028] |          N/A          |

## 3. Nhóm 1A-FA: Speedup Thực Tế Của `Sparrow-E2` Với `vdflash_fa` (`13K` & `25K`)

| Budget | Arm (`Sparrow-E2`) |  `tau_effective`  |       ESR (x)       |       DSR (x)       | Draft Forward (ms) | Draft KV (MiB) |
| :----: | :------------------- | :------------------: | :------------------: | :------------------: | :----------------: | :------------: |
| 13000 | `E2_Full`          | 2.143 [2.080, 2.214] | 1.027 [1.017, 1.036] | 1.099 [1.066, 1.132] |       196.1       |     39.69     |
| 13000 | `E2_Ret10`         | 2.231 [2.173, 2.288] | 1.046 [1.037, 1.054] | 1.166 [1.138, 1.196] |       154.5       |      4.45      |
| 13000 | `E2_Cut`           | 2.252 [2.195, 2.309] | 1.048 [1.040, 1.057] | 1.177 [1.148, 1.205] |       150.2       |      0.54      |
| 25000 | `E2_Full`          | 2.089 [2.039, 2.142] | 0.998 [0.992, 1.004] | 1.012 [0.987, 1.038] |       232.1       |     72.84     |
| 25000 | `E2_Ret10`         | 2.271 [2.208, 2.340] | 1.018 [1.013, 1.023] | 1.117 [1.087, 1.148] |       153.1       |      7.77      |
| 25000 | `E2_Cut`           | 2.285 [2.221, 2.350] | 1.019 [1.013, 1.025] | 1.129 [1.096, 1.162] |       146.6       |      0.54      |

## 4. Nhóm 1B: Chẩn Đoán Cơ Chế `Sparrow-E2` — Value (`Zero`) vs Position (`Cut`) & Attention Theo Tầng

| Budget | `Zero - Full` (`Δτ_eff`) | `Cut - Full` (`Δτ_eff`) | `Zero - Cut` (Position Penalty) | `visual_mass` Full (L0 / L1 / L2) | `gen_target_hidden` (`Full -> Cut`) |
| :----: | :----------------------------: | :---------------------------: | :-------------------------------: | :---------------------------------: | :-------------------------------------: |
|  400  |     0.007 [-0.023, 0.034]     |     0.014 [-0.015, 0.038]     |      -0.008 [-0.024, 0.008]      |   0.0713 (0.056 / 0.100 / 0.061)   |            0.4772 -> 0.4951            |
|  3000  |     0.002 [-0.040, 0.041]     |     0.022 [-0.004, 0.049]     |      -0.021 [-0.046, 0.004]      |   0.1848 (0.191 / 0.223 / 0.139)   |            0.4710 -> 0.5258            |
| 13000 |      0.051 [0.025, 0.078]      |     0.094 [0.067, 0.121]     |      -0.043 [-0.064, -0.024]      |   0.3134 (0.340 / 0.365 / 0.232)   |            0.4260 -> 0.5391            |
| 25000 |      0.092 [0.061, 0.124]      |     0.156 [0.122, 0.191]     |      -0.064 [-0.091, -0.040]      |   0.3899 (0.400 / 0.473 / 0.294)   |            0.3915 -> 0.5432            |

## 5. Nhóm 2: Fixed-Trajectory Distribution Replay Của `Sparrow-E2` (`200 Pairs`)

| Budget | `JSD(Full, Cut)` (bits) | `Top-1 Changed` | `Hit@1 Full` | `Hit@1 Cut` | `Δ Hit@1 (Cut - Full)` | `Δ Slot-1 Hit@1 (Cut - Full)` |
| :----: | :------------------------: | :---------------: | :------------: | :-----------: | :-----------------------: | :------------------------------: |
|  400  | 0.00608 [0.00536, 0.00699] |      10.21%      |     0.2121     |    0.2114    | -0.0007 [-0.0027, 0.0014] |     0.0017 [-0.0025, 0.0059]     |
|  3000  | 0.02410 [0.02310, 0.02513] |      22.21%      |     0.1993     |    0.2027    |  0.0035 [0.0012, 0.0057]  |     0.0077 [0.0009, 0.0146]     |
| 13000 | 0.07289 [0.06935, 0.07642] |      36.74%      |     0.1774     |    0.1868    |  0.0094 [0.0064, 0.0121]  |     0.0281 [0.0167, 0.0398]     |
| 25000 | 0.11689 [0.11190, 0.12191] |      45.87%      |     0.1672     |    0.1844    |  0.0173 [0.0142, 0.0204]  |     0.0455 [0.0336, 0.0579]     |

## 6. Nhóm 3: Tổng Quát Hóa Của `Sparrow-E2` Trên Held-Out Benchmarks (vs `Target AR`)

| Dataset    | Arm (`Sparrow-E2`) |  N  |  `tau_effective`  |       ESR (x)       | Parity vs AR | Chất lượng tác vụ (vs Target AR)             |
| :--------- | :------------------- | :-: | :------------------: | :------------------: | :----------: | :------------------------------------------------ |
| videochair | `E2_Full`          | 100 | 2.436 [2.378, 2.506] | 1.305 [1.276, 1.334] |    22.0%    | ROUGE-L 0.142 (AR 0.145), GT-Obj 0.162 (AR 0.160) |
| videochair | `E2_Ret10`         | 100 | 2.457 [2.391, 2.531] | 1.307 [1.278, 1.337] |    22.0%    | ROUGE-L 0.142 (AR 0.145), GT-Obj 0.162 (AR 0.160) |
| videochair | `E2_Cut`           | 100 | 2.445 [2.380, 2.513] | 1.307 [1.279, 1.337] |    22.0%    | ROUGE-L 0.142 (AR 0.145), GT-Obj 0.162 (AR 0.160) |
| vidhalluc  | `E2_Full`          | 100 | 2.338 [2.172, 2.520] | 1.047 [1.031, 1.065] |    92.0%    | Acc 81.0% (AR 81.0%)                              |
| vidhalluc  | `E2_Ret10`         | 100 | 2.406 [2.225, 2.597] | 1.047 [1.032, 1.062] |    92.0%    | Acc 81.0% (AR 81.0%)                              |
| vidhalluc  | `E2_Cut`           | 100 | 2.364 [2.198, 2.546] | 1.047 [1.032, 1.062] |    92.0%    | Acc 81.0% (AR 81.0%)                              |
| mvbench    | `E2_Full`          | 500 | 1.979 [1.865, 2.096] | 0.999 [0.993, 1.005] |    100.0%    | Acc 64.2% (AR 64.2%)                              |
| mvbench    | `E2_Ret10`         | 500 | 2.167 [2.052, 2.278] | 1.003 [0.998, 1.009] |    100.0%    | Acc 64.2% (AR 64.2%)                              |
| mvbench    | `E2_Cut`           | 500 | 2.237 [2.127, 2.347] | 1.007 [1.001, 1.013] |    100.0%    | Acc 64.2% (AR 64.2%)                              |

## 7. Kết Luận Hành Vi `Sparrow-E2` (`step6372`)

- **Đạt chuẩn kháng `Visual Cut` (Modality Decoupling):** Cắt 100% visual tokens (`E2_Cut`) không làm sụp đổ $\tau_{\text{eff}}$ trên bất kỳ budget nào (`400 → 25K`), thậm chí giúp $\tau_{\text{eff}}$ tăng rõ ở `13K` (`+0.071`) và `25K` (`+0.153`) cùng trên held-out (`VideoChair/VidHalluc/MVBench`).
- **Điểm nghẽn ở trạng thái `Full 100%` khi visual rất dài (`13K–25K`):** `E2_Full` suy giảm từ `2.495` (`400`) xuống `2.091` (`25K`) do visual attention sink chiếm tới `~39%` tổng attention (`~47%` tại Layer 1) và cả nhiễu nội dung `fixed_mean` (`Zero - Full > 0`) lẫn hình phạt vị trí (`Zero - Cut < 0`).
- **Sweet Spot thực thi của `Sparrow-E2`:** Khi dùng `10%` retention (`E2_Ret10 = 2.253` ở `25K`) hoặc `0%` (`E2_Cut = 2.245`), `Sparrow-E2` vừa giữ chất lượng tác vụ tương đương `Target AR`, vừa giảm mạnh Draft KV (`72.84 -> 7.77 / 0.54 MiB`), và bật lên gia tốc thực dương dưới `vdflash_fa` ở cả `13K` lẫn `25K`.

## 8. Hình Minh Họa (`Sparrow-E2`)

![fig1_visual_cut_and_value_vs_position](figures/fig1_visual_cut_and_value_vs_position.png)

![fig2_retention_sweep_curves](figures/fig2_retention_sweep_curves.png)

![fig3_attention_dilution_by_layer](figures/fig3_attention_dilution_by_layer.png)

![fig4_speedup_latency_and_kv](figures/fig4_speedup_latency_and_kv.png)

![fig5_replay_jsd_and_slot_hazard](figures/fig5_replay_jsd_and_slot_hazard.png)

![fig6_heldout_and_sparrow_scorecard](figures/fig6_heldout_and_sparrow_scorecard.png)
