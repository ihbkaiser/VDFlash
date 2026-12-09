## 3. Nhóm 1A · Visual retention

Target nhận toàn bộ video ở mọi arm. Full và Zero giữ các vị trí visual, Zero đặt feature visual ở drafter về 0, còn Cut bỏ các vị trí đó. Ret10/25/50/75 dùng selector `temporal_spatial`. N nhận diện số ca đã audit, N τ đếm ca có vòng xác minh hợp lệ. ESR và DSR tính tỷ số AR/spec theo từng ca cùng lượt trước khi lấy trung bình. Các ô có ngoặc vuông mang CI bootstrap 95% từ hồ sơ từng mẫu lịch sử. Hình và bảng dùng trung bình theo mẫu cho cả hai τ. Với summary nén, τ proposal = τ effective − 1 do mỗi vòng hợp lệ có một target bonus token. Các tổng hợp nén giữ số trung bình toàn độ chính xác và thiếu CI từng arm. N τ và số visual token được đối chiếu từ toàn bộ ID và parity trong log. Số token giữ của lượt nén được tính từ số token ở log và quy tắc làm tròn lên của selector.

[Bảng nguồn, GPU, N theo metric và SHA-256](tables/campaign_timing_summary.csv) · [Các contrast và phạm vi ghép](tables/campaign_timing_contrasts.csv).

| Budget | Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Visual giữ, TB | KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Full | [vdc50_400_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.383 [1.318, 1.452] | 2.383 [2.318, 2.452] | 1.639 [1.593, 1.690] | 1.735 [1.680, 1.797] | 22% | 398.7 | 1.68 |
| 400 | Ret75 | [vdc50_400_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.418 [1.344, 1.491] | 2.418 [2.344, 2.491] | 1.647 [1.597, 1.703] | 1.750 [1.690, 1.817] | 22% | 299.1 | 1.39 |
| 400 | Ret50 | [vdc50_400_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.439 [1.365, 1.514] | 2.439 [2.365, 2.514] | 1.663 [1.616, 1.714] | 1.769 [1.711, 1.832] | 22% | 199.4 | 1.09 |
| 400 | Ret25 | [vdc50_400_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.461 [1.382, 1.541] | 2.461 [2.382, 2.541] | 1.670 [1.622, 1.720] | 1.782 [1.720, 1.847] | 22% | 99.8 | 0.80 |
| 400 | Ret10 | [vdc50_400_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.499 [1.410, 1.590] | 2.499 [2.410, 2.590] | 1.683 [1.637, 1.732] | 1.803 [1.738, 1.871] | 22% | 40.2 | 0.63 |
| 400 | Cut | [vdc50_400_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.490 [1.405, 1.577] | 2.490 [2.405, 2.577] | 1.684 [1.633, 1.737] | 1.800 [1.732, 1.869] | 22% | 0.0 | 0.51 |
| 400 | Zero | [p2-025](../../../results/checkpoint_followup_campaign_20261205/p2-025/summary.json) · sdpa · A4000 | 50 | 50 | 1.480 | 2.480 | 1.671 | 1.789 | 22% | 398.7 | 1.68 |
| 3000 | Full | [vdc50_3000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.219 [1.156, 1.282] | 2.219 [2.156, 2.282] | 1.107 [1.089, 1.125] | 1.201 [1.169, 1.231] | 28% | 3082.0 | 9.57 |
| 3000 | Ret75 | [vdc50_3000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.259 [1.193, 1.324] | 2.259 [2.193, 2.324] | 1.123 [1.103, 1.142] | 1.224 [1.189, 1.257] | 28% | 2311.5 | 7.31 |
| 3000 | Ret50 | [vdc50_3000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.297 [1.228, 1.367] | 2.297 [2.228, 2.367] | 1.132 [1.113, 1.150] | 1.244 [1.209, 1.278] | 28% | 1541.0 | 5.05 |
| 3000 | Ret25 | [vdc50_3000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.333 [1.262, 1.402] | 2.333 [2.262, 2.402] | 1.146 [1.126, 1.165] | 1.268 [1.232, 1.303] | 28% | 770.5 | 2.79 |
| 3000 | Ret10 | [vdc50_3000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.379 [1.308, 1.452] | 2.379 [2.308, 2.452] | 1.162 [1.143, 1.181] | 1.297 [1.260, 1.334] | 28% | 308.6 | 1.44 |
| 3000 | Cut | [vdc50_3000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.377 [1.305, 1.453] | 2.377 [2.305, 2.453] | 1.162 [1.142, 1.182] | 1.298 [1.260, 1.336] | 28% | 0.0 | 0.54 |
| 3000 | Zero | [p2-026](../../../results/checkpoint_followup_campaign_20261205/p2-026/summary.json) · sdpa · A4000 | 50 | 50 | 1.336 | 2.336 | 1.145 | 1.267 | 28% | 3082.0 | 9.57 |
| 13000 | Full | [vdc50_13000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 0.891 [0.838, 0.938] | 1.891 [1.838, 1.938] | 0.707 [0.697, 0.716] | 0.450 [0.438, 0.462] | 14% | 13362.2 | 39.69 |
| 13000 | Ret75 | [vdc50_13000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 0.979 [0.927, 1.028] | 1.979 [1.927, 2.028] | 0.723 [0.714, 0.732] | 0.471 [0.459, 0.484] | 14% | 10021.7 | 29.90 |
| 13000 | Ret50 | [vdc50_13000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.053 [1.001, 1.101] | 2.053 [2.001, 2.101] | 0.737 [0.728, 0.746] | 0.490 [0.477, 0.502] | 14% | 6681.1 | 20.11 |
| 13000 | Ret25 | [vdc50_13000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.153 [1.100, 1.202] | 2.153 [2.100, 2.202] | 0.756 [0.746, 0.765] | 0.514 [0.500, 0.526] | 14% | 3340.6 | 10.33 |
| 13000 | Ret10 | [vdc50_13000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.218 [1.162, 1.272] | 2.218 [2.162, 2.272] | 0.766 [0.756, 0.776] | 0.528 [0.513, 0.543] | 14% | 1336.4 | 4.45 |
| 13000 | Cut | [vdc50_13000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.241 [1.183, 1.296] | 2.241 [2.183, 2.296] | 0.770 [0.760, 0.779] | 0.535 [0.520, 0.549] | 14% | 0.0 | 0.54 |
| 13000 | Zero | [p2-027](../../../results/checkpoint_followup_campaign_20261205/p2-027/summary.json) · sdpa · 3090 | 50 | 50 | 1.140 | 2.140 | 0.748 | 0.504 | 14% | 13362.2 | 39.69 |
| 25000 | Full | [vdc50_25000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 0.752 [0.703, 0.799] | 1.752 [1.703, 1.799] | 0.653 [0.644, 0.662] | 0.297 [0.289, 0.306] | 20% | 24678.6 | 72.84 |
| 25000 | Ret75 | [vdc50_25000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 0.873 [0.824, 0.920] | 1.873 [1.824, 1.920] | 0.673 [0.664, 0.681] | 0.317 [0.308, 0.325] | 20% | 18508.9 | 54.76 |
| 25000 | Ret50 | [vdc50_25000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 0.989 [0.940, 1.032] | 1.989 [1.940, 2.032] | 0.694 [0.686, 0.702] | 0.338 [0.329, 0.346] | 20% | 12339.3 | 36.68 |
| 25000 | Ret25 | [vdc50_25000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.111 [1.069, 1.153] | 2.111 [2.069, 2.153] | 0.713 [0.706, 0.721] | 0.359 [0.351, 0.368] | 20% | 6169.6 | 18.61 |
| 25000 | Ret10 | [vdc50_25000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.215 [1.162, 1.274] | 2.215 [2.162, 2.274] | 0.727 [0.719, 0.736] | 0.375 [0.366, 0.386] | 20% | 2468.5 | 7.77 |
| 25000 | Cut | [vdc50_25000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.245 [1.184, 1.304] | 2.245 [2.184, 2.304] | 0.731 [0.722, 0.740] | 0.380 [0.370, 0.390] | 20% | 0.0 | 0.53 |
| 25000 | Zero | [p2-028](../../../results/checkpoint_followup_campaign_20261205/p2-028/summary.json) · sdpa · 3090 | 50 | 50 | 1.083 | 2.083 | 0.704 | 0.349 | 20% | 24678.6 | 72.83 |

### Chênh lệch τ theo arm

Chênh lệch giữ CI khi có ghép từng mẫu và cùng AR ở phiên nguồn. Các phép trừ trung bình khác lượt hoặc chỉ còn summary được dùng để mô tả. Bảng bên dưới hiển thị cỡ mẫu ghép khi nguồn còn số đếm. CI cặp Cut–Full từ summary mới được lưu riêng trong CSV vì routine nguồn chỉ giữ các ca mà cả hai arm có greedy parity với AR, với N riêng theo metric.

| Budget | Contrast | N ghép | Δ τ effective | Phạm vi |
| --- | --- | --- | --- | --- |
| 400 | Cut − Full | 50 | 0.107 [0.057, 0.163] | Ghép từng ca cùng AR |
| 400 | Ret10 − Full | 50 | 0.116 [0.062, 0.175] | Ghép từng ca cùng AR |
| 400 | Ret10 − Cut | 50 | 0.009 [-0.016, 0.036] | Ghép từng ca cùng AR |
| 400 | Zero − Full | — | 0.097 | Hiệu hai trung bình |
| 400 | Zero − Cut | — | -0.010 | Hiệu hai trung bình |
| 3000 | Cut − Full | 50 | 0.158 [0.117, 0.199] | Ghép từng ca cùng AR |
| 3000 | Ret10 − Full | 50 | 0.160 [0.118, 0.202] | Ghép từng ca cùng AR |
| 3000 | Ret10 − Cut | 50 | 0.001 [-0.024, 0.027] | Ghép từng ca cùng AR |
| 3000 | Zero − Full | — | 0.117 | Hiệu hai trung bình |
| 3000 | Zero − Cut | — | -0.042 | Hiệu hai trung bình |
| 13000 | Cut − Full | 50 | 0.350 [0.295, 0.407] | Ghép từng ca cùng AR |
| 13000 | Ret10 − Full | 50 | 0.326 [0.276, 0.377] | Ghép từng ca cùng AR |
| 13000 | Ret10 − Cut | 50 | -0.024 [-0.050, 0.001] | Ghép từng ca cùng AR |
| 13000 | Zero − Full | — | 0.248 | Hiệu hai trung bình |
| 13000 | Zero − Cut | — | -0.101 | Hiệu hai trung bình |
| 25000 | Cut − Full | 50 | 0.493 [0.417, 0.573] | Ghép từng ca cùng AR |
| 25000 | Ret10 − Full | 50 | 0.462 [0.394, 0.532] | Ghép từng ca cùng AR |
| 25000 | Ret10 − Cut | 50 | -0.030 [-0.067, 0.007] | Ghép từng ca cùng AR |
| 25000 | Zero − Full | — | 0.331 | Hiệu hai trung bình |
| 25000 | Zero − Cut | — | -0.162 | Hiệu hai trung bình |

![F1 · τ effective theo budget và chênh lệch Full/Zero/Cut trên VDC50. Điểm rỗng ở panel contrast là hiệu hai trung bình](figures/F1_campaign.png)

F1 · τ effective theo budget và chênh lệch Full/Zero/Cut trên VDC50. Điểm rỗng ở panel contrast là hiệu hai trung bình. [PDF](figures/F1_campaign.pdf)

![F2 · Sáu mức retention trên VDC50. ESR và DSR ghép với AR của từng lượt. Thanh CI 95% xuất hiện ở những ô còn dữ liệu cần thiết](figures/F2_campaign.png)

F2 · Sáu mức retention trên VDC50. ESR và DSR ghép với AR của từng lượt. Thanh CI 95% xuất hiện ở những ô còn dữ liệu cần thiết. [PDF](figures/F2_campaign.pdf)

## 4. Nhóm 1A-FA · Tốc độ triển khai

Đối chiếu `vdflash_fa` với sweep `sdpa` tại 13K và 25K trên GPU ghi ở từng ô. Mỗi tỷ số dùng AR của chính lượt. Những ô ESR có cận dưới CI 95% trên 1× đạt ngưỡng tăng tốc end-to-end của template. Điểm ước lượng quanh 1× chỉ mô tả phiên đo. Bảng tổng latency dùng timer sinh đầu ra và đơn vị giây.

| Budget | Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | AR tổng (s) | Spec tổng (s) | Spec decode (s) | KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 13000 | Full | [vdc50_13000_fa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 0.907 [0.852, 0.962] | 1.907 [1.852, 1.962] | 0.996 [0.986, 1.006] | 1.000 [0.972, 1.026] | 26% | 5.801 | 5.833 | 1.949 | 39.69 |
| 13000 | Ret10 | [vdc50_13000_fa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.231 [1.176, 1.283] | 2.231 [2.176, 2.283] | 1.050 [1.042, 1.057] | 1.177 [1.149, 1.202] | 14% | 5.801 | 5.532 | 1.650 | 4.45 |
| 13000 | Cut | [vdc50_13000_fa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.247 [1.184, 1.307] | 2.247 [2.184, 2.307] | 1.051 [1.042, 1.060] | 1.186 [1.155, 1.217] | 22% | 5.801 | 5.526 | 1.643 | 0.54 |
| 25000 | Full | [vdc50_25000_fa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 0.773 [0.713, 0.831] | 1.773 [1.713, 1.831] | 0.964 [0.955, 0.972] | 0.867 [0.838, 0.895] | 20% | 10.043 | 10.429 | 2.564 | 72.84 |
| 25000 | Ret10 | [vdc50_25000_fa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.247 [1.186, 1.310] | 2.247 [2.186, 2.310] | 1.020 [1.015, 1.026] | 1.120 [1.092, 1.150] | 20% | 10.043 | 9.847 | 1.978 | 7.77 |
| 25000 | Cut | [vdc50_25000_fa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.262 [1.206, 1.324] | 2.262 [2.206, 2.324] | 1.024 [1.019, 1.029] | 1.138 [1.111, 1.167] | 18% | 10.043 | 9.810 | 1.945 | 0.54 |

Cận dưới ESR vượt 1× ở 4/6 ô có CI (13000 Ret10, 13000 Cut, 25000 Ret10, 25000 Cut). Bảng dưới giữ phân rã latency đo được và số mẫu có ESR < 1× khi có dữ liệu từng ca. Peak allocated là số đo toàn phiên, bao gồm các checkpoint cùng nạp nếu có.

| Backend | Budget | Arm | Prefill (s) | Select (s) | Draft (s) | Verify (s) | Peak phiên GiB | N ESR < 1× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sdpa | 13000 | Full | 3.749 | 0.000 | 0.213 | 4.055 | 11.36 | 50 |
| sdpa | 13000 | Ret10 | 3.751 | 0.002 | 0.147 | 3.490 | 11.36 | 50 |
| sdpa | 13000 | Cut | 3.759 | 0.000 | 0.142 | 3.453 | 11.36 | 50 |
| sdpa | 25000 | Full | 7.673 | 0.000 | 0.271 | 7.142 | 13.99 | 50 |
| sdpa | 25000 | Ret10 | 7.670 | 0.004 | 0.153 | 5.720 | 13.99 | 50 |
| sdpa | 25000 | Cut | 7.675 | 0.000 | 0.144 | 5.663 | 13.99 | 50 |
| vdflash_fa | 13000 | Full | 3.883 | 0.000 | 0.214 | 1.716 | 11.36 | 27 |
| vdflash_fa | 13000 | Ret10 | 3.877 | 0.004 | 0.149 | 1.485 | 11.36 | 1 |
| vdflash_fa | 13000 | Cut | 3.883 | 0.000 | 0.145 | 1.481 | 11.36 | 4 |
| vdflash_fa | 25000 | Full | 7.865 | 0.000 | 0.274 | 2.269 | 13.99 | 46 |
| vdflash_fa | 25000 | Ret10 | 7.864 | 0.004 | 0.152 | 1.810 | 13.99 | 6 |
| vdflash_fa | 25000 | Cut | 7.864 | 0.000 | 0.143 | 1.786 | 13.99 | 5 |

![F4 · ESR, DSR, timer, bộ đệm draft KV và peak allocated. Panel latency sử dụng các scope timer riêng](figures/F4_campaign.png)

F4 · ESR, DSR, timer, bộ đệm draft KV và peak allocated. Panel latency sử dụng các scope timer riêng. [PDF](figures/F4_campaign.pdf)

## 7. Nhóm 3 · Chất lượng và held-out

Full, Ret10 và Cut chạy `sdpa` trên RTX A4000 với 12 frame trong config. Giới hạn sinh lần lượt là 128 token cho VideoChair/VidHalluc và 64 cho MVBench. Parity là tỷ lệ trùng toàn bộ chuỗi token với AR cùng lượt. Các trường độ dài đầu ra và điểm tác vụ của lượt bổ sung đã thiếu sau nén. Các điểm tác vụ bên dưới chỉ lấy từ scorer đúng phiên timing, dùng bootstrap theo cụm video.

### VideoChair

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [videochair](../../../results/sparrow_smatched_3b_eval_20261204/videochair/samples.jsonl) · sdpa · A4000 | 100 | 100 | 1.276 [1.220, 1.335] | 2.276 [2.220, 2.335] | 1.281 [1.253, 1.309] | 1.425 [1.381, 1.471] | 22% | 116.3 / 117.4 | 1596.0 [1596, 1596] |
| Ret10 | [videochair](../../../results/sparrow_smatched_3b_eval_20261204/videochair/samples.jsonl) · sdpa · A4000 | 100 | 100 | 1.477 [1.410, 1.549] | 2.477 [2.410, 2.549] | 1.356 [1.324, 1.387] | 1.552 [1.498, 1.610] | 22% | 116.3 / 117.4 | 1596.0 [1596, 1596] |
| Cut | [videochair](../../../results/sparrow_smatched_3b_eval_20261204/videochair/samples.jsonl) · sdpa · A4000 | 100 | 100 | 1.459 [1.392, 1.529] | 2.459 [2.392, 2.529] | 1.353 [1.320, 1.385] | 1.539 [1.488, 1.595] | 22% | 116.3 / 117.4 | 1596.0 [1596, 1596] |

| Metric | Arm | N điểm | AR % | Spec % | Δ điểm phần trăm [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| rouge_l_max | Full | 100 | 14.47 | 14.24 | -0.23 [-0.65, 0.13] |
| rouge_l_max | Ret10 | 100 | 14.47 | 14.24 | -0.23 [-0.65, 0.13] |
| rouge_l_max | Cut | 100 | 14.47 | 14.24 | -0.23 [-0.65, 0.13] |
| gt_object_recall | Full | 100 | 16.02 | 16.17 | 0.15 [-0.34, 0.69] |
| gt_object_recall | Ret10 | 100 | 16.02 | 16.17 | 0.15 [-0.34, 0.69] |
| gt_object_recall | Cut | 100 | 16.02 | 16.17 | 0.15 [-0.34, 0.69] |

### VidHalluc

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [vidhalluc](../../../results/sparrow_smatched_3b_eval_20261204/vidhalluc/samples.jsonl) · sdpa · 3090 | 100 | 97 | 0.867 [0.758, 0.974] | 1.867 [1.758, 1.974] | 0.996 [0.985, 1.007] | 1.014 [0.959, 1.073] | 94% | 14.5 / 14.2 | 1533.7 [1404, 1620] |
| Ret10 | [vidhalluc](../../../results/sparrow_smatched_3b_eval_20261204/vidhalluc/samples.jsonl) · sdpa · 3090 | 100 | 96 | 1.095 [0.997, 1.197] | 2.095 [1.997, 2.197] | 1.021 [1.009, 1.035] | 1.169 [1.097, 1.247] | 94% | 14.5 / 14.2 | 1533.7 [1404, 1620] |
| Cut | [vidhalluc](../../../results/sparrow_smatched_3b_eval_20261204/vidhalluc/samples.jsonl) · sdpa · 3090 | 100 | 96 | 1.114 [1.009, 1.225] | 2.114 [2.009, 2.225] | 1.019 [1.007, 1.033] | 1.164 [1.093, 1.241] | 94% | 14.5 / 14.2 | 1533.7 [1404, 1620] |

| Metric | Arm | N điểm | AR % | Spec % | Δ điểm phần trăm [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| accuracy | Full | 100 | 80.00 | 80.00 | 0.00 [0.00, 0.00] |
| accuracy | Ret10 | 100 | 80.00 | 80.00 | 0.00 [0.00, 0.00] |
| accuracy | Cut | 100 | 80.00 | 80.00 | 0.00 [0.00, 0.00] |

### MVBench

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [mvbench](../../../results/sparrow_smatched_3b_eval_20261204/mvbench/samples.jsonl) · sdpa · A4000 | 500 | 218 | 0.712 [0.640, 0.795] | 1.712 [1.640, 1.795] | 0.996 [0.990, 1.002] | 0.842 [0.807, 0.880] | 100% | 4.1 / 4.1 | 1630.9 [1584, 1716] |
| Ret10 | [mvbench](../../../results/sparrow_smatched_3b_eval_20261204/mvbench/samples.jsonl) · sdpa · A4000 | 500 | 218 | 0.726 [0.654, 0.799] | 1.726 [1.654, 1.799] | 1.008 [1.002, 1.013] | 0.929 [0.889, 0.973] | 100% | 4.1 / 4.1 | 1630.9 [1584, 1716] |
| Cut | [mvbench](../../../results/sparrow_smatched_3b_eval_20261204/mvbench/samples.jsonl) · sdpa · A4000 | 500 | 218 | 0.815 [0.737, 0.889] | 1.815 [1.737, 1.889] | 1.009 [1.003, 1.014] | 0.939 [0.899, 0.984] | 100% | 4.1 / 4.1 | 1630.9 [1584, 1716] |

| Metric | Arm | N điểm | AR % | Spec % | Δ điểm phần trăm [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| accuracy | Full | 500 | 64.20 | 64.20 | 0.00 [0.00, 0.00] |
| accuracy | Ret10 | 500 | 64.20 | 64.20 | 0.00 [0.00, 0.00] |
| accuracy | Cut | 500 | 64.20 | 64.20 | 0.00 [0.00, 0.00] |

Các arm MVBench ở cả năm checkpoint đạt 100% parity trong phiên timing. Với scorer xác định dùng cùng chuỗi đầu ra, parity này kéo theo cùng điểm với AR cho các ca đó. Ô điểm để trống khi thiếu kết quả scorer số tuyệt đối. VideoChair và VidHalluc cần dữ liệu dự đoán và scorer cho những arm có lệch token. [Bảng điểm, nguồn và ô chưa khôi phục](tables/campaign_timing_quality.csv).

![F6 · Điểm tác vụ so với AR nếu có scorer, cùng parity và ESR của cả ba arm](figures/F6_campaign.png)

F6 · Điểm tác vụ so với AR nếu có scorer, cùng parity và ESR của cả ba arm. [PDF](figures/F6_campaign.pdf)
