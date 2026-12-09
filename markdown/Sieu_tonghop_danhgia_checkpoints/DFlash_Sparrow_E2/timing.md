## 3. Nhóm 1A · Visual retention

Target nhận toàn bộ video ở mọi arm. Full và Zero giữ các vị trí visual, Zero đặt feature visual ở drafter về 0, còn Cut bỏ các vị trí đó. Ret10/25/50/75 dùng selector `temporal_spatial`. N nhận diện số ca đã audit, N τ đếm ca có vòng xác minh hợp lệ. ESR và DSR tính tỷ số AR/spec theo từng ca cùng lượt trước khi lấy trung bình. Các ô có ngoặc vuông mang CI bootstrap 95% từ hồ sơ từng mẫu lịch sử. Hình và bảng dùng trung bình theo mẫu cho cả hai τ. Với summary nén, τ proposal = τ effective − 1 do mỗi vòng hợp lệ có một target bonus token. Các tổng hợp nén giữ số trung bình toàn độ chính xác và thiếu CI từng arm. N τ và số visual token được đối chiếu từ toàn bộ ID và parity trong log. Số token giữ của lượt nén được tính từ số token ở log và quy tắc làm tròn lên của selector.

[Bảng nguồn, GPU, N theo metric và SHA-256](tables/campaign_timing_summary.csv) · [Các contrast và phạm vi ghép](tables/campaign_timing_contrasts.csv).

| Budget | Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Visual giữ, TB | KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Full | [vdc50_400_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.495 [1.401, 1.593] | 2.495 [2.401, 2.593] | 1.645 [1.595, 1.698] | 1.756 [1.689, 1.829] | 22% | 398.7 | 1.68 |
| 400 | Ret75 | [vdc50_400_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.501 [1.407, 1.599] | 2.501 [2.407, 2.599] | 1.647 [1.601, 1.695] | 1.777 [1.705, 1.856] | 22% | 299.1 | 1.39 |
| 400 | Ret50 | [vdc50_400_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.495 [1.399, 1.594] | 2.495 [2.399, 2.594] | 1.649 [1.597, 1.705] | 1.770 [1.696, 1.853] | 22% | 199.4 | 1.10 |
| 400 | Ret25 | [vdc50_400_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.495 [1.400, 1.595] | 2.495 [2.400, 2.595] | 1.653 [1.600, 1.708] | 1.772 [1.699, 1.852] | 22% | 99.8 | 0.80 |
| 400 | Ret10 | [vdc50_400_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.498 [1.402, 1.599] | 2.498 [2.402, 2.599] | 1.637 [1.585, 1.689] | 1.759 [1.692, 1.834] | 22% | 40.2 | 0.63 |
| 400 | Cut | [vdc50_400_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.491 [1.400, 1.588] | 2.491 [2.400, 2.588] | 1.647 [1.597, 1.700] | 1.770 [1.700, 1.848] | 22% | 0.0 | 0.51 |
| 400 | Zero | [p2-025](../../../results/checkpoint_followup_campaign_20261205/p2-025/summary.json) · sdpa · A4000 | 50 | 50 | 1.473 | 2.473 | 1.645 | 1.769 | 22% | 398.7 | 1.68 |
| 3000 | Full | [vdc50_3000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.392 [1.316, 1.465] | 2.392 [2.316, 2.465] | 1.117 [1.098, 1.135] | 1.221 [1.185, 1.255] | 28% | 3082.0 | 9.57 |
| 3000 | Ret75 | [vdc50_3000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.398 [1.323, 1.471] | 2.398 [2.323, 2.471] | 1.119 [1.099, 1.137] | 1.227 [1.192, 1.263] | 28% | 2311.5 | 7.31 |
| 3000 | Ret50 | [vdc50_3000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.400 [1.328, 1.474] | 2.400 [2.328, 2.474] | 1.122 [1.102, 1.140] | 1.234 [1.198, 1.270] | 28% | 1541.0 | 5.05 |
| 3000 | Ret25 | [vdc50_3000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.400 [1.326, 1.472] | 2.400 [2.326, 2.472] | 1.122 [1.104, 1.141] | 1.233 [1.197, 1.268] | 28% | 770.5 | 2.79 |
| 3000 | Ret10 | [vdc50_3000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.409 [1.334, 1.485] | 2.409 [2.334, 2.485] | 1.126 [1.106, 1.146] | 1.238 [1.201, 1.275] | 28% | 308.6 | 1.44 |
| 3000 | Cut | [vdc50_3000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.417 [1.342, 1.494] | 2.417 [2.342, 2.494] | 1.125 [1.106, 1.145] | 1.243 [1.205, 1.282] | 28% | 0.0 | 0.54 |
| 3000 | Zero | [p2-026](../../../results/checkpoint_followup_campaign_20261205/p2-026/summary.json) · sdpa · A4000 | 50 | 50 | 1.392 | 2.392 | 1.155 | 1.292 | 28% | 3082.0 | 9.57 |
| 13000 | Full | [vdc50_13000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.178 [1.117, 1.236] | 2.178 [2.117, 2.236] | 0.746 [0.736, 0.755] | 0.504 [0.490, 0.517] | 14% | 13362.2 | 39.69 |
| 13000 | Ret75 | [vdc50_13000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.209 [1.146, 1.271] | 2.209 [2.146, 2.271] | 0.752 [0.741, 0.762] | 0.513 [0.498, 0.527] | 14% | 10021.7 | 29.90 |
| 13000 | Ret50 | [vdc50_13000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.248 [1.181, 1.309] | 2.248 [2.181, 2.309] | 0.758 [0.748, 0.768] | 0.522 [0.507, 0.535] | 14% | 6681.1 | 20.11 |
| 13000 | Ret25 | [vdc50_13000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.264 [1.204, 1.317] | 2.264 [2.204, 2.317] | 0.763 [0.753, 0.771] | 0.528 [0.514, 0.540] | 14% | 3340.6 | 10.33 |
| 13000 | Ret10 | [vdc50_13000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.251 [1.193, 1.306] | 2.251 [2.193, 2.306] | 0.763 [0.754, 0.772] | 0.527 [0.514, 0.540] | 14% | 1336.4 | 4.45 |
| 13000 | Cut | [vdc50_13000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.249 [1.190, 1.304] | 2.249 [2.190, 2.304] | 0.762 [0.752, 0.771] | 0.527 [0.512, 0.540] | 14% | 0.0 | 0.54 |
| 13000 | Zero | [p2-027](../../../results/checkpoint_followup_campaign_20261205/p2-027/summary.json) · sdpa · 3090 | 50 | 50 | 1.241 | 2.241 | 0.763 | 0.523 | 14% | 13362.2 | 39.69 |
| 25000 | Full | [vdc50_25000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.091 [1.041, 1.144] | 2.091 [2.041, 2.144] | 0.695 [0.686, 0.703] | 0.338 [0.330, 0.347] | 20% | 24678.6 | 72.84 |
| 25000 | Ret75 | [vdc50_25000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.134 [1.083, 1.184] | 2.134 [2.083, 2.184] | 0.702 [0.694, 0.710] | 0.347 [0.338, 0.356] | 20% | 18508.9 | 54.76 |
| 25000 | Ret50 | [vdc50_25000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.175 [1.125, 1.223] | 2.175 [2.125, 2.223] | 0.709 [0.701, 0.718] | 0.355 [0.346, 0.364] | 20% | 12339.3 | 36.69 |
| 25000 | Ret25 | [vdc50_25000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.223 [1.171, 1.274] | 2.223 [2.171, 2.274] | 0.717 [0.709, 0.725] | 0.363 [0.354, 0.372] | 20% | 6169.6 | 18.61 |
| 25000 | Ret10 | [vdc50_25000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.253 [1.191, 1.314] | 2.253 [2.191, 2.314] | 0.721 [0.713, 0.730] | 0.369 [0.359, 0.379] | 20% | 2468.5 | 7.77 |
| 25000 | Cut | [vdc50_25000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.245 [1.186, 1.301] | 2.245 [2.186, 2.301] | 0.722 [0.713, 0.730] | 0.369 [0.359, 0.379] | 20% | 0.0 | 0.53 |
| 25000 | Zero | [p2-028](../../../results/checkpoint_followup_campaign_20261205/p2-028/summary.json) · sdpa · 3090 | 50 | 50 | 1.201 | 2.201 | 0.719 | 0.367 | 20% | 24678.6 | 72.84 |

### Chênh lệch τ theo arm

Chênh lệch giữ CI khi có ghép từng mẫu và cùng AR ở phiên nguồn. Các phép trừ trung bình khác lượt hoặc chỉ còn summary được dùng để mô tả. Bảng bên dưới hiển thị cỡ mẫu ghép khi nguồn còn số đếm. CI cặp Cut–Full từ summary mới được lưu riêng trong CSV vì routine nguồn chỉ giữ các ca mà cả hai arm có greedy parity với AR, với N riêng theo metric.

| Budget | Contrast | N ghép | Δ τ effective | Phạm vi |
| --- | --- | --- | --- | --- |
| 400 | Cut − Full | 50 | -0.004 [-0.023, 0.015] | Ghép từng ca cùng AR |
| 400 | Ret10 − Full | 50 | 0.003 [-0.013, 0.018] | Ghép từng ca cùng AR |
| 400 | Ret10 − Cut | 50 | 0.007 [-0.008, 0.021] | Ghép từng ca cùng AR |
| 400 | Zero − Full | — | -0.023 | Hiệu hai trung bình |
| 400 | Zero − Cut | — | -0.019 | Hiệu hai trung bình |
| 3000 | Cut − Full | 50 | 0.025 [-0.004, 0.057] | Ghép từng ca cùng AR |
| 3000 | Ret10 − Full | 50 | 0.016 [-0.008, 0.043] | Ghép từng ca cùng AR |
| 3000 | Ret10 − Cut | 50 | -0.009 [-0.024, 0.006] | Ghép từng ca cùng AR |
| 3000 | Zero − Full | — | -0.001 | Hiệu hai trung bình |
| 3000 | Zero − Cut | — | -0.026 | Hiệu hai trung bình |
| 13000 | Cut − Full | 50 | 0.071 [0.041, 0.102] | Ghép từng ca cùng AR |
| 13000 | Ret10 − Full | 50 | 0.073 [0.046, 0.101] | Ghép từng ca cùng AR |
| 13000 | Ret10 − Cut | 50 | 0.002 [-0.020, 0.024] | Ghép từng ca cùng AR |
| 13000 | Zero − Full | — | 0.063 | Hiệu hai trung bình |
| 13000 | Zero − Cut | — | -0.008 | Hiệu hai trung bình |
| 25000 | Cut − Full | 50 | 0.153 [0.120, 0.189] | Ghép từng ca cùng AR |
| 25000 | Ret10 − Full | 50 | 0.161 [0.127, 0.198] | Ghép từng ca cùng AR |
| 25000 | Ret10 − Cut | 50 | 0.008 [-0.012, 0.028] | Ghép từng ca cùng AR |
| 25000 | Zero − Full | — | 0.109 | Hiệu hai trung bình |
| 25000 | Zero − Cut | — | -0.044 | Hiệu hai trung bình |

![F1 · τ effective theo budget và chênh lệch Full/Zero/Cut trên VDC50. Điểm rỗng ở panel contrast là hiệu hai trung bình](figures/F1_campaign.png)

F1 · τ effective theo budget và chênh lệch Full/Zero/Cut trên VDC50. Điểm rỗng ở panel contrast là hiệu hai trung bình. [PDF](figures/F1_campaign.pdf)

![F2 · Sáu mức retention trên VDC50. ESR và DSR ghép với AR của từng lượt. Thanh CI 95% xuất hiện ở những ô còn dữ liệu cần thiết](figures/F2_campaign.png)

F2 · Sáu mức retention trên VDC50. ESR và DSR ghép với AR của từng lượt. Thanh CI 95% xuất hiện ở những ô còn dữ liệu cần thiết. [PDF](figures/F2_campaign.pdf)

## 4. Nhóm 1A-FA · Tốc độ triển khai

Đối chiếu `vdflash_fa` với sweep `sdpa` tại 13K và 25K trên GPU ghi ở từng ô. Mỗi tỷ số dùng AR của chính lượt. Những ô ESR có cận dưới CI 95% trên 1× đạt ngưỡng tăng tốc end-to-end của template. Điểm ước lượng quanh 1× chỉ mô tả phiên đo. Bảng tổng latency dùng timer sinh đầu ra và đơn vị giây.

| Budget | Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | AR tổng (s) | Spec tổng (s) | Spec decode (s) | KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 13000 | Full | [vdc50_13000_fa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.143 [1.079, 1.207] | 2.143 [2.079, 2.207] | 1.027 [1.017, 1.036] | 1.099 [1.067, 1.128] | 20% | 5.884 | 5.736 | 1.804 | 39.69 |
| 13000 | Ret10 | [vdc50_13000_fa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.231 [1.174, 1.285] | 2.231 [2.174, 2.285] | 1.046 [1.037, 1.054] | 1.166 [1.137, 1.194] | 12% | 5.884 | 5.631 | 1.696 | 4.45 |
| 13000 | Cut | [vdc50_13000_fa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.252 [1.197, 1.307] | 2.252 [2.197, 2.307] | 1.048 [1.040, 1.056] | 1.177 [1.148, 1.205] | 10% | 5.884 | 5.619 | 1.680 | 0.54 |
| 25000 | Full | [vdc50_25000_fa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.089 [1.040, 1.139] | 2.089 [2.040, 2.139] | 0.998 [0.993, 1.003] | 1.012 [0.988, 1.036] | 22% | 10.238 | 10.264 | 2.210 | 72.84 |
| 25000 | Ret10 | [vdc50_25000_fa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.271 [1.206, 1.336] | 2.271 [2.206, 2.336] | 1.018 [1.013, 1.023] | 1.117 [1.088, 1.147] | 26% | 10.238 | 10.061 | 2.002 | 7.77 |
| 25000 | Cut | [vdc50_25000_fa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.285 [1.219, 1.349] | 2.285 [2.219, 2.349] | 1.019 [1.014, 1.025] | 1.129 [1.096, 1.162] | 20% | 10.238 | 10.047 | 1.985 | 0.54 |

Cận dưới ESR vượt 1× ở 5/6 ô có CI (13000 Full, 13000 Ret10, 13000 Cut, 25000 Ret10, 25000 Cut). Bảng dưới giữ phân rã latency đo được và số mẫu có ESR < 1× khi có dữ liệu từng ca. Peak allocated là số đo toàn phiên, bao gồm các checkpoint cùng nạp nếu có.

| Backend | Budget | Arm | Prefill (s) | Select (s) | Draft (s) | Verify (s) | Peak phiên GiB | N ESR < 1× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sdpa | 13000 | Full | 3.805 | 0.000 | 0.192 | 3.701 | 12.32 | 50 |
| sdpa | 13000 | Ret10 | 3.803 | 0.002 | 0.151 | 3.564 | 12.32 | 50 |
| sdpa | 13000 | Cut | 3.809 | 0.000 | 0.148 | 3.575 | 12.32 | 50 |
| sdpa | 25000 | Full | 7.809 | 0.000 | 0.235 | 6.365 | 14.94 | 50 |
| sdpa | 25000 | Ret10 | 7.809 | 0.005 | 0.156 | 5.909 | 14.94 | 50 |
| sdpa | 25000 | Cut | 7.804 | 0.000 | 0.151 | 5.910 | 14.94 | 50 |
| vdflash_fa | 13000 | Full | 3.932 | 0.000 | 0.196 | 1.589 | 12.32 | 12 |
| vdflash_fa | 13000 | Ret10 | 3.932 | 0.002 | 0.155 | 1.523 | 12.32 | 3 |
| vdflash_fa | 13000 | Cut | 3.939 | 0.000 | 0.150 | 1.511 | 12.32 | 4 |
| vdflash_fa | 25000 | Full | 8.053 | 0.000 | 0.232 | 1.959 | 14.94 | 28 |
| vdflash_fa | 25000 | Ret10 | 8.055 | 0.003 | 0.153 | 1.831 | 14.94 | 8 |
| vdflash_fa | 25000 | Cut | 8.062 | 0.000 | 0.147 | 1.821 | 14.94 | 9 |

![F4 · ESR, DSR, timer, bộ đệm draft KV và peak allocated. Panel latency sử dụng các scope timer riêng](figures/F4_campaign.png)

F4 · ESR, DSR, timer, bộ đệm draft KV và peak allocated. Panel latency sử dụng các scope timer riêng. [PDF](figures/F4_campaign.pdf)

## 7. Nhóm 3 · Chất lượng và held-out

Full, Ret10 và Cut chạy `sdpa` trên RTX A4000 với 12 frame trong config. Giới hạn sinh lần lượt là 128 token cho VideoChair/VidHalluc và 64 cho MVBench. Parity là tỷ lệ trùng toàn bộ chuỗi token với AR cùng lượt. Các trường độ dài đầu ra và điểm tác vụ của lượt bổ sung đã thiếu sau nén. Các điểm tác vụ bên dưới chỉ lấy từ scorer đúng phiên timing, dùng bootstrap theo cụm video.

### VideoChair

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [videochair](../../../results/sparrow_e2_3b_eval_20261204/videochair/samples.jsonl) · sdpa · A4000 | 100 | 100 | 1.436 [1.372, 1.503] | 2.436 [2.372, 2.503] | 1.305 [1.274, 1.335] | 1.456 [1.405, 1.508] | 22% | 116.3 / 117.4 | 1596.0 [1596, 1596] |
| Ret10 | [videochair](../../../results/sparrow_e2_3b_eval_20261204/videochair/samples.jsonl) · sdpa · A4000 | 100 | 100 | 1.457 [1.388, 1.528] | 2.457 [2.388, 2.528] | 1.307 [1.277, 1.339] | 1.473 [1.422, 1.528] | 22% | 116.3 / 117.4 | 1596.0 [1596, 1596] |
| Cut | [videochair](../../../results/sparrow_e2_3b_eval_20261204/videochair/samples.jsonl) · sdpa · A4000 | 100 | 100 | 1.445 [1.380, 1.514] | 2.445 [2.380, 2.514] | 1.307 [1.278, 1.338] | 1.468 [1.417, 1.520] | 22% | 116.3 / 117.4 | 1596.0 [1596, 1596] |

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
| Full | [vidhalluc](../../../results/sparrow_e2_3b_eval_20261204/vidhalluc/samples.jsonl) · sdpa · A4000 | 100 | 94 | 1.338 [1.179, 1.520] | 2.338 [2.179, 2.520] | 1.047 [1.030, 1.065] | 1.366 [1.281, 1.449] | 92% | 13.9 / 14.3 | 1533.7 [1404, 1620] |
| Ret10 | [vidhalluc](../../../results/sparrow_e2_3b_eval_20261204/vidhalluc/samples.jsonl) · sdpa · A4000 | 100 | 92 | 1.406 [1.235, 1.577] | 2.406 [2.235, 2.577] | 1.047 [1.031, 1.062] | 1.413 [1.326, 1.504] | 92% | 13.9 / 14.3 | 1533.7 [1404, 1620] |
| Cut | [vidhalluc](../../../results/sparrow_e2_3b_eval_20261204/vidhalluc/samples.jsonl) · sdpa · A4000 | 100 | 90 | 1.364 [1.201, 1.554] | 2.364 [2.201, 2.554] | 1.047 [1.031, 1.062] | 1.422 [1.331, 1.516] | 92% | 13.9 / 14.3 | 1533.7 [1404, 1620] |

| Metric | Arm | N điểm | AR % | Spec % | Δ điểm phần trăm [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| accuracy | Full | 100 | 81.00 | 81.00 | 0.00 [0.00, 0.00] |
| accuracy | Ret10 | 100 | 81.00 | 81.00 | 0.00 [0.00, 0.00] |
| accuracy | Cut | 100 | 81.00 | 81.00 | 0.00 [0.00, 0.00] |

### MVBench

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [mvbench](../../../results/sparrow_e2_3b_eval_20261204/mvbench/samples.jsonl) · sdpa · A4000 | 500 | 211 | 0.979 [0.867, 1.087] | 1.979 [1.867, 2.087] | 0.999 [0.993, 1.006] | 0.930 [0.888, 0.979] | 100% | 4.1 / 4.1 | 1630.9 [1584, 1716] |
| Ret10 | [mvbench](../../../results/sparrow_e2_3b_eval_20261204/mvbench/samples.jsonl) · sdpa · A4000 | 500 | 208 | 1.167 [1.060, 1.278] | 2.167 [2.060, 2.278] | 1.003 [0.998, 1.009] | 0.982 [0.937, 1.034] | 100% | 4.1 / 4.1 | 1630.9 [1584, 1716] |
| Cut | [mvbench](../../../results/sparrow_e2_3b_eval_20261204/mvbench/samples.jsonl) · sdpa · A4000 | 500 | 206 | 1.237 [1.130, 1.355] | 2.237 [2.130, 2.355] | 1.007 [1.001, 1.012] | 0.989 [0.944, 1.041] | 100% | 4.1 / 4.1 | 1630.9 [1584, 1716] |

| Metric | Arm | N điểm | AR % | Spec % | Δ điểm phần trăm [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| accuracy | Full | 500 | 64.20 | 64.20 | 0.00 [0.00, 0.00] |
| accuracy | Ret10 | 500 | 64.20 | 64.20 | 0.00 [0.00, 0.00] |
| accuracy | Cut | 500 | 64.20 | 64.20 | 0.00 [0.00, 0.00] |

Các arm MVBench ở cả năm checkpoint đạt 100% parity trong phiên timing. Với scorer xác định dùng cùng chuỗi đầu ra, parity này kéo theo cùng điểm với AR cho các ca đó. Ô điểm để trống khi thiếu kết quả scorer số tuyệt đối. VideoChair và VidHalluc cần dữ liệu dự đoán và scorer cho những arm có lệch token. [Bảng điểm, nguồn và ô chưa khôi phục](tables/campaign_timing_quality.csv).

![F6 · Điểm tác vụ so với AR nếu có scorer, cùng parity và ESR của cả ba arm](figures/F6_campaign.png)

F6 · Điểm tác vụ so với AR nếu có scorer, cùng parity và ESR của cả ba arm. [PDF](figures/F6_campaign.pdf)
