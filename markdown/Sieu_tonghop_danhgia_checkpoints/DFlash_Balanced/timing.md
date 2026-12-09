## 3. Nhóm 1A · Visual retention

Target nhận toàn bộ video ở mọi arm. Full và Zero giữ các vị trí visual, Zero đặt feature visual ở drafter về 0, còn Cut bỏ các vị trí đó. Ret10/25/50/75 dùng selector `temporal_spatial`. N nhận diện số ca đã audit, N τ đếm ca có vòng xác minh hợp lệ. ESR và DSR tính tỷ số AR/spec theo từng ca cùng lượt trước khi lấy trung bình. Các ô có ngoặc vuông mang CI bootstrap 95% từ hồ sơ từng mẫu lịch sử. Hình và bảng dùng trung bình theo mẫu cho cả hai τ. Với summary nén, τ proposal = τ effective − 1 do mỗi vòng hợp lệ có một target bonus token. Các tổng hợp nén giữ số trung bình toàn độ chính xác và thiếu CI từng arm. N τ và số visual token được đối chiếu từ toàn bộ ID và parity trong log. Số token giữ của lượt nén được tính từ số token ở log và quy tắc làm tròn lên của selector.

[Bảng nguồn, GPU, N theo metric và SHA-256](tables/campaign_timing_summary.csv) · [Các contrast và phạm vi ghép](tables/campaign_timing_contrasts.csv).

| Budget | Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Visual giữ, TB | KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Full | [vdc50_400_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.545 [1.451, 1.649] | 2.545 [2.451, 2.649] | 1.677 [1.625, 1.731] | 1.804 [1.733, 1.882] | 22% | 398.7 | 1.68 |
| 400 | Ret75 | [p2-021](../../../results/checkpoint_followup_campaign_20261205/p2-021/summary.json) · sdpa · A4000 | 50 | 50 | 1.520 | 2.520 | 1.673 | 1.804 | 22% | 299.1 | 1.39 |
| 400 | Ret50 | [p2-021](../../../results/checkpoint_followup_campaign_20261205/p2-021/summary.json) · sdpa · A4000 | 50 | 50 | 1.523 | 2.523 | 1.669 | 1.814 | 22% | 199.4 | 1.10 |
| 400 | Ret25 | [p2-021](../../../results/checkpoint_followup_campaign_20261205/p2-021/summary.json) · sdpa · A4000 | 50 | 50 | 1.518 | 2.518 | 1.681 | 1.812 | 22% | 99.8 | 0.80 |
| 400 | Ret10 | [p2-021](../../../results/checkpoint_followup_campaign_20261205/p2-021/summary.json) · sdpa · A4000 | 50 | 50 | 1.486 | 2.486 | 1.655 | 1.782 | 22% | 40.2 | 0.63 |
| 400 | Cut | [vdc50_400_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.439 [1.343, 1.541] | 2.439 [2.343, 2.541] | 1.620 [1.568, 1.675] | 1.736 [1.663, 1.812] | 22% | 0.0 | 0.51 |
| 400 | Zero | [p2-025](../../../results/checkpoint_followup_campaign_20261205/p2-025/summary.json) · sdpa · A4000 | 50 | 50 | 1.459 | 2.459 | 1.643 | 1.770 | 22% | 398.7 | 1.68 |
| 3000 | Full | [vdc50_3000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.402 [1.330, 1.484] | 2.402 [2.330, 2.484] | 1.119 [1.101, 1.138] | 1.227 [1.191, 1.265] | 28% | 3082.0 | 9.57 |
| 3000 | Ret75 | [p2-022](../../../results/checkpoint_followup_campaign_20261205/p2-022/summary.json) · sdpa · A4000 | 50 | 50 | 1.400 | 2.400 | 1.156 | 1.295 | 28% | 2311.5 | 7.31 |
| 3000 | Ret50 | [p2-022](../../../results/checkpoint_followup_campaign_20261205/p2-022/summary.json) · sdpa · A4000 | 50 | 50 | 1.408 | 2.408 | 1.160 | 1.302 | 28% | 1541.0 | 5.05 |
| 3000 | Ret25 | [p2-022](../../../results/checkpoint_followup_campaign_20261205/p2-022/summary.json) · sdpa · A4000 | 50 | 50 | 1.394 | 2.394 | 1.158 | 1.296 | 28% | 770.5 | 2.79 |
| 3000 | Ret10 | [p2-022](../../../results/checkpoint_followup_campaign_20261205/p2-022/summary.json) · sdpa · A4000 | 50 | 50 | 1.368 | 2.368 | 1.146 | 1.287 | 28% | 308.6 | 1.44 |
| 3000 | Cut | [vdc50_3000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.310 [1.240, 1.382] | 2.310 [2.240, 2.382] | 1.102 [1.082, 1.121] | 1.190 [1.154, 1.226] | 28% | 0.0 | 0.54 |
| 3000 | Zero | [p2-026](../../../results/checkpoint_followup_campaign_20261205/p2-026/summary.json) · sdpa · A4000 | 50 | 50 | 1.292 | 2.292 | 1.126 | 1.244 | 28% | 3082.0 | 9.57 |
| 13000 | Full | [vdc50_13000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.264 [1.210, 1.316] | 2.264 [2.210, 2.316] | 0.762 [0.753, 0.771] | 0.527 [0.513, 0.540] | 14% | 13362.2 | 39.69 |
| 13000 | Ret75 | [p2-023](../../../results/checkpoint_followup_campaign_20261205/p2-023/summary.json) · sdpa · 3090 | 50 | 50 | 1.285 | 2.285 | 0.771 | 0.538 | 14% | 10021.7 | 29.90 |
| 13000 | Ret50 | [p2-023](../../../results/checkpoint_followup_campaign_20261205/p2-023/summary.json) · sdpa · 3090 | 50 | 50 | 1.289 | 2.289 | 0.774 | 0.541 | 14% | 6681.1 | 20.11 |
| 13000 | Ret25 | [p2-023](../../../results/checkpoint_followup_campaign_20261205/p2-023/summary.json) · sdpa · 3090 | 50 | 50 | 1.305 | 2.305 | 0.778 | 0.548 | 14% | 3340.6 | 10.33 |
| 13000 | Ret10 | [p1-003](../../../results/checkpoint_followup_campaign_20261205/p1-003/summary.json) · sdpa · 3090 | 50 | 50 | 1.301 | 2.301 | 0.779 | 0.550 | 14% | 1336.4 | 4.45 |
| 13000 | Cut | [vdc50_13000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.185 [1.121, 1.249] | 2.185 [2.121, 2.249] | 0.754 [0.743, 0.764] | 0.516 [0.500, 0.531] | 14% | 0.0 | 0.54 |
| 13000 | Zero | [p2-027](../../../results/checkpoint_followup_campaign_20261205/p2-027/summary.json) · sdpa · 3090 | 50 | 50 | 1.124 | 2.124 | 0.747 | 0.503 | 14% | 13362.2 | 39.69 |
| 25000 | Full | [vdc50_25000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.250 [1.197, 1.302] | 2.250 [2.197, 2.302] | 0.719 [0.711, 0.728] | 0.366 [0.356, 0.377] | 20% | 24678.6 | 72.83 |
| 25000 | Ret75 | [p2-024](../../../results/checkpoint_followup_campaign_20261205/p2-024/summary.json) · sdpa · 3090 | 50 | 50 | 1.279 | 2.279 | 0.732 | 0.382 | 20% | 18508.9 | 54.76 |
| 25000 | Ret50 | [p2-024](../../../results/checkpoint_followup_campaign_20261205/p2-024/summary.json) · sdpa · 3090 | 50 | 50 | 1.285 | 2.285 | 0.735 | 0.385 | 20% | 12339.3 | 36.68 |
| 25000 | Ret25 | [p2-024](../../../results/checkpoint_followup_campaign_20261205/p2-024/summary.json) · sdpa · 3090 | 50 | 50 | 1.313 | 2.313 | 0.739 | 0.391 | 20% | 6169.6 | 18.61 |
| 25000 | Ret10 | [p1-004](../../../results/checkpoint_followup_campaign_20261205/p1-004/summary.json) · sdpa · 3090 | 50 | 50 | 1.320 | 2.320 | 0.741 | 0.393 | 20% | 2468.5 | 7.77 |
| 25000 | Cut | [vdc50_25000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.232 [1.163, 1.298] | 2.232 [2.163, 2.298] | 0.720 [0.710, 0.730] | 0.367 [0.356, 0.379] | 20% | 0.0 | 0.53 |
| 25000 | Zero | [p2-028](../../../results/checkpoint_followup_campaign_20261205/p2-028/summary.json) · sdpa · 3090 | 50 | 50 | 1.125 | 2.125 | 0.709 | 0.356 | 20% | 24678.6 | 72.83 |

### Chênh lệch τ theo arm

Chênh lệch giữ CI khi có ghép từng mẫu và cùng AR ở phiên nguồn. Các phép trừ trung bình khác lượt hoặc chỉ còn summary được dùng để mô tả. Bảng bên dưới hiển thị cỡ mẫu ghép khi nguồn còn số đếm. CI cặp Cut–Full từ summary mới được lưu riêng trong CSV vì routine nguồn chỉ giữ các ca mà cả hai arm có greedy parity với AR, với N riêng theo metric.

| Budget | Contrast | N ghép | Δ τ effective | Phạm vi |
| --- | --- | --- | --- | --- |
| 400 | Cut − Full | 50 | -0.106 [-0.144, -0.071] | Ghép từng ca cùng AR |
| 400 | Ret10 − Full | — | -0.059 | Hiệu hai trung bình |
| 400 | Ret10 − Cut | — | 0.047 | Hiệu hai trung bình |
| 400 | Zero − Full | — | -0.086 | Hiệu hai trung bình |
| 400 | Zero − Cut | — | 0.020 | Hiệu hai trung bình |
| 3000 | Cut − Full | 50 | -0.092 [-0.132, -0.051] | Ghép từng ca cùng AR |
| 3000 | Ret10 − Full | — | -0.034 | Hiệu hai trung bình |
| 3000 | Ret10 − Cut | — | 0.058 | Hiệu hai trung bình |
| 3000 | Zero − Full | — | -0.110 | Hiệu hai trung bình |
| 3000 | Zero − Cut | — | -0.019 | Hiệu hai trung bình |
| 13000 | Cut − Full | 50 | -0.078 [-0.117, -0.040] | Ghép từng ca cùng AR |
| 13000 | Ret10 − Full | — | 0.037 | Hiệu hai trung bình |
| 13000 | Ret10 − Cut | — | 0.115 | Hiệu hai trung bình |
| 13000 | Zero − Full | — | -0.139 | Hiệu hai trung bình |
| 13000 | Zero − Cut | — | -0.061 | Hiệu hai trung bình |
| 25000 | Cut − Full | 50 | -0.019 [-0.071, 0.033] | Ghép từng ca cùng AR |
| 25000 | Ret10 − Full | — | 0.069 | Hiệu hai trung bình |
| 25000 | Ret10 − Cut | — | 0.088 | Hiệu hai trung bình |
| 25000 | Zero − Full | — | -0.125 | Hiệu hai trung bình |
| 25000 | Zero − Cut | — | -0.107 | Hiệu hai trung bình |

![F1 · τ effective theo budget và chênh lệch Full/Zero/Cut trên VDC50. Điểm rỗng ở panel contrast là hiệu hai trung bình](figures/F1_campaign.png)

F1 · τ effective theo budget và chênh lệch Full/Zero/Cut trên VDC50. Điểm rỗng ở panel contrast là hiệu hai trung bình. [PDF](figures/F1_campaign.pdf)

![F2 · Sáu mức retention trên VDC50. ESR và DSR ghép với AR của từng lượt. Thanh CI 95% xuất hiện ở những ô còn dữ liệu cần thiết](figures/F2_campaign.png)

F2 · Sáu mức retention trên VDC50. ESR và DSR ghép với AR của từng lượt. Thanh CI 95% xuất hiện ở những ô còn dữ liệu cần thiết. [PDF](figures/F2_campaign.pdf)

## 4. Nhóm 1A-FA · Tốc độ triển khai

Đối chiếu `vdflash_fa` với sweep `sdpa` tại 13K và 25K trên GPU ghi ở từng ô. Mỗi tỷ số dùng AR của chính lượt. Những ô ESR có cận dưới CI 95% trên 1× đạt ngưỡng tăng tốc end-to-end của template. Điểm ước lượng quanh 1× chỉ mô tả phiên đo. Bảng tổng latency dùng timer sinh đầu ra và đơn vị giây.

| Budget | Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | AR tổng (s) | Spec tổng (s) | Spec decode (s) | KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 13000 | Full | [vdc50_13000_fa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.225 [1.163, 1.293] | 2.225 [2.163, 2.293] | 1.039 [1.029, 1.049] | 1.146 [1.112, 1.181] | 16% | 5.884 | 5.674 | 1.732 | 39.69 |
| 13000 | Ret10 | [p1-001](../../../results/checkpoint_followup_campaign_20261205/p1-001/summary.json) · vdflash_fa · 3090 | 50 | 50 | 1.282 | 2.282 | 1.058 | 1.217 | 26% | 5.741 | 5.431 | 1.588 | 4.45 |
| 13000 | Cut | [p1-001](../../../results/checkpoint_followup_campaign_20261205/p1-001/summary.json) · vdflash_fa · 3090 | 50 | 50 | 1.176 | 2.176 | 1.047 | 1.167 | 22% | 5.741 | 5.491 | 1.653 | 0.54 |
| 25000 | Full | [vdc50_25000_fa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.248 [1.198, 1.297] | 2.248 [2.198, 2.297] | 1.009 [1.004, 1.014] | 1.070 [1.045, 1.095] | 10% | 10.238 | 10.150 | 2.087 | 72.84 |
| 25000 | Ret10 | [p1-002](../../../results/checkpoint_followup_campaign_20261205/p1-002/summary.json) · vdflash_fa · 3090 | 50 | 50 | 1.350 | 2.350 | 1.031 | 1.182 | 18% | 10.012 | 9.710 | 1.860 | 7.77 |
| 25000 | Cut | [p1-002](../../../results/checkpoint_followup_campaign_20261205/p1-002/summary.json) · vdflash_fa · 3090 | 50 | 50 | 1.223 | 2.223 | 1.024 | 1.131 | 18% | 10.012 | 9.777 | 1.947 | 0.54 |

Cận dưới ESR vượt 1× ở 2/2 ô có CI (13000 Full, 25000 Full). Có 4 ô chỉ còn trung bình, gồm 4 ô trên 1× (13000 Ret10, 13000 Cut, 25000 Ret10, 25000 Cut). Bảng dưới giữ phân rã latency đo được và số mẫu có ESR < 1× khi có dữ liệu từng ca. Peak allocated là số đo toàn phiên, bao gồm các checkpoint cùng nạp nếu có.

| Backend | Budget | Arm | Prefill (s) | Select (s) | Draft (s) | Verify (s) | Peak phiên GiB | N ESR < 1× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sdpa | 13000 | Full | 3.809 | 0.000 | 0.184 | 3.539 | 12.32 | 50 |
| sdpa | 13000 | Ret10 | — | — | — | — | 11.84 | — |
| sdpa | 13000 | Cut | 3.805 | 0.000 | 0.146 | 3.668 | 12.32 | 50 |
| sdpa | 25000 | Full | 7.804 | 0.000 | 0.224 | 5.893 | 14.94 | 50 |
| sdpa | 25000 | Ret10 | — | — | — | — | 14.46 | — |
| sdpa | 25000 | Cut | 7.797 | 0.000 | 0.146 | 5.966 | 14.94 | 50 |
| vdflash_fa | 13000 | Full | 3.942 | 0.000 | 0.189 | 1.527 | 12.32 | 6 |
| vdflash_fa | 13000 | Ret10 | — | — | — | — | 11.84 | — |
| vdflash_fa | 13000 | Cut | — | — | — | — | 11.84 | — |
| vdflash_fa | 25000 | Full | 8.062 | 0.000 | 0.225 | 1.847 | 14.94 | 17 |
| vdflash_fa | 25000 | Ret10 | — | — | — | — | 14.46 | — |
| vdflash_fa | 25000 | Cut | — | — | — | — | 14.46 | — |

![F4 · ESR, DSR, timer, bộ đệm draft KV và peak allocated. Panel latency sử dụng các scope timer riêng](figures/F4_campaign.png)

F4 · ESR, DSR, timer, bộ đệm draft KV và peak allocated. Panel latency sử dụng các scope timer riêng. [PDF](figures/F4_campaign.pdf)

## 7. Nhóm 3 · Chất lượng và held-out

Full, Ret10 và Cut chạy `sdpa` trên RTX A4000 với 12 frame trong config. Giới hạn sinh lần lượt là 128 token cho VideoChair/VidHalluc và 64 cho MVBench. Parity là tỷ lệ trùng toàn bộ chuỗi token với AR cùng lượt. Các trường độ dài đầu ra và điểm tác vụ của lượt bổ sung đã thiếu sau nén. Các điểm tác vụ bên dưới chỉ lấy từ scorer đúng phiên timing, dùng bootstrap theo cụm video.

### VideoChair

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [videochair](../../../results/sparrow_e2_3b_eval_20261204/videochair/samples.jsonl) · sdpa · A4000 | 100 | 100 | 1.493 [1.428, 1.563] | 2.493 [2.428, 2.563] | 1.323 [1.293, 1.354] | 1.496 [1.445, 1.551] | 22% | 116.3 / 117.4 | 1596.0 [1596, 1596] |
| Ret10 | [p3-036](../../../results/checkpoint_followup_campaign_20261205/p3-036/summary.json) · sdpa · A4000 | 100 | 100 | 1.477 | 2.477 | 1.339 | 1.542 | 22% | — / — | 1596.0 [1596, 1596] |
| Cut | [videochair](../../../results/sparrow_e2_3b_eval_20261204/videochair/samples.jsonl) · sdpa · A4000 | 100 | 100 | 1.389 [1.325, 1.454] | 2.389 [2.325, 2.454] | 1.291 [1.263, 1.319] | 1.440 [1.392, 1.488] | 22% | 116.3 / 117.4 | 1596.0 [1596, 1596] |

| Metric | Arm | N điểm | AR % | Spec % | Δ điểm phần trăm [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| rouge_l_max | Full | 100 | 14.47 | 14.24 | -0.23 [-0.65, 0.13] |
| rouge_l_max | Ret10 | — | — | — | — |
| rouge_l_max | Cut | 100 | 14.47 | 14.24 | -0.23 [-0.65, 0.13] |
| gt_object_recall | Full | 100 | 16.02 | 16.17 | 0.15 [-0.34, 0.69] |
| gt_object_recall | Ret10 | — | — | — | — |
| gt_object_recall | Cut | 100 | 16.02 | 16.17 | 0.15 [-0.34, 0.69] |

### VidHalluc

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [vidhalluc](../../../results/sparrow_e2_3b_eval_20261204/vidhalluc/samples.jsonl) · sdpa · A4000 | 100 | 97 | 0.985 [0.881, 1.105] | 1.985 [1.881, 2.105] | 1.031 [1.015, 1.047] | 1.268 [1.192, 1.346] | 92% | 13.9 / 14.3 | 1533.7 [1404, 1620] |
| Ret10 | [p3-037](../../../results/checkpoint_followup_campaign_20261205/p3-037/summary.json) · sdpa · A4000 | 100 | 97 | 1.011 | 2.011 | 1.044 | 1.320 | 92% | — / — | 1533.7 [1404, 1620] |
| Cut | [vidhalluc](../../../results/sparrow_e2_3b_eval_20261204/vidhalluc/samples.jsonl) · sdpa · A4000 | 100 | 97 | 1.018 [0.891, 1.156] | 2.018 [1.891, 2.156] | 1.035 [1.019, 1.051] | 1.307 [1.229, 1.388] | 92% | 13.9 / 14.3 | 1533.7 [1404, 1620] |

| Metric | Arm | N điểm | AR % | Spec % | Δ điểm phần trăm [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| accuracy | Full | 100 | 81.00 | 81.00 | 0.00 [0.00, 0.00] |
| accuracy | Ret10 | — | — | — | — |
| accuracy | Cut | 100 | 81.00 | 81.00 | 0.00 [0.00, 0.00] |

### MVBench

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [mvbench](../../../results/sparrow_e2_3b_eval_20261204/mvbench/samples.jsonl) · sdpa · A4000 | 500 | 218 | 0.625 [0.534, 0.722] | 1.625 [1.534, 1.722] | 0.989 [0.984, 0.995] | 0.798 [0.765, 0.835] | 100% | 4.1 / 4.1 | 1630.9 [1584, 1716] |
| Ret10 | [p3-035](../../../results/checkpoint_followup_campaign_20261205/p3-035/summary.json) · sdpa · A4000 | 500 | 218 | 0.804 | 1.804 | 0.996 | 0.924 | 100% | — / — | 1630.9 [1584, 1716] |
| Cut | [mvbench](../../../results/sparrow_e2_3b_eval_20261204/mvbench/samples.jsonl) · sdpa · A4000 | 500 | 218 | 0.849 [0.754, 0.942] | 1.849 [1.754, 1.942] | 1.001 [0.995, 1.006] | 0.904 [0.863, 0.947] | 100% | 4.1 / 4.1 | 1630.9 [1584, 1716] |

| Metric | Arm | N điểm | AR % | Spec % | Δ điểm phần trăm [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| accuracy | Full | 500 | 64.20 | 64.20 | 0.00 [0.00, 0.00] |
| accuracy | Ret10 | — | — | — | — |
| accuracy | Cut | 500 | 64.20 | 64.20 | 0.00 [0.00, 0.00] |

Các arm MVBench ở cả năm checkpoint đạt 100% parity trong phiên timing. Với scorer xác định dùng cùng chuỗi đầu ra, parity này kéo theo cùng điểm với AR cho các ca đó. Ô điểm để trống khi thiếu kết quả scorer số tuyệt đối. VideoChair và VidHalluc cần dữ liệu dự đoán và scorer cho những arm có lệch token. [Bảng điểm, nguồn và ô chưa khôi phục](tables/campaign_timing_quality.csv).

![F6 · Điểm tác vụ so với AR nếu có scorer, cùng parity và ESR của cả ba arm](figures/F6_campaign.png)

F6 · Điểm tác vụ so với AR nếu có scorer, cùng parity và ESR của cả ba arm. [PDF](figures/F6_campaign.pdf)
