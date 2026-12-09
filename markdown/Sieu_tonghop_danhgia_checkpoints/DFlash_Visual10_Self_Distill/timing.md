## 3. Nhóm 1A · Visual retention

Target nhận toàn bộ video ở mọi arm. Full và Zero giữ các vị trí visual, Zero đặt feature visual ở drafter về 0, còn Cut bỏ các vị trí đó. Ret10/25/50/75 dùng selector `temporal_spatial`. N nhận diện số ca đã audit, N τ đếm ca có vòng xác minh hợp lệ. ESR và DSR tính tỷ số AR/spec theo từng ca cùng lượt trước khi lấy trung bình. Các ô có ngoặc vuông mang CI bootstrap 95% từ hồ sơ từng mẫu lịch sử. Hình và bảng dùng trung bình theo mẫu cho cả hai τ. Với summary nén, τ proposal = τ effective − 1 do mỗi vòng hợp lệ có một target bonus token. Các tổng hợp nén giữ số trung bình toàn độ chính xác và thiếu CI từng arm. N τ và số visual token được đối chiếu từ toàn bộ ID và parity trong log. Số token giữ của lượt nén được tính từ số token ở log và quy tắc làm tròn lên của selector.

[Bảng nguồn, GPU, N theo metric và SHA-256](tables/campaign_timing_summary.csv) · [Các contrast và phạm vi ghép](tables/campaign_timing_contrasts.csv).

| Budget | Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Visual giữ, TB | KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Full | [p2-021](../../../results/checkpoint_followup_campaign_20261205/p2-021/summary.json) · sdpa · A4000 | 50 | 50 | 1.553 | 2.553 | 1.681 | 1.812 | 22% | 398.7 | 1.68 |
| 400 | Ret75 | [p2-021](../../../results/checkpoint_followup_campaign_20261205/p2-021/summary.json) · sdpa · A4000 | 50 | 50 | 1.564 | 2.564 | 1.692 | 1.820 | 22% | 299.1 | 1.39 |
| 400 | Ret50 | [p2-021](../../../results/checkpoint_followup_campaign_20261205/p2-021/summary.json) · sdpa · A4000 | 50 | 50 | 1.562 | 2.562 | 1.695 | 1.830 | 22% | 199.4 | 1.10 |
| 400 | Ret25 | [p2-021](../../../results/checkpoint_followup_campaign_20261205/p2-021/summary.json) · sdpa · A4000 | 50 | 50 | 1.552 | 2.552 | 1.687 | 1.825 | 22% | 99.8 | 0.80 |
| 400 | Ret10 | [vdc50_400_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.540 [1.453, 1.632] | 2.540 [2.453, 2.632] | 1.677 [1.627, 1.735] | 1.800 [1.732, 1.875] | 22% | 40.2 | 0.63 |
| 400 | Cut | [p2-021](../../../results/checkpoint_followup_campaign_20261205/p2-021/summary.json) · sdpa · A4000 | 50 | 50 | 1.469 | 2.469 | 1.656 | 1.782 | 22% | 0.0 | 0.51 |
| 400 | Zero | [p2-025](../../../results/checkpoint_followup_campaign_20261205/p2-025/summary.json) · sdpa · A4000 | 50 | 50 | 1.477 | 2.477 | 1.664 | 1.781 | 22% | 398.7 | 1.68 |
| 3000 | Full | [p2-022](../../../results/checkpoint_followup_campaign_20261205/p2-022/summary.json) · sdpa · A4000 | 50 | 50 | 1.400 | 2.400 | 1.160 | 1.299 | 28% | 3082.0 | 9.57 |
| 3000 | Ret75 | [p2-022](../../../results/checkpoint_followup_campaign_20261205/p2-022/summary.json) · sdpa · A4000 | 50 | 50 | 1.420 | 2.420 | 1.168 | 1.314 | 28% | 2311.5 | 7.31 |
| 3000 | Ret50 | [p2-022](../../../results/checkpoint_followup_campaign_20261205/p2-022/summary.json) · sdpa · A4000 | 50 | 50 | 1.436 | 2.436 | 1.173 | 1.323 | 28% | 1541.0 | 5.05 |
| 3000 | Ret25 | [p2-022](../../../results/checkpoint_followup_campaign_20261205/p2-022/summary.json) · sdpa · A4000 | 50 | 50 | 1.436 | 2.436 | 1.174 | 1.327 | 28% | 770.5 | 2.79 |
| 3000 | Ret10 | [vdc50_3000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.428 [1.356, 1.504] | 2.428 [2.356, 2.504] | 1.131 [1.113, 1.150] | 1.252 [1.215, 1.291] | 28% | 308.6 | 1.44 |
| 3000 | Cut | [p2-022](../../../results/checkpoint_followup_campaign_20261205/p2-022/summary.json) · sdpa · A4000 | 50 | 50 | 1.352 | 2.352 | 1.152 | 1.286 | 28% | 0.0 | 0.54 |
| 3000 | Zero | [p2-026](../../../results/checkpoint_followup_campaign_20261205/p2-026/summary.json) · sdpa · A4000 | 50 | 50 | 1.329 | 2.329 | 1.146 | 1.271 | 28% | 3082.0 | 9.57 |
| 13000 | Full | [p1-003](../../../results/checkpoint_followup_campaign_20261205/p1-003/summary.json) · sdpa · 3090 | 50 | 50 | 1.242 | 2.242 | 0.766 | 0.531 | 14% | 13362.2 | 39.69 |
| 13000 | Ret75 | [p2-023](../../../results/checkpoint_followup_campaign_20261205/p2-023/summary.json) · sdpa · 3090 | 50 | 50 | 1.271 | 2.271 | 0.770 | 0.535 | 14% | 10021.7 | 29.90 |
| 13000 | Ret50 | [p2-023](../../../results/checkpoint_followup_campaign_20261205/p2-023/summary.json) · sdpa · 3090 | 50 | 50 | 1.286 | 2.286 | 0.774 | 0.540 | 14% | 6681.1 | 20.11 |
| 13000 | Ret25 | [p2-023](../../../results/checkpoint_followup_campaign_20261205/p2-023/summary.json) · sdpa · 3090 | 50 | 50 | 1.323 | 2.323 | 0.780 | 0.550 | 14% | 3340.6 | 10.33 |
| 13000 | Ret10 | [vdc50_13000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.315 [1.257, 1.371] | 2.315 [2.257, 2.371] | 0.774 [0.764, 0.783] | 0.543 [0.528, 0.556] | 14% | 1336.4 | 4.45 |
| 13000 | Cut | [p1-003](../../../results/checkpoint_followup_campaign_20261205/p1-003/summary.json) · sdpa · 3090 | 50 | 50 | 1.219 | 2.219 | 0.769 | 0.534 | 14% | 0.0 | 0.54 |
| 13000 | Zero | [p2-027](../../../results/checkpoint_followup_campaign_20261205/p2-027/summary.json) · sdpa · 3090 | 50 | 50 | 1.175 | 2.175 | 0.755 | 0.513 | 14% | 13362.2 | 39.69 |
| 25000 | Full | [p1-004](../../../results/checkpoint_followup_campaign_20261205/p1-004/summary.json) · sdpa · 3090 | 50 | 50 | 1.192 | 2.192 | 0.723 | 0.370 | 20% | 24678.6 | 72.83 |
| 25000 | Ret75 | [p2-024](../../../results/checkpoint_followup_campaign_20261205/p2-024/summary.json) · sdpa · 3090 | 50 | 50 | 1.232 | 2.232 | 0.727 | 0.376 | 20% | 18508.9 | 54.76 |
| 25000 | Ret50 | [p2-024](../../../results/checkpoint_followup_campaign_20261205/p2-024/summary.json) · sdpa · 3090 | 50 | 50 | 1.279 | 2.279 | 0.735 | 0.385 | 20% | 12339.3 | 36.68 |
| 25000 | Ret25 | [p2-024](../../../results/checkpoint_followup_campaign_20261205/p2-024/summary.json) · sdpa · 3090 | 50 | 50 | 1.318 | 2.318 | 0.740 | 0.392 | 20% | 6169.6 | 18.61 |
| 25000 | Ret10 | [vdc50_25000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.344 [1.281, 1.409] | 2.344 [2.281, 2.409] | 0.735 [0.727, 0.743] | 0.385 [0.374, 0.396] | 20% | 2468.5 | 7.77 |
| 25000 | Cut | [p1-004](../../../results/checkpoint_followup_campaign_20261205/p1-004/summary.json) · sdpa · 3090 | 50 | 50 | 1.248 | 2.248 | 0.734 | 0.383 | 20% | 0.0 | 0.53 |
| 25000 | Zero | [p2-028](../../../results/checkpoint_followup_campaign_20261205/p2-028/summary.json) · sdpa · 3090 | 50 | 50 | 1.151 | 2.151 | 0.714 | 0.360 | 20% | 24678.6 | 72.83 |

### Chênh lệch τ theo arm

Chênh lệch giữ CI khi có ghép từng mẫu và cùng AR ở phiên nguồn. Các phép trừ trung bình khác lượt hoặc chỉ còn summary được dùng để mô tả. Bảng bên dưới hiển thị cỡ mẫu ghép khi nguồn còn số đếm. CI cặp Cut–Full từ summary mới được lưu riêng trong CSV vì routine nguồn chỉ giữ các ca mà cả hai arm có greedy parity với AR, với N riêng theo metric.

| Budget | Contrast | N ghép | Δ τ effective | Phạm vi |
| --- | --- | --- | --- | --- |
| 400 | Cut − Full | — | -0.084 | Hiệu hai trung bình |
| 400 | Ret10 − Full | — | -0.013 | Hiệu hai trung bình |
| 400 | Ret10 − Cut | — | 0.070 | Hiệu hai trung bình |
| 400 | Zero − Full | — | -0.076 | Hiệu hai trung bình |
| 400 | Zero − Cut | — | 0.008 | Hiệu hai trung bình |
| 3000 | Cut − Full | — | -0.048 | Hiệu hai trung bình |
| 3000 | Ret10 − Full | — | 0.028 | Hiệu hai trung bình |
| 3000 | Ret10 − Cut | — | 0.076 | Hiệu hai trung bình |
| 3000 | Zero − Full | — | -0.070 | Hiệu hai trung bình |
| 3000 | Zero − Cut | — | -0.023 | Hiệu hai trung bình |
| 13000 | Cut − Full | — | -0.023 | Hiệu hai trung bình |
| 13000 | Ret10 − Full | — | 0.073 | Hiệu hai trung bình |
| 13000 | Ret10 − Cut | — | 0.096 | Hiệu hai trung bình |
| 13000 | Zero − Full | — | -0.067 | Hiệu hai trung bình |
| 13000 | Zero − Cut | — | -0.044 | Hiệu hai trung bình |
| 25000 | Cut − Full | — | 0.056 | Hiệu hai trung bình |
| 25000 | Ret10 − Full | — | 0.152 | Hiệu hai trung bình |
| 25000 | Ret10 − Cut | — | 0.096 | Hiệu hai trung bình |
| 25000 | Zero − Full | — | -0.041 | Hiệu hai trung bình |
| 25000 | Zero − Cut | — | -0.097 | Hiệu hai trung bình |

![F1 · τ effective theo budget và chênh lệch Full/Zero/Cut trên VDC50. Điểm rỗng ở panel contrast là hiệu hai trung bình](figures/F1_campaign.png)

F1 · τ effective theo budget và chênh lệch Full/Zero/Cut trên VDC50. Điểm rỗng ở panel contrast là hiệu hai trung bình. [PDF](figures/F1_campaign.pdf)

![F2 · Sáu mức retention trên VDC50. ESR và DSR ghép với AR của từng lượt. Thanh CI 95% xuất hiện ở những ô còn dữ liệu cần thiết](figures/F2_campaign.png)

F2 · Sáu mức retention trên VDC50. ESR và DSR ghép với AR của từng lượt. Thanh CI 95% xuất hiện ở những ô còn dữ liệu cần thiết. [PDF](figures/F2_campaign.pdf)

## 4. Nhóm 1A-FA · Tốc độ triển khai

Đối chiếu `vdflash_fa` với sweep `sdpa` tại 13K và 25K trên GPU ghi ở từng ô. Mỗi tỷ số dùng AR của chính lượt. Những ô ESR có cận dưới CI 95% trên 1× đạt ngưỡng tăng tốc end-to-end của template. Điểm ước lượng quanh 1× chỉ mô tả phiên đo. Bảng tổng latency dùng timer sinh đầu ra và đơn vị giây.

| Budget | Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | AR tổng (s) | Spec tổng (s) | Spec decode (s) | KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 13000 | Full | [p1-001](../../../results/checkpoint_followup_campaign_20261205/p1-001/summary.json) · vdflash_fa · 3090 | 50 | 50 | 1.234 | 2.234 | 1.045 | 1.161 | 16% | 5.741 | 5.498 | 1.657 | 39.69 |
| 13000 | Ret10 | [vdc50_13000_fa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.312 [1.242, 1.382] | 2.312 [2.242, 2.382] | 1.053 [1.044, 1.062] | 1.204 [1.167, 1.239] | 20% | 5.884 | 5.593 | 1.649 | 4.45 |
| 13000 | Cut | [p1-001](../../../results/checkpoint_followup_campaign_20261205/p1-001/summary.json) · vdflash_fa · 3090 | 50 | 50 | 1.200 | 2.200 | 1.050 | 1.184 | 16% | 5.741 | 5.475 | 1.630 | 0.54 |
| 25000 | Full | [p1-002](../../../results/checkpoint_followup_campaign_20261205/p1-002/summary.json) · vdflash_fa · 3090 | 50 | 50 | 1.191 | 2.191 | 1.011 | 1.068 | 24% | 10.012 | 9.902 | 2.055 | 72.84 |
| 25000 | Ret10 | [vdc50_25000_fa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.364 [1.314, 1.413] | 2.364 [2.314, 2.413] | 1.026 [1.021, 1.030] | 1.164 [1.139, 1.189] | 22% | 10.238 | 9.985 | 1.917 | 7.77 |
| 25000 | Cut | [p1-002](../../../results/checkpoint_followup_campaign_20261205/p1-002/summary.json) · vdflash_fa · 3090 | 50 | 50 | 1.242 | 2.242 | 1.026 | 1.135 | 26% | 10.012 | 9.767 | 1.938 | 0.54 |

Cận dưới ESR vượt 1× ở 2/2 ô có CI (13000 Ret10, 25000 Ret10). Có 4 ô chỉ còn trung bình, gồm 4 ô trên 1× (13000 Full, 13000 Cut, 25000 Full, 25000 Cut). Bảng dưới giữ phân rã latency đo được và số mẫu có ESR < 1× khi có dữ liệu từng ca. Peak allocated là số đo toàn phiên, bao gồm các checkpoint cùng nạp nếu có.

| Backend | Budget | Arm | Prefill (s) | Select (s) | Draft (s) | Verify (s) | Peak phiên GiB | N ESR < 1× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sdpa | 13000 | Full | — | — | — | — | 11.84 | — |
| sdpa | 13000 | Ret10 | 3.807 | 0.002 | 0.142 | 3.471 | 12.32 | 50 |
| sdpa | 13000 | Cut | — | — | — | — | 11.84 | — |
| sdpa | 25000 | Full | — | — | — | — | 14.46 | — |
| sdpa | 25000 | Ret10 | 7.795 | 0.004 | 0.145 | 5.671 | 14.94 | 50 |
| sdpa | 25000 | Cut | — | — | — | — | 14.46 | — |
| vdflash_fa | 13000 | Full | — | — | — | — | 11.84 | — |
| vdflash_fa | 13000 | Ret10 | 3.941 | 0.003 | 0.146 | 1.487 | 12.32 | 2 |
| vdflash_fa | 13000 | Cut | — | — | — | — | 11.84 | — |
| vdflash_fa | 25000 | Full | — | — | — | — | 14.46 | — |
| vdflash_fa | 25000 | Ret10 | 8.065 | 0.003 | 0.143 | 1.760 | 14.94 | 3 |
| vdflash_fa | 25000 | Cut | — | — | — | — | 14.46 | — |

![F4 · ESR, DSR, timer, bộ đệm draft KV và peak allocated. Panel latency sử dụng các scope timer riêng](figures/F4_campaign.png)

F4 · ESR, DSR, timer, bộ đệm draft KV và peak allocated. Panel latency sử dụng các scope timer riêng. [PDF](figures/F4_campaign.pdf)

## 7. Nhóm 3 · Chất lượng và held-out

Full, Ret10 và Cut chạy `sdpa` trên RTX A4000 với 12 frame trong config. Giới hạn sinh lần lượt là 128 token cho VideoChair/VidHalluc và 64 cho MVBench. Parity là tỷ lệ trùng toàn bộ chuỗi token với AR cùng lượt. Các trường độ dài đầu ra và điểm tác vụ của lượt bổ sung đã thiếu sau nén. Các điểm tác vụ bên dưới chỉ lấy từ scorer đúng phiên timing, dùng bootstrap theo cụm video.

### VideoChair

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [p3-036](../../../results/checkpoint_followup_campaign_20261205/p3-036/summary.json) · sdpa · A4000 | 100 | 100 | 1.521 | 2.521 | 1.363 | 1.564 | 22% | — / — | 1596.0 [1596, 1596] |
| Ret10 | [videochair](../../../results/sparrow_e2_3b_eval_20261204/videochair/samples.jsonl) · sdpa · A4000 | 100 | 100 | 1.544 [1.485, 1.609] | 2.544 [2.485, 2.609] | 1.343 [1.314, 1.372] | 1.532 [1.480, 1.585] | 22% | 116.3 / 117.4 | 1596.0 [1596, 1596] |
| Cut | [p3-036](../../../results/checkpoint_followup_campaign_20261205/p3-036/summary.json) · sdpa · A4000 | 100 | 100 | 1.464 | 2.464 | 1.347 | 1.532 | 22% | — / — | 1596.0 [1596, 1596] |

| Metric | Arm | N điểm | AR % | Spec % | Δ điểm phần trăm [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| rouge_l_max | Full | — | — | — | — |
| rouge_l_max | Ret10 | 100 | 14.47 | 14.24 | -0.23 [-0.65, 0.13] |
| rouge_l_max | Cut | — | — | — | — |
| gt_object_recall | Full | — | — | — | — |
| gt_object_recall | Ret10 | 100 | 16.02 | 16.17 | 0.15 [-0.34, 0.69] |
| gt_object_recall | Cut | — | — | — | — |

### VidHalluc

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [p3-037](../../../results/checkpoint_followup_campaign_20261205/p3-037/summary.json) · sdpa · A4000 | 100 | 97 | 0.996 | 1.996 | 1.037 | 1.270 | 92% | — / — | 1533.7 [1404, 1620] |
| Ret10 | [vidhalluc](../../../results/sparrow_e2_3b_eval_20261204/vidhalluc/samples.jsonl) · sdpa · A4000 | 100 | 97 | 1.047 [0.954, 1.144] | 2.047 [1.954, 2.144] | 1.034 [1.017, 1.051] | 1.334 [1.250, 1.421] | 92% | 13.9 / 14.3 | 1533.7 [1404, 1620] |
| Cut | [p3-037](../../../results/checkpoint_followup_campaign_20261205/p3-037/summary.json) · sdpa · A4000 | 100 | 97 | 1.094 | 2.094 | 1.046 | 1.329 | 92% | — / — | 1533.7 [1404, 1620] |

| Metric | Arm | N điểm | AR % | Spec % | Δ điểm phần trăm [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| accuracy | Full | — | — | — | — |
| accuracy | Ret10 | 100 | 81.00 | 81.00 | 0.00 [0.00, 0.00] |
| accuracy | Cut | — | — | — | — |

### MVBench

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [p3-035](../../../results/checkpoint_followup_campaign_20261205/p3-035/summary.json) · sdpa · A4000 | 500 | 218 | 0.576 | 1.576 | 0.994 | 0.836 | 100% | — / — | 1630.9 [1584, 1716] |
| Ret10 | [mvbench](../../../results/sparrow_e2_3b_eval_20261204/mvbench/samples.jsonl) · sdpa · A4000 | 500 | 218 | 0.723 [0.631, 0.816] | 1.723 [1.631, 1.816] | 0.996 [0.991, 1.001] | 0.890 [0.853, 0.931] | 100% | 4.1 / 4.1 | 1630.9 [1584, 1716] |
| Cut | [p3-035](../../../results/checkpoint_followup_campaign_20261205/p3-035/summary.json) · sdpa · A4000 | 500 | 218 | 0.820 | 1.820 | 1.006 | 0.931 | 100% | — / — | 1630.9 [1584, 1716] |

| Metric | Arm | N điểm | AR % | Spec % | Δ điểm phần trăm [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| accuracy | Full | — | — | — | — |
| accuracy | Ret10 | 500 | 64.20 | 64.20 | 0.00 [0.00, 0.00] |
| accuracy | Cut | — | — | — | — |

Các arm MVBench ở cả năm checkpoint đạt 100% parity trong phiên timing. Với scorer xác định dùng cùng chuỗi đầu ra, parity này kéo theo cùng điểm với AR cho các ca đó. Ô điểm để trống khi thiếu kết quả scorer số tuyệt đối. VideoChair và VidHalluc cần dữ liệu dự đoán và scorer cho những arm có lệch token. [Bảng điểm, nguồn và ô chưa khôi phục](tables/campaign_timing_quality.csv).

![F6 · Điểm tác vụ so với AR nếu có scorer, cùng parity và ESR của cả ba arm](figures/F6_campaign.png)

F6 · Điểm tác vụ so với AR nếu có scorer, cùng parity và ESR của cả ba arm. [PDF](figures/F6_campaign.pdf)
