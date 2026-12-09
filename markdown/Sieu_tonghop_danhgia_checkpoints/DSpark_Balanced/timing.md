## 3. Nhóm 1A · Visual retention

Target nhận toàn bộ video ở mọi arm. Full và Zero giữ các vị trí visual, Zero đặt feature visual ở drafter về 0, còn Cut bỏ các vị trí đó. Ret10/25/50/75 dùng selector `temporal_spatial`. N nhận diện số ca đã audit, N τ đếm ca có vòng xác minh hợp lệ. ESR và DSR tính tỷ số AR/spec theo từng ca cùng lượt trước khi lấy trung bình. Các ô có ngoặc vuông mang CI bootstrap 95% từ hồ sơ từng mẫu lịch sử. Hình và bảng dùng trung bình theo mẫu cho cả hai τ. Với summary nén, τ proposal = τ effective − 1 do mỗi vòng hợp lệ có một target bonus token. Các tổng hợp nén giữ số trung bình toàn độ chính xác và thiếu CI từng arm. N τ và số visual token được đối chiếu từ toàn bộ ID và parity trong log. Số token giữ của lượt nén được tính từ số token ở log và quy tắc làm tròn lên của selector.

[Bảng nguồn, GPU, N theo metric và SHA-256](tables/campaign_timing_summary.csv) · [Các contrast và phạm vi ghép](tables/campaign_timing_contrasts.csv).

| Budget | Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Visual giữ, TB | KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Full | [p4-047](../../../results/checkpoint_followup_campaign_20261205/p4-047/summary.json) · sdpa · A4000 | 50 | 50 | 1.095 | 2.095 | 1.411 | 1.474 | 16% | 398.7 | 1.65 |
| 400 | Ret75 | [p4-047](../../../results/checkpoint_followup_campaign_20261205/p4-047/summary.json) · sdpa · A4000 | 50 | 50 | 1.086 | 2.086 | 1.409 | 1.473 | 16% | 299.1 | 1.36 |
| 400 | Ret50 | [p4-047](../../../results/checkpoint_followup_campaign_20261205/p4-047/summary.json) · sdpa · A4000 | 50 | 50 | 1.083 | 2.083 | 1.414 | 1.470 | 16% | 199.4 | 1.07 |
| 400 | Ret25 | [p4-047](../../../results/checkpoint_followup_campaign_20261205/p4-047/summary.json) · sdpa · A4000 | 50 | 50 | 1.057 | 2.057 | 1.396 | 1.452 | 16% | 99.8 | 0.78 |
| 400 | Ret10 | [p4-047](../../../results/checkpoint_followup_campaign_20261205/p4-047/summary.json) · sdpa · A4000 | 50 | 50 | 1.050 | 2.050 | 1.392 | 1.444 | 16% | 40.2 | 0.60 |
| 400 | Cut | [p4-047](../../../results/checkpoint_followup_campaign_20261205/p4-047/summary.json) · sdpa · A4000 | 50 | 50 | 1.018 | 2.018 | 1.374 | 1.422 | 16% | 0.0 | 0.49 |
| 400 | Zero | [p4-051](../../../results/checkpoint_followup_campaign_20261205/p4-051/summary.json) · sdpa · A4000 | 50 | 50 | 1.025 | 2.025 | 1.377 | 1.427 | 16% | 398.7 | 1.65 |
| 3000 | Full | [p4-048](../../../results/checkpoint_followup_campaign_20261205/p4-048/summary.json) · sdpa · A4000 | 50 | 50 | 1.066 | 2.066 | 1.060 | 1.119 | 26% | 3082.0 | 9.54 |
| 3000 | Ret75 | [p4-048](../../../results/checkpoint_followup_campaign_20261205/p4-048/summary.json) · sdpa · A4000 | 50 | 50 | 1.053 | 2.053 | 1.059 | 1.115 | 26% | 2311.5 | 7.28 |
| 3000 | Ret50 | [p4-048](../../../results/checkpoint_followup_campaign_20261205/p4-048/summary.json) · sdpa · A4000 | 50 | 50 | 1.050 | 2.050 | 1.060 | 1.116 | 26% | 1541.0 | 5.02 |
| 3000 | Ret25 | [p4-048](../../../results/checkpoint_followup_campaign_20261205/p4-048/summary.json) · sdpa · A4000 | 50 | 50 | 1.042 | 2.042 | 1.055 | 1.113 | 26% | 770.5 | 2.77 |
| 3000 | Ret10 | [p4-048](../../../results/checkpoint_followup_campaign_20261205/p4-048/summary.json) · sdpa · A4000 | 50 | 50 | 1.034 | 2.034 | 1.056 | 1.111 | 26% | 308.6 | 1.41 |
| 3000 | Cut | [p4-048](../../../results/checkpoint_followup_campaign_20261205/p4-048/summary.json) · sdpa · A4000 | 50 | 50 | 0.950 | 1.950 | 1.029 | 1.066 | 26% | 0.0 | 0.51 |
| 3000 | Zero | [p4-052](../../../results/checkpoint_followup_campaign_20261205/p4-052/summary.json) · sdpa · A4000 | 50 | 50 | 0.988 | 1.988 | 1.031 | 1.075 | 26% | 3082.0 | 9.54 |
| 13000 | Full | [p4-049](../../../results/checkpoint_followup_campaign_20261205/p4-049/summary.json) · sdpa · A4000 | 50 | 50 | 0.938 | 1.938 | 0.782 | 0.560 | 20% | 13362.2 | 39.66 |
| 13000 | Ret75 | [p4-049](../../../results/checkpoint_followup_campaign_20261205/p4-049/summary.json) · sdpa · A4000 | 50 | 50 | 0.943 | 1.943 | 0.782 | 0.562 | 20% | 10021.7 | 29.87 |
| 13000 | Ret50 | [p4-049](../../../results/checkpoint_followup_campaign_20261205/p4-049/summary.json) · sdpa · A4000 | 50 | 50 | 0.921 | 1.921 | 0.780 | 0.559 | 20% | 6681.1 | 20.09 |
| 13000 | Ret25 | [p4-049](../../../results/checkpoint_followup_campaign_20261205/p4-049/summary.json) · sdpa · A4000 | 50 | 50 | 0.924 | 1.924 | 0.783 | 0.563 | 20% | 3340.6 | 10.30 |
| 13000 | Ret10 | [p4-049](../../../results/checkpoint_followup_campaign_20261205/p4-049/summary.json) · sdpa · A4000 | 50 | 50 | 0.902 | 1.902 | 0.782 | 0.559 | 20% | 1336.4 | 4.43 |
| 13000 | Cut | [p4-049](../../../results/checkpoint_followup_campaign_20261205/p4-049/summary.json) · sdpa · A4000 | 50 | 50 | 0.818 | 1.818 | 0.767 | 0.536 | 20% | 0.0 | 0.51 |
| 13000 | Zero | [p4-053](../../../results/checkpoint_followup_campaign_20261205/p4-053/summary.json) · sdpa · A4000 | 50 | 50 | 0.860 | 1.860 | 0.769 | 0.541 | 20% | 13362.2 | 39.66 |
| 25000 | Full | [p4-050](../../../results/checkpoint_followup_campaign_20261205/p4-050/summary.json) · sdpa · 3090 | 50 | 50 | 0.946 | 1.946 | 0.683 | 0.328 | 18% | 24678.6 | 72.81 |
| 25000 | Ret75 | [p4-050](../../../results/checkpoint_followup_campaign_20261205/p4-050/summary.json) · sdpa · 3090 | 50 | 50 | 0.949 | 1.949 | 0.684 | 0.330 | 18% | 18508.9 | 54.73 |
| 25000 | Ret50 | [p4-050](../../../results/checkpoint_followup_campaign_20261205/p4-050/summary.json) · sdpa · 3090 | 50 | 50 | 0.935 | 1.935 | 0.683 | 0.329 | 18% | 12339.3 | 36.66 |
| 25000 | Ret25 | [p4-050](../../../results/checkpoint_followup_campaign_20261205/p4-050/summary.json) · sdpa · 3090 | 50 | 50 | 0.940 | 1.940 | 0.685 | 0.330 | 18% | 6169.6 | 18.58 |
| 25000 | Ret10 | [p4-050](../../../results/checkpoint_followup_campaign_20261205/p4-050/summary.json) · sdpa · 3090 | 50 | 50 | 0.924 | 1.924 | 0.682 | 0.328 | 18% | 2468.5 | 7.74 |
| 25000 | Cut | [p4-050](../../../results/checkpoint_followup_campaign_20261205/p4-050/summary.json) · sdpa · 3090 | 50 | 50 | 0.824 | 1.824 | 0.666 | 0.312 | 18% | 0.0 | 0.51 |
| 25000 | Zero | [p4-054](../../../results/checkpoint_followup_campaign_20261205/p4-054/summary.json) · sdpa · 3090 | 50 | 50 | 0.848 | 1.848 | 0.665 | 0.311 | 18% | 24678.6 | 72.81 |

Zero ở 400, 3K và 13K dùng snapshot HF `66285546…` với fingerprint `f910b318…` trong p4-051/052/053. Full và Cut ở các budget này dùng target local fingerprint `d2ec9f65…`. Chỉ báo từng arm ở ba mốc đó. Zero ở 25K dùng cùng fingerprint target local với sweep nhưng khác lượt chạy.

### Chênh lệch τ theo arm

Chênh lệch giữ CI khi có ghép từng mẫu và cùng AR ở phiên nguồn. Các phép trừ trung bình khác lượt hoặc chỉ còn summary được dùng để mô tả. Bảng bên dưới hiển thị cỡ mẫu ghép khi nguồn còn số đếm. CI cặp Cut–Full từ summary mới được lưu riêng trong CSV vì routine nguồn chỉ giữ các ca mà cả hai arm có greedy parity với AR, với N riêng theo metric.

| Budget | Contrast | N ghép | Δ τ effective | Phạm vi |
| --- | --- | --- | --- | --- |
| 400 | Cut − Full | — | -0.078 | Hiệu hai trung bình |
| 400 | Ret10 − Full | — | -0.046 | Hiệu hai trung bình |
| 400 | Ret10 − Cut | — | 0.032 | Hiệu hai trung bình |
| 3000 | Cut − Full | — | -0.116 | Hiệu hai trung bình |
| 3000 | Ret10 − Full | — | -0.032 | Hiệu hai trung bình |
| 3000 | Ret10 − Cut | — | 0.085 | Hiệu hai trung bình |
| 13000 | Cut − Full | — | -0.120 | Hiệu hai trung bình |
| 13000 | Ret10 − Full | — | -0.036 | Hiệu hai trung bình |
| 13000 | Ret10 − Cut | — | 0.085 | Hiệu hai trung bình |
| 25000 | Cut − Full | — | -0.122 | Hiệu hai trung bình |
| 25000 | Ret10 − Full | — | -0.022 | Hiệu hai trung bình |
| 25000 | Ret10 − Cut | — | 0.100 | Hiệu hai trung bình |
| 25000 | Zero − Full | — | -0.097 | Hiệu hai trung bình |
| 25000 | Zero − Cut | — | 0.025 | Hiệu hai trung bình |

![F1 · τ effective theo budget và chênh lệch Full/Zero/Cut trên VDC50. Điểm rỗng ở panel contrast là hiệu hai trung bình](figures/F1_campaign.png)

F1 · τ effective theo budget và chênh lệch Full/Zero/Cut trên VDC50. Điểm rỗng ở panel contrast là hiệu hai trung bình. [PDF](figures/F1_campaign.pdf)

![F2 · Sáu mức retention trên VDC50. ESR và DSR ghép với AR của từng lượt. Thanh CI 95% xuất hiện ở những ô còn dữ liệu cần thiết](figures/F2_campaign.png)

F2 · Sáu mức retention trên VDC50. ESR và DSR ghép với AR của từng lượt. Thanh CI 95% xuất hiện ở những ô còn dữ liệu cần thiết. [PDF](figures/F2_campaign.pdf)

## 4. Nhóm 1A-FA · Tốc độ triển khai

Đối chiếu `vdflash_fa` với sweep `sdpa` tại 13K và 25K trên GPU ghi ở từng ô. Mỗi tỷ số dùng AR của chính lượt. Những ô ESR có cận dưới CI 95% trên 1× đạt ngưỡng tăng tốc end-to-end của template. Điểm ước lượng quanh 1× chỉ mô tả phiên đo. Bảng tổng latency dùng timer sinh đầu ra và đơn vị giây.

| Budget | Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | AR tổng (s) | Spec tổng (s) | Spec decode (s) | KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 13000 | Full | [p4-042](../../../results/checkpoint_followup_campaign_20261205/p4-042/summary.json) · vdflash_fa · A4000 | 50 | 50 | 0.958 | 1.958 | 1.017 | 1.149 | 22% | 11.885 | 11.709 | 3.129 | 39.66 |
| 13000 | Ret10 | [p4-042](../../../results/checkpoint_followup_campaign_20261205/p4-042/summary.json) · vdflash_fa · A4000 | 50 | 50 | 0.912 | 1.912 | 1.014 | 1.148 | 26% | 11.885 | 11.736 | 3.124 | 4.43 |
| 13000 | Cut | [p4-042](../../../results/checkpoint_followup_campaign_20261205/p4-042/summary.json) · vdflash_fa · A4000 | 50 | 50 | 0.846 | 1.846 | 1.006 | 1.116 | 24% | 11.885 | 11.837 | 3.219 | 0.51 |
| 25000 | Full | [p4-043](../../../results/checkpoint_followup_campaign_20261205/p4-043/summary.json) · vdflash_fa · 3090 | 50 | 50 | 0.950 | 1.950 | 0.992 | 0.978 | 20% | 10.028 | 10.112 | 2.261 | 72.81 |
| 25000 | Ret10 | [p4-043](../../../results/checkpoint_followup_campaign_20261205/p4-043/summary.json) · vdflash_fa · 3090 | 50 | 50 | 0.937 | 1.937 | 0.999 | 1.010 | 16% | 10.028 | 10.040 | 2.192 | 7.74 |
| 25000 | Cut | [p4-043](../../../results/checkpoint_followup_campaign_20261205/p4-043/summary.json) · vdflash_fa · 3090 | 50 | 50 | 0.832 | 1.832 | 0.990 | 0.965 | 20% | 10.028 | 10.134 | 2.294 | 0.51 |

Cận dưới ESR vượt 1× ở 0/0 ô có CI. Có 6 ô chỉ còn trung bình, gồm 3 ô trên 1× (13000 Full, 13000 Ret10, 13000 Cut). Bảng dưới giữ phân rã latency đo được và số mẫu có ESR < 1× khi có dữ liệu từng ca. Peak allocated là số đo toàn phiên, bao gồm các checkpoint cùng nạp nếu có.

| Backend | Budget | Arm | Prefill (s) | Select (s) | Draft (s) | Verify (s) | Peak phiên GiB | N ESR < 1× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sdpa | 13000 | Full | — | — | — | — | 11.51 | — |
| sdpa | 13000 | Ret10 | — | — | — | — | 11.51 | — |
| sdpa | 13000 | Cut | — | — | — | — | 11.51 | — |
| sdpa | 25000 | Full | — | — | — | — | 14.13 | — |
| sdpa | 25000 | Ret10 | — | — | — | — | 14.13 | — |
| sdpa | 25000 | Cut | — | — | — | — | 14.13 | — |
| vdflash_fa | 13000 | Full | — | — | — | — | 11.51 | — |
| vdflash_fa | 13000 | Ret10 | — | — | — | — | 11.51 | — |
| vdflash_fa | 13000 | Cut | — | — | — | — | 11.51 | — |
| vdflash_fa | 25000 | Full | — | — | — | — | 14.13 | — |
| vdflash_fa | 25000 | Ret10 | — | — | — | — | 14.13 | — |
| vdflash_fa | 25000 | Cut | — | — | — | — | 14.13 | — |

![F4 · ESR, DSR, timer, bộ đệm draft KV và peak allocated. Panel latency sử dụng các scope timer riêng](figures/F4_campaign.png)

F4 · ESR, DSR, timer, bộ đệm draft KV và peak allocated. Panel latency sử dụng các scope timer riêng. [PDF](figures/F4_campaign.pdf)

## 7. Nhóm 3 · Chất lượng và held-out

Full, Ret10 và Cut chạy `sdpa` trên RTX A4000 với 12 frame trong config. Giới hạn sinh lần lượt là 128 token cho VideoChair/VidHalluc và 64 cho MVBench. Parity là tỷ lệ trùng toàn bộ chuỗi token với AR cùng lượt. Các trường độ dài đầu ra và điểm tác vụ của lượt bổ sung đã thiếu sau nén. Các điểm tác vụ bên dưới chỉ lấy từ scorer đúng phiên timing, dùng bootstrap theo cụm video.

### VideoChair

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [p4-045](../../../results/checkpoint_followup_campaign_20261205/p4-045/summary.json) · sdpa · A4000 | 100 | 100 | 1.115 | 2.115 | 1.195 | 1.289 | 18% | — / — | 1596.0 [1596, 1596] |
| Ret10 | [p4-045](../../../results/checkpoint_followup_campaign_20261205/p4-045/summary.json) · sdpa · A4000 | 100 | 100 | 1.077 | 2.077 | 1.184 | 1.269 | 18% | — / — | 1596.0 [1596, 1596] |
| Cut | [p4-045](../../../results/checkpoint_followup_campaign_20261205/p4-045/summary.json) · sdpa · A4000 | 100 | 100 | 0.975 | 1.975 | 1.150 | 1.210 | 18% | — / — | 1596.0 [1596, 1596] |

| Metric | Arm | N điểm | AR % | Spec % | Δ điểm phần trăm [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| rouge_l_max | Full | — | — | — | — |
| rouge_l_max | Ret10 | — | — | — | — |
| rouge_l_max | Cut | — | — | — | — |
| gt_object_recall | Full | — | — | — | — |
| gt_object_recall | Ret10 | — | — | — | — |
| gt_object_recall | Cut | — | — | — | — |

### VidHalluc

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [p4-046](../../../results/checkpoint_followup_campaign_20261205/p4-046/summary.json) · sdpa · A4000 | 100 | 99 | 0.328 | 1.328 | 0.929 | 0.787 | 91% | — / — | 1533.7 [1404, 1620] |
| Ret10 | [p4-046](../../../results/checkpoint_followup_campaign_20261205/p4-046/summary.json) · sdpa · A4000 | 100 | 99 | 0.320 | 1.320 | 0.927 | 0.789 | 91% | — / — | 1533.7 [1404, 1620] |
| Cut | [p4-046](../../../results/checkpoint_followup_campaign_20261205/p4-046/summary.json) · sdpa · A4000 | 100 | 99 | 0.320 | 1.320 | 0.925 | 0.788 | 91% | — / — | 1533.7 [1404, 1620] |

| Metric | Arm | N điểm | AR % | Spec % | Δ điểm phần trăm [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| accuracy | Full | — | — | — | — |
| accuracy | Ret10 | — | — | — | — |
| accuracy | Cut | — | — | — | — |

### MVBench

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [p4-044](../../../results/checkpoint_followup_campaign_20261205/p4-044/summary.json) · sdpa · A4000 | 500 | 218 | 0.374 | 1.374 | 0.967 | 0.654 | 100% | — / — | 1630.9 [1584, 1716] |
| Ret10 | [p4-044](../../../results/checkpoint_followup_campaign_20261205/p4-044/summary.json) · sdpa · A4000 | 500 | 218 | 0.385 | 1.385 | 0.970 | 0.698 | 100% | — / — | 1630.9 [1584, 1716] |
| Cut | [p4-044](../../../results/checkpoint_followup_campaign_20261205/p4-044/summary.json) · sdpa · A4000 | 500 | 218 | 0.393 | 1.393 | 0.967 | 0.697 | 100% | — / — | 1630.9 [1584, 1716] |

| Metric | Arm | N điểm | AR % | Spec % | Δ điểm phần trăm [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| accuracy | Full | — | — | — | — |
| accuracy | Ret10 | — | — | — | — |
| accuracy | Cut | — | — | — | — |

Các arm MVBench ở cả năm checkpoint đạt 100% parity trong phiên timing. Với scorer xác định dùng cùng chuỗi đầu ra, parity này kéo theo cùng điểm với AR cho các ca đó. Ô điểm để trống khi thiếu kết quả scorer số tuyệt đối. VideoChair và VidHalluc cần dữ liệu dự đoán và scorer cho những arm có lệch token. [Bảng điểm, nguồn và ô chưa khôi phục](tables/campaign_timing_quality.csv).

![F6 · Điểm tác vụ so với AR nếu có scorer, cùng parity và ESR của cả ba arm](figures/F6_campaign.png)

F6 · Điểm tác vụ so với AR nếu có scorer, cùng parity và ESR của cả ba arm. [PDF](figures/F6_campaign.pdf)
