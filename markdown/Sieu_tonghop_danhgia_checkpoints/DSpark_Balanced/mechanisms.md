## 5. Nhóm 1B · VisualCut và attention

Zero giữ vị trí visual và triệt giá trị feature visual ở drafter. Cut bỏ các vị trí visual khỏi drafter. Ret75, Ret50 và Ret25 giữ một phần vị trí bằng selector temporal_spatial. Có 50 video tại mỗi ô budget × arm, tổng 1.200 capture.

Bốn chỉ số sinh tự do τ proposal, τ effective, ESR và DSR theo đúng budget/arm nằm trong bảng timing VDC, với run ID và backend của phép đo. Audit liên kết exact ghi 0/1.600 khóa cơ chế có đủ bằng chứng ghép timing sạch cho checkpoint này. Bảng dưới đây trích ba arm can thiệp. Các chỉ số timing mô tả cohort và cấu hình timing tương ứng. Các arm Ret có đủ bốn chỉ số trong CSV nguồn. [Bảng timing VDC](tables/campaign_timing_summary.csv) · [Audit liên kết](../../../results/checkpoint_followup_campaign_20261205/final_reports/DSpark_Balanced/timing_links.jsonl)

### Sinh tự do VDC cho Full, Zero và Cut

| Budget | Arm | N timing | τ proposal | τ effective | ESR × | DSR × | Phiên timing |
|---|---|---:|---:|---:|---:|---:|---|
| 400 | Full | 50 | 1.095 | 2.095 | 1.411 | 1.474 | `p4-047` · sdpa |
| 400 | Cut | 50 | 1.018 | 2.018 | 1.374 | 1.422 | `p4-047` · sdpa |
| 400 | Zero | 50 | 1.025 | 2.025 | 1.377 | 1.427 | `p4-051` · sdpa |
| 3K | Full | 50 | 1.066 | 2.066 | 1.060 | 1.119 | `p4-048` · sdpa |
| 3K | Cut | 50 | 0.950 | 1.950 | 1.029 | 1.066 | `p4-048` · sdpa |
| 3K | Zero | 50 | 0.988 | 1.988 | 1.031 | 1.075 | `p4-052` · sdpa |
| 13K | Full | 50 | 0.938 | 1.938 | 0.782 | 0.560 | `p4-049` · sdpa |
| 13K | Cut | 50 | 0.818 | 1.818 | 0.767 | 0.536 | `p4-049` · sdpa |
| 13K | Zero | 50 | 0.860 | 1.860 | 0.769 | 0.541 | `p4-053` · sdpa |
| 25K | Full | 50 | 0.946 | 1.946 | 0.683 | 0.328 | `p4-050` · sdpa |
| 25K | Cut | 50 | 0.824 | 1.824 | 0.666 | 0.312 | `p4-050` · sdpa |
| 25K | Zero | 50 | 0.848 | 1.848 | 0.665 | 0.311 | `p4-054` · sdpa |

| Budget | Zero − Full · Δτ effective capture | Cut − Full · Δτ effective capture | Zero − Cut · Δτ effective capture |
|---|---:|---:|---:|
| 400 | -0.083 [-0.116, -0.050] | -0.078 [-0.118, -0.039] | -0.005 [-0.036, 0.016] |
| 3K | -0.073 [-0.108, -0.041] | -0.100 [-0.137, -0.068] | 0.027 [0.006, 0.044] |
| 13K | -0.092 [-0.125, -0.058] | -0.130 [-0.167, -0.092] | 0.037 [0.018, 0.058] |
| 25K | -0.133 [-0.166, -0.099] | -0.149 [-0.184, -0.114] | 0.015 [-0.007, 0.038] |

| Budget | Arm | Visual mass | Visual density/key | Mass trên target đã sinh |
|---|---|---:|---:|---:|
| 400 | Full | 0.110 [0.102, 0.118] | 0.000276 [0.000255, 0.000297] | 0.492 [0.485, 0.499] |
| 400 | Zero | 0.023 [0.022, 0.024] | 0.000058 [0.000055, 0.000060] | 0.533 [0.524, 0.541] |
| 400 | Cut | 0.000 [0.000, 0.000] | N/A | 0.543 [0.533, 0.551] |
| 400 | Ret75 | 0.096 [0.088, 0.104] | 0.000321 [0.000295, 0.000347] | 0.498 [0.491, 0.505] |
| 400 | Ret50 | 0.080 [0.072, 0.087] | 0.000400 [0.000363, 0.000437] | 0.505 [0.498, 0.512] |
| 400 | Ret25 | 0.056 [0.050, 0.062] | 0.000565 [0.000504, 0.000624] | 0.516 [0.509, 0.523] |
| 3K | Full | 0.211 [0.202, 0.221] | 0.000069 [0.000066, 0.000072] | 0.449 [0.443, 0.454] |
| 3K | Zero | 0.103 [0.101, 0.105] | 0.000033 [0.000033, 0.000034] | 0.507 [0.503, 0.511] |
| 3K | Cut | 0.000 [0.000, 0.000] | N/A | 0.555 [0.551, 0.559] |
| 3K | Ret75 | 0.189 [0.180, 0.197] | 0.000082 [0.000078, 0.000085] | 0.459 [0.454, 0.465] |
| 3K | Ret50 | 0.161 [0.153, 0.169] | 0.000104 [0.000099, 0.000110] | 0.472 [0.467, 0.478] |
| 3K | Ret25 | 0.120 [0.113, 0.127] | 0.000156 [0.000147, 0.000166] | 0.491 [0.486, 0.497] |
| 13K | Full | 0.312 [0.304, 0.322] | 0.000023 [0.000023, 0.000024] | 0.401 [0.395, 0.407] |
| 13K | Zero | 0.223 [0.218, 0.227] | 0.000017 [0.000016, 0.000017] | 0.455 [0.449, 0.461] |
| 13K | Cut | 0.000 [0.000, 0.000] | N/A | 0.560 [0.556, 0.565] |
| 13K | Ret75 | 0.283 [0.274, 0.292] | 0.000028 [0.000027, 0.000029] | 0.415 [0.409, 0.421] |
| 13K | Ret50 | 0.244 [0.236, 0.252] | 0.000036 [0.000035, 0.000038] | 0.434 [0.428, 0.440] |
| 13K | Ret25 | 0.185 [0.178, 0.192] | 0.000055 [0.000053, 0.000057] | 0.461 [0.455, 0.467] |
| 25K | Full | 0.368 [0.359, 0.376] | 0.000015 [0.000015, 0.000015] | 0.378 [0.372, 0.383] |
| 25K | Zero | 0.292 [0.287, 0.296] | 0.000012 [0.000012, 0.000012] | 0.422 [0.417, 0.428] |
| 25K | Cut | 0.000 [0.000, 0.000] | N/A | 0.562 [0.557, 0.567] |
| 25K | Ret75 | 0.333 [0.325, 0.341] | 0.000018 [0.000018, 0.000018] | 0.395 [0.389, 0.400] |
| 25K | Ret50 | 0.289 [0.281, 0.296] | 0.000023 [0.000023, 0.000024] | 0.416 [0.411, 0.422] |
| 25K | Ret25 | 0.219 [0.212, 0.226] | 0.000035 [0.000034, 0.000037] | 0.449 [0.444, 0.455] |

Trong capture Full từ 400 đến 25K, visual mass đổi từ 0.110 lên 0.368, còn density/key đổi từ 2.76e-04 xuống 1.49e-05. Ở 25K, Zero vẫn nhận 0.292 visual mass. Mass trên target đã sinh là 0.378 ở Full và 0.562 ở Cut. Các số đo này mô tả phân bổ attention khi giá trị hoặc vị trí visual thay đổi. Replay bên dưới đo hướng thay đổi của dự đoán trên target cố định.

Mass cấp video lấy tổng trọng số của vùng chia cho số hàng query–head hợp lệ. Density cấp video lấy tổng trọng số chia cho tổng số key vùng qua các hàng đó. Cut có 0 visual key nên visual density là N/A. Bảng cấp video lấy trung bình đều theo video, với CI percentile 95% từ 2.000 lượt bootstrap. Contrast tính hiệu trong từng video trước khi lấy trung bình.

F3 dùng CI cấp video cho các đường budget. Heatmap lấy trung bình đều theo forward của mass đã gộp head/query, với cùng thang màu cho Full và Cut. Bảng theo layer ghi số forward, số query và tổng số key trung bình. Bản nén mới giữ density từng nhóm forward, bỏ ID video và số key riêng từng vùng nên heatmap dùng thống kê mô tả cấp forward. [Tổng hợp capture](tables/campaign_attention_summary.csv) · [Contrast capture](tables/campaign_attention_contrasts.csv) · [Mass, density và số key theo layer](tables/campaign_attention_by_layer.csv)

![F3 · Phân bổ attention theo budget và layer](figures/F3_campaign_attention.png)

[PDF F3](figures/F3_campaign_attention.pdf)

## 6. Nhóm 2 · Fixed-trajectory replay

Mỗi budget có 50 cặp Full/Cut. Hai nhánh trong một cặp dùng chung target greedy IDs, vị trí proposal, lịch anchor và mask theo vòng Full. Cut bỏ visual key ở drafter, target giữ visual context. JSD lấy trên toàn bộ vocabulary theo đơn vị bit. Hit@1 so argmax của proposal với token target tại vị trí replay. Bảng sinh tự do ở mục 5 cung cấp τ proposal, τ effective, ESR, DSR và run ID của Full/Cut trên các lượt timing riêng. [Bảng timing VDC](tables/campaign_timing_summary.csv) · [Audit liên kết](../../../results/checkpoint_followup_campaign_20261205/final_reports/DSpark_Balanced/timing_links.jsonl)

Bốn budget dùng replay DSpark cap 128 token theo đường proposal Markov. Job 400 và 13K phục hồi bằng bản target local đã được xác nhận trùng weights và các asset model/processor với bản snapshot. [Provenance phục hồi](../../../results/checkpoint_followup_campaign_20261205/dspark_replay_recovery_provenance.json)

| Budget | Cap token | N cặp | JSD bit | Top-1 changed | Hit@1 Full | Hit@1 Cut | Δ Hit@1 | Δ Hit@1 slot 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 400 | 128 | 50 | 0.169 [0.153, 0.187] | 0.256 [0.235, 0.278] | 0.248 [0.235, 0.260] | 0.236 [0.224, 0.249] | -0.011 [-0.017, -0.006] | -0.011 [-0.019, -0.003] |
| 3K | 128 | 50 | 0.270 [0.255, 0.286] | 0.390 [0.371, 0.410] | 0.251 [0.237, 0.266] | 0.229 [0.216, 0.244] | -0.021 [-0.028, -0.015] | -0.029 [-0.040, -0.017] |
| 13K | 128 | 50 | 0.336 [0.324, 0.349] | 0.465 [0.451, 0.479] | 0.231 [0.218, 0.244] | 0.207 [0.195, 0.219] | -0.023 [-0.032, -0.015] | -0.029 [-0.041, -0.018] |
| 25K | 128 | 50 | 0.372 [0.360, 0.384] | 0.510 [0.494, 0.524] | 0.234 [0.222, 0.246] | 0.216 [0.205, 0.228] | -0.018 [-0.026, -0.010] | -0.033 [-0.043, -0.022] |

Ở 25K, JSD là 0.372 [0.360, 0.384] bit và Δ Hit@1 Cut − Full là -0.018 [-0.026, -0.010]. Tại slot 1 hiệu là -0.033 [-0.043, -0.022]. Prefix survival qua slot 3 là 0.131 với Full và 0.113 với Cut. JSD định lượng thay đổi phân phối. Hit@1 và survival cho biết hướng thay đổi của dự đoán đúng và của prefix trên lịch anchor đã cố định.

Prefix survival tại slot k dùng số block khớp target qua k chia cho số block có slot k hợp lệ. First-rejection hazard chia số từ chối đầu tiên tại k cho risk set, gồm block có k hợp lệ và đã vượt mọi slot trước đó. Hit@1 tính trên mọi block có slot hợp lệ, gồm các slot sau lần từ chối đầu tiên. Cuối quỹ đạo chỉ đếm các slot quan sát được. Hazard hết risk set ghi N/A. Các tỷ lệ lấy trung bình trong video trước khi bootstrap video. Contrast chỉ dùng video có mẫu số dương ở cả hai arm. [Tổng hợp replay](tables/campaign_replay_summary.csv) · [Risk set và thống kê slot](tables/campaign_replay_slots.csv) · [Contrast slot](tables/campaign_replay_slot_contrasts.csv)

![F5 · Phân phối proposal và rủi ro theo slot](figures/F5_campaign_replay.png)

[PDF F5](figures/F5_campaign_replay.pdf)
