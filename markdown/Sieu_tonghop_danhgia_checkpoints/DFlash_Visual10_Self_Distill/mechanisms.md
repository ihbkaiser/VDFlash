## 5. Nhóm 1B · VisualCut và attention

Zero giữ vị trí visual và triệt giá trị feature visual ở drafter. Cut bỏ các vị trí visual khỏi drafter. Ret75, Ret50 và Ret25 giữ một phần vị trí bằng selector temporal_spatial. Có 50 video tại mỗi ô budget × arm, tổng 1.200 capture.

Bốn chỉ số sinh tự do τ proposal, τ effective, ESR và DSR theo đúng budget/arm nằm trong bảng timing VDC, với run ID và backend của phép đo. Audit liên kết exact ghi 0/1.600 khóa cơ chế có đủ bằng chứng ghép timing sạch cho checkpoint này. Bảng dưới đây trích ba arm can thiệp. Các chỉ số timing mô tả cohort và cấu hình timing tương ứng. Các arm Ret có đủ bốn chỉ số trong CSV nguồn. [Bảng timing VDC](tables/campaign_timing_summary.csv) · [Audit liên kết](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Visual10_Self_Distill/timing_links.jsonl)

### Sinh tự do VDC cho Full, Zero và Cut

| Budget | Arm | N timing | τ proposal | τ effective | ESR × | DSR × | Phiên timing |
|---|---|---:|---:|---:|---:|---:|---|
| 400 | Full | 50 | 1.553 | 2.553 | 1.681 | 1.812 | `p2-021` · sdpa |
| 400 | Cut | 50 | 1.469 | 2.469 | 1.656 | 1.782 | `p2-021` · sdpa |
| 400 | Zero | 50 | 1.477 | 2.477 | 1.664 | 1.781 | `p2-025` · sdpa |
| 3K | Full | 50 | 1.400 | 2.400 | 1.160 | 1.299 | `p2-022` · sdpa |
| 3K | Cut | 50 | 1.352 | 2.352 | 1.152 | 1.286 | `p2-022` · sdpa |
| 3K | Zero | 50 | 1.329 | 2.329 | 1.146 | 1.271 | `p2-026` · sdpa |
| 13K | Full | 50 | 1.242 | 2.242 | 0.766 | 0.531 | `p1-003` · sdpa |
| 13K | Cut | 50 | 1.219 | 2.219 | 0.769 | 0.534 | `p1-003` · sdpa |
| 13K | Zero | 50 | 1.175 | 2.175 | 0.755 | 0.513 | `p2-027` · sdpa |
| 25K | Full | 50 | 1.192 | 2.192 | 0.723 | 0.370 | `p1-004` · sdpa |
| 25K | Cut | 50 | 1.248 | 2.248 | 0.734 | 0.383 | `p1-004` · sdpa |
| 25K | Zero | 50 | 1.151 | 2.151 | 0.714 | 0.360 | `p2-028` · sdpa |

| Budget | Zero − Full · Δτ effective capture | Cut − Full · Δτ effective capture | Zero − Cut · Δτ effective capture |
|---|---:|---:|---:|
| 400 | -0.091 [-0.134, -0.050] | -0.097 [-0.136, -0.060] | 0.006 [-0.009, 0.020] |
| 3K | -0.049 [-0.084, -0.014] | -0.022 [-0.059, 0.015] | -0.027 [-0.049, -0.006] |
| 13K | -0.048 [-0.084, -0.011] | -0.007 [-0.047, 0.033] | -0.041 [-0.064, -0.019] |
| 25K | -0.049 [-0.098, -0.003] | 0.048 [-0.004, 0.100] | -0.097 [-0.134, -0.064] |

| Budget | Arm | Visual mass | Visual density/key | Mass trên target đã sinh |
|---|---|---:|---:|---:|
| 400 | Full | 0.188 [0.173, 0.201] | 0.000472 [0.000435, 0.000505] | 0.447 [0.434, 0.458] |
| 400 | Zero | 0.037 [0.035, 0.039] | 0.000093 [0.000089, 0.000097] | 0.516 [0.499, 0.531] |
| 400 | Cut | 0.000 [0.000, 0.000] | N/A | 0.531 [0.512, 0.546] |
| 400 | Ret75 | 0.167 [0.153, 0.180] | 0.000559 [0.000514, 0.000600] | 0.457 [0.444, 0.468] |
| 400 | Ret50 | 0.143 [0.131, 0.155] | 0.000718 [0.000655, 0.000776] | 0.467 [0.454, 0.479] |
| 400 | Ret25 | 0.105 [0.095, 0.115] | 0.001055 [0.000955, 0.001151] | 0.485 [0.471, 0.497] |
| 3K | Full | 0.339 [0.328, 0.351] | 0.000110 [0.000106, 0.000114] | 0.394 [0.387, 0.401] |
| 3K | Zero | 0.128 [0.124, 0.131] | 0.000041 [0.000040, 0.000042] | 0.510 [0.504, 0.515] |
| 3K | Cut | 0.000 [0.000, 0.000] | N/A | 0.563 [0.557, 0.569] |
| 3K | Ret75 | 0.309 [0.299, 0.321] | 0.000134 [0.000129, 0.000139] | 0.409 [0.401, 0.416] |
| 3K | Ret50 | 0.271 [0.261, 0.282] | 0.000176 [0.000169, 0.000183] | 0.428 [0.421, 0.435] |
| 3K | Ret25 | 0.212 [0.203, 0.221] | 0.000275 [0.000263, 0.000287] | 0.457 [0.451, 0.464] |
| 13K | Full | 0.468 [0.456, 0.479] | 0.000035 [0.000034, 0.000036] | 0.332 [0.325, 0.341] |
| 13K | Zero | 0.247 [0.242, 0.252] | 0.000018 [0.000018, 0.000019] | 0.471 [0.465, 0.478] |
| 13K | Cut | 0.000 [0.000, 0.000] | N/A | 0.578 [0.571, 0.585] |
| 13K | Ret75 | 0.435 [0.424, 0.447] | 0.000043 [0.000042, 0.000045] | 0.350 [0.343, 0.358] |
| 13K | Ret50 | 0.389 [0.378, 0.400] | 0.000058 [0.000057, 0.000060] | 0.374 [0.368, 0.382] |
| 13K | Ret25 | 0.313 [0.303, 0.323] | 0.000094 [0.000091, 0.000097] | 0.413 [0.407, 0.421] |
| 25K | Full | 0.524 [0.513, 0.535] | 0.000021 [0.000021, 0.000022] | 0.302 [0.295, 0.310] |
| 25K | Zero | 0.317 [0.312, 0.322] | 0.000013 [0.000013, 0.000013] | 0.441 [0.435, 0.447] |
| 25K | Cut | 0.000 [0.000, 0.000] | N/A | 0.580 [0.573, 0.587] |
| 25K | Ret75 | 0.490 [0.479, 0.501] | 0.000026 [0.000026, 0.000027] | 0.322 [0.314, 0.329] |
| 25K | Ret50 | 0.443 [0.431, 0.454] | 0.000036 [0.000035, 0.000037] | 0.348 [0.341, 0.356] |
| 25K | Ret25 | 0.361 [0.350, 0.371] | 0.000059 [0.000057, 0.000060] | 0.392 [0.385, 0.399] |

Trong capture Full từ 400 đến 25K, visual mass đổi từ 0.188 lên 0.524, còn density/key đổi từ 4.72e-04 xuống 2.12e-05. Ở 25K, Zero vẫn nhận 0.317 visual mass. Mass trên target đã sinh là 0.302 ở Full và 0.580 ở Cut. Các số đo này mô tả phân bổ attention khi giá trị hoặc vị trí visual thay đổi. Replay bên dưới đo hướng thay đổi của dự đoán trên target cố định.

Mass cấp video lấy tổng trọng số của vùng chia cho số hàng query–head hợp lệ. Density cấp video lấy tổng trọng số chia cho tổng số key vùng qua các hàng đó. Cut có 0 visual key nên visual density là N/A. Bảng cấp video lấy trung bình đều theo video, với CI percentile 95% từ 2.000 lượt bootstrap. Contrast tính hiệu trong từng video trước khi lấy trung bình.

F3 dùng CI cấp video cho các đường budget. Heatmap lấy trung bình đều theo forward của mass đã gộp head/query, với cùng thang màu cho Full và Cut. Bảng theo layer ghi số forward, số query và tổng số key trung bình. Bản nén mới giữ density từng nhóm forward, bỏ ID video và số key riêng từng vùng nên heatmap dùng thống kê mô tả cấp forward. [Tổng hợp capture](tables/campaign_attention_summary.csv) · [Contrast capture](tables/campaign_attention_contrasts.csv) · [Mass, density và số key theo layer](tables/campaign_attention_by_layer.csv)

![F3 · Phân bổ attention theo budget và layer](figures/F3_campaign_attention.png)

[PDF F3](figures/F3_campaign_attention.pdf)

## 6. Nhóm 2 · Fixed-trajectory replay

Mỗi budget có 50 cặp Full/Cut. Hai nhánh trong một cặp dùng chung target greedy IDs, vị trí proposal, lịch anchor và mask theo vòng Full. Cut bỏ visual key ở drafter, target giữ visual context. JSD lấy trên toàn bộ vocabulary theo đơn vị bit. Hit@1 so argmax của proposal với token target tại vị trí replay. Bảng sinh tự do ở mục 5 cung cấp τ proposal, τ effective, ESR, DSR và run ID của Full/Cut trên các lượt timing riêng. [Bảng timing VDC](tables/campaign_timing_summary.csv) · [Audit liên kết](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Visual10_Self_Distill/timing_links.jsonl)

Hai arm Full/Cut đều dùng checkpoint student và cap 128 token. Replay Ret10 với teacher tháng 11 giữ phạm vi trong audit lịch sử. [Audit Ret10 lịch sử](tables/selfdistill_legacy_replay_audit.csv)

| Budget | Cap token | N cặp | JSD bit | Top-1 changed | Hit@1 Full | Hit@1 Cut | Δ Hit@1 | Δ Hit@1 slot 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 400 | 128 | 50 | 0.064 [0.057, 0.072] | 0.287 [0.269, 0.306] | 0.220 [0.212, 0.229] | 0.214 [0.206, 0.223] | -0.006 [-0.009, -0.002] | -0.016 [-0.025, -0.007] |
| 3K | 128 | 50 | 0.103 [0.095, 0.111] | 0.402 [0.383, 0.420] | 0.202 [0.196, 0.209] | 0.200 [0.194, 0.207] | -0.002 [-0.005, 0.002] | -0.004 [-0.014, 0.005] |
| 13K | 128 | 50 | 0.153 [0.144, 0.162] | 0.504 [0.487, 0.521] | 0.185 [0.179, 0.191] | 0.190 [0.184, 0.197] | 0.005 [0.000, 0.010] | -0.008 [-0.020, 0.005] |
| 25K | 128 | 50 | 0.182 [0.172, 0.190] | 0.556 [0.538, 0.574] | 0.178 [0.173, 0.185] | 0.190 [0.183, 0.197] | 0.012 [0.006, 0.017] | 0.001 [-0.012, 0.014] |

Ở 25K, JSD là 0.182 [0.172, 0.190] bit và Δ Hit@1 Cut − Full là 0.012 [0.006, 0.017]. Tại slot 1 hiệu là 0.001 [-0.012, 0.014]. Prefix survival qua slot 3 là 0.135 với Full và 0.164 với Cut. JSD định lượng thay đổi phân phối. Hit@1 và survival cho biết hướng thay đổi của dự đoán đúng và của prefix trên lịch anchor đã cố định.

Prefix survival tại slot k dùng số block khớp target qua k chia cho số block có slot k hợp lệ. First-rejection hazard chia số từ chối đầu tiên tại k cho risk set, gồm block có k hợp lệ và đã vượt mọi slot trước đó. Hit@1 tính trên mọi block có slot hợp lệ, gồm các slot sau lần từ chối đầu tiên. Cuối quỹ đạo chỉ đếm các slot quan sát được. Hazard hết risk set ghi N/A. Các tỷ lệ lấy trung bình trong video trước khi bootstrap video. Contrast chỉ dùng video có mẫu số dương ở cả hai arm. [Tổng hợp replay](tables/campaign_replay_summary.csv) · [Risk set và thống kê slot](tables/campaign_replay_slots.csv) · [Contrast slot](tables/campaign_replay_slot_contrasts.csv)

![F5 · Phân phối proposal và rủi ro theo slot](figures/F5_campaign_replay.png)

[PDF F5](figures/F5_campaign_replay.pdf)
