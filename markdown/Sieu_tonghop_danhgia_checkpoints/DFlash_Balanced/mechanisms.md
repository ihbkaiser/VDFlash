## 5. Nhóm 1B · VisualCut và attention

Zero giữ vị trí visual và triệt giá trị feature visual ở drafter. Cut bỏ các vị trí visual khỏi drafter. Ret75, Ret50 và Ret25 giữ một phần vị trí bằng selector temporal_spatial. Có 50 video tại mỗi ô budget × arm, tổng 1.200 capture.

Bốn chỉ số sinh tự do τ proposal, τ effective, ESR và DSR theo đúng budget/arm nằm trong bảng timing VDC, với run ID và backend của phép đo. Audit liên kết exact ghi 0/1.600 khóa cơ chế có đủ bằng chứng ghép timing sạch cho checkpoint này. Bảng dưới đây trích ba arm can thiệp. Các chỉ số timing mô tả cohort và cấu hình timing tương ứng. Các arm Ret có đủ bốn chỉ số trong CSV nguồn. [Bảng timing VDC](tables/campaign_timing_summary.csv) · [Audit liên kết](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Balanced/timing_links.jsonl)

### Sinh tự do VDC cho Full, Zero và Cut

| Budget | Arm | N timing | τ proposal | τ effective | ESR × | DSR × | Phiên timing |
|---|---|---:|---:|---:|---:|---:|---|
| 400 | Full | 50 | 1.545 [1.451, 1.649] | 2.545 [2.451, 2.649] | 1.677 [1.625, 1.731] | 1.804 [1.733, 1.882] | `vdc50_400_sdpa` · sdpa |
| 400 | Cut | 50 | 1.439 [1.343, 1.541] | 2.439 [2.343, 2.541] | 1.620 [1.568, 1.675] | 1.736 [1.663, 1.812] | `vdc50_400_sdpa` · sdpa |
| 400 | Zero | 50 | 1.459 | 2.459 | 1.643 | 1.770 | `p2-025` · sdpa |
| 3K | Full | 50 | 1.402 [1.330, 1.484] | 2.402 [2.330, 2.484] | 1.119 [1.101, 1.138] | 1.227 [1.191, 1.265] | `vdc50_3000_sdpa` · sdpa |
| 3K | Cut | 50 | 1.310 [1.240, 1.382] | 2.310 [2.240, 2.382] | 1.102 [1.082, 1.121] | 1.190 [1.154, 1.226] | `vdc50_3000_sdpa` · sdpa |
| 3K | Zero | 50 | 1.292 | 2.292 | 1.126 | 1.244 | `p2-026` · sdpa |
| 13K | Full | 50 | 1.264 [1.210, 1.316] | 2.264 [2.210, 2.316] | 0.762 [0.753, 0.771] | 0.527 [0.513, 0.540] | `vdc50_13000_sdpa` · sdpa |
| 13K | Cut | 50 | 1.185 [1.121, 1.249] | 2.185 [2.121, 2.249] | 0.754 [0.743, 0.764] | 0.516 [0.500, 0.531] | `vdc50_13000_sdpa` · sdpa |
| 13K | Zero | 50 | 1.124 | 2.124 | 0.747 | 0.503 | `p2-027` · sdpa |
| 25K | Full | 50 | 1.250 [1.197, 1.302] | 2.250 [2.197, 2.302] | 0.719 [0.711, 0.728] | 0.366 [0.356, 0.377] | `vdc50_25000_sdpa` · sdpa |
| 25K | Cut | 50 | 1.232 [1.163, 1.298] | 2.232 [2.163, 2.298] | 0.720 [0.710, 0.730] | 0.367 [0.356, 0.379] | `vdc50_25000_sdpa` · sdpa |
| 25K | Zero | 50 | 1.125 | 2.125 | 0.709 | 0.356 | `p2-028` · sdpa |

| Budget | Zero − Full · Δτ effective capture | Cut − Full · Δτ effective capture | Zero − Cut · Δτ effective capture |
|---|---:|---:|---:|
| 400 | -0.084 [-0.132, -0.028] | -0.104 [-0.142, -0.067] | 0.020 [-0.011, 0.062] |
| 3K | -0.096 [-0.132, -0.059] | -0.075 [-0.106, -0.043] | -0.021 [-0.044, 0.001] |
| 13K | -0.116 [-0.145, -0.083] | -0.056 [-0.092, -0.020] | -0.059 [-0.088, -0.032] |
| 25K | -0.098 [-0.146, -0.047] | -0.024 [-0.069, 0.023] | -0.073 [-0.105, -0.042] |

| Budget | Arm | Visual mass | Visual density/key | Mass trên target đã sinh |
|---|---|---:|---:|---:|
| 400 | Full | 0.150 [0.137, 0.162] | 0.000376 [0.000344, 0.000407] | 0.448 [0.434, 0.461] |
| 400 | Zero | 0.034 [0.032, 0.035] | 0.000084 [0.000081, 0.000088] | 0.500 [0.483, 0.515] |
| 400 | Cut | 0.000 [0.000, 0.000] | N/A | 0.512 [0.494, 0.528] |
| 400 | Ret75 | 0.132 [0.120, 0.143] | 0.000442 [0.000402, 0.000479] | 0.456 [0.442, 0.469] |
| 400 | Ret50 | 0.111 [0.101, 0.121] | 0.000560 [0.000506, 0.000611] | 0.466 [0.451, 0.478] |
| 400 | Ret25 | 0.081 [0.072, 0.089] | 0.000809 [0.000725, 0.000892] | 0.479 [0.464, 0.492] |
| 3K | Full | 0.280 [0.269, 0.291] | 0.000091 [0.000087, 0.000094] | 0.409 [0.402, 0.417] |
| 3K | Zero | 0.117 [0.114, 0.120] | 0.000038 [0.000037, 0.000039] | 0.498 [0.493, 0.504] |
| 3K | Cut | 0.000 [0.000, 0.000] | N/A | 0.543 [0.537, 0.549] |
| 3K | Ret75 | 0.252 [0.242, 0.263] | 0.000109 [0.000105, 0.000114] | 0.423 [0.416, 0.430] |
| 3K | Ret50 | 0.218 [0.209, 0.228] | 0.000141 [0.000135, 0.000148] | 0.440 [0.432, 0.447] |
| 3K | Ret25 | 0.167 [0.159, 0.175] | 0.000216 [0.000206, 0.000228] | 0.464 [0.457, 0.471] |
| 13K | Full | 0.397 [0.387, 0.407] | 0.000030 [0.000029, 0.000030] | 0.357 [0.350, 0.364] |
| 13K | Zero | 0.230 [0.226, 0.235] | 0.000017 [0.000017, 0.000018] | 0.467 [0.460, 0.474] |
| 13K | Cut | 0.000 [0.000, 0.000] | N/A | 0.559 [0.553, 0.566] |
| 13K | Ret75 | 0.364 [0.354, 0.374] | 0.000036 [0.000035, 0.000037] | 0.374 [0.368, 0.382] |
| 13K | Ret50 | 0.319 [0.310, 0.328] | 0.000048 [0.000046, 0.000049] | 0.399 [0.392, 0.406] |
| 13K | Ret25 | 0.248 [0.240, 0.257] | 0.000074 [0.000072, 0.000077] | 0.434 [0.427, 0.442] |
| 25K | Full | 0.450 [0.439, 0.460] | 0.000018 [0.000018, 0.000019] | 0.329 [0.322, 0.337] |
| 25K | Zero | 0.299 [0.294, 0.304] | 0.000012 [0.000012, 0.000012] | 0.438 [0.432, 0.444] |
| 25K | Cut | 0.000 [0.000, 0.000] | N/A | 0.562 [0.555, 0.568] |
| 25K | Ret75 | 0.415 [0.404, 0.425] | 0.000022 [0.000022, 0.000023] | 0.349 [0.342, 0.356] |
| 25K | Ret50 | 0.367 [0.357, 0.377] | 0.000030 [0.000029, 0.000031] | 0.375 [0.368, 0.383] |
| 25K | Ret25 | 0.288 [0.279, 0.297] | 0.000047 [0.000045, 0.000048] | 0.417 [0.410, 0.425] |

Trong capture Full từ 400 đến 25K, visual mass đổi từ 0.150 lên 0.450, còn density/key đổi từ 3.76e-04 xuống 1.82e-05. Ở 25K, Zero vẫn nhận 0.299 visual mass. Mass trên target đã sinh là 0.329 ở Full và 0.562 ở Cut. Các số đo này mô tả phân bổ attention khi giá trị hoặc vị trí visual thay đổi. Replay bên dưới đo hướng thay đổi của dự đoán trên target cố định.

Mass cấp video lấy tổng trọng số của vùng chia cho số hàng query–head hợp lệ. Density cấp video lấy tổng trọng số chia cho tổng số key vùng qua các hàng đó. Cut có 0 visual key nên visual density là N/A. Bảng cấp video lấy trung bình đều theo video, với CI percentile 95% từ 2.000 lượt bootstrap. Contrast tính hiệu trong từng video trước khi lấy trung bình.

F3 dùng CI cấp video cho các đường budget. Heatmap lấy trung bình đều theo forward của mass đã gộp head/query, với cùng thang màu cho Full và Cut. Bảng theo layer ghi số forward, số query và tổng số key trung bình. Bản nén mới giữ density từng nhóm forward, bỏ ID video và số key riêng từng vùng nên heatmap dùng thống kê mô tả cấp forward. [Tổng hợp capture](tables/campaign_attention_summary.csv) · [Contrast capture](tables/campaign_attention_contrasts.csv) · [Mass, density và số key theo layer](tables/campaign_attention_by_layer.csv)

![F3 · Phân bổ attention theo budget và layer](figures/F3_campaign_attention.png)

[PDF F3](figures/F3_campaign_attention.pdf)

## 6. Nhóm 2 · Fixed-trajectory replay

Mỗi budget có 50 cặp Full/Cut. Hai nhánh trong một cặp dùng chung target greedy IDs, vị trí proposal, lịch anchor và mask theo vòng Full. Cut bỏ visual key ở drafter, target giữ visual context. JSD lấy trên toàn bộ vocabulary theo đơn vị bit. Hit@1 so argmax của proposal với token target tại vị trí replay. Bảng sinh tự do ở mục 5 cung cấp τ proposal, τ effective, ESR, DSR và run ID của Full/Cut trên các lượt timing riêng. [Bảng timing VDC](tables/campaign_timing_summary.csv) · [Audit liên kết](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Balanced/timing_links.jsonl)

400 và 13K dùng replay bổ sung với cap 128 token. 3K và 25K tái dùng cặp cố định lưu trữ với cap 256 token. Các điểm khác cap biểu thị hai protocol. Panel theo slot của 25K dùng protocol 256 token. [Audit replay lưu trữ](tables/replay_audit.csv)

| Budget | Cap token | N cặp | JSD bit | Top-1 changed | Hit@1 Full | Hit@1 Cut | Δ Hit@1 | Δ Hit@1 slot 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 400 | 128 | 50 | 0.062 [0.055, 0.070] | 0.271 [0.251, 0.290] | 0.213 [0.205, 0.221] | 0.207 [0.198, 0.216] | -0.006 [-0.009, -0.003] | -0.013 [-0.023, -0.003] |
| 3K | 256 | 50 | 0.077 [0.072, 0.083] | 0.344 [0.329, 0.360] | 0.202 [0.196, 0.209] | 0.198 [0.192, 0.205] | -0.004 [-0.007, -0.001] | -0.012 [-0.021, -0.003] |
| 13K | 128 | 50 | 0.150 [0.141, 0.158] | 0.480 [0.467, 0.495] | 0.185 [0.179, 0.191] | 0.183 [0.175, 0.189] | -0.002 [-0.006, 0.001] | -0.019 [-0.029, -0.008] |
| 25K | 256 | 50 | 0.153 [0.146, 0.161] | 0.502 [0.489, 0.516] | 0.182 [0.177, 0.187] | 0.187 [0.180, 0.193] | 0.005 [0.001, 0.009] | -0.005 [-0.015, 0.005] |

Ở 25K, JSD là 0.153 [0.146, 0.161] bit và Δ Hit@1 Cut − Full là 0.005 [0.001, 0.009]. Tại slot 1 hiệu là -0.005 [-0.015, 0.005]. Prefix survival qua slot 3 là 0.152 với Full và 0.168 với Cut. JSD định lượng thay đổi phân phối. Hit@1 và survival cho biết hướng thay đổi của dự đoán đúng và của prefix trên lịch anchor đã cố định.

Prefix survival tại slot k dùng số block khớp target qua k chia cho số block có slot k hợp lệ. First-rejection hazard chia số từ chối đầu tiên tại k cho risk set, gồm block có k hợp lệ và đã vượt mọi slot trước đó. Hit@1 tính trên mọi block có slot hợp lệ, gồm các slot sau lần từ chối đầu tiên. Cuối quỹ đạo chỉ đếm các slot quan sát được. Hazard hết risk set ghi N/A. Các tỷ lệ lấy trung bình trong video trước khi bootstrap video. Contrast chỉ dùng video có mẫu số dương ở cả hai arm. [Tổng hợp replay](tables/campaign_replay_summary.csv) · [Risk set và thống kê slot](tables/campaign_replay_slots.csv) · [Contrast slot](tables/campaign_replay_slot_contrasts.csv)

![F5 · Phân phối proposal và rủi ro theo slot](figures/F5_campaign_replay.png)

[PDF F5](figures/F5_campaign_replay.pdf)
