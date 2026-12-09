## 5. Nhóm 1B · VisualCut và attention

Zero giữ vị trí visual và triệt giá trị feature visual ở drafter. Cut bỏ các vị trí visual khỏi drafter. Ret75, Ret50 và Ret25 giữ một phần vị trí bằng selector temporal_spatial. Có 50 video tại mỗi ô budget × arm, tổng 1.200 capture.

Bốn chỉ số sinh tự do τ proposal, τ effective, ESR và DSR theo đúng budget/arm nằm trong bảng timing VDC, với run ID và backend của phép đo. Audit liên kết exact ghi 0/1.600 khóa cơ chế có đủ bằng chứng ghép timing sạch cho checkpoint này. Bảng dưới đây trích ba arm can thiệp. Các chỉ số timing mô tả cohort và cấu hình timing tương ứng. Các arm Ret có đủ bốn chỉ số trong CSV nguồn. [Bảng timing VDC](tables/campaign_timing_summary.csv) · [Audit liên kết](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Sparrow_E2/timing_links.jsonl)

### Sinh tự do VDC cho Full, Zero và Cut

| Budget | Arm | N timing | τ proposal | τ effective | ESR × | DSR × | Phiên timing |
|---|---|---:|---:|---:|---:|---:|---|
| 400 | Full | 50 | 1.495 [1.401, 1.593] | 2.495 [2.401, 2.593] | 1.645 [1.595, 1.698] | 1.756 [1.689, 1.829] | `vdc50_400_sdpa` · sdpa |
| 400 | Cut | 50 | 1.491 [1.400, 1.588] | 2.491 [2.400, 2.588] | 1.647 [1.597, 1.700] | 1.770 [1.700, 1.848] | `vdc50_400_sdpa` · sdpa |
| 400 | Zero | 50 | 1.473 | 2.473 | 1.645 | 1.769 | `p2-025` · sdpa |
| 3K | Full | 50 | 1.392 [1.316, 1.465] | 2.392 [2.316, 2.465] | 1.117 [1.098, 1.135] | 1.221 [1.185, 1.255] | `vdc50_3000_sdpa` · sdpa |
| 3K | Cut | 50 | 1.417 [1.342, 1.494] | 2.417 [2.342, 2.494] | 1.125 [1.106, 1.145] | 1.243 [1.205, 1.282] | `vdc50_3000_sdpa` · sdpa |
| 3K | Zero | 50 | 1.392 | 2.392 | 1.155 | 1.292 | `p2-026` · sdpa |
| 13K | Full | 50 | 1.178 [1.117, 1.236] | 2.178 [2.117, 2.236] | 0.746 [0.736, 0.755] | 0.504 [0.490, 0.517] | `vdc50_13000_sdpa` · sdpa |
| 13K | Cut | 50 | 1.249 [1.190, 1.304] | 2.249 [2.190, 2.304] | 0.762 [0.752, 0.771] | 0.527 [0.512, 0.540] | `vdc50_13000_sdpa` · sdpa |
| 13K | Zero | 50 | 1.241 | 2.241 | 0.763 | 0.523 | `p2-027` · sdpa |
| 25K | Full | 50 | 1.091 [1.041, 1.144] | 2.091 [2.041, 2.144] | 0.695 [0.686, 0.703] | 0.338 [0.330, 0.347] | `vdc50_25000_sdpa` · sdpa |
| 25K | Cut | 50 | 1.245 [1.186, 1.301] | 2.245 [2.186, 2.301] | 0.722 [0.713, 0.730] | 0.369 [0.359, 0.379] | `vdc50_25000_sdpa` · sdpa |
| 25K | Zero | 50 | 1.201 | 2.201 | 0.719 | 0.367 | `p2-028` · sdpa |

Full, Zero và Cut dùng 600 capture eager lưu trữ ngày 04/12. Các arm Ret dùng 600 capture mới. Các contrast dưới đây ghép ca trong cùng phiên capture và cùng quỹ đạo AR. Dữ liệu prefix lịch sử có bảng nguồn riêng. [Audit capture lưu trữ](tables/attention_audit.csv)

| Budget | Zero − Full · Δτ effective capture | Cut − Full · Δτ effective capture | Zero − Cut · Δτ effective capture |
|---|---:|---:|---:|
| 400 | 0.007 [-0.023, 0.034] | 0.014 [-0.012, 0.038] | -0.008 [-0.024, 0.009] |
| 3K | 0.002 [-0.039, 0.040] | 0.022 [-0.004, 0.051] | -0.021 [-0.048, 0.003] |
| 13K | 0.051 [0.024, 0.079] | 0.094 [0.067, 0.122] | -0.043 [-0.064, -0.022] |
| 25K | 0.092 [0.062, 0.123] | 0.156 [0.123, 0.192] | -0.064 [-0.090, -0.039] |

| Budget | Arm | Visual mass | Visual density/key | Mass trên target đã sinh |
|---|---|---:|---:|---:|
| 400 | Full | 0.071 [0.069, 0.074] | 0.000179 [0.000173, 0.000185] | 0.477 [0.460, 0.491] |
| 400 | Zero | 0.026 [0.025, 0.027] | 0.000066 [0.000064, 0.000069] | 0.483 [0.466, 0.497] |
| 400 | Cut | 0.000 [0.000, 0.000] | N/A | 0.495 [0.478, 0.510] |
| 400 | Ret75 | 0.060 [0.058, 0.062] | 0.000200 [0.000193, 0.000207] | 0.480 [0.463, 0.494] |
| 400 | Ret50 | 0.048 [0.046, 0.050] | 0.000241 [0.000232, 0.000250] | 0.483 [0.466, 0.497] |
| 400 | Ret25 | 0.031 [0.030, 0.032] | 0.000310 [0.000297, 0.000323] | 0.488 [0.471, 0.502] |
| 3K | Full | 0.185 [0.181, 0.189] | 0.000060 [0.000059, 0.000061] | 0.471 [0.467, 0.475] |
| 3K | Zero | 0.089 [0.087, 0.092] | 0.000029 [0.000028, 0.000030] | 0.485 [0.482, 0.489] |
| 3K | Cut | 0.000 [0.000, 0.000] | N/A | 0.526 [0.522, 0.530] |
| 3K | Ret75 | 0.162 [0.158, 0.166] | 0.000070 [0.000069, 0.000072] | 0.479 [0.475, 0.483] |
| 3K | Ret50 | 0.134 [0.131, 0.137] | 0.000087 [0.000085, 0.000089] | 0.488 [0.484, 0.493] |
| 3K | Ret25 | 0.091 [0.089, 0.094] | 0.000119 [0.000115, 0.000122] | 0.501 [0.497, 0.505] |
| 13K | Full | 0.313 [0.306, 0.320] | 0.000023 [0.000023, 0.000024] | 0.426 [0.420, 0.432] |
| 13K | Zero | 0.182 [0.177, 0.186] | 0.000014 [0.000013, 0.000014] | 0.464 [0.459, 0.470] |
| 13K | Cut | 0.000 [0.000, 0.000] | N/A | 0.539 [0.533, 0.545] |
| 13K | Ret75 | 0.284 [0.277, 0.290] | 0.000028 [0.000028, 0.000029] | 0.439 [0.434, 0.445] |
| 13K | Ret50 | 0.244 [0.238, 0.250] | 0.000037 [0.000036, 0.000038] | 0.457 [0.451, 0.463] |
| 13K | Ret25 | 0.181 [0.176, 0.186] | 0.000054 [0.000053, 0.000056] | 0.481 [0.476, 0.487] |
| 25K | Full | 0.390 [0.383, 0.397] | 0.000016 [0.000016, 0.000016] | 0.391 [0.385, 0.397] |
| 25K | Zero | 0.237 [0.232, 0.242] | 0.000010 [0.000009, 0.000010] | 0.449 [0.443, 0.455] |
| 25K | Cut | 0.000 [0.000, 0.000] | N/A | 0.543 [0.537, 0.549] |
| 25K | Ret75 | 0.355 [0.348, 0.362] | 0.000019 [0.000019, 0.000020] | 0.408 [0.402, 0.414] |
| 25K | Ret50 | 0.311 [0.304, 0.318] | 0.000025 [0.000025, 0.000026] | 0.430 [0.423, 0.435] |
| 25K | Ret25 | 0.237 [0.231, 0.243] | 0.000038 [0.000037, 0.000039] | 0.462 [0.456, 0.468] |

Trong capture Full từ 400 đến 25K, visual mass đổi từ 0.071 lên 0.390, còn density/key đổi từ 1.79e-04 xuống 1.58e-05. Ở 25K, Zero vẫn nhận 0.237 visual mass. Mass trên target đã sinh là 0.391 ở Full và 0.543 ở Cut. Các số đo này mô tả phân bổ attention khi giá trị hoặc vị trí visual thay đổi. Replay bên dưới đo hướng thay đổi của dự đoán trên target cố định.

Mass cấp video lấy tổng trọng số của vùng chia cho số hàng query–head hợp lệ. Density cấp video lấy tổng trọng số chia cho tổng số key vùng qua các hàng đó. Cut có 0 visual key nên visual density là N/A. Bảng cấp video lấy trung bình đều theo video, với CI percentile 95% từ 2.000 lượt bootstrap. Contrast tính hiệu trong từng video trước khi lấy trung bình.

F3 dùng CI cấp video cho các đường budget. Heatmap lấy trung bình đều theo forward của mass đã gộp head/query, với cùng thang màu cho Full và Cut. Bảng theo layer ghi số forward, số query và tổng số key trung bình. Bản nén mới giữ density từng nhóm forward, bỏ ID video và số key riêng từng vùng nên heatmap dùng thống kê mô tả cấp forward. [Tổng hợp capture](tables/campaign_attention_summary.csv) · [Contrast capture](tables/campaign_attention_contrasts.csv) · [Mass, density và số key theo layer](tables/campaign_attention_by_layer.csv)

![F3 · Phân bổ attention theo budget và layer](figures/F3_campaign_attention.png)

[PDF F3](figures/F3_campaign_attention.pdf)

## 6. Nhóm 2 · Fixed-trajectory replay

Mỗi budget có 50 cặp Full/Cut. Hai nhánh trong một cặp dùng chung target greedy IDs, vị trí proposal, lịch anchor và mask theo vòng Full. Cut bỏ visual key ở drafter, target giữ visual context. JSD lấy trên toàn bộ vocabulary theo đơn vị bit. Hit@1 so argmax của proposal với token target tại vị trí replay. Bảng sinh tự do ở mục 5 cung cấp τ proposal, τ effective, ESR, DSR và run ID của Full/Cut trên các lượt timing riêng. [Bảng timing VDC](tables/campaign_timing_summary.csv) · [Audit liên kết](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Sparrow_E2/timing_links.jsonl)

200 cặp dùng replay lưu trữ cap 128 token. Risk set và CI theo slot được tính lại trực tiếp từ các cặp gốc. [Audit replay lưu trữ](tables/replay_audit.csv)

| Budget | Cap token | N cặp | JSD bit | Top-1 changed | Hit@1 Full | Hit@1 Cut | Δ Hit@1 | Δ Hit@1 slot 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 400 | 128 | 50 | 0.006 [0.005, 0.007] | 0.102 [0.095, 0.110] | 0.212 [0.202, 0.222] | 0.211 [0.202, 0.221] | -0.001 [-0.003, 0.001] | 0.002 [-0.003, 0.006] |
| 3K | 128 | 50 | 0.024 [0.023, 0.025] | 0.222 [0.213, 0.231] | 0.199 [0.192, 0.207] | 0.203 [0.195, 0.210] | 0.003 [0.001, 0.006] | 0.008 [0.001, 0.014] |
| 13K | 128 | 50 | 0.073 [0.069, 0.076] | 0.367 [0.356, 0.379] | 0.177 [0.172, 0.183] | 0.187 [0.181, 0.193] | 0.009 [0.006, 0.012] | 0.028 [0.015, 0.040] |
| 25K | 128 | 50 | 0.117 [0.112, 0.122] | 0.459 [0.444, 0.473] | 0.167 [0.162, 0.173] | 0.184 [0.179, 0.191] | 0.017 [0.014, 0.020] | 0.045 [0.034, 0.058] |

Ở 25K, JSD là 0.117 [0.112, 0.122] bit và Δ Hit@1 Cut − Full là 0.017 [0.014, 0.020]. Tại slot 1 hiệu là 0.045 [0.034, 0.058]. Prefix survival qua slot 3 là 0.121 với Full và 0.156 với Cut. JSD định lượng thay đổi phân phối. Hit@1 và survival cho biết hướng thay đổi của dự đoán đúng và của prefix trên lịch anchor đã cố định.

Prefix survival tại slot k dùng số block khớp target qua k chia cho số block có slot k hợp lệ. First-rejection hazard chia số từ chối đầu tiên tại k cho risk set, gồm block có k hợp lệ và đã vượt mọi slot trước đó. Hit@1 tính trên mọi block có slot hợp lệ, gồm các slot sau lần từ chối đầu tiên. Cuối quỹ đạo chỉ đếm các slot quan sát được. Hazard hết risk set ghi N/A. Các tỷ lệ lấy trung bình trong video trước khi bootstrap video. Contrast chỉ dùng video có mẫu số dương ở cả hai arm. [Tổng hợp replay](tables/campaign_replay_summary.csv) · [Risk set và thống kê slot](tables/campaign_replay_slots.csv) · [Contrast slot](tables/campaign_replay_slot_contrasts.csv)

![F5 · Phân phối proposal và rủi ro theo slot](figures/F5_campaign_replay.png)

[PDF F5](figures/F5_campaign_replay.pdf)
