## 5. Nhóm 1B · VisualCut và attention

Zero giữ vị trí visual và triệt giá trị feature visual ở drafter. Cut bỏ các vị trí visual khỏi drafter. Ret75, Ret50 và Ret25 giữ một phần vị trí bằng selector temporal_spatial. Có 50 video tại mỗi ô budget × arm, tổng 1.200 capture.

Bốn chỉ số sinh tự do τ proposal, τ effective, ESR và DSR theo đúng budget/arm nằm trong bảng timing VDC, với run ID và backend của phép đo. Audit liên kết exact ghi 0/1.600 khóa cơ chế có đủ bằng chứng ghép timing sạch cho checkpoint này. Bảng dưới đây trích ba arm can thiệp. Các chỉ số timing mô tả cohort và cấu hình timing tương ứng. Các arm Ret có đủ bốn chỉ số trong CSV nguồn. [Bảng timing VDC](tables/campaign_timing_summary.csv) · [Audit liên kết](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Sparrow_Smatched/timing_links.jsonl)

### Sinh tự do VDC cho Full, Zero và Cut

| Budget | Arm | N timing | τ proposal | τ effective | ESR × | DSR × | Phiên timing |
|---|---|---:|---:|---:|---:|---:|---|
| 400 | Full | 50 | 1.383 [1.318, 1.452] | 2.383 [2.318, 2.452] | 1.639 [1.593, 1.690] | 1.735 [1.680, 1.797] | `vdc50_400_sdpa` · sdpa |
| 400 | Cut | 50 | 1.490 [1.405, 1.577] | 2.490 [2.405, 2.577] | 1.684 [1.633, 1.737] | 1.800 [1.732, 1.869] | `vdc50_400_sdpa` · sdpa |
| 400 | Zero | 50 | 1.480 | 2.480 | 1.671 | 1.789 | `p2-025` · sdpa |
| 3K | Full | 50 | 1.219 [1.156, 1.282] | 2.219 [2.156, 2.282] | 1.107 [1.089, 1.125] | 1.201 [1.169, 1.231] | `vdc50_3000_sdpa` · sdpa |
| 3K | Cut | 50 | 1.377 [1.305, 1.453] | 2.377 [2.305, 2.453] | 1.162 [1.142, 1.182] | 1.298 [1.260, 1.336] | `vdc50_3000_sdpa` · sdpa |
| 3K | Zero | 50 | 1.336 | 2.336 | 1.145 | 1.267 | `p2-026` · sdpa |
| 13K | Full | 50 | 0.891 [0.838, 0.938] | 1.891 [1.838, 1.938] | 0.707 [0.697, 0.716] | 0.450 [0.438, 0.462] | `vdc50_13000_sdpa` · sdpa |
| 13K | Cut | 50 | 1.241 [1.183, 1.296] | 2.241 [2.183, 2.296] | 0.770 [0.760, 0.779] | 0.535 [0.520, 0.549] | `vdc50_13000_sdpa` · sdpa |
| 13K | Zero | 50 | 1.140 | 2.140 | 0.748 | 0.504 | `p2-027` · sdpa |
| 25K | Full | 50 | 0.752 [0.703, 0.799] | 1.752 [1.703, 1.799] | 0.653 [0.644, 0.662] | 0.297 [0.289, 0.306] | `vdc50_25000_sdpa` · sdpa |
| 25K | Cut | 50 | 1.245 [1.184, 1.304] | 2.245 [2.184, 2.304] | 0.731 [0.722, 0.740] | 0.380 [0.370, 0.390] | `vdc50_25000_sdpa` · sdpa |
| 25K | Zero | 50 | 1.083 | 2.083 | 0.704 | 0.349 | `p2-028` · sdpa |

Full, Zero và Cut dùng 600 capture eager lưu trữ ngày 04/12. Các arm Ret dùng 600 capture mới. Các contrast dưới đây ghép ca trong cùng phiên capture và cùng quỹ đạo AR. Dữ liệu prefix lịch sử có bảng nguồn riêng. [Audit capture lưu trữ](tables/attention_audit.csv)

| Budget | Zero − Full · Δτ effective capture | Cut − Full · Δτ effective capture | Zero − Cut · Δτ effective capture |
|---|---:|---:|---:|
| 400 | 0.112 [0.059, 0.171] | 0.107 [0.051, 0.167] | 0.005 [-0.014, 0.025] |
| 3K | 0.107 [0.068, 0.145] | 0.160 [0.122, 0.203] | -0.054 [-0.085, -0.023] |
| 13K | 0.202 [0.159, 0.244] | 0.296 [0.250, 0.338] | -0.094 [-0.129, -0.062] |
| 25K | 0.304 [0.230, 0.380] | 0.456 [0.385, 0.526] | -0.152 [-0.186, -0.118] |

| Budget | Arm | Visual mass | Visual density/key | Mass trên target đã sinh |
|---|---|---:|---:|---:|
| 400 | Full | 0.149 [0.141, 0.158] | 0.000374 [0.000354, 0.000396] | 0.429 [0.414, 0.442] |
| 400 | Zero | 0.034 [0.033, 0.036] | 0.000086 [0.000083, 0.000090] | 0.482 [0.465, 0.496] |
| 400 | Cut | 0.000 [0.000, 0.000] | N/A | 0.497 [0.479, 0.511] |
| 400 | Ret75 | 0.125 [0.117, 0.133] | 0.000417 [0.000392, 0.000442] | 0.440 [0.425, 0.453] |
| 400 | Ret50 | 0.095 [0.089, 0.102] | 0.000478 [0.000447, 0.000510] | 0.454 [0.438, 0.467] |
| 400 | Ret25 | 0.060 [0.055, 0.065] | 0.000597 [0.000551, 0.000644] | 0.470 [0.453, 0.483] |
| 3K | Full | 0.302 [0.291, 0.313] | 0.000098 [0.000094, 0.000102] | 0.367 [0.359, 0.376] |
| 3K | Zero | 0.144 [0.142, 0.147] | 0.000047 [0.000046, 0.000048] | 0.463 [0.459, 0.467] |
| 3K | Cut | 0.000 [0.000, 0.000] | N/A | 0.524 [0.520, 0.529] |
| 3K | Ret75 | 0.264 [0.254, 0.275] | 0.000114 [0.000110, 0.000119] | 0.388 [0.380, 0.396] |
| 3K | Ret50 | 0.217 [0.207, 0.227] | 0.000141 [0.000134, 0.000148] | 0.413 [0.406, 0.421] |
| 3K | Ret25 | 0.147 [0.139, 0.155] | 0.000191 [0.000181, 0.000201] | 0.449 [0.444, 0.456] |
| 13K | Full | 0.455 [0.441, 0.468] | 0.000034 [0.000033, 0.000035] | 0.282 [0.271, 0.292] |
| 13K | Zero | 0.291 [0.286, 0.296] | 0.000022 [0.000021, 0.000022] | 0.414 [0.409, 0.419] |
| 13K | Cut | 0.000 [0.000, 0.000] | N/A | 0.534 [0.528, 0.539] |
| 13K | Ret75 | 0.409 [0.396, 0.422] | 0.000041 [0.000040, 0.000042] | 0.310 [0.299, 0.320] |
| 13K | Ret50 | 0.347 [0.335, 0.359] | 0.000052 [0.000050, 0.000054] | 0.346 [0.336, 0.357] |
| 13K | Ret25 | 0.253 [0.242, 0.263] | 0.000076 [0.000073, 0.000079] | 0.400 [0.392, 0.409] |
| 25K | Full | 0.537 [0.524, 0.551] | 0.000022 [0.000021, 0.000022] | 0.235 [0.225, 0.244] |
| 25K | Zero | 0.368 [0.363, 0.373] | 0.000015 [0.000015, 0.000015] | 0.385 [0.380, 0.391] |
| 25K | Cut | 0.000 [0.000, 0.000] | N/A | 0.536 [0.530, 0.541] |
| 25K | Ret75 | 0.483 [0.469, 0.497] | 0.000026 [0.000025, 0.000027] | 0.267 [0.257, 0.278] |
| 25K | Ret50 | 0.410 [0.397, 0.424] | 0.000033 [0.000032, 0.000034] | 0.312 [0.301, 0.323] |
| 25K | Ret25 | 0.299 [0.287, 0.311] | 0.000048 [0.000047, 0.000050] | 0.378 [0.368, 0.388] |

Trong capture Full từ 400 đến 25K, visual mass đổi từ 0.149 lên 0.537, còn density/key đổi từ 3.74e-04 xuống 2.18e-05. Ở 25K, Zero vẫn nhận 0.368 visual mass. Mass trên target đã sinh là 0.235 ở Full và 0.536 ở Cut. Các số đo này mô tả phân bổ attention khi giá trị hoặc vị trí visual thay đổi. Replay bên dưới đo hướng thay đổi của dự đoán trên target cố định.

Mass cấp video lấy tổng trọng số của vùng chia cho số hàng query–head hợp lệ. Density cấp video lấy tổng trọng số chia cho tổng số key vùng qua các hàng đó. Cut có 0 visual key nên visual density là N/A. Bảng cấp video lấy trung bình đều theo video, với CI percentile 95% từ 2.000 lượt bootstrap. Contrast tính hiệu trong từng video trước khi lấy trung bình.

F3 dùng CI cấp video cho các đường budget. Heatmap lấy trung bình đều theo forward của mass đã gộp head/query, với cùng thang màu cho Full và Cut. Bảng theo layer ghi số forward, số query và tổng số key trung bình. Bản nén mới giữ density từng nhóm forward, bỏ ID video và số key riêng từng vùng nên heatmap dùng thống kê mô tả cấp forward. [Tổng hợp capture](tables/campaign_attention_summary.csv) · [Contrast capture](tables/campaign_attention_contrasts.csv) · [Mass, density và số key theo layer](tables/campaign_attention_by_layer.csv)

![F3 · Phân bổ attention theo budget và layer](figures/F3_campaign_attention.png)

[PDF F3](figures/F3_campaign_attention.pdf)

## 6. Nhóm 2 · Fixed-trajectory replay

Mỗi budget có 50 cặp Full/Cut. Hai nhánh trong một cặp dùng chung target greedy IDs, vị trí proposal, lịch anchor và mask theo vòng Full. Cut bỏ visual key ở drafter, target giữ visual context. JSD lấy trên toàn bộ vocabulary theo đơn vị bit. Hit@1 so argmax của proposal với token target tại vị trí replay. Bảng sinh tự do ở mục 5 cung cấp τ proposal, τ effective, ESR, DSR và run ID của Full/Cut trên các lượt timing riêng. [Bảng timing VDC](tables/campaign_timing_summary.csv) · [Audit liên kết](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Sparrow_Smatched/timing_links.jsonl)

200 cặp dùng replay lưu trữ cap 128 token. Risk set và CI theo slot được tính lại trực tiếp từ các cặp gốc. [Audit replay lưu trữ](tables/replay_audit.csv)

| Budget | Cap token | N cặp | JSD bit | Top-1 changed | Hit@1 Full | Hit@1 Cut | Δ Hit@1 | Δ Hit@1 slot 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 400 | 128 | 50 | 0.056 [0.046, 0.067] | 0.267 [0.248, 0.286] | 0.205 [0.198, 0.213] | 0.210 [0.201, 0.219] | 0.005 [0.002, 0.007] | 0.017 [0.007, 0.027] |
| 3K | 128 | 50 | 0.113 [0.105, 0.121] | 0.421 [0.403, 0.439] | 0.183 [0.177, 0.189] | 0.197 [0.191, 0.204] | 0.015 [0.010, 0.019] | 0.030 [0.018, 0.041] |
| 13K | 128 | 50 | 0.239 [0.220, 0.257] | 0.586 [0.565, 0.608] | 0.150 [0.144, 0.157] | 0.188 [0.181, 0.195] | 0.037 [0.032, 0.043] | 0.081 [0.060, 0.102] |
| 25K | 128 | 50 | 0.360 [0.333, 0.389] | 0.695 [0.672, 0.720] | 0.127 [0.120, 0.134] | 0.186 [0.180, 0.193] | 0.059 [0.052, 0.067] | 0.131 [0.105, 0.158] |

Ở 25K, JSD là 0.360 [0.333, 0.389] bit và Δ Hit@1 Cut − Full là 0.059 [0.052, 0.067]. Tại slot 1 hiệu là 0.131 [0.105, 0.158]. Prefix survival qua slot 3 là 0.055 với Full và 0.165 với Cut. JSD định lượng thay đổi phân phối. Hit@1 và survival cho biết hướng thay đổi của dự đoán đúng và của prefix trên lịch anchor đã cố định.

Prefix survival tại slot k dùng số block khớp target qua k chia cho số block có slot k hợp lệ. First-rejection hazard chia số từ chối đầu tiên tại k cho risk set, gồm block có k hợp lệ và đã vượt mọi slot trước đó. Hit@1 tính trên mọi block có slot hợp lệ, gồm các slot sau lần từ chối đầu tiên. Cuối quỹ đạo chỉ đếm các slot quan sát được. Hazard hết risk set ghi N/A. Các tỷ lệ lấy trung bình trong video trước khi bootstrap video. Contrast chỉ dùng video có mẫu số dương ở cả hai arm. [Tổng hợp replay](tables/campaign_replay_summary.csv) · [Risk set và thống kê slot](tables/campaign_replay_slots.csv) · [Contrast slot](tables/campaign_replay_slot_contrasts.csv)

![F5 · Phân phối proposal và rủi ro theo slot](figures/F5_campaign_replay.png)

[PDF F5](figures/F5_campaign_replay.pdf)
