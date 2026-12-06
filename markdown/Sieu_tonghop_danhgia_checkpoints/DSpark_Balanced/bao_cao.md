# Báo cáo chẩn đoán DSpark Balanced

**Trạng thái INCOMPLETE.** Bản tổng hợp ngày 05/12/2026. Ô kết quả trống dành cho phép đo còn thiếu. Bảng lịch sử giữ nguyên phiên nguồn và cỡ mẫu. CI trong các bảng chuẩn là 95%.

## 1. Checkpoint và scorecard

**Phiên bản** Phase 2, step 6372. **Cấu hình** DSpark depth 3 · layers [1, 9, 17, 25, 33]. **Target** Qwen2.5-VL-3B-Instruct. [Báo cáo gốc](../../Baocao_DSpark_20261103/bao_cao_dspark_visualcut.md) · [Danh mục checkpoint](../../../HF_checkpoint.md)

| Nhóm | Mục tiêu | Ca tái dùng | Ca cần bù |
| --- | --- | --- | --- |
| 1A · VDC50 | 1200 | 0 | 1200 |
| 1B · Zero timing | 200 | 0 | 200 |
| 1A-FA | 300 | 0 | 300 |
| 1B · attention | 1200 | 0 | 1200 |
| 2 · replay (cặp) | 200 | 0 | 200 |
| 3 · held-out | 2100 | 0 | 2100 |

| Tiêu chí | Kết quả | Bằng chứng |
| --- | --- | --- |
| C1 · Chịu Cut |  |  |
| C2 · Sử dụng visual |  |  |
| C3 · Context dài và vị trí |  |  |
| C4 · Tăng tốc thực tế |  |  |
| C5 · Chất lượng và output contract |  |  |

## 2. Thiết lập và chất lượng dữ liệu

Ma trận mục tiêu dùng VDC50 với 50 video ở mỗi mốc 400/3K/13K/25K và selector temporal_spatial. Ở các lượt DFlash tháng 12, held-out giữ SDPA, max token mặc định 128 cho VDC/VideoChair/VidHalluc và 64 cho MVBench. ESR dùng tổng thời gian sinh AR/spec, DSR dùng decode timer AR/spec. Tau chỉ tính trên vòng verify hợp lệ. Bảng tính lại dùng bootstrap theo video, 2.000 lần lấy mẫu, seed 20261204.

| GPU | Backend | Torch | CUDA | Max token | Lượt nguồn |
| --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |

Phiên lưu trữ A100 dùng draft eager, target SDPA, bf16 và N=15 mỗi budget. Báo cáo gốc ghi 360 ca hợp lệ và parity 42/360.

[Provenance, hash cấu hình và manifest](provenance.json) · [Đối chiếu điều kiện tái dùng](../../RA_SOAT_TAI_SU_DUNG_CHAN_DOAN_5_CHECKPOINT_20261205.md)

## 3. Nhóm 1A · Visual retention

**Câu hỏi.** Giảm context của drafter ảnh hưởng thế nào đến acceptance, tốc độ và KV khi target vẫn nhận full video?

| Budget | Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | Visual giữ, TB | Draft KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Full |  |  |  |  |  |  |  |  |
| 400 | Ret75 |  |  |  |  |  |  |  |  |
| 400 | Ret50 |  |  |  |  |  |  |  |  |
| 400 | Ret25 |  |  |  |  |  |  |  |  |
| 400 | Ret10 |  |  |  |  |  |  |  |  |
| 400 | Cut |  |  |  |  |  |  |  |  |
| 3000 | Full |  |  |  |  |  |  |  |  |
| 3000 | Ret75 |  |  |  |  |  |  |  |  |
| 3000 | Ret50 |  |  |  |  |  |  |  |  |
| 3000 | Ret25 |  |  |  |  |  |  |  |  |
| 3000 | Ret10 |  |  |  |  |  |  |  |  |
| 3000 | Cut |  |  |  |  |  |  |  |  |
| 13000 | Full |  |  |  |  |  |  |  |  |
| 13000 | Ret75 |  |  |  |  |  |  |  |  |
| 13000 | Ret50 |  |  |  |  |  |  |  |  |
| 13000 | Ret25 |  |  |  |  |  |  |  |  |
| 13000 | Ret10 |  |  |  |  |  |  |  |  |
| 13000 | Cut |  |  |  |  |  |  |  |  |
| 25000 | Full |  |  |  |  |  |  |  |  |
| 25000 | Ret75 |  |  |  |  |  |  |  |  |
| 25000 | Ret50 |  |  |  |  |  |  |  |  |
| 25000 | Ret25 |  |  |  |  |  |  |  |  |
| 25000 | Ret10 |  |  |  |  |  |  |  |  |
| 25000 | Cut |  |  |  |  |  |  |  |  |

### Paired contrasts trong cùng phiên

| Budget | Contrast | N | Δ τ proposal | Δ τ effective | Δ ESR × | Δ DSR × |
| --- | --- | --- | --- | --- | --- | --- |
| 400 | Cut − Full |  |  |  |  |  |
| 400 | Ret10 − Full |  |  |  |  |  |
| 400 | Ret10 − Cut |  |  |  |  |  |
| 3000 | Cut − Full |  |  |  |  |  |
| 3000 | Ret10 − Full |  |  |  |  |  |
| 3000 | Ret10 − Cut |  |  |  |  |  |
| 13000 | Cut − Full |  |  |  |  |  |
| 13000 | Ret10 − Full |  |  |  |  |  |
| 13000 | Ret10 − Cut |  |  |  |  |  |
| 25000 | Cut − Full |  |  |  |  |  |
| 25000 | Ret10 − Full |  |  |  |  |  |
| 25000 | Ret10 − Cut |  |  |  |  |  |

### Timing lịch sử A100 · N=15 mỗi budget

| Budget | Arm | N | τ proposal | τ effective | ESR × | DSR × |
| --- | --- | --- | --- | --- | --- | --- |
| 400 | Full | 15 |  | 2.073 [1.958, 2.194] | 1.470 [1.350, 1.586] | 1.482 [1.362, 1.603] |
| 400 | Cut | 15 |  | 1.990 [1.885, 2.098] | 1.416 [1.301, 1.528] | 1.426 [1.313, 1.549] |
| 400 | Ret25 | 15 |  | 2.049 [1.932, 2.164] | 1.459 [1.343, 1.576] | 1.470 [1.347, 1.587] |
| 3000 | Full | 15 |  | 2.072 [1.975, 2.199] | 1.409 [1.259, 1.569] | 1.462 [1.287, 1.664] |
| 3000 | Cut | 15 |  | 2.007 [1.936, 2.082] | 1.387 [1.249, 1.550] | 1.431 [1.270, 1.610] |
| 3000 | Ret25 | 15 |  | 2.066 [1.974, 2.187] | 1.424 [1.273, 1.604] | 1.478 [1.291, 1.677] |
| 13000 | Full | 15 |  | 1.947 [1.838, 2.052] | 1.165 [1.111, 1.216] | 1.228 [1.160, 1.311] |
| 13000 | Cut | 15 |  | 1.837 [1.745, 1.931] | 1.169 [1.113, 1.230] | 1.227 [1.151, 1.309] |
| 13000 | Ret25 | 15 |  | 1.923 [1.819, 2.032] | 1.202 [1.145, 1.259] | 1.281 [1.202, 1.362] |
| 25000 | Full | 15 |  | 1.883 [1.800, 1.965] | 0.857 [0.819, 0.895] | 0.787 [0.733, 0.843] |
| 25000 | Cut | 15 |  | 1.829 [1.740, 1.922] | 0.883 [0.845, 0.925] | 0.821 [0.767, 0.882] |
| 25000 | Ret25 | 15 |  | 1.902 [1.804, 1.991] | 0.902 [0.859, 0.945] | 0.853 [0.789, 0.914] |

#### Retention ở A100

| Cấu hình                  | Budget | Retention tốt nhất theo mean $\tau$ | $\tau$ | Retained 25% − Full [95% CI] |
| --------------------------- | -----: | --------------------------------------- | -------: | ----------------------------: |
| Balanced [1, 9, 17, 25, 33] |    400 | Full                                    |    2.073 |        -0.024 [-0.066, 0.013] |
| Balanced [1, 9, 17, 25, 33] |     3K | Retained 50%                            |    2.079 |        -0.006 [-0.037, 0.028] |
| Balanced [1, 9, 17, 25, 33] |    13K | Full                                    |    1.947 |        -0.024 [-0.060, 0.012] |
| Balanced [1, 9, 17, 25, 33] |    25K | Retained 25%                            |    1.902 |         0.019 [-0.021, 0.064] |

[Nguồn lịch sử](../../Baocao_DSpark_20261103/bao_cao_dspark_visualcut.md)

![F1 · Visual cut and position · phiên lịch sử](figures/F1_lich_su.png)

[PDF](figures/F1_lich_su.pdf)

![F2 · Retention sweep · phiên lịch sử](figures/F2_lich_su.png)

[PDF](figures/F2_lich_su.pdf)

## 4. Nhóm 1A-FA · Tốc độ triển khai

**Câu hỏi.** Tại 13K và 25K, arm nào tăng tốc trên backend triển khai? Các lượt DFlash hiện có trong bảng dùng FA trên RTX 3090. Latency theo thành phần được báo bằng giây.

| Budget | Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | AR s | Spec s | Prefill s | Select s | Draft s | Verify s | KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 13000 | Full |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 13000 | Ret10 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 13000 | Cut |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 25000 | Full |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 25000 | Ret10 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 25000 | Cut |  |  |  |  |  |  |  |  |  |  |  |  |  |

![F4 · ESR, DSR, latency components and KV · phiên lịch sử](figures/F4_lich_su.png)

[PDF](figures/F4_lich_su.pdf)

## 5. Nhóm 1B · VisualCut và attention

**Câu hỏi.** Giá trị feature visual và số vị trí visual ảnh hưởng riêng thế nào? Zero giữ vị trí và triệt giá trị. Cut bỏ các vị trí visual ở drafter. Các số Sparrow dưới đây lấy từ capture eager. ESR/DSR để dành cho timing sạch đủ điều kiện ghép.

| Budget | Arm | N capture | τ proposal | τ effective | ESR × | DSR × | Visual mass | Visual density | Generated mass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Full |  |  |  |  |  |  |  |  |
| 400 | Zero |  |  |  |  |  |  |  |  |
| 400 | Cut |  |  |  |  |  |  |  |  |
| 400 | Ret75 |  |  |  |  |  |  |  |  |
| 400 | Ret50 |  |  |  |  |  |  |  |  |
| 400 | Ret25 |  |  |  |  |  |  |  |  |
| 3000 | Full |  |  |  |  |  |  |  |  |
| 3000 | Zero |  |  |  |  |  |  |  |  |
| 3000 | Cut |  |  |  |  |  |  |  |  |
| 3000 | Ret75 |  |  |  |  |  |  |  |  |
| 3000 | Ret50 |  |  |  |  |  |  |  |  |
| 3000 | Ret25 |  |  |  |  |  |  |  |  |
| 13000 | Full |  |  |  |  |  |  |  |  |
| 13000 | Zero |  |  |  |  |  |  |  |  |
| 13000 | Cut |  |  |  |  |  |  |  |  |
| 13000 | Ret75 |  |  |  |  |  |  |  |  |
| 13000 | Ret50 |  |  |  |  |  |  |  |  |
| 13000 | Ret25 |  |  |  |  |  |  |  |  |
| 25000 | Full |  |  |  |  |  |  |  |  |
| 25000 | Zero |  |  |  |  |  |  |  |  |
| 25000 | Cut |  |  |  |  |  |  |  |  |
| 25000 | Ret75 |  |  |  |  |  |  |  |  |
| 25000 | Ret50 |  |  |  |  |  |  |  |  |
| 25000 | Ret25 |  |  |  |  |  |  |  |  |

| Budget | Zero − Full · Δτ effective | Cut − Full · Δτ effective | Zero − Cut · Δτ effective |
| --- | --- | --- | --- |
| 400 |  |  |  |
| 3000 |  |  |  |
| 13000 |  |  |  |
| 25000 |  |  |  |

#### Full/Zero/Cut trên A100

| Budget | Full $\tau$ [95% CI] | Cut $\tau$ [95% CI] | Zero $\tau$ [95% CI] |    Cut − Full [95% CI] |   Zero − Full [95% CI] |
| -----: | ---------------------: | --------------------: | ---------------------: | ----------------------: | ----------------------: |
|    400 |   2.073 [1.955, 2.198] |  1.990 [1.883, 2.096] |   2.022 [1.908, 2.133] | -0.084 [-0.139, -0.035] | -0.051 [-0.104, -0.007] |
|     3K |   2.072 [1.977, 2.192] |  2.007 [1.937, 2.086] |   2.051 [1.966, 2.137] | -0.065 [-0.132, -0.003] |  -0.020 [-0.086, 0.034] |
|    13K |   1.947 [1.843, 2.050] |  1.837 [1.740, 1.929] |   1.894 [1.801, 1.987] | -0.111 [-0.186, -0.047] | -0.054 [-0.116, -0.000] |
|    25K |   1.883 [1.799, 1.970] |  1.829 [1.740, 1.923] |   1.854 [1.759, 1.947] | -0.054 [-0.106, -0.006] |  -0.030 [-0.077, 0.019] |

[Nguồn lịch sử](../../Baocao_DSpark_20261103/bao_cao_dspark_visualcut.md)

#### Mass và density tại 25K trên A100

| Cấu hình                  | Điều kiện | Visual mass | Visual density | Question mass | Generated-target-hidden mass | Normalized entropy |
| --------------------------- | ------------ | ----------: | -------------: | ------------: | ---------------------------: | -----------------: |
| Balanced [1, 9, 17, 25, 33] | Full         |       0.368 |          0.000 |         0.020 |                        0.387 |              0.455 |
| Balanced [1, 9, 17, 25, 33] | Cut          |       0.000 |             — |         0.044 |                        0.582 |              0.421 |
| Balanced [1, 9, 17, 25, 33] | Retained 25% |       0.239 |          0.000 |         0.026 |                        0.459 |              0.388 |
| Balanced [1, 9, 17, 25, 33] | Retained 50% |       0.295 |          0.000 |         0.023 |                        0.428 |              0.414 |
| Balanced [1, 9, 17, 25, 33] | Retained 75% |       0.335 |          0.000 |         0.021 |                        0.405 |              0.436 |
| Balanced [1, 9, 17, 25, 33] | Zero         |       0.278 |          0.000 |         0.027 |                        0.443 |              0.450 |

[Nguồn lịch sử](../../Baocao_DSpark_20261103/bao_cao_dspark_visualcut.md)

![F3 · Attention by draft layer · phiên lịch sử](figures/F3_lich_su.png)

[PDF](figures/F3_lich_su.pdf)

## 6. Nhóm 2 · Fixed-trajectory replay

**Câu hỏi.** Full và Cut thay đổi proposal thế nào trên cùng greedy trajectory và lịch anchor? Bảng timing cung cấp bối cảnh sinh tự do tại cùng budget. Replay và timing giữ hai quỹ đạo nguồn.

| Budget | Arm | N tự do | τ proposal | τ effective | ESR × | DSR × | Parity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Full |  |  |  |  |  |  |
| 400 | Cut |  |  |  |  |  |  |
| 3000 | Full |  |  |  |  |  |  |
| 3000 | Cut |  |  |  |  |  |  |
| 13000 | Full |  |  |  |  |  |  |
| 13000 | Cut |  |  |  |  |  |  |
| 25000 | Full |  |  |  |  |  |  |
| 25000 | Cut |  |  |  |  |  |  |

| Budget | N cặp gốc | JSD bit | Top-1 changed | Hit@1 Full | Hit@1 Cut | Δ Hit@1 | Δ Hit@1 slot 1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 400 |  |  |  |  |  |  |  |
| 3000 |  |  |  |  |  |  |  |
| 13000 |  |  |  |  |  |  |  |
| 25000 |  |  |  |  |  |  |  |

## 7. Nhóm 3 · Chất lượng và held-out

**Câu hỏi.** Full, Ret10 và Cut thay đổi điểm tác vụ, parity và tốc độ so với AR thế nào? Các ca quá ngắn có thể có timing và điểm chất lượng. N có τ đếm các ca có vòng verify hợp lệ.

### VideoChair

| Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR | Tokens spec | Lệch đầu tiên, TB | N có τ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full |  |  |  |  |  |  |  |  |  |  |
| Ret10 |  |  |  |  |  |  |  |  |  |  |
| Cut |  |  |  |  |  |  |  |  |  |  |

| Arm | Metric | N | Target AR | Spec | Spec − AR |
| --- | --- | --- | --- | --- | --- |
| Full | rouge_l_max |  |  |  |  |
| Full | gt_object_recall |  |  |  |  |
| Full | novel_content_word_ratio |  |  |  |  |
| Ret10 | rouge_l_max |  |  |  |  |
| Ret10 | gt_object_recall |  |  |  |  |
| Ret10 | novel_content_word_ratio |  |  |  |  |
| Cut | rouge_l_max |  |  |  |  |
| Cut | gt_object_recall |  |  |  |  |
| Cut | novel_content_word_ratio |  |  |  |  |

### VidHalluc

| Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR | Tokens spec | Lệch đầu tiên, TB | N có τ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full |  |  |  |  |  |  |  |  |  |  |
| Ret10 |  |  |  |  |  |  |  |  |  |  |
| Cut |  |  |  |  |  |  |  |  |  |  |

| Arm | Metric | N | Target AR | Spec | Spec − AR |
| --- | --- | --- | --- | --- | --- |
| Full | accuracy |  |  |  |  |
| Ret10 | accuracy |  |  |  |  |
| Cut | accuracy |  |  |  |  |

### MVBench

| Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR | Tokens spec | Lệch đầu tiên, TB | N có τ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full |  |  |  |  |  |  |  |  |  |  |
| Ret10 |  |  |  |  |  |  |  |  |  |  |
| Cut |  |  |  |  |  |  |  |  |  |  |

| Arm | Metric | N | Target AR | Spec | Spec − AR |
| --- | --- | --- | --- | --- | --- |
| Full | accuracy |  |  |  |  |
| Ret10 | accuracy |  |  |  |  |
| Cut | accuracy |  |  |  |  |

## 8. Insight bổ sung · Slot, draft iteration và text-state

### S1 · First rejection theo slot

Bảng minh họa slot 1 dùng Full và Cut, với risk set đếm số vòng đã tới slot. Bảng CSV giữ đủ các slot có trace.

| Budget | Arm | Video trong risk set | Block trong risk set | First reject | Hazard | Survival |
| --- | --- | --- | --- | --- | --- | --- |
| 400 | Full |  |  |  |  |  |
| 400 | Cut |  |  |  |  |  |
| 3000 | Full |  |  |  |  |  |
| 3000 | Cut |  |  |  |  |  |
| 13000 | Full |  |  |  |  |  |
| 13000 | Cut |  |  |  |  |  |
| 25000 | Full |  |  |  |  |  |
| 25000 | Cut |  |  |  |  |  |

### S2 · Tiến trình sinh và attention theo tầng

| Budget dài | Arm | N ghép | τ effective dài / 400 |
| --- | --- | --- | --- |
| 13000 | Full |  |  |
| 13000 | Ret75 |  |  |
| 13000 | Ret50 |  |  |
| 13000 | Ret25 |  |  |
| 13000 | Ret10 |  |  |
| 13000 | Cut |  |  |
| 25000 | Full |  |  |
| 25000 | Ret75 |  |  |
| 25000 | Ret50 |  |  |
| 25000 | Ret25 |  |  |
| 25000 | Ret10 |  |  |
| 25000 | Cut |  |  |

[Bảng mọi slot](tables/draft_slot.csv) · [Bảng iteration tuyệt đối và theo đoạn](tables/draft_iteration.csv). Đếm số vòng hợp lệ và số video ở từng điểm. Các phần chưa có trace được để trống.

| Panel cần bổ sung | Kết quả |
| --- | --- |
| Latency từng vòng |  |
| Mass/density theo đoạn sinh |  |
| Ca minh họa và token ID theo slot |  |

### S3 · Can thiệp text-state

| Điều kiện | Feature audit | τ proposal | τ effective | ESR × | DSR × | Matched replay |
| --- | --- | --- | --- | --- | --- | --- |
| G × Full |  |  |  |  |  |  |
| G × Cut |  |  |  |  |  |  |
| A × Full |  |  |  |  |  |  |
| A × Cut |  |  |  |  |  |  |
| N × Full |  |  |  |  |  |  |
| N × Cut |  |  |  |  |  |  |

## 9. Diễn giải tổng hợp

Phiên A100 tại 25K cho ESR Full **0.857× [0.819, 0.895]** và DSR **0.787× [0.733, 0.843]**. Ret25 có ESR **0.902× [0.859, 0.945]** trên cùng 15 video.

| Kết luận cần bổ sung | Kết quả |
| --- | --- |
| Policy được chọn theo tiêu chí tốc độ/chất lượng |  |
| Bottleneck đã xác nhận |  |
| Kiểm định cơ chế bổ sung |  |

## 10. Giới hạn và kết luận

Kết luận giới hạn ở checkpoint, cohort, backend và GPU từng phiên. ESR/DSR của mỗi ô dùng AR cùng phiên. Exact parity là khớp toàn chuỗi greedy. Kết quả điểm tác vụ dùng thước đo riêng. Trạng thái INCOMPLETE theo coverage ở mục 1.

Kết quả N=15 trên A100 là evidence lưu trữ. Journal gốc và ô VDC50 tương ứng để trống.

## 11. Phụ lục tái lập

| Hình theo template | File | Phạm vi |
| --- | --- | --- |
| F1 · Visual cut | [PDF](figures/F1_lich_su.pdf) · [PNG](figures/F1_lich_su.png) | Phiên lịch sử |
| F2 · Retention | [PDF](figures/F2_lich_su.pdf) · [PNG](figures/F2_lich_su.png) | Phiên lịch sử |
| F3 · Attention | [PDF](figures/F3_lich_su.pdf) · [PNG](figures/F3_lich_su.png) | Phiên lịch sử |
| F4 · Runtime | [PDF](figures/F4_lich_su.pdf) · [PNG](figures/F4_lich_su.png) | Phiên lịch sử |
| F5 · Replay |  |  |
| F6 · Held-out |  |  |
| S1 · Slot |  |  |
| S2 · Iteration |  |  |
| S3 · Text-state |  |  |

- [Provenance và hash cấu hình](provenance.json)
- [Coverage](tables/coverage.csv) · [Manifest ca còn thiếu](../../../results/checkpoint_diagnostics_report_pack_20261205/DSpark_Balanced_pending.jsonl)
- [Bảng bốn metric](tables/metrics_summary.csv) · [Paired contrasts](tables/paired_contrasts.csv)
- [Template](../../TEMPLATE_CHAN_DOAN_CHECKPOINT.md) · [Script dựng báo cáo và hình](../../../results/checkpoint_diagnostics_report_pack_20261205/build_reports.py)

| Lượt | Config nguồn | Raw JSONL |
| --- | --- | --- |
|  |  |  |

### Dựng lại từ repo root

```bash
MPLCONFIGDIR=/tmp/vdflash-report-pack python results/checkpoint_diagnostics_report_pack_20261205/build_reports.py
```

