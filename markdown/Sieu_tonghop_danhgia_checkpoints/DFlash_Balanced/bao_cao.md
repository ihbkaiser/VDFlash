# Báo cáo chẩn đoán DFlash Balanced

**Thực nghiệm đã audit đủ. Báo cáo INCOMPLETE theo §8 của template.** Cập nhật ngày 07/12/2026. Các bảng và hình dùng toàn bộ bằng chứng còn lưu. Ô thiếu CI hoặc bằng chứng ghi N/D và có lý do ở mục 10.

## 1. Checkpoint và scorecard

**Phiên bản** Phase 2, step 6375. **Cấu hình** DFlash depth 3 · layers [1, 9, 17, 25, 33] · block 16. **Target** Qwen2.5-VL-3B-Instruct. [Báo cáo gốc](../../Baocao_DFlash_4Config_20261029/bao_cao_dflash_3layer_balanced_1_9_17_25_33.md) · [Danh mục checkpoint](../../../HF_checkpoint.md)

| Nhóm | Mục tiêu | Tái dùng | Chạy bù | Đã audit |
|---|---:|---:|---:|---:|
| 1A · Sweep VDC50 | 1200 | 400 | 800 | 1200 |
| 1B · Zero timing | 200 | 0 | 200 | 200 |
| 1A-FA · Triển khai | 300 | 100 | 200 | 300 |
| 1B · Attention | 1200 | 0 | 1200 | 1200 |
| 2 · Replay Full/Cut (cặp) | 200 | 100 | 100 | 200 |
| 3 · Held-out | 2100 | 1400 | 700 | 2100 |

| Tiêu chí | Trạng thái | Bằng chứng |
|---|---|---|
| C1 · Chịu Cut | CHƯA ĐẠT TIÊU CHÍ | 0/4 budget có cận dưới Δτ effective > −0,05. Có CI ghép cặp toàn cohort ở 4/4 budget. Xem mục 3. |
| C2 · Sử dụng visual | OBSERVED | Replay 25K, N=50. JSD 0.1532 bit. ΔHit@1 Cut − Full +0.46 [+0.08, +0.85] điểm %. Xem mục 6. |
| C3 · Context dài và vị trí | OBSERVED | Full có τ effective ở 13K/25K bằng 0.889×/0.884× so với 400. Trace sinh tự do đủ 8/24 ô. Xem mục 8. |
| C4 · Tăng tốc thực tế | OBSERVED | 2/2 ô có CI đạt cận dưới ESR >1×. Hiện có CI ở 2/6 ô. ESR điểm cao nhất 1.058× tại 13K Ret10. Xem mục 4. |
| C5 · Chất lượng và output contract | PARTIAL | Parity theo ô held-out 22.0%–100.0%. Có 8/12 ô điểm chất lượng. Xem mục 7. |

## 2. Thiết lập và chất lượng dữ liệu

Ma trận mục tiêu dùng VDC50 với 50 video ở mỗi mốc 400/3K/13K/25K và selector temporal_spatial. Ở các lượt DFlash tháng 12, held-out giữ SDPA, max token mặc định 128 cho VDC/VideoChair/VidHalluc và 64 cho MVBench. ESR dùng tổng thời gian sinh AR/spec, DSR dùng decode timer AR/spec. Tau chỉ tính trên vòng verify hợp lệ. Bảng tính lại dùng bootstrap theo video, 2.000 lần lấy mẫu, seed 20261204.

| GPU | Backend | Torch | CUDA | Max token | Lượt nguồn |
| --- | --- | --- | --- | --- | --- |
| NVIDIA RTX A4000 | sdpa | 2.5.1+cu121 | 12.1 | 64 | mvbench |
| NVIDIA GeForce RTX 3090 | vdflash_fa | 2.5.1+cu121 | 12.1 | 128 | vdc50_13000_fa, vdc50_25000_fa |
| NVIDIA GeForce RTX 3090 | sdpa | 2.5.1+cu121 | 12.1 | 128 | vdc50_13000_sdpa, vdc50_25000_sdpa |
| NVIDIA RTX A4000 | sdpa | 2.5.1+cu121 | 12.1 | 128 | vdc50_3000_sdpa, vdc50_400_sdpa, videochair, vidhalluc |

| Frames trong config | Min pixels | Max pixels |
| --- | --- | --- |
| 12 | 200704 | 200704 |

Pixel và frame ở bảng này là giá trị mặc định trong run config. Budget VDC dùng calibration theo từng mẫu. Mỗi arm tương thích có sẵn Target AR ghép trong phiên nguồn.

[Provenance, hash cấu hình và manifest](provenance.json) · [Đối chiếu điều kiện tái dùng](../../RA_SOAT_TAI_SU_DUNG_CHAN_DOAN_5_CHECKPOINT_20261205.md)

### Timing chạy bù đã audit

| GPU | Backend | Torch | CUDA | Max token | Job timing bổ sung |
|---|---|---|---|---:|---|
| NVIDIA GeForce RTX 3090 | sdpa | 2.5.1+cu121 | 12.1 | 128 | p1-003, p1-004, p2-023, p2-024, p2-027, p2-028 |
| NVIDIA GeForce RTX 3090 | vdflash_fa | 2.5.1+cu121 | 12.1 | 128 | p1-001, p1-002 |
| NVIDIA RTX A4000 | sdpa | 2.5.1+cu121 | 12.1 | 64 | p3-035 |
| NVIDIA RTX A4000 | sdpa | 2.5.1+cu121 | 12.1 | 128 | p2-021, p2-022, p2-025, p2-026, p3-036, p3-037 |

SHA-256 trọng số kiểm lại lúc tổng hợp là `77cdbc44dea0e08cc1ee958e3efcef61318e756a77366f4fcef799435d5c3d41`. SHA-256 draft config là `45f0ab85bd947d681cc617eff8cf9c28eeebf6f60050419de65f9f0d8c770c78`. Xem [run config và provenance chung](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Balanced/run_config.json) để phân biệt các phiên, GPU và backend.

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

## 8. Insight bổ sung · Slot và draft iteration

### S1 · First rejection theo slot

Trace sinh tự do SDPA ngày 04/12 có 50 video mỗi arm ở bốn budget cho Full và Cut. Còn thiếu Ret75, Ret50, Ret25, Ret10 và Zero. Replay Full/Cut có 50 video mỗi budget trên lịch anchor AR cố định từ job bổ sung p2-029, p2-032 và replay lịch sử ở 3,000, 25,000. Replay Balanced lịch sử ở 3K và 25K dùng tối đa 256 token sinh. Các replay bổ sung dùng tối đa 128 token, vì vậy độ phủ anchor khác giữa các budget. Hai quỹ đạo được trình bày riêng.

Ở slot k, survival là số block nhận ít nhất k proposal chia cho số block đủ slot k. Hazard là số từ chối lần đầu ở k chia cho số block đủ slot k và đã nhận k−1 proposal. Trace SDPA dùng cờ hợp lệ để loại vòng bị giới hạn độ dài hoặc EOS. Replay chỉ tính các vị trí có token đích ghi nhận, kể cả block cuối bị cắt.

| Budget | Quỹ đạo | Arm | Video tới slot | Block tới slot | First reject | Hazard |
|---:|---|---|---:|---:|---:|---:|
| 400 | Replay bổ sung | Cut | 50 | 2366 | 771 | 32.6% |
| 400 | Replay bổ sung | Full | 50 | 2366 | 737 | 31.1% |
| 400 | Sinh tự do | Cut | 50 | 2258 | 783 | 34.7% |
| 400 | Sinh tự do | Full | 50 | 2154 | 682 | 31.7% |
| 3,000 | Replay lịch sử | Cut | 50 | 4550 | 1552 | 34.1% |
| 3,000 | Replay lịch sử | Full | 50 | 4550 | 1488 | 32.7% |
| 3,000 | Sinh tự do | Cut | 50 | 2491 | 891 | 35.8% |
| 3,000 | Sinh tự do | Full | 50 | 2398 | 827 | 34.5% |
| 13,000 | Replay bổ sung | Cut | 50 | 2866 | 1050 | 36.6% |
| 13,000 | Replay bổ sung | Full | 50 | 2866 | 997 | 34.8% |
| 13,000 | Sinh tự do | Cut | 50 | 2633 | 988 | 37.5% |
| 13,000 | Sinh tự do | Full | 50 | 2535 | 860 | 33.9% |
| 25,000 | Replay lịch sử | Cut | 50 | 4981 | 1748 | 35.1% |
| 25,000 | Replay lịch sử | Full | 50 | 4981 | 1739 | 34.9% |
| 25,000 | Sinh tự do | Cut | 50 | 2567 | 941 | 36.7% |
| 25,000 | Sinh tự do | Full | 50 | 2535 | 856 | 33.8% |

![S1 · First rejection theo slot](figures/S1_campaign_slots.png)

[PDF](figures/S1_campaign_slots.pdf) · [Bảng mọi slot](tables/campaign_slots.csv). Bảng có số block đủ slot, số block trong risk set, số first rejection, survival và Hit@1 của replay. Giá trị hazard để trống khi risk set bằng 0.

Ví dụ sinh tự do 13K và 25K chọn theo thứ hạng Δτ effective Cut − Full trên các video ghép được. Dùng thứ tự ID để xử lý đồng hạng. Vị trí phân kỳ so với AR được giữ theo chỉ số trong trace.

| Budget | Hạng Δτ | Video | Δτ | Token Full / Cut | Phân kỳ Full / Cut |
|---:|---|---|---:|---:|---|
| 13,000 | Giảm nhiều nhất | [v_ZK4Y6nOton8](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) | -0.389 | 128 / 128 | 7 / 7 |
| 13,000 | Hạng giữa | [v_9k19UUJtldg](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) | -0.073 | 128 / 128 | 34 / 34 |
| 13,000 | Tăng nhiều nhất | [v_eS-VU_XV1K8](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) | +0.197 | 128 / 128 | 115 / 115 |
| 25,000 | Giảm nhiều nhất | [v_CTJej0rZMiI](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) | -0.578 | 128 / 128 | 23 / 23 |
| 25,000 | Hạng giữa | [v_-HpCLXdtcas](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) | -0.023 | 128 / 128 | 45 / 45 |
| 25,000 | Tăng nhiều nhất | [v_IfugNwywj-k](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) | +0.316 | 128 / 128 | 90 / 90 |

### S2 · Tiến trình sinh và attention theo tầng

Sweep SDPA lưu τ proposal và τ effective theo vòng tuyệt đối và theo ba phần đầu/giữa/cuối của output trên các arm đã xác định ở S1. τ effective đếm token commit trong các vòng hợp lệ, gồm một token của target. Bảng kèm số vòng và số video, số token, phân phối độ dài prefix và tỷ lệ chấp nhận hết block. Ở 25K, Full có τ effective 2.291, 2.203 và 2.193 lần lượt ở đầu, giữa và cuối output.

Capture bổ sung Full/Zero/Cut/Ret75/Ret50/Ret25 giữ attention mass/density theo tầng, vòng và vị trí bắt đầu block. Các dải 0–31, 32–63, 64–95 và 96–127 là vị trí token tuyệt đối. Mỗi forward có trọng số bằng nhau khi gộp trong dải. Bảng kèm số forward, số key/query trung bình và đủ các vùng attention. Chưa xác định được ba phần chuẩn hóa của capture bổ sung vì thiếu độ dài output theo ca. Ở 25K, trong capture Full, mass visual của tầng 3 là 58.5% ở dải đầu và 42.2% ở dải cuối.

![S2 · Draft iteration và attention](figures/S2_campaign_iterations.png)

[PDF](figures/S2_campaign_iterations.pdf) · [Bảng vòng và attention](tables/campaign_iterations.csv).

Lượt timing bổ sung chỉ còn summary cấp nhóm sau khi nén. Các tệp capture bổ sung lưu số forward theo tọa độ nhưng thiếu ID ca theo forward, token commit và cờ EOS/censor. Vì vậy các ô S1/S2 sinh tự do ngoài phạm vi trên, latency từng vòng và speedup theo đoạn chưa có số đo. Các ví dụ từ trace sạch dùng chỉ số phân kỳ và chiều dài sinh. Chưa có đề xuất token ID theo slot kèm nhãn visual và nguồn nhãn để phân tích lỗi theo từ hoặc ghép strata.

### S3 · Text-state

S3 không được kích hoạt trong phạm vi cơ sở. Nguồn lịch sử và phạm vi cũ nằm trong [bản ngày 05/12](bao_cao_20261205.md#8-insight-bổ-sung--slot-draft-iteration-và-text-state).

## 9. Diễn giải tổng hợp

**Đổi giá trị visual và acceptance.** Replay 25K, N=50. JSD 0.1532 bit. ΔHit@1 Cut − Full +0.46 [+0.08, +0.85] điểm %. Xem mục 6. Cut làm tăng Hit@1 trong replay 25K trên cohort này. JSD đo sự dịch chuyển phân phối. Hit@1 đo ích lợi dự đoán token trên quỹ đạo replay.

**Độ dài context và vị trí lỗi.** Full có τ effective ở 13K/25K bằng 0.889×/0.884× so với 400. Trace sinh tự do đủ 8/24 ô. Xem mục 8. Dùng hazard của sinh tự do và hazard replay như hai phép đo riêng.

**Hiệu năng triển khai.** Ở 13K Ret10 trên NVIDIA GeForce RTX 3090 (vdflash_fa), τ proposal 1.282, τ effective 2.282, ESR 1.058×, DSR 1.217×. 2/2 ô có CI đạt cận dưới ESR >1×. Hiện có CI ở 2/6 ô. ESR điểm cao nhất 1.058× tại 13K Ret10. Xem mục 4. Decode chiếm 29.2% thời gian sinh speculative trung bình trong ô này. Xem breakdown ở mục 4 trước khi quy phần chênh lệch cho một thành phần cụ thể.

**Policy và chất lượng.** Parity theo ô held-out 22.0%–100.0%. Có 8/12 ô điểm chất lượng. Xem mục 7. Chỉ chọn policy cho phạm vi đã đo. Các ô thiếu quality hoặc CI giữ trạng thái chưa phân định.

## 10. Giới hạn và kết luận

**Nghiệm thu thực thi.** Đủ 5,200 ca hoặc cặp (2,000 tái dùng, 3,200 chạy bù), không còn ca thiếu trong manifest. Kết quả áp dụng cho checkpoint, cohort và runtime đã ghi ở từng bảng.

**Nghiệm thu bằng chứng.** Dữ liệu dọn theo summary trước khi dựng báo cáo đã làm mất một số giá trị từng video để tính CI, điểm held-out, trace và hash. Báo cáo giữ INCOMPLETE theo điều kiện §8. Trong 1,600 liên kết theo khóa video/budget/arm có 0 liên kết xác minh đủ input, mask và quỹ đạo ở mức ca. Các bảng timing sạch cung cấp bối cảnh; số đo capture/replay giữ phạm vi riêng.

[Danh sách ô và trường cần khôi phục](tables/campaign_evidence_gaps.csv) · [Audit coverage và checksum nguồn](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Balanced/coverage_audit.json) · [Timing links theo ca](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Balanced/timing_links.jsonl)

## 11. Phụ lục tái lập

| Hình | PDF | PNG 300 dpi |
|---|---|---|
| F1 · Cut và Zero | [PDF](figures/F1_campaign.pdf) | [PNG](figures/F1_campaign.png) |
| F2 · Sweep retention | [PDF](figures/F2_campaign.pdf) | [PNG](figures/F2_campaign.png) |
| F3 · Attention | [PDF](figures/F3_campaign_attention.pdf) | [PNG](figures/F3_campaign_attention.png) |
| F4 · Timing triển khai | [PDF](figures/F4_campaign.pdf) | [PNG](figures/F4_campaign.png) |
| F5 · Fixed trajectory replay | [PDF](figures/F5_campaign_replay.pdf) | [PNG](figures/F5_campaign_replay.png) |
| F6 · Held-out | [PDF](figures/F6_campaign.pdf) | [PNG](figures/F6_campaign.png) |
| S1 · First rejection theo slot | [PDF](figures/S1_campaign_slots.pdf) | [PNG](figures/S1_campaign_slots.png) |
| S2 · Draft iteration và output progress | [PDF](figures/S2_campaign_iterations.pdf) | [PNG](figures/S2_campaign_iterations.png) |

[Bản báo cáo và nguồn lịch sử](bao_cao_20261205.md) · [Provenance nguồn cũ](provenance.json)

[Manifest ca đã audit](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Balanced/expected_cases.jsonl) · [Coverage theo ô](tables/campaign_coverage.csv) · [Coverage toàn chiến dịch](../../../results/checkpoint_followup_campaign_20261205/coverage_report.md) · [Log DSpark](../../../results/checkpoint_followup_campaign_20261205/phase-4.log)

### Dựng lại từ repo root

```bash
.venv/bin/python -m scripts.report_checkpoint_coverage
.venv/bin/python -m scripts.report_checkpoint_timing
.venv/bin/python -m scripts.report_checkpoint_mechanisms
.venv/bin/python -m scripts.report_checkpoint_iterations
.venv/bin/python -m scripts.finalize_checkpoint_reports
```
