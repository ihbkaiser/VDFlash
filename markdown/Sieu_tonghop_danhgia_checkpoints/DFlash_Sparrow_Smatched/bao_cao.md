# Báo cáo chẩn đoán DFlash Sparrow-Smatched

**Thực nghiệm đã audit đủ. Báo cáo INCOMPLETE theo §8 của template.** Cập nhật ngày 07/12/2026. Các bảng và hình dùng toàn bộ bằng chứng còn lưu. Ô thiếu CI hoặc bằng chứng ghi N/D và có lý do ở mục 10.

## 1. Checkpoint và scorecard

**Phiên bản** Phase 2, step 6372. **Cấu hình** DFlash depth 3 · layers [1, 9, 17, 25, 33] · block 16 · IVSB L17 + Recursive-1. **Target** Qwen2.5-VL-3B-Instruct. [Báo cáo gốc](../../Baocao_Sparrow_Smatched_3B_20261204/bao_cao_sparrow_smatched_3b_20261204.md) · [Danh mục checkpoint](../../../HF_checkpoint.md)

| Nhóm | Mục tiêu | Tái dùng | Chạy bù | Đã audit |
|---|---:|---:|---:|---:|
| 1A · Sweep VDC50 | 1200 | 1200 | 0 | 1200 |
| 1B · Zero timing | 200 | 0 | 200 | 200 |
| 1A-FA · Triển khai | 300 | 300 | 0 | 300 |
| 1B · Attention | 1200 | 600 | 600 | 1200 |
| 2 · Replay Full/Cut (cặp) | 200 | 200 | 0 | 200 |
| 3 · Held-out | 2100 | 2100 | 0 | 2100 |

| Tiêu chí | Trạng thái | Bằng chứng |
|---|---|---|
| C1 · Chịu Cut | PASS | 4/4 budget có cận dưới Δτ effective > −0,05. Có CI ghép cặp toàn cohort ở 4/4 budget. Xem mục 3. |
| C2 · Sử dụng visual | OBSERVED | Replay 25K, N=50. JSD 0.3603 bit. ΔHit@1 Cut − Full +5.91 [+5.18, +6.68] điểm %. Xem mục 6. |
| C3 · Context dài và vị trí | OBSERVED | Full có τ effective ở 13K/25K bằng 0.794×/0.735× so với 400. Trace sinh tự do đủ 24/24 ô. Xem mục 8. |
| C4 · Tăng tốc thực tế | OBSERVED | 4/6 ô có CI đạt cận dưới ESR >1×. Hiện có CI ở 6/6 ô. ESR điểm cao nhất 1.051× [1.042, 1.060] tại 13K Cut. Xem mục 4. |
| C5 · Chất lượng và output contract | OBSERVED | Parity theo ô held-out 22.0%–100.0%. Có 12/12 ô điểm chất lượng. Xem mục 7. |

## 2. Thiết lập và chất lượng dữ liệu

Ma trận mục tiêu dùng VDC50 với 50 video ở mỗi mốc 400/3K/13K/25K và selector temporal_spatial. Ở các lượt DFlash tháng 12, held-out giữ SDPA, max token mặc định 128 cho VDC/VideoChair/VidHalluc và 64 cho MVBench. ESR dùng tổng thời gian sinh AR/spec, DSR dùng decode timer AR/spec. Tau chỉ tính trên vòng verify hợp lệ. Bảng tính lại dùng bootstrap theo video, 2.000 lần lấy mẫu, seed 20261204.

| GPU | Backend | Torch | CUDA | Max token | Lượt nguồn |
| --- | --- | --- | --- | --- | --- |
| NVIDIA RTX A4000 | sdpa | 2.5.1+cu121 | 12.1 | 64 | mvbench |
| NVIDIA GeForce RTX 3090 | vdflash_fa | 2.5.1+cu121 | 12.1 | 128 | vdc50_13000_fa, vdc50_25000_fa |
| NVIDIA GeForce RTX 3090 | sdpa | 2.5.1+cu121 | 12.1 | 128 | vdc50_13000_sdpa, vdc50_25000_sdpa, vidhalluc |
| NVIDIA RTX A4000 | sdpa | 2.5.1+cu121 | 12.1 | 128 | vdc50_3000_sdpa, vdc50_400_sdpa, videochair |

| Frames trong config | Min pixels | Max pixels |
| --- | --- | --- |
| 12 | 200704 | 200704 |

Pixel và frame ở bảng này là giá trị mặc định trong run config. Budget VDC dùng calibration theo từng mẫu. Mỗi arm tương thích có sẵn Target AR ghép trong phiên nguồn.

VidHalluc trong phiên Smatched chạy trên 3090 và giữ AR của chính phiên đó. Hash AR chỉ trùng 90/100 mẫu khi đối chiếu phiên E2 trên A4000.

[Provenance, hash cấu hình và manifest](provenance.json) · [Đối chiếu điều kiện tái dùng](../../RA_SOAT_TAI_SU_DUNG_CHAN_DOAN_5_CHECKPOINT_20261205.md)

### Timing chạy bù đã audit

| GPU | Backend | Torch | CUDA | Max token | Job timing bổ sung |
|---|---|---|---|---:|---|
| NVIDIA GeForce RTX 3090 | sdpa | 2.5.1+cu121 | 12.1 | 128 | p2-027, p2-028 |
| NVIDIA RTX A4000 | sdpa | 2.5.1+cu121 | 12.1 | 128 | p2-025, p2-026 |

SHA-256 trọng số kiểm lại lúc tổng hợp là `5f2a499716bb6bcf9100f8499e544a859ce2da2bd4545870b38d833b3ae3b5bb`. SHA-256 draft config là `45f0ab85bd947d681cc617eff8cf9c28eeebf6f60050419de65f9f0d8c770c78`. Xem [run config và provenance chung](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Sparrow_Smatched/run_config.json) để phân biệt các phiên, GPU và backend.

## 3. Nhóm 1A · Visual retention

Target nhận toàn bộ video ở mọi arm. Full và Zero giữ các vị trí visual, Zero đặt feature visual ở drafter về 0, còn Cut bỏ các vị trí đó. Ret10/25/50/75 dùng selector `temporal_spatial`. N nhận diện số ca đã audit, N τ đếm ca có vòng xác minh hợp lệ. ESR và DSR tính tỷ số AR/spec theo từng ca cùng lượt trước khi lấy trung bình. Các ô có ngoặc vuông mang CI bootstrap 95% từ hồ sơ từng mẫu lịch sử. Hình và bảng dùng trung bình theo mẫu cho cả hai τ. Với summary nén, τ proposal = τ effective − 1 do mỗi vòng hợp lệ có một target bonus token. Các tổng hợp nén giữ số trung bình toàn độ chính xác và thiếu CI từng arm. N τ và số visual token được đối chiếu từ toàn bộ ID và parity trong log. Số token giữ của lượt nén được tính từ số token ở log và quy tắc làm tròn lên của selector.

[Bảng nguồn, GPU, N theo metric và SHA-256](tables/campaign_timing_summary.csv) · [Các contrast và phạm vi ghép](tables/campaign_timing_contrasts.csv).

| Budget | Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Visual giữ, TB | KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Full | [vdc50_400_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.383 [1.318, 1.452] | 2.383 [2.318, 2.452] | 1.639 [1.593, 1.690] | 1.735 [1.680, 1.797] | 22% | 398.7 | 1.68 |
| 400 | Ret75 | [vdc50_400_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.418 [1.344, 1.491] | 2.418 [2.344, 2.491] | 1.647 [1.597, 1.703] | 1.750 [1.690, 1.817] | 22% | 299.1 | 1.39 |
| 400 | Ret50 | [vdc50_400_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.439 [1.365, 1.514] | 2.439 [2.365, 2.514] | 1.663 [1.616, 1.714] | 1.769 [1.711, 1.832] | 22% | 199.4 | 1.09 |
| 400 | Ret25 | [vdc50_400_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.461 [1.382, 1.541] | 2.461 [2.382, 2.541] | 1.670 [1.622, 1.720] | 1.782 [1.720, 1.847] | 22% | 99.8 | 0.80 |
| 400 | Ret10 | [vdc50_400_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.499 [1.410, 1.590] | 2.499 [2.410, 2.590] | 1.683 [1.637, 1.732] | 1.803 [1.738, 1.871] | 22% | 40.2 | 0.63 |
| 400 | Cut | [vdc50_400_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.490 [1.405, 1.577] | 2.490 [2.405, 2.577] | 1.684 [1.633, 1.737] | 1.800 [1.732, 1.869] | 22% | 0.0 | 0.51 |
| 400 | Zero | [p2-025](../../../results/checkpoint_followup_campaign_20261205/p2-025/summary.json) · sdpa · A4000 | 50 | 50 | 1.480 | 2.480 | 1.671 | 1.789 | 22% | 398.7 | 1.68 |
| 3000 | Full | [vdc50_3000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.219 [1.156, 1.282] | 2.219 [2.156, 2.282] | 1.107 [1.089, 1.125] | 1.201 [1.169, 1.231] | 28% | 3082.0 | 9.57 |
| 3000 | Ret75 | [vdc50_3000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.259 [1.193, 1.324] | 2.259 [2.193, 2.324] | 1.123 [1.103, 1.142] | 1.224 [1.189, 1.257] | 28% | 2311.5 | 7.31 |
| 3000 | Ret50 | [vdc50_3000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.297 [1.228, 1.367] | 2.297 [2.228, 2.367] | 1.132 [1.113, 1.150] | 1.244 [1.209, 1.278] | 28% | 1541.0 | 5.05 |
| 3000 | Ret25 | [vdc50_3000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.333 [1.262, 1.402] | 2.333 [2.262, 2.402] | 1.146 [1.126, 1.165] | 1.268 [1.232, 1.303] | 28% | 770.5 | 2.79 |
| 3000 | Ret10 | [vdc50_3000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.379 [1.308, 1.452] | 2.379 [2.308, 2.452] | 1.162 [1.143, 1.181] | 1.297 [1.260, 1.334] | 28% | 308.6 | 1.44 |
| 3000 | Cut | [vdc50_3000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.377 [1.305, 1.453] | 2.377 [2.305, 2.453] | 1.162 [1.142, 1.182] | 1.298 [1.260, 1.336] | 28% | 0.0 | 0.54 |
| 3000 | Zero | [p2-026](../../../results/checkpoint_followup_campaign_20261205/p2-026/summary.json) · sdpa · A4000 | 50 | 50 | 1.336 | 2.336 | 1.145 | 1.267 | 28% | 3082.0 | 9.57 |
| 13000 | Full | [vdc50_13000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 0.891 [0.838, 0.938] | 1.891 [1.838, 1.938] | 0.707 [0.697, 0.716] | 0.450 [0.438, 0.462] | 14% | 13362.2 | 39.69 |
| 13000 | Ret75 | [vdc50_13000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 0.979 [0.927, 1.028] | 1.979 [1.927, 2.028] | 0.723 [0.714, 0.732] | 0.471 [0.459, 0.484] | 14% | 10021.7 | 29.90 |
| 13000 | Ret50 | [vdc50_13000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.053 [1.001, 1.101] | 2.053 [2.001, 2.101] | 0.737 [0.728, 0.746] | 0.490 [0.477, 0.502] | 14% | 6681.1 | 20.11 |
| 13000 | Ret25 | [vdc50_13000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.153 [1.100, 1.202] | 2.153 [2.100, 2.202] | 0.756 [0.746, 0.765] | 0.514 [0.500, 0.526] | 14% | 3340.6 | 10.33 |
| 13000 | Ret10 | [vdc50_13000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.218 [1.162, 1.272] | 2.218 [2.162, 2.272] | 0.766 [0.756, 0.776] | 0.528 [0.513, 0.543] | 14% | 1336.4 | 4.45 |
| 13000 | Cut | [vdc50_13000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.241 [1.183, 1.296] | 2.241 [2.183, 2.296] | 0.770 [0.760, 0.779] | 0.535 [0.520, 0.549] | 14% | 0.0 | 0.54 |
| 13000 | Zero | [p2-027](../../../results/checkpoint_followup_campaign_20261205/p2-027/summary.json) · sdpa · 3090 | 50 | 50 | 1.140 | 2.140 | 0.748 | 0.504 | 14% | 13362.2 | 39.69 |
| 25000 | Full | [vdc50_25000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 0.752 [0.703, 0.799] | 1.752 [1.703, 1.799] | 0.653 [0.644, 0.662] | 0.297 [0.289, 0.306] | 20% | 24678.6 | 72.84 |
| 25000 | Ret75 | [vdc50_25000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 0.873 [0.824, 0.920] | 1.873 [1.824, 1.920] | 0.673 [0.664, 0.681] | 0.317 [0.308, 0.325] | 20% | 18508.9 | 54.76 |
| 25000 | Ret50 | [vdc50_25000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 0.989 [0.940, 1.032] | 1.989 [1.940, 2.032] | 0.694 [0.686, 0.702] | 0.338 [0.329, 0.346] | 20% | 12339.3 | 36.68 |
| 25000 | Ret25 | [vdc50_25000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.111 [1.069, 1.153] | 2.111 [2.069, 2.153] | 0.713 [0.706, 0.721] | 0.359 [0.351, 0.368] | 20% | 6169.6 | 18.61 |
| 25000 | Ret10 | [vdc50_25000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.215 [1.162, 1.274] | 2.215 [2.162, 2.274] | 0.727 [0.719, 0.736] | 0.375 [0.366, 0.386] | 20% | 2468.5 | 7.77 |
| 25000 | Cut | [vdc50_25000_sdpa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.245 [1.184, 1.304] | 2.245 [2.184, 2.304] | 0.731 [0.722, 0.740] | 0.380 [0.370, 0.390] | 20% | 0.0 | 0.53 |
| 25000 | Zero | [p2-028](../../../results/checkpoint_followup_campaign_20261205/p2-028/summary.json) · sdpa · 3090 | 50 | 50 | 1.083 | 2.083 | 0.704 | 0.349 | 20% | 24678.6 | 72.83 |

### Chênh lệch τ theo arm

Chênh lệch giữ CI khi có ghép từng mẫu và cùng AR ở phiên nguồn. Các phép trừ trung bình khác lượt hoặc chỉ còn summary được dùng để mô tả. Bảng bên dưới hiển thị cỡ mẫu ghép khi nguồn còn số đếm. CI cặp Cut–Full từ summary mới được lưu riêng trong CSV vì routine nguồn chỉ giữ các ca mà cả hai arm có greedy parity với AR, với N riêng theo metric.

| Budget | Contrast | N ghép | Δ τ effective | Phạm vi |
| --- | --- | --- | --- | --- |
| 400 | Cut − Full | 50 | 0.107 [0.057, 0.163] | Ghép từng ca cùng AR |
| 400 | Ret10 − Full | 50 | 0.116 [0.062, 0.175] | Ghép từng ca cùng AR |
| 400 | Ret10 − Cut | 50 | 0.009 [-0.016, 0.036] | Ghép từng ca cùng AR |
| 400 | Zero − Full | — | 0.097 | Hiệu hai trung bình |
| 400 | Zero − Cut | — | -0.010 | Hiệu hai trung bình |
| 3000 | Cut − Full | 50 | 0.158 [0.117, 0.199] | Ghép từng ca cùng AR |
| 3000 | Ret10 − Full | 50 | 0.160 [0.118, 0.202] | Ghép từng ca cùng AR |
| 3000 | Ret10 − Cut | 50 | 0.001 [-0.024, 0.027] | Ghép từng ca cùng AR |
| 3000 | Zero − Full | — | 0.117 | Hiệu hai trung bình |
| 3000 | Zero − Cut | — | -0.042 | Hiệu hai trung bình |
| 13000 | Cut − Full | 50 | 0.350 [0.295, 0.407] | Ghép từng ca cùng AR |
| 13000 | Ret10 − Full | 50 | 0.326 [0.276, 0.377] | Ghép từng ca cùng AR |
| 13000 | Ret10 − Cut | 50 | -0.024 [-0.050, 0.001] | Ghép từng ca cùng AR |
| 13000 | Zero − Full | — | 0.248 | Hiệu hai trung bình |
| 13000 | Zero − Cut | — | -0.101 | Hiệu hai trung bình |
| 25000 | Cut − Full | 50 | 0.493 [0.417, 0.573] | Ghép từng ca cùng AR |
| 25000 | Ret10 − Full | 50 | 0.462 [0.394, 0.532] | Ghép từng ca cùng AR |
| 25000 | Ret10 − Cut | 50 | -0.030 [-0.067, 0.007] | Ghép từng ca cùng AR |
| 25000 | Zero − Full | — | 0.331 | Hiệu hai trung bình |
| 25000 | Zero − Cut | — | -0.162 | Hiệu hai trung bình |

![F1 · τ effective theo budget và chênh lệch Full/Zero/Cut trên VDC50. Điểm rỗng ở panel contrast là hiệu hai trung bình](figures/F1_campaign.png)

F1 · τ effective theo budget và chênh lệch Full/Zero/Cut trên VDC50. Điểm rỗng ở panel contrast là hiệu hai trung bình. [PDF](figures/F1_campaign.pdf)

![F2 · Sáu mức retention trên VDC50. ESR và DSR ghép với AR của từng lượt. Thanh CI 95% xuất hiện ở những ô còn dữ liệu cần thiết](figures/F2_campaign.png)

F2 · Sáu mức retention trên VDC50. ESR và DSR ghép với AR của từng lượt. Thanh CI 95% xuất hiện ở những ô còn dữ liệu cần thiết. [PDF](figures/F2_campaign.pdf)

## 4. Nhóm 1A-FA · Tốc độ triển khai

Đối chiếu `vdflash_fa` với sweep `sdpa` tại 13K và 25K trên GPU ghi ở từng ô. Mỗi tỷ số dùng AR của chính lượt. Những ô ESR có cận dưới CI 95% trên 1× đạt ngưỡng tăng tốc end-to-end của template. Điểm ước lượng quanh 1× chỉ mô tả phiên đo. Bảng tổng latency dùng timer sinh đầu ra và đơn vị giây.

| Budget | Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | AR tổng (s) | Spec tổng (s) | Spec decode (s) | KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 13000 | Full | [vdc50_13000_fa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 0.907 [0.852, 0.962] | 1.907 [1.852, 1.962] | 0.996 [0.986, 1.006] | 1.000 [0.972, 1.026] | 26% | 5.801 | 5.833 | 1.949 | 39.69 |
| 13000 | Ret10 | [vdc50_13000_fa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.231 [1.176, 1.283] | 2.231 [2.176, 2.283] | 1.050 [1.042, 1.057] | 1.177 [1.149, 1.202] | 14% | 5.801 | 5.532 | 1.650 | 4.45 |
| 13000 | Cut | [vdc50_13000_fa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.247 [1.184, 1.307] | 2.247 [2.184, 2.307] | 1.051 [1.042, 1.060] | 1.186 [1.155, 1.217] | 22% | 5.801 | 5.526 | 1.643 | 0.54 |
| 25000 | Full | [vdc50_25000_fa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 0.773 [0.713, 0.831] | 1.773 [1.713, 1.831] | 0.964 [0.955, 0.972] | 0.867 [0.838, 0.895] | 20% | 10.043 | 10.429 | 2.564 | 72.84 |
| 25000 | Ret10 | [vdc50_25000_fa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.247 [1.186, 1.310] | 2.247 [2.186, 2.310] | 1.020 [1.015, 1.026] | 1.120 [1.092, 1.150] | 20% | 10.043 | 9.847 | 1.978 | 7.77 |
| 25000 | Cut | [vdc50_25000_fa](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.262 [1.206, 1.324] | 2.262 [2.206, 2.324] | 1.024 [1.019, 1.029] | 1.138 [1.111, 1.167] | 18% | 10.043 | 9.810 | 1.945 | 0.54 |

Cận dưới ESR vượt 1× ở 4/6 ô có CI (13000 Ret10, 13000 Cut, 25000 Ret10, 25000 Cut). Bảng dưới giữ phân rã latency đo được và số mẫu có ESR < 1× khi có dữ liệu từng ca. Peak allocated là số đo toàn phiên, bao gồm các checkpoint cùng nạp nếu có.

| Backend | Budget | Arm | Prefill (s) | Select (s) | Draft (s) | Verify (s) | Peak phiên GiB | N ESR < 1× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sdpa | 13000 | Full | 3.749 | 0.000 | 0.213 | 4.055 | 11.36 | 50 |
| sdpa | 13000 | Ret10 | 3.751 | 0.002 | 0.147 | 3.490 | 11.36 | 50 |
| sdpa | 13000 | Cut | 3.759 | 0.000 | 0.142 | 3.453 | 11.36 | 50 |
| sdpa | 25000 | Full | 7.673 | 0.000 | 0.271 | 7.142 | 13.99 | 50 |
| sdpa | 25000 | Ret10 | 7.670 | 0.004 | 0.153 | 5.720 | 13.99 | 50 |
| sdpa | 25000 | Cut | 7.675 | 0.000 | 0.144 | 5.663 | 13.99 | 50 |
| vdflash_fa | 13000 | Full | 3.883 | 0.000 | 0.214 | 1.716 | 11.36 | 27 |
| vdflash_fa | 13000 | Ret10 | 3.877 | 0.004 | 0.149 | 1.485 | 11.36 | 1 |
| vdflash_fa | 13000 | Cut | 3.883 | 0.000 | 0.145 | 1.481 | 11.36 | 4 |
| vdflash_fa | 25000 | Full | 7.865 | 0.000 | 0.274 | 2.269 | 13.99 | 46 |
| vdflash_fa | 25000 | Ret10 | 7.864 | 0.004 | 0.152 | 1.810 | 13.99 | 6 |
| vdflash_fa | 25000 | Cut | 7.864 | 0.000 | 0.143 | 1.786 | 13.99 | 5 |

![F4 · ESR, DSR, timer, bộ đệm draft KV và peak allocated. Panel latency sử dụng các scope timer riêng](figures/F4_campaign.png)

F4 · ESR, DSR, timer, bộ đệm draft KV và peak allocated. Panel latency sử dụng các scope timer riêng. [PDF](figures/F4_campaign.pdf)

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

## 7. Nhóm 3 · Chất lượng và held-out

Full, Ret10 và Cut chạy `sdpa` trên RTX A4000 với 12 frame trong config. Giới hạn sinh lần lượt là 128 token cho VideoChair/VidHalluc và 64 cho MVBench. Parity là tỷ lệ trùng toàn bộ chuỗi token với AR cùng lượt. Các trường độ dài đầu ra và điểm tác vụ của lượt bổ sung đã thiếu sau nén. Các điểm tác vụ bên dưới chỉ lấy từ scorer đúng phiên timing, dùng bootstrap theo cụm video.

### VideoChair

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [videochair](../../../results/sparrow_smatched_3b_eval_20261204/videochair/samples.jsonl) · sdpa · A4000 | 100 | 100 | 1.276 [1.220, 1.335] | 2.276 [2.220, 2.335] | 1.281 [1.253, 1.309] | 1.425 [1.381, 1.471] | 22% | 116.3 / 117.4 | 1596.0 [1596, 1596] |
| Ret10 | [videochair](../../../results/sparrow_smatched_3b_eval_20261204/videochair/samples.jsonl) · sdpa · A4000 | 100 | 100 | 1.477 [1.410, 1.549] | 2.477 [2.410, 2.549] | 1.356 [1.324, 1.387] | 1.552 [1.498, 1.610] | 22% | 116.3 / 117.4 | 1596.0 [1596, 1596] |
| Cut | [videochair](../../../results/sparrow_smatched_3b_eval_20261204/videochair/samples.jsonl) · sdpa · A4000 | 100 | 100 | 1.459 [1.392, 1.529] | 2.459 [2.392, 2.529] | 1.353 [1.320, 1.385] | 1.539 [1.488, 1.595] | 22% | 116.3 / 117.4 | 1596.0 [1596, 1596] |

| Metric | Arm | N điểm | AR % | Spec % | Δ điểm phần trăm [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| rouge_l_max | Full | 100 | 14.47 | 14.24 | -0.23 [-0.65, 0.13] |
| rouge_l_max | Ret10 | 100 | 14.47 | 14.24 | -0.23 [-0.65, 0.13] |
| rouge_l_max | Cut | 100 | 14.47 | 14.24 | -0.23 [-0.65, 0.13] |
| gt_object_recall | Full | 100 | 16.02 | 16.17 | 0.15 [-0.34, 0.69] |
| gt_object_recall | Ret10 | 100 | 16.02 | 16.17 | 0.15 [-0.34, 0.69] |
| gt_object_recall | Cut | 100 | 16.02 | 16.17 | 0.15 [-0.34, 0.69] |

### VidHalluc

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [vidhalluc](../../../results/sparrow_smatched_3b_eval_20261204/vidhalluc/samples.jsonl) · sdpa · 3090 | 100 | 97 | 0.867 [0.758, 0.974] | 1.867 [1.758, 1.974] | 0.996 [0.985, 1.007] | 1.014 [0.959, 1.073] | 94% | 14.5 / 14.2 | 1533.7 [1404, 1620] |
| Ret10 | [vidhalluc](../../../results/sparrow_smatched_3b_eval_20261204/vidhalluc/samples.jsonl) · sdpa · 3090 | 100 | 96 | 1.095 [0.997, 1.197] | 2.095 [1.997, 2.197] | 1.021 [1.009, 1.035] | 1.169 [1.097, 1.247] | 94% | 14.5 / 14.2 | 1533.7 [1404, 1620] |
| Cut | [vidhalluc](../../../results/sparrow_smatched_3b_eval_20261204/vidhalluc/samples.jsonl) · sdpa · 3090 | 100 | 96 | 1.114 [1.009, 1.225] | 2.114 [2.009, 2.225] | 1.019 [1.007, 1.033] | 1.164 [1.093, 1.241] | 94% | 14.5 / 14.2 | 1533.7 [1404, 1620] |

| Metric | Arm | N điểm | AR % | Spec % | Δ điểm phần trăm [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| accuracy | Full | 100 | 80.00 | 80.00 | 0.00 [0.00, 0.00] |
| accuracy | Ret10 | 100 | 80.00 | 80.00 | 0.00 [0.00, 0.00] |
| accuracy | Cut | 100 | 80.00 | 80.00 | 0.00 [0.00, 0.00] |

### MVBench

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [mvbench](../../../results/sparrow_smatched_3b_eval_20261204/mvbench/samples.jsonl) · sdpa · A4000 | 500 | 218 | 0.712 [0.640, 0.795] | 1.712 [1.640, 1.795] | 0.996 [0.990, 1.002] | 0.842 [0.807, 0.880] | 100% | 4.1 / 4.1 | 1630.9 [1584, 1716] |
| Ret10 | [mvbench](../../../results/sparrow_smatched_3b_eval_20261204/mvbench/samples.jsonl) · sdpa · A4000 | 500 | 218 | 0.726 [0.654, 0.799] | 1.726 [1.654, 1.799] | 1.008 [1.002, 1.013] | 0.929 [0.889, 0.973] | 100% | 4.1 / 4.1 | 1630.9 [1584, 1716] |
| Cut | [mvbench](../../../results/sparrow_smatched_3b_eval_20261204/mvbench/samples.jsonl) · sdpa · A4000 | 500 | 218 | 0.815 [0.737, 0.889] | 1.815 [1.737, 1.889] | 1.009 [1.003, 1.014] | 0.939 [0.899, 0.984] | 100% | 4.1 / 4.1 | 1630.9 [1584, 1716] |

| Metric | Arm | N điểm | AR % | Spec % | Δ điểm phần trăm [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| accuracy | Full | 500 | 64.20 | 64.20 | 0.00 [0.00, 0.00] |
| accuracy | Ret10 | 500 | 64.20 | 64.20 | 0.00 [0.00, 0.00] |
| accuracy | Cut | 500 | 64.20 | 64.20 | 0.00 [0.00, 0.00] |

Các arm MVBench ở cả năm checkpoint đạt 100% parity trong phiên timing. Với scorer xác định dùng cùng chuỗi đầu ra, parity này kéo theo cùng điểm với AR cho các ca đó. Ô điểm để trống khi thiếu kết quả scorer số tuyệt đối. VideoChair và VidHalluc cần dữ liệu dự đoán và scorer cho những arm có lệch token. [Bảng điểm, nguồn và ô chưa khôi phục](tables/campaign_timing_quality.csv).

![F6 · Điểm tác vụ so với AR nếu có scorer, cùng parity và ESR của cả ba arm](figures/F6_campaign.png)

F6 · Điểm tác vụ so với AR nếu có scorer, cùng parity và ESR của cả ba arm. [PDF](figures/F6_campaign.pdf)

## 8. Insight bổ sung · Slot và draft iteration

### S1 · First rejection theo slot

Trace sinh tự do SDPA ngày 04/12 có 50 video mỗi arm ở bốn budget cho Full, Ret75, Ret50, Ret25, Ret10 và Cut. Còn thiếu Zero. Replay Full/Cut có 50 video mỗi budget trên lịch anchor AR cố định từ replay lịch sử ở 400, 3,000, 13,000, 25,000. Hai quỹ đạo được trình bày riêng.

Ở slot k, survival là số block nhận ít nhất k proposal chia cho số block đủ slot k. Hazard là số từ chối lần đầu ở k chia cho số block đủ slot k và đã nhận k−1 proposal. Trace SDPA dùng cờ hợp lệ để loại vòng bị giới hạn độ dài hoặc EOS. Replay chỉ tính các vị trí có token đích ghi nhận, kể cả block cuối bị cắt.

| Budget | Quỹ đạo | Arm | Video tới slot | Block tới slot | First reject | Hazard |
|---:|---|---|---:|---:|---:|---:|
| 400 | Replay lịch sử | Cut | 50 | 2470 | 759 | 30.7% |
| 400 | Replay lịch sử | Full | 50 | 2470 | 797 | 32.3% |
| 400 | Sinh tự do | Cut | 50 | 2190 | 690 | 31.5% |
| 400 | Sinh tự do | Full | 50 | 2260 | 762 | 33.7% |
| 3,000 | Replay lịch sử | Cut | 50 | 2926 | 992 | 33.9% |
| 3,000 | Replay lịch sử | Full | 50 | 2926 | 1083 | 37.0% |
| 3,000 | Sinh tự do | Cut | 50 | 2425 | 795 | 32.8% |
| 3,000 | Sinh tự do | Full | 50 | 2593 | 947 | 36.5% |
| 13,000 | Replay lịch sử | Cut | 50 | 3387 | 1187 | 35.0% |
| 13,000 | Replay lịch sử | Full | 50 | 3387 | 1478 | 43.6% |
| 13,000 | Sinh tự do | Cut | 50 | 2564 | 895 | 34.9% |
| 13,000 | Sinh tự do | Full | 50 | 3032 | 1314 | 43.3% |
| 25,000 | Replay lịch sử | Cut | 50 | 3598 | 1210 | 33.6% |
| 25,000 | Replay lịch sử | Full | 50 | 3598 | 1709 | 47.5% |
| 25,000 | Sinh tự do | Cut | 50 | 2545 | 898 | 35.3% |
| 25,000 | Sinh tự do | Full | 50 | 3247 | 1596 | 49.2% |

![S1 · First rejection theo slot](figures/S1_campaign_slots.png)

[PDF](figures/S1_campaign_slots.pdf) · [Bảng mọi slot](tables/campaign_slots.csv). Bảng có số block đủ slot, số block trong risk set, số first rejection, survival và Hit@1 của replay. Giá trị hazard để trống khi risk set bằng 0.

Ví dụ sinh tự do 13K và 25K chọn theo thứ hạng Δτ effective Cut − Full trên các video ghép được. Dùng thứ tự ID để xử lý đồng hạng. Vị trí phân kỳ so với AR được giữ theo chỉ số trong trace.

| Budget | Hạng Δτ | Video | Δτ | Token Full / Cut | Phân kỳ Full / Cut |
|---:|---|---|---:|---:|---|
| 13,000 | Giảm nhiều nhất | [v_OlykXdYeQOI](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) | +0.000 | 128 / 128 | 11 / 11 |
| 13,000 | Hạng giữa | [v_aYxni8ohTfU](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) | +0.308 | 128 / 128 | 3 / 3 |
| 13,000 | Tăng nhiều nhất | [v_7bwruwic1CI](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) | +0.831 | 128 / 128 | 40 / 40 |
| 25,000 | Giảm nhiều nhất | [v_aLb79wtvxoQ](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) | +0.033 | 128 / 128 | 2 / 2 |
| 25,000 | Hạng giữa | [v_7EeO9V2B574](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) | +0.392 | 128 / 128 | 31 / 31 |
| 25,000 | Tăng nhiều nhất | [v_Y9d4iPDeigI](../../../results/sparrow_smatched_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) | +1.187 | 107 / 107 | Khớp / Khớp |

### S2 · Tiến trình sinh và attention theo tầng

Sweep SDPA lưu τ proposal và τ effective theo vòng tuyệt đối và theo ba phần đầu/giữa/cuối của output trên các arm đã xác định ở S1. τ effective đếm token commit trong các vòng hợp lệ, gồm một token của target. Bảng kèm số vòng và số video, số token, phân phối độ dài prefix và tỷ lệ chấp nhận hết block. Ở 25K, Full có τ effective 1.715, 1.743 và 1.759 lần lượt ở đầu, giữa và cuối output.

Capture bổ sung Ret75/Ret50/Ret25 giữ attention mass/density theo tầng, vòng và vị trí bắt đầu block. Các dải 0–31, 32–63, 64–95 và 96–127 là vị trí token tuyệt đối. Mỗi forward có trọng số bằng nhau khi gộp trong dải. Bảng kèm số forward, số key/query trung bình và đủ các vùng attention. Có thêm ba phần đầu/giữa/cuối theo vị trí bắt đầu block chia cho độ dài output sinh tự do của từng ca trong capture lịch sử Full/Zero/Cut của Sparrow. Bảng cung cấp số video và forward đóng góp. Ở 25K, trong capture Ret50, mass visual của tầng 3 là 47.7% ở dải đầu và 38.0% ở dải cuối.

![S2 · Draft iteration và attention](figures/S2_campaign_iterations.png)

[PDF](figures/S2_campaign_iterations.pdf) · [Bảng vòng và attention](tables/campaign_iterations.csv).

Lượt timing bổ sung chỉ còn summary cấp nhóm sau khi nén. Các tệp capture bổ sung lưu số forward theo tọa độ nhưng thiếu ID ca theo forward, token commit và cờ EOS/censor. Vì vậy các ô S1/S2 sinh tự do ngoài phạm vi trên, latency từng vòng và speedup theo đoạn chưa có số đo. Các ví dụ từ trace sạch dùng chỉ số phân kỳ và chiều dài sinh. Chưa có đề xuất token ID theo slot kèm nhãn visual và nguồn nhãn để phân tích lỗi theo từ hoặc ghép strata.

### S3 · Text-state

S3 không được kích hoạt trong phạm vi cơ sở. Nguồn lịch sử và phạm vi cũ nằm trong [bản ngày 05/12](bao_cao_20261205.md#8-insight-bổ-sung--slot-draft-iteration-và-text-state).

## 9. Diễn giải tổng hợp

**Đổi giá trị visual và acceptance.** Replay 25K, N=50. JSD 0.3603 bit. ΔHit@1 Cut − Full +5.91 [+5.18, +6.68] điểm %. Xem mục 6. Cut làm tăng Hit@1 trong replay 25K trên cohort này. JSD đo sự dịch chuyển phân phối. Hit@1 đo ích lợi dự đoán token trên quỹ đạo replay.

**Độ dài context và vị trí lỗi.** Full có τ effective ở 13K/25K bằng 0.794×/0.735× so với 400. Trace sinh tự do đủ 24/24 ô. Xem mục 8. Dùng hazard của sinh tự do và hazard replay như hai phép đo riêng.

**Hiệu năng triển khai.** Ở 13K Cut trên NVIDIA GeForce RTX 3090 (vdflash_fa), τ proposal 1.247 [1.184, 1.307], τ effective 2.247 [2.184, 2.307], ESR 1.051× [1.042, 1.060], DSR 1.186× [1.155, 1.217]. 4/6 ô có CI đạt cận dưới ESR >1×. Hiện có CI ở 6/6 ô. ESR điểm cao nhất 1.051× [1.042, 1.060] tại 13K Cut. Xem mục 4. Decode chiếm 29.7% thời gian sinh speculative trung bình trong ô này. Xem breakdown ở mục 4 trước khi quy phần chênh lệch cho một thành phần cụ thể.

**Policy và chất lượng.** Parity theo ô held-out 22.0%–100.0%. Có 12/12 ô điểm chất lượng. Xem mục 7. Chỉ chọn policy cho phạm vi đã đo. Các ô thiếu quality hoặc CI giữ trạng thái chưa phân định.

## 10. Giới hạn và kết luận

**Nghiệm thu thực thi.** Đủ 5,200 ca hoặc cặp (4,400 tái dùng, 800 chạy bù), không còn ca thiếu trong manifest. Kết quả áp dụng cho checkpoint, cohort và runtime đã ghi ở từng bảng.

**Nghiệm thu bằng chứng.** Dữ liệu dọn theo summary trước khi dựng báo cáo đã làm mất một số giá trị từng video để tính CI, điểm held-out, trace và hash. Báo cáo giữ INCOMPLETE theo điều kiện §8. Trong 1,600 liên kết theo khóa video/budget/arm có 0 liên kết xác minh đủ input, mask và quỹ đạo ở mức ca. Các bảng timing sạch cung cấp bối cảnh; số đo capture/replay giữ phạm vi riêng.

[Danh sách ô và trường cần khôi phục](tables/campaign_evidence_gaps.csv) · [Audit coverage và checksum nguồn](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Sparrow_Smatched/coverage_audit.json) · [Timing links theo ca](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Sparrow_Smatched/timing_links.jsonl)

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

[Manifest ca đã audit](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Sparrow_Smatched/expected_cases.jsonl) · [Coverage theo ô](tables/campaign_coverage.csv) · [Coverage toàn chiến dịch](../../../results/checkpoint_followup_campaign_20261205/coverage_report.md) · [Log DSpark](../../../results/checkpoint_followup_campaign_20261205/phase-4.log)

### Dựng lại từ repo root

```bash
.venv/bin/python -m scripts.report_checkpoint_coverage
.venv/bin/python -m scripts.report_checkpoint_timing
.venv/bin/python -m scripts.report_checkpoint_mechanisms
.venv/bin/python -m scripts.report_checkpoint_iterations
.venv/bin/python -m scripts.finalize_checkpoint_reports
```
