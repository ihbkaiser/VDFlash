# Báo cáo chẩn đoán DFlash Visual-10% Self-Distill

**Thực nghiệm đã audit đủ. Báo cáo INCOMPLETE theo §8 của template.** Cập nhật ngày 07/12/2026. Các bảng và hình dùng toàn bộ bằng chứng còn lưu. Ô thiếu CI hoặc bằng chứng ghi N/D và có lý do ở mục 10.

## 1. Checkpoint và scorecard

**Phiên bản** visual10-1593-b200-batch4-accumfix-latest · 148 bước post-training. **Cấu hình** DFlash depth 3 · layers [1, 9, 17, 25, 33] · block 16 · loss dual. **Target** Qwen2.5-VL-3B-Instruct. [Báo cáo gốc](../../DFlash_Visual10_SelfDistillation_20261103/bao_cao_danh_gia_visual10_selfdistillation.md) · [Danh mục checkpoint](../../../HF_checkpoint.md)

| Nhóm | Mục tiêu | Tái dùng | Chạy bù | Đã audit |
|---|---:|---:|---:|---:|
| 1A · Sweep VDC50 | 1200 | 200 | 1000 | 1200 |
| 1B · Zero timing | 200 | 0 | 200 | 200 |
| 1A-FA · Triển khai | 300 | 100 | 200 | 300 |
| 1B · Attention | 1200 | 0 | 1200 | 1200 |
| 2 · Replay Full/Cut (cặp) | 200 | 0 | 200 | 200 |
| 3 · Held-out | 2100 | 700 | 1400 | 2100 |

| Tiêu chí | Trạng thái | Bằng chứng |
|---|---|---|
| C1 · Chịu Cut | CHƯA ĐỦ CI | Chưa có CI ghép cặp toàn cohort. CI trên tập parity được lưu riêng ở mục 3. |
| C2 · Sử dụng visual | OBSERVED | Replay 25K, N=50. JSD 0.1816 bit. ΔHit@1 Cut − Full +1.16 [+0.63, +1.73] điểm %. Xem mục 6. |
| C3 · Context dài và vị trí | OBSERVED | Full có τ effective ở 13K/25K bằng 0.878×/0.859× so với 400. Trace sinh tự do đủ 4/24 ô. Xem mục 8. |
| C4 · Tăng tốc thực tế | OBSERVED | 2/2 ô có CI đạt cận dưới ESR >1×. Hiện có CI ở 2/6 ô. ESR điểm cao nhất 1.053× [1.044, 1.062] tại 13K Ret10. Xem mục 4. |
| C5 · Chất lượng và output contract | PARTIAL | Parity theo ô held-out 22.0%–100.0%. Có 4/12 ô điểm chất lượng. Xem mục 7. |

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

SHA-256 trọng số kiểm lại lúc tổng hợp là `90426b9e583a340296b6c20199e54dfb0386499de6060b975318c548dfb04a5b`. SHA-256 draft config là `45f0ab85bd947d681cc617eff8cf9c28eeebf6f60050419de65f9f0d8c770c78`. Xem [run config và provenance chung](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Visual10_Self_Distill/run_config.json) để phân biệt các phiên, GPU và backend.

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

## 8. Insight bổ sung · Slot và draft iteration

### S1 · First rejection theo slot

Trace sinh tự do SDPA ngày 04/12 có 50 video mỗi arm ở bốn budget cho Ret10. Còn thiếu Full, Ret75, Ret50, Ret25, Cut và Zero. Replay Full/Cut có 50 video mỗi budget trên lịch anchor AR cố định từ job bổ sung p2-030, p2-031, p2-033, p2-034. Hai quỹ đạo được trình bày riêng.

Ở slot k, survival là số block nhận ít nhất k proposal chia cho số block đủ slot k. Hazard là số từ chối lần đầu ở k chia cho số block đủ slot k và đã nhận k−1 proposal. Trace SDPA dùng cờ hợp lệ để loại vòng bị giới hạn độ dài hoặc EOS. Replay chỉ tính các vị trí có token đích ghi nhận, kể cả block cuối bị cắt.

| Budget | Quỹ đạo | Arm | Video tới slot | Block tới slot | First reject | Hazard |
|---:|---|---|---:|---:|---:|---:|
| 400 | Replay bổ sung | Cut | 50 | 2352 | 753 | 32.0% |
| 400 | Replay bổ sung | Full | 50 | 2352 | 715 | 30.4% |
| 400 | Sinh tự do | Ret10 | 50 | 2151 | 696 | 32.4% |
| 3,000 | Replay bổ sung | Cut | 50 | 2707 | 937 | 34.6% |
| 3,000 | Replay bổ sung | Full | 50 | 2707 | 928 | 34.3% |
| 3,000 | Sinh tự do | Ret10 | 50 | 2371 | 760 | 32.1% |
| 13,000 | Replay bổ sung | Cut | 50 | 2895 | 1033 | 35.7% |
| 13,000 | Replay bổ sung | Full | 50 | 2895 | 1011 | 34.9% |
| 13,000 | Sinh tự do | Ret10 | 50 | 2479 | 809 | 32.6% |
| 25,000 | Replay bổ sung | Cut | 50 | 2912 | 981 | 33.7% |
| 25,000 | Replay bổ sung | Full | 50 | 2912 | 985 | 33.8% |
| 25,000 | Sinh tự do | Ret10 | 50 | 2438 | 783 | 32.1% |

![S1 · First rejection theo slot](figures/S1_campaign_slots.png)

[PDF](figures/S1_campaign_slots.pdf) · [Bảng mọi slot](tables/campaign_slots.csv). Bảng có số block đủ slot, số block trong risk set, số first rejection, survival và Hit@1 của replay. Giá trị hazard để trống khi risk set bằng 0.

### S2 · Tiến trình sinh và attention theo tầng

Sweep SDPA lưu τ proposal và τ effective theo vòng tuyệt đối và theo ba phần đầu/giữa/cuối của output trên các arm đã xác định ở S1. τ effective đếm token commit trong các vòng hợp lệ, gồm một token của target. Bảng kèm số vòng và số video, số token, phân phối độ dài prefix và tỷ lệ chấp nhận hết block. Ở 25K, Ret10 có τ effective 2.416, 2.268 và 2.271 lần lượt ở đầu, giữa và cuối output.

Capture bổ sung Full/Zero/Cut/Ret75/Ret50/Ret25 giữ attention mass/density theo tầng, vòng và vị trí bắt đầu block. Các dải 0–31, 32–63, 64–95 và 96–127 là vị trí token tuyệt đối. Mỗi forward có trọng số bằng nhau khi gộp trong dải. Bảng kèm số forward, số key/query trung bình và đủ các vùng attention. Chưa xác định được ba phần chuẩn hóa của capture bổ sung vì thiếu độ dài output theo ca. Ở 25K, trong capture Full, mass visual của tầng 3 là 68.5% ở dải đầu và 51.0% ở dải cuối.

![S2 · Draft iteration và attention](figures/S2_campaign_iterations.png)

[PDF](figures/S2_campaign_iterations.pdf) · [Bảng vòng và attention](tables/campaign_iterations.csv).

Lượt timing bổ sung chỉ còn summary cấp nhóm sau khi nén. Các tệp capture bổ sung lưu số forward theo tọa độ nhưng thiếu ID ca theo forward, token commit và cờ EOS/censor. Vì vậy các ô S1/S2 sinh tự do ngoài phạm vi trên, latency từng vòng và speedup theo đoạn chưa có số đo. Các ví dụ từ trace sạch dùng chỉ số phân kỳ và chiều dài sinh. Chưa có đề xuất token ID theo slot kèm nhãn visual và nguồn nhãn để phân tích lỗi theo từ hoặc ghép strata.

### S3 · Text-state

S3 không được kích hoạt trong phạm vi cơ sở. Nguồn lịch sử và phạm vi cũ nằm trong [bản ngày 05/12](bao_cao_20261205.md#8-insight-bổ-sung--slot-draft-iteration-và-text-state).

## 9. Diễn giải tổng hợp

**Đổi giá trị visual và acceptance.** Replay 25K, N=50. JSD 0.1816 bit. ΔHit@1 Cut − Full +1.16 [+0.63, +1.73] điểm %. Xem mục 6. Cut làm tăng Hit@1 trong replay 25K trên cohort này. JSD đo sự dịch chuyển phân phối. Hit@1 đo ích lợi dự đoán token trên quỹ đạo replay.

**Độ dài context và vị trí lỗi.** Full có τ effective ở 13K/25K bằng 0.878×/0.859× so với 400. Trace sinh tự do đủ 4/24 ô. Xem mục 8. Dùng hazard của sinh tự do và hazard replay như hai phép đo riêng.

**Hiệu năng triển khai.** Ở 13K Ret10 trên NVIDIA GeForce RTX 3090 (vdflash_fa), τ proposal 1.312 [1.242, 1.382], τ effective 2.312 [2.242, 2.382], ESR 1.053× [1.044, 1.062], DSR 1.204× [1.167, 1.239]. 2/2 ô có CI đạt cận dưới ESR >1×. Hiện có CI ở 2/6 ô. ESR điểm cao nhất 1.053× [1.044, 1.062] tại 13K Ret10. Xem mục 4. Decode chiếm 29.5% thời gian sinh speculative trung bình trong ô này. Xem breakdown ở mục 4 trước khi quy phần chênh lệch cho một thành phần cụ thể.

**Policy và chất lượng.** Parity theo ô held-out 22.0%–100.0%. Có 4/12 ô điểm chất lượng. Xem mục 7. Chỉ chọn policy cho phạm vi đã đo. Các ô thiếu quality hoặc CI giữ trạng thái chưa phân định.

## 10. Giới hạn và kết luận

**Nghiệm thu thực thi.** Đủ 5,200 ca hoặc cặp (1,000 tái dùng, 4,200 chạy bù), không còn ca thiếu trong manifest. Kết quả áp dụng cho checkpoint, cohort và runtime đã ghi ở từng bảng.

**Nghiệm thu bằng chứng.** Dữ liệu dọn theo summary trước khi dựng báo cáo đã làm mất một số giá trị từng video để tính CI, điểm held-out, trace và hash. Báo cáo giữ INCOMPLETE theo điều kiện §8. Trong 1,600 liên kết theo khóa video/budget/arm có 0 liên kết xác minh đủ input, mask và quỹ đạo ở mức ca. Các bảng timing sạch cung cấp bối cảnh; số đo capture/replay giữ phạm vi riêng.

[Danh sách ô và trường cần khôi phục](tables/campaign_evidence_gaps.csv) · [Audit coverage và checksum nguồn](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Visual10_Self_Distill/coverage_audit.json) · [Timing links theo ca](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Visual10_Self_Distill/timing_links.jsonl)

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

[Manifest ca đã audit](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Visual10_Self_Distill/expected_cases.jsonl) · [Coverage theo ô](tables/campaign_coverage.csv) · [Coverage toàn chiến dịch](../../../results/checkpoint_followup_campaign_20261205/coverage_report.md) · [Log DSpark](../../../results/checkpoint_followup_campaign_20261205/phase-4.log)

### Dựng lại từ repo root

```bash
.venv/bin/python -m scripts.report_checkpoint_coverage
.venv/bin/python -m scripts.report_checkpoint_timing
.venv/bin/python -m scripts.report_checkpoint_mechanisms
.venv/bin/python -m scripts.report_checkpoint_iterations
.venv/bin/python -m scripts.finalize_checkpoint_reports
```
