# Báo cáo chẩn đoán DFlash Sparrow-E2

**Thực nghiệm đã audit đủ. Báo cáo INCOMPLETE theo §8 của template.** Cập nhật ngày 07/12/2026. Các bảng và hình dùng toàn bộ bằng chứng còn lưu. Ô thiếu CI hoặc bằng chứng ghi N/D và có lý do ở mục 10.

## 1. Checkpoint và scorecard

**Phiên bản** Phase 2, step 6372. **Cấu hình** DFlash depth 3 · text layers [26, 28, 30, 32, 34] · visual layers [13, 15, 17, 19, 21] · block 16. **Target** Qwen2.5-VL-3B-Instruct. [Báo cáo gốc](../../Baocao_Sparrow_E2_3B_20261204/bao_cao_sparrow_e2_3b_20261204.md) · [Danh mục checkpoint](../../../HF_checkpoint.md)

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
| C2 · Sử dụng visual | OBSERVED | Replay 25K, N=50. JSD 0.1169 bit. ΔHit@1 Cut − Full +1.73 [+1.42, +2.04] điểm %. Xem mục 6. |
| C3 · Context dài và vị trí | OBSERVED | Full có τ effective ở 13K/25K bằng 0.873×/0.838× so với 400. Trace sinh tự do đủ 24/24 ô. Xem mục 8. |
| C4 · Tăng tốc thực tế | OBSERVED | 5/6 ô có CI đạt cận dưới ESR >1×. Hiện có CI ở 6/6 ô. ESR điểm cao nhất 1.048× [1.040, 1.056] tại 13K Cut. Xem mục 4. |
| C5 · Chất lượng và output contract | OBSERVED | Parity theo ô held-out 22.0%–100.0%. Có 12/12 ô điểm chất lượng. Xem mục 7. |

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
| NVIDIA GeForce RTX 3090 | sdpa | 2.5.1+cu121 | 12.1 | 128 | p2-027, p2-028 |
| NVIDIA RTX A4000 | sdpa | 2.5.1+cu121 | 12.1 | 128 | p2-025, p2-026 |

SHA-256 trọng số kiểm lại lúc tổng hợp là `ecc58939ec9fa9488ee17e32d3f062f5c1e0ee999ad86c09a431d7a53675f3d3`. SHA-256 draft config là `e1dc6d337a4f71528811663b329927eb7571cefa2762c0d2852f7fa3f9d16054`. Xem [run config và provenance chung](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Sparrow_E2/run_config.json) để phân biệt các phiên, GPU và backend.

## 3. Nhóm 1A · Visual retention

Target nhận toàn bộ video ở mọi arm. Full và Zero giữ các vị trí visual, Zero đặt feature visual ở drafter về 0, còn Cut bỏ các vị trí đó. Ret10/25/50/75 dùng selector `temporal_spatial`. N nhận diện số ca đã audit, N τ đếm ca có vòng xác minh hợp lệ. ESR và DSR tính tỷ số AR/spec theo từng ca cùng lượt trước khi lấy trung bình. Các ô có ngoặc vuông mang CI bootstrap 95% từ hồ sơ từng mẫu lịch sử. Hình và bảng dùng trung bình theo mẫu cho cả hai τ. Với summary nén, τ proposal = τ effective − 1 do mỗi vòng hợp lệ có một target bonus token. Các tổng hợp nén giữ số trung bình toàn độ chính xác và thiếu CI từng arm. N τ và số visual token được đối chiếu từ toàn bộ ID và parity trong log. Số token giữ của lượt nén được tính từ số token ở log và quy tắc làm tròn lên của selector.

[Bảng nguồn, GPU, N theo metric và SHA-256](tables/campaign_timing_summary.csv) · [Các contrast và phạm vi ghép](tables/campaign_timing_contrasts.csv).

| Budget | Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Visual giữ, TB | KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Full | [vdc50_400_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.495 [1.401, 1.593] | 2.495 [2.401, 2.593] | 1.645 [1.595, 1.698] | 1.756 [1.689, 1.829] | 22% | 398.7 | 1.68 |
| 400 | Ret75 | [vdc50_400_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.501 [1.407, 1.599] | 2.501 [2.407, 2.599] | 1.647 [1.601, 1.695] | 1.777 [1.705, 1.856] | 22% | 299.1 | 1.39 |
| 400 | Ret50 | [vdc50_400_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.495 [1.399, 1.594] | 2.495 [2.399, 2.594] | 1.649 [1.597, 1.705] | 1.770 [1.696, 1.853] | 22% | 199.4 | 1.10 |
| 400 | Ret25 | [vdc50_400_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.495 [1.400, 1.595] | 2.495 [2.400, 2.595] | 1.653 [1.600, 1.708] | 1.772 [1.699, 1.852] | 22% | 99.8 | 0.80 |
| 400 | Ret10 | [vdc50_400_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.498 [1.402, 1.599] | 2.498 [2.402, 2.599] | 1.637 [1.585, 1.689] | 1.759 [1.692, 1.834] | 22% | 40.2 | 0.63 |
| 400 | Cut | [vdc50_400_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.491 [1.400, 1.588] | 2.491 [2.400, 2.588] | 1.647 [1.597, 1.700] | 1.770 [1.700, 1.848] | 22% | 0.0 | 0.51 |
| 400 | Zero | [p2-025](../../../results/checkpoint_followup_campaign_20261205/p2-025/summary.json) · sdpa · A4000 | 50 | 50 | 1.473 | 2.473 | 1.645 | 1.769 | 22% | 398.7 | 1.68 |
| 3000 | Full | [vdc50_3000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.392 [1.316, 1.465] | 2.392 [2.316, 2.465] | 1.117 [1.098, 1.135] | 1.221 [1.185, 1.255] | 28% | 3082.0 | 9.57 |
| 3000 | Ret75 | [vdc50_3000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.398 [1.323, 1.471] | 2.398 [2.323, 2.471] | 1.119 [1.099, 1.137] | 1.227 [1.192, 1.263] | 28% | 2311.5 | 7.31 |
| 3000 | Ret50 | [vdc50_3000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.400 [1.328, 1.474] | 2.400 [2.328, 2.474] | 1.122 [1.102, 1.140] | 1.234 [1.198, 1.270] | 28% | 1541.0 | 5.05 |
| 3000 | Ret25 | [vdc50_3000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.400 [1.326, 1.472] | 2.400 [2.326, 2.472] | 1.122 [1.104, 1.141] | 1.233 [1.197, 1.268] | 28% | 770.5 | 2.79 |
| 3000 | Ret10 | [vdc50_3000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.409 [1.334, 1.485] | 2.409 [2.334, 2.485] | 1.126 [1.106, 1.146] | 1.238 [1.201, 1.275] | 28% | 308.6 | 1.44 |
| 3000 | Cut | [vdc50_3000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) · sdpa · A4000 | 50 | 50 | 1.417 [1.342, 1.494] | 2.417 [2.342, 2.494] | 1.125 [1.106, 1.145] | 1.243 [1.205, 1.282] | 28% | 0.0 | 0.54 |
| 3000 | Zero | [p2-026](../../../results/checkpoint_followup_campaign_20261205/p2-026/summary.json) · sdpa · A4000 | 50 | 50 | 1.392 | 2.392 | 1.155 | 1.292 | 28% | 3082.0 | 9.57 |
| 13000 | Full | [vdc50_13000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.178 [1.117, 1.236] | 2.178 [2.117, 2.236] | 0.746 [0.736, 0.755] | 0.504 [0.490, 0.517] | 14% | 13362.2 | 39.69 |
| 13000 | Ret75 | [vdc50_13000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.209 [1.146, 1.271] | 2.209 [2.146, 2.271] | 0.752 [0.741, 0.762] | 0.513 [0.498, 0.527] | 14% | 10021.7 | 29.90 |
| 13000 | Ret50 | [vdc50_13000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.248 [1.181, 1.309] | 2.248 [2.181, 2.309] | 0.758 [0.748, 0.768] | 0.522 [0.507, 0.535] | 14% | 6681.1 | 20.11 |
| 13000 | Ret25 | [vdc50_13000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.264 [1.204, 1.317] | 2.264 [2.204, 2.317] | 0.763 [0.753, 0.771] | 0.528 [0.514, 0.540] | 14% | 3340.6 | 10.33 |
| 13000 | Ret10 | [vdc50_13000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.251 [1.193, 1.306] | 2.251 [2.193, 2.306] | 0.763 [0.754, 0.772] | 0.527 [0.514, 0.540] | 14% | 1336.4 | 4.45 |
| 13000 | Cut | [vdc50_13000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.249 [1.190, 1.304] | 2.249 [2.190, 2.304] | 0.762 [0.752, 0.771] | 0.527 [0.512, 0.540] | 14% | 0.0 | 0.54 |
| 13000 | Zero | [p2-027](../../../results/checkpoint_followup_campaign_20261205/p2-027/summary.json) · sdpa · 3090 | 50 | 50 | 1.241 | 2.241 | 0.763 | 0.523 | 14% | 13362.2 | 39.69 |
| 25000 | Full | [vdc50_25000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.091 [1.041, 1.144] | 2.091 [2.041, 2.144] | 0.695 [0.686, 0.703] | 0.338 [0.330, 0.347] | 20% | 24678.6 | 72.84 |
| 25000 | Ret75 | [vdc50_25000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.134 [1.083, 1.184] | 2.134 [2.083, 2.184] | 0.702 [0.694, 0.710] | 0.347 [0.338, 0.356] | 20% | 18508.9 | 54.76 |
| 25000 | Ret50 | [vdc50_25000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.175 [1.125, 1.223] | 2.175 [2.125, 2.223] | 0.709 [0.701, 0.718] | 0.355 [0.346, 0.364] | 20% | 12339.3 | 36.69 |
| 25000 | Ret25 | [vdc50_25000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.223 [1.171, 1.274] | 2.223 [2.171, 2.274] | 0.717 [0.709, 0.725] | 0.363 [0.354, 0.372] | 20% | 6169.6 | 18.61 |
| 25000 | Ret10 | [vdc50_25000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.253 [1.191, 1.314] | 2.253 [2.191, 2.314] | 0.721 [0.713, 0.730] | 0.369 [0.359, 0.379] | 20% | 2468.5 | 7.77 |
| 25000 | Cut | [vdc50_25000_sdpa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) · sdpa · 3090 | 50 | 50 | 1.245 [1.186, 1.301] | 2.245 [2.186, 2.301] | 0.722 [0.713, 0.730] | 0.369 [0.359, 0.379] | 20% | 0.0 | 0.53 |
| 25000 | Zero | [p2-028](../../../results/checkpoint_followup_campaign_20261205/p2-028/summary.json) · sdpa · 3090 | 50 | 50 | 1.201 | 2.201 | 0.719 | 0.367 | 20% | 24678.6 | 72.84 |

### Chênh lệch τ theo arm

Chênh lệch giữ CI khi có ghép từng mẫu và cùng AR ở phiên nguồn. Các phép trừ trung bình khác lượt hoặc chỉ còn summary được dùng để mô tả. Bảng bên dưới hiển thị cỡ mẫu ghép khi nguồn còn số đếm. CI cặp Cut–Full từ summary mới được lưu riêng trong CSV vì routine nguồn chỉ giữ các ca mà cả hai arm có greedy parity với AR, với N riêng theo metric.

| Budget | Contrast | N ghép | Δ τ effective | Phạm vi |
| --- | --- | --- | --- | --- |
| 400 | Cut − Full | 50 | -0.004 [-0.023, 0.015] | Ghép từng ca cùng AR |
| 400 | Ret10 − Full | 50 | 0.003 [-0.013, 0.018] | Ghép từng ca cùng AR |
| 400 | Ret10 − Cut | 50 | 0.007 [-0.008, 0.021] | Ghép từng ca cùng AR |
| 400 | Zero − Full | — | -0.023 | Hiệu hai trung bình |
| 400 | Zero − Cut | — | -0.019 | Hiệu hai trung bình |
| 3000 | Cut − Full | 50 | 0.025 [-0.004, 0.057] | Ghép từng ca cùng AR |
| 3000 | Ret10 − Full | 50 | 0.016 [-0.008, 0.043] | Ghép từng ca cùng AR |
| 3000 | Ret10 − Cut | 50 | -0.009 [-0.024, 0.006] | Ghép từng ca cùng AR |
| 3000 | Zero − Full | — | -0.001 | Hiệu hai trung bình |
| 3000 | Zero − Cut | — | -0.026 | Hiệu hai trung bình |
| 13000 | Cut − Full | 50 | 0.071 [0.041, 0.102] | Ghép từng ca cùng AR |
| 13000 | Ret10 − Full | 50 | 0.073 [0.046, 0.101] | Ghép từng ca cùng AR |
| 13000 | Ret10 − Cut | 50 | 0.002 [-0.020, 0.024] | Ghép từng ca cùng AR |
| 13000 | Zero − Full | — | 0.063 | Hiệu hai trung bình |
| 13000 | Zero − Cut | — | -0.008 | Hiệu hai trung bình |
| 25000 | Cut − Full | 50 | 0.153 [0.120, 0.189] | Ghép từng ca cùng AR |
| 25000 | Ret10 − Full | 50 | 0.161 [0.127, 0.198] | Ghép từng ca cùng AR |
| 25000 | Ret10 − Cut | 50 | 0.008 [-0.012, 0.028] | Ghép từng ca cùng AR |
| 25000 | Zero − Full | — | 0.109 | Hiệu hai trung bình |
| 25000 | Zero − Cut | — | -0.044 | Hiệu hai trung bình |

![F1 · τ effective theo budget và chênh lệch Full/Zero/Cut trên VDC50. Điểm rỗng ở panel contrast là hiệu hai trung bình](figures/F1_campaign.png)

F1 · τ effective theo budget và chênh lệch Full/Zero/Cut trên VDC50. Điểm rỗng ở panel contrast là hiệu hai trung bình. [PDF](figures/F1_campaign.pdf)

![F2 · Sáu mức retention trên VDC50. ESR và DSR ghép với AR của từng lượt. Thanh CI 95% xuất hiện ở những ô còn dữ liệu cần thiết](figures/F2_campaign.png)

F2 · Sáu mức retention trên VDC50. ESR và DSR ghép với AR của từng lượt. Thanh CI 95% xuất hiện ở những ô còn dữ liệu cần thiết. [PDF](figures/F2_campaign.pdf)

## 4. Nhóm 1A-FA · Tốc độ triển khai

Đối chiếu `vdflash_fa` với sweep `sdpa` tại 13K và 25K trên GPU ghi ở từng ô. Mỗi tỷ số dùng AR của chính lượt. Những ô ESR có cận dưới CI 95% trên 1× đạt ngưỡng tăng tốc end-to-end của template. Điểm ước lượng quanh 1× chỉ mô tả phiên đo. Bảng tổng latency dùng timer sinh đầu ra và đơn vị giây.

| Budget | Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | AR tổng (s) | Spec tổng (s) | Spec decode (s) | KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 13000 | Full | [vdc50_13000_fa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.143 [1.079, 1.207] | 2.143 [2.079, 2.207] | 1.027 [1.017, 1.036] | 1.099 [1.067, 1.128] | 20% | 5.884 | 5.736 | 1.804 | 39.69 |
| 13000 | Ret10 | [vdc50_13000_fa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.231 [1.174, 1.285] | 2.231 [2.174, 2.285] | 1.046 [1.037, 1.054] | 1.166 [1.137, 1.194] | 12% | 5.884 | 5.631 | 1.696 | 4.45 |
| 13000 | Cut | [vdc50_13000_fa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.252 [1.197, 1.307] | 2.252 [2.197, 2.307] | 1.048 [1.040, 1.056] | 1.177 [1.148, 1.205] | 10% | 5.884 | 5.619 | 1.680 | 0.54 |
| 25000 | Full | [vdc50_25000_fa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.089 [1.040, 1.139] | 2.089 [2.040, 2.139] | 0.998 [0.993, 1.003] | 1.012 [0.988, 1.036] | 22% | 10.238 | 10.264 | 2.210 | 72.84 |
| 25000 | Ret10 | [vdc50_25000_fa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.271 [1.206, 1.336] | 2.271 [2.206, 2.336] | 1.018 [1.013, 1.023] | 1.117 [1.088, 1.147] | 26% | 10.238 | 10.061 | 2.002 | 7.77 |
| 25000 | Cut | [vdc50_25000_fa](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_fa/samples.jsonl) · vdflash_fa · 3090 | 50 | 50 | 1.285 [1.219, 1.349] | 2.285 [2.219, 2.349] | 1.019 [1.014, 1.025] | 1.129 [1.096, 1.162] | 20% | 10.238 | 10.047 | 1.985 | 0.54 |

Cận dưới ESR vượt 1× ở 5/6 ô có CI (13000 Full, 13000 Ret10, 13000 Cut, 25000 Ret10, 25000 Cut). Bảng dưới giữ phân rã latency đo được và số mẫu có ESR < 1× khi có dữ liệu từng ca. Peak allocated là số đo toàn phiên, bao gồm các checkpoint cùng nạp nếu có.

| Backend | Budget | Arm | Prefill (s) | Select (s) | Draft (s) | Verify (s) | Peak phiên GiB | N ESR < 1× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sdpa | 13000 | Full | 3.805 | 0.000 | 0.192 | 3.701 | 12.32 | 50 |
| sdpa | 13000 | Ret10 | 3.803 | 0.002 | 0.151 | 3.564 | 12.32 | 50 |
| sdpa | 13000 | Cut | 3.809 | 0.000 | 0.148 | 3.575 | 12.32 | 50 |
| sdpa | 25000 | Full | 7.809 | 0.000 | 0.235 | 6.365 | 14.94 | 50 |
| sdpa | 25000 | Ret10 | 7.809 | 0.005 | 0.156 | 5.909 | 14.94 | 50 |
| sdpa | 25000 | Cut | 7.804 | 0.000 | 0.151 | 5.910 | 14.94 | 50 |
| vdflash_fa | 13000 | Full | 3.932 | 0.000 | 0.196 | 1.589 | 12.32 | 12 |
| vdflash_fa | 13000 | Ret10 | 3.932 | 0.002 | 0.155 | 1.523 | 12.32 | 3 |
| vdflash_fa | 13000 | Cut | 3.939 | 0.000 | 0.150 | 1.511 | 12.32 | 4 |
| vdflash_fa | 25000 | Full | 8.053 | 0.000 | 0.232 | 1.959 | 14.94 | 28 |
| vdflash_fa | 25000 | Ret10 | 8.055 | 0.003 | 0.153 | 1.831 | 14.94 | 8 |
| vdflash_fa | 25000 | Cut | 8.062 | 0.000 | 0.147 | 1.821 | 14.94 | 9 |

![F4 · ESR, DSR, timer, bộ đệm draft KV và peak allocated. Panel latency sử dụng các scope timer riêng](figures/F4_campaign.png)

F4 · ESR, DSR, timer, bộ đệm draft KV và peak allocated. Panel latency sử dụng các scope timer riêng. [PDF](figures/F4_campaign.pdf)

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

## 7. Nhóm 3 · Chất lượng và held-out

Full, Ret10 và Cut chạy `sdpa` trên RTX A4000 với 12 frame trong config. Giới hạn sinh lần lượt là 128 token cho VideoChair/VidHalluc và 64 cho MVBench. Parity là tỷ lệ trùng toàn bộ chuỗi token với AR cùng lượt. Các trường độ dài đầu ra và điểm tác vụ của lượt bổ sung đã thiếu sau nén. Các điểm tác vụ bên dưới chỉ lấy từ scorer đúng phiên timing, dùng bootstrap theo cụm video.

### VideoChair

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [videochair](../../../results/sparrow_e2_3b_eval_20261204/videochair/samples.jsonl) · sdpa · A4000 | 100 | 100 | 1.436 [1.372, 1.503] | 2.436 [2.372, 2.503] | 1.305 [1.274, 1.335] | 1.456 [1.405, 1.508] | 22% | 116.3 / 117.4 | 1596.0 [1596, 1596] |
| Ret10 | [videochair](../../../results/sparrow_e2_3b_eval_20261204/videochair/samples.jsonl) · sdpa · A4000 | 100 | 100 | 1.457 [1.388, 1.528] | 2.457 [2.388, 2.528] | 1.307 [1.277, 1.339] | 1.473 [1.422, 1.528] | 22% | 116.3 / 117.4 | 1596.0 [1596, 1596] |
| Cut | [videochair](../../../results/sparrow_e2_3b_eval_20261204/videochair/samples.jsonl) · sdpa · A4000 | 100 | 100 | 1.445 [1.380, 1.514] | 2.445 [2.380, 2.514] | 1.307 [1.278, 1.338] | 1.468 [1.417, 1.520] | 22% | 116.3 / 117.4 | 1596.0 [1596, 1596] |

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
| Full | [vidhalluc](../../../results/sparrow_e2_3b_eval_20261204/vidhalluc/samples.jsonl) · sdpa · A4000 | 100 | 94 | 1.338 [1.179, 1.520] | 2.338 [2.179, 2.520] | 1.047 [1.030, 1.065] | 1.366 [1.281, 1.449] | 92% | 13.9 / 14.3 | 1533.7 [1404, 1620] |
| Ret10 | [vidhalluc](../../../results/sparrow_e2_3b_eval_20261204/vidhalluc/samples.jsonl) · sdpa · A4000 | 100 | 92 | 1.406 [1.235, 1.577] | 2.406 [2.235, 2.577] | 1.047 [1.031, 1.062] | 1.413 [1.326, 1.504] | 92% | 13.9 / 14.3 | 1533.7 [1404, 1620] |
| Cut | [vidhalluc](../../../results/sparrow_e2_3b_eval_20261204/vidhalluc/samples.jsonl) · sdpa · A4000 | 100 | 90 | 1.364 [1.201, 1.554] | 2.364 [2.201, 2.554] | 1.047 [1.031, 1.062] | 1.422 [1.331, 1.516] | 92% | 13.9 / 14.3 | 1533.7 [1404, 1620] |

| Metric | Arm | N điểm | AR % | Spec % | Δ điểm phần trăm [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| accuracy | Full | 100 | 81.00 | 81.00 | 0.00 [0.00, 0.00] |
| accuracy | Ret10 | 100 | 81.00 | 81.00 | 0.00 [0.00, 0.00] |
| accuracy | Cut | 100 | 81.00 | 81.00 | 0.00 [0.00, 0.00] |

### MVBench

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [mvbench](../../../results/sparrow_e2_3b_eval_20261204/mvbench/samples.jsonl) · sdpa · A4000 | 500 | 211 | 0.979 [0.867, 1.087] | 1.979 [1.867, 2.087] | 0.999 [0.993, 1.006] | 0.930 [0.888, 0.979] | 100% | 4.1 / 4.1 | 1630.9 [1584, 1716] |
| Ret10 | [mvbench](../../../results/sparrow_e2_3b_eval_20261204/mvbench/samples.jsonl) · sdpa · A4000 | 500 | 208 | 1.167 [1.060, 1.278] | 2.167 [2.060, 2.278] | 1.003 [0.998, 1.009] | 0.982 [0.937, 1.034] | 100% | 4.1 / 4.1 | 1630.9 [1584, 1716] |
| Cut | [mvbench](../../../results/sparrow_e2_3b_eval_20261204/mvbench/samples.jsonl) · sdpa · A4000 | 500 | 206 | 1.237 [1.130, 1.355] | 2.237 [2.130, 2.355] | 1.007 [1.001, 1.012] | 0.989 [0.944, 1.041] | 100% | 4.1 / 4.1 | 1630.9 [1584, 1716] |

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
| 400 | Replay lịch sử | Cut | 50 | 2405 | 759 | 31.6% |
| 400 | Replay lịch sử | Full | 50 | 2405 | 763 | 31.7% |
| 400 | Sinh tự do | Cut | 50 | 2198 | 705 | 32.1% |
| 400 | Sinh tự do | Full | 50 | 2192 | 719 | 32.8% |
| 3,000 | Replay lịch sử | Cut | 50 | 2707 | 897 | 33.1% |
| 3,000 | Replay lịch sử | Full | 50 | 2707 | 918 | 33.9% |
| 3,000 | Sinh tự do | Cut | 50 | 2387 | 777 | 32.6% |
| 3,000 | Sinh tự do | Full | 50 | 2414 | 808 | 33.5% |
| 13,000 | Replay lịch sử | Cut | 50 | 2989 | 1069 | 35.8% |
| 13,000 | Replay lịch sử | Full | 50 | 2989 | 1158 | 38.7% |
| 13,000 | Sinh tự do | Cut | 50 | 2561 | 918 | 35.8% |
| 13,000 | Sinh tự do | Full | 50 | 2644 | 992 | 37.5% |
| 25,000 | Replay lịch sử | Cut | 50 | 3075 | 1077 | 35.0% |
| 25,000 | Replay lịch sử | Full | 50 | 3075 | 1218 | 39.6% |
| 25,000 | Sinh tự do | Cut | 50 | 2546 | 889 | 34.9% |
| 25,000 | Sinh tự do | Full | 50 | 2731 | 1090 | 39.9% |

![S1 · First rejection theo slot](figures/S1_campaign_slots.png)

[PDF](figures/S1_campaign_slots.pdf) · [Bảng mọi slot](tables/campaign_slots.csv). Bảng có số block đủ slot, số block trong risk set, số first rejection, survival và Hit@1 của replay. Giá trị hazard để trống khi risk set bằng 0.

Ví dụ sinh tự do 13K và 25K chọn theo thứ hạng Δτ effective Cut − Full trên các video ghép được. Dùng thứ tự ID để xử lý đồng hạng. Vị trí phân kỳ so với AR được giữ theo chỉ số trong trace.

| Budget | Hạng Δτ | Video | Δτ | Token Full / Cut | Phân kỳ Full / Cut |
|---:|---|---|---:|---:|---|
| 13,000 | Giảm nhiều nhất | [v_ZrSK-fisXGg](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) | -0.243 | 128 / 128 | 114 / 114 |
| 13,000 | Hạng giữa | [v_zxpQHLwZCug](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) | +0.072 | 128 / 128 | 16 / 16 |
| 13,000 | Tăng nhiều nhất | [v_Erje-PwY9hE](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) | +0.315 | 128 / 128 | 59 / 59 |
| 25,000 | Giảm nhiều nhất | [v_ZrSK-fisXGg](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) | -0.167 | 128 / 128 | 41 / 41 |
| 25,000 | Hạng giữa | [v_4VdS1eN3dv4](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) | +0.136 | 128 / 128 | 16 / 16 |
| 25,000 | Tăng nhiều nhất | [v_7gaC3b5nJqs](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) | +0.457 | 128 / 128 | 51 / 51 |

### S2 · Tiến trình sinh và attention theo tầng

Sweep SDPA lưu τ proposal và τ effective theo vòng tuyệt đối và theo ba phần đầu/giữa/cuối của output trên các arm đã xác định ở S1. τ effective đếm token commit trong các vòng hợp lệ, gồm một token của target. Bảng kèm số vòng và số video, số token, phân phối độ dài prefix và tỷ lệ chấp nhận hết block. Ở 25K, Full có τ effective 2.053, 2.077 và 2.097 lần lượt ở đầu, giữa và cuối output.

Capture bổ sung Ret75/Ret50/Ret25 giữ attention mass/density theo tầng, vòng và vị trí bắt đầu block. Các dải 0–31, 32–63, 64–95 và 96–127 là vị trí token tuyệt đối. Mỗi forward có trọng số bằng nhau khi gộp trong dải. Bảng kèm số forward, số key/query trung bình và đủ các vùng attention. Có thêm ba phần đầu/giữa/cuối theo vị trí bắt đầu block chia cho độ dài output sinh tự do của từng ca trong capture lịch sử Full/Zero/Cut của Sparrow. Bảng cung cấp số video và forward đóng góp. Ở 25K, trong capture Ret50, mass visual của tầng 3 là 26.6% ở dải đầu và 22.0% ở dải cuối.

![S2 · Draft iteration và attention](figures/S2_campaign_iterations.png)

[PDF](figures/S2_campaign_iterations.pdf) · [Bảng vòng và attention](tables/campaign_iterations.csv).

Lượt timing bổ sung chỉ còn summary cấp nhóm sau khi nén. Các tệp capture bổ sung lưu số forward theo tọa độ nhưng thiếu ID ca theo forward, token commit và cờ EOS/censor. Vì vậy các ô S1/S2 sinh tự do ngoài phạm vi trên, latency từng vòng và speedup theo đoạn chưa có số đo. Các ví dụ từ trace sạch dùng chỉ số phân kỳ và chiều dài sinh. Chưa có đề xuất token ID theo slot kèm nhãn visual và nguồn nhãn để phân tích lỗi theo từ hoặc ghép strata.

### S3 · Text-state

S3 không được kích hoạt trong phạm vi cơ sở. Nguồn lịch sử và phạm vi cũ nằm trong [bản ngày 05/12](bao_cao_20261205.md#8-insight-bổ-sung--slot-draft-iteration-và-text-state).

## 9. Diễn giải tổng hợp

**Đổi giá trị visual và acceptance.** Replay 25K, N=50. JSD 0.1169 bit. ΔHit@1 Cut − Full +1.73 [+1.42, +2.04] điểm %. Xem mục 6. Cut làm tăng Hit@1 trong replay 25K trên cohort này. JSD đo sự dịch chuyển phân phối. Hit@1 đo ích lợi dự đoán token trên quỹ đạo replay.

**Độ dài context và vị trí lỗi.** Full có τ effective ở 13K/25K bằng 0.873×/0.838× so với 400. Trace sinh tự do đủ 24/24 ô. Xem mục 8. Dùng hazard của sinh tự do và hazard replay như hai phép đo riêng.

**Hiệu năng triển khai.** Ở 13K Cut trên NVIDIA GeForce RTX 3090 (vdflash_fa), τ proposal 1.252 [1.197, 1.307], τ effective 2.252 [2.197, 2.307], ESR 1.048× [1.040, 1.056], DSR 1.177× [1.148, 1.205]. 5/6 ô có CI đạt cận dưới ESR >1×. Hiện có CI ở 6/6 ô. ESR điểm cao nhất 1.048× [1.040, 1.056] tại 13K Cut. Xem mục 4. Decode chiếm 29.9% thời gian sinh speculative trung bình trong ô này. Xem breakdown ở mục 4 trước khi quy phần chênh lệch cho một thành phần cụ thể.

**Policy và chất lượng.** Parity theo ô held-out 22.0%–100.0%. Có 12/12 ô điểm chất lượng. Xem mục 7. Chỉ chọn policy cho phạm vi đã đo. Các ô thiếu quality hoặc CI giữ trạng thái chưa phân định.

## 10. Giới hạn và kết luận

**Nghiệm thu thực thi.** Đủ 5,200 ca hoặc cặp (4,400 tái dùng, 800 chạy bù), không còn ca thiếu trong manifest. Kết quả áp dụng cho checkpoint, cohort và runtime đã ghi ở từng bảng.

**Nghiệm thu bằng chứng.** Dữ liệu dọn theo summary trước khi dựng báo cáo đã làm mất một số giá trị từng video để tính CI, điểm held-out, trace và hash. Báo cáo giữ INCOMPLETE theo điều kiện §8. Trong 1,600 liên kết theo khóa video/budget/arm có 0 liên kết xác minh đủ input, mask và quỹ đạo ở mức ca. Các bảng timing sạch cung cấp bối cảnh; số đo capture/replay giữ phạm vi riêng.

[Danh sách ô và trường cần khôi phục](tables/campaign_evidence_gaps.csv) · [Audit coverage và checksum nguồn](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Sparrow_E2/coverage_audit.json) · [Timing links theo ca](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Sparrow_E2/timing_links.jsonl)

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

[Manifest ca đã audit](../../../results/checkpoint_followup_campaign_20261205/final_reports/DFlash_Sparrow_E2/expected_cases.jsonl) · [Coverage theo ô](tables/campaign_coverage.csv) · [Coverage toàn chiến dịch](../../../results/checkpoint_followup_campaign_20261205/coverage_report.md) · [Log DSpark](../../../results/checkpoint_followup_campaign_20261205/phase-4.log)

### Dựng lại từ repo root

```bash
.venv/bin/python -m scripts.report_checkpoint_coverage
.venv/bin/python -m scripts.report_checkpoint_timing
.venv/bin/python -m scripts.report_checkpoint_mechanisms
.venv/bin/python -m scripts.report_checkpoint_iterations
.venv/bin/python -m scripts.finalize_checkpoint_reports
```
