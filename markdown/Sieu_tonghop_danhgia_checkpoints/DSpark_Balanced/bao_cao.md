# Báo cáo chẩn đoán DSpark Balanced

**Thực nghiệm đã audit đủ. Báo cáo INCOMPLETE theo §8 của template.** Cập nhật ngày 07/12/2026. Các bảng và hình dùng toàn bộ bằng chứng còn lưu. Ô thiếu CI hoặc bằng chứng ghi N/D và có lý do ở mục 10.

## 1. Checkpoint và scorecard

**Phiên bản** Phase 2, step 6372. **Cấu hình** DSpark depth 3 · layers [1, 9, 17, 25, 33]. **Target** Qwen2.5-VL-3B-Instruct. [Báo cáo gốc](../../Baocao_DSpark_20261103/bao_cao_dspark_visualcut.md) · [Danh mục checkpoint](../../../HF_checkpoint.md)

| Nhóm | Mục tiêu | Tái dùng | Chạy bù | Đã audit |
|---|---:|---:|---:|---:|
| 1A · Sweep VDC50 | 1200 | 0 | 1200 | 1200 |
| 1B · Zero timing | 200 | 0 | 200 | 200 |
| 1A-FA · Triển khai | 300 | 0 | 300 | 300 |
| 1B · Attention | 1200 | 0 | 1200 | 1200 |
| 2 · Replay Full/Cut (cặp) | 200 | 0 | 200 | 200 |
| 3 · Held-out | 2100 | 0 | 2100 | 2100 |

| Tiêu chí | Trạng thái | Bằng chứng |
|---|---|---|
| C1 · Chịu Cut | CHƯA ĐỦ CI | Chưa có CI ghép cặp toàn cohort. CI trên tập parity được lưu riêng ở mục 3. |
| C2 · Sử dụng visual | OBSERVED | Replay 25K, N=50. JSD 0.3724 bit. ΔHit@1 Cut − Full -1.77 [-2.56, -0.97] điểm %. Xem mục 6. |
| C3 · Context dài và vị trí | OBSERVED | Full có τ effective ở 13K/25K bằng 0.925×/0.929× so với 400. Trace sinh tự do đủ 0/24 ô. Xem mục 8. |
| C4 · Tăng tốc thực tế | CHƯA ĐỦ CI | ESR điểm cao nhất 1.017× tại 13K Full. Chưa có CI toàn cohort để xác nhận ESR >1×. |
| C5 · Chất lượng và output contract | PARTIAL | Parity theo ô held-out 18.0%–100.0%. Có 0/12 ô điểm chất lượng. Xem mục 7. |

## 2. Thiết lập và chất lượng dữ liệu

Ma trận mục tiêu dùng VDC50 với 50 video ở mỗi mốc 400/3K/13K/25K và selector temporal_spatial. Ở các lượt DFlash tháng 12, held-out giữ SDPA, max token mặc định 128 cho VDC/VideoChair/VidHalluc và 64 cho MVBench. ESR dùng tổng thời gian sinh AR/spec, DSR dùng decode timer AR/spec. Tau chỉ tính trên vòng verify hợp lệ. Bảng tính lại dùng bootstrap theo video, 2.000 lần lấy mẫu, seed 20261204.

Phiên lưu trữ A100 dùng draft eager, target SDPA, bf16 và N=15 mỗi budget. Báo cáo gốc ghi 360 ca hợp lệ và parity 42/360.

[Provenance, hash cấu hình và manifest](provenance.json) · [Đối chiếu điều kiện tái dùng](../../RA_SOAT_TAI_SU_DUNG_CHAN_DOAN_5_CHECKPOINT_20261205.md)

### Timing chạy bù đã audit

| GPU | Backend | Torch | CUDA | Max token | Job timing bổ sung |
|---|---|---|---|---:|---|
| NVIDIA GeForce RTX 3090 | sdpa | 2.5.1+cu121 | 12.1 | 128 | p4-050, p4-054 |
| NVIDIA GeForce RTX 3090 | vdflash_fa | 2.5.1+cu121 | 12.1 | 128 | p4-043 |
| NVIDIA RTX A4000 | sdpa | 2.5.1+cu121 | 12.1 | 64 | p4-044 |
| NVIDIA RTX A4000 | sdpa | 2.5.1+cu121 | 12.1 | 128 | p4-045, p4-046, p4-047, p4-048, p4-049, p4-051, p4-052, p4-053 |
| NVIDIA RTX A4000 | vdflash_fa | 2.5.1+cu121 | 12.1 | 128 | p4-042 |

SHA-256 trọng số kiểm lại lúc tổng hợp là `221f6a4b5fbd7e3384becc505b74fb6a81583f963b7c71245a0db910fd876657`. SHA-256 draft config là `2e2ad9a1f45ef0fcbec23f47bf305673e1730b424bf3a577f123a9963ead3bcf`. Xem [run config và provenance chung](../../../results/checkpoint_followup_campaign_20261205/final_reports/DSpark_Balanced/run_config.json) để phân biệt các phiên, GPU và backend.

Các lượt Zero 400/3K/13K dùng snapshot Hugging Face đã xác minh byte của trọng số, tokenizer và processor khớp bản local. Giữ provenance và phiên timing riêng khi đối chiếu. [Audit khôi phục DSpark](../../../results/checkpoint_followup_campaign_20261205/dspark_replay_recovery_provenance.json)

Checksum hiện tại thuộc training state. Báo cáo A100 lưu trữ ghi checksum của tệp weight-only. Toàn bộ 5.200 ca/cặp trong ma trận DSpark hiện tại lấy từ chiến dịch chạy bổ sung.

## 3. Nhóm 1A · Visual retention

Target nhận toàn bộ video ở mọi arm. Full và Zero giữ các vị trí visual, Zero đặt feature visual ở drafter về 0, còn Cut bỏ các vị trí đó. Ret10/25/50/75 dùng selector `temporal_spatial`. N nhận diện số ca đã audit, N τ đếm ca có vòng xác minh hợp lệ. ESR và DSR tính tỷ số AR/spec theo từng ca cùng lượt trước khi lấy trung bình. Các ô có ngoặc vuông mang CI bootstrap 95% từ hồ sơ từng mẫu lịch sử. Hình và bảng dùng trung bình theo mẫu cho cả hai τ. Với summary nén, τ proposal = τ effective − 1 do mỗi vòng hợp lệ có một target bonus token. Các tổng hợp nén giữ số trung bình toàn độ chính xác và thiếu CI từng arm. N τ và số visual token được đối chiếu từ toàn bộ ID và parity trong log. Số token giữ của lượt nén được tính từ số token ở log và quy tắc làm tròn lên của selector.

[Bảng nguồn, GPU, N theo metric và SHA-256](tables/campaign_timing_summary.csv) · [Các contrast và phạm vi ghép](tables/campaign_timing_contrasts.csv).

| Budget | Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Visual giữ, TB | KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Full | [p4-047](../../../results/checkpoint_followup_campaign_20261205/p4-047/summary.json) · sdpa · A4000 | 50 | 50 | 1.095 | 2.095 | 1.411 | 1.474 | 16% | 398.7 | 1.65 |
| 400 | Ret75 | [p4-047](../../../results/checkpoint_followup_campaign_20261205/p4-047/summary.json) · sdpa · A4000 | 50 | 50 | 1.086 | 2.086 | 1.409 | 1.473 | 16% | 299.1 | 1.36 |
| 400 | Ret50 | [p4-047](../../../results/checkpoint_followup_campaign_20261205/p4-047/summary.json) · sdpa · A4000 | 50 | 50 | 1.083 | 2.083 | 1.414 | 1.470 | 16% | 199.4 | 1.07 |
| 400 | Ret25 | [p4-047](../../../results/checkpoint_followup_campaign_20261205/p4-047/summary.json) · sdpa · A4000 | 50 | 50 | 1.057 | 2.057 | 1.396 | 1.452 | 16% | 99.8 | 0.78 |
| 400 | Ret10 | [p4-047](../../../results/checkpoint_followup_campaign_20261205/p4-047/summary.json) · sdpa · A4000 | 50 | 50 | 1.050 | 2.050 | 1.392 | 1.444 | 16% | 40.2 | 0.60 |
| 400 | Cut | [p4-047](../../../results/checkpoint_followup_campaign_20261205/p4-047/summary.json) · sdpa · A4000 | 50 | 50 | 1.018 | 2.018 | 1.374 | 1.422 | 16% | 0.0 | 0.49 |
| 400 | Zero | [p4-051](../../../results/checkpoint_followup_campaign_20261205/p4-051/summary.json) · sdpa · A4000 | 50 | 50 | 1.025 | 2.025 | 1.377 | 1.427 | 16% | 398.7 | 1.65 |
| 3000 | Full | [p4-048](../../../results/checkpoint_followup_campaign_20261205/p4-048/summary.json) · sdpa · A4000 | 50 | 50 | 1.066 | 2.066 | 1.060 | 1.119 | 26% | 3082.0 | 9.54 |
| 3000 | Ret75 | [p4-048](../../../results/checkpoint_followup_campaign_20261205/p4-048/summary.json) · sdpa · A4000 | 50 | 50 | 1.053 | 2.053 | 1.059 | 1.115 | 26% | 2311.5 | 7.28 |
| 3000 | Ret50 | [p4-048](../../../results/checkpoint_followup_campaign_20261205/p4-048/summary.json) · sdpa · A4000 | 50 | 50 | 1.050 | 2.050 | 1.060 | 1.116 | 26% | 1541.0 | 5.02 |
| 3000 | Ret25 | [p4-048](../../../results/checkpoint_followup_campaign_20261205/p4-048/summary.json) · sdpa · A4000 | 50 | 50 | 1.042 | 2.042 | 1.055 | 1.113 | 26% | 770.5 | 2.77 |
| 3000 | Ret10 | [p4-048](../../../results/checkpoint_followup_campaign_20261205/p4-048/summary.json) · sdpa · A4000 | 50 | 50 | 1.034 | 2.034 | 1.056 | 1.111 | 26% | 308.6 | 1.41 |
| 3000 | Cut | [p4-048](../../../results/checkpoint_followup_campaign_20261205/p4-048/summary.json) · sdpa · A4000 | 50 | 50 | 0.950 | 1.950 | 1.029 | 1.066 | 26% | 0.0 | 0.51 |
| 3000 | Zero | [p4-052](../../../results/checkpoint_followup_campaign_20261205/p4-052/summary.json) · sdpa · A4000 | 50 | 50 | 0.988 | 1.988 | 1.031 | 1.075 | 26% | 3082.0 | 9.54 |
| 13000 | Full | [p4-049](../../../results/checkpoint_followup_campaign_20261205/p4-049/summary.json) · sdpa · A4000 | 50 | 50 | 0.938 | 1.938 | 0.782 | 0.560 | 20% | 13362.2 | 39.66 |
| 13000 | Ret75 | [p4-049](../../../results/checkpoint_followup_campaign_20261205/p4-049/summary.json) · sdpa · A4000 | 50 | 50 | 0.943 | 1.943 | 0.782 | 0.562 | 20% | 10021.7 | 29.87 |
| 13000 | Ret50 | [p4-049](../../../results/checkpoint_followup_campaign_20261205/p4-049/summary.json) · sdpa · A4000 | 50 | 50 | 0.921 | 1.921 | 0.780 | 0.559 | 20% | 6681.1 | 20.09 |
| 13000 | Ret25 | [p4-049](../../../results/checkpoint_followup_campaign_20261205/p4-049/summary.json) · sdpa · A4000 | 50 | 50 | 0.924 | 1.924 | 0.783 | 0.563 | 20% | 3340.6 | 10.30 |
| 13000 | Ret10 | [p4-049](../../../results/checkpoint_followup_campaign_20261205/p4-049/summary.json) · sdpa · A4000 | 50 | 50 | 0.902 | 1.902 | 0.782 | 0.559 | 20% | 1336.4 | 4.43 |
| 13000 | Cut | [p4-049](../../../results/checkpoint_followup_campaign_20261205/p4-049/summary.json) · sdpa · A4000 | 50 | 50 | 0.818 | 1.818 | 0.767 | 0.536 | 20% | 0.0 | 0.51 |
| 13000 | Zero | [p4-053](../../../results/checkpoint_followup_campaign_20261205/p4-053/summary.json) · sdpa · A4000 | 50 | 50 | 0.860 | 1.860 | 0.769 | 0.541 | 20% | 13362.2 | 39.66 |
| 25000 | Full | [p4-050](../../../results/checkpoint_followup_campaign_20261205/p4-050/summary.json) · sdpa · 3090 | 50 | 50 | 0.946 | 1.946 | 0.683 | 0.328 | 18% | 24678.6 | 72.81 |
| 25000 | Ret75 | [p4-050](../../../results/checkpoint_followup_campaign_20261205/p4-050/summary.json) · sdpa · 3090 | 50 | 50 | 0.949 | 1.949 | 0.684 | 0.330 | 18% | 18508.9 | 54.73 |
| 25000 | Ret50 | [p4-050](../../../results/checkpoint_followup_campaign_20261205/p4-050/summary.json) · sdpa · 3090 | 50 | 50 | 0.935 | 1.935 | 0.683 | 0.329 | 18% | 12339.3 | 36.66 |
| 25000 | Ret25 | [p4-050](../../../results/checkpoint_followup_campaign_20261205/p4-050/summary.json) · sdpa · 3090 | 50 | 50 | 0.940 | 1.940 | 0.685 | 0.330 | 18% | 6169.6 | 18.58 |
| 25000 | Ret10 | [p4-050](../../../results/checkpoint_followup_campaign_20261205/p4-050/summary.json) · sdpa · 3090 | 50 | 50 | 0.924 | 1.924 | 0.682 | 0.328 | 18% | 2468.5 | 7.74 |
| 25000 | Cut | [p4-050](../../../results/checkpoint_followup_campaign_20261205/p4-050/summary.json) · sdpa · 3090 | 50 | 50 | 0.824 | 1.824 | 0.666 | 0.312 | 18% | 0.0 | 0.51 |
| 25000 | Zero | [p4-054](../../../results/checkpoint_followup_campaign_20261205/p4-054/summary.json) · sdpa · 3090 | 50 | 50 | 0.848 | 1.848 | 0.665 | 0.311 | 18% | 24678.6 | 72.81 |

Zero ở 400, 3K và 13K dùng snapshot HF `66285546…` với fingerprint `f910b318…` trong p4-051/052/053. Full và Cut ở các budget này dùng target local fingerprint `d2ec9f65…`. Chỉ báo từng arm ở ba mốc đó. Zero ở 25K dùng cùng fingerprint target local với sweep nhưng khác lượt chạy.

### Chênh lệch τ theo arm

Chênh lệch giữ CI khi có ghép từng mẫu và cùng AR ở phiên nguồn. Các phép trừ trung bình khác lượt hoặc chỉ còn summary được dùng để mô tả. Bảng bên dưới hiển thị cỡ mẫu ghép khi nguồn còn số đếm. CI cặp Cut–Full từ summary mới được lưu riêng trong CSV vì routine nguồn chỉ giữ các ca mà cả hai arm có greedy parity với AR, với N riêng theo metric.

| Budget | Contrast | N ghép | Δ τ effective | Phạm vi |
| --- | --- | --- | --- | --- |
| 400 | Cut − Full | — | -0.078 | Hiệu hai trung bình |
| 400 | Ret10 − Full | — | -0.046 | Hiệu hai trung bình |
| 400 | Ret10 − Cut | — | 0.032 | Hiệu hai trung bình |
| 3000 | Cut − Full | — | -0.116 | Hiệu hai trung bình |
| 3000 | Ret10 − Full | — | -0.032 | Hiệu hai trung bình |
| 3000 | Ret10 − Cut | — | 0.085 | Hiệu hai trung bình |
| 13000 | Cut − Full | — | -0.120 | Hiệu hai trung bình |
| 13000 | Ret10 − Full | — | -0.036 | Hiệu hai trung bình |
| 13000 | Ret10 − Cut | — | 0.085 | Hiệu hai trung bình |
| 25000 | Cut − Full | — | -0.122 | Hiệu hai trung bình |
| 25000 | Ret10 − Full | — | -0.022 | Hiệu hai trung bình |
| 25000 | Ret10 − Cut | — | 0.100 | Hiệu hai trung bình |
| 25000 | Zero − Full | — | -0.097 | Hiệu hai trung bình |
| 25000 | Zero − Cut | — | 0.025 | Hiệu hai trung bình |

![F1 · τ effective theo budget và chênh lệch Full/Zero/Cut trên VDC50. Điểm rỗng ở panel contrast là hiệu hai trung bình](figures/F1_campaign.png)

F1 · τ effective theo budget và chênh lệch Full/Zero/Cut trên VDC50. Điểm rỗng ở panel contrast là hiệu hai trung bình. [PDF](figures/F1_campaign.pdf)

![F2 · Sáu mức retention trên VDC50. ESR và DSR ghép với AR của từng lượt. Thanh CI 95% xuất hiện ở những ô còn dữ liệu cần thiết](figures/F2_campaign.png)

F2 · Sáu mức retention trên VDC50. ESR và DSR ghép với AR của từng lượt. Thanh CI 95% xuất hiện ở những ô còn dữ liệu cần thiết. [PDF](figures/F2_campaign.pdf)

## 4. Nhóm 1A-FA · Tốc độ triển khai

Đối chiếu `vdflash_fa` với sweep `sdpa` tại 13K và 25K trên GPU ghi ở từng ô. Mỗi tỷ số dùng AR của chính lượt. Những ô ESR có cận dưới CI 95% trên 1× đạt ngưỡng tăng tốc end-to-end của template. Điểm ước lượng quanh 1× chỉ mô tả phiên đo. Bảng tổng latency dùng timer sinh đầu ra và đơn vị giây.

| Budget | Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | AR tổng (s) | Spec tổng (s) | Spec decode (s) | KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 13000 | Full | [p4-042](../../../results/checkpoint_followup_campaign_20261205/p4-042/summary.json) · vdflash_fa · A4000 | 50 | 50 | 0.958 | 1.958 | 1.017 | 1.149 | 22% | 11.885 | 11.709 | 3.129 | 39.66 |
| 13000 | Ret10 | [p4-042](../../../results/checkpoint_followup_campaign_20261205/p4-042/summary.json) · vdflash_fa · A4000 | 50 | 50 | 0.912 | 1.912 | 1.014 | 1.148 | 26% | 11.885 | 11.736 | 3.124 | 4.43 |
| 13000 | Cut | [p4-042](../../../results/checkpoint_followup_campaign_20261205/p4-042/summary.json) · vdflash_fa · A4000 | 50 | 50 | 0.846 | 1.846 | 1.006 | 1.116 | 24% | 11.885 | 11.837 | 3.219 | 0.51 |
| 25000 | Full | [p4-043](../../../results/checkpoint_followup_campaign_20261205/p4-043/summary.json) · vdflash_fa · 3090 | 50 | 50 | 0.950 | 1.950 | 0.992 | 0.978 | 20% | 10.028 | 10.112 | 2.261 | 72.81 |
| 25000 | Ret10 | [p4-043](../../../results/checkpoint_followup_campaign_20261205/p4-043/summary.json) · vdflash_fa · 3090 | 50 | 50 | 0.937 | 1.937 | 0.999 | 1.010 | 16% | 10.028 | 10.040 | 2.192 | 7.74 |
| 25000 | Cut | [p4-043](../../../results/checkpoint_followup_campaign_20261205/p4-043/summary.json) · vdflash_fa · 3090 | 50 | 50 | 0.832 | 1.832 | 0.990 | 0.965 | 20% | 10.028 | 10.134 | 2.294 | 0.51 |

Cận dưới ESR vượt 1× ở 0/0 ô có CI. Có 6 ô chỉ còn trung bình, gồm 3 ô trên 1× (13000 Full, 13000 Ret10, 13000 Cut). Bảng dưới giữ phân rã latency đo được và số mẫu có ESR < 1× khi có dữ liệu từng ca. Peak allocated là số đo toàn phiên, bao gồm các checkpoint cùng nạp nếu có.

| Backend | Budget | Arm | Prefill (s) | Select (s) | Draft (s) | Verify (s) | Peak phiên GiB | N ESR < 1× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sdpa | 13000 | Full | — | — | — | — | 11.51 | — |
| sdpa | 13000 | Ret10 | — | — | — | — | 11.51 | — |
| sdpa | 13000 | Cut | — | — | — | — | 11.51 | — |
| sdpa | 25000 | Full | — | — | — | — | 14.13 | — |
| sdpa | 25000 | Ret10 | — | — | — | — | 14.13 | — |
| sdpa | 25000 | Cut | — | — | — | — | 14.13 | — |
| vdflash_fa | 13000 | Full | — | — | — | — | 11.51 | — |
| vdflash_fa | 13000 | Ret10 | — | — | — | — | 11.51 | — |
| vdflash_fa | 13000 | Cut | — | — | — | — | 11.51 | — |
| vdflash_fa | 25000 | Full | — | — | — | — | 14.13 | — |
| vdflash_fa | 25000 | Ret10 | — | — | — | — | 14.13 | — |
| vdflash_fa | 25000 | Cut | — | — | — | — | 14.13 | — |

![F4 · ESR, DSR, timer, bộ đệm draft KV và peak allocated. Panel latency sử dụng các scope timer riêng](figures/F4_campaign.png)

F4 · ESR, DSR, timer, bộ đệm draft KV và peak allocated. Panel latency sử dụng các scope timer riêng. [PDF](figures/F4_campaign.pdf)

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

## 7. Nhóm 3 · Chất lượng và held-out

Full, Ret10 và Cut chạy `sdpa` trên RTX A4000 với 12 frame trong config. Giới hạn sinh lần lượt là 128 token cho VideoChair/VidHalluc và 64 cho MVBench. Parity là tỷ lệ trùng toàn bộ chuỗi token với AR cùng lượt. Các trường độ dài đầu ra và điểm tác vụ của lượt bổ sung đã thiếu sau nén. Các điểm tác vụ bên dưới chỉ lấy từ scorer đúng phiên timing, dùng bootstrap theo cụm video.

### VideoChair

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [p4-045](../../../results/checkpoint_followup_campaign_20261205/p4-045/summary.json) · sdpa · A4000 | 100 | 100 | 1.115 | 2.115 | 1.195 | 1.289 | 18% | — / — | 1596.0 [1596, 1596] |
| Ret10 | [p4-045](../../../results/checkpoint_followup_campaign_20261205/p4-045/summary.json) · sdpa · A4000 | 100 | 100 | 1.077 | 2.077 | 1.184 | 1.269 | 18% | — / — | 1596.0 [1596, 1596] |
| Cut | [p4-045](../../../results/checkpoint_followup_campaign_20261205/p4-045/summary.json) · sdpa · A4000 | 100 | 100 | 0.975 | 1.975 | 1.150 | 1.210 | 18% | — / — | 1596.0 [1596, 1596] |

| Metric | Arm | N điểm | AR % | Spec % | Δ điểm phần trăm [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| rouge_l_max | Full | — | — | — | — |
| rouge_l_max | Ret10 | — | — | — | — |
| rouge_l_max | Cut | — | — | — | — |
| gt_object_recall | Full | — | — | — | — |
| gt_object_recall | Ret10 | — | — | — | — |
| gt_object_recall | Cut | — | — | — | — |

### VidHalluc

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [p4-046](../../../results/checkpoint_followup_campaign_20261205/p4-046/summary.json) · sdpa · A4000 | 100 | 99 | 0.328 | 1.328 | 0.929 | 0.787 | 91% | — / — | 1533.7 [1404, 1620] |
| Ret10 | [p4-046](../../../results/checkpoint_followup_campaign_20261205/p4-046/summary.json) · sdpa · A4000 | 100 | 99 | 0.320 | 1.320 | 0.927 | 0.789 | 91% | — / — | 1533.7 [1404, 1620] |
| Cut | [p4-046](../../../results/checkpoint_followup_campaign_20261205/p4-046/summary.json) · sdpa · A4000 | 100 | 99 | 0.320 | 1.320 | 0.925 | 0.788 | 91% | — / — | 1533.7 [1404, 1620] |

| Metric | Arm | N điểm | AR % | Spec % | Δ điểm phần trăm [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| accuracy | Full | — | — | — | — |
| accuracy | Ret10 | — | — | — | — |
| accuracy | Cut | — | — | — | — |

### MVBench

| Arm | Phiên · backend · GPU | N | N τ | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR/spec (TB) | Visual token TB [min, max] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | [p4-044](../../../results/checkpoint_followup_campaign_20261205/p4-044/summary.json) · sdpa · A4000 | 500 | 218 | 0.374 | 1.374 | 0.967 | 0.654 | 100% | — / — | 1630.9 [1584, 1716] |
| Ret10 | [p4-044](../../../results/checkpoint_followup_campaign_20261205/p4-044/summary.json) · sdpa · A4000 | 500 | 218 | 0.385 | 1.385 | 0.970 | 0.698 | 100% | — / — | 1630.9 [1584, 1716] |
| Cut | [p4-044](../../../results/checkpoint_followup_campaign_20261205/p4-044/summary.json) · sdpa · A4000 | 500 | 218 | 0.393 | 1.393 | 0.967 | 0.697 | 100% | — / — | 1630.9 [1584, 1716] |

| Metric | Arm | N điểm | AR % | Spec % | Δ điểm phần trăm [CI 95%] |
| --- | --- | --- | --- | --- | --- |
| accuracy | Full | — | — | — | — |
| accuracy | Ret10 | — | — | — | — |
| accuracy | Cut | — | — | — | — |

Các arm MVBench ở cả năm checkpoint đạt 100% parity trong phiên timing. Với scorer xác định dùng cùng chuỗi đầu ra, parity này kéo theo cùng điểm với AR cho các ca đó. Ô điểm để trống khi thiếu kết quả scorer số tuyệt đối. VideoChair và VidHalluc cần dữ liệu dự đoán và scorer cho những arm có lệch token. [Bảng điểm, nguồn và ô chưa khôi phục](tables/campaign_timing_quality.csv).

![F6 · Điểm tác vụ so với AR nếu có scorer, cùng parity và ESR của cả ba arm](figures/F6_campaign.png)

F6 · Điểm tác vụ so với AR nếu có scorer, cùng parity và ESR của cả ba arm. [PDF](figures/F6_campaign.pdf)

## 8. Insight bổ sung · Slot và draft iteration

### S1 · First rejection theo slot

Chưa có trace sinh tự do DSpark cấp vòng/slot cho bốn budget. Replay Full/Cut có 50 video mỗi budget trên lịch anchor AR cố định từ job bổ sung p4-055, p4-056, p4-057, p4-058. Hai quỹ đạo được trình bày riêng.

Ở slot k, survival là số block nhận ít nhất k proposal chia cho số block đủ slot k. Hazard là số từ chối lần đầu ở k chia cho số block đủ slot k và đã nhận k−1 proposal. Trace SDPA dùng cờ hợp lệ để loại vòng bị giới hạn độ dài hoặc EOS. Replay chỉ tính các vị trí có token đích ghi nhận, kể cả block cuối bị cắt.

| Budget | Quỹ đạo | Arm | Video tới slot | Block tới slot | First reject | Hazard |
|---:|---|---|---:|---:|---:|---:|
| 400 | Replay bổ sung | Cut | 50 | 2868 | 1471 | 51.3% |
| 400 | Replay bổ sung | Full | 50 | 2868 | 1439 | 50.2% |
| 3,000 | Replay bổ sung | Cut | 50 | 3132 | 1680 | 53.6% |
| 3,000 | Replay bổ sung | Full | 50 | 3132 | 1592 | 50.8% |
| 13,000 | Replay bổ sung | Cut | 50 | 3281 | 1870 | 57.0% |
| 13,000 | Replay bổ sung | Full | 50 | 3281 | 1780 | 54.3% |
| 25,000 | Replay bổ sung | Cut | 50 | 3270 | 1855 | 56.7% |
| 25,000 | Replay bổ sung | Full | 50 | 3270 | 1753 | 53.6% |

![S1 · First rejection theo slot](figures/S1_campaign_slots.png)

[PDF](figures/S1_campaign_slots.pdf) · [Bảng mọi slot](tables/campaign_slots.csv). Bảng có số block đủ slot, số block trong risk set, số first rejection, survival và Hit@1 của replay. Giá trị hazard để trống khi risk set bằng 0.

### S2 · Tiến trình sinh và attention theo tầng

Summary sweep DSpark giữ τ toàn lượt. Thiếu bộ đếm commit và cờ hợp lệ theo vòng để xác định τ theo vòng hoặc ba phần output.

Capture bổ sung Full/Zero/Cut/Ret75/Ret50/Ret25 giữ attention mass/density theo tầng, vòng và vị trí bắt đầu block. Các dải 0–31, 32–63, 64–95 và 96–127 là vị trí token tuyệt đối. Mỗi forward có trọng số bằng nhau khi gộp trong dải. Bảng kèm số forward, số key/query trung bình và đủ các vùng attention. Chưa xác định được ba phần chuẩn hóa của capture bổ sung vì thiếu độ dài output theo ca. Ở 25K, trong capture Full, mass visual của tầng 3 là 64.0% ở dải đầu và 43.9% ở dải cuối.

![S2 · Draft iteration và attention](figures/S2_campaign_iterations.png)

[PDF](figures/S2_campaign_iterations.pdf) · [Bảng vòng và attention](tables/campaign_iterations.csv).

Lượt timing bổ sung chỉ còn summary cấp nhóm sau khi nén. Các tệp capture bổ sung lưu số forward theo tọa độ nhưng thiếu ID ca theo forward, token commit và cờ EOS/censor. Vì vậy các ô S1/S2 sinh tự do ngoài phạm vi trên, latency từng vòng và speedup theo đoạn chưa có số đo. Các ví dụ từ trace sạch dùng chỉ số phân kỳ và chiều dài sinh. Chưa có đề xuất token ID theo slot kèm nhãn visual và nguồn nhãn để phân tích lỗi theo từ hoặc ghép strata.

### S3 · Text-state

S3 không được kích hoạt trong phạm vi cơ sở. Nguồn lịch sử và phạm vi cũ nằm trong [bản ngày 05/12](bao_cao_20261205.md#8-insight-bổ-sung--slot-draft-iteration-và-text-state).

## 9. Diễn giải tổng hợp

**Đổi giá trị visual và acceptance.** Replay 25K, N=50. JSD 0.3724 bit. ΔHit@1 Cut − Full -1.77 [-2.56, -0.97] điểm %. Xem mục 6. Cut làm giảm Hit@1 trong replay 25K trên cohort này. JSD đo sự dịch chuyển phân phối. Hit@1 đo ích lợi dự đoán token trên quỹ đạo replay.

**Độ dài context và vị trí lỗi.** Full có τ effective ở 13K/25K bằng 0.925×/0.929× so với 400. Trace sinh tự do đủ 0/24 ô. Xem mục 8. Dùng hazard của sinh tự do và hazard replay như hai phép đo riêng.

**Hiệu năng triển khai.** Ở 13K Full trên NVIDIA RTX A4000 (vdflash_fa), τ proposal 0.958, τ effective 1.958, ESR 1.017×, DSR 1.149×. ESR điểm cao nhất 1.017× tại 13K Full. Chưa có CI toàn cohort để xác nhận ESR >1×. Decode chiếm 26.7% thời gian sinh speculative trung bình trong ô này. Xem breakdown ở mục 4 trước khi quy phần chênh lệch cho một thành phần cụ thể.

**Policy và chất lượng.** Parity theo ô held-out 18.0%–100.0%. Có 0/12 ô điểm chất lượng. Xem mục 7. Chỉ chọn policy cho phạm vi đã đo. Các ô thiếu quality hoặc CI giữ trạng thái chưa phân định.

## 10. Giới hạn và kết luận

**Nghiệm thu thực thi.** Đủ 5,200 ca hoặc cặp (0 tái dùng, 5,200 chạy bù), không còn ca thiếu trong manifest. Kết quả áp dụng cho checkpoint, cohort và runtime đã ghi ở từng bảng.

**Nghiệm thu bằng chứng.** Dữ liệu dọn theo summary trước khi dựng báo cáo đã làm mất một số giá trị từng video để tính CI, điểm held-out, trace và hash. Báo cáo giữ INCOMPLETE theo điều kiện §8. Trong 1,600 liên kết theo khóa video/budget/arm có 0 liên kết xác minh đủ input, mask và quỹ đạo ở mức ca. Các bảng timing sạch cung cấp bối cảnh; số đo capture/replay giữ phạm vi riêng.

[Danh sách ô và trường cần khôi phục](tables/campaign_evidence_gaps.csv) · [Audit coverage và checksum nguồn](../../../results/checkpoint_followup_campaign_20261205/final_reports/DSpark_Balanced/coverage_audit.json) · [Timing links theo ca](../../../results/checkpoint_followup_campaign_20261205/final_reports/DSpark_Balanced/timing_links.jsonl)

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

[Manifest ca đã audit](../../../results/checkpoint_followup_campaign_20261205/final_reports/DSpark_Balanced/expected_cases.jsonl) · [Coverage theo ô](tables/campaign_coverage.csv) · [Coverage toàn chiến dịch](../../../results/checkpoint_followup_campaign_20261205/coverage_report.md) · [Log DSpark](../../../results/checkpoint_followup_campaign_20261205/phase-4.log)

### Dựng lại từ repo root

```bash
.venv/bin/python -m scripts.report_checkpoint_coverage
.venv/bin/python -m scripts.report_checkpoint_timing
.venv/bin/python -m scripts.report_checkpoint_mechanisms
.venv/bin/python -m scripts.report_checkpoint_iterations
.venv/bin/python -m scripts.finalize_checkpoint_reports
```
