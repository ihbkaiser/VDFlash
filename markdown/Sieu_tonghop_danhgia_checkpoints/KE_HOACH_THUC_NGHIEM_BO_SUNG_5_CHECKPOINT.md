# Kế hoạch thực nghiệm bổ sung cho năm checkpoint 3B

Mục tiêu là lấp các ô còn thiếu trong năm báo cáo theo template và tạo một bảng so sánh tại 13K/25K cho paper. Kế hoạch bắt đầu từ các ca đã qua audit. Mỗi ca timing hợp lệ đo một lần. Báo cáo của từng checkpoint vẫn phân tích nội tại theo mốc Full và Target AR. [Mục lục báo cáo](README.md) · [Template chẩn đoán](../TEMPLATE_CHAN_DOAN_CHECKPOINT.md) · [Audit tái dùng](../RA_SOAT_TAI_SU_DUNG_CHAN_DOAN_5_CHECKPOINT_20261205.md)

## 1. Ma trận các thực nghiệm còn thiếu

Sweep dùng cùng 50 video tại 400, 3K, 13K và 25K. Khối triển khai chạy trên 50 video ở cả 13K và 25K. Held-out gồm VideoChair 100, VidHalluc 100 và MVBench 500. Retention một phần dùng duy nhất `temporal_spatial`. Capture đầy đủ có sáu arm `Full/Zero/Cut/Ret75/Ret50/Ret25`. Mỗi cặp replay chạy `Full/Cut` trên cùng quỹ đạo Target AR.

| Checkpoint | Sweep VDC50 | Timing Zero | Triển khai 13K/25K | Attention | Replay | Held-out | Lượt quy đổi |
|---|---|---:|---|---|---|---|---:|
| [DFlash Balanced](DFlash_Balanced/bao_cao.md) | 800 · Ret75/50/25/10 | 200 | 200 · Ret10/Cut | 1.200 · cả 6 arm | 100 cặp · 400/13K | 700 · Ret10 | 3.300 |
| [Sparrow-E2](DFlash_Sparrow_E2/bao_cao.md) | Đủ | 200 | Đủ | 600 · Ret75/50/25 | Đủ | Đủ theo phiên gốc | 800 |
| [Visual-10% Self-Distill](DFlash_Visual10_Self_Distill/bao_cao.md) | 1.000 · Full/Ret75/50/25/Cut | 200 | 200 · Full/Cut | 1.200 · cả 6 arm | 200 cặp · cả 4 budget | 1.400 · Full/Cut | 4.400 |
| [Sparrow-Smatched](DFlash_Sparrow_Smatched/bao_cao.md) | Đủ | 200 | Đủ | 600 · Ret75/50/25 | Đủ | Đủ theo phiên gốc | 800 |
| [DSpark Balanced](DSpark_Balanced/bao_cao.md) | 1.200 · cả 6 arm | 200 | 300 · Full/Ret10/Cut | 1.200 · cả 6 arm | 200 cặp · cả 4 budget | 2.100 · Full/Ret10/Cut | 5.400 |
| **Tổng** | **3.000** | **1.000** | **700** | **4.800** | **500 cặp** | **4.200** | **14.700** |

Quy đổi một ca timing hoặc capture thành một lượt và một cặp replay thành hai nhánh draft. Manifest có **14.200 dòng ca/cặp**, tương đương **8.900 ca timing speculative + 4.800 capture + 1.000 nhánh replay**. Số này dùng để phân bổ công việc. Giờ GPU phụ thuộc nhóm, budget, backend và I/O. [Manifest gốc theo sample ID](../../results/checkpoint_diagnostics_reuse_20261205/candidate_gap_manifest.jsonl) · [Coverage theo nhóm](../../results/checkpoint_diagnostics_reuse_20261205/coverage.csv)

## 2. Thứ tự thực hiện

| Đợt | Phạm vi | Timing speculative | Capture | Cặp replay | AR timing dự trù |
|---|---|---:|---:|---:|---:|
| **0 · Audit CPU** | Khôi phục nguồn cũ, dựng các panel còn thiếu từ trace, khóa cấu hình và manifest chạy bù | 0 | 0 | 0 | 0 |
| **1 · Bảng paper 13K/25K** | Full/Ret10/Cut của bốn DFlash. Điền các ô thiếu trên SDPA và FA | 700 | 0 | 0 | 200 |
| **2 · VDC và cơ chế DFlash** | Sweep còn lại 1.500 ca, Zero 800 ca, attention đúng selector và replay còn thiếu của bốn DFlash | 2.300 | 3.600 | 300 | 200 |
| **3 · Held-out DFlash** | Balanced Ret10, Self-Distill Full/Cut trên ba tập | 2.100 | 0 | 0 | 700 |
| **4 · DSpark** | Pilot backend riêng rồi hoàn thiện sweep/Zero, triển khai, attention, replay và held-out theo ma trận đã khóa | 3.800 | 1.200 | 200 | 1.000 |
| **Tổng phương án cơ sở** | | **8.900** | **4.800** | **500** | **2.100** |

Cột AR timing là mức dự trù khi gom được các arm tương thích. Cách chia job hiện tại tách Zero khỏi sweep, nên dự kiến **2.500 lượt AR timing** trước các khoản phát sinh, gồm 200 / 400 / 700 / 1.200 lượt ở Đợt 1 / 2 / 3 / 4. Mốc 2.100 áp dụng khi mỗi đợt giữ một lượt AR cho mỗi input × backend trong cùng phiên ghép cặp và gom các arm tương thích. Con số **2.100** giữ Đợt 1 và Đợt 2 là hai phiên. Nếu gộp SDPA 13K/25K của hai đợt vào cùng block, có thể dùng chung 100 lượt AR. Nếu tách Zero, chia các arm của cùng mẫu qua nhiều GPU hoặc khởi động lại phiên giữa các arm, tính lại số block AR. AR phát sinh bên trong capture/replay, warm-up và ca pilot không tái dùng được tính riêng. [Kế hoạch GPU chung](../KE_HOACH_GPU_CHAN_DOAN_CHECKPOINT.md)

### Đợt 0 · Thu lại tối đa từ artifact

- **Balanced.** Tìm journal attention H200 và replay Full/Cut lịch sử. Xác minh checkpoint, 50 ID, budget, selector, hash input và chế độ sinh. Replay với giới hạn 256 token giữ phạm vi lịch sử. Chỉ trừ ca khỏi manifest khi đúng protocol đã khóa. [Báo cáo Balanced](DFlash_Balanced/bao_cao.md)
- **E2 và Smatched.** Dùng trace đã có để hoàn thiện S1/S2, tính risk set replay từ raw slot nếu đủ trường. Đọc attention shard để dựng mass/density theo đoạn sinh khi có mapping vòng và vùng key. Giữ kết quả Full/Zero/Cut ở phiên capture gốc. Hai Sparrow có hash AR khớp 200/200 giữa capture và replay, còn sweep sạch cho quỹ đạo khác ở đa số ca. Kiểm tra ghép từng ca trước khi liên kết cơ chế với timing. [Audit attention](../../results/checkpoint_diagnostics_reuse_20261205/attention_audit.csv) · [Audit replay](../../results/checkpoint_diagnostics_reuse_20261205/replay_audit.csv)
- **Self-Distill.** Giữ 100 cặp replay Ret10 với teacher ở phạm vi lịch sử. Ma trận Full/Cut của chính student cần thu theo manifest. [Báo cáo Self-Distill](DFlash_Visual10_Self_Distill/bao_cao.md)
- **DSpark.** Tìm kết quả theo mẫu của đợt A100 với N=15. Kiểm tra từng ca trước khi dùng lại. Khi raw được khôi phục, các ca sai GPU/backend, selector hoặc cohort vẫn có giá trị trong bảng lịch sử của chúng. [Báo cáo DSpark](DSpark_Balanced/bao_cao.md)

Đầu ra Đợt 0 gồm manifest đã khử trùng, danh sách trường trace còn thiếu, bảng audit thích ứng runner và lệnh cho từng shard. Gắn mỗi ca với nhóm báo cáo và hình dùng nó. Với trường có thể tính từ raw, dựng lại trên CPU ngay. Với trường cần instrumentation, gộp vào ca chạy bù cùng điều kiện trước khi dự toán pass riêng.

### Đợt 1 · Khóa cách so sánh tốc độ trước khi chạy

| Cách dùng trong paper | SDPA | FA | Spec cần chạy | AR timing |
|---|---|---|---:|---:|
| **Lấp ô theo phiên gốc** | Balanced Ret10, Self-Distill Full/Cut | Balanced Ret10/Cut, Self-Distill Full/Cut | **700** | **200** |
| **So Ret10 cùng phiên** | 300 ca SDPA như trên | 400 ca Ret10 của cả bốn checkpoint và 300 ca FA còn thiếu khác Ret10 | **1.000** | **200** |
| **So cả ba arm cùng phiên FA** | 300 ca SDPA như trên | 1.200 ca Full/Ret10/Cut của cả bốn checkpoint | **1.500** | **200** |

Ba dòng là ba phạm vi thay thế cho Đợt 1. Ví dụ phương án Ret10 dùng 400 ca Ret10 FA, trong đó 100 Balanced Ret10 đã nằm trong 700 ca thiếu. Phần tăng thêm là 300 ca của ba checkpoint còn lại. Chọn phương án **700** để lấp các ô theo provenance hiện tại. Nếu bảng chính kết luận chênh lệch speedup giữa các checkpoint tại Ret10, chọn phương án **1.000** và chỉ dùng block đo mới cho hàng đối đầu đó. [Manifest 700 ca](../../results/checkpoint_diagnostics_reuse_20261205/paper_13k_25k_gap_manifest.jsonl)

**Câu hỏi và tiêu chí báo cáo.** Mốc là Qwen2.5-VL-3B-Instruct greedy AR cùng mỗi block. ESR là chỉ số tốc độ chính, DSR và hai τ dùng để giải thích chênh lệch. Một ô xác nhận nhanh hơn AR khi cận dưới CI 95% của ESR vượt 1×. So Ret10 giữa checkpoint trên cùng input, phiên, GPU và backend, từ hiệu số ghép theo video. Điểm chất lượng, parity, độ dài sinh, Draft KV và latency theo thành phần là các chỉ số đi kèm. Giữ số đo của các arm chậm hơn AR. [Định nghĩa metric và scorecard](../TEMPLATE_CHAN_DOAN_CHECKPOINT.md#3-đo-tau-speedup-và-xuất-bảng-kết-quả)

### Đợt 2 · Hoàn thiện sweep, Zero và cơ chế

1. **Timing.** Nhóm theo video × budget × backend. Gộp Zero với sweep nếu đường inference Zero giữ chính xác vị trí visual, kiểm tra được mask, và timer dùng chung contract. Thu bộ đếm nhẹ theo round và slot ở từng ca sweep còn thiếu để dựng S1/S2.
2. **Attention.** E2/Smatched chỉ làm lại Ret75/50/25 với `temporal_spatial`. Balanced/Self-Distill thu các ca còn thiếu sau Đợt 0. Kiểm tra hash danh sách vị trí được giữ, layer, vùng key, số key/query và tiến trình output. Thu mass/density và thống kê theo đoạn trong cùng lượt capture.
3. **Replay.** Balanced còn 400 và 13K. Self-Distill còn cả bốn budget. Với mỗi video, chạy Full/Cut trên cùng output IDs và lịch anchor đã kiểm. Lưu JSD, top-1 changed, Hit@1, survival, first-rejection hazard và risk set.
4. **S1/S2.** Dựng hai nhánh từ trace đã thu. Chỉ lập pass bổ sung trên tập ID thiếu trường nếu CPU không thể phục hồi và panel cần trường đó. Kiểm token commit, valid rounds, EOS/censor và mẫu số hazard trước khi công bố.

Timing sạch cấp báo cáo giữ AR/spec cùng phiên. Với capture hoặc replay trên quỹ đạo/backend khác, gắn provenance riêng. Liên kết ca sạch với ca cơ chế sau khi kiểm input, mask, output và acceptance trace hoặc hash quỹ đạo phù hợp. Capture instrumented ghi latency để dự toán tài nguyên. [GPU plan và cách nối dữ liệu](../KE_HOACH_GPU_CHAN_DOAN_CHECKPOINT.md#3-chạy-theo-thứ-tự-và-dùng-lại-dữ-liệu)

### Đợt 3 · Bổ sung held-out DFlash

Chạy Balanced Ret10 và Self-Distill Full/Cut trên cùng ba tập của báo cáo hiện có, với held-out SDPA. Chấm ROUGE-L và object recall trên VideoChair, accuracy trên VidHalluc và MVBench. Tái dùng cùng output cho chất lượng, parity, độ dài và timing. Ghi số mẫu có vòng verify hợp lệ cho hai τ.

VidHalluc của E2 và Smatched có 90/100 AR hash trùng và hai loại GPU. Nếu paper cần speedup đối đầu giữa hai Sparrow trên bộ này, tạo block riêng cho đúng các arm được đưa vào bảng. Phủ Full/Ret10/Cut của hai checkpoint cần 600 timing speculative và 100 AR trong một phiên, ngoài ma trận cơ sở. [Audit AR theo phiên](../../results/checkpoint_diagnostics_reuse_20261205/ar_cross_run_agreement.csv)

### Đợt 4 · DSpark

Pilot trên backend DSpark đã xác minh với **400 và 25K** trước. Kiểm tra VRAM, checkpoint/config, trace vòng/slot, mask Zero, capture và replay. Nếu paper cần đối chứng sớm, chạy trước **300 ca** tại 13K/25K × Full/Ret10/Cut × 50 video trên cấu hình đích. Tái dùng các ca đó trong Đợt 4 khi toàn bộ khóa ca khớp. Nếu cấu hình triển khai DSpark trùng sweep, khử trùng tối đa 300 ca speculative và 100 AR tương ứng. Giữ kết quả N=15 A100 ở phạm vi lịch sử. [Runner capture DSpark](../../src/analyze/Validate_Sparrow_hypothesises/run_dspark_visualcut_attention.py) · [Bảng DSpark lưu trữ](DSpark_Balanced/tables/dspark_archived_summary.csv)

## 3. Chuẩn bị, pilot và vận hành

| Mốc | Kiểm tra | Đầu ra để chuyển bước |
|---|---|---|
| **Preflight CPU** | Khóa checkpoint/config SHA, revision target, 50 video dùng chung, hash ba held-out manifest, calibration, cách chọn frame và giới hạn sinh. Xác minh runner nhận các arm và sample ID cần chạy. | `run_config.json`, `expected_cases.jsonl` và bản kiểm tra trùng ca |
| **Smoke GPU** | Dùng hai ID trong cohort ở 400 và 25K cho đường chạy thay đổi, tối thiểu một ca cho từng loại capture/replay hoặc held-out trong phạm vi đợt. Kiểm tra mask, timer, AR pairing, trace, output schema và resume. | Log smoke, hash input/output và số vòng hợp lệ |
| **Pilot GPU** | Dùng năm video VDC cố định trong mỗi nhóm cần chạy và năm mẫu mỗi held-out khi tới Đợt 3/4. Đo runtime theo budget/backend, peak VRAM, I/O, dung lượng ghi theo ca, peak dung lượng khi phân tích và AR phát sinh. Dựng bảng/hình pilot. | Dự toán giờ GPU và dung lượng cho danh sách shard. Các ca hợp lệ khớp protocol vào kết quả chính |
| **Chạy phần còn thiếu** | Một workload timing mỗi GPU tại một thời điểm. Shard theo video. AR và các arm ghép cặp cùng phiên và thiết bị. | Journal, logs, raw kết quả, phase manifest cập nhật |
| **Nghiệm thu CPU** | Kiểm tra số ca, khóa duy nhất, hash, coverage, CI, quality/parity, risk set, số vòng và liên kết timing. Chạy bù đúng fragment còn thiếu hoặc invalid. | Bảng/hình và năm báo cáo đã cập nhật theo độ phủ |

Ở preflight, kiểm tra đường Zero timing sạch, selector của capture, đường nạp AR IDs của replay và khả năng đo DSpark. Runner cũ có thể cần điều chỉnh để làm đúng protocol. Số ca trong bảng là khối lượng mục tiêu, giờ GPU lấy từ pilot bằng `Σ(số đơn vị × thời gian pilot theo nhóm/budget/backend) / 3600`, cộng model load, I/O, warm-up và lượt bù. [Runner timing](../../src/analyze/Validate_Sparrow_hypothesises/run_visual10_paired_eval.py) · [Runner attention](../../src/analyze/Validate_Sparrow_hypothesises/run_dflash_visualcut_attention.py) · [Runner replay](../../src/analyze/Validate_Sparrow_hypothesises/run_dflash_distribution_replay.py)

### 3.1. Quản lý dung lượng khi chạy từng đợt

**Trước khi chạy.** Dùng `df -h` trên filesystem đích và `du -sh` trên thư mục artifact. Dự toán chỗ trống cho shard sắp chạy, log, peak file trung gian phân tích và thời gian bản gốc cùng tồn tại với bản nén. Tính cả dung lượng tải, giải nén checkpoint nếu cần. Khi chạy hai GPU cùng lúc, cộng mức sử dụng đĩa của cả hai. `/tmp` trên máy hiện tại dùng cùng filesystem với repo. Nếu chưa đủ chỗ, giảm kích thước shard hoặc dùng ổ đích đủ dung lượng.

**Trong khi chạy.** Đo dung lượng thực sau pilot theo checkpoint, budget và loại artifact. Dùng `summary_exact` cho attention khi pilot xác nhận đủ layer, vùng key, số key/query và chỉ số vòng để dựng F3/S2. Ưu tiên xử lý từng checkpoint hoặc budget. Nếu analyzer cần xuất `attention_forward_summaries.jsonl`, dựng bảng cấp video/layer/đoạn sinh và hình trước khi nén file xuất đó. `summary_exact` giảm kích thước shard nhưng analyzer hiện tại vẫn tạo JSONL chi tiết theo forward. [Runner attention](../../src/analyze/Validate_Sparrow_hypothesises/run_dflash_visualcut_attention.py#L735) · [Analyzer attention](../../src/analyze/Validate_Sparrow_hypothesises/analyze_dflash_visualcut_attention.py#L330)

**Lưu báo cáo gọn sau khi nghiệm thu đầu ra phân tích.** Thực hiện theo job. Chỉ compact sau khi audit đủ ca, file nguồn đã đóng, lấy được khóa job, và bảng nguồn giữ lại đã dựng lại được CI, tính điểm, timing links và các panel cần xuất. Audit coverage xác nhận đã chạy đủ ca. Nghiệm thu báo cáo cần kiểm thêm các trường dùng khi phân tích.

1. **Giữ báo cáo đủ dùng.** Lưu `summary.json`, `run_config.json`, `audit_receipt.json`, log phase và các bảng tổng hợp cần cho τ, speedup, quality, attention theo layer/iteration/vị trí, replay theo slot. Attention tạo `attention_round_position_summary.csv` trước khi bỏ trace forward chi tiết.
2. **Bỏ kết quả thô đã nghiệm thu.** Xóa `samples.jsonl` của timing/held-out, thư mục `tasks/` và JSONL forward lớn của attention, cùng thư mục `pairs/` của replay sau khi các bảng summary đã được tạo. Receipt cập nhật danh sách nguồn còn giữ; `cleanup_manifest.json` ghi số file và byte đã bỏ.
3. **Xác nhận.** Kiểm tra `job_complete` vẫn đạt từ nguồn summary, ghi dung lượng thu hồi và `df -h`. Nếu compact thất bại hoặc thiếu summary thì giữ raw và báo lỗi.

| Loại dữ liệu | Quy tắc sau mỗi đợt |
|---|---|
| Timing và held-out | Giữ `summary.json`, cấu hình, receipt, log và bảng gọn theo video × arm. Bảng cần giữ bốn metric, cặp thời gian AR/spec và breakdown, parity, điểm đã tính, hash input/output và trace vòng/slot ở các ô sweep. Xóa text/output dài sau khi kiểm scorer và dựng lại CI, S1/S2. |
| Attention | Giữ audit, CSV summary/contrast, bảng gọn video × layer × progress, số query/key hợp lệ và hash cần ghép timing. Dựng lại F3/S2 và CI theo video trước khi xóa shard và JSONL forward. |
| Replay | Giữ summary, sample means, risk set theo video × slot và hash input/AR/anchor theo cặp. Kiểm F5 và timing links trước khi xóa cặp replay thô. |
| File tạm và bản retry | Kiểm đường dẫn, khóa ca và tiến trình đang dùng trước khi dọn. Chỉ bỏ file tạm, bản trùng đã xác minh hoặc artifact lỗi đã có ca thay thế hợp lệ. Giữ log lỗi cùng manifest. |
| Bản checkpoint tải hoặc giải nén tạm | Chỉ dọn sau khi toàn bộ nhóm dùng checkpoint đã kết thúc và nguồn khôi phục cùng checksum đã được xác minh. |

**Sau khi dọn.** Xác nhận summary, receipt và compact attention table còn đọc được. Lưu manifest compact cùng report tổng hợp; không giữ bản raw local theo mặc định. [Compactor](../../scripts/compact_checkpoint_followup.py) · [Quy trình lưu artifact và dọn checkpoint](../../WORKFLOW_NOTES.md#4-quản-lý-dung-lượng-và-xóa-checkpoint)

**Bài học từ chiến dịch 05–07/12.** Profile `summary_only` đã giữ đủ bằng chứng nghiệm thu 58 job và thống kê điểm trung bình. Profile này thiếu dữ liệu từng mẫu để dựng lại một số CI, điểm held-out, trace vòng/slot và hash của ca mới. Dùng profile này cho báo cáo đã kiểm đủ bảng nguồn theo hàng trên. [Coverage đã audit](../../results/checkpoint_followup_campaign_20261205/coverage_report.md)

#### Hai file Sparrow đã dọn

| Bản xuất attention | Trước nén | Sau nén | Dung lượng thu hồi | SHA-256 của dữ liệu giải nén |
|---|---:|---:|---:|---|
| [E2](../../results/sparrow_e2_3b_eval_20261204/visualcut_attention/analysis/attention_forward_summaries.jsonl.zst) | 7,20 GiB | 2,92 GiB | 4,27 GiB | `7ce40db4238424a2b01bd74f7d604310b91487797af9fae209ccde5ca45b9f2c` |
| [Smatched](../../results/sparrow_smatched_3b_eval_20261204/visualcut_attention/analysis/attention_forward_summaries.jsonl.zst) | 7,56 GiB | 2,98 GiB | 4,58 GiB | `396d6aa92c49fc60e6bfbb8735135b973f6304bebb9732b367cad3653de9a20b` |

Hai bản nén giải nén ra đúng SHA-256 và số byte gốc. Tổng thu hồi **8,85 GiB**, nâng dung lượng trống từ **17,69 GiB lên 26,54 GiB** tại thời điểm kiểm tra. Muốn khôi phục `.jsonl`, chạy `zstd -d --keep <file.jsonl.zst>` khi filesystem đủ chỗ. Khôi phục từng file khi cần xây lại F3.

## 4. Phạm vi và nghiệm thu cuối

- Giữ bốn metric `τ_proposal`, `τ_effective`, ESR, DSR cho mỗi nhóm. Bootstrap 2.000 lần theo video, seed `20261204`, CI 95%. Dùng `Cut − Full`, `Ret10 − Full`, `Ret10 − Cut` trên đúng mẫu ghép. Biên Cut của scorecard là −0,05 token/vòng theo template. Chất lượng báo theo estimate/CI và exact parity.
- Điền từng phần vào năm báo cáo sau khi audit. Lưu `coverage_audit.json`, `timing_links.jsonl`, bảng nguồn và file hình F1–F6, S1–S2. Raw, log và kết quả chi tiết lưu dưới `results/` và liên kết từ từng báo cáo. Báo riêng ô thiếu, ô N/A theo semantics và các ca lưu trữ.
- Phạm vi cơ sở giữ held-out DFlash trên SDPA và cơ chế trên backend/trajectory đã audit. S3 text-state, timing VidHalluc đối đầu, held-out FA và các pass bắt buộc cùng trajectory có manifest riêng khi được kích hoạt.
- Báo cáo chỉ chuyển sang `COMPLETE` khi ô bắt buộc trong phạm vi đã khóa có evidence hợp lệ và số liệu khớp bảng/hình. [Điều kiện hoàn tất của template](../TEMPLATE_CHAN_DOAN_CHECKPOINT.md#8-điều-kiện-hoàn-tất)

### Đối chiếu sau khi dựng báo cáo ngày 07/12

Đã nghiệm thu đủ 58 job chạy bù và đủ 26.000 ca/cặp khi cộng nguồn tái dùng. Báo cáo từng checkpoint có bảng độ phủ, timing links và bảng liệt kê bằng chứng còn thiếu. [Chỉ mục năm báo cáo](README.md)

| Bằng chứng cần khôi phục để đạt §8 | Phạm vi ảnh hưởng | Dữ liệu cần giữ nếu phải bổ sung lại |
|---|---:|---|
| CI timing toàn cohort | 28 job timing trong đợt bổ sung · 8.900 ca | Metric AR/spec gọn theo video và arm. Giữ CI trên tập parity riêng với CI toàn cohort. |
| Điểm held-out và quality delta | 6 job held-out · 4.200 ca, nằm trong 28 job timing | Parser/scorer, điểm AR và spec ghép theo video. Parity vẫn đọc được từ nguồn đã dọn. |
| S1/S2 sinh tự do ở ô sweep còn thiếu | 10 job sweep · 3.000 ca, nằm trong 28 job timing | Trace vòng hợp lệ, số proposal, prefix, token commit, censor/EOS và độ dài output. |
| CI theo video × layer × progress cho attention chạy bù | 20 job capture · 4.800 ca | Bảng gọn theo video, layer, tiến trình và denominator. Tái dùng bảng pooled hiện có cho điểm trung bình. |
| Liên kết capture/replay với timing ở mức ca | 8.000 khóa liên kết, có thể gộp bước thu với các job trên | Hash input, visual mask và target AR/output dùng đúng cohort và protocol. Ca có AR hash khác cần phép đo sạch ghép cùng quỹ đạo. |

Chỉ chạy bù nơi thiếu trường bắt buộc sau khi rà các bản sao và log còn lưu. Có thể thu timing, quality và trace trong cùng một pass nếu không làm thay đổi phép đo timing. Các thống kê tổng hợp và hình hiện có vẫn tái tạo được từ nguồn đã audit.

## 5. Đường chạy bổ sung đã triển khai

Từ repo root với Python của môi trường inference, lập danh sách job trên CPU bằng lệnh sau. Mỗi job timing chỉ chứa các sample có cùng tập arm cần chạy, để AR dùng chung cho đúng các arm trong cùng phiên.

```bash
audit_dir=results/checkpoint_diagnostics_reuse_20261205
python -m scripts.plan_checkpoint_followup \
  --gaps "$audit_dir/candidate_gap_manifest.jsonl" \
  --priority "$audit_dir/paper_13k_25k_gap_manifest.jsonl"
```

Để kiểm thử một job timing nhỏ, dùng cùng hai tham số manifest và thêm `--run-job <job_id> --smoke-samples 2 --config configs/checkpoint_followup/timing.json --output-root <results_dir> --device cuda:0`. Smoke ghi vào thư mục riêng. Khi chạy job đầy đủ sau pilot, bỏ `--smoke-samples`. Runner kiểm tra ID có trong cohort gốc và ghi danh sách ID vào run contract để resume.

### Chạy theo đợt sau smoke và theo dõi tiến độ

- Dùng hai tham số manifest ở trên. Thêm `--run-phase 1`, `2`, `3` hoặc `4` cùng `--config`, `--output-root` và `--device cuda:0`. Thêm `--secondary-device cuda:1` để chia tải cả bốn đợt. Các job 25K và timing 13K ở GPU chính; các job khác được phân phối sang GPU phụ. Trước phase 4, smoke DSpark trên GPU phụ ở 13K và held-out để xác nhận bộ nhớ và đường chạy.
- Nếu pilot xác định mức chỗ trống tối thiểu cho các job, truyền `--min-free-gib` với số GiB đã chốt. Mỗi job tự chạy bước audit và ghi `audit_receipt.json`. Resume cùng output root và cùng cấu hình bỏ qua job đã audit nếu bảng nguồn còn truy cập được.
- Dùng `--status --output-root <results_dir>` để theo dõi job hoàn thành. Dùng `--write-report <report.md> --output-root <results_dir>` để tổng hợp tiến độ theo từng checkpoint và nối về audit/bảng nguồn. Lượt smoke nằm trong thư mục riêng và chỉ phục vụ kiểm thử. Việc nhập kết quả bổ sung đã nghiệm thu vào năm báo cáo chính là bước tổng hợp cuối.
- Attention xuất thống kê từng forward dạng `.jsonl.gz` trực tiếp và audit hash shard. Replay xuất thêm `slot_risk_by_sample.csv` để tính risk set theo sample. Timing khóa tập sample ID trong run contract. [Bộ lập job](../../scripts/plan_checkpoint_followup.py) · [Audit job](../../scripts/audit_checkpoint_followup.py) · [Cấu hình timing](../../configs/checkpoint_followup/timing.json)

### Phạm vi đã kiểm thử và việc còn trước full run

| Đường chạy | Kết quả kiểm thử |
|---|---|
| Timing DFlash | Smoke FA 25K trên RTX 3090. Đã đo một video với bốn arm Balanced/Self-Distill và ghép đúng một AR. |
| Zero | Smoke 25K trên RTX 3090 cho cả bốn DFlash. Mỗi arm giữ đủ vị trí visual và có đủ timer sạch. |
| Attention | Smoke E2 Ret75/50/25 tại 400 trên A4000 và tại 25K trên 3090. Ba ca ở mỗi budget đủ shard và audit. Các ca 25K lệch exact greedy output và được giữ với cờ mismatch về output. |
| Replay | Smoke Self-Distill 400 và Balanced 13K trên A4000. Cả hai cặp Full/Cut qua audit, xuất được bảng phân phối. |
| Held-out | Smoke một mẫu của từng VideoChair, VidHalluc và MVBench trên A4000 với Balanced Ret10 và Self-Distill Full/Cut. Cả ba job qua audit. |
| DSpark | Có đường gọi timing/attention/replay khi cung cấp config `DSpark`. CPU test đã đối chiếu argmax của replay Markov với proposal native. Cần checkpoint Phase 2 Balanced local hoặc trên ổ khác, rồi smoke 400/25K với trọng số thật và khóa `deployment_backend` trước khi mở Đợt 4. |

Artifact thử nằm ở `results/checkpoint_followup_validation_20261205/`. Resume smoke FA 25K báo `cached=1, remaining=0`, SHA-256 của journal timing giữ nguyên. Khi thêm DSpark, cấu hình `models.DSpark.config` theo [draft config Balanced](../../configs/dspark_configs/balanced.json), `models.DSpark.checkpoint` theo tệp Phase 2 step 6372 đã xác minh, và `models.DSpark.deployment_backend` theo kết quả pilot. Toàn bộ ma trận chính vẫn còn theo bảng §1. Các kết quả trên xác minh đường chạy trên mẫu nhỏ và cho thấy phạm vi cần pilot thêm trước khi tuyên bố toàn bộ campaign sẵn sàng.
