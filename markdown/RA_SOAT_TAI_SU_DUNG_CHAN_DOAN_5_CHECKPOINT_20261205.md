# Rà soát dữ liệu chẩn đoán của năm checkpoint 3B

Đợt rà soát áp dụng [template chẩn đoán](TEMPLATE_CHAN_DOAN_CHECKPOINT.md) cho DFlash Balanced Phase 2, Sparrow-E2 Phase 2, Visual-10% Self-Distill, Sparrow-Smatched Phase 2 và DSpark Balanced Phase 2. Số liệu bên dưới được thu lại từ artifact gốc và báo cáo đã lưu. Mỗi ca timing được giữ cùng lượt Target AR của chính nó. Các báo cáo gốc vẫn là nguồn provenance của từng phiên.

## 1. Kết quả thu lại

| Checkpoint | Sweep SDPA / 1.200 | Zero timing / 200 | Triển khai / 300 | Held-out / 2.100 | Capture đúng can thiệp / 1.200 | Replay Full/Cut / 200 cặp |
|---|---:|---:|---:|---:|---:|---:|
| DFlash Balanced | 400 | 0 | 100 | 1.400 | 0 | 100 |
| DFlash Sparrow-E2 | 1.200 | 0 | 300 | 2.100 | 600 | 200 |
| DFlash Visual-10% Self-Distill | 200 | 0 | 100 | 700 | 0 | 0 |
| DFlash Sparrow-Smatched | 1.200 | 0 | 300 | 2.100 | 600 | 200 |
| DSpark Balanced | 0 | 0 | 0 | 0 | 0 | 0 |

Bốn checkpoint DFlash có **10.100 ca timing gốc** với timer AR/spec cho cả ESR và DSR. Bộ thống kê tính lại hai speedup theo từng mẫu, lấy trung bình theo mẫu và bootstrap 2.000 lần theo video. Hai tau giữ quy tắc valid rounds của runner. Ca sinh quá ngắn để có vòng hợp lệ vẫn có timing, điểm tác vụ và parity. Tau của ca đó để trống và bảng ghi riêng số mẫu có tau. Dữ liệu tháng 11 có thêm **3.700 dòng từ phiên cũ**, bao gồm các điều kiện trùng với tháng 12. Chúng được giữ riêng để đối chiếu tau, ESR gốc và chất lượng. Raw tháng 11 thiếu timer decode AR, nên DSR để trống. [Số liệu tổng hợp](../results/checkpoint_diagnostics_reuse_20261205/metrics_summary.csv) · [Số liệu theo mẫu](../results/checkpoint_diagnostics_reuse_20261205/retained_metrics_by_sample.jsonl) · [Chất lượng held-out tính lại](../results/checkpoint_diagnostics_reuse_20261205/heldout_quality_summary.csv)

- **Balanced.** Tái dùng `Full/Cut` trên cả bốn budget SDPA, `Full` trên cả hai ô FA và `Full/Cut` trên cả ba held-out từ campaign E2. Bản tháng 11 có `Ret10` trên 200 ca VDC và 700 ca held-out, dùng được cho phân tích cũ. Thu được 100 cặp replay Full/Cut tại 3K và 25K từ cache adaptive-retention. Báo cáo H200 nêu đủ 1.200 ca attention và báo cáo replay cũ nêu đủ 200 cặp. Với hai phần này, dùng kết luận đã xuất bản dưới nhãn phiên gốc và ưu tiên khôi phục raw trước khi thu lại những ca còn thiếu. [Attention H200](Baocao_DFlash_4Config_20261029/bao_cao_dflash_3layer_balanced_1_9_17_25_33.md) · [Balanced replay cũ](DFlash_VisualCut_Distribution_20261102/final_report.md)
- **Self-Distill.** Tái dùng `Ret10` trên cả 4 budget SDPA, 2 budget FA và ba held-out từ campaign E2. Bản tháng 11 có thêm `Full` ở 400/3K với tau và ESR gốc. Đã kiểm tra 100 artifact replay tháng 11 theo schema F0/S0/C0/S-Distill. Student ở 10% visual trong cả 100 cặp, nên chúng hỗ trợ so sánh với teacher Balanced và chỉ tiêu phân phối ở Ret10. Ma trận `Full/Cut` của chính student vẫn còn thiếu. [Báo cáo Self-Distill](DFlash_Visual10_SelfDistillation_20261103/bao_cao_danh_gia_visual10_selfdistillation.md) · [Audit 100 cặp replay tháng 11](../results/checkpoint_diagnostics_reuse_20261205/selfdistill_legacy_replay_audit.csv)
- **E2 và Smatched.** Tái dùng toàn bộ sweep, FA và held-out theo từng phiên, bỏ arm `Ret10_prefix` ở sweep. Dựng lại panel hazard của S1 và panel tiến trình của S2 từ các mảng prefix được chấp nhận, proposal capacity và số token commit theo vòng, đủ sáu arm trên cả bốn budget. Đã kiểm tổng token commit của trace cộng seed token đầu bằng độ dài output. S1/S2 hiện cho risk set, hazard, survival và tiến trình sinh. Các log gọn thiếu token ID từng slot, nhãn EOS và timing từng vòng; chỉ cần thu thêm các trường này ở ca minh họa hoặc phân tích thật sự cần chúng. [Bảng draft slot](../results/checkpoint_diagnostics_reuse_20261205/draft_slot.csv) · [Bảng draft iteration](../results/checkpoint_diagnostics_reuse_20261205/draft_iteration.csv) · [Hình S1](../results/checkpoint_diagnostics_reuse_20261205/draft_slot.pdf) · [Hình S2](../results/checkpoint_diagnostics_reuse_20261205/draft_iteration.pdf)
- **DSpark.** Đã gom 12 ô tau hiệu dụng, ESR và DSR có CI từ báo cáo N=15 trên A100. Báo cáo ghi 360/360 ca attention hợp lệ và exact greedy parity 42/360. Journal, timing theo mẫu và shard attention gốc chưa thấy trong workspace hoặc các kết quả tìm trên Drive. Các số này dùng kèm đúng N=15, GPU và backend gốc. Chỉ khấu trừ ca vào template sau khi có raw và xác minh đúng ID, selector và provenance. [Bảng DSpark thu lại](../results/checkpoint_diagnostics_reuse_20261205/dspark_archived_summary.csv) · [Báo cáo DSpark](Baocao_DSpark_20261103/bao_cao_dspark_visualcut.md)

## 2. Điều kiện nối số liệu

**Attention và replay.** Mỗi Sparrow có 1.200 ca attention đã qua audit gốc. Toàn bộ 600 ca partial mỗi checkpoint giữ các vị trí visual đầu tiên theo `prefix`. Vì thế, giữ 600 ca `Full/Zero/Cut` mỗi checkpoint cho phân tích attention trên backend capture, và giữ các ca partial cho hình lịch sử. Khi cần vẽ partial theo chuẩn mới, chỉ cần thay ba nhánh `Ret75/Ret50/Ret25` bằng capture `temporal_spatial`. Capture dùng draft `eager` và bỏ lượt timing sạch; số thời gian trong capture thuộc lượt instrumented. Cả hai Sparrow có **200/200 hash Target AR khớp giữa replay và attention**. So với sweep SDPA, chỉ **15/200 hash AR** khớp và chỉ **12/200 hash speculative** khớp mỗi arm Full/Cut trên mỗi checkpoint. Báo số cơ chế trên phiên capture/replay và số tốc độ trên phiên clean. Khi paper cần gắn chúng ở cấp trajectory, đưa các ca chưa đủ bằng chứng vào pilot ghép lại trước khi lên lịch bổ sung. [Audit attention](../results/checkpoint_diagnostics_reuse_20261205/attention_audit.csv) · [Audit replay](../results/checkpoint_diagnostics_reuse_20261205/replay_audit.csv)

**Timing và chất lượng.** VDC, VideoChair và MVBench của hai Sparrow có cùng cohort, hash AR và GPU theo từng ô. Các ESR/DSR vẫn tính từ AR cùng phiên và ghi phiên đo. VidHalluc có 90/100 hash AR khớp, với E2 trên A4000 và Smatched trên 3090. Bảng chất lượng có thể trích mẫu giao để phân tích độ nhạy và ghi rõ N=90. Nếu paper cần một hàng speedup VidHalluc đối đầu đủ 100 mẫu, gom các arm định dùng vào cùng phiên đo; ghép lại riêng 10 output lệch chỉ xử lý khác biệt quỹ đạo, còn khác GPU cần xử lý ở cấp phiên timing. Phương án tiết kiệm giữ `sdpa` là backend chung cho held-out DFlash và `vdflash_fa` cho bảng triển khai VDC 13K/25K. Nếu paper cần held-out FA, lập manifest riêng cho đúng các arm cần công bố. [So khớp AR theo phiên](../results/checkpoint_diagnostics_reuse_20261205/ar_cross_run_agreement.csv) · [10 ID lệch](../results/checkpoint_diagnostics_reuse_20261205/vidhalluc_ar_mismatches.csv)

## 3. Chạy bù theo giá trị dẫn chứng

**Ưu tiên bảng paper 13K/25K.** Nếu dùng các timing AR/spec đã ghép trong từng phiên cũ, chỉ còn **700 ca speculative** để đủ `Full/Ret10/Cut` cho bốn DFlash tại 13K/25K trên cả SDPA và FA. Cụ thể, SDPA cần Balanced Ret10 và Self-Distill Full/Cut (**300**). FA cần Balanced Ret10/Cut và Self-Distill Full/Cut (**400**). Đây là số ca speculative, chưa cộng Target AR cho phiên mới. Với một phiên mỗi backend trên hai budget, cần tối đa 100 lượt AR mỗi backend cho khối này. [Manifest 700 ca cần bù](../results/checkpoint_diagnostics_reuse_20261205/paper_13k_25k_gap_manifest.jsonl)

Nếu số chênh lệch speedup **giữa checkpoint** tại Ret10 là bảng chính, đo cùng phiên **4 checkpoint × 2 budget × 50 video = 400 ca Ret10 FA**, dùng 100 AR chung. Trong đó 100 ca Balanced Ret10 đã nằm trong danh sách 700. Tổng kế hoạch thành **1.000 ca speculative + 200 AR** khi gộp các nhánh FA vào cùng phiên. Các ô lịch sử còn lại vẫn cung cấp đường xu hướng và phân tích nội tại. Nếu bảng đối đầu cần cả ba arm trên FA cùng phiên, khối FA là 1.200 speculative + 100 AR, cộng 300 speculative + 100 AR cho phần SDPA còn thiếu.

**Cơ chế và khái quát hóa.** Trước tiên dùng lại hai hình theo vòng/slot, attention Full/Zero/Cut và replay. Thu `Zero` timing sạch nếu cần bốn metric cùng backend với sweep. Thêm các capture partial cùng selector chỉ cho các curve paper dùng. Self-Distill cần Full/Cut replay nếu paper cần cơ chế nội tại của student. Với held-out, tận dụng bảng chất lượng đã chấm lại và đo bổ sung Balanced Ret10 cùng Self-Distill Full/Cut khi ba arm được dùng để kết luận. Với DSpark, tìm bản gốc 15 video trước. Nếu chỉ cần đối chứng acceptance và chi phí ở visual dài, pilot runner rồi chọn `13K/25K × Full/Ret10/Cut` trên cohort chung. Số 300 ca speculative là trần của bảng DSpark nhỏ khi chưa có ca dùng lại. Giữ backend DSpark trong bảng. [Runner capture DSpark](../src/analyze/Validate_Sparrow_hypothesises/run_dspark_visualcut_attention.py)

## 4. Chi phí nếu cần phủ hết các ô template

| Checkpoint | Timing speculative cần bù | Capture cần bù theo selector | Replay cần bù theo cặp | Tổng quy ra lượt, 2 nhánh mỗi cặp |
|---|---:|---:|---:|---:|
| DFlash Balanced | 1.900 | 1.200 | 100 | 3.300 |
| DFlash Sparrow-E2 | 200 | 600 | 0 | 800 |
| DFlash Visual-10% Self-Distill | 2.800 | 1.200 | 200 | 4.400 |
| DFlash Sparrow-Smatched | 200 | 600 | 0 | 800 |
| DSpark Balanced | 3.800 | 1.200 | 200 | 5.400 |
| **Tổng** | **8.900** | **4.800** | **500** | **14.700** |

Mốc năm checkpoint chạy mới là **27.000 lượt speculative/capture/nhánh replay**, chưa tính AR. Ledger hiện giữ được **12.300 lượt** gồm 10.100 timing, 1.200 capture cơ chế Full/Zero/Cut và 1.000 nhánh replay, tương đương **45,6%**. Đây là mức giảm số lượt theo loại công việc, chưa quy sang giờ GPU. Bảng giả định dùng SDPA cho held-out DFlash, giữ cơ chế trên backend/trajectory gốc và cho DSpark cùng ma trận mục tiêu trước khi pilot. Lượt AR, pilot, khi cần ghép lại timing theo GPU/phiên, hoặc capture/replay cần chung trajectory với clean phải dự toán riêng. Khôi phục raw nguồn cũ có thể giảm thêm. [Ledger theo checkpoint](../results/checkpoint_diagnostics_reuse_20261205/coverage.csv) · [Danh sách 14.200 ca/cặp theo ID](../results/checkpoint_diagnostics_reuse_20261205/candidate_gap_manifest.jsonl)

Phần rà soát và thu lại số liệu chạy trên CPU. Dự toán dựa trên số ca đã kiểm. Tái tạo từ repo root với môi trường inference đang dùng trong launcher Sparrow.

```bash
audit_dir=results/checkpoint_diagnostics_reuse_20261205
runtime_dir=results/adaptive_retention_collection_20261120/runtime
.venv/bin/python "$audit_dir/audit_reuse.py"
MPLCONFIGDIR=/tmp/vdflash-audit-matplotlib \
PYTHONPATH="$PWD/$runtime_dir/torch:$PWD/$runtime_dir/deps:$PWD/src/train_Dflash_SpecForge:$PWD" \
.venv/bin/python "$audit_dir/plot_and_score.py"
```
