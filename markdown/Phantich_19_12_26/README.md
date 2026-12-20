# Kế hoạch thực nghiệm FINAL v2.2 — Toàn cảnh 7 Insight Long-Video

**Ngày 19/12/2026 · CONVERGED sau 2 vòng phản biện với gpt-6.3-astra · Khảo sát đủ E1–E7 trước R6**

> Chiến lược hai tầng tối ưu GPU: **(1) Tầng 1 / R5 (1.859 ca mới, ~2,5–5,0 giờ tường)** thu bức tranh sạch lỗi cho cả **7 insight (E1–E7)** bằng Shared-Pass Fusion và tái dùng dữ liệu cũ; **(2) Decision Gate** chọn 3–4 insight mạnh nhất cùng 1 hướng Method; **(3) Tầng 2 / R6** chỉ xác nhận đắt tiền trên Video-MME, MSD-7B và Method C1 cho đúng nhánh thắng.

## 1. Phán quyết hội tụ & ba tầng bằng chứng

Hai vòng rà soát trực tiếp trên code, calibration và log ngày 19/12 với gpt-6.3-astra đã khép toàn bộ các lỗi hợp đồng thiết kế (P0/P1) và đạt trạng thái **CONVERGED — FINAL v2.2**.

| Tầng | Phạm vi & Mục tiêu | Quy mô mới | Cổng kiểm soát |
|---|---|---:|---|
| Wave 0 · Hợp đồng | Q0 (CPU), Q1 (replay), Q1-Bridge (3090/A4000), Q2 (3090 độc quyền) | **74 ca** | Qua đủ 12 vá P0/P1 mới chạy R5 |
| Tầng 1 · R5 Toàn cảnh | F1 + F2 + F3 (N=25 replay), A2-M + F4 (N=10 systems) → Scorecard E1–E7 | **1.785 ca** | Xếp hạng Main / Appendix / Inconclusive / Stop |
| Tầng 2 · R6 Có điều kiện | Video-MME medium/long (N=100, M=20) + X7 (3B/7B) + Method C1 | **~6.480 ca minh họa** | Pre-R6 Storage Gate ≥50 GiB + nhánh thắng |

### Nguyên tắc Area Chair: tách bạch ba tầng bằng chứng

| Tầng bằng chứng | Ý nghĩa học thuật | Tuyệt đối không được nhầm thành |
|---|---|---|
| **Observation** | Acceptance (τ) thay đổi qua điều kiện | Cơ chế nhân quả hoặc tốc độ triển khai |
| **Mechanism** | Can thiệp có kiểm soát cô lập nguyên nhân (cùng Q/input) | Lợi ích end-to-end sau mọi overhead |
| **Deployment** | Giảm ms/token thật trên cùng GPU/kernel/selector, đúng parity | Kết luận suy từ τ replay tuyến tính |

- **Khác biệt cốt lõi so với v2:** v2 cắt sớm E4, E5, E7 trước khi chạy. FINAL v2.2 mở lại đủ **E1–E7** trong R5 với N=25 cho replay (giảm 37% MDE so với N=10), N=10 cho systems, nhưng chỉ trả GPU R6 cho các insight thực sự thắng Decision Gate.
- **Tài liệu kèm:** [Ma trận FINAL v2.2](Ma_tran_pilot.csv) · [Phản biện 19/12](../Phantich_18_12_26/Phan_bien_insight_va_quyet_dinh_method_20261219.md) · [Pilot 18/12](../Phantich_18_12_26/Bao_cao_Visual_vs_Text_Retention_Cross_Pilot_N10.md).

<!-- page -->

## 2. Kiểm toán tái sử dụng trên đĩa & Hợp đồng Selector thống nhất

> Rà soát trực tiếp 200 file replay Bal/Smatched, 300 pair trajectory và hai GPU log đã phát hiện nhiều bẫy tái sử dụng ẩn. Chỉ tái dùng khi khớp hợp đồng từng chỉ số, tọa độ M-RoPE và phiên bản selector.

### Kết quả kiểm toán từng artifact lịch sử

| Artifact trên đĩa | Kiểm tra thực tế | Quyết định v2.2 |
|---|---|---|
| A1 Smatched 3K/25K | 100/100 file OK, đủ 6 arm % (0, 1, 5, 10, 25, 100%) | Tái dùng sau parity Q1 |
| A1 Bal 25K | 50/50 file OK, đủ 5 arm % (chưa có K256) | Tái dùng; thêm Bal K256 ở F2 |
| A3 Bal Full 25K | Đủ Recent32, Uniform32, giữ prompt | **Tái dùng 100%** (anchor ≥32) |
| A4 Smatched Iso512 | Đủ 50 video, đúng tổng 512 KV nhưng 226 TF / 153 VH dính lỗi float | Chạy lại 50 ca sạch ở F2 |
| Adaptive pairs 3K/25K | 100/100 SHA256 OK, cap 256 (3K: 24/50 đủ 256; 25K: 25/50) | **Nguồn trajectory chuẩn duy nhất** |
| Smatched merged 13K | 200/200 SHA256 OK, cap 128; **3K chỉ khớp Adaptive 11/50!** | Cấm dùng thay trajectory cap 256 |
| MSD Rung 1 / Track2 7B / GLANCE L4 | Cap 128, khác backend/GPU/adapter | Chỉ làm đối chứng lịch sử |
| Free-running VT-cross cũ | decode_s = 0, Iso512 sai, parity 8–12% | **Loại bỏ hoàn toàn** |

- **Lưu ý throughput từ log 19/12:** 10 file pilot mỗi model/budget được chép nguyên byte vào thư mục full; log ngày 19/12 thực tế chỉ chạy **40 video mới** (202,7s/video cả group DFlash 25K trên 3090; 184,7s tại 3K trên A4000).
- **Lý do cấm gộp dữ liệu T1 với file cũ:** [Replay L301–329](../../src/analyze/Validate_Sparrow_hypothesises/run_multimodel_visual_text_cross_replay.py#L301) chỉ lưu target_logp trung bình cả block, không có draft logp từng token, không có D_h hay p_V. File cũ chỉ join được hit@1 (qua proposal_matches) và accepted_prefix ở cấp anchor.

### Chốt 1 Selector chuẩn duy nhất (khép lỗi P0)

- **Phát hiện P0:** [adaptive_visual_retention.py L182](../../src/infer/adaptive_visual_retention.py#L182) dùng thứ tự nested center-out với ceil(r × L), còn [glance_tree_adapter.py L180](../../src/analyze/Validate_Sparrow_hypothesises/glance_tree_adapter.py#L180) gọi [dflash_self_distill.py L29](../../src/train_Dflash_SpecForge/specforge/algorithms/common/dflash_self_distill.py#L29) (phân bổ quota theo temporal group). Riêng sai khác ceil vs round ở Ret10% 25K làm lệch **46/50 video** (Ret1% 3K lệch 42/50).
- **Khóa chuẩn FINAL v2.2:** chọn **adaptive_visual_retention.py** làm selector duy nhất cho **F2, F3, Linear, GLANCE và C1**:
  - Nhánh phần trăm (%) dùng **ceil(r × L)** (giữ nguyên hợp lệ 150 file A1 cũ).
  - Nhánh Fixed-K truyền **số nguyên K trực tiếp** (bỏ trung gian float).
  - Xây visual_order đúng 1 lần/video/layout rồi lấy sort(order[:K]); lưu kept_vis, index_hash, coord_hash, selector_version.
  - **Giữ nguyên selector training trong dflash_self_distill.py.** Kiểm tra lệch phân phối V10 trong Q1/Q2 (Smatched Full/Cut không bị ảnh hưởng).

<!-- page -->

## 3. Wave 0 (Q0–Q2 + Bridge, 74 ca) & 12 lỗi P0/P1 phải vá

> Không mở Wave 1 hay phát biểu bất kỳ kết luận nào trước khi Wave 0 xanh đủ cả 12 điều kiện hợp đồng dưới đây. Tách Q1 theo model để DFlash đi trước nếu MSD cần sửa lâu hơn.

### Ma trận Wave 0

- **Q0 (CPU, 0 ca):** audit manifest, SHA256 checkpoint, overlap split, config, fixture unit test đủ 12 điều kiện P0/P1.
- **Q1 (36 ca):** Smatched, Bal, MSD-d5 × 2 video VDC10 × 3K/25K × 3 arm (Full, Cut, R0). Kiểm hash indices, M-RoPE, cache, logits và latency tại Ret10%/K256 sau khi đổi selector GLANCE/Linear sang adaptive_visual_retention.py.
- **Q1-Bridge (18 ca):** chạy lặp 3K trên GPU còn lại và 13K trên cả 2 GPU (2 video × 3 arm) trên **cùng locked IDs** để tách sai số cross-GPU khỏi bất định greedy.
- **Q2 (20 ca, RTX 3090 độc quyền):** Smatched × 2 video × 3K/25K × 5 lượt (AR ×2 kiểm lặp + Full, Cut, TF512).

### Bảng 12 mục P0/P1 bắt buộc khép ở Wave 0

| Mức | Hạng mục P0/P1 | Nguồn / Vị trí cần vá | Điều kiện qua (Gate) |
|---|---|---|---|
| P0 | Thống nhất selector | adaptive_visual_retention.py vs GLANCE/Linear | 100% trùng hash indices giữa F2/F3/F4/C1 |
| P0 | ceil & Fixed-K nguyên | [Replay L229](../../src/analyze/Validate_Sparrow_hypothesises/run_multimodel_visual_text_cross_replay.py#L229) (226 TF / 153 VH dính lỗi float) | Fixed-K nhận int; bỏ round(r × L) |
| P0 | Iso512 động ở F4 | GLANCE adapter hiện chưa hỗ trợ TF512 động | Tính lại phần dư từng vòng; test biên 0..512+ |
| P0 | Thiết kế lại A1b | 42/50 video trùng 48f ở 13K và 25K | C = 13K cũ (48f), A = 24f mới; báo L thực |
| P0 | Khóa trajectory loader | [Replay L258](../../src/analyze/Validate_Sparrow_hypothesises/run_multimodel_visual_text_cross_replay.py#L258) chỉ khóa (sample_id, budget) | Thêm (layout_id, trajectory_sha256, target_id) |
| P0 | Chặn leakage L18 & E7 | Query caption hoặc d_t rò tương lai | L18 dùng prompt cuối; E7 chỉ feature trước draft |
| P0 | MSD root & L1277 | [Replay L700](../../src/analyze/Validate_Sparrow_hypothesises/run_multimodel_visual_text_cross_replay.py#L700) & [MSD L1277](../../src/analyze/Validate_Sparrow_hypothesises/msd_sparrow_diagnostic_adapters.py#L1277) | Logits khớp chuẩn; fixture đúng hàng shifted mask |
| P0 | MSD chunked prefill 2.048 | [MSD L1314](../../src/analyze/Validate_Sparrow_hypothesises/msd_sparrow_diagnostic_adapters.py#L1314) sub_mask mở toàn prefix | Mask cả chunk hiện tại và prefix cũ; test 2×2 |
| P0 | Parity, tree mask, timing | free-running decode_s=0; G63 Cut cũ 26% | speculative_decode_time_s > 0; log prefix lệch |
| P1 | Instrument & SwapV | DFlash Full/Ret10/Cut thiếu D_h, p_V, slot-logp | Chạy lại trong F2; thêm SwapV_Ret10 |
| P1 | Factorization & OOF E7 | Chưa log depth breakdown; thiếu depth_cap | Tách rank/pruned/survival; CV tách video |
| P1 | Multiplicity & dense KV | Draft KV 25K BF16 ≈ 73,2 MiB (index_select) | Báo riêng KV đọc, resident, gather, peak VRAM |

<!-- page -->

## 4. Fused Pass F1 (100 ca) & Pair-Cycle RAM Streaming

> Đĩa local hiện chỉ còn **26 GiB trống (98% used)**. Lưu hidden states BF16 của 5 tầng Target ở 25K tốn ~488 MiB/video (chưa kể full vocab logits ~9 MiB/anchor FP32). Pair-Cycle RAM Streaming loại bỏ hoàn toàn ghi trung gian xuống đĩa.

### Chọn cohort N=25 phân tầng trong nhóm 38 video 48-frame

- Kiểm toán calibration thực tế cho thấy **42/50 video** có cùng 48 frames ở 13K và 25K: gồm **20 video L=24.864**, **18 video L=24.192**, 2 video L=25.800, 1 video L=25.272 và 1 video L=25.056.
- **Khóa cohort R5 N=25 hoàn toàn trong nhóm 38 video {24.864 (20), 24.192 (18)}**, phân tầng theo thời lượng và độ dài trajectory (chọn ngẫu nhiên có kiểm soát, không lấy máy móc 25 dòng đầu manifest).
- **Lợi ích kép:** (1) 100% N=25 có đối chứng **A1b** sạch (48f → 24f); (2) mọi video đều ghép được donor nội bộ khớp chính xác toàn bộ **video_grid_thw** (không còn 3 layout đơn lẻ).
- Nhóm **N=10 systems** (A2-M, F4) là tập con phân tầng cố định của N=25.

### Cơ chế Pair-Cycle RAM Streaming (0 byte hidden state trên đĩa)

1. Ghép N=25 video thành các cặp (2 video) hoặc chu trình (3 video) có **video_grid_thw** giống hệt nhau; không tự ghép (no self-swap).
2. Chỉ giữ đồng thời tối đa **2 video trong CPU pinned RAM (~1 GiB)** cho cặp đang xử lý. Với chu trình 3 video, tái trích xuất video đầu để đóng vòng nếu giữ trần đúng 2 video trong RAM.
3. Chạy nối tiếp **F1 → F2 trên từng cặp video ngay trong RAM**, xuất JSONL/Parquet gọn (chỉ top-k IDs/logp và thống kê D_h tổng hợp, cấm lưu full vocab logits), rồi giải phóng RAM ngay khi sang cặp kế.
4. **Hiệu quả đĩa:** toàn bộ Wave 0–2 tiêu thụ **<2 GiB đĩa**, an toàn trong 26 GiB trống.
5. **Tối ưu GPU:** giữ Target + 2 Draft (Smatched, Bal) resident nếu VRAM smoke cho phép — loại bỏ `.to(device)/.to(cpu)` lặp từng video. Tiền xử lý video kế bằng CPU trong lúc GPU chạy video hiện tại.

### Nhiệm vụ của F1 — Target Forward 25K (100 ca = 4 arm × 25 video)

| Nhánh / Đầu ra F1 | Mô tả chính xác | Nuôi Insight |
|---|---|---|
| A5 · G / A / N / S (100 ca) | Bal Cut 25K, cùng teacher-forced path use_cache=False, cùng position IDs & stopping boundary (dùng chung visual encoder output khi hợp lệ, 4 LM forward) | **E3** (H[T] giữ tín hiệu video) |
| T1 · Target sensitivity d_t | d_t = log p_T(y_t | V_real, y_<t) − log p_T(y_t | V_swap, y_<t); tính đúng mapping t = anchor + slot (slot từ 1); cấm gán cả block theo token đầu | **E1–E4** (chẩn đoán offline) |
| L18 causal attention score | **Decoder layer index 17 (tầng 18)**, query CHỈ từ instruction prompt sau visual (ưu tiên token instruction cuối, 0 answer leakage); chunk post-RoPE Q/K (cấm output_attentions=True ở 25K) | **E4** (B1 Attn-TopK) |

- **Lưu ý A5:** Bal Cut G từ F1 xuất đủ metric để tái dùng trực tiếp ở F2 (không chạy lặp). Video tráo S vẫn có thể mâu thuẫn caption teacher-forced nên không gọi G − S là grounding hoàn chỉnh.

<!-- page -->

## 5. Fused Pass F2 — Phần 1: E1 & E2 trên Shared Draft KV Bank (625 ca)

> F2 chạy trên RTX 3090 tại 25K cho cả **Smatched** và **Bal** ngay sau F1 trong cùng Pair-Cycle RAM. Dựng Draft KV bank Full một lần duy nhất rồi thực thi mọi biến thể bằng view/mask không phá bank gốc.

### Danh mục các nhánh E1 & E2 trong F2 (625 ca GPU)

| Nhánh F2 | Cấu hình & Arm (N=25 video) | Ca mới | Mục tiêu |
|---|---|---:|---|
| **F2-A1** | Smatched × 4 Fixed-K (64, 256, 512, 2048) + Bal × K256 | **125** | Khép đủ lưới 10 arm E1 tại 25K + Static K256 cho Bal |
| **F2-A2D** | Smatched & Bal × 4 arm (Mask, V0_Full, V0_Ret10, SwapKV_Ret10) | **200** | Cô lập dilution mẫu số & hiệu ứng tráo K/V |
| **F2-SwapV** | Smatched & Bal × SwapV_Ret10 (giữ K recipient, tráo V donor; **cùng donor** với SwapKV) | **50** | Tách đóng góp V đúng cặp khỏi lệch routing K |
| **F2-Bias** | Smatched × 5 mức α trong {0,5; 0,75; 1,0; 1,25; 1,5} (K_0 = 400) | **125** | Đường cong dose-response của logit debiasing |
| **F2-Instr** | Full/Ret10 × (Smatched, Bal) + Smatched Cut (Bal Cut dùng lại F1) | **125** | Ghi D_h, p_V, slot-logp, Cut top-24 logp cho T1/E4/E7 |

*(Ghi chú: nếu cần slot-logp chi tiết trên Ret1% cho T1, tùy chọn cộng thêm 25 ca Smatched.)*

### Hợp đồng nhân quả chặt chẽ cho E2 (tránh diễn giải vượt bằng chứng)

- V_ZERO lịch sử triệt target_hidden trước projection — **không tương đương** V0 sau projection. Mọi can thiệp V0, Mask, SwapV, SwapKV trong F2 đều thực hiện trên **view KV sau projection và RoPE** (không sửa bank gốc).
- **4 contrast phân rã tại 25K (dùng đúng ngôn ngữ nhân quả đã khóa với gpt-6.3-astra):**

| Contrast | Phép đo chính xác (diễn giải đúng giới hạn) |
|---|---|
| Ret10_real − SwapV_Ret10 | Lợi ích của **V đúng cặp video** trên cùng K (chưa tuyên bố là ngữ nghĩa thuần) |
| SwapV_Ret10 − V0_Ret10 | Đóng góp của **V ngoại lai** (giữ nguyên routing K) |
| SwapKV_Ret10 − SwapV_Ret10 | Tác động thay đổi routing/mass do lệch K của donor |
| Mask − V0_Full | Tác động của việc giữ visual keys trong mẫu số softmax |

- **Hai phép đo song song (chống nhầm tầng 1 vs toàn mạng):**
  - **Counterfactual cố định Q / nonvisual KV / input từng layer:** chỉ ở đây mới được gọi routing hay dilution **thuần**, kiểm chứng bất biến đại số D_h = LSE(s_V) − LSE(s_¬V), p_V = σ(D_h), và o_V0 = (1 − p_V) × o_Mask.
  - **End-to-end intervention (Δτ toàn mạng):** từ layer 2 trở đi Q đã đổi theo tầng trước nên luôn bao gồm hiệu ứng lan truyền downstream.
- **A2-Bias:** bỏ sweep K_0 (không định danh riêng với α tại K cố định) và bỏ scalar Decoupled Softmax Gate (trùng toán học với dịch log-odds bằng visual bias). Lưu ý dùng chung KV bank chỉ tiết kiệm dựng cache; vẫn phải chạy draft forward từng α.

<!-- page -->

## 6. Fused Pass F2 — Phần 2: E3 (A4), E4 (B1) & E7 (B4) (200 ca GPU + 0 GPU)

> Hoàn tất phần còn lại của bức tranh 7 insight ngay trong Pass F2 mà không tốn thêm bất kỳ lần load model hay Target forward nào.

### Danh mục nhánh E3, E4, E7 trong F2 (Tổng F2 = 625 + 200 = **825 ca GPU**)

| Nhánh F2 | Cấu hình & Arm (N=25 video) | Ca mới | Mục tiêu |
|---|---|---:|---|
| **F2-A4** | Smatched 25K × exact integer-K (TF512, VH512) | **50** | Loại sạch lỗi float-point ceil((K/L)×L) = K+1 (tiết kiệm 50 ca nếu audit CPU xác nhận không lệch subset) |
| **F2-B1** | Smatched & Bal 25K, K=256: Random, L18 Attn-TopK, Mean-Pooling | **150** | So công bằng cùng K=256 với Static K256 (từ F2-A1) |
| **F2-B4** | Smatched Cut 25K: 4 cây 63 nút dựng từ top-24 full-vocab logp | **0 GPU** | 100 CPU tree-video eval (0 GPU forward thêm) |

### Thiết kế công bằng & không rò thông tin cho E4 (B1)

- Pipeline thực tế tại [dflash.py L294–316](../../src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py#L294) và [L632](../../src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py#L632): target_hidden → fc → hidden_norm → k_proj/v_proj → k_norm → RoPE → KV cache.
- **Vị trí Pooling primary:** **mean-pool sau hidden_norm, trước k_proj/v_proj** (cùng không gian conditioning với Static K256; không pool sau RoPE vì làm trộn pha vị trí).
- **Quy tắc dựng:** dùng đúng 256 vị trí Static làm representative; gán các visual token lân cận vào 256 nhóm không gian–thời gian; mean-pool conditioning đã chuẩn hóa; giữ nguyên M-RoPE gốc của representative. Báo kèm chi phí pooling và phân bố kích thước nhóm.
- **Đối chứng online hợp lệ:** L18 Attn-TopK chọn đúng 1 lần/video từ prompt instruction cuối (nhận từ F1, 0 rò đáp án tương lai). Báo tách biệt kết quả theo quantile d_t (T1).

### Thiết kế chính xác cho E7 (B4 — CPU 4-Tree OOF Router)

- Bổ sung tham số **depth_cap** trực tiếp vào tree builder (adapter GLANCE hiện chưa có tham số này; Default hiện dùng branch_k = 12, depth max 15).
- Xuất từ GPU (F2-Instr Smatched Cut) **top-24 IDs và log-probability chuẩn hóa trên toàn vocab** (không chỉ chuẩn hóa trên top-24, không lưu full vocab). Khóa 4 cây cùng node_budget = 63 (+1 root = 64 verify):

| Tên cây | (branch_cap, depth_cap) | Vai trò hình thái |
|---|---|---|
| Default | (12, 15) | Cây GLANCE gốc làm mốc so sánh |
| Wide-Shallow | (24, 4) | Dồn toàn bộ ngân sách diệt Slot-1/2 Hazard |
| Mid-Wide | (16, 6) | Cân bằng rộng ở gốc và độ sâu trung bình |
| Narrow-Deep | (3, 12) | Ăn chuỗi dài khi vòng draft dễ đoán |

- **Metric chính (Primary E7):** G_router = τ_OOF_router − τ_best_fixed_tree. Chọn cả **best fixed tree** lẫn huấn luyện router **bên trong training fold**, đánh giá cả hai **OOF trên video-split CV**. Chỉ dùng đặc trưng online trước draft (cấm dùng d_t hoặc margin tương lai). Ghi thêm oracle gain, regret, win rate, coverage theo depth và báo rõ giới hạn: CPU scoring chính xác cho locked-trajectory prefix coverage, chưa thay thế latency/parity free-running.

<!-- page -->

## 7. Fused Pass F3 (RTX A4000, 500 ca) & A2-M (MSD-d5, 50 ca)

> F3 chạy song song trên RTX A4000 trong Wave 1a–1b để hoàn tất toàn bộ trục **E1 (3K/13K + A1b)** đúng theo calibration thực tế, trong khi A2-M kiểm chứng chuyển cơ chế 2×2 trên MSD-d5 tại RTX 3090.

### Phát hiện calibration làm đổi hẳn A1b

Kiểm tra trực tiếp calibration.jsonl cho thấy giả định cũ của v2 bị ngược:

| Điều kiện | Frames | Độ phân giải | L thực tế | Ghi chú dữ liệu |
|---|---|---|---:|---|
| **C (cũ, 13K)** | 48 frames | Thấp | ~11.856–14.256 | 42/50 video đã có 48f ở cả 13K và 25K! |
| **B (cũ, 25K)** | 48 frames | Cao | 24.192 hoặc 24.864 | Tái dùng từ A1 (20 + 18 = 38 video) |
| **A (mới, 13K)** | **24 frames** | Cao (giống B) | 12.096 hoặc 12.432 | **Phải tạo mới calibration + trajectory** |

- **Cảnh báo định lượng bắt buộc báo trong paper:** **0/42 video** có L_A == L_C chính xác; **18/42 video lệch 15,15%** (nhóm 24.192: L_A = 12.096 vs L_C = 14.256; nhóm 24.864: lệch 4,07%, 12.432 vs 12.960). Vì vậy **tuyệt đối không tuyên bố A–C là iso-L chính xác** — phải báo L thực và xem A–C là so sánh ngân sách **xấp xỉ**.
- Kiểm tra rõ video_grid_thw, frame IDs, kích thước spatial sau resize và L thực. Thiết kế chữ L không định danh đầy đủ tương tác frames × resolution.

### Chi tiết F3 — RTX A4000, N=25 (500 ca mới)

| Nhánh F3 | Phép tính | Ca mới | Vai trò |
|---|---|---:|---|
| **F3-Traj** | 2 layout 13K (C 48f low-res + A 24f high-res) × 25 video | **50** | Trajectory cap 256 chuẩn mới (khác bản cũ 128) |
| **F3-A1-3K** | Smatched 3K × 4 Fixed-K (64, 256, 512, 2048) × 25 | **100** | Ghép với 6 arm % cũ đủ 10 arm 3K |
| **F3-A1-13K** | Smatched 13K layout C × 10 arm cân bằng × 25 | **250** | Đủ 3 budget (3K/13K/25K) cho LOBO E1 |
| **F3-A1b** | Smatched 13K layout A (24f high-res) × 4 arm (Cut/K256/Ret10/Full) × 25 | **100** | Kiểm tra frames (A vs B) & res (B vs C) |

*(Khóa loader bằng (layout_id, trajectory_sha256, target_id) để layout A và C cùng 13K không bao giờ ghi đè nhau.)*

### Chi tiết A2-M — MSD-d5 25K, RTX 3090, N=10 (50 ca mới)

- [MSD adapter L1314–1375](../../src/analyze/Validate_Sparrow_hypothesises/msd_sparrow_diagnostic_adapters.py#L1314) chia prefill theo **chunk 2.048**; context_keep_indices chỉ gather prefix cũ còn KV trong chunk hiện tại vẫn giữ nguyên và sub_mask mở toàn prefix.
- Khóa **đúng 2 cache (Full và Mask)** rồi tái dùng cho **5 arm**: FF, FM, MF, MM, FV0 (khi dựng cache Mask, chỉ chặn text-query đọc visual; giữ visual KV bank và vị trí gốc để MF chạy được).
- Kiểm tra đủ: FM − FF (query trực tiếp), MM − FM (qua lịch sử text cache khi query tắt visual), FM − FV0 (dilution cùng cache), và (MM − FM) − (MF − FF) (tương tác 2 đường). Không gọi trước là cache corruption nếu chưa chứng minh đường cache gây hại.

<!-- page -->

## 8. Fused Pass F4 — E5 & E6 độc quyền RTX 3090 (N=10, 310 ca)

> F4 chạy **độc quyền trên RTX 3090** (dừng mọi job tranh chấp trên A4000 nếu gây ảnh hưởng CPU/PCIe). Bắt buộc tách rạch ròi timer trước khi kết luận Verify là bottleneck.

### Cấu trúc F4 (310 lượt AR/spec cap 256, vdflash_fa)

| Nhánh F4 | Cấu hình & Phép tính (N=10 tập con của N=25) | Ca mới | Tái sử dụng |
|---|---|---:|---|
| **F4-B3 (E6)** | Smatched G63 25K × 7 arm (AR + Full, Cut, Ret1%, Ret10%, K*, TF512 động) × 3 lần lặp | **210** | Đóng góp AR×3 và 20 lượt Smatched G63 cho B2/C1 |
| **F4-B2 (E5)** | Smatched (Linear16, G30) + Bal (Linear16, G30, G63) × (Full, Cut) × 10 video × 1 lặp | **100** | Tái dùng 20 lượt Smatched G63 (med 3 lần) từ B3 |

- **Sửa bắt buộc trước khi chạy F4:** (1) GLANCE hiện compact prompt trước draft khác với dense bank ở replay — phải đồng bộ cùng selector **adaptive_visual_retention.py** và bật **dynamic TF512** từng vòng; (2) tách CPU tree build và mask construction ra khỏi `draft_forward_time_s`, tách path processing và cache compaction ra khỏi `target_verifier_time_s`.

### Bộ metric bắt buộc cho E6 & E5

- **E6 (B3) — Khóa đường hòa vốn triển khai:** ghi prefill, select, tree_build, draft_forward, mask_build, verify_forward, compaction/rollback, sync, decode_s, wall_s, KV đọc, KV resident bytes, gather cost, peak allocated/reserved VRAM, actual kernel & fallback count, DSR, ESR, exact parity.
  Phương trình hòa vốn (muốn giảm ≥5% ms/token): **τ_method ≥ (τ_base / 0,95) × (c_method / c_base)**.

| Overhead / vòng | τ hòa vốn (0%) | τ cần để nhanh hơn 5% | Minh họa |
|---:|---:|---:|---|
| 0% | 3,386 | 3,564 | Số nền L4 cũ — thay bằng 3090 F4 |
| 5% | 3,555 | 3,742 | Cần +10,5% τ |
| 10% | 3,725 | 3,921 | Cần +15,8% τ |
| 20% | 4,063 | 4,277 | Cần +26,3% τ |

- **E5 (B2) — Đủ hai tầng chẩn đoán:**
  - Tương tác siêu cộng riêng từng checkpoint: **I = (τ_G63,Cut − τ_G63,Full) − (τ_Linear,Cut − τ_Linear,Full)**.
  - **Chẩn đoán nút thắt factorized depth 2–5:** bắt buộc ghi **Survival P(A ≥ d)**, **Conditional acceptance P(A ≥ d | A ≥ d−1)**, rank của token đúng theo depth, **phân biệt bị prune vs nằm ngoài top-k**, số node/depth, accepted/verified nodes, first rejection depth, bonus và verifier margin (phần lớn có thể kiểm tra bổ sung bằng CPU từ F2 Full/Cut cùng anchor).
  - Lưu ý: nếu muốn **chứng minh nhân quả** trần factorization là do thiếu điều kiện nhánh, cần phép đối chứng conditional redraft — chỉ mở sau Decision Gate nếu E5 thắng.

<!-- page -->

## 9. Scorecard Decision Gate 7 Insight & Khóa thống kê

### Kết quả E3 tính lại trực tiếp trên N50 (anchor đủ 15 slot, A3 anchor ≥32)

| Contrast (VDC50 25K, accepted draft prefix) | Δ trung bình | SD paired | Hàm ý ngay |
|---|---:|---:|---|
| Bal Recent32 − Uniform32 | **+0,1222** | 0,1520 | Tín hiệu exploratory mạnh, giữ tái dùng N50 |
| Smatched TF512 − VH512 | **+0,2247** | 0,1485 | Loại anchor float nghi ngờ vẫn còn **+0,2065** |
| Smatched TF512 − Ret1% | +0,0060 | 0,0387 | Gần hòa Ret1% — chưa đủ lý do làm Method |
| Smatched TF512 − Cut | +0,0086 | 0,0649 | Gần hòa Cut rẻ hơn — tách phân bổ vs Method |

### Bảng Scorecard Decision Gate khóa trước R5 (E1–E7)

| Insight | Lên paper chính | Phụ lục / cần thêm bằng chứng | Dừng đầu tư R6 |
|---|---|---|---|
| **E1** K-law | LOBO MAE ratio ≤0,80, ổn định common support | Chỉ thắng Δτ hoặc 1 budget | K không cải thiện dự báo, CI loại lợi ích đáng kể |
| **E2** Competition | Mask − V0 ≥0,10, D_h & (1−p_V) đúng, có dose-response | Phụ thuộc checkpoint | Kiểm định cùng Q đúng nhưng hiệu ứng thực nhỏ |
| **E3** Text alloc | TF − VH ≥0,05, hỗ trợ A3/A5 | Có lợi dưới cap nhưng hòa Cut | Không tái lập khi sửa selector / mất hiệu ứng |
| **E4** Pooling | Gain ≥0,05 vs Static cùng K, ổn định, khả thi online | Gain nhỏ hoặc chỉ 1 model | CI trên dưới ngưỡng hữu ích, overhead cao |
| **E5** Tree synergy | Interaction ≥0,10, bằng chứng depth & chi phí | Tree tốt chung, interaction yếu | Interaction không đáng kể về thực tiễn |
| **E6** HW economics | Mô hình cost dự báo được break-even holdout | Profiling mô tả bắt buộc | Bỏ claim cơ chế phần cứng nếu thiếu bằng chứng |
| **E7** Tree routing | OOF gain ≥0,08 vs best fixed, qua cổng cost | Oracle cao, router chưa tận dụng | Oracle upper bound quá nhỏ / không hòa vốn |

### 6 quy tắc Decision Gate & Độ nhạy MDE

1. P0 chưa qua → **Invalid**, cấm xếp hạng. 2. Đánh giá bằng effect size, CI, độ ổn định, chi phí và tính mới. 3. CI chứa 0 ở R5 chưa đủ để loại insight. 4. Tách nhãn **Inconclusive** nếu thiếu precision. 5. Chọn tối đa **3–4 insight độc lập**, không ép đủ quota. 6. Chọn Method bằng lợi ích triển khai so với **baseline mạnh nhất** (E6 luôn giữ như điều kiện systems).

| SD paired | N=10 | N=20 | N=25 (R5 replay) | N=50 | N=100 (R6) |
|---:|---:|---:|---:|---:|---:|
| 0,10 | 0,089 | 0,063 | **0,056** | 0,040 | 0,028 |
| 0,15 | 0,133 | 0,094 | **0,084** | 0,059 | 0,042 |
| 0,20 | 0,177 | 0,125 | **0,112** | 0,079 | 0,056 |

- **Khóa thống kê R6:** bootstrap paired **10.000 lần theo video** (refit spline/router bên trong từng resample nếu fit thuộc estimand); tách video khi CV; áp **Holm 0,05** cho toàn bộ primary hypothesis được chọn trước R6 (đưa E4/E7 vào family nếu nâng thành primary); cấm dùng Video-MME chọn α, K*, class tree hay ngưỡng router. Với SD = 0,20 và effect 0,05 cần ~126 video trước Holm.

<!-- page -->

## 10. Lịch chạy 2 GPU tối ưu & Pre-R6 Storage Gate

> Tổng thời gian tường **Wave 0 → Decision Gate ước lượng 2,5–5,0 giờ** (giả định adapter đã xong, chưa tính thời gian code/debug P0; phải đo lại ETA bằng median/p90 sau 2 video đầu của Wave 0).

### Lịch chạy Tầng 1 R5 trên RTX 3090 + RTX A4000

| Wave | RTX 3090 (24 GiB) | RTX A4000 (16 GiB) | Thời gian tường |
|---|---|---|---:|
| **Wave 0** | Q1 (25K), Q1-Bridge, Q2 độc quyền | Q1 (3K), Q1-Bridge | 20–45 phút |
| **Wave 1a** | F1 + F2 streaming Pair-Cycle RAM (N=25) | F3-Traj + A1-3K/13K + A1b (N=25) | 35–75 phút |
| **Wave 1b** | A2-M (MSD-d5 2×2, N=10) | Hoàn tất F3, kiểm tra coverage | 15–35 phút |
| **Wave 2** | **F4 độc quyền** (B3 + B2, N=10) | Dừng mọi workload gây tranh chấp | 65–110 phút |
| **Gate (CPU)** | Bootstrap, LOBO, OOF router, Scorecard E1–E7 | — | 15–30 phút |
| **Tổng R5** | | | **2,5–5,0 giờ** |

- **Chỉ số bắt buộc đo ở Wave 0:** peak allocated/reserved VRAM, giây/video F1–F3, giây/vòng & giây/token F4, data prep/transfer/swap overhead, kernel thực tế sau dispatch và số lần fallback.
- **Lưu ý môi trường:** cần kiểm tra lại driver/nvidia-smi trước khi chạy (giá trị ETA trên lấy từ log lịch sử 19/12: DFlash 25K 202,7s/video; Smatched Full FA cap 128 median 10,42s/lượt trên 3090; F4 cap 256 + GLANCE + instrumentation dự phòng cao hơn).

### Wave 3 — R6 Có điều kiện & Pre-R6 Storage Gate (15–30 giờ quy hoạch)

- **Pre-R6 Storage Gate bắt buộc (do `/` chỉ còn 26 GiB trống, chưa có Video-MME trong dataset/):**
  - Đạt **≥50 GiB trống** (dọn đĩa hoặc gắn ổ ngoài) trước khi tải Video-MME / MSD-7B.
  - Nếu chạy tại chỗ với dung lượng hẹp: chia **Video-MME N=100 thành 5 lô 20 video theo donor-cycle nguyên vẹn** (tải → trích calibration + chạy R6 → xóa mp4 thô, giữ manifest + SHA256 + frame IDs + preprocessing + donor mapping + metrics). Kiểm tra dung lượng đỉnh trước từng lô. Giữ lại hoặc tải lại đúng SHA256 cho **20 video X7** trước khi tải MSD-7B (~16 GiB).
- **Bẫy protocol Video-MME (tách 2 luồng):** (1) **QA nguyên bản** (1 chữ cái) đo accuracy, exact parity, latency ngắn; (2) **QA giải thích có dẫn chứng thời gian** (custom) đo replay, T1, decode dài — **tuyệt đối không báo điểm luồng 2 như accuracy benchmark chính thức**.
- **Giới hạn X7 (MSD-3B vs MSD-7B):** 3K/13K trên 3090 (cả 3090 và L4 đều 24 GB nên 7B 25K cần GPU ≥48 GB); 2 budget đủ kiểm tra chuyển dấu & Mask/V0, chưa đủ claim K-law 3 budget (cần thêm ~7K nếu muốn).

<!-- page -->

## 11. Ma trận tổng hợp FINAL v2.2 & Khung chương Analysis

### Bảng tổng hợp R5 (1.859 ca GPU mới) & minh họa R6 có điều kiện

| Nhóm / Wave | Thành phần chi tiết (số ca mới) | GPU / Thiết bị | Tổng ca | Insight |
|---|---|---|---:|---|
| **Wave 0** | Q0 (0) + Q1 (36) + Q1-Bridge (18) + Q2 (20) | CPU / 2 GPU / 3090 | **74** | Gate P0/P1 |
| **F1** | A5 Bal Cut 25K G/A/N/S + T1 d_t + L18 prompt (N=25) | 3090 (streaming) | **100** | E3, T1, E4 |
| **F2 (E1+E2)** | A1 (125) + A2D (200) + SwapV (50) + Bias (125) + Instr (125) | 3090 (streaming) | **625** | E1, E2 |
| **F2 (E3+E4+E7)** | A4 int-K (50) + B1 K256 (150) + B4 4-tree (**0 GPU**, 100 CPU) | 3090 / CPU | **200** | E3, E4, E7 |
| **F3** | Traj 13K (50) + A1-3K (100) + A1-13K (250) + A1b (100) | A4000 (song song) | **500** | E1, A1b |
| **A2-M** | MSD-d5 25K × FF/FM/MF/MM/FV0 (N=10) | 3090 | **50** | E2 transfer |
| **F4** | B3 (AR+6 base ×3, 210) + B2 (Linear/G30/Bal, 100) | 3090 độc quyền | **310** | E6, E5 |
| **TỔNG R5** | **74 smoke + 1.425 replay + 50 traj + 310 free-run** | **2,5–5,0 giờ** | **1.859** | **Đủ E1–E7** |
| **R6 (minh họa)** | Nếu chọn E1/E2/E3/E6+A: core 5.180 + X7 400 + C1 900 | Có ĐK (15–30 giờ) | *6.480* | Chốt sau Gate |

*(Bảng R6 chỉ là ví dụ nếu chọn E1/E2/E3/E6 + Method A ở N=100, M=20; cộng thêm 200 ca nếu giữ SwapV trên cả 2 model, trajectory, X7 smoke 40, Method pilot 30 và QA nguyên bản Video-MME. Nếu E4/E5/E7 thắng, dựng lại ma trận R6 theo nhánh thắng.)*

### Khung chương Analysis đích (3 Hình + 2 Bảng + Phụ lục linh hoạt)

| Thành phần paper | Nội dung & bằng chứng cốt lõi | Chốt sau Gate? |
|---|---|---|
| **Fig. 1–3 (chính)** | Chọn 3–4 insight thắng cao nhất (ứng viên hàng đầu: Absolute K + A1b; Competition D_h + SwapV + MSD 2×2; Text–Visual + T1; hoặc E4/E5 nếu thắng) | Chốt tại Decision Gate |
| **Table 1 (chính)** | Deployment break-even: cost/round đã tách timer, τ hiệu dụng, ms/token, KV đọc/resident/peak VRAM | **Luôn giữ (E6)** |
| **Table 2 (chính)** | Transfer & limits: Video-MME dual-protocol, MSD 3B/7B (3K/13K), phản ví dụ & giới hạn claim | Sau R6 |
| **Appendix A–B** | Hợp đồng Q0–Q2, bridge test, fixture P0, độ nhạy selector, các insight xếp Phụ lục/Inconclusive | Đầy đủ mọi kết quả âm |

**Bước thực thi tiếp theo (Wave 0 — Q0):** (1) Vá thống nhất selector `adaptive_visual_retention.py` cho GLANCE/Linear; (2) đổi `ceil` / Fixed-K nguyên và sửa Iso512 float-point + dynamic TF512; (3) thêm `(layout_id, trajectory_sha256, target_id)` vào loader; (4) sửa MSD root L700, shifted visual mask L1277, chunked prefill 2.048 L1314; (5) tách timer GLANCE và thêm `depth_cap` cho B4; (6) chạy Q1/Q1-Bridge/Q2 trước khi phát lệnh Wave 1.

**Trạng thái hiện tại:** **FINAL v2.2 (R0 CONVERGED)** — chưa sửa code `src/` và chưa chạy GPU mới.
