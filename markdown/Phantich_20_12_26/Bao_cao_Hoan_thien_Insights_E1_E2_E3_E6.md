# Báo cáo Hoàn thiện Các Insight `E1`, `E2`, `E3`, `E6` (FINAL v2.2 — Tầng 1 / R5 + Tầng 2 / R6)

**Ngày:** 20/12/2026  
**Phạm vi:** Tổng hợp toàn bộ bằng chứng thực nghiệm đã hoàn tất và xác minh của **4 insight lên Main Paper (`E1`, `E2`, `E3`, `E6`)** trên cả **Tầng 1 / R5** ([`results/final_v22_r5/`](../../results/final_v22_r5/) — `VideoDetailCaption`, `N=25` replay, `N=10` systems) và **Tầng 2 / R6** ([`results/final_v22_r6/`](../../results/final_v22_r6/) — `Video-MME` Dual-Protocol `N=100`, `X7 MSD-3B d5 vs MSD-7B d1` `M=20`, và `E6` Stream 2 `M=20`).  
**Bảng số liệu hợp nhất (0 NaN):** [`report_tables_r5_r6_final.json`](report_tables_r5_r6_final.json) · **Scorecard R6 Holm `α=0.05`:** [`scorecard_r6_holm005.json`](../../results/final_v22_r6/scorecard_r6_holm005.json) · [`table2_transfer_limits.md`](../../results/final_v22_r6/table2_transfer_limits.md)  
**Báo cáo Tầng 1 & Phụ lục (`E4`, `E5`, `E7`):** [`Bao_cao_Toan_dien_Insights_R5_Decision_Gate.md`](Bao_cao_Toan_dien_Insights_R5_Decision_Gate.md) · **Chẩn đoán Parity BF16:** [`parity_bf16_diagnosis.json`](../../results/final_v22_r5/parity_bf16_diagnosis.json)

> **Tuyên bố phạm vi:** Báo cáo này khép lại toàn bộ phần phân tích **Observation / Mechanism / Deployment** cho chương Analysis của paper. Nhánh **Method (`R6-C1`)** vẫn đang **tạm hoãn chờ quyết định của nhóm** sau khi duyệt báo cáo này.

---

## Tóm tắt Điều hành & Bảng Kết hợp Xuyên Dataset (`R5 + R6`)

### 1. Bảng Tổng hợp Bốn Insight Main Paper (`E1`, `E2`, `E3`, `E6`)

| Insight | Tầng bằng chứng | Tầng 1 / R5 (`VDC`, `N=25/10`) | Tầng 2 / R6 (`Video-MME` `N=100` + `X7` `M=20`) | Kết luận cho Main Paper |
|---|---|---|---|---|
| **E1 · Absolute K-Law + A1b** | Observation | LOBO ratio `τ = 0.695` (`0.0902 / 0.1299`); `A1b` tất cả CI cắt 0 | Pop `τ` ratio **`0.345`**, Pop `Δτ` ratio **`0.385`**; drift `Δτ(25K)−Δτ(3K)` cố định `K64..K2048` đều cắt 0 vs `r5%/r10%/r25%/Full` âm đơn điệu (`+0.058 [+0.027, +0.092]`) | **Fig. 1 / Fig. 6** — Luật `K` tuyệt đối lặp lại rõ qua `8×` token range |
| **E2 · Softmax Dilution & X7** | Mechanism | `Smatched Mask−V0_Full = +0.319 [+0.262, +0.382]`; Bias `0.914→1.367`; `MSD-3B d5 25K FM−FF = +0.828` | **`H2a` PASS:** `Smatched Mask−V0_Full = +0.489 [+0.403, +0.585]`; Bias `0.945→1.596` (vượt `Cut 1.593`); **`H2b` PASS:** `MSD-7B d1 13K FM−FF = +0.541 / FM−FV0 = +0.380`; **`MM−FM ≡ 0.000`** (`7B d1`) vs **`+0.445`** (`3B d5`) | **Fig. 2 / Fig. 7** — Dilution chuyển sang `Video-MME` & `7B`; lan truyền cache cần `depth > 1` |
| **E3 · Text vs Visual & `T1 d_t`** | Mechanism + Obs | `A4 TF512−VH512 = +0.214`; `A5 G−S = +0.153`; `A3 = +0.086`; `T1 Top-20% Bal +0.198 / Sm +0.112` | **`H3b` PASS:** `A4 TF512−VH512 = +0.494 [+0.350, +0.673]`; `A5 G−S = +0.111 [+0.080, +0.143]` (`p>0 < 1e-4`); **`T1 Top-20%` (`n=1,207`) `Bal +0.108 / Sm +0.077`** vs `Bot-80%` `≈ 0` (`+0.006 / −0.002`) | **Fig. 3 / Fig. 8** — Ưu tiên text + đuôi nặng `T1 d_t` xác nhận trên 2 dataset |
| **E6 · Hardware & Dual-Protocol** | Deployment | `AR 17.00` → `Full 13.92` → **`Ret1% 11.08 ms/tok (1.53×)`**; Verify `85.4%`; `sdpa_fallback=0` | **Stream 1 MCQ (`N=100`):** `AR=Full=K256=Ret1% = 56.0%`, **`100.0%` token & letter parity**; **Stream 2 (`M=20`):** `AR 16.95` → `Full 15.92 (1.06×)` → **`Cut 10.71 / TF512 10.75 (1.58×)`**; Verify `88.6%` | **Table 1 & Table 2 / Fig. 9** — Kinh tế phần cứng & parity MCQ chuyển giao nguyên vẹn |

### 2. Bảng Kiểm định Khóa trước R6 — Holm-Bonferroni `α = 0.05` (`10,000×` video-paired bootstrap)

| Hypothesis | Insight | Primary Contrast | Estimate [95% CI] | Gate | `p_raw` | `p_holm` | Reject `H0` |
|---|---|---|---|---|---:|---:|---|
| **H2a** | E2 | Smatched 25K `Mask − V0_Full` | **`+0.489 [+0.403, +0.585]`** | `>= +0.10` | `9.999e-05` | **`0.0005`** | **True** |
| **H2b** | E2 | X7 `MSD-7B d1` 13K `FM−FF / FM−FV0` | **`+0.541 / +0.380`** | both `>= +0.10` | `9.999e-05` | **`0.0005`** | **True** |
| **H3b** | E3 | Smatched int-K `TF512 − VH512` | **`+0.494 [+0.350, +0.673]`** | `>= +0.05` | `9.999e-05` | **`0.0005`** | **True** |
| **H3a** | E3 | Bal Cut 25K `G − S` (`p_gt_0 = 9.999e-05`) | **`+0.111 [+0.080, +0.143]`** | `>= +0.10` | `0.2476` | `0.3808` | False *(strict `H0: μ <= +0.10`)* |
| **H1** | E1 | Pop `Δτ` LOBO `MAE(logK)/MAE(%)` *(raw `τ`: `0.345`)* | **`0.385 [0.152, 1.885]`** | `<= 0.80` | `0.1904` | `0.3808` | False *(bootstrap right tail)* |

**Đọc trung thực 2 giả thuyết không vượt ngưỡng `p_holm < 0.05` dù point estimate vượt rất xa gate:**
- **`H3a` (`G − S = +0.111 [+0.080, +0.143]`):** Chênh lệch dương rất chắc chắn (`p(μ > 0) = 9.999e-05`, dưới ngưỡng CI95 là `+0.080`), point estimate vượt mốc `+0.10`, nhưng test một phía cực chặt khóa trước `H0: μ <= +0.10` không bác bỏ được ở `N=100` do `SE ≈ 0.016`. Không diễn giải thành "không có hiệu ứng" và cũng không đổi ngưỡng sau khi chạy.
- **`H1` (Pop `Δτ` ratio `= 0.385`, Pop `τ` ratio `= 0.345`):** Point estimate thấp hơn ngưỡng `0.80` hơn **2×**, nhưng 2,000 lần bootstrap refit spline 4-knot trên 3 budget cho đuôi phải rộng (`[0.152, 1.885]`) do độ nhạy ngoại suy spline ở biên `r`/`K=2048` trên chỉ 3 điểm budget (`3K, 13K, 25K`). Bằng chứng **không phụ thuộc spline (spline-free)** qua drift ghép cặp video `Δτ(25K) − Δτ(3K)` bác bỏ `H0` sạch sẽ (xem Phần 2.2).

**Nguyên tắc tách bạch 3 tầng bằng chứng:**
- **Observation (`E1`, phần `A3` của `E3`):** Mô tả `τ` biến thiên theo `K` hoặc cấu trúc lịch sử; không tự suy ra nhân quả hay tốc độ thực.
- **Mechanism (`E2`, `A4/A5` của `E3`, `T1 d_t`):** Can thiệp có kiểm soát (khóa `Q` tầng 1, tráo/che KV sau projection và RoPE, exact 2-cache sharing trên MSD); tách rõ tác động trực tiếp tại query với lan truyền qua cache nhiều lớp.
- **Deployment (`E6`):** Đo `ms/token` thực trên RTX 3090 độc quyền với `vdflash_fa` (`sdpa_fallback = 0`), tách đủ 6 bộ đếm thời gian, kiểm tra `exact_parity` và accuracy MCQ chính thức riêng biệt với long-decode.

---

## Phần 1 — Thiết lập Thực nghiệm Tổng hợp & Kiểm định Chất lượng (`R5 + R6`)

### 1.1 Tổng hợp Cohort, Checkpoint & Kiểm soát Môi trường

| Hạng mục | Tầng 1 / R5 (`VideoDetailCaption`) | Tầng 2 / R6 (`Video-MME` + `X7`) |
|---|---|---|
| **Dataset & phân tầng** | `48f` landscape (`13` 4:3 + `12` 16:9 = `N=25` replay; `N=10` systems) | `lmms-eval/Video-MME` (`483` eligible, loại `117` file `>250 MB`), chọn phân tầng **`N=100`** (`50 medium + 50 long`, `5` lô × `20` video) |
| **Dual-Protocol** | Không áp dụng (caption mở) | **Stream 1:** prompt MCQ chính thức 1 chữ cái (`AR/Full/K256/Ret1%`, `N=100`) · **Stream 2:** prompt giải thích chi tiết **bỏ `Options:`** (`136–256` tok, **`6,033` anchors**) |
| **Ghép cặp donor (`SwapV`)** | `12` chu trình rời nhau (0 self-swap), khớp tuyệt đối `video_grid_thw` | `0` singletons; kiểm tra exact `vis_idx` + spatial M-RoPE `pos[1:]` (xoay donor `K` về khung `pos[0]` của recipient; `V` không RoPE) |
| **Shared Batch `X7` & `E6`** | `A2-M` (`MSD-3B d5`) & `F4` trên `N=10` | `Batch 1` (**`M=20`**) dùng chung trajectory cho `X7 MSD-3B/7B` (`3K/13K_C`) và `E6` Stream 2 (`10×3 + 10×1 = 240` runs) |
| **Kiểm định kỹ thuật** | `80/80` pytest; `q1_full_diff_max=0.0`; `bridge_top1=0.9833`; `sdpa_fallback=0` | **`13/13` pytest** (gồm 2 unit test mới hậu R6); `o_v0_err_max <= 2.48e-5`; `sdpa_fallback=0` (Stream 1: `400/400`, Stream 2: `240/240`) |
| **Quản lý ổ cứng & VRAM** | `0 B` hidden state disk; `results/final_v22_r5/` ~`16 MB` | Pair-Cycle RAM streaming; xóa toàn bộ `.mp4` tạm (`84 GiB` trống); peak VRAM `10.67 GiB` (`3B`), `18.97 GiB` (`7B`), `14.24 GiB` (`E6 3090`) |

### 1.2 Checkpoint Đã Khôi phục & Xác minh Tải (`checkpoint_audit.json`)
- **`DFlash-Smatched`** (`3.53 GB`, `3` lớp, `block_size=16`): `artifacts/outputs-sparrow-dflash-3b/.../step6372/training_state.pt` (`load_ok = true`).
- **`DFlash-Bal`** (`3.53 GB`, `3` lớp, `block_size=16`): `dataset/qwen25vl-3b-depth1-depth3/.../training_state.pt` (`load_ok = true`).
- **`MSD-3B d5`** (`1.41 GB`, `5` lớp, `rope_mode="1d"`): `checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/.../pytorch_model.bin` (`load_ok = true`).
- **`MSD-7B d1`** (`1.61 GB`, `1` lớp, `hidden=3584, heads=28, kv=4`): `artifacts/MSD-Qwen2.5VL-7B-Instruct/pytorch_model.bin` (`load_ok = true`).
- **`Qwen/Qwen2.5-VL-7B-Instruct`** (`16.58 GB`, `5` shards safetensors trong HF cache, `load_ok = true`).
- **Selector chuẩn duy nhất:** `src/infer/adaptive_visual_retention.py` (nguyên văn số nguyên `K` cho Fixed-K; `ceil(r × L)` cho `%`).

---

## Phần 2 — Insight E1 (Observation): Luật Suy giảm Theo Số Token Tuyệt đối `K` & Chuyển Dataset

![Insight E1 on Video-MME R6: Collapse vs Absolute K, Divergence vs Percentage, and Spline-Free Paired Drift](figures/fig6_r6_e1_klaw_videomme.png)

### 2.1 Bảng 30 Ô Thực nghiệm trên `Video-MME` (`DFlash-Smatched`, `N=100`, anchor-level mean)

| Arm | Budget `3K` (`L ≈ 3,038`) | Budget `13K_C` (`L ≈ 11,742`) | Budget `25K` (`L ≈ 24,298`) | Độ trôi `τ(25K) − τ(3K)` |
|---|---|---|---|---:|
| **Cut** (`K=0`) | `1.638` (`K=0`, `0.0%`) | `1.615` (`K=0`, `0.0%`) | `1.593` (`K=0`, `0.0%`) | `−0.045` *(nền trajectory)* |
| **K64** | `1.632` (`K=64`, `2.1%`) | `1.611` (`K=64`, `0.5%`) | `1.590` (`K=64`, `0.3%`) | `−0.042` |
| **K256** | `1.616` (`K=256`, `8.4%`) | `1.608` (`K=256`, `2.2%`) | `1.574` (`K=256`, `1.1%`) | `−0.042` |
| **K512** | `1.587` (`K=512`, `16.9%`) | `1.586` (`K=512`, `4.4%`) | `1.564` (`K=512`, `2.1%`) | `−0.023` |
| **K2048** | **`1.482`** (`K=2,048`, `67.4%`) | **`1.497`** (`K=2,048`, `17.4%`) | **`1.492`** (`K=2,048`, `8.4%`) | **`+0.010` (spread `0.015`!)** |
| **r1%** | `1.632` (`K=31`, `1.0%`) | `1.618` (`K=118`, `1.0%`) | `1.576` (`K=243`, `1.0%`) | `−0.056` |
| **r5%** | `1.621` (`K=153`, `5.0%`) | `1.577` (`K=587`, `5.0%`) | `1.536` (`K=1,215`, `5.0%`) | `−0.085` |
| **r10%** | `1.610` (`K=304`, `10.0%`) | `1.538` (`K=1,174`, `10.0%`) | `1.472` (`K=2,431`, `10.0%`) | **`−0.138`** |
| **r25%** | `1.569` (`K=759`, `25.0%`) | `1.462` (`K=2,936`, `25.0%`) | `1.344` (`K=6,075`, `25.0%`) | **`−0.225` (gấp `15×` K2048!)** |
| **Full** | `1.417` (`K=3,038`, `100.0%`) | `1.204` (`K=11,742`, `100.0%`) | `0.945` (`K=24,298`, `100.0%`) | **`−0.471`** |

*(Số liệu đối chiếu Tầng 1 / R5 trên `VDC` `N=25`: xem [`Bao_cao_Toan_dien_Insights_R5_Decision_Gate.md`](Bao_cao_Toan_dien_Insights_R5_Decision_Gate.md), `K2048: 1.350 / 1.201 / 1.334`, `Full: 1.299 / 0.988 / 0.914`.)*

### 2.2 Kiểm định LOBO Khớp R5 & Bằng chứng Không Phụ thuộc Spline (`Δτ(25K) − Δτ(3K)`)

**So sánh minh bạch 3 ước lượng LOBO (`knots=4, lam=1e-3`, common support `K <= 2048`):**

| Estimator | Dataset | `MAE(logK)` | `MAE(%)` | Ratio `logK / %` | Ghi chú phương pháp |
|---|---|---:|---:|---:|---|
| **R5 Pop `τ`** | `VDC` (`N=25`) | `0.0902` | `0.1299` | **`0.695`** | Ước lượng gốc Decision Gate |
| **R5-matched Pop `τ`** | `Video-MME` (`N=100`) | `0.0189` | `0.0547` | **`0.345`** | Khớp đúng công thức R5 (nhanh gấp `2.9×`) |
| **Pop `Δτ = τ − τ_Cut` (Primary R6)** | `Video-MME` (`N=100`) | `0.0122` | `0.0316` | **`0.385 [0.152, 1.885]`** | Loại bỏ độ lệch nền `Cut` giữa 3 budget; `p_boot = 0.190` |
| *Uncentered per-video sensitivity* | `Video-MME` (`N=100`) | `0.4532` | `0.4683` | *`0.968`* | *Bị nhiễu phương sai liên-video (`SD ≈ 0.45`) che lấp đường cong* |

**Kiểm định trực tiếp không dùng spline — Video-paired drift `Δτ(25K) − Δτ(3K)` (`N=100`, `10,000×` bootstrap):**

| Arm Fixed-K | `Δτ(25K) − Δτ(3K)` [95% CI] | Arm Percentage | `Δτ(25K) − Δτ(3K)` [95% CI] |
|---|---|---|---|
| **K64** | `+0.003 [−0.011, +0.017]` | **r1%** | `−0.009 [−0.027, +0.009]` |
| **K256** | `+0.006 [−0.021, +0.035]` | **r5%** | **`−0.037 [−0.072, −0.003]`** |
| **K512** | `+0.023 [−0.015, +0.064]` | **r10%** | **`−0.090 [−0.141, −0.040]`** |
| **K2048** | `+0.059 [−0.008, +0.132]` | **r25%** | **`−0.179 [−0.257, −0.102]`** |
| | | **Full** | **`−0.425 [−0.560, −0.297]`** |

- **Tương phản tổng hợp `mean(|drift|` ở `r5%, r10%, r25%`) trừ `mean(|drift|` ở `K64..K2048)`:** **`+0.058 [+0.027, +0.092]`** (hoàn toàn dương, tách khỏi 0).
- **Đối chứng trên checkpoint thứ hai — `DFlash-Bal` 25K (anchor-level / video-level):**
  - `VDC` R5 (`N=25`): `Full = 1.310 / 1.300`, `Cut = 1.319 / 1.308`, **`K256 = 1.351 / 1.340`**, **`Ret10 = 1.388 / 1.385`**.
  - `Video-MME` R6 (`N=100`): `Full = 1.437 / 1.430`, `Cut = 1.591 / 1.581`, **`K256 = 1.604 / 1.594`**, **`Ret10 = 1.606 / 1.594`**.
  - *Hàm ý:* Khống chế `K` nhỏ (`K=256`) không chỉ cứu `Smatched` mà còn vượt rõ cả `Full` lẫn `Cut` trên `DFlash-Bal` ở cả hai dataset (ngang hoặc sát `Ret10` vốn giữ tới `~2,431` visual token ở 25K).
- **Ý nghĩa cốt lõi:** Bất kể chiều dài visual context `L` tăng **`8×`** (`3.0K → 24.3K`), mọi arm Fixed-K đều giữ nguyên `Δτ` so với `Cut` (4/4 CI cắt 0). Ngược lại, mọi arm tỷ lệ từ `r5%` trở lên đều tụt có ý nghĩa thống kê khi `L` tăng. Do đó thiết kế retention bắt buộc phải bị chặn theo **`K` tuyệt đối**, không phải `%`.

### 2.3 Đối chứng `A1b` (`24f hi-res 13K_A` trừ `48f lo-res 13K_C`, ngân sách xấp xỉ)

| Arm | `VDC` R5 (`N=25`) [95% CI] | `Video-MME` R6 (`N=100`) [95% CI] |
|---|---|---|
| **Cut** | `+0.063 [−0.045, +0.169]` (`SD=0.283`) | `−0.104 [−0.297, +0.075]` (`SD=0.952`) |
| **K256** | `+0.065 [−0.041, +0.174]` (`SD=0.284`) | `−0.097 [−0.290, +0.083]` (`SD=0.953`) |
| **r10%** | `+0.089 [−0.024, +0.206]` (`SD=0.303`) | `−0.077 [−0.268, +0.100]` (`SD=0.934`) |
| **Full** | `+0.039 [−0.056, +0.130]` (`SD=0.246`) | `−0.064 [−0.223, +0.086]` (`SD=0.786`) |

*Mức lệch ngân sách thực tế & giới hạn bắt buộc ghi:*
- **`VDC` R5:** `0/25` video khớp tuyệt đối `L_A == L_C` (nhóm `4:3` lệch `4.07%`, nhóm `16:9` lệch `15.15%`).
- **`Video-MME` R6:** `0/100` video khớp tuyệt đối (`mean L_A = 12,151` vs `mean L_C = 11,734`; `rel_diff mean = 4.45%`, `median = 5.00%`, `max = 5.00%`).
- Cả hai dataset đều có CI cắt 0 và `SD` liên-video cao (`SD = 0.79–0.95` trên `Video-MME` do khác biệt trajectory giữa 24f vs 48f). `A1b` là đối chứng **ngân sách xấp xỉ (approx budget)**; **cấm tuyên bố iso-L chính xác**.

---

## Phần 3 — Insight E2 (Mechanism): Softmax Dilution, Logit Debiasing & Chiều sâu Kiến trúc `MSD-3B d5 vs MSD-7B d1`

![Insight E2 Mechanism: DFlash 25K Contrasts, Logit Debiasing Transfer, and X7 MSD-3B d5 vs MSD-7B d1](figures/fig7_r6_e2_mechanism_msd_3b_7b.png)

### 3.1 Kiểm chứng Bất biến Đại số & 4 Contrast Nhân quả trên `DFlash` (25K)

Trên mọi can thiệp KV sau projection và RoPE, đẳng thức cố định `Q` tầng 1 $o_{V0} = (1 - p_V) \cdot o_{\text{Mask}}$ với $p_V = \sigma(D_h)$ được xác nhận trên BF16 thực:
- **`VDC` R5:** `o_V0 max_err = 1.62e-5` (`Smatched`, `D_h=+0.021, p_V=0.536`) / `1.81e-5` (`Bal`, `D_h=−0.688, p_V=0.421`).
- **`Video-MME` R6:** `o_V0 max_err = 1.91e-5` (`Smatched`, **`D_h=+0.917, p_V=0.637`**) / `2.48e-5` (`Bal`, **`D_h=−0.427, p_V=0.461`**).

**Bằng chứng khuếch đại dilution theo chiều sâu lớp ngay trong `DFlash` (3 lớp, Full 25K):**

| Model | Dataset | `p_V` tầng 0 → TB 3 lớp | `D_h` tầng 0 → TB 3 lớp | Diễn giải |
|---|---|---:|---:|---|
| **`DFlash-Smatched`** | `VDC` R5 | `0.414` → **`0.536`** | `−1.252` → **`+0.021`** | Khối lượng visual tăng `+12.2` điểm % qua các lớp |
| **`DFlash-Smatched`** | `Video-MME` R6 | `0.466` → **`0.637`** | `−0.654` → **`+0.917`** | Khối lượng visual tăng **`+17.1` điểm %** qua các lớp |
| **`DFlash-Bal`** | `VDC` R5 | `0.326` → **`0.421`** | `−1.875` → **`−0.688`** | Tăng `+9.5` điểm % (nền thấp hơn `Smatched`) |
| **`DFlash-Bal`** | `Video-MME` R6 | `0.359` → **`0.461`** | `−1.553` → **`−0.427`** | Tăng `+10.2` điểm % (nền thấp hơn `Smatched`) |

*(Hiện tượng `p_V` leo thang từ tầng 0 lên trung bình 3 lớp trong `DFlash` khớp nhất quán với phát hiện `MSD-3B (d=5)` có tương tác lan truyền cache siêu cộng ở Phần 3.3.)*

**Giá trị trung bình thô từng arm trên `Video-MME` 25K (`N=100`, video-level mean):**
- `DFlash-Smatched`: `Full=0.941`, `V0_Full=1.099`, `Mask=Cut=1.588`, `r10%=1.471`, `V0_Ret10=1.492`, `SwapV_Ret10=1.457`, `SwapKV_Ret10=1.466`.
- `DFlash-Bal`: `Full=1.430`, `V0_Full=1.347`, `Mask=Cut=1.581`, **`r10%=1.594`**, `V0_Ret10=1.562`, `SwapV_Ret10=1.567`, `SwapKV_Ret10=1.547`.

| Contrast 25K | `Smatched` (`VDC`, `N=25`) | `Smatched` (`VMME`, `N=100`) | `Bal` (`VDC`, `N=25`) | `Bal` (`VMME`, `N=100`) |
|---|---|---|---|---|
| **`Mask − V0_Full`** *(dilution + lan truyền)* | `+0.319 [+0.262, +0.382]` | **`+0.489 [+0.403, +0.585]`** (`H2a✓`) | `+0.176 [+0.139, +0.215]` | **`+0.234 [+0.185, +0.294]`** |
| **`Ret10 − SwapV`** *(V đúng cặp, cùng K)* | `+0.027 [−0.004, +0.058]` | `+0.014 [−0.001, +0.028]` | **`+0.109 [+0.057, +0.157]`** | **`+0.027 [+0.007, +0.047]`** |
| **`SwapV − V0_Ret10`** *(V ngoại lai, cùng K)* | `−0.010 [−0.035, +0.013]` | **`−0.035 [−0.059, −0.013]`** | `+0.005 [−0.031, +0.042]` | `+0.004 [−0.011, +0.020]` |
| **`SwapKV − SwapV`** *(lệch K của donor)* | `−0.028 [−0.060, +0.002]` | `+0.009 [−0.005, +0.023]` | `−0.005 [−0.034, +0.021]` | **`−0.020 [−0.035, −0.005]`** |

**Kết luận chuyển giao:** Softmax dilution (`Mask − V0_Full`) còn **lớn hơn trên `Video-MME`** ở cả hai checkpoint (`+0.489` Smatched, `+0.234` Bal). Trong khi đó, lợi ích trung bình của V đúng cặp (`Ret10 − SwapV`) **vẫn phụ thuộc checkpoint** và giảm xuống `+0.027` trên `Bal` Video-MME do phần lớn anchor trong 256 token không nhạy hình ảnh (xem đối chứng `T1 d_t` ở Phần 4.2).

### 3.2 Đường cong Dose-Response Logit Debiasing (`Smatched`, Full 25K, `K_0 = 400`, anchor-level mean)

| `α` | `VDC` R5: `τ` / `p_V` / `D_h` (`Cut = 1.362`) | `Video-MME` R6: `τ` / `p_V` / `D_h` (`Cut = 1.593`) |
|---:|---|---|
| **`0.0` (Full)** | `0.914` / `0.536` / `+0.021` | `0.945` / `0.637` / `+0.917` |
| **`0.5`** | `1.324` / `0.201` / `−2.361` | `1.446` / `0.270` / `−1.944` |
| **`1.0`** | **`1.364`** / `0.051` / `−4.445` | `1.573` / `0.076` / `−4.261` |
| **`1.5`** | **`1.367`** / `0.010` / `−6.503` | **`1.596`** / `0.017` / `−6.351` |

*Ý nghĩa:* Trên **cả hai dataset**, chỉ dịch log-odds visual (`visual_logit_bias`) mà **không xóa một visual key nào** đều phục hồi toàn bộ điểm acceptance về **vượt nhẹ `Cut`** (`+0.651` trên Video-MME: `0.945 → 1.596` vs `Cut 1.593`; `+0.453` trên VDC: `0.914 → 1.367` vs `Cut 1.362`). Đây là bằng chứng nhân quả trực tiếp nhất khẳng định cơ chế softmax competition.

### 3.3 Phát hiện Kiến trúc Chéo Quy mô & Chiều sâu: `X7 MSD-3B (d=5)` vs `MSD-7B (d=1)` (`M=20`, exact 2-cache sharing)

| Model (Layers) | Budget (Peak VRAM) | `FF / FV0 / MF / FM / MM` | `FM − FF` (direct) | `FM − FV0` (dilution) | `MM − FM` (cache) | `MF − FF` (cache@F) | 2-Way Interaction |
|---|---|---|---:|---:|---:|---:|---:|
| **`MSD-3B` (`d=5`)** | `3K` (`8.47 GiB`) | `1.597 / 1.760 / 1.663 / 1.784 / 1.867` | **`+0.187`** `[+0.114, +0.261]` | `+0.024` `[−0.016, +0.064]` | `+0.082` `[−0.015, +0.171]` | **`+0.066`** `[+0.007, +0.117]` | `+0.016` `[−0.066, +0.108]` |
| **`MSD-3B` (`d=5`)** | `13K` (`10.67 GiB`) | `0.332 / 0.461 / 0.431 / 1.044 / 1.489` | **`+0.712`** `[+0.603, +0.808]` | **`+0.583`** `[+0.468, +0.696]` | **`+0.445`** `[+0.199, +0.735]` | **`+0.098`** `[+0.053, +0.143]` | **`+0.347`** `[+0.119, +0.618]` |
| **`MSD-7B` (`d=1`)** | `3K` (`16.70 GiB`) | `1.182 / 1.292 / 1.182 / 1.492 / 1.492` | **`+0.310`** `[+0.240, +0.380]` | **`+0.200`** `[+0.136, +0.261]` | **`≡ 0.000`** | **`≡ 0.000`** | **`≡ 0.000`** |
| **`MSD-7B` (`d=1`)** | `13K` (`18.97 GiB`) | `0.874 / 1.036 / 0.874 / 1.416 / 1.416` | **`+0.541`** `[+0.464, +0.620]` **`(H2b✓)`** | **`+0.380`** `[+0.297, +0.455]` **`(H2b✓)`** | **`≡ 0.000`** | **`≡ 0.000`** | **`≡ 0.000`** |

*(Tham chiếu Tầng 1 / R5 trên `VDC 25K`, `N=10`, `MSD-3B d5`: `FM−FF = +0.828`, `FM−FV0 = +0.815`, `MM−FM = +0.165 [−0.023, +0.314]`, `interaction = +0.097`.)*

**Hai phát hiện cơ chế cấp top-tier từ `X7`:**
1. **Direct query dilution chuyển quy mô mạnh sang Target 7B:** Trên `MSD-7B d1` ở `13K`, chặn visual tại query trực tiếp tăng `τ` **`+0.541` (`FM−FF`)** và **`+0.380` (`FM−FV0`)** — pass **`H2b`** (`p_holm = 0.0005`).
2. **Tách biệt bất biến kiến trúc giữa `d=1` và `d=5`:**
   - Ở `MSD-7B` (**1 lớp**), text K/V cache lớp 0 chỉ phụ thuộc trực tiếp vào hidden states từ Target model nên không có đường lan truyền qua nhiều lớp draft: **`MM − FM ≡ 0.000`** và **`MF − FF ≡ 0.000`** chính xác tuyệt đối trên cả `20/20` video ở cả `3K` và `13K`, cô lập hoàn toàn **dilution trực tiếp 1 lớp**.
   - Ngược lại, ở `MSD-3B` (**5 lớp**) tại `13K` (`M=20`), lan truyền qua cache nhiều lớp **khuếch đại dilution siêu cộng**: **`MM − FM = +0.445 [+0.199, +0.735]`**, **`MF − FF = +0.098 [+0.053, +0.143]`**, và **`interaction_2way = +0.347 [+0.119, +0.618]`**!
   - *Ranh giới tuyên bố bắt buộc:* Do `MSD-7B` có `1` lớp còn `MSD-3B` có `5` lớp, không quy toàn bộ khác biệt `MM−FM` cho kích thước mô hình `3B→7B`; đây là **khác biệt chiều sâu kiến trúc (`depth confound: d=1 vs d=5`)**.

---

## Phần 4 — Insight E3 (Mechanism + Allocation) & Phân tầng Đuôi nặng `T1 d_t`

![Insight E3 Transfer: A4 Exact Int-K Iso-512, A5 Bal Cut 25K, and T1 d_t Heavy-Tail Stratification](figures/fig8_r6_e3_allocation_t1_transfer.png)

### 4.1 Ba Bằng chứng Phân bổ Text vs Visual Xuyên Dataset

| Thí nghiệm | `VDC` R5 (`N=25`) | `Video-MME` R6 (`N=100`) | Ý nghĩa |
|---|---|---|---|
| **`A4` exact int-K Iso-512 (`Smatched` 25K)** | `TF512 = 1.345` (`354.8V/157.2T`), `VH512 = 1.132` (`461.2V/50.8T`), `Cut = 1.344` | **`TF512 = 1.578`** (anchor `1.581`; `311.4V/200.6T`), **`VH512 = 1.084`** (anchor `1.066`; `425.9V/86.1T`), `Cut = 1.588` (anchor `1.593`) | Mọi `6,033` anchor đều đúng `kept_vis + kept_txt == 512` |
| **`A4`: `TF512 − VH512`** | **`+0.214 [+0.147, +0.301]`** | **`+0.494 [+0.350, +0.673]`** (**`H3b` PASS, `p_holm = 0.0005`**) | Mạnh **gấp `2.3×`** trên `Video-MME`; ưu tiên text thắng áp đảo |
| **`A4`: `TF512 − Cut`** | `+0.001 [−0.020, +0.023]` | **`−0.010 [−0.026, +0.006]`** | Hòa `Cut` trên cả 2 dataset → **Allocation Insight, không làm Method** |
| **`A5` (`Bal` Cut 25K, `G/N/S/A` vid-mean)** | `G=1.308, N=1.175, S=1.155, A=1.142` | `G=1.581, N=1.491, S=1.469, A=1.488` | Ngay cả khi cắt sạch visual KV, `H[T]` vẫn mang tín hiệu video thật |
| **`A5`: `G − S` / `G − A` / `G − N`** | `+0.153` / `+0.166` / `+0.133` | **`+0.111 [+0.080, +0.143]`** (`p>0<1e-4`) / `+0.093` / `+0.090` | Strict `H0: μ <= +0.10` (`p_holm=0.381`), hiệu ứng `> 0` cực chắc |
| **`A3` (`Bal` history 25K)** | **`Recent32 − Uniform32 = +0.086 [+0.035, +0.137]`** | *(chỉ chạy lịch sử R5, không lặp lại)* | Token văn bản gần nhất có giá trị dự đoán vượt trội |

### 4.2 Phân tầng Đuôi nặng Độ nhạy Thị giác `T1 d_t` (`variant == 'S'`)

`d_t = log p_T(y_t | V_real, y_<t) − log p_T(y_t | V_swap, y_<t)`:
- **`VDC` R5 (`n = 1,390` anchors):** `d_t_slot1` `[P10..P90] = [−0.196, −0.034, +0.020, +0.364, +1.307]`, **`P80 = +0.521`**; `d_t_mean15` `[P10..P90] = [−0.004, +0.066, +0.210, +0.483, +0.936]`.
- **`Video-MME` R6 (`n = 6,033` anchors):** `d_t_slot1` `[P10..P90] = [−0.176, −0.031, +0.012, +0.256, +1.130]`, **`P80 = +0.394`**; `d_t_mean15` `[P10..P90] = [−0.026, +0.022, +0.149, +0.443, +0.981]`.

| Contrast `Ret10_real − SwapV` (25K) | `VDC` Top-20% (`n=278`) | `VDC` Bot-80% (`n=1,112`) | `VMME` Top-20% (`n=1,207`) | `VMME` Bot-80% (`n=4,826`) |
|---|---|---|---|---|
| **`DFlash-Bal`** | **`+0.198 [+0.109, +0.289]`** | `+0.087 [+0.033, +0.137]` | **`+0.108 [+0.062, +0.154]`** | **`+0.006 [−0.012, +0.025]`** |
| **`DFlash-Smatched`** | **`+0.112 [+0.038, +0.187]`** | `+0.016 [−0.028, +0.061]` | **`+0.077 [+0.040, +0.114]`** | **`−0.002 [−0.018, +0.013]`** |

*Phát hiện quyết định cho Paper:* Trên **cả hai dataset và cả hai checkpoint**, gần như toàn bộ lợi ích của visual KV đúng cặp tập trung ở **đuôi nặng Top-20% `d_t`** (trung vị `d_t_slot1 ≈ +0.01–0.02`). Trên `Video-MME`, lợi ích ở 80% anchor còn lại **sụp xuống đúng 0** (`+0.006` trên `Bal`, `−0.002` trên `Smatched`), giải thích trọn vẹn vì sao `Ret10 − SwapV` toàn cục nhỏ nhưng **không được phép cắt bỏ visual mù quáng (`Cut`)** nếu muốn giữ độ chính xác trên các token phụ thuộc thị giác.

---

## Phần 5 — Insight E6 (Deployment): Table 1 Kinh tế Phần cứng & Table 2 Dual-Protocol Transfer

![Insight E6 Deployment Transfer: Stream 1 Official MCQ Parity, Stream 2 Latency, and Break-Even Frontier](figures/fig9_r6_e6_deployment_dual_protocol.png)

### 5.1 Table 1 — Kinh tế Phần cứng Độc quyền RTX 3090 (`Smatched G63 25K`, `vdflash_fa`, `sdpa_fallback=0`)

| Dataset | Arm | `ms/tok` | Speedup | `τ_eff` | `ms/vòng` | Verify% | Draft% | Compact% | KV Read (MiB) | KV Res (MiB) | Peak Res (GiB) | Exact Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`VDC` R5 (`N=10`, 3 rep)** | AR | `17.00` | `1.00×` | — | — | — | — | — | — | — | — | `1.000` |
| **`VDC` R5** | Full | `13.92` | `1.22×` | `2.805` | `38.93` | `86.1%` | `9.8%` | `2.3%` | `6,484.9` | `72.71` | `14.78` | `0.100` |
| **`VDC` R5** | TF512_dyn | `11.67` | `1.46×` | `3.320` | `39.19` | `85.3%` | `6.9%` | `2.3%` | `114.3` | `2.23` | `14.78` | `0.100` |
| **`VDC` R5** | Ret10% | `11.38` | `1.49×` | `3.280` | `39.32` | `85.1%` | `6.9%` | `2.3%` | `567.8` | `8.02` | `14.78` | `0.000` |
| **`VDC` R5** | Cut | `11.21` | `1.52×` | `3.400` | `38.85` | `86.2%` | `6.8%` | `2.3%` | `35.6` | `0.85` | `14.78` | `0.000` |
| **`VDC` R5** | K256 | `11.15` | `1.52×` | `3.413` | `39.42` | `84.9%` | `6.7%` | `2.3%` | `89.0` | `1.58` | `14.78` | `0.000` |
| **`VDC` R5** | **`Ret1%`** | **`11.08`** | **`1.53×`** | **`3.413`** | **`39.17`** | **`85.4%`** | **`6.7%`** | **`2.3%`** | **`86.5`** | **`1.56`** | `14.78` | `0.100` |
| **`VMME` R6 (`M=20`)** | AR | `16.95` | `1.00×` | `1.000` | — | — | — | — | — | — | — | `1.000` |
| **`VMME` R6** | Full | `15.92` | `1.06×` | `2.569` | `38.89` | `86.0%` | `9.7%` | `2.3%` | `6,869.3` | `71.97` | `14.24` | `0.100` |
| **`VMME` R6** | Ret1% | `10.80` | `1.57×` | `3.513` | `37.70` | `88.6%` | `7.0%` | `2.4%` | `87.9` | `1.63` | `14.24` | `0.150` |
| **`VMME` R6** | K256 | `10.80` | `1.57×` | `3.533` | `37.70` | `88.6%` | `7.0%` | `2.4%` | `91.2` | `1.68` | `14.24` | `0.100` |
| **`VMME` R6** | TF512_dyn | `10.75` | **`1.58×`** | `3.625` | `37.81` | `88.3%` | `7.2%` | `2.4%` | `101.3` | `2.18` | `14.24` | `0.100` |
| **`VMME` R6** | **`Cut`** | **`10.71`** | **`1.58×`** | **`3.626`** | **`37.74`** | **`88.6%`** | **`7.0%`** | **`2.4%`** | **`41.6`** | **`0.94`** | `14.24` | `0.050` |

- **Đối chứng triển khai trên `DFlash-Bal` (`VDC` R5 `F4-B2`, `G63 25K`, `N=10`):** Trái ngược với `Smatched`, trên `Bal` nhánh **`Full` (`11.62 ms/tok`, `τ=3.373`) lại nhanh hơn `Cut` (`11.76 ms/tok`, `τ=3.223`)**. Đây là bằng chứng triển khai trực tiếp chứng minh **`Cut` không an toàn làm chiến lược mặc định đa-checkpoint**.
- **Lưu lượng & VRAM:** Khống chế `K` từ `Full` xuống `Ret1%` giảm lưu lượng đọc Draft KV **`75.0×`** trên `VDC` (`6,484.9 → 86.5 MiB`) và **`78.1×`** trên `Video-MME` (`6,869.3 → 87.9 MiB`), giảm KV resident **`46.6× / 44.2×`**, nhưng peak VRAM toàn cục vẫn phẳng (`14.78 / 14.24 GiB`) vì Target KV (`~866–874 MiB`) và weights thống trị. *(Tree Build `0.9–1.0%`, Mask Build `0.3%`, Prefill `7.50–7.57 s` trên `Video-MME`.)*
- **Đường hòa vốn triển khai ($\tau \ge (\tau_{\text{base}}/0.95)\times(1+\text{overhead})$):**

| Overhead thêm / vòng | `VDC` vs `Ret1%` (`τ_base = 3.413`): `τ` cần (`>=5%`) | `VMME` vs `Cut` (`τ_base = 3.626`): `τ` cần (`>=5%`) | `Δτ` cần trên `VMME` |
|---:|---:|---:|---:|
| **`0%`** | `3.593` (`+0.180`) | **`3.817`** | **`+0.191`** |
| **`5%`** | `3.772` (`+0.359`) | **`4.008`** | **`+0.382`** |
| **`10%`** | `3.952` (`+0.539`) | **`4.199`** | **`+0.573`** |
| **`20%`** | `4.311` (`+0.898`) | **`4.580`** | **`+0.954`** |

### 5.2 Table 2 — Kiểm chứng Chuyển giao Dual-Protocol (`Stream 1` Official MCQ vs `Stream 2` Parity)

| Arm (`Stream 1`, `N=100`, RTX 3090 excl.) | Official Acc | Medium (`N=50`) | Long (`N=50`) | Letter Agree w/ AR | Exact Token Parity | Prefill (s) | `ms/tok` | `sdpa_fb` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **AR** | **`0.560`** | `0.640` | `0.480` | `1.000` | `1.000` | `7.54` | `9.13` | `0` |
| **Full** | **`0.560`** | `0.640` | `0.480` | **`1.000`** | **`1.000`** | `7.61` | `31.20` | `0` |
| **K256** | **`0.560`** | `0.640` | `0.480` | **`1.000`** | **`1.000`** | `7.62` | `19.37` | `0` |
| **Ret1%** | **`0.560`** | `0.640` | `0.480` | **`1.000`** | **`1.000`** | `7.55` | `19.37` | `0` |

*Giải thích quan trọng:*
1. Trên **`Stream 1` (MCQ 1–2 token chính thức)**, speculative decoding đạt **`100.0%` exact token & letter parity** và **giữ nguyên `56.0%` accuracy**. *(Chú ý: `ms/tok` trên 1–2 token cao hơn AR do overhead 1 vòng verify/draft; lợi ích speedup nằm ở sinh chuỗi dài `Stream 2`, đạt **`1.57–1.58×`**.)*
2. Trên **`Stream 2` (chuỗi mô tả tự do `mean n_tokens ≈ 239–249`, KHÔNG PHẢI accuracy chính thức)**:
   - Cột `Exact Parity` trong Table 1 là **video-weighted (`0.050–0.150`)**; nếu tính **run-weighted (`40` runs/arm: `10×3 + 10×1`)** là: `Full = 0.050` (`median first_div pos = 23.5`), `K256 = 0.050` (`pos = 56.0`), `Cut = 0.075` (`pos = 39.0`), `TF512_dyn = 0.100` (`pos = 78.0`), `Ret1% = 0.125` (`pos = 56.0`).
   - Nguyên nhân gốc là **nhiễu tích lũy BF16 (~1–2 ULP ≈ `0.125–0.25`) giữa GEMV (`q=1`) và GEMM (`q=16/64`)** tại `2–11` vị trí hòa điểm (`margin < 0.10`), đã được xác nhận bằng kiểm định Target-only ở R5 ([`parity_bf16_diagnosis.json`](../../results/final_v22_r5/parity_bf16_diagnosis.json): `likely_mask_or_rope_bug = false`, `tree_fa − tree_sdpa max = 0.25`, `linear` cũng lệch ngang `G30/G63`).

---

## Phần 6 — Tóm tắt Phụ lục (`E5`, `E4`, `E7`), Ranh giới Tuyên bố & Ràng buộc Thiết kế Method

### 6.1 Liên kết Phụ lục Đã Khóa (chi tiết ở [`Bao_cao_Toan_dien_Insights_R5_Decision_Gate.md`](Bao_cao_Toan_dien_Insights_R5_Decision_Gate.md))
- **`E5` (Appendix / Discussion — bỏ conditional redraft):** Tương tác cây-visual đảo dấu giữa 2 checkpoint (`Smatched I = +0.183 [+0.104, +0.266]` vs `Bal I = −0.174 [−0.291, −0.069]`), hệ quả trực tiếp của việc `Bal` giữ được lợi ích V đúng cặp.
- **`E4` (Appendix — Clean Negative, STOP R6):** Tại `K=256`, `L18AttnTop256` (`−0.005 / −0.025`) và `MeanPool256` (`−0.012 / −0.027`) không thắng `Static256` và còn hại nhất trên Top-20% `d_t` (`−0.078 / −0.083`).
- **`E7` (Appendix — Clean Negative, STOP R6):** Oracle 4 cây chỉ `+0.116`; OOF router `pre_draft = −0.006 [−0.016, +0.004]`, `pre_verify = −0.004`. `Default(12,15)` đã sát biên trên.

### 6.2 Ranh giới Tuyên bố Bắt buộc khi Viết Paper (Claim Boundaries)

| Được phép tuyên bố (Allowed) | Cấm tuyên bố (Forbidden) |
|---|---|
| `τ` sụp đổ theo số token tuyệt đối `K` (`LOBO 0.695` VDC, `0.345/0.385` Video-MME; paired drift `K64..K2048` cắt 0 vs `r5%..Full` âm) | Cấm tuyên bố `H1` vượt `p_holm < 0.05` theo bootstrap spline 3-budget |
| Softmax dilution chuyển sang `Video-MME` (`H2a +0.489`) và `MSD-7B d1` (`H2b +0.541 / +0.380`); logit debiasing vượt `Cut` không xóa key | Cấm quy toàn bộ khác biệt `MM−FM` (`MSD-3B d5 +0.445` vs `MSD-7B d1 ≡ 0`) cho kích thước mô hình `3B→7B` (confound `d=5 vs d=1`) |
| Trong ngân sách `512` int-K, ưu tiên text thắng áp đảo (`A4 +0.214` VDC, **`+0.494` VMME**); lợi ích V đúng cặp tập trung ở Top-20% `d_t` | Cấm gọi `A1b` là `iso-L` chính xác (chỉ approx budget); cấm gọi `A5 G−S` là grounding thuần tuyệt đối; cấm coi `TF512` là method mới |
| `Stream 1` giữ nguyên `56.0%` Video-MME MCQ (`100%` token & letter parity); `Stream 2` đạt `1.53×` (`VDC`) / `1.58×` (`VMME`), Verify chiếm `85.4–88.6%` | Cấm tuyên bố "bit-exact lossless" ở BF16 cho chuỗi 256 token dài; cấm báo cáo số liệu `Stream 2` là accuracy chính thức của `Video-MME` |

### 6.3 Giới hạn Phạm vi Thực nghiệm Thực sự (Reviewer Scope Audit)
Bốn giới hạn dưới đây không làm yếu kết luận của chương Analysis, nhưng cần nêu thẳng trong phần *Limitations / Experimental Scope* của paper:
1. **`E1`:** Quét đủ 30 ô (`3K/13K/25K`) thực hiện trên `DFlash-Smatched`; `DFlash-Bal` hiện mới đo tại `25K` (`Cut/K256/Ret10/Full`).
2. **`E2`:** So sánh `MSD-7B (d=1)` vs `MSD-3B (d=5)` tồn tại `depth confound`; đường cong `logit debiasing` mới đo trên `Smatched` (chưa quét `α` trên `Bal`).
3. **`E3`:** `A3 (Recent32 − Uniform32)` chỉ đo trên `VDC` (`N=25`); `A4` chạy trên `Smatched`, `A5` chạy trên `Bal`.
4. **`E6`:** Profiling tốc độ thật `Stream 2` trên `Video-MME` mới đo `3B / batch=1 / RTX 3090` (chưa đo latency cuối-tới-cuối trên `Bal` tại `Video-MME`, `7B`, hay `A100/H100`).

---

## Phần 7 — Bộ Tóm tắt Trình bày với Co-Authors & Khung Thảo luận Thiết kế Method (`R6-C1`)

### 7.1 Kịch bản Tóm tắt 60 giây (4 câu chốt cho buổi họp nhóm)
1. **Hiện tượng (`E1`):** Khi tăng độ dài video `8×` (`3K → 24.3K`), hiệu suất speculative decoding sụp đổ theo **số lượng visual token tuyệt đối `K`** chứ không theo tỷ lệ `%` (cả trên `VDC` lẫn `Video-MME`: `K2048` phẳng với spread `0.015`, trong khi `r25%` rơi `−0.225`).
2. **Cơ chế (`E2`):** Nguyên nhân chi phối là **softmax attention dilution** — khối lượng chú ý vào visual leo thang qua các lớp draft (`DFlash Smatched Video-MME: p_V 0.466 → 0.637`), chuyển quy mô sạch sang **`MSD-7B d1`** (`FM−FF = +0.541`), và ở draft sâu (`MSD-3B d5`) còn cộng hưởng siêu cộng qua cache nhiều lớp (`MM−FM = +0.445`, `interaction = +0.347`); chỉ dịch `visual_logit_bias` mà **không xóa một key nào** đã phục hồi `Full 25K` vượt nhẹ `Cut`.
3. **Phân bổ & Đuôi nặng (`E3` + `T1 d_t`):** Trong cùng ngân sách KV `512` token, ưu tiên text thắng áp đảo (`A4 TF512 − VH512 = +0.494` trên `Video-MME`), nhưng lợi ích của visual KV đúng cặp tập trung dồn vào **Top-20% anchor nhạy hình ảnh (`d_t >= P80`)** — ở `80%` anchor còn lại gần như bằng `0`, khiến `Cut` mù quáng làm hỏng `DFlash-Bal` và mất tín hiệu ở mọi câu trả lời cần nhìn video.
4. **Kinh tế Phần cứng (`E6`):** Trên RTX 3090 độc quyền (`vdflash_fa`, `sdpa_fallback=0`), khống chế `K` nhỏ đã đẩy tốc độ từ `Full` (`1.22×` VDC / `1.06×` VMME) lên **`1.53× / 1.58×`** và giữ nguyên **`56.0%` MCQ chính thức (`100%` token & letter parity)**. Do `Target Verify` chiếm **`85.4–88.6%`** thời gian decode, muốn nhanh hơn baseline `Ret1%/Cut` thêm **`>= 5%`** ở `0%` overhead phải đạt **`τ >= 3.593` (`VDC`) / `3.817` (`VMME`)**.

### 7.2 Bốn Ràng buộc Kỹ thuật Bắt buộc cho Method
1. **Không dùng tỷ lệ `r%` cố định:** Mọi cơ chế retention phải chặn theo **`K` tuyệt đối** (hoặc debias theo `log(K / K_0)`).
2. **Không dùng `Cut` mù quáng:** `Cut` thua `Ret10` trên `Bal` cả ở replay (`VDC 1.308 < 1.385`, `VMME 1.581 < 1.594`) lẫn latency thực (`VDC G63 Cut 11.76 > Full 11.62 ms/tok`), và làm mất toàn bộ lợi ích ở Top-20% `d_t`.
3. **Nhắm đúng nút thắt `Target Verify` & depth 2–5:** Mọi overhead per-round thêm `5%` đòi tăng thêm `~+0.19` `τ` chỉ để hòa vốn với `Cut/Ret1%`. Trong khi đó conditional accuracy của draft ở depth 2–5 tụt từ `76.2% → 41.9%` (`E5`).
4. **Không quay lại pooling/L18-TopK (`E4`) hay dynamic tree-shape routing (`E7`).**

### 7.3 Bản đồ 3 Hướng Thiết kế Method Ứng viên để Bàn luận (`R6-C1`)

| Hướng Method | Ý tưởng cốt lõi | Ưu điểm | Rủi ro / Nút thắt cần giải | Mức khớp với đường hòa vốn `E6` |
|---|---|---|---|---|
| **A · Training-Free Inference Control** | Bounded absolute-`K` (`K ≈ 128–256`) + visual logit debiasing (`−α log(K/K_0)`) hoặc gating theo tín hiệu nhẹ | `0` chi phí train; plug-in dùng ngay cho **`Smatched + Bal + MSD-3B/7B`**; bảo toàn Top-20% `d_t`; overhead `0–2%` | Khó vượt xa `Ret1%/Cut` thêm `>=5%` chỉ trên `Smatched` 3B vì `Full+debias` mới đạt `1.596` vs `Cut 1.593` | Thắng về **robustness đa-checkpoint / đa-kiến trúc**; cần kiểm tra thêm trên `Bal` & `MSD` |
| **B · Visual-Length-Invariant Draft Training** | Fine-tune draft với prior debiasing (`−α log(K/K_0)`) + phơi nhiễm đa độ dài `L` + ưu tiên text history / tăng cường depth 2–5 | Xử lý tận gốc `p_V` tăng qua tầng và cải thiện conditional acc depth 2–5 (`76% → 42%`); giữ `0%` overhead runtime | Tốn GPU train; phải chứng minh không giảm chất lượng ở `3K` và giữ `100%` parity `Stream 1` | **Cơ hội cao nhất** để vượt hẳn `τ >= 3.82` (`>=5–10%` nhanh hơn `Ret1%/Cut`) |
| **C · Hybrid (Plug-in + Lightweight Calibration)** | Kết hợp `K` cố định nhỏ + `α` calibration ở inference (cho zero-shot transfer sang `Bal`/`MSD-7B`) + fine-tune ngắn/adapter nhẹ trên draft 3B | Giữ được câu chuyện plug-in tổng quát **và** tạo cú hích tốc độ thật trên benchmark chính | Hai thành phần → cần ablation sạch tách đóng góp từng phần | Cân bằng giữa **tính tổng quát** và **hiệu năng hệ thống** |

### 7.4 Bốn Câu hỏi Cần Chốt với Co-Authors Trước khi Triển khai `R6-C1`
1. **Định vị Method:** Nhắm **training-free plug-in** (Hướng A, nhấn mạnh tính phổ quát `DFlash + MSD`, `3B + 7B`) hay **training-aware draft** (Hướng B/C, nhắm vượt rõ rệt `ms/tok` của `Ret1%/Cut`)?
2. **Tiêu chí thắng chính (Primary Win Metric):** Đánh giá thắng trên **chỉ `Smatched` 3B** (rất chật trước `Ret1%/Cut`), hay **trung bình & worst-case qua `Smatched + Bal + MSD-3B/7B`** (cộng bảo toàn Top-20% `d_t`)?
3. **Phạm vi đo hệ thống cho bảng Method:** Có cần bổ sung latency thực `batch=1` cho **`DFlash-Bal` (trên `Video-MME`)**, **`7B`**, hoặc một GPU thứ hai (`A100/H100`) khi chạy `R6-C1` không?
4. **Cấu trúc Appendix:** Giữ nguyên **`E5` (sign flip)**, **`E4` (clean negative)**, **`E7` (clean negative)** trong Appendix như đã khóa ở Decision Gate, hay rút gọn bớt?
