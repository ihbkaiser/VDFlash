# Báo cáo Toàn diện Các Insight Tầng 1 / R5 & Khóa Decision Gate (FINAL v2.2)

**Ngày:** 20/12/2026  
**Nguồn dữ liệu:** [`results/final_v22_r5/`](../../results/final_v22_r5/) (`1,859/1,859` ca GPU + `100` ca CPU tree-video eval)  
**Bảng số liệu chuẩn:** [`report_tables.json`](report_tables.json) · **Khóa Decision Gate:** [`decision_gate_lock.json`](../../results/final_v22_r5/decision_gate_lock.json) · **Chẩn đoán Parity BF16:** [`parity_bf16_diagnosis.json`](../../results/final_v22_r5/parity_bf16_diagnosis.json)  
**Kế hoạch gốc:** [`markdown/Phantich_19_12_26/README.md`](../Phantich_19_12_26/README.md)

> **Tuyên bố phạm vi:** Báo cáo này tổng hợp toàn bộ kết quả đã xác minh của **Tầng 1 / R5** (trên `VideoDetailCaption`, `N=25` replay, `N=10` systems RTX 3090 độc quyền) và kết quả điều tra thực nghiệm nguyên nhân `exact_parity` BF16. Theo quyết định của nhóm ngày 20/12/2026, **chưa triển khai Method (`R6-C1`)** và **chưa khởi động Tầng 2 / R6** (`Video-MME`, `MSD-7B`).

---

## Tóm tắt Điều hành & Phán quyết Decision Gate Đã Khóa

Sau khi hoàn tất Wave 0 (qua đủ 12/12 hợp đồng P0/P1) và toàn bộ Tầng 1 / R5 (`10,000×` video-paired bootstrap, `seed=20261219`), nhóm đã khóa Decision Gate với **4 Insight lên Main Paper (`E1`, `E2`, `E3`, `E6`)**, **1 Insight sang Appendix/Discussion (`E5`)**, và **2 Insight dừng R6 làm kết quả âm sạch ở Appendix (`E4`, `E7`)**.

| Insight | Tầng bằng chứng | Chỉ số chính [95% CI] | Ngưỡng Gate | Quyết định (20/12/2026) |
|---|---|---|---|---|
| **E1 · Absolute K-Law + A1b** | Observation | `LOBO MAE ratio (logK / %) = 0.695` (`0.0902 / 0.1299`) | `<= 0.80` | **Main Paper (Fig. 1)** |
| **E2 · Softmax Dilution & Competition** | Mechanism | Smatched `Mask − V0_Full = +0.319 [+0.262, +0.382]`; MSD `FM − FF = +0.828 [+0.677, +0.980]`; Bias `0.914 → 1.367` | `>= +0.10` | **Main Paper (Fig. 2)** |
| **E3 · Text vs Visual Allocation + T1** | Mechanism + Obs | `A4 TF512 − VH512 = +0.214 [+0.147, +0.301]`; `A5 G − S = +0.153 [+0.101, +0.204]`; `A3 +0.086` | `>= +0.05` | **Main Paper (Fig. 3)** (Insight, không làm Method) |
| **E6 · Hardware Economics** | Deployment | `AR 17.00` → `Full G63 13.92` → **`Ret1% G63 11.08 ms/tok (1.53×)`**; Target Verify chiếm **`85.4%`** decode | Luôn giữ | **Main Paper (Table 1)** |
| **E5 · Tree × Visual Synergy** | Deployment + Diag | Smatched `I = +0.183 [+0.104, +0.266]`; **Bal đổi dấu `I = −0.174 [−0.291, −0.069]`** | `>= +0.10` ổn định | **Appendix / Discussion** (bỏ conditional redraft) |
| **E4 · Pooling & L18 Attn-TopK** | Mechanism | Smatched `MP −0.012`, `L18 −0.005`; Bal `MP −0.027`, `L18 −0.025` (tệ hơn ở Top-20% `d_t`: `−0.078 / −0.083`) | `>= +0.05` | **STOP R6 · Appendix (Clean Negative)** |
| **E7 · 4-Tree OOF Router** | CPU Policy | Oracle `+0.116`; OOF `pre_draft = −0.006 [−0.016, +0.004]`, `pre_verify = −0.004` | `>= +0.08` | **STOP R6 · Appendix (Clean Negative)** |

**Ràng buộc diễn giải ba tầng bằng chứng:**
- **Observation (`E1`, phần `A3` của `E3`):** Mô tả cách acceptance (`τ`) thay đổi theo số token thị giác `K` hoặc cấu trúc lịch sử. Không tự suy ra nhân quả hoặc tốc độ thực.
- **Mechanism (`E2`, `A4/A5` của `E3`, `E4`):** Các can thiệp có kiểm soát (cùng `Q`/input ở tầng 1, hoặc tráo/che KV sau projection và RoPE) để cô lập nguyên nhân. Phân biệt rõ hiệu ứng cố định `Q` tầng 1 với hiệu ứng lan truyền end-to-end toàn mạng.
- **Deployment (`E6`, phần latency của `E5`):** Đo `ms/token` thật trên RTX 3090 độc quyền với kernel `vdflash_fa` (`sdpa_fallback=0`), cùng selector `adaptive_visual_retention.py`, tách đủ 6 bộ đếm thời gian và kiểm chứng `exact_parity`.

---

## Phần 1 — Thiết lập Thực nghiệm & Hợp đồng Chất lượng (Wave 0 + 12 Vá P0/P1)

### 1.1 Cohort dữ liệu & Pair-Cycle RAM Streaming
- **Dataset Tầng 1:** `VideoDetailCaption` (`48-frame` landscape sạch: `18` video `4:3` + `17` video `16:9` = `35` ứng viên; loại 2 video dọc `v_9eniCub7u60`, `v_wFVukrQfQhI` và 1 outlier `v_ZSdnDVGXU3k` để đảm bảo donor khớp tuyệt đối `video_grid_thw`).
- **Cohort khóa ([`cohort_r5.json`](../../results/final_v22_r5/cohort_r5.json)):**
  - **Replay (`N=25`):** `13` video `4:3` + `12` video `16:9`, ghép thành **12 chu trình donor rời nhau** (11 cặp + 1 chu trình 3 video, **0 self-swap**).
  - **Systems (`N=10`):** Tập con phân tầng của `N=25` dùng cho `A2-M` (MSD-d5) và `F4` (RTX 3090 độc quyền).
  - **Smoke (`N=2`):** `v_4KMG6lEDSIM` và `v_4VdS1eN3dv4`.
- **Pair-Cycle RAM Streaming:** Không ghi hidden state BF16 trung gian xuống đĩa (`0 B` hidden state disk); toàn bộ `results/final_v22_r5/` chỉ nặng ~`16 MB`.
- **Chuẩn hóa selector duy nhất:** Toàn bộ `F2`, `F3`, `Linear`, `GLANCE` dùng chung `src/infer/adaptive_visual_retention.py` (`SELECTOR_VERSION = "adaptive_visual_retention_nested_center_out_v1"`), dùng `ceil(r × L)` cho nhánh `%` và truyền **số nguyên `K` trực tiếp** cho nhánh Fixed-K.

### 1.2 Kiểm định Q0 & Wave 0 Gate ([`audit.json`](../../results/final_v22_r5/audit.json), [`wave0_gate.json`](../../results/final_v22_r5/wave0_gate.json))

| Hạng mục kiểm định | Kết quả thực tế | Trạng thái |
|---|---|---|
| Q0 Unit tests (12 hợp đồng P0/P1 + regression) | `80/80` pytest pass | PASS |
| Trajectory SHA256 (nguồn chuẩn cap-256) | `100/100` pass, `0` lỗi | PASS |
| Q1 Dense KV bank vs Uncached reference (`36` ca) | `q1_full_diff_max = 0.0`, `q1_full_top1_min = 1.0` | PASS |
| Q1 MSD `lm_layers[0]` pre-hook (post-vision scatter) | `q1_hook_vs_hs_max_diff = 0.0` | PASS |
| Q1 Selector hash & L18 causal prompt | `q1_selector_hash_ok = true`, `q1_l18_ok = true` | PASS |
| Q1-Bridge cross-GPU 3090 ↔ A4000 (`18` ca) | `bridge_mean_top1_agree = 0.9833` | PASS |
| Q2 Free-running 3090 exclusive (`20` ca) | `sdpa_fallback = 0`, `ar_repeat_ok = true`, `decode_timer_ok = true`, peak reserved `14.46 GiB` | PASS |

*Lưu ý minh bạch:* Ở thời điểm Q2, `exact_parity_rate` ghi nhận `0.083` (`1/12` ca). Nguyên nhân gốc đã được điều tra riêng ở **Phần 5.3** (`likely_mask_or_rope_bug = false`).

---

## Phần 2 — Insight E1 (Observation): Luật Suy giảm Theo Số Token Tuyệt đối `K` & Đối chứng `A1b`

![Insight E1: Collapse vs Absolute K across 3 budgets and A1b](figures/fig1_e1_klaw_3budgets.png)

### 2.1 Bảng 30 ô thực nghiệm (`DFlash-Smatched`, `N=25`, `3K / 13K / 25K`, anchor-level mean)

| Arm | Budget `3K` (`L≈3,067`) | Budget `13K` (`L≈13,574`) | Budget `25K` (`L≈24,535`) |
|---|---|---|---|
| **Cut** (`K=0`) | `1.393` (`K=0`, `0%`) | `1.260` (`K=0`, `0%`) | `1.362` (`K=0`, `0%`) |
| **r1%** | `1.409` (`K=32`, `1.0%`) | `1.253` (`K=136`, `1.0%`) | `1.362` (`K=246`, `1.0%`) |
| **K64** | `1.401` (`K=64`, `2.1%`) | `1.259` (`K=64`, `0.4%`) | `1.360` (`K=64`, `0.3%`) |
| **K256** | `1.408` (`K=256`, `8.2%`) | `1.252` (`K=256`, `1.8%`) | `1.361` (`K=256`, `1.0%`) |
| **K512** | `1.400` (`K=512`, `16.5%`) | `1.238` (`K=512`, `3.6%`) | `1.355` (`K=512`, `2.1%`) |
| **r5%** | `1.407` (`K=154`, `5.0%`) | `1.232` (`K=679`, `4.8%`) | `1.341` (`K=1,227`, `4.9%`) |
| **r10%** | `1.405` (`K=307`, `9.9%`) | `1.221` (`K=1,358`, `9.5%`) | `1.321` (`K=2,454`, `9.9%`) |
| **K2048** | `1.350` (`K=2,048`, `65.9%`) | `1.201` (`K=2,048`, `14.4%`) | `1.334` (`K=2,048`, `8.2%`) |
| **r25%** | `1.394` (`K=767`, `24.7%`) | `1.187` (`K=3,394`, `23.8%`) | `1.250` (`K=6,134`, `24.7%`) |
| **Full** | `1.299` (`K=3,067`, `98.7%`) | `0.988` (`K=13,574`, `95.2%`) | `0.914` (`K=24,535`, `98.7%`) |

### 2.2 Kết quả kiểm định LOBO & Đối chứng `A1b`
- **Kiểm định Leave-One-Budget-Out (LOBO):** Dự báo chéo budget dựa trên `log(K)` đạt **`MAE = 0.0902`**, thấp hơn rõ rệt so với dự báo theo tỷ lệ phần trăm `r(%)` (**`MAE = 0.1299`**). Tỷ số **`LOBO MAE ratio = 0.695` (`<= 0.80`)** → **PASS Main Paper**.
- **Hàm ý thực tế:** Cùng một tỷ lệ giữ `r = 10%` tạo ra các mức `K` rất khác nhau (`307` ở `3K` vs `2,454` ở `25K`). Trên đường cong tuyệt đối, suy giảm bắt đầu rõ từ **`K ≈ 1,000–2,048`** và sụp đổ mạnh khi `K` lên hàng chục nghìn, bất kể `r%`.
- **Đối chứng `A1b` (`A: 24 frames độ phân giải cao` trừ `C: 48 frames độ phân giải thấp`, xấp xỉ `13K`, `N=25`):**
  - `Cut`: **`+0.063 [−0.045, +0.169]`** (`SD = 0.283`)
  - `K256`: **`+0.065 [−0.041, +0.174]`** (`SD = 0.284`)
  - `r10%`: **`+0.089 [−0.024, +0.206]`** (`SD = 0.303`)
  - `Full`: **`+0.039 [−0.056, +0.130]`** (`SD = 0.246`)
- **Giới hạn bắt buộc ghi trong paper:** `0/25` video có `L_A == L_C` chính xác (nhóm `4:3` lệch `4.07%`, nhóm `16:9` lệch `15.15%`). Do đó `A1b` chỉ là đối chứng **ngân sách xấp xỉ (approx budget)**, không tuyên bố iso-L chính xác.

---

## Phần 3 — Insight E2 (Mechanism): Cạnh tranh Attention, Softmax Dilution, Logit Debiasing & Chuyển Kiến trúc MSD 2×2

![Insight E2: Attention Competition, Logit Debiasing, and MSD-d5 2x2](figures/fig2_e2_mechanism_competition.png)

### 3.1 Kiểm chứng bất biến đại số cố định `Q` (Tầng 1)
Tại mọi can thiệp trên **KV view sau projection và RoPE** (không phá KV bank gốc), đẳng thức cố định `Q`:
$$o_{V0} = (1 - p_V) \cdot o_{\text{Mask}}, \quad p_V = \sigma(D_h), \quad D_h = \text{LSE}(s_V) - \text{LSE}(s_{\neg V})$$
đã được kiểm chứng trực tiếp trên 25K BF16 thật với sai số cực đại **`max_err = 1.62e-5`** (`DFlash-Smatched`) và **`1.81e-5`** (`DFlash-Bal`).
- **`DFlash-Smatched` Full 25K:** `D_h = +0.021`, `p_V = 0.536` (visual keys chiếm **>53%** khối lượng attention dù phần lớn token câu trả lời là văn bản).
- **`DFlash-Bal` Full 25K:** `D_h = −0.688`, `p_V = 0.421` (khối lượng attention vào visual vẫn rất lớn `~42%`, nhưng thấp hơn Smatched).

### 3.2 Phân rã 4 contrast nhân quả tại 25K (`N=25`, video-level means)

**Giá trị trung bình thô từng arm (`video-level mean`):**
- `DFlash-Smatched`: `Full = 0.895`, `V0_Full = 1.025`, `Mask = Cut = 1.344`, `Ret10 = 1.307`, `V0_Ret10 = 1.291`, `SwapV_Ret10 = 1.280`, `SwapKV_Ret10 = 1.253`.
- `DFlash-Bal`: `Full = 1.300`, `V0_Full = 1.131`, `Mask = Cut = 1.308`, **`Ret10 = 1.385`**, `SwapV_Ret10 = 1.275`, `V0_Ret10 = 1.271`, `SwapKV_Ret10 = 1.270`.

| Contrast (25K, `N=25`) | Diễn giải đúng phạm vi | `DFlash-Smatched` [95% CI] | `DFlash-Bal` [95% CI] |
|---|---|---|---|
| **`Mask − V0_Full`** | Tác động giữ visual keys trong mẫu số softmax (dilution + lan truyền downstream) | **`+0.319 [+0.262, +0.382]`** | **`+0.176 [+0.139, +0.215]`** |
| **`Ret10_real − SwapV_Ret10`** | Lợi ích của **V đúng cặp video** trên cùng routing `K` | `+0.027 [−0.004, +0.058]` | **`+0.109 [+0.057, +0.157]`** |
| **`SwapV_Ret10 − V0_Ret10`** | Đóng góp của **V ngoại lai** (giữ nguyên routing `K`) | `−0.010 [−0.035, +0.013]` | `+0.005 [−0.031, +0.042]` |
| **`SwapKV_Ret10 − SwapV_Ret10`** | Tác động đổi routing/mass do lệch `K` của donor | `−0.028 [−0.060, +0.002]` | `−0.005 [−0.034, +0.021]` |

**Phát hiện kép cực kỳ quan trọng:**
1. **Softmax dilution tồn tại ở cả hai checkpoint** (`+0.319` Smatched, gấp >3× ngưỡng `+0.10`; `+0.176` Bal).
2. **Đóng góp của V đúng cặp phụ thuộc checkpoint:** Trên `Smatched`, lợi ích V đúng cặp trung bình rất nhỏ (`+0.027`, CI cắt 0) nên `Cut` ngang hoặc thắng `Ret10`. Trên `Bal`, **matched V vẫn mang lại `+0.109` có ý nghĩa thống kê**, khiến `Ret10 (1.385)` vượt cả `Full (1.300)` lẫn `Cut (1.308)`. *(Cần tách bạch: can thiệp toàn mạng `Δτ` từ tầng 2 trở đi gồm cả lan truyền downstream khi `Q` đã đổi theo tầng trước.)*

### 3.3 Đường cong Dose-Response Logit Debiasing (`DFlash-Smatched`, Full 25K, `K_0 = 400`, anchor-level mean)

| `α` (Logit debiasing) | `0.0` (Full gốc) | `0.5` | `0.75` | `1.0` | `1.25` | `1.5` | Tham chiếu `Cut` (`K=0`) |
|---|---|---|---|---|---|---|---|
| **Mean accepted prefix (`τ`)** | `0.914` | `1.324` | `1.347` | **`1.364`** | **`1.365`** | **`1.367`** | `1.362` |
| **Visual attn mass (`p_V`)** | `0.536` | `0.201` | `0.106` | `0.051` | `0.023` | `0.010` | `0.000` |
| **Mean `D_h`** | `+0.021` | `−2.361` | `−3.410` | `−4.445` | `−5.475` | `−6.503` | `−∞` |

Chỉ cần hạ áp lực mẫu số visual qua dịch log-odds (`visual_logit_bias`), `Full 25K` phục hồi đơn điệu từ `0.914` lên **`1.367` (tại `α=1.5`)**, **vượt nhẹ `Cut (1.362)` mà không xóa bất kỳ visual key nào**. Điều này xác nhận trực tiếp cơ chế softmax competition.

### 3.4 Bằng chứng chuyển sang kiến trúc khác: `MSD-d5` 2×2 (25K, `N=10`, exact 2-cache sharing)
- **Giá trị trung bình thô (video-level mean):** `FF = 0.189`, `FV0 = 0.202`, `MF = 0.258`, **`FM = 1.018`**, **`MM = 1.183`**.
- **Các contrast 2×2 (`10,000×` bootstrap):**
  - **`FM − FF` (chặn visual ở query trực tiếp):** **`+0.828 [+0.677, +0.980]`**
  - **`FM − FV0` (dilution trên cùng cache Full):** **`+0.815 [+0.668, +0.953]`**
  - **`MM − FM` (chặn visual trong lịch sử text cache khi query tắt visual):** `+0.165 [−0.023, +0.314]`
  - **`MF − FF` (chặn visual ở cache, giữ visual ở query):** `+0.069 [+0.037, +0.101]`
  - **Tương tác 2 đường `(MM − FM) − (MF − FF)`:** `+0.097 [−0.079, +0.243]`

*Kết luận cơ chế:* Trên cả hai họ kiến trúc khác nhau hoàn toàn (`DFlash` block-diffusion song song và `MSD-d5` autoregressive draft 5 lớp), **dilution trực tiếp ở bước query** là nguyên nhân chi phối áp đảo (`FM − FF = +0.828`, `FM − FV0 = +0.815`); hiệu ứng qua lịch sử cache nhỏ hơn và chưa tách khỏi 0 ở `N=10`.

---

## Phần 4 — Insight E3 (Mechanism + Allocation) & Độ nhạy Thị giác `T1 d_t`

![Insight E3 and T1 heavy-tailed sensitivity](figures/fig3_e3_text_visual_t1.png)

### 4.1 Ba bằng chứng phân bổ Text vs Visual (`N=25`)
1. **`A5` (`DFlash-Bal` Cut 25K — `H[T]` giữ tín hiệu video ngay cả khi cắt sạch visual KV):**
   - Raw means: `G (real video) = 1.308`, `N (noise/no-vis) = 1.175`, `S (swapped video) = 1.155`, `A (blank/absent) = 1.142`.
   - **`G − S = +0.153 [+0.101, +0.204]`**
   - **`G − A = +0.166 [+0.118, +0.217]`**
   - **`G − N = +0.133 [+0.086, +0.185]`**
   - *Giới hạn:* Caption teacher-forced vẫn có thể mâu thuẫn với video tráo `S`, nên không gọi `G − S` là grounding thuần tuyệt đối.
2. **`A4` (`DFlash-Smatched` 25K exact integer-K Iso-512, đã vá triệt để lỗi float `ceil`):**
   - `TextFirst (kept_vis = 354.8, kept_txt = 157.2): 1.345`
   - `VisualHeavy (kept_vis = 461.2, kept_txt = 50.8): 1.132`
   - `Cut (kept_vis = 0.0, giữ toàn bộ text không cap Iso-512): 1.344`
   - **`TF512 − VH512 = +0.214 [+0.147, +0.301]`** (ưu tiên text trong cùng ngân sách KV `512` thắng áp đảo).
   - **`TF512 − Cut = +0.001 [−0.020, +0.023]`** (hòa `Cut` rẻ hơn → **xếp làm Insight phân bổ, không làm Method**).
3. **`A3` (`DFlash-Bal` history 25K, `N=25`, tái dùng hợp lệ):**
   - **`Recent32 − Uniform32 = +0.086 [+0.035, +0.137]`** (token văn bản gần nhất có giá trị dự đoán cao hơn lấy đều lịch sử).

### 4.2 Phân bố đuôi nặng của độ nhạy thị giác `T1 d_t` (`n = 1,390` anchors)
- **`d_t = log p_T(y_t | V_real, y_<t) − log p_T(y_t | V_swap, y_<t)`** (tính trên `variant == 'S'` ở đúng mapping `t = anchor + slot`):
  - Phân vị `[P10, P25, P50, P75, P90]` của **`d_t_slot1`**: **`[−0.196, −0.034, +0.020, +0.364, +1.307]`** (ngưỡng **P80 = `+0.521`**).
  - Phân vị `[P10, P25, P50, P75, P90]` của **`d_t_mean15`**: **`[−0.004, +0.066, +0.210, +0.483, +0.936]`**.
- **Phân tầng Top-20% (`n = 278` anchor) vs Bottom-80% (`n = 1,112` anchor) với `10,000×` video-paired bootstrap:**

| Contrast phân tầng theo `d_t_slot1` | Top-20% (`d_t >= +0.521`) [95% CI] | Bottom-80% (`d_t < +0.521`) [95% CI] |
|---|---|---|
| **`Bal: Ret10_real − SwapV`** | **`+0.198 [+0.109, +0.289]`** | `+0.087 [+0.033, +0.137]` |
| **`Smatched: Ret10_real − SwapV`** | **`+0.112 [+0.038, +0.187]`** | `+0.016 [−0.028, +0.061]` |
| **`Bal: L18AttnTop256 − Static256`** | **`−0.078 [−0.152, −0.009]`** | `−0.009 [−0.029, +0.012]` |
| **`Bal: MeanPool256 − Static256`** | **`−0.083 [−0.144, −0.031]`** | `−0.012 [−0.027, +0.004]` |

*Ý nghĩa lớn:* Phần lớn token dài trong video gần như chỉ cần văn bản (median `d_t ≈ +0.02`), trong khi **lợi ích của visual KV đúng cặp tập trung mạnh ở đuôi nặng Top-20%** (ngay cả `Smatched` cũng nhảy từ `+0.016` lên **`+0.112` có ý nghĩa thống kê**!). Ngược lại, hai phương pháp nén/chọn `E4` (`L18AttnTop256` và `MeanPool256`) lại **hỏng nặng nhất trên chính những anchor nhạy hình ảnh này** (`−0.078` và `−0.083`).

---

## Phần 5 — Insight E6 (Deployment): Kinh tế Phần cứng RTX 3090, Đường Hòa vốn & Chẩn đoán `exact_parity` BF16

![Insight E6: Hardware Economics and Break-Even Frontier](figures/fig4_e6_hardware_economics.png)

### 5.1 Table 1 — Đo đạc độc quyền RTX 3090 (`Smatched G63 25K`, `N=10`, 3 lặp, `vdflash_fa`, `sdpa_fallback=0`)

| Arm | `ms/tok` | Speedup vs AR | `τ` hiệu dụng | `ms/vòng` | Draft KV read (MiB) | Draft KV resident (MiB) | Verify / Decode | Draft / Decode | `τ` cần để nhanh `>=5%` (0% ovh) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AR** | `17.00` | `1.00×` | — | — | — | — | — | — | — |
| **Full** | `13.92` | `1.22×` | `2.805` | `38.93` | `6,484.9` | `72.71` | `86.1%` | `9.8%` | `3.570` |
| **TF512_dyn** | `11.67` | `1.46×` | `3.320` | `39.19` | `114.3` | `2.23` | `85.3%` | `6.9%` | `3.594` |
| **Ret10%** | `11.38` | `1.49×` | `3.280` | `39.32` | `567.8` | `8.02` | `85.1%` | `6.9%` | `3.606` |
| **Cut** | `11.21` | `1.52×` | `3.400` | `38.85` | `35.6` | `0.85` | `86.2%` | `6.8%` | `3.562` |
| **K256** | `11.15` | `1.52×` | `3.413` | `39.42` | `89.0` | `1.58` | `84.9%` | `6.7%` | `3.615` |
| **`Ret1%` (nhanh nhất)** | **`11.08`** | **`1.53×`** | **`3.413`** | **`39.17`** | **`86.5`** | **`1.56`** | **`85.4%`** | **`6.7%`** | **`3.593`** |

- **Phân rã 6 bộ đếm thời gian tại `Ret1%`** (`spec_decode_s = 2.836 s` / `72.4` vòng; `target_prefill_s = 7.650 s`):
  - **Target Verify:** **`85.4%`** (`2.423 s`)
  - **Draft Forward:** **`6.7%`** (`0.191 s`)
  - **Path + Compaction:** **`2.3%`** (`0.066 s`)
  - **Tree Build:** **`0.9%`** (`0.027 s`)
  - **Mask Build:** **`0.3%`** (`0.008 s`)
- **Lưu lượng & VRAM:** Khống chế `K` từ `Full` xuống `Ret1%` giảm lưu lượng đọc Draft KV **`75.0×`** (`6,484.9 → 86.5 MiB`) và KV resident **`46.6×`** (`72.71 → 1.56 MiB`). Tuy nhiên peak VRAM toàn cục vẫn phẳng ở `~14.42 GiB allocated / 14.78 GiB reserved` vì Target KV (`~874 MiB`) và weights Target/Draft thống trị.
- **Tất cả 310 lượt F4 (`B3 = 210`, `B2 = 100`) đều có `sdpa_fallback = 0`.**

### 5.2 Đường hòa vốn triển khai so với baseline mạnh nhất (`Ret1% G63`, `τ_base = 3.413`, `c_base = 39.17 ms/vòng`)
Áp dụng công thức $\tau_{\text{method}} \ge (\tau_{\text{base}} / 0.95) \times (1 + \text{overhead})$:

| Overhead thêm / vòng | `τ` hòa vốn (`0%` nhanh hơn) | `τ` cần để nhanh hơn **`>= 5%`** | `Δτ` cần tăng so với `Ret1%` |
|---:|---:|---:|---:|
| **`0%`** | `3.413` | **`3.593`** | **`+0.180`** |
| **`5%`** | `3.584` | **`3.772`** | **`+0.359`** |
| **`10%`** | `3.754` | **`3.952`** | **`+0.539`** |
| **`20%`** | `4.096` | **`4.311`** | **`+0.898`** |

### 5.3 Kết quả Điều tra Gốc Rễ `exact_parity` BF16 ([`parity_bf16_diagnosis.json`](../../results/final_v22_r5/parity_bf16_diagnosis.json))
Để loại trừ khả năng tồn tại lỗi 4D tree mask hoặc M-RoPE trong `vdflash_fa`, nhóm đã chạy kiểm định Target-only (`Qwen/Qwen2.5-VL-3B-Instruct`, BF16, `cuda:0`) so sánh trực tiếp **4 đường forward trên cùng tiền tố `DynamicCache`**: `ar_q1_vdflash_fa`, `tree_q64_vdflash_fa` (`split_kv_tree`), `tree_q64_sdpa` (SDPA chuẩn, không split-KV), và `linear_q16_vdflash_fa` (`split_kv_linear`, **không dùng 4D tree mask**).

1. **Tổng hợp toàn bộ log R5:**
   - `wave0_q2_parity` (`12` ca): `exact_parity = 8.3%` (`1/12`).
   - `f4_b3_g63_25k` (`180` ca): `exact_parity = 5.0%` (`9/180`), nhưng **tính tất định qua 3 lần lặp đạt `60/60 = 100%`** (mọi nhóm `(sample_id, arm)` cho đúng cùng `exact_parity` và cùng `first_divergence`).
   - `f4_b2_tree_25k` (`100` ca): **`linear` (`2.5%`, `1/40`) cũng lệch parity ngang `G30` (`7.5%`, `3/40`) và `G63` (`0%`, `0/20`)** — thậm chí `v_4KMG6lEDSIM` lệch ở đúng cùng **`pos = 116` (`ar=6430`, `spec=17716`)** trên cả `9` cấu hình gồm `linear`, `G30` và `G63`.

2. **Bằng chứng logit từng vị trí (khẳng định `likely_mask_or_rope_bug = false`):**

| Case | `pos` | `ar_top1` vs `spec_tok` | Margin `top1−top2` | `spec_gap` / `rank` | `tree_fa − ar` max | `tree_sdpa − ar` max | `lin_fa − ar` max | `tree_fa − tree_sdpa` max |
|---|---:|---|---:|---|---:|---:|---:|---:|
| `v_4KMG6lEDSIM` 25K | `55` | `323(' and')` vs `11(',')` | **`0.1250`** | `0.1250` / rank `1` | `0.1562` | `0.1875` | `0.1328` | `0.2188` |
| `v_4KMG6lEDSIM` 25K | `112` | `48177(' lively')` (`ar_match=False`!) | **`0.0000`** | **`0.0000` / rank `0`** | `0.1875` | `0.1875` | `0.1875` | `0.2500` |
| `v_4VdS1eN3dv4` 25K | `16` | `22570(' engaging')` (`ar_match=False`!) | **`0.0000`** | **`0.0000` / rank `0`** | `0.1875` | `0.1250` | `0.1406` | `0.1562` |
| `v_4VdS1eN3dv4` 25K | `29` | `16359(' grass')` vs `1632(' well')` | **`0.0625`** | `0.0625` / rank `1` | `0.1953` | `0.2031` | `0.1641` | `0.1875` |

*(Ghi chú: Tại `v_4KMG6lEDSIM` 25K `pos=116` và 3K `pos=32`, chuỗi AR chạy độc lập đã tự lật tie ở vị trí trước đó (`pos=112` / trước `pos=32`) nên tiền tố khác đi; sai số logit trên cùng tiền tố vẫn chỉ ở ngưỡng **`0.1250–0.2266`**.)*

3. **Kết luận kỹ thuật dứt khoát:**
   - **Không có lỗi 4D tree mask hay M-RoPE trong `vdflash_fa`:** Sai lệch `tree_q64_vdflash_fa` vs `ar_q1_vdflash_fa` (`max = 0.1953`) thực tế còn **nhỏ hơn** `tree_q64_sdpa` chuẩn (`max = 0.2266`), và ngang bằng `linear_q16_vdflash_fa` (`max = 0.2031`). Toàn bộ sai số nằm đúng trong **nhiễu tích lũy BF16 (~1–2 ULP ≈ `0.125–0.25`)** do khác biệt tiling GEMV (`q=1`) vs GEMM (`q=16/64`) và thứ tự reduction FlashAttention.
   - **Vì sao `exact_parity` chỉ `4–10%` trên 256 token?** Trong 256 token mô tả tự do, có `2–11` vị trí có `margin < 0.10` (`v_4KMG6lEDSIM 25K: 2`, `3K: 11`, `v_4VdS1eN3dv4 25K: 10`), tức nằm trọn trong vùng hòa BF16 (`0.0000–0.1250`). Do đó chỉ cần 1 vị trí hòa bị lật là toàn bộ chuỗi 256 token bị chấm `exact_parity = False`.
   - **Khuyến nghị báo cáo paper:** **Không claim "bit-exact lossless" ở BF16** cho chuỗi 256 token dài. Báo cáo rõ nguyên nhân BF16 GEMM/GEMV near-tie drift kèm bằng chứng kiểm định `tree_fa vs tree_sdpa (max 0.25)` và kiểm chứng **accuracy QA chính thức không suy giảm** ở luồng 1 của `Video-MME` (Tầng 2 / R6).

---

## Phần 6 — Phụ lục Khoa học: `E5` (Phụ thuộc Checkpoint) & Kết quả Âm Sạch (`E4`, `E7`)

![Appendix: E4, E5, and E7](figures/fig5_appendix_e4_e5_e7.png)

### 6.1 `E5` — Tree × Visual Synergy & Depth Factorization (`N=10`, Appendix / Discussion)
Tương tác siêu cộng $I = (\tau_{\text{G63,Cut}} - \tau_{\text{G63,Full}}) - (\tau_{\text{Lin16,Cut}} - \tau_{\text{Lin16,Full}})$ **đổi dấu ngược nhau** giữa 2 checkpoint:
- **`DFlash-Smatched`:** `Linear Full 1.830 → Cut 2.242 (+0.412)`; `G63 Full 2.805 → Cut 3.400 (+0.595)` → **`I = +0.183 [+0.104, +0.266]`**.
- **`DFlash-Bal`:** `Linear Full 2.190 → Cut 2.215 (+0.025)`; **`G63 Full 3.373 → Cut 3.223 (−0.150)`** → **`I = −0.174 [−0.291, −0.069]`**. Trên `Bal`, `G63 Full (11.62 ms/tok)` còn nhanh hơn `G63 Cut (11.76 ms/tok)`.
- *Liên hệ trực tiếp `E2`:* Hiệu ứng tương tác cây-visual thực chất là hệ quả của việc `Bal` giữ được lợi ích V đúng cặp (`Ret10 − SwapV = +0.109`), còn `Smatched` bị dilution áp đảo (`Mask − V0_Full = +0.319`). Không có quy luật tree synergy phổ quát.
- **Depth 1–5 Factorization (`Smatched G63 Cut`, `739` vòng):**
  - Survival `P(A >= d)`: **`92.6% → 70.5% → 43.4% → 21.0% → 8.8%`**.
  - Conditional acc `P(A >= d | A >= d-1)`: **`92.6% → 76.2% → 61.6% → 48.3% → 41.9%`**.
  - Nguyên nhân reject ở depth 2–5 chia đúng 50/50: **`307 pruned_by_tree`** vs **`308 out_of_topk`** (với `Full`: `301` vs `477`).

### 6.2 `E4` — Selection & Mean-Pooling tại `K=256` (`N=25`, STOP R6 → Clean Negative)
- **`DFlash-Smatched`** (`Static256 = 1.343`): `Random256 = 1.360 (+0.017 [+0.003, +0.032])`, `L18AttnTop256 = 1.338 (−0.005 [−0.024, +0.013])`, `MeanPool256 = 1.331 (−0.012 [−0.026, +0.001])`.
- **`DFlash-Bal`** (`Static256 = 1.340`): `Random256 = 1.331 (−0.009 [−0.024, +0.005])`, `L18AttnTop256 = 1.315 (−0.025 [−0.049, −0.000])`, `MeanPool256 = 1.312 (−0.027 [−0.044, −0.010])`.
- Trên Top-20% anchor nhạy hình ảnh (`d_t >= +0.521`), `L18 (−0.078)` và `MeanPool (−0.083)` còn **tụt sâu hơn**.
- *Giá trị học thuật:* Chứng minh gọn rằng tại `K=256`, nút thắt nằm ở **số lượng visual key `K` (dilution)**, không phải do chọn/nén nội dung chưa thông minh.

### 6.3 `E7` — CPU 4-Tree OOF Router (`1,309` anchors, 5-fold video-split CV, STOP R6 → Clean Negative)
- Trung bình 4 cây cố định (budget 63 nút + 1 root): **`Default(12,15) = 2.512`** (thắng cả `5/5` fold), `MidWide(16,6) = 2.500`, `WideShallow(24,4) = 2.420`, `NarrowDeep(3,12) = 2.169`.
- **Oracle upper bound:** chỉ **`+0.116 [+0.093, +0.140]`** (thắng Default trên `9.9%` anchors).
- **OOF Router:** `pre_draft_only` đạt **`G_router = −0.006 [−0.016, +0.004]`** (mean `2.503`, win rate `0.7%`, regret `0.121`); ngay cả bản chẩn đoán `pre_verify_diag` (cho nhìn trước `draft_ent1`, `draft_gap1`) vẫn **`−0.004 [−0.011, +0.004]`** (win rate `1.0%`, regret `0.117`).
- *Giá trị học thuật:* Xác nhận cây GLANCE cố định `Default(12,15)` đã nằm sát biên trên; đầu tư routing hình thái cây ở runtime không hoàn vốn.

---

## Phần 7 — Hàm ý Thiết kế Method (Chờ Quyết định) & Tình trạng Sẵn sàng Tầng 2 (R6)

### 7.1 Bốn ràng buộc kỹ thuật cho Method rút ra từ `E1 + E2 + E3 + E6`
Khi bạn quay lại quyết định hướng Method sau báo cáo này, dữ liệu R5 đặt ra 4 ràng buộc cứng:
1. **Không dùng tỷ lệ `r%` cố định:** Luật tuyệt đối `E1` cho thấy `r=10%` an toàn ở `3K` (`K≈307`) nhưng sụp đổ ở `25K` (`K≈2,454`). Cơ chế giữ visual phải khống chế theo **`K` tuyệt đối** (hoặc debias theo `log(K / K_0)`).
2. **Không dùng `Cut` mù quáng:** `Cut` hỏng nặng trên `Bal` (`G63 Cut 3.223 < Full 3.373`; replay `Cut 1.308 < Ret10 1.385`) và làm mất lợi ích visual ở Top-20% `d_t` trên **cả hai** checkpoint (`Bal +0.198`, `Smatched +0.112`).
3. **Biên cải thiện tốc độ trên `Smatched` rất chật:** `Ret1%` đã giữ `K` nhỏ (`86.5 MiB` Draft KV read) và đạt **`11.08 ms/tok (τ=3.413)`**. Do Target Verify chiếm `85.4%`, muốn nhanh hơn `Ret1%` thêm `>= 5%` ở 0% overhead bắt buộc phải đạt **`τ >= 3.593` (`+0.180`)** — **Logit Debiasing thuần giữ Full KV 25K không tự vượt qua trần này trên `Smatched`** (tối đa `1.367` vs `1.362` ở replay), mà giá trị thật nằm ở **tính tổng quát qua cả `Smatched`, `Bal`, `MSD` và Top-20% `d_t`** khi kết hợp `K` nhỏ + debiasing (hoặc cải thiện draft-side ở depth 2–5).
4. **Đừng đầu tư vào pooling/L18-TopK (`E4`) hay dynamic tree-shape routing (`E7`)** — cả hai đều đã bị bác bỏ sạch trên R5.

### 7.2 Tình trạng sẵn sàng Tầng 2 (R6) — Đã đạt Storage Gate, Cần Khôi phục Checkpoint
- **Storage Gate:** **`109 GiB` trống** (đã vượt yêu cầu `>= 50 GiB`).
- **Tập giả thuyết chính khóa trước cho Holm `0.05` ([`decision_gate_lock.json`](../../results/final_v22_r5/decision_gate_lock.json)):**
  - `H1 (E1)`: Video-MME (`3K/13K/25K`) `LOBO MAE_logK / MAE_pct <= 0.80`.
  - `H2a (E2)`: Video-MME `25K` DFlash `Mask − V0_Full >= +0.10` (CI95 dưới `> 0`).
  - `H2b (E2)`: X7 `MSD-7B` (`13K`) `FM − FF >= +0.10` và `FM − FV0 >= +0.10`.
  - `H3a (E3)`: Video-MME `25K` `A5 Bal Cut G − S >= +0.10`.
  - `H3b (E3)`: Video-MME `25K` `A4 Smatched int-K TF512 − VH512 >= +0.05`.
- **Phạm vi R6 hiện tại (bỏ `R6-C1`, `E4`, `E7`, conditional redraft `E5`):**
  - `R6-Core`: `Video-MME` medium/long (`N=100`, 5 lô × 20 video giữ nguyên donor-cycle, **dual-protocol**: luồng 1 QA nguyên bản 1 chữ cái cho accuracy/parity; luồng 2 QA giải thích dài cho replay/`T1`).
  - `R6-X7`: `MSD-3B` vs `MSD-7B` (`M=20`, `3K/13K` trên RTX 3090).

> [!WARNING]
> **Phát hiện quan trọng sau đợt dọn ổ cứng:** Dù `Qwen/Qwen2.5-VL-3B-Instruct` và toàn bộ dữ liệu `results/final_v22_r5/` vẫn nguyên vẹn, **3 checkpoint draft 3B** dùng ở R5 không còn tại đường dẫn cục bộ cũ (`audit.json`) và cần được tải/giải nén lại từ Hugging Face trước khi chạy R6:
> 1. `DFlash-Smatched` ← `ihbkaiser/qwen25vl-3b-msd-checkpoints` (`outputs-sparrow-dflash-3b.tar.gz`) — expected `quick_sha256`: `29b303301b5be0407fd1c9b20d29547ccbaa1658d99765a3dd0665f993bf8814`
> 2. `DFlash-Bal` ← `Tphuc15/qwen25vl-3b-depth1-depth3` — expected `quick_sha256`: `e9f061f1adc89307a9725ebdd19c9373b1cd9ccdeff889c1c5717f7407bed8fb`
> 3. `MSD-d5` ← `ihbkaiser/qwen25vl-3b-msd-checkpoints` (`MSD-Qwen2.5VL-3B-Instruct-d3-d5.zip`) — expected `quick_sha256`: `6fa3bd69838a8d67df145083f75d248a6cae9a0506f53122383f88a4489ab785`
> 4. `R6-X7` (`7B`): `Qwen/Qwen2.5-VL-7B-Instruct` + `lucylyn/MSD-Qwen2.5VL-7B-Instruct` (hiện mới có config trong HF cache, chưa có weights).
