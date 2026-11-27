# Báo Cáo Tổng Hợp Toàn Diện Thực Nghiệm & Insights (08/2026 – 11/2026)

## Tài Liệu Tổng Quan Chuẩn Bị Bước Vào Phase Method — Video-DFlash / Multimodal Speculative Decoding

> **Ngày cập nhật:** 27/11/2026 · **Phạm vi:** Toàn bộ thực nghiệm từ 08/2026 đến 23/11/2026 trên `Qwen2.5-VL-3B-Instruct`, `Qwen2-VL-7B-Instruct`, và `Qwen2.5-VL-7B-Instruct`  
> **Quy mô tổng hợp:** Hơn **30,000 lượt chạy/đánh giá** · **6 nhóm thực nghiệm** · **16 hình vẽ chuẩn paper** ([PNG 300 DPI + PDF vector](figures/)) · **29 bảng tổng hợp định lượng** · Script tái lập: [`gen_overview_figures.py`](gen_overview_figures.py)  
> **Nguyên tắc kiểm định & Chuẩn hóa:** Áp dụng **một bộ định nghĩa thống nhất (§0.2, Bảng 0.1)** cho mọi ký hiệu (`L_draft` vs `τ_eff`), điều kiện cắt (`Full-100%`, `Ret-r%`, `Zero-100%`, `Cut-0%`), thước đo tốc độ (`E2E Speedup`, `Decode Speedup`) và quy ước số (`.` thập phân, `,` hàng nghìn); tách biệt rạch ròi **Tier 1–3**. Mọi số liệu, 95% bootstrap CI và liên kết đều đối chiếu trực tiếp từ JSON/CSV/báo cáo nguồn trong repository.

---

## MỤC LỤC & BẢN ĐỒ TRA CỨU NHANH

### Cấu trúc các chương

| Chương | Chủ đề trọng tâm | Bảng số liệu | Hình trực quan |
| :---: | :--- | :--- | :--- |
| **[0](#chương-0--tóm-tắt-điều-hành-từ-điển-chuẩn-hóa-phễu-bằng-chứng--checkpoints)** | Tóm tắt điều hành, **Từ điển Chuẩn hóa (§0.2)**, Phễu bằng chứng (Tier 1–3) & Kiểm kê Checkpoints | Bảng 0.1 – 0.3 | Hình 1 |
| **[1](#chương-1--nhóm-1-kiểm-chứng-sparrowmsd--phân-hóa-kiến-trúc-ar-1-layer-vs-multi-layer-diffusion)** | **Trọng tâm nền tảng:** Sparrow/`MSD-7B` (VDC, VidHalluc, VideoChair, Suffix Cut, L4), Token/Iteration Dynamics, Giả thuyết `H1b/E5/H2.1/H3.1/H3.2`, `13/10 H2H`, `6e vs 20e` & Audit Tier 3 | Bảng 1.1 – 1.11 | Hình 2 – 6 |
| **[2](#chương-2--nhóm-2-ma-trận-visual-budget-layer-selection--attention-dilution-trên-dflash-và-dspark)** | Ma trận 5 cấu hình DFlash (H200), Attention Dilution 3 bậc, Chứng cứ $H[T]$ & Sweep 13/10 | Bảng 2.1 – 2.3 | Hình 7 – 8 |
| **[3](#chương-3--nhóm-3-giải-mã-cơ-chế-nội-tại--replay-first-rejection-hazard-grounding--text-state-intervention)** | Distribution Replay (200 pairs), Matched Control, Target L18 Grounding & Can thiệp $G/A/N$ | Bảng 3.1 – 3.2 | Hình 9 – 10 |
| **[4](#chương-4--nhóm-4-chọn-ngữ-cảnh-động-verify-attention-m0m5-block-router--giải-phẫu-nút-thắt-sdpa)** | Chọn ngữ cảnh động (`M0–M5`, MLP Router) & Giải phẫu nút thắt `SDPA` tại 25K | Bảng 4.1 – 4.2 | Hình 11 |
| **[5](#chương-5--nhóm-5-tiền-method--từ-ddtree-sweep-đến-visual-10-self-distillation--đột-phá-vdflash_fa)** | Tiền đề `DDTree` (19/10) $\to$ `Visual-10% Self-Distillation` (03/11) $\to$ Đột phá `vdflash_fa` (22/11) | Bảng 5.1 – 5.3 | Hình 12 – 14 |
| **[6](#chương-6--nhóm-6-đối-chuẩn-sota-baselines-đa-phương-thức-track-1-3b--track-2-7b)** | Đối chuẩn SOTA Baselines đa phương thức (Track 1: 3B & Track 2: 7B) | Bảng 6.1 – 6.2 | Hình 15 |
| **[7](#chương-7--tổng-kết-insights--bản-thiết-kế-chuyển-giao-sang-phase-method)** | Ma trận Insight $\to$ Thiết kế Method, Nhánh đã bác bỏ & 5 Open Gaps | Bảng 7.1 – 7.2 | Hình 16 |

### Danh mục 16 hình vẽ (theo đúng thứ tự đọc)

| Hình | Nội dung chính (Chương 0 – 2) | Hình | Nội dung chính (Chương 3 – 7) |
| :---: | :--- | :---: | :--- |
| **Hình 1** | Lộ trình 6 nhóm thực nghiệm & Phễu bằng chứng *(Ch. 0)* | **Hình 9** | `200-Pair Replay` (`JSD` vs $\Delta L_{\text{draft}}$) & Matched Control *(Ch. 3)* |
| **Hình 2** | `MSD-7B`: Inverted Scaling, 25K Retention, Dilution & Target Layer *(Ch. 1)* | **Hình 10** | Tổng hợp cơ chế: `Recall@K`, L18 Grounding & $G/A/N$ *(Ch. 3)* |
| **Hình 3** | `MSD-7B`: VidHalluc, VideoChair, Latency, Survival & Suffix Cut *(Ch. 1)* | **Hình 11** | Nhánh âm tính (`M0–M5`, Router) & nút thắt `SDPA` *(Ch. 4)* |
| **Hình 4** | Giải phẫu `MSD-7B`: Token Roles, Ngữ cảnh trước, Timeline & 4 Categories *(Ch. 1)* | **Hình 12** | Tiền đề `DDTree-16` vs `DFlash` (Sweep 19/10) *(Ch. 5)* |
| **Hình 5** | Giả thuyết `H1b/E6`, `E5 Real-vs-Zero`, `H2.1 Framing` & `H3.1` *(Ch. 1)* | **Hình 13** | `Visual-10% Self-Distill`: VDC50, Held-out & Replay *(Ch. 5)* |
| **Hình 6** | `H3.2` Depth (18.9K runs), `13/10 H2H`, `6e vs 20e` & Audit Tier 3 *(Ch. 1)* | **Hình 14** | Đột phá `vdflash_fa` & Biên Pareto Nhóm A/B *(Ch. 5)* |
| **Hình 7** | Ma trận 5-Config (H200), Retention 25K & Attention Dilution *(Ch. 2)* | **Hình 15** | Đối chuẩn Baselines Track 1 (3B), Track 2 (7B) & KV *(Ch. 6)* |
| **Hình 8** | Chứng cứ $H[T]$ (`D1`, `DSpark P1`, Suffix) & Sweep `13/10` *(Ch. 2)* | **Hình 16** | Sơ đồ kiến trúc tổng hợp chuyển giao Phase Method *(Ch. 7)* |

---

## CHƯƠNG 0 — Tóm Tắt Điều Hành, Từ Điển Chuẩn Hóa, Phễu Bằng Chứng & Checkpoints

### 0.1. Bức tranh tổng thể & 5 kết luận then chốt trước Phase Method

Qua gần 4 tháng thực nghiệm liên tục trên `VDC50`, `MVBench`, `VideoChair`, `VidHalluc` và các tập replay hàng trăm nghìn vị trí draft, câu hỏi nghiên cứu cốt lõi của dự án đã dịch chuyển hoàn toàn theo bằng chứng thực nghiệm (xem tổng quan tiến trình tại **Hình 1**):

> **Dịch chuyển trọng tâm nghiên cứu:**  
> **Từ:** *"Chuyển sang `Cut-0%` có làm DFlash bật tăng $\tau_{\text{eff}}$ như MSD/Sparrow không?"* $\Longrightarrow$ **Sang:** *"Làm sao nén 90% chi phí visual conditioning tại Drafter, mở khóa nút thắt Slot 1–2, và giải phóng bước Verify ở video dài ($\ge 13\text{K–}25\text{K}$)?"*

1. **DFlash không lặp lại sụp đổ của `MSD` 1-layer ở chuỗi dài:** Hiện tượng *Negative Visual Gain* cực đoan trong Sparrow/`MSD-7B` ($L_{\text{draft}}$ bật $1.28 \to 3.87$, tức $\tau_{\text{eff}}: 2.28 \to 4.87$ khi chuyển sang `Cut-0%`) thực chất là sự hồi phục từ một baseline `Full-100%` AR 1 tầng bị quá tải. DFlash đa tầng — và cả DFlash 1-layer nhờ nhận `hidden_states` đã qua Target — không sụp đổ ở `Full-100%`, nên `Cut-0%` chỉ tạo hiệu ứng 2 pha theo budget (giảm nhẹ ở 400–3K, bão hòa hoặc nhỉnh hơn ở 13K–25K).
2. **Target Text States $H[T]$ là kênh truyền tải thị giác chủ đạo; không cần nhồi 100% $H[V]$ vào Draft:** Can thiệp nhân quả $G/A/N$ (đã audit matched-path ngày 09/11, sai số pre-visual $= 0.000$) chứng minh triệt tiêu video ở Target làm $L_{\text{draft}}$ của DFlash sụt **$\sim 32\%$** dù vẫn giữ nguyên $H_G[V]$. Ngược lại, `DSpark Phase 1` (thuần text ShareGPT) giữ **98.77%** hiệu năng ở `Cut-0%`, và phân tích Target L18 cho thấy ngay trên thực từ thị giác (*Content Words*), `Cut-0%` đạt Pass Rate **58.3% vs `Full-100%` 40.6%** (+17.7%).
3. **Chọn ngữ cảnh động theo attention/block (`M0–M5`, MLP Router) và Two-Pass Refine đều thua cấu hình tĩnh đơn giản:** Attention L18 của Target có tính **phân tán (diffuse)** (Top 10% visual tokens chỉ chiếm 18.66% mass), khiến pruning động tốn overhead QK (~8 ms) còn MLP router tụt dưới static (1.246 < 1.276). Chọn giữ đều **10% visual theo không gian–thời gian (`Ret-10% temporal_spatial`)** chỉ mất **0.64–2.73 ms** mà giảm **9.4× Draft KV cache** (72.83 $\to$ 7.77 MB ở 25K).
4. **Dual Self-Distillation (`Target CE + Full-DFlash KL`) + Tree Drafting (`DDTree` / `GLANCE`) giải quyết trực tiếp hai nút thắt học thuật:** Self-Distillation `Ret-10%` khôi phục sụt giảm $\tau_{\text{eff}}$ ở vùng 400–3K và vượt `F0` (`Full-100%`) từ 3K đến 25K cũng như trên `VideoChair`; trong khi Tree Verification khai thác **Slot-1 Recall@5 = 90.1%** để phá vỡ **First-Rejection Hazard** ($>75\%$ block bị từ chối ngay tại Slot 1–2).
5. **Backend `vdflash_fa` (FlashAttention-2 + Split-KV GQA LSE) là điều kiện cần về mặt hệ thống:** Dưới `SDPA`, bước Verify 16 tokens tại 25K tốn **96–101 ms/vòng**, kéo mọi nhánh xuống dưới 1.0× AR (`E2E Speedup` 0.74×–0.82×). Chuyển sang `vdflash_fa` giảm Verify **3.1–3.5×** (~29 ms/vòng), đưa **100% nhánh 25K vượt 1.0× AR**, dẫn đầu là `GLANCE_N63_V10` (`Decode Speedup` **1.595×**, `E2E Speedup` **1.087×** @25K, -90% Draft KV) và `TF3_ddtree_n12` (`Decode Speedup` **1.450×–1.48×**, `E2E Speedup` **1.077×** @25K; **1.99×** Decode / **1.538×** E2E @3K).

![Hình 1 — Bản đồ tiến hóa 6 nhóm thực nghiệm và phân tầng bằng chứng](figures/fig01_research_roadmap_evidence.png)

> **Hình 1.** *Bản đồ tiến hóa 6 nhóm thực nghiệm từ tháng 08/2026 đến 23/11/2026, phân tầng độ tin cậy bằng chứng (Tier 1–3) và sự hội tụ thành 3 trụ cột cho Phase Method.* ([PDF Vector](figures/fig01_research_roadmap_evidence.pdf))

---

### 0.2. Từ điển Định nghĩa, Ký hiệu & Điều kiện Chuẩn hóa Xuyên suốt

Do báo cáo tổng hợp nhiều chiến dịch độc lập (08–11/2026), mỗi nguồn log trước đây từng dùng tên khác nhau cho cùng một đại lượng — đặc biệt dễ gây nhầm lẫn **chênh lệch `+1 token`** giữa log `MSD` và `DFlash`. Toàn bộ báo cáo áp dụng duy nhất bộ quy ước trong **Bảng 0.1**:

**Bảng 0.1 — Chuẩn hóa Định nghĩa, Ký hiệu Toán học & Phân nhóm Điều kiện áp dụng cho Chương 0 – Chương 7**

| Nhóm quy ước | Ký hiệu / Tên chuẩn | Định nghĩa chính xác & Công thức | Quy đổi tên cũ trong các báo cáo / log gốc |
| :--- | :--- | :--- | :--- |
| **1. Độ dài Chấp nhận**<br>*(Tách rạch ròi `+1`)* | **$L_{\text{draft}}$**<br>*(Draft Prefix Length)* | Số **draft token được Target chấp nhận liên tiếp** mỗi vòng verify, **KHÔNG tính** 1 target anchor/bonus token ($\in [0, K]$). | Thay cho tên cũ: `Accepted Prefix`, `Acc length`, `Mean Accept`, `τ_S` (trong `G/A/N` 05), `τ` (trong `MSD-3B` 06/10). **Quan hệ:** $\tau_{\text{eff}} = 1 + L_{\text{draft}}$. |
| | **$\tau_{\text{eff}}$**<br>*(Effective Emitted)* | Tổng số token hiệu dụng **phát ra mỗi vòng verify**, ĐÃ gồm +1 target token ($\tau_{\text{eff}} = 1 + L_{\text{draft}} = \frac{\text{gen\_tokens}}{\text{verify\_steps}} \in [1, K+1]$). | Thống nhất thay cho chỗ viết tắt `τ`, `tau`, `Tau effective`, `Mean emited`. Đường sàn Target AR (0 draft accepted) tương ứng $\tau_{\text{eff}} = 1.0$. |
| **2. Vị trí trong vòng**<br>*(Tree vs Block)* | **`Slot k`** / **`Depth k`**<br>*(Vị trí thứ $k \ge 1$)* | Chỉ số token ứng viên thứ $k$ liên tiếp tính từ đầu chuỗi draft trong 1 vòng verify (`Slot k` cho block phẳng `DFlash`; `Depth k` cho cây `MSD` / `DDTree`). | Tương đương trực tiếp qua $\text{Pr}(L_{\text{draft}} \ge k)$: tỷ lệ vòng đạt `Depth >= k` trên cây tương ứng tỷ lệ sống `Survival >= k` trên block. |
| | **`t_0 Pass Rate`** / **`Zero-Acc Rate`** | `t_0 Pass Rate` $= \text{Pr}(L_{\text{draft}} \ge 1)$ (sống qua token draft đầu tiên); **`Zero-Acc Rate`** $= \text{Pr}(L_{\text{draft}} = 0) = 1 - t_0\text{ Pass}$ (tỷ lệ vòng gãy ngay từ đầu; ở replay tương ứng `Slot-1 Hazard`). | Gom nhất quán các tên `Qua t0`, `First-step reject`, `Zero-Acceptance`, `Slot-1 failure`. |
| **3. Tốc độ & KV Cache** | **`E2E Speedup`** & **`Decode Speedup`** | `E2E Speedup` $= T_{\text{AR,E2E}} / T_{\text{SD,E2E}}$ (gồm Prefill + Decode); `Decode Speedup` chỉ đo riêng phần sinh token ($> 1.0\times$ là nhanh hơn AR). | Thống nhất thay cho cặp tên cũ **`ESR`** (`E2E Speedup`) và **`DSR`** (`Decode Speedup`) trong báo cáo `6e vs 20e` / tháng 08, cũng như `Dec`. |
| | **`Draft KV`** | Dung lượng (MB) hoặc độ dài token (`KV len`) của context KV nạp vào Drafter. | Thống nhất thay `draft_kv_len` / `KV Cache`. |
| **4. 4 Điều kiện Visual** | **`Full-100%`**<br>**`Ret-r%`**<br>**`Zero-100%`**<br>**`Cut-0%`** | • `Full-100%`: Giữ 100% $H[V]$ thật trong Draft KV.<br>• `Ret-r%`: Giữ $r\%$ visual tokens (kèm policy `prefix` hoặc `temporal_spatial`, vd `Ret-25%`, `Ret-10%`).<br>• `Zero-100%`: Giữ 100% vị trí key visual nhưng gán vector $= \mathbf{0}$.<br>• `Cut-0%`: Xóa sạch $H[V]$ khỏi Draft KV (Target **luôn** xem 100% video). | Thay cho mọi biến thể cũ: `Keep Visual`/`Full`/`100%`/`F0` $\to$ `Full-100%`; `Red25`/`Ret25`/`V10%` $\to$ `Ret-25%`/`Ret-10%`; `Zero`/`Zeroed Row` $\to$ `Zero-100%`; `Remove All`/`Del`/`Cut`/`0%`/`C0` $\to$ `Cut-0%`. *(Tên arm/checkpoint đặc thù như `F0`, `S0`, `C0`, `Base_16`, `MSD_cut_0_7B` giữ nguyên kèm ánh xạ).* |
| **5. Khớp Output vs Chất lượng** | **`Exact Parity`**<br>vs **`Task Metric`** | • `Exact Parity` (`Strict Lossless`): % mẫu mà ID đầu ra khớp 100% với `AR Baseline` dưới greedy.<br>• `Task Metric` (`Accuracy`, `CHAIR_i`, `ROUGE-L`): chất lượng so với Ground Truth của tập dữ liệu. | Không dùng `Exact Parity` để suy diễn chất lượng nội dung (ở video dài `bf16`, parity giảm còn 0–28% chỉ do 1-ULP rounding song song mà `Task Metric` không đổi). |
| **6. Chuẩn số liệu** | **Dấu `.` thập phân,<br>`,` hàng nghìn** | Dùng thống nhất `.` cho thập phân (`2.538`, `1.28`, `99.5%`) và `,` cho hàng nghìn (`18,991`, `27,340`, `2,513 tokens`). | Loại bỏ nhầm lẫn giữa `2.538` ($\tau_{\text{eff}}$) với `2,513` (`2,513` tokens Draft KV) và đồng bộ 100% với 16 đồ thị PNG/CSV gốc. |

---

### 0.3. Phễu bằng chứng (Evidence Audit Tiers)

**Bảng 0.2 — Phân tầng độ tin cậy bằng chứng áp dụng xuyên suốt báo cáo**

| Phân tầng | Tiêu chí kiểm định | Các thực nghiệm tiêu biểu | Quy tắc sử dụng cho Phase Method & Paper |
| :--- | :--- | :--- | :--- |
| **Tier 1 — Audited / Controlled** | Đủ coverage, ghép cặp cùng GPU & AR trajectory, bootstrap CI cấp sample, đã qua audit parity/matched-path hoặc SHA256. | • Ma trận DFlash 5-Config H200 (6,000 cases, lưu ý riêng output contract ở §2.1)<br>• Distribution Replay (200 pairs) & First-Rejection Hazard (17,089 blocks)<br>• Can thiệp Text-State $G/A/N$ + Audit 09/11 (pre-visual = 0.0)<br>• DSpark Phase 2 `balanced` A100 (360 cases) & Phase 1 (60 cases)<br>• DFlash Depth-1 25K (15 videos) & L18 Grounding (1,200 tokens)<br>• Visual-10% Self-Distill (900 runs + 100 replay) & `vdflash_fa` Nhóm A/B<br>• Paper Baselines Track 1 (3B) & Track 2 (7B) | **Dùng trực tiếp** làm luận cứ chính cho Motivation, Mechanism Analysis, Method Design và Baselines. |
| **Tier 2 — Archived / Exploratory** | Bảng số trích từ báo cáo lưu trữ (raw không nằm trong checkout hiện tại), hoặc nghiên cứu thăm dò có giới hạn judge/sample. | • `H3.2` Depth 1/3/5 (18,900 runs), `H3.1` ($n=50$), `E7-DFlash H2.1` (300 rows), `H1b/E5` ($n=33$), `H1.1` OOD PCA<br>• Token-ID $\times$ Slot Matched Control (24 videos, 20 strata)<br>• Free-running Text Consistency `H-C` (judge floor 1/5)<br>• Verify-Attention `M0–M5` (360 runs @ ~2.5K; 13K OOM)<br>• Block-level MLP Router & `H3.3` COCO S–V–O ($n=50$) | **Dùng làm bằng chứng định hướng / đối chứng phụ**; luôn nêu rõ phạm vi giới hạn (không suy diễn từ `H-C` floor effect). |
| **Tier 3 — Legacy / Excluded** | Lệch GPU giữa điều kiện, `allow_out_of_tolerance`, lỗi huấn luyện hoặc sai lệch contract. | • DFlash validation tháng 8 (`INCOMPLETE DIAGNOSTIC`, 413 mismatches)<br>• `6e vs 20e` trên VDC50 (cross-GPU `cuda:0` vs `cuda:1`, target hash đổi 48/50)<br>• Text Suffix Pruning 23/10 (dữ liệu rounded, không CI, DFlash lossless 22%)<br>• `MSD-3B` Depth 3 & 5 local (**lỗi căn chỉnh nhãn 0-shift** khi train) | **Loại khỏi các tuyên bố causal/SOTA**; chỉ ghi nhận để rút bài học phương pháp luận và tránh lặp lại lỗi. |

---

### 0.4. Kiểm kê toàn bộ Checkpoints đã Train & Đối chứng (`HUGGING_FACE.md` + `HF_checkpoint.md`)

**Bảng 0.3 — Đối soát 100% checkpoints trong [HUGGING_FACE.md](file:///home/hust/Phuc/VDFlash/HUGGING_FACE.md) và [HF_checkpoint.md](file:///home/hust/Phuc/VDFlash/HF_checkpoint.md)**

| Họ Checkpoint (Repo HF) | Biến thể & Cấu trúc | Trạng thái | Tài liệu tham chiếu chính | Ghi chú & Khoảng trống |
| :--- | :--- | :---: | :--- | :--- |
| **DFlash Depth 1 & 3**<br>[qwen25vl-3b-depth1-depth3](https://huggingface.co/datasets/Tphuc15/qwen25vl-3b-depth1-depth3) | `llava68k-h32-depth1` (1L, ep 6, step 6375) | **Đầy đủ** | [H3.2 Depth](file:///home/hust/Phuc/VDFlash/markdown/bao_cao_h32_depth_20260915.md), [Báo cáo 15 (25K)](file:///home/hust/Phuc/VDFlash/markdown/Visualcut_retention_report/raw_reports/15_DFlash_Depth1_LongVideo_25K_Evaluation.md) | H3.2 Depth Study + kiểm chứng miễn nhiễm sụp đổ ở 25K ($p=0.0275$). |
| | `llava68k-h32-depth3` (3L `[1,9,17,25,33]`) | **Rất đầy đủ** | Nhóm 1–6 (baseline trung tâm `balanced` / `F0`) | Trục so sánh chuẩn xuyên suốt toàn bộ chuỗi nghiên cứu. |
| | `sharegpt68k-h32-depth1` (1L, ep 5, step 6129) | **Đã có (H3.2)** | [H3.2 Depth](file:///home/hust/Phuc/VDFlash/markdown/bao_cao_h32_depth_20260915.md), [06_depth_progress](file:///home/hust/Phuc/VDFlash/markdown/6_11_26/06_depth_progress_hint.md) | Chưa đưa vào ma trận 4-budget 400–25K / `vdflash_fa`. |
| | `sharegpt68k-h32-depth3` (3L, ep 5, step 6129) | **Đã có (H3.2/H2.1)** | [H3.2 Depth](file:///home/hust/Phuc/VDFlash/markdown/bao_cao_h32_depth_20260915.md), `phase1_raw_20260922/h21` | Cho tương tác depth âm (-0.054), ngược chiều LLaVA-68K (+0.126). |
| **DFlash 5-Layer (Depth 5)**<br>[vdflash-qwen25vl-3b](https://huggingface.co/datasets/Tphuc15/vdflash-qwen25vl-3b-checkpoints) | `6e-llava68k` & `6e-sharegpt68k` (5L, 6 ep) | **Đã có** | [6e vs 20e](file:///home/hust/Phuc/VDFlash/markdown/Baocao_26_8_26/dflash20e_vs_6e_report_2026-08-26/REPORT.md), [H3.2 Depth](file:///home/hust/Phuc/VDFlash/markdown/bao_cao_h32_depth_20260915.md) | Đã đối đầu 6e vs 20e (MVBench/VDC50) & H3.2 Depth 1/3/5. |
| | `20e-llava68k` & `20e-sharegpt68k` (5L, 20 ep) | **Đã có (08–10)** | [6e vs 20e](file:///home/hust/Phuc/VDFlash/markdown/Baocao_26_8_26/dflash20e_vs_6e_report_2026-08-26/REPORT.md), [E7-DFlash](file:///home/hust/Phuc/VDFlash/markdown/Baocao_17_9_26/bao_cao_tong_hop_thuc_nghiem_hypothesis_20260910.md) | Trên MVBench cùng GPU, 20e giảm $\tau_{\text{eff}}$ so với 6e; chưa test `vdflash_fa`. |
| **DFlash 3L Layer Selection**<br>[qwen25vl-3b-msd-checkpoints](https://huggingface.co/datasets/ihbkaiser/qwen25vl-3b-msd-checkpoints) | **Phase 2 (LLaVA-68K, step 6375):** `high_only`, `middle_high`, `middle_high_2`, `shallow_high` | **Đầy đủ (H200)** | [So sánh 4-Config H200](file:///home/hust/Phuc/VDFlash/markdown/Baocao_DFlash_4Config_20261029/tong_hop_so_sanh_4_config_dflash.md) (gộp `balanced`, 6,000 cases) | Khảo sát toàn diện `Cut-0%`, `Ret-r%`, Attention Density & Quality. |
| | **Phase 1 (ShareGPT-68K, step 6129):** 4 cấu hình Layer Selection trên | **CHƯA CHẠY** | — | Chỉ giữ làm checkpoint trung gian trước Phase 2 ([WORKFLOW_NOTES](file:///home/hust/Phuc/VDFlash/WORKFLOW_NOTES.md#L86-L88)). |
| **DFlash V10% Self-Distill**<br>`HF_checkpoint.md` | `visual10-1593-b200-batch4-accumfix-latest` (3L, `dual=CE+KL`, 148 steps) | **Rất đầy đủ** | [Visual-10% Self-Distill](file:///home/hust/Phuc/VDFlash/markdown/DFlash_Visual10_SelfDistillation_20261103/bao_cao_danh_gia_visual10_selfdistillation.md), [TF/LT `vdflash_fa`](file:///home/hust/Phuc/VDFlash/markdown/DFlash_Visual10_TrainingFree_LightTraining_20261122/bao_cao_thu_nghiem_cai_tien_training_free_va_light_training.md) | Còn trống checkpoint ablation loss đơn lẻ (`target_ce`, `teacher_kl`, `gated`). |
| **DSpark 3-Layer**<br>`dspark_3layer.zst` | `balanced` Phase 2 (step 6372) & Phase 1 (ShareGPT-68K, step 6000) | **Đã có** | [DSpark VisualCut](file:///home/hust/Phuc/VDFlash/markdown/Baocao_DSpark_20261103/bao_cao_dspark_visualcut.md), [Báo cáo 16](file:///home/hust/Phuc/VDFlash/markdown/Visualcut_retention_report/raw_reports/16_DSpark_Phase1_ShareGPT68K_Matrix_Evaluation.md) | Phase 1 chứng minh kênh $H[T]$; Phase 2 phơi bày nút thắt SDPA ở 25K. |
| | `high-only` Phase 2 `[26,28,30,32,34]` | **CHƯA CHẠY** | — | Chưa chạy campaign đánh giá (ghi nhận trong `bao_cao_dspark_visualcut.md`). |
| **MSD 3B Local**<br>`ihbkaiser/...` | `msd-depth3` (80k) & `msd-depth5` (48k), EAGLE-style | **Lỗi train** | [Depth 3 vs 5](file:///home/hust/Phuc/VDFlash/markdown/6_10_26/BAO_CAO_SO_SANH_DEPTH_3_VS_DEPTH_5.md), [Baselines 3B/7B](file:///home/hust/Phuc/VDFlash/markdown/Paper_Baselines_Comparison_20261123/bao_cao_so_sanh_baselines_3b_va_7b.md#L17) | Loại khỏi Track 1 do **lỗi căn chỉnh nhãn 0-shift** ($L_{\text{draft}} \approx 0.00\text{–}0.38$). |
| **Official SOTA Baselines** | `MSD-7B`, `Sparrow-7B`, `ViSpec-3B`, `ViSpec-7B` | **Đầy đủ** | [Báo cáo MSD](file:///home/hust/Phuc/VDFlash/markdown/Baocao_26_8_26/report_MSD/BAO_CAO_VIET.md), [Baselines 3B/7B](file:///home/hust/Phuc/VDFlash/markdown/Paper_Baselines_Comparison_20261123/bao_cao_so_sanh_baselines_3b_va_7b.md) | Đối chứng hoàn chỉnh trên `Qwen2-VL-7B` và Track 1/2 (`Qwen2.5-VL-3B/7B`). |

> **Chú giải thuật ngữ & họ mô hình (§0.4 — dành cho người tiếp nhận tài liệu):**
> - **`MSD` (*Multimodal Speculative Decoding*, kiểu EAGLE):** Drafter **1 tầng tự hồi quy (AR)** sinh từng token theo chuỗi/cây, tự nạp trực tiếp cả chuỗi visual + text prefix vào KV cache của chính nó.
> - **`DFlash` (*Block-Diffusion Drafter*):** Kiến trúc chủ lực của dự án dùng **1–5 tầng giải mã song song**, nội suy toàn bộ block 15 slots tương lai trong **1 lượt forward** dựa trên đặc trưng nối từ 5 tầng Target (`[1,9,17,25,33]` cho bản chuẩn `balanced`).
> - **`DSpark`:** Biến thể mở rộng từ `DFlash` bổ sung thêm đầu phụ trợ **Markov / Confidence** để khảo sát kênh truyền tín hiệu văn bản $H[T]$.
> - **`Phase 1 (ShareGPT-68K)` vs `Phase 2 (LLaVA-68K)`:** Quy trình huấn luyện 2 giai đoạn — `Phase 1` pre-train Drafter trên dữ liệu **thuần văn bản** (học đọc $H[T]$ của Target), sau đó `Phase 2` mới fine-tune đa phương thức trên dữ liệu ảnh/video (`LLaVA-68K`).

---

## CHƯƠNG 1 — Nhóm 1: Kiểm Chứng Sparrow/MSD & Phân Hóa Kiến Trúc AR 1-Layer vs Multi-Layer Diffusion

> **Tóm tắt chương (08/2026 – 23/10/2026 — Giai đoạn thực nghiệm nền tảng lớn nhất dự án):**  
> • **Câu hỏi cốt lõi:** Hiện tượng *Negative Visual Gain* do Sparrow báo cáo trên drafter `MSD-7B` có mang tính phổ quát khi mở rộng đa tác vụ (`VDC50`, `VidHalluc`, `VideoChair`, `MVBench`) và chuyển sang kiến trúc `DFlash` (multi-layer diffusion) hay không? Nguyên nhân gốc rễ nằm ở cấp độ *attention map*, *feature value*, *ngữ pháp–vị trí token*, hay *dữ liệu/chiều sâu drafter*?  
> • **Quy mô thực nghiệm:** Hơn **25,000 lượt đánh giá & log nội tại**, gồm: (i) 5 thiết lập benchmark trên `MSD-7B` (`Qwen2-VL-7B`, bóc tách **42,062 vòng** `VidHalluc`/`VideoChair`, **27,340 vòng** & **18,991 vị trí** `VDC-50`, Suffix Cut **750 runs**, và L4 parity audit); (ii) 6 kiểm định giả thuyết cơ chế có kiểm soát (`H1b/E6` **12,600 rows**, `E5` **594 rows**, `H1.1`, `H2.1` **900 + 300 rows**, `H3.1`, `H3.2` **18,900 runs**); (iii) đối đầu `DFlash-3B` vs `MSD-7B` (**13/10**), `Epoch 6e vs 20e` và hậu kiểm các artifact Tier 3 (`MSD-3B 0-shift bug` **2,400 runs**).  
> • **Kết luận trọng tâm:** *Negative Visual Gain* trên `MSD-7B` là hệ quả **Inverted Scaling** đặc thù của drafter AR 1 tầng bị quá tải visual (vọt lên 99.5% mass ở 25K, kéo gãy nhóm câu nối & đầu câu), trong khi `DFlash` (dù chỉ 1 tầng) **không sụp đổ ở `Full`** và độ nhạy visual theo chiều sâu phụ thuộc vào **corpus huấn luyện (`LLaVA-68K` vs `ShareGPT-68K`)** cũng như **cấu trúc prompt**.

---

### 1.1. Tái lập và giải phẫu *Negative Visual Gain* trên `MSD-7B` (`VDC-50` 400 $\to$ 25K, Đường cong 25K & Phân rã tầng)

Khởi đầu từ luận điểm của Sparrow trên autoregressive drafter 1-layer `lucylyn/MSD-Qwen2VL-7B-Instruct` (`Qwen2-VL-7B-Instruct`, [Báo cáo MSD](file:///home/hust/Phuc/VDFlash/markdown/Baocao_26_8_26/report_MSD/BAO_CAO_VIET.md)), chuỗi đo lường kiểm soát 100% lossless qua 4 mức visual budget (`400`, `3K`, `13K`, `25K`) trên tập `VDC-50` ($N=24\text{–}28$/nhóm) xác nhận hiện tượng **Inverted Scaling** rõ rệt (**Bảng 1.1**, **Hình 2a**):

**Bảng 1.1 — *Inverted Scaling* theo độ dài visual trên `MSD-7B` (`VDC-50`, 100% Lossless, $N=24\text{–}28$)**

| Visual Budget | `Full-100%` (`Keep Visual`)<br>$L_{\text{draft}}$ | `Full-100%`<br>E2E Latency (`E2E Speedup`) | `Cut-0%` (`Remove All`)<br>$L_{\text{draft}}$ | `Cut-0%`<br>E2E Latency (`E2E Speedup`) | Chênh lệch (`0% − 100%`) |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **400 tokens** | 2.45 | 7.32s (0.73×) | **2.65** | 6.66s (0.77×) | +0.20 tok (+0.04× E2E) |
| **3K tokens** | 1.61 | 15.13s (0.69×) | **3.16** | 9.38s (**1.05×**) | +1.55 tok (gấp 1.96× prefix) |
| **13K tokens** | 1.41 | 35.94s (0.94×) | **3.73** | 20.34s (**1.63×**) | +2.32 tok (gấp 2.65× prefix) |
| **25K tokens** | 1.28 | 56.18s (1.05×) | **3.87** | **32.18s (1.77×)** | **+2.59 tok (gấp 3.02× prefix, -24.0s)** |

Đi sâu vào ngưỡng **25K tokens**, quét 6 mức retention (`100% -> 25% -> 10% -> 5% -> 1% -> 0%`) trên cả hai chiến lược lấy query chấm điểm (`all_text` $N=23$ và `last_instruction` $N=21$) phát hiện một **bước nhảy phi tuyến** giữa **10% và 5%** (**Bảng 1.2**, **Hình 2b**):

**Bảng 1.2 — Đường cong chuyển pha Visual Retention tại 25K trên `MSD-7B` (`all_text` vs `last_instruction`)**

| Query Scoring Mode ($N$) | Chỉ số | `Full-100%` | `Ret-25%` | `Ret-10%` | **`Ret-5%`** *(Ngưỡng gãy)* | `Ret-1%` | `Cut-0%` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`all_text`** ($N=23$) | E2E Latency (s)<br>`E2E Speedup` | 54.85s<br>1.05× | 49.16s<br>1.16× | 43.36s<br>1.32× | **33.32s**<br>**1.66×** | 32.49s<br>1.71× | **32.30s**<br>**1.72×** |
| **`last_instruction`** ($N=21$) | E2E Latency (s)<br>`E2E Speedup` | 56.03s<br>1.05× | 50.34s<br>1.16× | 44.27s<br>1.31× | **33.86s**<br>**1.67×** | 32.89s<br>1.72× | **32.86s**<br>**1.72×** |

Để truy tìm nguyên nhân vật lý khiến `MSD-7B` bứt tốc mạnh từ 10% $\to$ 5%, nhóm đã đo phân bố Attention Mass trên **cohort đồng nhất (`N=14`, khớp chính xác `572` và `2,912` visual tokens + `25K N=9`)** cùng hồ sơ Attention & Cosine Similarity theo từng tầng Target trên cả `Qwen2-VL-7B` lẫn `Qwen2.5-VL-3B` (**Bảng 1.3**, **Hình 2c–d**):

**Bảng 1.3 — Quá tải Softmax ở `MSD` 1-Layer vs Ổn định ở Target & Suy giảm Cosine qua tầng**

| Đối tượng đo & Nguồn | Thiết lập / Tầng | Visual Mass | Text Mass | Inst Mass | Mật độ / Entropy / Cosine | Kết luận cơ chế |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **`MSD-7B` Draft 1-Layer**<br>([Báo cáo MSD](file:///home/hust/Phuc/VDFlash/markdown/Baocao_26_8_26/report_MSD/BAO_CAO_VIET.md)) | `0.4K` (572 vis, $N=14$)<br>`3K` (2,912 vis, $N=14$)<br>`25K` ($N=9$) | 0.425<br>0.862<br>**0.995** | 0.431<br>0.106<br>**0.002** | 0.143<br>0.032<br>**0.003** | Density: `7.44e-4` $\to$ `2.96e-4`<br>Entropy: `0.909` $\to$ `0.866` $\to$ `0.836` | Draft 1 tầng bị **ngạt Softmax**: ở 25K dành 99.5% mass cho visual, chỉ còn **0.2%** cho văn bản. |
| **Target `Qwen2-VL-7B`**<br>*(cùng query & mẫu, $N=14$)* | `0.4K` (572 vis)<br>`3K` (2,912 vis) | 0.1300<br>**0.2127** | **0.6195**<br>**0.5727** | — | Target giữ 57–62% chú ý trên Text ở 3K. | **Phân hóa cốt lõi:** Target đa tầng tự điều tiết, không sụp đổ như Draft 1 tầng. |
| **Target `Qwen2.5-VL-3B`**<br>([figure3b CSV](file:///home/hust/Phuc/VDFlash/markdown/Baocao_26_8_26/report_MSD/figure3/figure3b_qwen25vl3b_statistics_20260822.csv), [layer_attn CSV](file:///home/hust/Phuc/VDFlash/markdown/Baocao_26_8_26/Dflash_qwen25vl3b_final_paper_style_main/layer_attention_summary.csv)) | `MVBench` ($N=1,000$, 36K rows)<br>`VDC` ($N=50$, 36 layers) | Đỉnh L12/L20: `2.905`/`2.790` $\to$ L35: **`0.213`**<br>Đỉnh L8/L9: `3.074`/`3.080` $\to$ L36: **`0.348`** | — | — | Mean 1,063 vis tok (MVB); tầng giữa khuếch đại visual, tầng cuối rút mạnh. | Tín hiệu visual chỉ bùng lên ở tầng trung gian (L8–22) rồi nhường chỗ cho decoding ở tầng cuối. |
| **Cosine Similarity qua tầng**<br>([figure6 CSV](file:///home/hust/Phuc/VDFlash/markdown/Baocao_26_8_26/report_MSD/figure6/figure6_statistics.csv), [layer_cosine CSV](file:///home/hust/Phuc/VDFlash/markdown/Baocao_26_8_26/Dflash_qwen25vl3b_final_paper_style_main/layer_cosine_summary.csv)) | `7B Appendix D` ($N=30$, 28L)<br>`3B VDC` ($N=50$, 36L) | Visual Cosine<br>`7B`: `0.9651 (L1) -> 0.4126 (L12) -> 0.1703 (L25) -> 0.0536 (L28)`<br>`3B`: `0.920 (L1) -> 0.545 (L12) -> 0.410 (L18) -> 0.142 (L36)` | Text Cos `7B`: `0.1300 -> 0.0040`<br>`3B`: `0.0181 -> 0.0497` | — | Vector visual trôi dần qua chiều sâu MLLM (mất tới 85–95% cosine hướng gốc ở tầng cuối). | Cho phép truyền ngữ nghĩa thị giác vào không gian trạng thái văn bản $H[T]$. |

![Hình 2 — MSD-7B Inverted Scaling, Đường cong 25K, Quá tải Softmax và Cấu trúc tầng Target](figures/fig02_sparrow_msd_dilution_layerflow.png)

> **Hình 2.** *Trực quan hóa Bảng 1.1–1.3 (§1.1): (a) Inverted Scaling trên `MSD-7B VDC-50`: cắt visual giúp tăng 3× prefix và rút E2E từ 56.18s $\to$ 32.18s ở 25K; (b) Ngưỡng chuyển pha tại 25K nằm gắt giữa 10% (43.4s) $\to$ 5% (33.3s); (c) Draft 1 tầng bị nghẹt 99.5% visual ở 25K còn Target vẫn giữ 57–62% chú ý vào text; (d) Dữ liệu CSV thực chứng cho thấy Visual Mass đạt đỉnh ở tầng giữa (L8–21) và Visual Cosine suy giảm liên tục từ L1 đến L28/L36.* ([PDF Vector](figures/fig02_sparrow_msd_dilution_layerflow.pdf))

> **Chú giải thuật ngữ (§1.1):**
> - ***Negative Visual Gain* & *Inverted Scaling*:** Hiện tượng nghịch lý khi càng cung cấp đầy đủ video (`Full-100%`) và kéo dài ngữ cảnh từ 400 $\to$ 25K tokens, drafter 1 tầng `MSD` lại đoán sai nhiều hơn và chạy chậm hơn cắt sạch visual (`Cut-0%`) — trái ngược kỳ vọng "có thêm ngữ cảnh hình ảnh sẽ đoán chuẩn hơn".
> - **`all_text` vs `last_instruction`:** Hai chế độ chọn tập token truy vấn (query) để đo mật độ chú ý và chấm điểm giữ visual token: `all_text` tính trung bình trên mọi vị trí văn bản, còn `last_instruction` chỉ dùng đoạn câu lệnh hỏi cuối ngay trước khi Target trả lời.
> - **`Visual / Text / Inst Mass` & `Cosine qua tầng`:** `Mass` là tổng xác suất Softmax của truy vấn dồn vào nhóm key thị giác, key văn bản khung chat, hay key câu hỏi; `Visual Cosine` đo mức độ giữ nguyên hướng vector của từng token video ở tầng Target thứ $l$ so với tầng đầu $L_1$ (suy giảm 85–95% vì ngữ nghĩa hình ảnh đã được "nén" dần sang biểu diễn văn bản $H[T]$).

---

### 1.2. Mở rộng đa Benchmark (`VidHalluc`, `VideoChair`), Độ trễ, Suffix Cut (22/10) & Parity Audit (L4)

Để kiểm chứng xem *Inverted Scaling* có chỉ xuất hiện trên caption tổng quát của `VDC-50` hay không, chiến dịch mở rộng lên **QA ngắn chống ảo giác (`VidHalluc`, $N=100$)**, **Dense Captioning (`VideoChair`, $N=100$, tổng `42,062` iterations)** ([VidHalluc & VideoChair](file:///home/hust/Phuc/VDFlash/markdown/6_10_26/BAO_CAO_VIDHALLUC_VIDEOCHAIR.md)), **cắt Suffix (`22/10`, $N=50$, 750 runs)** ([Suffix Cut](file:///home/hust/Phuc/VDFlash/markdown/22_10_26/REPORT_SUFFIX_VISUAL_CUT_VDC.md)), và **đo kiểm parity ở ngưỡng ~1K tokens trên Colab L4 (`N=25`)** ([MSD Verification](file:///home/hust/Phuc/VDFlash/markdown/22_10_26/REPORT_MSD_VISUAL_VERIFICATION.md)) (**Bảng 1.4**, **Hình 3**):

**Bảng 1.4 — Tổng hợp 5 chiến dịch kiểm chứng đa tác vụ & giới hạn ngưỡng trên `MSD-7B` (`Qwen2-VL-7B`)**

| Benchmark / Chiến dịch | Quy mô & Thiết lập | `Full-100%` | `Ret-50%` / `Ret-25%` | `Cut-0%` | Tỷ lệ sống (`Depth >= k`) & Chất lượng đầu ra (`Task Metric` / `Exact Parity`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **VDC-50 Length Sweep**<br>*(RTX / H-series)* | 400 / 3K / 13K / 25K<br>($N=24\text{–}28$) | Prefix: 2.45 $\to$ 1.28<br>E2E: 0.73× $\to$ 1.05× | Đỉnh 25K ở 5%–1%<br>(1.66×–1.71× E2E) | Prefix: 2.65 $\to$ **3.87**<br>E2E: 0.77× $\to$ **1.77×** | **Exact Parity 100%** qua toàn bộ 4 budgets ($\tau_{\text{eff}} = 1 + L_{\text{draft}}$: 3.45 $\to$ 2.28 vs 3.65 $\to$ 4.87). |
| **VidHalluc** *(Short QA)*<br>([BAO_CAO_VH_VC](file:///home/hust/Phuc/VDFlash/markdown/6_10_26/BAO_CAO_VIDHALLUC_VIDEOCHAIR.md)) | $N=100$, RTX 3090<br>(AR: 4.08+1.16 = **5.24s**) | $L_{\text{draft}}$: 1.04 ($\tau_{\text{eff}}$ 2.04), Zero-Acc: **34.80%**<br>Lat: 2.49+1.90=4.39s (`Decode Speedup` **0.63×**) | `Ret-50%`: $L_{\text{draft}}$ 1.26 (28.5% Zero-Acc)<br>`Ret-25%`: $L_{\text{draft}}$ 1.60 (18.8% Zero-Acc)<br>Lat: 4.14s / 3.88s | $L_{\text{draft}}$: **2.63** ($\tau_{\text{eff}}$ 3.63), Zero-Acc: **6.17%** (5.6×$\downarrow$)<br>Lat: 2.39+1.03=**3.42s** (`Decode Speedup` **1.14×**) | Depth $\ge 1..5$: 100% `[65.2; 27.4; 7.3; 3.4; 0.9%]` vs 0% `[93.8; 75.8; 47.3; 27.2; 18.7%]`.<br>**Accuracy cố định 47.00%** (Binary 40%, TSH 55%, ACH 71.43%, STH 5%; 23% Yes / 16% No / 61% Desc). |
| **VideoChair** *(Dense Cap)*<br>([BAO_CAO_VH_VC](file:///home/hust/Phuc/VDFlash/markdown/6_10_26/BAO_CAO_VIDHALLUC_VIDEOCHAIR.md)) | $N=100$, RTX 3090<br>(AR: 2.16+7.35 = **9.51s**) | $L_{\text{draft}}$: 1.52 ($\tau_{\text{eff}}$ 2.52), Zero-Acc: **17.54%**<br>Lat: 1.10+10.96=**12.06s** (0.77× E2E, 0.67× Decode) | `Ret-50%`: $L_{\text{draft}}$ 2.78 (5.69% Zero-Acc, 8.40s)<br>`Ret-25%`: $L_{\text{draft}}$ 3.18 (4.58% Zero-Acc, 7.71s) | $L_{\text{draft}}$: **3.46** ($\tau_{\text{eff}}$ 4.46), Zero-Acc: **3.50%** (5.0×$\downarrow$)<br>Lat: 1.06+6.18=**7.23s** (**1.29×** E2E, **1.22×** Decode) | Depth $\ge 1..5$: 100% `[82.5; 49.3; 16.2; 3.2; 0.4%]` vs 0% `[96.5; 86.4; 69.0; 52.2; 42.2%]`.<br>**Output invariant:** 316.2–324.4 tok, `CHAIR_i` 92.05%–92.49%, Prec 7.95%–7.51%, Rec 21.69%–21.09%. |
| **VDC-50 Suffix Cut (22/10)**<br>([Suffix Cut](file:///home/hust/Phuc/VDFlash/markdown/22_10_26/REPORT_SUFFIX_VISUAL_CUT_VDC.md)) | $N=50$, `max_new=128`,<br>RTX 3090 (3,951 vis tok), 750 runs | $\tau_{\text{eff}} = 2.37$<br>Dec 0.62× / E2E 0.79× | Trung gian 3 mức:<br>`2.93 -> 3.37 -> 3.64` | $\tau_{\text{eff}} = \mathbf{3.74}$<br>Dec **1.03×** / E2E **1.17×** | **Exact Parity 82%–88%** qua mọi mức cắt; đối lập `DFlash-3B` giữ phẳng `2.26 -> 2.17` (E2E 1.43×–1.46×). |
| **Colab L4 Parity-Corrected**<br>([MSD Verification](file:///home/hust/Phuc/VDFlash/markdown/22_10_26/REPORT_MSD_VISUAL_VERIFICATION.md)) | NF4/FP16, $N=25$,<br>**896–960 vis tok (~1K)** | $\tau_{\text{eff}} = 3.683$, E2E 1.677×<br>Top-25% L14 pass: **66.0%** | — | $\tau_{\text{eff}} = 3.707$, E2E 1.695×<br>Top-25% L14 pass: **67.0%** | **Exact Parity 25/25;** ở ~1K vis tok `Cut-0% − Full-100%` = **+0.023** `[-0.031, +0.082]` (top-25% L14 +1.70 pp `[-0.24, +4.04]` NS) $\to$ **ngưỡng sụp đổ chỉ bắt đầu >1K–3K.** |

Ba phát hiện thực nghiệm quan trọng rút ra từ **Bảng 1.4** và **Hình 3**:
1. **Prefill vs Decode dưới `MSD-7B`:** Dù chia sẻ visual prefill giúp `MSD-7B` cắt thời gian prefill còn gần một nửa so với AR (`4.08s -> 2.49s` trên VidHalluc; `2.16s -> 1.10s` trên VideoChair), bước **Decode 100% Visual lại chậm hơn AR** (`0.63×–0.67×`) và chỉ lật ngược vượt AR từ mức giảm visual `50% -> 0%` (giảm 42.3%–42.8% số vòng verify).
2. **Đứt gãy sống còn tại Depth 2–3 ở `100% Visual`:** Khi giữ đủ visual, chỉ có **0.4% (VideoChair)** và **0.9% (VidHalluc)** số vòng lặp ăn trọn tới **Depth 5**, còn **17.5%–34.8%** gãy ngay ở $t_0$; cắt visual phục hồi Depth $\ge 5$ lên **18.7%–42.2%** nhưng **không làm sai lệch câu trả lời** (`Accuracy` 47.00% bất biến; `CHAIR_i` ~92%).
3. **Biên giới kích hoạt nằm trên `~1K` visual tokens:** Khi khắc phục parity trên Colab L4 ($N=25$, `896–960` vis tokens), `MSD-7B Full` vẫn chạy ổn định ở `τ_eff = 3.683` và gần như không đổi khi Cut (`3.707`, không có ý nghĩa thống kê); nhưng khi video dài lên mức `~3,951` vis tokens (Suffix Cut 22/10) hay `13K–25K` (`VDC-50`), hiện tượng ngạt softmax lập tức kích hoạt.

![Hình 3 — MSD-7B Đa Benchmark: VidHalluc, VideoChair, Độ trễ Prefill/Decode, Tỷ lệ sống Tree-Depth & Suffix Cut](figures/fig03_msd_benchmarks_latency_survival.png)

> **Hình 3.** *Trực quan hóa Bảng 1.4 (§1.2): (a) Cắt dần visual trên `VidHalluc` và `VideoChair` giảm 5× Zero-Acc trong khi bảo toàn nguyên chất lượng đầu ra; (b) Tách bạch Prefill vs Decode cho thấy 100% Visual làm bước Decode nặng nề kéo tụt E2E; (c) Tỷ lệ sống Tree-Depth rơi thẳng đứng xuống <1% ở Depth 5 khi giữ 100% Visual; (d) Suffix Cut 22/10 (`3,951 -> 0`) tương phản rõ với vùng ~1K tokens an toàn trên Colab L4.* ([PDF Vector](figures/fig03_msd_benchmarks_latency_survival.pdf))

> **Chú giải thuật ngữ & tên chiến dịch (§1.2):**
> - **Các tác vụ con `VidHalluc` & thước đo `VideoChair`:** `VidHalluc` đánh giá chống ảo giác video qua 4 tác vụ con gồm `Binary QA` (hỏi Đúng/Sai), `TSH` (phát hiện chuyển cảnh *Temporal Scene Hallucination*), `ACH` (trắc nghiệm hành động), và `STH` (xếp thứ tự thời gian chuỗi hành động). `VideoChair` đo mật độ mô tả bằng **`CHAIR_i`** (tỷ lệ % vật thể mô tả bị sai/không có trong nhãn gốc — càng thấp càng ít ảo giác) kèm `Prec` / `Rec` đối chiếu vật thể.
> - **`Suffix Cut (22/10)`:** Chiến lược chỉ **giữ lại $K\%$ visual tokens nằm ở cuối** chuỗi frame video (cắt bỏ các frame đầu tiên), phân biệt với cách tỉa `prefix` giữ các frame đầu dùng trong một số đợt khác.
> - **`Colab L4 Parity-Corrected` & `Top-25% L14 pass`:** Đợt kiểm chứng lại sau khi vá lỗi parser token video (`<|video_pad|>` ID `151656`) và khóa cứng giới hạn 48 tokens trên GPU Colab L4; `Top-25% L14 pass` đo riêng tỷ lệ chấp nhận trên nhóm token thuộc top 25% ngưỡng chú ý thị giác tại tầng Target L14.

---

### 1.3. Giải phẫu vi mô thất bại trên `MSD-7B`: Vai trò Token (`18,991` vị trí), Ngữ cảnh trước & 4 Hạng mục Iteration (`27,340` rounds)

Vì sao cắt visual lại làm tăng 3× độ dài prefix chấp nhận mà vẫn không đổi kết quả đầu ra? Hai nghiên cứu giải phẫu chi tiết ([Phân tích Token Acceptance](file:///home/hust/Phuc/VDFlash/markdown/6_10_26/BAO_CAO_PHAN_TICH_TOKEN_ACCEPTANCE.md), [Easy/Hard Iterations](file:///home/hust/Phuc/VDFlash/markdown/6_10_26/BAO_CAO_EASY_HARD_ITERATIONS.md)) trên `18,991` vị trí token và `27,340` vòng draft của `VDC-50` bóc tách rõ ràng 4 phân nhóm phân cực (**Bảng 1.5**, **Bảng 1.6**, **Bảng 1.7**, **Hình 4**):

**Bảng 1.5 — Phân hóa tỷ lệ chấp nhận theo vai trò ngữ nghĩa trên `18,991` vị trí Token (`MSD-7B VDC-50`, [CSV](file:///home/hust/Phuc/VDFlash/results/6_10_26/token_acceptance_comparison.csv))**

| Phân nhóm Token | Từ đại diện (ví dụ từ CSV gốc) | `Full-100%` (`acc/tot`) | `Cut-0%` (`acc/tot`) | Chênh lệch (`Cut-0% − Full-100%`) & Cơ chế |
| :--- | :--- | :---: | :---: | :--- |
| **Cụm từ cố định (Formulaic)** | `' variety'`, `' objects'`, `' followed'`, `' transitions'`, `' including'` | 92.86% – 99.66% | 91.80% – 98.48% | -4.76 đến +2.57 pp — entropy ngữ pháp cực thấp, cả hai đều đúng gần tuyệt đối. |
| **Từ thị giác cụ thể (Visual Content)** | `' standing'` (`221/233`), `' clock'` (`265/270`), `' person'` (`178/204`), `' background'` (`105/113`) | **87.25% – 98.15%** | 69.33% – 89.38% | **-25.52 đến -3.54 pp (Nhóm DUY NHẤT 100% Visual thắng):** visual KV thực sự mang tín hiệu vật thể/hành động cụ thể. |
| **Từ nối & Ngã rẽ cấu trúc (Connectors)** | `' and'` (`78/1156`), `' of'` (`298/1094`), `"','"` (`217/953`), `' then'` (`33/247`), `' on'` (`22/101`) | 6.75% – 27.24% | **72.29% – 98.85%** | **+50.63 đến +77.07 pp:** nhiễu 25K visual làm drafter mất khả năng giữ cấu trúc ngữ pháp tại điểm rẽ câu. |
| **Mở đầu câu mới & Boilerplate** | `'The'` đầu bài (`9/56`), `' The'` sau dấu `.` (`24/591`), `' scene'` (`55/212`), `' video'` (`124/325`), `' a'` (`44.4%`) | 4.06% – 44.37% | **42.17% – 92.86%** | **+28.58 đến +76.79 pp:** sau dấu chấm `.` hay sau `' scene'`, `' video'`, xác suất trượt vọt mạnh nhất. |

**Bảng 1.6 — Ngữ cảnh Token liền trước (*Preceding Syntactic Context*) & Diễn biến đầu chuỗi (`msd_iteration_milestones.csv`)**

| Phân tích ngữ cảnh / thời gian | Điểm đo / Token liền trước | `Full-100%` ($L_{\text{draft}}$) | `Cut-0%` ($L_{\text{draft}}$) | Ý nghĩa chẩn đoán |
| :--- | :--- | :---: | :---: | :--- |
| **Ngữ cảnh Token liền trước**<br>*(Mean accepted sau token đó)* | `'.'` (sau dấu chấm hết câu)<br>`' video'` / `' scene'` (danh từ khung)<br>`' and'` / `','` / `' of'` / `' a'` (từ nối/mạo từ)<br>`' standing'` / `' with'` / `' on'` / `' followed'` | **0.26 ± 0.04**<br>**0.55 ± 0.07** / 1.23<br>1.33 / 1.41 / 1.44 / 1.59<br>1.62 / 1.80 / 1.80 / 1.90 | **2.93 ± 0.18** (+2.67)<br>**4.59 ± 0.19** (**+4.04**) / 4.30<br>4.28 / 4.19 / 4.59 / 4.01<br>4.93 / 4.35 / 4.50 / 4.85 | Khi vừa kết thúc câu (`.`) hoặc sau khung cố định (`' video'`), entropy nhánh mở rộng cao nhất; 25K visual nhấn chìm khả năng đoán tiếp. |
| **Timeline theo vòng Draft**<br>([milestones CSV](file:///home/hust/Phuc/VDFlash/results/6_10_26/msd_iteration_milestones.csv)) | `Iter 0 -> 1 -> 2` *(đầu bài)*<br>`Iter 5 -> 15 -> 30 -> 50 -> 60` | `0.18 -> 0.00 -> 0.26`<br>`0.58 -> 1.00 -> 0.98 -> 1.46 -> 1.45` | **`2.78 -> 2.70 -> 2.68`**<br>`2.80 -> 3.40 -> 4.07 -> 4.30 -> 4.00` | Nhóm `Hard` tập trung **21.5%** ở 0–10% đầu câu trả lời (rồi giảm còn 6.5–8.1%), khiến 100% Visual gần như đứng im ở Iter 0–2. |

**Bảng 1.7 — Phân rã `27,340` Rounds thành 4 hạng mục Iteration qua 4 mức Visual Retention ([CSV](file:///home/hust/Phuc/VDFlash/results/6_10_26/easy_hard_iteration_comparison.csv))**

| Điều kiện Visual | Phân loại Iteration | Số Round ($N$) | Tỷ trọng | $t_0$ Pass (%) | `Zero-Acc` (%) | $L_{\text{draft}}$ | `Depth >= 2` (%) | `Depth >= 5` (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Full-100%`** | **Easy** (mạo từ, giới từ, quán ngữ) | 3,232 | 39.12% | 87.41% | 12.59% | 1.329 ± 0.014 | 36.85% | 0.46% |
| | **Hard** (đầu câu, liên từ rẽ nhánh) | 661 | 8.00% | **36.31%** | **63.69%** | **0.446 ± 0.026** | 7.11% | 0.00% |
| | **General Content** (mô tả chung) | 2,460 | 29.77% | 82.56% | 17.44% | 1.282 ± 0.017 | 39.02% | 0.04% |
| | **Visual-Heavy** (vật thể, hành động) | 1,909 | 23.11% | 82.92% | 17.08% | 1.564 ± 0.024 | 54.32% | 0.00% |
| **`Ret-50%`** | Easy / Hard / General / **Visual-Heavy** | 3,140 / 518 / 2,341 / **1,770** | 40.4 / 6.7 / 30.1 / **22.8%** | 87.8 / 54.3 / 85.5 / **88.6%** | 12.2 / 45.8 / 14.5 / **11.4%** | 1.45 / 0.70 / 1.35 / **1.79** | 43.4 / 12.7 / 41.9 / **63.8%** | 0.5 / 0.4 / 0.1 / **0.5%** |
| **`Ret-25%`**<br>*(Sweet Spot)* | Easy / Hard / General | 2,881 / 519 / 2,279 | 38.8 / 7.0 / 30.7% | 88.7 / 62.8 / 85.8% | 11.3 / 37.2 / 14.2% | 1.538 / 0.840 / 1.452 | 45.2 / 19.7 / 47.1% | 1.46 / 0.00 / 0.09% |
| | **Visual-Heavy** *(điểm ngọt)* | 1,748 | 23.54% | **91.76%** | **8.24%** | **1.947 ± 0.026** | **69.74%** | 2.69% |
| **`Cut-0%`**<br>*(Text-Only)* | Easy / Hard / General | 1,383 / 375 / 1,303 | 35.6 / 9.7 / 33.6% | 97.7 / **96.5** / 96.6% | 2.3 / **3.5** / 3.5% | 4.250 / **3.691** / 3.494 | 95.3 / 82.7 / 86.3% | 68.7 / 54.1 / 44.0% |
| | Visual-Heavy | 821 | 21.15% | 98.42% | 1.58% | 4.108 ± 0.048 | 93.06% | 63.34% |

Một phát hiện cực kỳ tinh tế từ **Bảng 1.7** là **điểm ngọt 25% Retention nằm ở nhóm `Visual-Heavy`**: khi tỉa bớt 75% visual KV dư thừa nhưng vẫn giữ 25% cốt lõi, `Visual-Heavy` tăng vọt $t_0$ pass từ `82.92% -> 91.76%`, Zero-Acc giảm quá nửa (`17.08% -> 8.24%`), và tỷ lệ ăn $\ge 2$ tokens đạt `69.74%`. Ngoài ra, kiểm chứng phụ ảnh tĩnh S–V–O (`H3.3`, 50 ảnh COCO, [Báo cáo H3.3](file:///home/hust/Phuc/VDFlash/markdown/6_10_26/bao_cao_h33_msd_image_captioning_svo_20261012.md)) cho mức chênh `0% − 100%` chỉ là `+0.173 [+0.085, +0.262]` — nhắc nhở rằng tốc độ chấp nhận ở 0% visual chủ yếu đến từ ngữ pháp văn bản chứ **không đồng nghĩa** với việc tự bản thân 0% visual hiểu chính xác cấu trúc S–V–O thị giác.

![Hình 4 — Giải phẫu vi mô MSD-7B: Token Roles, Ngữ cảnh trước, Timeline vòng lặp và 4 Hạng mục Iteration](figures/fig04_token_syntax_timeline_iterations.png)

> **Hình 4.** *Trực quan hóa Bảng 1.5–1.7 (§1.3): (a) Đối cực phân nhóm trên 18,991 vị trí: chỉ từ thị giác (`standing`, `clock`, `person`) sụt ở 0% còn các từ rẽ câu (`and`, `of`, `,`, `The`) bật +38 đến +77 pp; (b) Ngữ cảnh token liền trước phơi bày điểm nghẽn chí tử sau dấu `.` (0.26 tok) và `' video'` (0.55 tok); (c) Dữ liệu timeline theo vòng (kèm 95% CI) chỉ rõ `100% Visual` kẹt sát 0 ở Iter 0–2; (d) 4 hạng mục iteration khẳng định cú nhảy của `Hard` (36% $\to$ 97%) ở 0% và điểm ngọt 25% của `Visual-Heavy`.* ([PDF Vector](figures/fig04_token_syntax_timeline_iterations.pdf))

> **Chú giải phân loại nội bộ (§1.3):**
> - **4 hạng mục Iteration (`Easy` / `Hard` / `General Content` / `Visual-Heavy`):** Phân loại từng vòng lặp verify dựa hoàn toàn vào bản chất của **token ứng viên đầu tiên $t_0$**: `Easy` (mạo từ/giới từ/quán ngữ có xác suất ngữ pháp gần bằng 1), `Hard` (từ mở đầu câu sau dấu `.`, liên từ rẽ nhánh `' and'`/`' then'`, hoặc danh từ khung `' video'`/`' scene'`), `General Content` (động từ/tính từ mô tả khung chung), và `Visual-Heavy` (vật thể, hành động hoặc màu sắc cụ thể bắt buộc phải nhìn video mới đoán được).
> - **`Preceding Syntactic Context` & `Boilerplate`:** Phân tích hiệu ứng token đứng ngay liền trước vị trí cần dự đoán; `Boilerplate` chỉ các cụm câu mở khung lặp đi lặp lại trong mô tả video (như `'The video features...'`).
> - **`H3.3 COCO S–V–O`:** Thực nghiệm kiểm chứng phụ trên 50 ảnh tĩnh COCO tập trung vào bộ ba ngữ nghĩa Chủ ngữ – Động từ – Tân ngữ (*Subject–Verb–Object*), nhắc rằng `Cut-0%` tăng tốc ở `MSD` chủ yếu do nối cú pháp văn bản chứ không tự nhìn ra quan hệ thị giác.

---

### 1.4. Kiểm định giả thuyết cơ chế trên `MSD-7B` (`H1b/E6`, `Value Ablation`, `E5 Real-vs-Zero` & `E7 MSD`)

Để phân biệt xem `MSD-7B` sụp đổ ở `Full` do **(i) hình học Softmax bị pha loãng bởi số lượng key quá lớn** hay **(ii) nội dung giá trị (value vectors) của visual keys làm nhiễu hidden state**, chiến dịch kiểm định có kiểm soát (`E6 Full H1b` **12,600 rows**, `E5 Expanded` $n=33$ cặp, `E7 MSD`, [Tổng hợp Hypothesis](file:///home/hust/Phuc/VDFlash/markdown/Baocao_17_9_26/bao_cao_tong_hop_thuc_nghiem_hypothesis_20260910.md), [Báo cáo H1b/H2.1](file:///home/hust/Phuc/VDFlash/markdown/bao_cao_h1b_h21_full_20260909.md)) đã thực hiện **Value Ablation & Real-vs-Zero Decoupling** (**Bảng 1.8**, **Hình 5a–b**):

**Bảng 1.8 — Kiểm định phân rã *Softmax Layout* vs *Visual Feature Value* (`E6 Full`, `Value Ablation` & `E5 Expanded`)**

| Thực nghiệm & Thiết kế | Tập dữ liệu / Nhóm | `Full-100%` | `Ret-25%` (`Red25`) | `Cut-0%` (`Del`) | Đo lường trọng tâm & Kết luận nhân quả |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`E6 Full H1b`**<br>*(last_inst, 600 + 12,000 rows)* | **VDC-50** ($n=50$):<br>Vis Mass / Text Mass / **Top-5 Text**<br>**MVBench** ($n=1,000$):<br>Vis Mass / Text Mass / **Top-5 Text** | 0.8727 / 0.0953 / **0.0517**<br><br>0.3313 / 0.4305 / **0.2127** | 0.6777 / 0.2394 / —<br><br>0.1746 / 0.5117 / — | 0.0000 / **0.6925** / **0.3256**<br><br>0.0000 / **0.6390** / **0.3009** | Xóa visual giải phóng +0.5972$^*$ (VDC) và +0.2084$^*$ (MVB) mass về lại văn bản, chủ yếu dồn vào **Top-5 token văn bản** (tăng 6.3× ở VDC). |
| **Value Ablation**<br>*(Zero V, giữ nguyên Q/K)* | **Attention Δ** (mọi cặp)<br>**Max Abs Logit Δ**: VDC / MVB | 0.000<br>**1.1622** / 0.2176 | 0.000<br>**0.5830** / 0.2199 | 0.000<br>— | Softmax map không hề đổi, nhưng giá trị $V$ thật làm dịch chuyển trực tiếp logits đầu ra tới 1.16 đơn vị (KL bão hòa = 0 dưới greedy). |
| **`E5 Expanded Real vs Zero`**<br>*(VDC@3K, $n=33$ paired, `396+198` rows)* | `last_inst` Vis Mass (**Real == Zero**)<br>`last_inst` Density / Text Mass<br>`all_text` Vis Mass / Density / Text<br>**$L_{\text{draft}}$ (`Full-100%` thật vs `Zero-100%`)** | **0.8685** (3,024 keys)<br>2.885e-4 / 0.0996<br>0.4821 / 2.561e-4 / 0.4340<br>**1.2285 vs 1.5785** | **0.4504** (756 keys)<br>**5.974e-4 (2.07×)** / 0.4203<br>0.2455 / 5.215e-4 / 0.6114<br>**2.2373 vs 2.4240** | 0.0000 (0 keys)<br>— / 0.6941<br>— / — / 0.7812<br>**2.6649 vs 2.6649** | **`Full-100%` vs `Zero-100%` Attention $\Delta = 0.000$** ở **33/33 cặp**, nhưng $L_{\text{draft}}$ (`Real − Zero`) = **-0.3500** `[-0.4259, -0.2820]` ở Full và **-0.1867** `[-0.2772, -0.0953]` ở Red25. |
| **`E7 MSD Framing`**<br>*(Natural vs Answer-Hint)* | **Natural** (`Full-100% -> Ret-25% -> Cut-0%`)<br>**Answer-Hint** (`Full-100% -> Ret-25% -> Cut-0%`) | 1.160<br>1.190 | 1.747<br>1.635 | **2.699** (+1.539)<br>**2.451** (+1.261) | **Interaction:** `-0.2776 [-0.4094, -0.1411]` (cả hai cùng vọt mạnh ở 0% trên MSD, nhưng Natural tăng mạnh hơn). |

> **Phán quyết từ `E5` (Bảng 1.8):** Ngay cả khi đóng băng 100% ma trận Attention (`Δ = 0.000` ở 33/33 cặp giữa visual thật và vector zero đặt cùng vị trí key), việc mang giá trị feature $V$ thật vẫn làm tụt prefix tới **-0.350 tokens** ở `Full`. Do đó có **hai cơ chế cộng hưởng** gây hại cho drafter AR 1 tầng: (1) mẫu số Softmax quá lớn pha loãng mật độ chú ý text/visual 2.1×, và (2) vector giá trị visual bơm nhiễu trực tiếp vào biểu diễn dự đoán khi dung lượng 1 tầng không đủ lọc.

> **Chú giải mã giả thuyết & phép tách cơ chế (§1.4):**
> - **`H1b / E6` (`Top-5 Text Mass`):** Mã truy vết nội bộ cho thực nghiệm kiểm tra giả thuyết *"pha loãng Softmax"*: đo xem khi xóa visual, trọng số chú ý được giải phóng chảy về văn bản nhiều bao nhiêu — cụ thể **`Top-5 Text`** là tổng khối lượng chú ý gom vào 5 token văn bản mạnh nhất.
> - **`Value Ablation` & `E5 Real-vs-Zero`:** Phép đối chứng giữ nguyên hoàn toàn các vị trí key thị giác ($K$) để khóa cứng **cùng bản đồ chú ý Softmax** (`Attention Δ = 0`), chỉ gán toàn bộ vector giá trị **`V = 0` (`Zero-100%`)** nhằm tách rạch ròi tác hại do *nhiễu từ giá trị đặc trưng* khỏi tác hại do *phân tán trọng số Softmax*.
> - **`E7 MSD Framing` (`Natural` vs `Answer-Hint`):** Thiết kế giai thừa đối chiếu giữa prompt tự nhiên thông thường (`Natural`) với prompt đã cài sẵn gợi ý ngữ nghĩa đáp án (`Answer-Hint`) để xem khi câu trả lời bớt phụ thuộc vào thị giác thì độ nhạy cắt visual thay đổi ra sao.

---

### 1.5. Chuyển sang `DFlash` (`Qwen2.5-VL-3B`) — Kiểm định `H1.1`, `H2.1` (`900` rows), `H3.1` & `H3.2` Depth Matrix (`18,900` runs)

Khi chuyển từ AR 1-layer `MSD-7B` sang kiến trúc **Block-Diffusion đa tầng `DFlash`** (`Qwen2.5-VL-3B-Instruct`), toàn bộ bức tranh giả thuyết đảo chiều căn bản (**Bảng 1.9**, **Bảng 1.10**, **Hình 5c–d**, **Hình 6a**):

**Bảng 1.9 — Tổng hợp kiểm định giả thuyết trên `DFlash` (`H1.1`, `E7-DFlash H2.1`, `Phase 2 H2.1`, `H3.1`)**

| Kiểm định giả thuyết | Thiết kế & Quy mô | Số liệu định lượng chính | Diễn giải & Phán quyết khoa học |
| :--- | :--- | :--- | :--- |
| **`H1.1` — OOD Representation Shift**<br>([DFlash-Sparrow Exp](file:///home/hust/Phuc/VDFlash/markdown/Baocao_15_10_26/Dflash_Sparrow_exp/BAO_CAO_TONG_HOP_DFLASH_SPARROW_EXP.md)) | `DFlash 5-layer` (`20e-llava68k`), PCA 32 PCs & Residual trên mọi tầng | Cắt visual làm hidden state trôi khỏi phân phối LLaVA ở **tất cả các tầng** ($p < 0.05$); xóa 8 visual keys ảnh hưởng khác biệt so với xóa 8 text keys. | Ủng hộ dấu hiệu **OOD drift** khi Cut visual trên checkpoint đa phương thức (lưu ý Tier 2: chưa có phân phối gốc để đo Mahalanobis `H1a`). |
| **`E7-DFlash H2.1` Framing**<br>*(Natural vs Answer-Hint, 300 rows, $n=50$)* | So `Full-100% / Ret-25% / Cut-0%` ($L_{\text{draft}}$) và Density-Ratio | • **Natural ($L_{\text{draft}}$):** `0.9382 -> 0.9548 -> 0.8658` (`Cut-0% − Full-100%` = **-0.0724** `[-0.1215, -0.0240]`).<br>• **Hint:** `1.0978 -> 1.1517 -> 1.1211` (`Del−Full` = `+0.0233 [-0.0331, +0.0793]`).<br>• **Interaction:** **+0.0957** `[+0.0302, +0.1542]`. | **Trái ngược `MSD-7B`:** ở chế độ mô tả tự nhiên, cắt visual làm `DFlash` **tụt có ý nghĩa**, chỉ khi có Answer-Hint mới không tụt.<br>• Density-ratio: `Question DR = 18.755` vs `Vis DR = 0.528`; `Hint` có mass cao (`0.219->0.372`) nhưng `Hint DR` (`7.531`) < `Question DR` (`10.011`, ratio `0.761`) $\to$ do độ dài token gợi ý lớn. |
| **`Phase 2 H2.1` Task Format**<br>([Phase 2 README](file:///home/hust/Phuc/VDFlash/results/phase2_summary_20260923/README.md), **900 rows**) | `Natural / MCQ / MCQ2` $\times$ `LLaVA / ShareGPT` (`Full / Zero / Cut`) | • **LLaVA ($\tau_{\text{eff}}$):** Natural `2.28/2.11/2.15` $\to$ MCQ `1.63/1.69/1.97` (**94%** Acc, 100% lossless) $\to$ **MCQ2 `4.95/4.96/5.10`** (**96%** Acc, 100% lossless, **1.33–1.35× E2E**).<br>• **ShareGPT:** Natural `1.46/1.53/1.55` $\to$ MCQ `4.22/4.85/4.95` $\to$ **MCQ2 `4.40/4.52/4.59`** (96% Acc, 1.29–1.31×). | Định dạng đáp án đóng (`MCQ2`) cho phép `DFlash` đạt $\tau_{\text{eff}} \approx 4.5\text{–}5.1$ ngay cả khi bỏ sạch visual; giải thích vì sao benchmark trắc nghiệm ngắn che khuất độ nhạy visual. |
| **`H3.1` Temporal Progress**<br>([Phase 2 CSV](file:///home/hust/Phuc/VDFlash/results/phase2_summary_20260923/h31/acc_length_output_progress.csv), [E7 H3.1 CSV](file:///home/hust/Phuc/VDFlash/results/e7_dflash_h3_20260911/analysis/h31_dflash_position_statistics.csv)) | **Phase 2 MSD (200 rows):** 25.7K vis (`100/50/25/0%`)<br>**E7 DFlash (`n=50`, 150 rows):** Bins 0..7 (64 tok) | • **MSD VDC-50 ($L_{\text{draft}}$, `10%->100%`):** `Full-100%`: `0.721->1.219` (Verify 27.51s, 1.027× E2E, 13.40 tok/s); `50%`: `0.784->1.363` (1.120×); `25%`: `0.810->1.471` (1.181×); `0%`: `2.727->3.669` (**11.71s Verify, 1.806× E2E, 31.03 tok/s**).<br>• **DFlash Bins `0..7`:** `Full` `0.232 -> 0.062`, `Zero` `0.209 -> 0.055`, `Cut` `0.220 -> 0.058`. `Late−Early`: Cut **`+0.0053 [-0.0058, +0.0165]`**, Zero `+0.0045 [-0.0063, +0.0160]`. | **Bác bỏ giả thuyết `H3.1` trên `DFlash`:** trong khi `MSD` tăng dốc từ đầu đến cuối câu, lợi ích khi Cut trên `DFlash` **không** tập trung ở nửa sau câu trả lời. |

![Hình 5 — Kiểm định giả thuyết H1b/E6, E5 Real-vs-Zero, H2.1 Framing & H3.1 Output Progress](figures/fig05_hypotheses_h1_h21_h31.png)

> **Hình 5.** *Trực quan hóa Bảng 1.8 & Bảng 1.9 (§1.4–§1.5): (a) `E6`: cắt visual đẩy mass về Top-5 text tokens dù Attention Δ = 0 dưới Value Ablation; (b) `E5` ($n=33$): khóa chặt cùng softmax mass (0.869), visual thật vẫn kéo giảm prefix **-0.350$^*$**; (c) `H2.1`: Answer-Hint triệt tiêu sụt giảm trên DFlash (+0.096$^*$) và định dạng `MCQ2` bùng nổ lên 4.9–5.1 bất chấp 0% visual; (d) `H3.1` từ CSV thực nghiệm: `MSD` tăng dốc theo % tiến độ sinh trong khi `DFlash` bác bỏ xu hướng muộn (+0.0053 NS).* ([PDF Vector](figures/fig05_hypotheses_h1_h21_h31.pdf))

Trọng tâm tiếp theo của Chương 1 là **Ma trận `H3.2` Drafter Depth Scaling (`1 vs 3 vs 5 tầng`, tổng cộng `18,900` runs)** ([Báo cáo H3.2 Depth](file:///home/hust/Phuc/VDFlash/markdown/bao_cao_h32_depth_20260915.md), [06_depth_progress_hint](file:///home/hust/Phuc/VDFlash/markdown/6_11_26/06_depth_progress_hint.md), [tau_effective.csv](file:///home/hust/Phuc/VDFlash/results/phase2_summary_20260923/h32/tau_effective.csv)), quét đầy đủ 2 benchmark (`VDC-50` & `MVBench`) $\times$ 2 corpus huấn luyện (`LLaVA-68K` & `ShareGPT-68K`) $\times$ 3 điều kiện (`Full / Zero / Cut`) (**Bảng 1.10**, **Hình 6a**):

**Bảng 1.10 — Toàn bộ Ma trận `H3.2` Drafter Depth Scaling (`18,900` runs trên `DFlash Qwen2.5-VL-3B`, trích từ `tau_effective.csv`)**

| Benchmark | Corpus Huấn luyện | Depth | `n` (F/Z/C) | $\tau_{\text{eff}}$ `Full-100%` | $\tau_{\text{eff}}$ `Zero-100%` | $\tau_{\text{eff}}$ `Cut-0%` | `Full-100% − Zero-100%` [95% CI] & Tương tác |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`VDC-50`**<br>*(Caption dài)* | **`LLaVA-68K`**<br>*(Multimodal)* | D1<br>**D3**<br>D5 | 50 / 50 / 50<br>50 / 50 / 50<br>50 / 50 / 50 | 1.9874<br>**2.3260**<br>2.3283 | 1.9598<br>2.1724<br>2.2208 | 1.9566<br>2.1890<br>2.2313 | `+0.0275` `[+0.0001, +0.0545]`<br>**`+0.1536`** `[+0.1036, +0.2059]` (`D3−D1` = **+0.1261$^*$**)<br>`+0.1075` `[+0.0448, +0.1690]` (`D5−D1` = **+0.0799$^*$**, `D5−D3` NS) |
| **`VDC-50`**<br>*(Caption dài)* | **`ShareGPT-68K`**<br>*(Thuần Text)* | D1<br>**D3**<br>D5 | 50 / 50 / 50<br>50 / 50 / 50<br>50 / 50 / 50 | 1.4622<br>1.4718<br>1.4958 | 1.4795<br>**1.5431**<br>1.5498 | 1.4779<br>1.5363<br>**1.5516** | `-0.0173` `[-0.0318, -0.0043]`<br>**`-0.0713`** `[-0.0997, -0.0412]` (`D3−D1` = **-0.0540$^*$**)<br>`-0.0540` `[-0.0826, -0.0261]` (`D5−D1` = **-0.0367$^*$**, `D5−D3` NS) |
| **`MVBench`**<br>*(Short MCQ)* | **`LLaVA-68K`**<br>*(Multimodal)* | D1<br>D3<br>D5 | 963 / 963 / 963<br>960 / 958 / 954<br>933 / 937 / 940 | 1.5631<br>2.1024<br>**2.2787** | 1.6395<br>2.1305<br>2.2647 | 1.6263<br>2.1581<br>2.2383 | `Full−Zero`: `-0.0764 -> -0.0281 -> +0.0140`<br>(Chỉ lên D5 mới dương nhẹ trên MVBench; Speedup `1.04 -> 1.11 -> 1.12×`) |
| **`MVBench`**<br>*(Short MCQ)* | **`ShareGPT-68K`**<br>*(Thuần Text)* | D1<br>**D3**<br>D5 | 963 / 963 / 963<br>952 / 825 / 812<br>911 / 773 / 769 | 1.7451<br>2.5432<br>2.5258 | 1.7405<br>2.8362<br>2.6807 | 1.7413<br>**2.8440**<br>2.6736 | `Full−Zero`: `+0.0046 ->` **`-0.2930`** `-> -0.1549`<br>(Trên `D3`, cắt visual giúp $\tau_{\text{eff}}$ vọt **+0.301**; Speedup `1.05 -> 1.10–1.13×`) |

Quy luật từ **18,900 runs `H3.2`** giải thích trọn vẹn sự phân hóa giữa `MSD` và `DFlash`:
- **Tăng chiều sâu từ 1 $\to$ 3 tầng chỉ có ích cho visual khi được huấn luyện bằng dữ liệu đa phương thức (`LLaVA-68K`):** Tương tác `D3 − D1` đổi dấu hoàn toàn giữa **`LLaVA-68K` (+0.1261$^*$)** và **`ShareGPT-68K` (-0.0540$^*$)** trên `VDC-50`, trong khi bước lên 5 tầng (`D5 − D3`) không mang lại thêm lợi thế khai thác visual.
- **Không sụp đổ 1-layer baseline:** Ngay cả `DFlash Depth 1` nhận `hidden_states` đã qua Target hoàn toàn không lặp lại sự sụp đổ của `MSD` 1-layer (mở đường cho kiểm chứng 25K ở §2.3).

> **Chú giải các giả thuyết H1.1 – H3.2 (§1.5):**
> - **`H1.1` (OOD Drift / `PCA 32 PCs` vs `H1a Mahalanobis`):** Kiểm tra xem cắt visual có làm vector ẩn của Drafter bị lệch phân phối (*Out-of-Distribution*) khỏi không gian chuẩn khi train trên LLaVA không (dùng 32 thành phần chính `PCA` thay cho khoảng cách `Mahalanobis` trong `H1a` vì không lưu sẵn ma trận hiệp phương sai của tập train gốc).
> - **`E7-DFlash H2.1` & `Density-Ratio (DR)`:** Trong bài toán cài `Answer-Hint`, vì đoạn gợi ý dài hơn câu hỏi gốc nên dễ gây ngộ nhận `Hint Mass` cao; **`Density-Ratio`** chuẩn hóa trọng số chú ý theo **mật độ từng token** so với nền đều để chỉ ra token gợi ý thực chất nhận chú ý/token thấp hơn câu hỏi chính.
> - **`Phase 2 H2.1` (`Natural / MCQ / MCQ2`):** So sánh ba kiểu định dạng câu hỏi — `Natural` (mô tả tự do), `MCQ` (trắc nghiệm A/B/C/D ngắn), và **`MCQ2`** (mẫu trắc nghiệm đóng chuẩn hóa dài ~113 tok có khung trả lời cố định khiến Drafter đoán rất trúng `τ_eff ≈ 4.5–5.1` dù cắt 0% hình ảnh).
> - **`H3.1` (`Temporal Progress`, `Bins 0..7`):** Chia toàn bộ độ dài câu trả lời thành 8 chặng bằng nhau từ đầu (`Bin 0`) tới cuối (`Bin 7`) để kiểm tra giả thuyết "cắt visual chỉ có lợi ở nửa cuối câu".
> - **`H3.2` (Drafter Depth Scaling):** Ma trận đối chứng hệ thống giữa số tầng của DFlash (**1 / 3 / 5 tầng**) với nguồn dữ liệu huấn luyện (**đa phương thức `LLaVA-68K` vs thuần text `ShareGPT-68K`**).

---

### 1.6. Đối đầu trực tiếp `DFlash-3B` vs `MSD-7B` (`13/10/2026`), Nghịch lý Parser & Epoch `6e vs 20e`

Trước khi bước sang ma trận H200 của Chương 2, dự án đã chạy đợt đối đầu **13/10/2026** giữa **`DFlash Depth-3` (`Qwen2.5-VL-3B`, [`results/dflash_eval_20261013/`](file:///home/hust/Phuc/VDFlash/results/dflash_eval_20261013))** và **`MSD-7B` (`Qwen2-VL-7B`, [`results/msd_eval_20261007/`](file:///home/hust/Phuc/VDFlash/results/msd_eval_20261007))** ([Tổng hợp DFlash-Sparrow Exp](file:///home/hust/Phuc/VDFlash/markdown/Baocao_15_10_26/Dflash_Sparrow_exp/BAO_CAO_TONG_HOP_DFLASH_SPARROW_EXP.md), [Kiểm chứng Sparrow/MSD với DFlash](file:///home/hust/Phuc/VDFlash/markdown/Baocao_15_10_26/Dflash_Sparrow_exp/BAO_CAO_KIEM_CHUNG_SPARROW_MSD_VOI_DFLASH.md)), song song với đối chứng thời lượng huấn luyện **`Epoch 6e vs 20e`** trên `MVBench` ($N=500$, cùng GPU `cuda:0`, [Báo cáo 6e vs 20e](file:///home/hust/Phuc/VDFlash/markdown/Baocao_26_8_26/dflash20e_vs_6e_report_2026-08-26/REPORT.md)) (**Bảng 1.11**, **Hình 6b–c**):

**Bảng 1.11 — Đối đầu `DFlash-3B` vs `MSD-7B` (`13/10/2026`) & Epoch Ablation `6e vs 20e` (`MVBench cuda:0`)**

| Thực nghiệm đối đầu | Hệ thống / Biến thể | Dataset / Thiết lập | Hiệu năng ($L_{\text{draft}}$ / $\tau_{\text{eff}}$ / `Decode Speedup` / `E2E Speedup`) | Độ chính xác & Cảnh báo phương pháp luận |
| :--- | :--- | :--- | :--- | :--- |
| **13/10 Cross-Model**<br>*(2 target: 3B vs 7B)* | **`DFlash Depth-3`**<br>*(Qwen2.5-VL-3B)* | **VidHalluc** ($N=100$, `Full-100% -> Cut-0%`)<br>**VideoChair** ($N=100$, `Full-100% -> Cut-0%`) | VH: $\tau_{\text{eff}}$ `1.945–1.965`, Decode `1.555×–1.602×`, E2E `1.084×–1.089×`<br>VC: $\tau_{\text{eff}}$ `2.415 -> 2.266`, Decode `1.686×–1.779×`, E2E `1.441×–1.491×` | VH: Exact Parity **93.0%**, Task Acc **58.0%** (Binary **68.0%**).<br>VC: `CHAIR_i` = **71.15%**, Obj-Prec = **28.85%**, Obj-Rec = 15.74%. |
| | **`MSD-7B`**<br>*(Qwen2-VL-7B)* | **VidHalluc** ($N=100$, `Full-100% -> Cut-0%`)<br>**VideoChair** ($N=100$, `Full-100% -> Cut-0%`) | VH: $L_{\text{draft}}$ `1.04 -> 2.63` ($\tau_{\text{eff}}$ `2.04 -> 3.63`), Decode `0.63× -> 1.14×`<br>VC: $L_{\text{draft}}$ `1.52 -> 3.46` ($\tau_{\text{eff}}$ `2.52 -> 4.46`), Decode `0.67× -> 1.22×`, E2E `0.77× -> 1.29×` | **Audit sửa lỗi Parser:** Script [`compare_dflash_vs_msd.py`](file:///home/hust/Phuc/VDFlash/scripts/compare_dflash_vs_msd.py) báo sai `10.6–11.0%` do `MSD-7B` xuất **61% câu mô tả dài**; Acc thực = **47.00%** (vẫn < 58.0%). VC `CHAIR_i` = **92.05%**, Prec = 7.95%. |
| **Epoch `6e vs 20e`**<br>*(DFlash Depth-5, cùng GPU `cuda:0`)* | **`6e` vs `20e` LLaVA-68K**<br>**`6e` vs `20e` ShareGPT-68K** | **MVBench** ($N=500$,<br>`0/500` target hash đổi) | LLaVA: $\tau_{\text{eff}}$ `2.248 -> 1.951` (**-13.2%**), E2E Speedup `1.093 -> 1.041`, Decode Speedup `1.052 -> 0.958`<br>ShareGPT: $\tau_{\text{eff}}$ `2.495 -> 2.292` (**-8.1%**), E2E Speedup `1.107 -> 1.066`, Decode Speedup `1.093 -> 1.026` | **Chất lượng bất biến:** Exact Parity **99.8%**, Task Acc **58.2%**, ROUGE-L **0.225**, BLEU **0.592** ở mọi cấu hình.<br>**Kết luận:** Train kéo dài **20 epoch làm giảm 8%–13% $\tau_{\text{eff}}$** (overfit phân phối ngắn hạn). *(E2E/Decode Speedup trong nguồn gốc ký hiệu là `ESR`/`DSR`.)* |

---

### 1.7. Kiểm chứng các bẫy phương pháp luận & Hiện vật Tier 3 bị loại (`MSD-3B` 0-shift Bug, Cross-GPU & Tolerance)

Quá trình audit sâu toàn bộ Nhóm 1 phát hiện và cô lập triệt để **3 artifact Tier 3** nhằm ngăn chặn rò rỉ sai lệch vào các kết luận thiết kế Method của Chương 2–7 (**Hình 6d**):

1. **Lỗi căn chỉnh nhãn `0-shift` trên `MSD-3B Local` (`2,400` runs — [Depth 3 vs 5](file:///home/hust/Phuc/VDFlash/markdown/6_10_26/BAO_CAO_SO_SANH_DEPTH_3_VS_DEPTH_5.md)):** Hai checkpoint local EAGLE-style (`msd-depth3` 80k & `msd-depth5` 48k) cho $L_{\text{draft}} = 0.000$ ($\tau_{\text{eff}} = 1.000$, Depth 3) và $L_{\text{draft}} = 0.384$ (VH) / $0.237$ (VC) / $0.379$ (VDC) ($\tau_{\text{eff}} = 1.24\text{–}1.38$) với $t_0$ Pass chỉ `23.3%–34.4%`, đồng thời **trơ hoàn toàn** qua mọi mức cắt visual `100% -> 0%` dù đạt ROUGE-L ngữ nghĩa `0.80–0.81 (VH)` và `0.63 (VDC)` so với Target. Nguyên nhân gốc là **lỗi `0-shift` (lệch nhãn vị trí kế tiếp)** khi huấn luyện drafter — bài học bắt buộc loại vĩnh viễn khỏi mọi bảng Track 1 (3B) trong Chương 6.
2. **Sai lệch Hash do chạy chéo GPU (`VDC-50` trong [Báo cáo 6e vs 20e](file:///home/hust/Phuc/VDFlash/markdown/Baocao_26_8_26/dflash20e_vs_6e_report_2026-08-26/REPORT.md)):** Chạy `6e` trên `cuda:0` và `20e` trên `cuda:1` khiến target hash thay đổi ở **48/50 mẫu VDC-50** (khác hẳn `MVBench` cùng GPU `0/500` đổi), dẫn tới loại bỏ số liệu `VDC-50` của đợt `6e vs 20e`.
3. **Bật `allow_out_of_tolerance` trong đợt thử DFlash tháng 8 ([REPORT_FINAL.md](file:///home/hust/Phuc/VDFlash/markdown/Baocao_26_8_26/Dflash_qwen25vl3b_final_paper_style_main/REPORT_FINAL.md), `41,330` rows):** Tập log tháng 8 ghi nhận sự suy giảm $\tau_{\text{eff}}: 2.559 \to 2.373 \to 2.191 \to 2.135$ và E2E Speedup `1.897× -> 1.318×` từ `400 -> 25K` cùng Draft context mass trên 5 tầng (`@400: 0.783 / 0.664 / 0.831 / 0.742 / 0.965`; `@3K: 0.830 / 0.717 / 0.857 / 0.758 / 0.971`), nhưng chứa **413 decode mismatches (`INCOMPLETE DIAGNOSTIC`)**. Sau bài học này, toàn bộ Nhóm 2–6 siết chặt kỷ luật: **cùng GPU, khóa Target Trajectory + SHA256 hash, ghép cặp per-sample, và báo cáo 95% bootstrap CI**.

![Hình 6 — H3.2 Depth Matrix (18,900 runs), Đối đầu 13/10, Epoch 6e-vs-20e và Audit Tier 3](figures/fig06_depth_scaling_h2h_epoch.png)

> **Hình 6.** *Trực quan hóa Bảng 1.10–1.11 & Audit Tier 3 (§1.5–§1.7): (a) Toàn cảnh `H3.2` (18,900 runs trên `VDC-50` và `MVBench`): `Full−Zero` chỉ dương rõ ở `LLaVA-68K` Depth 3–5 và đảo âm sâu ở `ShareGPT-68K`; (b) Đối đầu `13/10`: `DFlash-3B` miễn nhiễm sụp đổ ở 100% visual và giảm `CHAIR_i` từ 92.1% xuống 71.2% (kèm lưu ý sửa lỗi parser `47%` vs `11%`); (c) `Epoch 6e vs 20e` trên `MVBench cuda:0` chứng minh 20e làm giảm 8%–13% $\tau_{\text{eff}}$, cùng kết quả phụ `H3.3` COCO SVO; (d) Hậu kiểm loại trừ `MSD-3B 0-shift bug` và các lỗi Tier 3.* ([PDF Vector](figures/fig06_depth_scaling_h2h_epoch.pdf))

> **Chú giải các lỗi nội bộ & bẫy thực nghiệm đã loại trừ (§1.6–§1.7):**
> - **Nghịch lý Parser `compare_dflash_vs_msd.py`:** Lỗi trích xuất đáp án cũ chỉ quét ký tự đầu hoặc mẫu cứng nên gắn nhầm 61% câu giải thích dài của `MSD-7B` thành trả lời sai (`10.6–11.0%`), sau khi sửa bộ chấm đạt mức thực tế `47.00%` (vẫn thấp hơn `58.0%` của `DFlash-3B`).
> - **Lỗi căn chỉnh nhãn `0-shift` (`MSD-3B Local`):** Lỗi dịch chỉ số nhãn sai 1 vị trí trong vòng train (`next-token` bị trượt về `current-token` trên nhánh EAGLE-3B tự train cục bộ), khiến model đọc giống câu Target về ngữ nghĩa nhưng không ghép khớp đúng vị trí slot đầu (`L_draft = 0.00–0.38`) — không phải khuyết tật của kiến trúc gốc.
> - **`Cross-GPU Hash Drift` & `allow_out_of_tolerance`:** Chạy đối chứng hai nhánh trên hai GPU khác nhau (`cuda:0` 3090 vs `cuda:1` A4000) làm lệch 1-bit làm tròn FP khiến chuỗi AR Baseline bị rẽ nhánh (`target hash đổi`), còn cờ `allow_out_of_tolerance` cho phép chấp nhận sai khác quá ngưỡng gây lọt **413 mismatch** trong nhật ký tháng 8.

---

## CHƯƠNG 2 — Nhóm 2: Ma Trận Visual Budget, Layer Selection & Attention Dilution trên DFlash và DSpark

> **Tóm tắt chương (Cuối 10/2026 – Đầu 11/2026):**  
> • **Câu hỏi cốt lõi:** Vị trí tầng trích xuất (`feature fusion layers`) có thay đổi phản ứng với visual ở ngữ cảnh 400–25K không, và vì sao mật độ chú ý visual lại pha loãng?  
> • **Quy mô:** Ma trận H200 gồm 5 cấu hình DFlash 3-layer $\times$ 4 budgets $\times$ 6 điều kiện (6,000 cases) + đo Softmax Density + kiểm chứng cực hạn (`DFlash D1`, `DSpark Phase 1`, `Text Suffix`) + sweep `13/10` (800 runs).  
> • **Kết luận chính:** Cả 5 cấu hình đều theo **chuyển pha 2 vùng** (400–3K cần visual; 13K–25K bão hòa/đảo chiều do visual density pha loãng **18.8×**), `Zero` luôn tệ nhất, và $H[T]$ tự nó giữ tới **98.77%** hiệu năng ngay cả trên drafter thuần text.

### 2.1. Chiến dịch 5 Cấu hình DFlash 3-Layer trên H200 (`6,000` cases, VDC50)

Chiến dịch H200 ([So sánh 4-Config H200](file:///home/hust/Phuc/VDFlash/markdown/Baocao_DFlash_4Config_20261029/tong_hop_so_sanh_4_config_dflash.md), [01_visual_budget_retention](file:///home/hust/Phuc/VDFlash/markdown/6_11_26/01_visual_budget_retention.md)) quét đầy đủ 5 cấu hình DFlash 3-layer (Phase 2 LLaVA-68K, step 6375) qua 4 budgets (400, 3K, 13K, 25K) và 6 mức retention (`full, zero, cut, ret75, ret50, ret25`), tổng hợp tại **Bảng 2.1**:

**Bảng 2.1 — Ma trận $\tau_{\text{eff}}$ và paired contrasts 95% CI qua 5 cấu hình DFlash 3-layer trên H200 (VDC50)**

| Cấu hình (`layers`) | Budget | `Full-100%` | `Cut-0%` | `Zero-100%` | `Ret-25%` | $\Delta\tau_{\text{eff}}$ (`Cut-0%−Full-100%`) | $\Delta\tau_{\text{eff}}$ (`Zero-100%−Full-100%`) | Nhận xét nhanh |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`high_only`**<br>`[26,28,30,32,34]` | 400<br>3K<br>13K<br>25K | 2.538<br>2.426<br>2.250<br>2.262 | 2.480<br>2.333<br>2.209<br>2.256 | 2.485<br>2.337<br>2.181<br>2.154 | 2.566<br>2.382<br>2.287<br>**2.318** | -0.057 [-0.17,+0.05]<br>**-0.092** [-0.16,-0.02]<br>-0.040 [-0.10,+0.02]<br>-0.006 [-0.07,+0.06] | -0.053 [-0.16,+0.05]<br>**-0.088** [-0.16,-0.02]<br>**-0.069** [-0.13,-0.01]<br>**-0.108** [-0.17,-0.05] | 3K cần visual; 25K `cut ≈ full`, `zero` tệ nhất. |
| **`middle_high`**<br>`[17,19,25,33,34]` | 400<br>3K<br>13K<br>25K | 2.508<br>2.407<br>2.242<br>2.209 | 2.413<br>2.342<br>2.240<br>2.229 | 2.457<br>2.315<br>2.181<br>2.183 | 2.469<br>2.391<br>2.231<br>**2.271** | **-0.096** [-0.17,-0.02]<br>**-0.065** [-0.13,-0.003]<br>-0.002 [-0.06,+0.06]<br>+0.020 [-0.05,+0.09] | -0.051 [-0.14,+0.04]<br>**-0.092** [-0.16,-0.03]<br>**-0.061** [-0.12,-0.01]<br>-0.027 [-0.09,+0.03] | 400–3K cần visual; 13K–25K bão hòa, `ret25` tăng. |
| **`middle_high_2`**<br>`[17,28,30,32,34]` | 400<br>3K<br>13K<br>25K | 2.532<br>2.382<br>2.222<br>2.180 | 2.470<br>2.372<br>2.212<br>**2.295** | 2.484<br>2.340<br>2.183<br>2.182 | 2.493<br>**2.421**<br>**2.277**<br>**2.275** | -0.062 [-0.14,+0.02]<br>-0.010 [-0.07,+0.05]<br>-0.010 [-0.06,+0.04]<br>**+0.115** [+0.04,+0.19] | -0.048 [-0.13,+0.04]<br>-0.042 [-0.11,+0.02]<br>-0.039 [-0.10,+0.02]<br>+0.002 [-0.06,+0.06] | **Nhạy quá tải 25K nhất:** `cut` vượt `full` +0.115*. |
| **`shallow_high`**<br>`[1,28,30,32,34]` | 400<br>3K<br>13K<br>25K | 2.491<br>2.430<br>2.213<br>2.211 | 2.449<br>2.309<br>2.245<br>2.229 | 2.418<br>2.300<br>2.167<br>2.121 | 2.482<br>2.402<br>2.240<br>**2.294** | -0.042 [-0.13,+0.05]<br>**-0.121** [-0.19,-0.05]<br>+0.033 [-0.03,+0.10]<br>+0.018 [-0.05,+0.08] | -0.073 [-0.16,+0.01]<br>**-0.130** [-0.20,-0.07]<br>-0.046 [-0.10,+0.01]<br>**-0.090** [-0.15,-0.03] | **Phụ thuộc 3K mạnh nhất** (-0.121); `zero` 25K thấp nhất. |
| **`balanced`**<br>`[1,9,17,25,33]` | 400<br>3K<br>13K<br>25K | 2.464<br>2.412<br>2.245<br>2.259 | 2.457<br>2.311<br>2.232<br>2.279 | 2.406<br>2.321<br>2.180<br>2.164 | 2.447<br>2.371<br>2.273<br>**2.287** | -0.007 [-0.06,+0.05]<br>**-0.101** [-0.15,-0.06]<br>-0.013 [-0.06,+0.03]<br>+0.020 [-0.03,+0.07] | **-0.058** [-0.10,-0.01]<br>**-0.091** [-0.15,-0.02]<br>**-0.065** [-0.11,-0.02]<br>**-0.095** [-0.13,-0.06] | Ổn định nhất ở `full` (2.259); `ret50/75` = 2.298–2.299. |

> **Lưu ý Output Contract ([09_attention_output_contract](file:///home/hust/Phuc/VDFlash/markdown/6_11_26/09_attention_output_contract.md)):** Trong chiến dịch 5 cấu hình, các chỉ số `BLEU / ROUGE-L` gần với Target nhưng tỷ lệ **`Exact Parity`** chỉ đạt 0%–22% (0%–2% ở 25K). Vì vậy, chiến dịch này chứng minh **acceptance sensitivity** chứ chưa phải lossless tốc độ (nguyên nhân sai khác 1-ULP `bf16` của Target Verifier được giải mã ở §5.2).

> **Chú giải 5 cấu hình Layer Selection & Output Contract (§2.1):**
> - **Quy ước 5 cấu hình trích chọn tầng Target:** Trên Target `Qwen2.5-VL-3B` gồm **36 tầng**, `DFlash` trích trạng thái ẩn tại 5 mốc tầng khác nhau để điều kiện hóa Drafter: **`high_only`** `[26,28,30,32,34]` (chỉ 5 tầng đỉnh sát không gian từ vựng), **`middle_high`** `[17,19,25,33,34]` (rải giữa–đỉnh), **`middle_high_2`** `[17,28,30,32,34]` (1 neo tầng giữa + 4 tầng đỉnh), **`shallow_high`** `[1,28,30,32,34]` (1 tầng thô đầu + 4 tầng đỉnh), và **`balanced`** `[1,9,17,25,33]` (phân bố đều từ nông đến sâu — là cấu hình chuẩn xuyên suốt Chương 3–6).
> - **`Output Contract` & `Acceptance Sensitivity`:** Hợp đồng kiểm tra đầu ra — yêu cầu phân biệt phép đo độ dài khớp tức thời trên quỹ đạo (*acceptance sensitivity*) với bài toán bảo toàn 100% chuỗi sinh (`Exact Parity`); ở chuỗi dài 25K, sai số dấu phẩy động phần cứng làm rẽ nhánh chuỗi sinh dù chất lượng văn bản giữ nguyên.

### 2.2. Hệ phân cấp Mật độ Chú ý 3 bậc & Hiện tượng Attention Dilution

Đo ma trận Softmax bên trong 3 tầng Draft (`balanced`, 400 $\to$ 25K) giải thích trực tiếp nguyên nhân trượt đỉnh từ `Full` sang `25%–75%` ở 25K (**Bảng 2.2** và **Hình 7**):

$$\text{Density}_{\text{GenText}} \ (10^{-2}) \quad \gg \quad \text{Density}_{\text{Question}} \ (10^{-3}) \quad \gg \quad \text{Density}_{\text{Visual}} \ (10^{-4} \to 10^{-5})$$

**Bảng 2.2 — Hệ phân cấp mật độ Softmax trên mỗi token trong Draft Context (`balanced`)**

| Nhóm Key trong Draft Context | Mật độ ở 400 | Mật độ ở 25K | Mass % ở 25K | Biến thiên từ 400 $\to$ 25K |
| :--- | :---: | :---: | :---: | :--- |
| **Generated Text** (token vừa sinh) | $1.27 \times 10^{-2}$ | **$3.53 \times 10^{-2}$** | 23.4% | Cao gấp **1,835.7×** mỗi visual token tại 25K. |
| **Question Text** (câu hỏi prompt) | $8.08 \times 10^{-4}$ | $1.44 \times 10^{-3}$ | 16.1% | Cao gấp **74.7×** mỗi visual token tại 25K. |
| **Visual Tokens** | $3.60 \times 10^{-4}$ | **$1.92 \times 10^{-5}$** | 47.9% | Số token tăng **62.5×**, mật độ/token giảm **18.8×**; Entropy chuẩn hóa $H_{\text{norm}}$ tăng 0.449 $\to$ 0.543 (0.602 ở `middle_high_2` 13K). |

![Hình 7 — Ma trận 5 cấu hình DFlash và sự pha loãng mật độ chú ý](figures/fig07_dflash_5config_density.png)

> **Hình 7.** *Trực quan hóa Bảng 2.1 & Bảng 2.2: (a) Ma trận hiệu ứng $\Delta\tau_{\text{eff}}(\text{Cut}-\text{Full})$ qua 5 cấu hình $\times$ 4 budgets trên H200 (6,000 cases); (b) Đường cong Retention ở 25K cho thấy 100% `Full` trũng xuống và đỉnh trượt sang 25%–75%; (c) Hệ phân cấp mật độ 3 bậc ($\text{GenText} \gg \text{Question} \gg \text{Visual}$) và mức pha loãng 18.8× ở 25K.* ([PDF Vector](figures/fig07_dflash_5config_density.pdf))

> **Chú giải thang đo mật độ Softmax (§2.2):**
> - **Hệ phân cấp 3 nhóm Key (`GenText / Question / Visual`) & $H_{\text{norm}}$:** Trong context của Drafter, `GenText` là các token văn bản *mới sinh gần đây* (mật độ chú ý mỗi token cao gấp **1,835.7×** visual token ở 25K), `Question` là văn bản câu hỏi, còn `Visual` là các patch video; **$H_{\text{norm}}$** là *Normalized Shannon Entropy* (chuẩn hóa về $[0,1]$) đo mức độ dàn trải của bản đồ Softmax — tăng từ `0.449 -> 0.543` khi số token video phình 62.5× gây pha loãng sự tập trung.

---

### 2.3. Các bằng chứng cực hạn về sự đủ của $H[T]$ so với $H[V]$

Ba kiểm chứng độc lập trên kiến trúc nông, mô hình thuần text và cắt hậu tố văn bản củng cố vai trò trung tâm của **Target Text States $H[T]$** (**Hình 8a–b**):

1. **DFlash 1-Layer (`Depth 1`, 98M params) trên Long Video 25K (`VDC-15`, A100)** ([Báo cáo 15](file:///home/hust/Phuc/VDFlash/markdown/Visualcut_retention_report/raw_reports/15_DFlash_Depth1_LongVideo_25K_Evaluation.md)): Hoàn toàn **không sụp đổ baseline** như MSD 1-layer ($\tau_{\text{Full}} = 1.9180 \pm 0.1287$). Khi cắt sạch 0% visual, `Cut` vượt trội có ý nghĩa thống kê: $\tau_{\text{Cut}} = 1.9617 \pm 0.1206$ ($\Delta\tau_{\text{eff}} = +0.0437$, +2.28%, paired $t=2.460$, **$p = 0.0275$**, 11/15 video tăng/giữ nguyên), tốc độ tăng 0.92× $\to$ 0.97×.
2. **DSpark Phase 1 (`ShareGPT-68K` thuần text) trên Ma trận VDC-15 (60 pairs, A100)** ([Báo cáo 16](file:///home/hust/Phuc/VDFlash/markdown/Visualcut_retention_report/raw_reports/16_DSpark_Phase1_ShareGPT68K_Matrix_Evaluation.md)): Một drafter **chưa từng thấy dữ liệu ảnh/video** đạt $\tau_{\text{Full}} = 1.5037$ và $\tau_{\text{Cut}} = 1.4852$ (giữ **98.77%** hiệu năng); tại 400 ($p=0.993$), 3K ($p=0.458$), 13K ($p=0.611$) khác biệt hoàn toàn không có ý nghĩa, chứng minh thông tin thị giác vào Drafter chủ yếu qua $H[T]$.
3. **Text Suffix Pruning sau Visual Cut (23/10, 500 runs — Tier 3 lưu ý dữ liệu rounded)** ([Text Cut Zero-Visual](file:///home/hust/Phuc/VDFlash/markdown/23_10_26/REPORT_TEXT_CUT_ZERO_VISUAL_VDC.md)): Khi Visual = 0% và cắt dần Text từ trái sang phải (100% $\to$ 75% $\to$ 50% $\to$ 25% $\to$ 1 token), `MSD-7B` tụt mạnh 3.63 $\to$ 2.17 (-40.2%), còn `DFlash` chỉ giảm 2.7% (2.17 $\to$ 2.11) nhờ neo điều kiện vào vector hidden cuối $h_0$ của Target.

> **Chú giải thuật ngữ (§2.3):**
> - **Tỉa *Text Suffix Pruning* (cắt từ trái sang phải) & neo $h_0$:** Khác với *Suffix Visual Cut* (cắt đầu chuỗi hình), phép này **giữ lại hậu tố văn bản** gần điểm đang sinh nhất và cắt bỏ phần đầu câu trả lời trước đó cho tới khi chỉ còn duy nhất token neo hiện tại. Vector ẩn tại điểm neo này (**$h_0$**, lấy từ 5 tầng Target) đã nén đủ thông tin bối cảnh nên `DFlash` hầu như không suy giảm (-2.7%), trong khi `MSD-7B` mất lịch sử văn bản nên sụp mạnh -40.2%.

### 2.4. DFlash Depth-3 Prefix Retention trên `VideoChair` & `VidHalluc` (`13/10/2026`, `800` runs)

Đợt đo trung gian trước chiến dịch H200 trên `VideoChair` ($N=100$, TB 911.4 vis tok) và `VidHalluc` ($N=100$, TB 1,619.6 vis tok) ([`results/dflash_eval_20261013/`](file:///home/hust/Phuc/VDFlash/results/dflash_eval_20261013)) ghi nhận sự tách biệt rõ theo kiểu tác vụ (**Bảng 2.3** và **Hình 8c**):

**Bảng 2.3 — Phản hồi Prefix Retention của `DFlash Depth-3` trên Long Caption vs Short QA (13/10/2026)**

| Dataset (100 mẫu $\times$ 4 mức) | Điều kiện | Visual Tok TB | $\tau_{\text{eff}}$ | `Decode Speedup` | `E2E Speedup` | `Exact Parity` | Nhận xét theo tác vụ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **VideoChair** *(Long Caption)* | 100 / 50 / 25 / 0% | 911 / 456 / 228 / 0 | 2.415 $\to$ 2.412 $\to$ 2.378 $\to$ 2.266 | 1.779× $\to$ 1.756× $\to$ 1.752× $\to$ 1.686× | 1.491× $\to$ 1.478× $\to$ 1.475× $\to$ 1.441× | 46.0% (4 mức) | Ở ~1K vis tok, 100%–50% giữ đỉnh; cắt sạch 0% giảm -0.149 $\tau_{\text{eff}}$. |
| **VidHalluc** *(Short QA)* | 100 / 50 / 25 / 0% | 1,620 / 810 / 405 / 0 | 1.945 $\to$ 1.957 $\to$ 1.960 $\to$ 1.965 | 1.555× $\to$ 1.575× $\to$ 1.602× $\to$ 1.601× | 1.086× $\to$ 1.084× $\to$ 1.089× $\to$ 1.088× | 93.0% (4 mức) | Trên QA ngắn, 25% và 0% nhỉnh nhẹ cả $\tau_{\text{eff}}$ lẫn Decode Speedup. |

![Hình 8 — Chứng cứ cực hạn H_T và kết quả đa tác vụ 13/10](figures/fig08_ht_evidence_and_oct13.png)

> **Hình 8.** *Trực quan hóa §2.3 & Bảng 2.3: (a) Chứng cứ cực hạn về sự đủ của $H[T]$ — `DFlash Depth-1` @25K tăng nhẹ khi `Cut-0%` (1.918 $\to$ 1.962, $p=0.028^*$), còn `DSpark Phase 1` (thuần text) giữ 98.77% qua 4 budgets; (b) Tỉa Text Suffix sau cắt Visual (23/10): `DFlash-3B` giữ ổn định 2.17 $\to$ 2.11 ngay ở 1 token cuối trong khi `MSD-7B` tụt 3.63 $\to$ 2.17; (c) Sweep 13/10 ($N=100$/bộ): Long Caption (`VideoChair`) sụt -0.149 $\tau_{\text{eff}}$ ở 0% còn Short QA (`VidHalluc`) bất biến.* ([PDF Vector](figures/fig08_ht_evidence_and_oct13.pdf))

---

## CHƯƠNG 3 — Nhóm 3: Giải Mã Cơ Chế Nội Tại — Replay, First-Rejection Hazard, Grounding & Text-State Intervention

> **Tóm tắt chương (Đầu 11/2026 – 12/11/2026):**  
> • **Câu hỏi cốt lõi:** Khi cắt visual, phân phối dự đoán của Drafter đổi ở đâu, điểm gãy thực sự nằm ở slot nào, và thông tin thị giác truyền qua $H[T]$ hay $H[V]$?  
> • **Quy mô:** 200 cặp fixed-trajectory replay (264,773 vị trí, 17,089 blocks) + Token-ID $\times$ Slot Matched Control (24 videos, 20 strata) + Target L18 Grounding (1,200 tokens) + Can thiệp nhân quả $G/A/N$ đã audit matched-path (12 videos, 1,053 blocks/nhánh).  
> • **Kết luận chính:** (1) $>75\%$ block gãy ở **Slot 1–2**, nhưng **Slot-1 Recall@5 = 90.1%**; (2) Attention L18 rất phân tán (Top 10% = 18.66% mass) và `Cut` thắng `Full` **+17.7%** trên thực từ thị giác; (3) Triệt tiêu video trong $H[T]$ làm sụt **~32%** prefix dù giữ nguyên 100% $H_G[V]$.

### 3.1. Distribution Replay (`200` pairs) & First-Rejection Hazard (`17,089` blocks)

Trên đúng cùng Target greedy trajectory, anchors và mask layout (`DFlash 3-layer balanced`, 50 video $\times$ 4 budgets, **264,773 vị trí**, [02_distribution_replay](file:///home/hust/Phuc/VDFlash/markdown/6_11_26/02_distribution_replay.md), [03_prefix_first_rejection](file:///home/hust/Phuc/VDFlash/markdown/6_11_26/03_prefix_first_rejection.md), [Báo cáo 14](file:///home/hust/Phuc/VDFlash/markdown/Visualcut_retention_report/raw_reports/14_Visual_Recall_Analysis.md)), kết quả ở **Bảng 3.1** phơi bày nghịch lý quan trọng:

**Bảng 3.1 — Kết quả 200-Pair Fixed-Trajectory Replay qua 4 Visual Budgets (`DFlash balanced`)**

| Budget | Full-Vocab JSD (bits) | Top-1 Đổi (%) | Hit@1 (`Full-100%` vs `Cut-0%`) | $\Delta$ Hit@1 (pp) | $L_{\text{draft}}$ (`Full-100%` vs `Cut-0%`) | $\Delta L_{\text{draft}}$ [95% CI] |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **400** | 0.0526 [0.045, 0.062] | 24.0% | 21.97 vs 21.23 | -0.74 [-1.05, -0.45] | 1.574 vs 1.506 | **-0.068** [-0.095, -0.039] |
| **3K** | 0.0766 [0.071, 0.082] | 33.7% | 19.73 vs 19.24 | -0.49 [-0.71, -0.27] | 1.376 vs 1.315 | **-0.061** [-0.085, -0.037] |
| **13K** | 0.1187 [0.112, 0.125] | 43.0% | 18.81 vs 18.87 | +0.06 [-0.30, +0.44] | 1.273 vs 1.260 | -0.012 [-0.058, +0.048] |
| **25K** | **0.1522** [0.145, 0.159] | **49.6%** | 18.31 vs 19.02 | **+0.71** [+0.36, +1.06] | 1.218 vs 1.263 | **+0.045** [+0.011, +0.081] |

* **Nghịch lý 25K (`JSD` vs Acceptance):** Dù phân kỳ `JSD(Full || Cut)` tăng đơn điệu lên 0.1522 bits (49.6% Top-1 đổi), ở 25K `Cut` vẫn **vượt `Full` có ý nghĩa (+0.045 prefix)** cả ở Hit@1 lẫn Recall@K (R@1: 19.25% vs 18.58%; R@2: 28.47% vs 27.63%; R@5: 42.48% vs 42.03%) — xem **Hình 9a**.
* **Nút thắt Slot 1–2 & Draft Recall@K:** Trong **17,998 vòng Full không kết thúc**, có **0 vòng** ăn trọn 15/15 token; $>75\%$ block gãy ngay tại **Slot 1–2**. Tuy nhiên ở **Slot 1**, target token nằm trong **Top-1 là 66.2%, Top-2 là 79.8%, và Top-5 tới 90.1%** (`Cut` giữ sát: R@1 65.0%, R@2 78.7%, R@5 89.2% — xem **Hình 10a**). Đây là cơ sở trực tiếp chứng minh vì sao **Tree Verification** mở khóa mạnh $\tau_{\text{eff}}$.

> **Chú giải thuật ngữ cơ chế Replay (§3.1):**
> - **`Fixed-Trajectory Replay`:** Kỹ thuật phát lại (*replay*) Drafter trên **cùng một chuỗi sinh đúng chuẩn của Target (AR Baseline)**, khóa giống hệt vị trí neo block và attention mask qua mọi điều kiện (`Full` vs `Cut`) — giúp đo sai khác phân phối dự đoán thuần túy mà không bị nhiễu do hai nhánh rẽ sang câu chữ khác nhau.
> - **`Full-Vocab JSD` vs `Top-1 Đổi` vs `Hit@1` vs `Recall@K`:** **`JSD`** (*Jensen–Shannon Divergence*) đo độ lệch phân phối trên toàn bộ bảng từ vựng (`151,936` logits) giữa hai điều kiện; **`Top-1 Đổi`** là tỷ lệ vị trí đổi từ ứng viên hạng 1; **`Hit@1`** là xác suất ứng viên hạng 1 khớp Target trên toàn bảng vị trí; còn **`Recall@K`** là xác suất đáp án đúng của Target nằm trong **Top-$K$ lựa chọn** cao điểm nhất tại riêng vị trí đang xét.
> - **`First-Rejection Hazard`:** Xác suất có điều kiện chuỗi bị Target bác bỏ *ngay tại vị trí thứ $k$ đầu tiên* (với điều kiện các vị trí $1 \dots k-1$ trước đó đã khớp) — chứng minh $>75\%$ block gãy ngay ở Slot 1–2.

### 3.2. Token-Level Grounding Audit: Matched Control & Target Attention Layer 18

1. **Bác bỏ ngộ nhận Lexical Proxy bằng `Token-ID × Slot Matched Control`** (24 videos, 2,127 blocks, [04_token_matched_control](file:///home/hust/Phuc/VDFlash/markdown/6_11_26/04_token_matched_control.md)): Phân tích *lexical risk-set* chưa kiểm soát ở 3K cho tương tác `Cut−Full` là +3.56 pp [+0.92, +6.08] (+3.11 đến +5.52 pp qua 400–25K). Nhưng khi khống chế chặt theo **`Token ID × Slot`** (20 strata common support, 188 positions), điểm ước lượng đảo sang **-9.46 pp [-18.73, +0.70]** chứa 0 (**Hình 9b**), khẳng định **vị trí slot mới là yếu tố chi phối** chứ không phải lớp từ vựng.

![Hình 9 — 200-Pair Replay JSD và đối chứng Token-ID x Slot Matched Control](figures/fig09_replay_and_matched_control.png)

> **Hình 9.** *Trực quan hóa Bảng 3.1 & §3.2: (a) 200-pair replay qua 4 budgets: `JSD(Full || Cut-0%)` tăng đơn điệu (0.0526 $\to$ 0.1522), nhưng $\Delta$ Prefix đảo dấu từ âm nhẹ ở 400–3K (-0.068 / -0.061) sang dương có ý nghĩa ở 25K (+0.045$^*$); (b) `Lexical Risk-Set` chưa kiểm soát cho +3.11 $\to$ +5.52 pp, nhưng khi khống chế `Token-ID × Slot` ($N=24$, 20 strata) tương tác đảo về -9.46 [-18.73, +0.70] pp.* ([PDF Vector](figures/fig09_replay_and_matched_control.pdf))

> **Chú giải phương pháp Grounding Audit (§3.2):**
> - **`Lexical Risk-Set` vs `Token-ID × Slot Matched Control` (`common support strata`):** `Lexical Risk-Set` chỉ gom nhóm các từ có trong mô tả tham chiếu nên vô tình gộp chung những từ hay đứng ở vị trí khó (`Slot 1`). Phép đối chứng **`Token-ID × Slot`** chỉ ghép cặp so sánh trong các tầng có đủ cả hai nhãn ở **đúng cùng 1 Token ID và đúng cùng 1 vị trí Slot** (*common support strata*, $\ge 3$ vị trí & $\ge 2$ video/nhãn), qua đó tách bỏ hoàn toàn yếu tố gây nhiễu từ vị trí slot.
> - **`Retrieval Core Layer 18` ($m^*=18$), `Heavy Visual (>p75)` & `Pre-nominal Visual Anchoring`:** Trong Target `Qwen2.5-VL-3B`, **Layer 18** là tầng trung–sâu tập trung truy xuất tín hiệu thị giác mạnh nhất; các token nhận tổng trọng số chú ý visual vượt tứ phân vị trên (`> p75`) được định nghĩa toán học là **`Heavy Visual`**. Hiện tượng **`Pre-nominal Visual Anchoring`** lý giải vì sao 47% các điểm này lại là hư từ (`'a'`, `'In'`, `'with'`): MLLM hấp thụ ngữ cảnh thị giác ngay tại hư từ đệm **liền trước** khi phát ra danh từ/hành động chính.

2. **Định lượng Khách quan qua Target Attention Layer 18 & Semantic Audit** (1,200 tokens, [Báo cáo 17](file:///home/hust/Phuc/VDFlash/markdown/Visualcut_retention_report/raw_reports/17_Comprehensive_Token_Level_Visual_Grounding_Analysis.md)):
   * **Pareto phân tán (không có 1–5% Hotspot):** Tại Layer 18 ($m^*=18$; phân vị $p_{50}=1.1124$, $p_{75}=1.5054$, $p_{90}=1.9700$), Top 1% visual tokens chỉ gom **2.48%** mass, Top 10% chỉ gom **18.66%** mass, Top 50% gom 66.52%.
   * **Pass Rate trên Heavy Visual & Content Words (Hình 10b):** Trên Top 25% Heavy Visual ($>p_{75}$, $N=300$), `Cut` đạt **67.00% vs `Full` 60.67%** (+6.33%, CI [+1.33%, +11.00%]). Bóc tách nhóm **Content Words** (53% — toàn bộ là thực từ thị giác như `'dirt bike'`, `'butterfly stroke'`, `'hammer'`, `'swimmer'`), `Cut` thắng vượt trội **58.3% vs `Full` 40.6% (+17.7%)**. 47% còn lại là hư từ (`'a'`, `'In'`, `'with'`) do cơ chế **Pre-nominal Visual Anchoring**.

### 3.3. Can thiệp Nhân quả Text-State ($G / A / N \times \text{Full / Cut}$) + Matched-Path Audit (`09/11/2026`)

Thiết kế 6 nhánh đối chứng trên cohort 12 video 3K (1,053 eligible blocks/nhánh, [05_textstate_intervention](file:///home/hust/Phuc/VDFlash/markdown/6_11_26/05_textstate_intervention.md)):

- **`G` (Gold Target):** Target xem video thật $\to$ cấp $H_G[T]$ và $H_G[V]$.
- **`A` (Ablated Target):** Teacher-forced forward phụ với **zero video embeddings** sau merger $\to$ cấp $H_A[T]$, nhưng nhánh `Full` vẫn được ghép đầy đủ $H_G[V]$ chuẩn.
- **`N` (Noise Control):** $H_G[T]$ cộng nhiễu Gaussian khớp chuẩn L2 của $H_A - H_G$.

**Bảng 3.2 — Kết quả Can thiệp Nhân quả $G/A/N$ sau Matched-Path Audit ngày 09/11/2026**

| Nguồn Text States | $L_{\text{draft}}$ (`Full-100%`, có $H_G[V]$) | $L_{\text{draft}}$ (`Cut-0%`, bỏ $H_G[V]$) | $B_S = \text{Full} - \text{Cut}$ | Kết quả Audit & Contrasts nhân quả |
| :--- | :---: | :---: | :---: | :--- |
| **`G`** *(Target bình thường)* | **1.390** | **1.317** | +0.073 | **Audit chuẩn hóa 4/4 mẫu:** sai số `pre-visual = 0.000000`, `no-op = 0.000000`, `suffix leak = 0.000000`. |
| **`A`** *(Target mất video)* | **0.939** (-32.4%) | **0.899** (-31.7%) | +0.040 | **Primary Interaction:** $I = B_A - B_G = -0.0331$ [-0.0799, +0.0215] (giữ 100% $H_G[V]$ không cứu được khi $H[T]$ mất video). |
| **`N`** *(L2 Noise Control)* | 1.310 | 1.181 | +0.129 | **Noise Contrast:** $J = B_A - B_N = -0.0889$ [-0.1435, -0.0313] (mất video khác nhiễu L2 thông thường). |

*(Lưu ý kiểm chứng phụ `H-C` free-running rollout 14/10 [[Báo cáo H-C](file:///home/hust/Phuc/VDFlash/markdown/Baocao_15_10_26/hypothesis_text_consistency_visual_context/report.md)]: Trên 10 prefix cố định, Cut làm đổi 39.7% proposal, nhưng automated coherence judge chạm sàn 1/5 ở 100% mẫu nên giữ trạng thái inconclusive.)*

Tổng hợp toàn bộ 3 bằng chứng cơ chế cốt lõi của Chương 3 (Recall@K Slot 1–5 từ §3.1, Target L18 Grounding từ §3.2 và Can thiệp $G/A/N$ từ §3.3) được trình bày trực quan tại **Hình 10**:

![Hình 10 — Tổng hợp giải mã cơ chế nội tại: Recall@K, L18 Grounding và Can thiệp G/A/N](figures/fig10_mechanism_decomposition.png)

> **Hình 10.** *Tổng hợp giải mã cơ chế nội tại Chương 3: (a) Draft Proposal `Recall@K` theo Slot (`Slot 1 R@5 = 90.1%`, mở đường cho Tree Verification); (b) Target L18 Attention (1,200 tokens): `Cut` vượt `Full` cả ở Heavy Visual (+7.2%) lẫn Content Words (+17.7%); (c) Can thiệp nhân quả Text-State $G/A/N$ khẳng định $H[T]$ là kênh truyền tải thị giác chủ đạo (-32% nếu triệt tiêu video ở Target).* ([PDF Vector](figures/fig10_mechanism_decomposition.pdf))

> **Chú giải thiết kế can thiệp G/A/N & Audit (§3.3):**
> - **Các biến số đối chứng $G/A/N$, `I` & `J`:** Nhánh **`G` (Gold)** cho Target xem video bình thường; nhánh **`A` (Ablated)** thay vector video sau vision merger bằng 0 để tạo trạng thái chữ bị mù video $H_A[T]$ nhưng vẫn giữ nguyên 100% đặc trưng visual $H_G[V]$ trong nhánh `Full` của Drafter; nhánh **`N` (Noise)** cộng nhiễu Gaussian cùng biên độ L2 của `H_A - H_G` vào $H_G[T]$. Từ chênh lệch $B_S = \text{Full} - \text{Cut}$ trên từng nguồn $S$, **`Primary Interaction I = B_A - B_G`** đo xem giữ $H_G[V]$ có bù đắp được không khi $H[T]$ mất video, còn **`Noise Contrast J = B_A - B_N`** chứng minh hiệu ứng mất thông tin video khác biệt rõ so với nhiễu ngẫu nhiên cùng năng lượng L2.
> - **`Matched-Path Audit` (`pre-visual` / `no-op` / `suffix leak`) & `H-C judge floor 1/5`:** Quy trình kiểm tra chéo để chắc chắn nhánh can thiệp khớp 100% đường đi tensor trước vị trí chèn video (`pre-visual = 0.0`) và không gây rò rỉ hậu tố (`suffix leak = 0.0`). Trong kiểm chứng phụ **`H-C`**, do bộ chấm tự động cho **1/5 ở 100% mẫu** (*hiệu ứng chạm sàn / judge floor*), thí nghiệm không đủ độ nhạy phân biệt nên bị giữ ở trạng thái chờ/Tier 2.

---

## CHƯƠNG 4 — Nhóm 4: Chọn Ngữ Cảnh Động (Verify-Attention M0–M5, Block Router) & Giải Phẫu Nút Thắt SDPA

> **Tóm tắt chương (19/10/2026 – 21/11/2026):**  
> • **Câu hỏi cốt lõi:** Có nên dùng cơ chế chọn KV động theo attention (`M0–M5`) hoặc bộ định tuyến theo block (MLP Router) không, và vì sao tốc độ E2E ở 25K bị rơi xuống dưới 1.0× dưới `SDPA`?  
> • **Quy mô:** 360 runs `M0–M5` trên Video-DFlash + 8,942 blocks MLP Router (3K & 25K) + giải phẫu độ trễ `DSpark` A100 (360 cases) & `DFlash` RTX 3090 (25K).  
> • **Kết luận chính:** Cả `M0–M5` lẫn MLP Router đều **không vượt được retention tĩnh**; nút thắt thực sự ở 25K không phải Draft Forward (chỉ 0.14s) mà là **Target Verifier dưới `SDPA`** (96–101 ms/vòng, chiếm 5.42–5.48s).

### 4.1. Target Verify-Attention Context Selection (`M0–M5`) trên Video-DFlash

*Nền lý thuyết (trích dẫn ngắn từ [PHASE_A_MASTER.md](file:///home/hust/Phuc/VDFlash/markdown/PHASE_A_MASTER.md)):* Khung lý thuyết đề xuất tận dụng ma trận Q/K từ bước Target Verify tại Retrieval Core Layer 18 để chọn Top-$B$ KV context cho vòng draft kế tiếp, so sánh 5 bộ chọn: `M0` (FastKV single-Q), `M1` (DFlash-MQ max-pool qua accepted prefix), `M2` (SnapKV 1D-AvgPool $k=7$), `M3` (RocketKV 1D-MaxPool $k=7$), và `M5` (Deep Sink Layer 35).

Khi thực nghiệm trực tiếp trên **Video-DFlash (`VDC`, `Qwen2.5-VL-3B` Depth 3, [Context Selection Video-DFlash](file:///home/hust/Phuc/VDFlash/markdown/19_10_26/bao_cao_context_selection_visual_dflash.md))** (**Bảng 4.1**, **Hình 11a**):

**Bảng 4.1 — Kết quả thực nghiệm Verify-Attention Selection (`M0–M5`) trên Video-DFlash**

| Lượt thử nghiệm | Cấu hình & Budget | $\Delta\tau_{\text{eff}}$ vs Dense [95% CI] | E2E Speedup ghép cặp [95% CI] | Kết luận thực nghiệm |
| :--- | :--- | :--- | :--- | :--- |
| **Screen 1 ($N=50$)** | 8 frames (~270 tok), $B=128$ (42.8% kept) | M0: +0.027 [-0.015, +0.072]<br>M1: +0.012 [-0.031, +0.058]<br>M2/M3/M5: -0.018 đến -0.025 | M0: 1.002× [0.986, 1.018]<br>M1: 0.994× [0.978, 1.011]<br>M2/M3/M5: 0.982×–0.986× | Scoring + top-k tốn **7.62–8.33 ms/decode**; không nhánh nào vượt dense rõ rệt. |
| **Sweep 2 ($N=20$)** | 88 frames (~2.5K tok), $B=512$ (20.1% KV) | M2: **-0.046** [-0.086, -0.006]<br>M0/M1/M3: -0.051 đến -0.068 | M2: 1.0115× [1.0036, 1.0199]<br>M5: 1.0143× [0.9998, 1.0288] | Đánh đổi: M2 nhanh hơn rất nhẹ ở $B=512$ nhưng giảm $\tau_{\text{eff}}$ có ý nghĩa. |
| **Sweep 2 ($N=20$)** | ~2.5K, $B=1024$ (40.2%) & $B=2048$ (80.4%) | Từ -0.024 đến +0.016 (mọi CI chứa 0) | 0.9867× đến 1.0063× (CI chứa/dưới 1) | Không nhánh nào thắng đồng thời $\tau_{\text{eff}}$ và E2E speedup. |
| **High-Context Preflight** | 13K calibration (96 frames, 12,096 vis tok) | — | — | **OOM tại Target Vision SDPA** trước khi decode (thiếu 4.36 GiB); 25K chưa chạy. |

### 4.2. Adaptive Block-Level Retention Router (`0 / 10 / 25 / 50 / 100%`)

Kiểm chứng giả thuyết liệu một MLP router nhẹ trước mỗi block ($r^* = \arg\max_r [L_r - \lambda \Delta C_r]$) có vượt được retention tĩnh không ([Adaptive Visual Retention](file:///home/hust/Phuc/VDFlash/markdown/DFlash_Visual10_SelfDistillation_20261103/adaptive_visual_retention.md), [router_200epochs.report.json](file:///home/hust/Phuc/VDFlash/results/adaptive_retention_collection_20261120/router_200epochs.report.json)):

* **Dư địa Oracle lý thuyết (offline 200 pairs, 17,089 blocks, `0% vs 100%`):** Khi biết trước kết quả cả hai nhánh, Oracle nhỉnh hơn static tốt nhất +0.081 (400), +0.119 (3K), +0.183 (13K), +0.193 (25K).
* **Thực nghiệm MLP Router (50 videos chia 30/10/10, 8,942 blocks @3K & 25K, $\lambda=0.02006$):** Trên tập test cân bằng theo video (**Hình 11b**), **Static Validation-Selected đạt Utility 1.276 > Adaptive MLP Router 1.246** (tại 3K: 1.312 vs 1.250; tại 25K: 1.234 vs 1.235) — chỉ ngang ngẫu nhiên cùng tỷ lệ chọn (1.245) vì router gần như chỉ đoán 0%.

### 4.3. Giải phẫu Nút thắt Hệ thống dưới `SDPA` (`DSpark` A100 & `DFlash` RTX 3090)

Tại sao dù duy trì $\tau_{\text{eff}} \approx 1.83\text{–}2.32$ ở **25K tokens**, cả `DSpark` lẫn `DFlash` dưới `SDPA` đều **chậm hơn Autoregressive (0.736×–0.902× E2E)**? Câu trả lời nằm ở **Bảng 4.2** và **Hình 11c**:

**Bảng 4.2 — Giải phẫu hiệu năng suy luận 25K dưới backend `SDPA`**

| Hệ thống / GPU | Budget | Điều kiện | $\tau_{\text{eff}}$ | `Decode Speedup` | `E2E Speedup` | Nguyên nhân nút thắt thực tế |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **`DSpark balanced`**<br>(A100, $N=15$) | 3K<br>25K | `Ret-25%`<br>`Full-100%` / `Cut-0%` / `Ret-25%` | 2.066<br>1.88 / 1.83 / 1.90 | **1.48×**<br>**0.79 / 0.82 / 0.85×** | **1.42×**<br>**0.86 / 0.88 / 0.90×** | Chi phí nạp & verify trên KV cache 25K triệt tiêu lợi ích $\tau_{\text{eff}} \approx 1.9$. |
| **`DFlash F0 / Base_16`**<br>(RTX 3090, $N=25$) | 25K<br>*(SDPA)* | `F0` (100%)<br>`Base_16` (10%) | 2.201<br>2.317 | ~0.38–0.40×<br>*(Ver 5.48 / 5.42s)* | **0.736×** (13.26s)<br>**0.747×** (13.27s) | **Target Verifier ($Q=16$) dưới `SDPA`** phải materialize 4D causal mask + `repeat_kv` 8× (2 $\to$ 16 heads) trên 25K KV $\Rightarrow$ **95.9–100.7 ms/vòng** (gấp **5.3×** bước AR 18.2 ms), trong khi Draft Forward chỉ mất **0.14s**. |

![Hình 11 — Các kết quả âm tính và giải phẫu nút thắt SDPA](figures/fig11_negative_results_and_bottleneck.png)

> **Hình 11.** *Trực quan hóa trọn vẹn Chương 4: (a) Verify-Attention `M0–M5` quanh ngưỡng 1.0× kèm chi phí scoring; (b) Block-level MLP Router thua Retention tĩnh (1.246 vs 1.276); (c) Giải phẫu độ trễ 25K cho thấy `SDPA Verify` (5.42–5.48s) kéo E2E xuống ~0.75× trước khi được `vdflash_fa` giải phóng lên ~1.08×.* ([PDF Vector](figures/fig11_negative_results_and_bottleneck.pdf))

> **Chú giải các cơ chế động & nút thắt SDPA (§4.1 – §4.3):**
> - **5 biến thể chọn KV động `M0–M5` (lấy `Top-B` visual keys từ Layer 18 Target Verify):** **`M0` (*FastKV*)** chỉ dùng vector truy vấn Q cuối cùng của block; **`M1` (*DFlash-MQ*)** lấy giá trị cực đại điểm chú ý qua toàn bộ các token vừa được chấp nhận; **`M2` (*SnapKV*)** làm mượt điểm chú ý qua các vị trí lân cận bằng cửa sổ `1D-AvgPool (k=7)`; **`M3` (*RocketKV*)** dùng `1D-MaxPool (k=7)`; còn **`M5` (*Deep Sink*)** chuyển sang đo chú ý tại tầng cuối cùng `Layer 35` thay vì Layer 18.
> - **`Adaptive Block-Level Router` & `Oracle`:** Mô hình nhẹ chọn ngưỡng retention $r^*$ riêng cho *từng block* để cực đại hóa hàm lợi ích **`Utility = L_r - λ·ΔC_r`** (cân bằng giữa độ dài chấp nhận $L_r$ và chi phí độ trễ/KV $\Delta C_r$, hệ số phạt $\lambda = 0.02006$). **`Oracle`** là cận trên giả định biết trước kết quả mọi nhánh của từng block trước khi quyết định.
> - **Vì sao `SDPA Verify` bị nghẽn gấp 5.3× (`4D causal mask` + `GQA repeat_kv 8×`):** `Qwen2.5-VL-3B` dùng kiến trúc *Grouped-Query Attention* (`16` Query heads nhưng chỉ có **`2` KV heads**). Khi verify một block nhiều token ($Q > 1$) trên PyTorch `SDPA` chuẩn, backend phải sao chép **gấp 8 lần bộ nhớ KV (`2 -> 16` heads)** cho toàn bộ 25K cache và dựng ma trận mặt nạ 4D khổng lồ — làm một lượt verify đắt tới `96–101 ms` (gần gấp đôi ngưỡng FlashAttention sau này).

---

## CHƯƠNG 5 — Nhóm 5: Tiền-Method — Từ DDTree Sweep đến Visual-10% Self-Distillation & Đột Phá `vdflash_fa`

> **Tóm tắt chương (19/10/2026 $\to$ 03/11/2026 $\to$ 22/11/2026 — theo trình tự nhân quả):**  
> • **Câu hỏi cốt lõi:** Làm thế nào kết hợp **nén visual tĩnh 10%**, **khôi phục chất lượng phân phối (Self-Distillation)**, **cấu trúc cây (Tree Verification)** và **FlashAttention Split-KV (`vdflash_fa`)** thành một hệ thống tăng tốc thực sự ở cả 3K lẫn 25K?  
> • **Quy mô:** 1,999/2,000 runs `DDTree` Sweep (19/10) $\to$ 900 runs + 100 replay pairs `S-Distill` (03/11) $\to$ đối chứng Nhóm A & B trên `vdflash_fa` (22/11).  
> • **Kết luận chính:** `TF3_ddtree_n12` (`V10% Self-Distill + DDTree-N12 + vdflash_fa`) thắng **25/25 video** so với `F0_Normal`, giảm **9.4× Draft KV** và cắt **3.1–3.5× thời gian Verify**, đạt Decode **1.99× @3K** và **1.48× @25K** (E2E **1.538× @3K**, **1.077× @25K**).

### 5.1. Tiền đề Tree Verification: DDTree Video Visual-Cut Sweep (`19/10/2026`, Eager, `1,999/2,000` runs)

Đợt sweep độc lập ngày 19/10 ([Báo cáo DDTree 19/10](file:///home/hust/Phuc/VDFlash/markdown/19_10_26/report.md), [`results/ddtree_eval_20261019/`](file:///home/hust/Phuc/VDFlash/results/ddtree_eval_20261019)) đối chiếu `AR Target` vs `DFlash` (15 proposals) vs `DDTree-16` (node budget 16, legacy prefix retention 100/50/25/0%, **eager attention**, 16 frames @ 1 fps, `max_new_tokens=256`, thiếu 1/2,000 điều kiện ở `video9691` `ddtree 0%`) (**Bảng 5.1** và **Hình 12**):

**Bảng 5.1 — Đối chiếu `DDTree-16` vs `DFlash` qua 4 mức Prefix Retention (19/10/2026, Eager)**

| Dataset ($N$) | Method | Điều kiện | `Exact Parity` | $\tau_{\text{eff}}$ | `Decode Speedup` | `E2E Speedup` | `Max Depth` / Prop Acc | `Task Metric` (vs AR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **VDC ($N=50$)** | `DFlash` | 100 $\to$ 0% | 16 / 4 / 6 / 4% | 2.365 $\to$ 2.294 | 1.882× $\to$ 1.764× | 1.488× $\to$ 1.445× | — / 8.8%–9.3% | ROUGE-L: 0.197–0.199 (AR 0.193) |
| | **`DDTree-16`** | 100 / 50 / 25 / 0% | 8 / 4 / 8 / 4% | 3.020 / 3.024 / **3.083** / 2.954 | 2.198 / 2.186 / **2.261×** / 2.172 | 1.642 / 1.652 / **1.657×** / 1.639 | 7.6–8.2 / 12.4–13.2% | ROUGE-L: 0.197–0.201 ($\Delta$ CI quanh 0) |
| **VidHalluc ($N=100$)** | `DFlash` | 100 $\to$ 0% | 91%–92% | 2.023 $\to$ 2.016 | 1.564× $\to$ 1.627× | 1.053× $\to$ 1.055× | — / 7.8%–8.4% | Acc: 77.0% cả 4 mức (AR 78.0%) |
| | **`DDTree-16`** | 100 / 50 / 25 / 0% | 90%–93% | 2.445 / **2.505** / 2.484 / 2.439 | 1.729× $\to$ 1.817× | **1.074×–1.076×** | 6.5–6.7 / 11.0–11.3% | **Acc: 78.0%** cả 4 mức (**bằng AR 78.0%**) |
| **VideoChair ($N=100$)** | `DFlash` | 100 $\to$ 0% | 27%–30% | 2.926 $\to$ 2.801 | 2.291× $\to$ 2.198× | 1.865× $\to$ 1.823× | — / 12.3%–13.2% | `chair_i_ref`: 0.730–0.737 (AR 0.734) |
| | **`DDTree-16`** | 100 / 50 / 25 / 0% | 30 / 27 / 25 / 19% | **3.716** / 3.689 / 3.625 / 3.547 | 2.570 / 2.573 / **2.635×** / 2.477 | 2.016 / 2.014 / **2.044×** / 1.968 | 8.8–9.0 / 16.3–17.4% | `chair_i_ref`: 0.726–0.742 (AR 0.734) |

Đợt sweep này xác lập **2 tiền đề trực tiếp**: (1) cấu trúc cây `DDTree` nâng mạnh tỷ lệ chấp nhận proposal (8–13% $\to$ 11–17%) và bảo toàn nguyên vẹn chất lượng tác vụ; (2) tuy nhiên với tỉa `prefix` thô xuống 0%, $\tau_{\text{eff}}$ vẫn sụt nhẹ trên caption dài (3.716 $\to$ 3.547 ở VideoChair; 3.020 $\to$ 2.954 ở VDC) — tạo động lực trực tiếp cho **Visual-10% Self-Distillation** ở §5.2.

![Hình 12 — Sweep DDTree-16 vs DFlash ngày 19/10 qua VDC, VidHalluc và VideoChair](figures/fig12_ddtree_oct19.png)

> **Hình 12.** *Trực quan hóa Bảng 5.1 (Tiền đề 19/10, eager 16 frames): `DDTree-16` nâng vượt bậc cả $\tau_{\text{eff}}$ lẫn E2E Speedup so với `DFlash` trên cả 3 benchmarks, nhưng cắt `prefix` thô về 0% vẫn gây sụt nhẹ trên caption dài — thúc đẩy thiết kế `temporal_spatial` Visual-10% Self-Distillation.* ([PDF Vector](figures/fig12_ddtree_oct19.pdf))

> **Chú giải cơ chế tiền đề (§5.1):**
> - **`DFlash` tuyến tính vs `DDTree-16` (*Dynamic Depth Tree*) & `Max Depth` / `Prop Acc`:** Thay vì gửi cả dãy thẳng `Linear-16` (`1 anchor + 15 draft tokens`, chỉ cần sai ở Slot 1 là hủy toàn bộ Slot 2–15), **`DDTree-16`** dùng phân phối xác suất nhân tử từ 1 lượt DFlash kết hợp tìm kiếm tốt nhất (*best-first*) giới hạn **16 nút** để rẽ nhánh đa ứng viên tại các slot đầu có rủi ro cao; **`Max Depth`** là độ sâu tối đa đạt được trên cây và **`Prop Acc`** là tỷ lệ ứng viên đề xuất được Target chấp nhận.
> - **`Eager Attention`, tỉa `prefix` vs `temporal_spatial`, & `chair_i_ref`:** Đợt ngày 19/10 chạy ở chế độ chú ý PyTorch cơ bản **`Eager Attention`** trên 16 frames và dùng chiến lược tỉa **`prefix`** thô (chỉ giữ $K\%$ token đầu chuỗi video nên dễ mất chi tiết các cảnh sau). **`chair_i_ref`** là chỉ số tỷ lệ ảo giác vật thể tính dựa trên bộ từ vựng của caption tham chiếu cục bộ trong `VideoChair`.

---

### 5.2. Visual-10% Self-Distillation (`S-Distill`, `03/11/2026`, `900` runs + `100` replay pairs)

Từ các insight Chương 2–3 và §5.1, mô hình [`S-Distill`](file:///home/hust/Phuc/VDFlash/markdown/DFlash_Visual10_SelfDistillation_20261103/bao_cao_danh_gia_visual10_selfdistillation.md) (`visual10-1593-b200-batch4-accumfix-latest`) khởi tạo từ `F0` (3-layer `[1,9,17,25,33]`), chỉ giữ **10% visual tokens** theo `temporal_spatial` (chi phí chọn chỉ **0.64–2.73 ms**) và fine-tune nhẹ **148 optimizer steps** (1,593 mẫu trên 4$\times$B200) bằng hàm mục tiêu hai nguồn **`dual = Target CE + 0.5 × KL(Full-DFlash)`** (**Bảng 5.2a–b** và **Hình 13**):

**Bảng 5.2a — Hiệu năng Visual-10% Self-Distillation trên VDC50 ($N=50$, 4 Budgets, cùng Target AR)**

| Budget | `F0` (`Full-100%`) | `S0` (`Ret-10%` 0-train) | `C0` (`Cut-0%`) | **`S-Distill` (`Ret-10%` trained)** | $\Delta\tau_{\text{eff}}$ (`S-Distill − S0`) | $\Delta\tau_{\text{eff}}$ (`S-Distill − F0`) | `Draft KV` (`F0` $\to$ `S-Distill`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **400** *(A4000)* | 2.534 | 2.483 (-0.051$^*$) | 2.439 (-0.095$^*$) | **2.526** | **+0.043** [+0.001, +0.083] | -0.008 [-0.048, +0.033] *(non-inf)* | 1.68 $\to$ 0.63 MB (2.7×$\downarrow$) |
| **3K** *(A4000)* | 2.364 | 2.335 (-0.029$^*$) | 2.283 (-0.081$^*$) | **2.402** | **+0.068** [+0.040, +0.095] | **+0.038** [+0.011, +0.067] | 9.57 $\to$ 1.44 MB (6.6×$\downarrow$) |
| **13K** *(3090)* | 2.245 | 2.275 (+0.030$^*$) | 2.172 (-0.073$^*$) | **2.290** | +0.015 [-0.007, +0.037] | **+0.044** [+0.016, +0.072] | 39.69 $\to$ 4.45 MB (8.9×$\downarrow$) |
| **25K** *(3090)* | 2.236 | 2.290 (+0.055$^*$) | 2.213 (-0.022) | **2.325** | **+0.035** [+0.006, +0.063] | **+0.090** [+0.051, +0.128] | 72.83 $\to$ 7.77 MB (**9.4×$\downarrow$**) |

**Bảng 5.2b — Tổng quát hóa Held-Out & Bảo toàn Chất lượng (RTX A4000)**

| Benchmark | $\tau_{\text{eff}}$ (`F0 / S0 / C0 / S-Distill`) | E2E Speedup (`S-Distill`) | Draft KV (`F0` $\to$ `S-Distill`) | Chất lượng (AR vs 4 nhánh) |
| :--- | :---: | :---: | :---: | :--- |
| **VideoChair ($N=100$, 128 tok)** | 2.498 / 2.478 / 2.391 / **2.539** | **1.352×** (Decode 1.566×) | 5.19 $\to$ 0.98 MB (5.3×$\downarrow$) | ROUGE-L 0.1447 vs 0.1424; Obj-Recall 0.1602 vs 0.1617 |
| **VidHalluc ($N=100$, 128 tok)** | 2.229 / 2.244 / 2.191 / **2.284** | 1.038× (Decode 1.187×) | 4.73 $\to$ 0.69 MB (6.9×$\downarrow$) | Accuracy: **81.0%** (AR = 81.0%, y hệt 4 nhánh) |
| **MVBench ($N=500$, 64 tok)** | 1.583 / 1.686 / 1.706 / 1.677 | 0.993× (+0.094 $\tau_{\text{eff}}$ vs `F0`) | 5.02 $\to$ 0.72 MB (7.0×$\downarrow$) | Accuracy: **64.2%** (AR = 64.2%, 100% parity) |

* **Kiểm định E4 ($N=50$) & Replay (138,571 vị trí):** Cấp lại 100% visual cho student (`S_distill_full`) không quên năng lực full-visual (-0.001 @400, +0.010 @3K); tại 3K `temporal_spatial` vượt `prefix` (+0.0313 [+0.0022, +0.0588]). Trên replay (**Hình 13c**), `S-Distill` giảm **Zero-Acc (`Slot-1 Hazard`)** (`33.4% -> 30.8%` @3K; `34.8% -> 32.2%` @25K), kéo giảm **15.4% JSD** ở 25K (0.0755 $\to$ 0.0639 bits) và bổ sung **+668 vị trí đúng mới** ở 3K.
* **Giải thích Greedy Parity (14%–28% trên caption dài):** Cả 4 nhánh có cùng tỷ lệ parity và cùng điểm rẽ (token ~39–47), xuất phát từ sai khác **1-ULP `bf16`** (top-1 vs top-2 chênh 0.0625) khi Target Verifier xử lý song song 16 tokens so với AR 1 token — không phải do cắt visual hay distillation.

![Hình 13 — Visual-10% Self-Distillation: phục hồi, tổng quát hóa và Replay](figures/fig13_visual10_selfdistill_replay.png)

> **Hình 13.** *Trực quan hóa Bảng 5.2a–b & cơ chế Replay: (a) Khôi phục vùng 400–3K và vượt `F0` có ý nghĩa tại 3K–25K trên VDC50; (b) Tổng quát hóa tốt sang `VideoChair`, `VidHalluc`, `MVBench` cùng mức nén 9.4× Draft KV; (c) Replay chứng minh giảm Slot-1 hazard và giảm 15.4% JSD ở 25K.* ([PDF Vector](figures/fig13_visual10_selfdistill_replay.pdf))

> **Chú giải thuật ngữ Self-Distillation & Parity (§5.2):**
> - **4 nhánh đối chứng `F0 / S0 / C0 / S-Distill` & hàm mất mát `dual`:** **`F0`** là mô hình DFlash 3-layer gốc chạy `Full-100%` visual; **`S0`** dùng nguyên trọng số của `F0` nhưng cắt ngay còn 10% visual khi suy luận (*zero-shot*, chưa train lại); **`C0`** là mức đối chứng cắt 0% visual; còn **`S-Distill`** là mô hình học viên (*Student*) khởi tạo từ `F0`, chỉ được nhìn 10% visual (`temporal_spatial`) nhưng được huấn luyện lại nhẹ 148 steps theo thầy `F0` (vốn nhìn 100% visual) bằng loss kép **`dual = Target CE + 0.5 × KL(Full-DFlash)`**.
> - **`temporal_spatial` + `M-RoPE gốc` & kiểm định quên `E4 (S_distill_full)`:** Bộ chọn **`temporal_spatial`** giữ 10% patch rải đều theo cả không gian (trong từng ảnh) lẫn thời gian (qua các frame) và bảo toàn nguyên **mã hóa vị trí xoay 3D (`M-RoPE` gốc)** giúp mô hình nhận biết chính xác vị trí tương đối giữa các patch thưa. Kiểm định **`E4`** cấp lại 100% visual cho Student để chứng minh nó không bị "quên thảm họa" (*catastrophic forgetting*).
> - **`1-ULP bf16 rounding` (lệch phần cứng 1 bit cuối):** Trong định dạng 16-bit `bfloat16`, các phép nhân song song 16 token lúc Target Verify có thể chênh đúng **1 đơn vị bít cuối (1-ULP = `0.0625`)** so với tính tuần tự từng token ở AR; khi hai từ ứng viên ở bước ~40 có xác suất gần sát nhau, chênh 1-ULP đủ đảo lựa chọn Top-1 dẫn tới `Exact Parity` tụt dù ngữ nghĩa caption không đổi.

---

### 5.3. Hội tụ Training-Free (Nhóm A) & Light-Training (Nhóm B) trên `vdflash_fa` (`22/11/2026`)

Tích hợp **PyTorch FlashAttention-2 + Split-KV GQA LSE merge (`vdflash_fa`)** vào hệ sinh thái `S-Distill` ([Training-Free & Light-Training trên `vdflash_fa`](file:///home/hust/Phuc/VDFlash/markdown/DFlash_Visual10_TrainingFree_LightTraining_20261122/bao_cao_thu_nghiem_cai_tien_training_free_va_light_training.md)) đối đầu trực tiếp 2 nhóm chiến lược trên $N=25$ video VDC50 (3K A4000 & 25K RTX 3090) (**Bảng 5.3** và **Hình 14**):

**Bảng 5.3 — Đối chuẩn các chiến lược Nhóm A (Training-Free) & Nhóm B (Light-Training) dưới `vdflash_fa`**

| Nhánh / Chiến lược | Loại | $\tau_{\text{eff}}$ @3K | E2E (Dec) @3K | $\tau_{\text{eff}}$ @25K | E2E (Dec) @25K | Verify 25K (`SDPA` $\to$ `FA`) | Kết luận |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `F0_Normal` (100% Vis, Lin-16) | Baseline | 2.360 | 1.356× (1.59×) | 2.201 | 1.014× (1.07×) | 5.48s $\to$ 1.77s (3.10×$\downarrow$) | Vượt 1.0× nhờ `vdflash_fa`. |
| `Base_16` (V10%, Lin-16) | Base V10% | 2.424 | 1.384× (1.64×) | 2.317 | 1.033–1.037× (1.17–1.19×) | 5.42s $\to$ 1.67s (3.24×$\downarrow$) | Vượt `F0` ở cả 3K & 25K. |
| `F0_DDTree_N12` (100% + Tree-12) | Ablation | 3.024 | 1.522× (1.95×) | 2.747 | 1.056× (1.32×) | 4.39s $\to$ 1.35s (3.25×$\downarrow$) | Tree mạnh nhưng kém V10% ở 25K. |
| **`TF3_ddtree_n12` (V10%+Tree-12)** | **Train-Free** | **3.080** | **1.538× (1.99×)** | **2.916** | **1.077× (1.48×)** | 4.20s $\to$ 1.28s (3.29×$\downarrow$) | **Dẫn đầu toàn diện (thắng 25/25 video vs `F0`), hiệp đồng +0.169 $\tau_{\text{eff}}$ @25K.** |
| `LT2_ddtree_n8` (`target_ce γ=3`+T8) | Light-Train | 2.906 | 1.425× (1.88×) | 2.816 | 1.073× (1.45×) | 4.51s $\to$ 1.29s (3.48×$\downarrow$) | Hiệu quả cao nhưng chưa vượt `TF3_ddtree_n12`. |
| `TF1_trunc6` / `TF1_conf` | Train-Free | 2.413 / 2.425 | 1.338× (1.63×) | 2.289 / 2.250 | 1.043× / 1.041× | Giảm ~1.5 ms/r | Rút verify còn 4.6–5.9 tok giúp nhích nhẹ tốc độ. |
| `TF4_query_guided` | Train-Free | 2.382 | 1.306× (1.56×) | 2.298 | 1.034× (1.17×) | Không đổi | Không cải thiện $\tau_{\text{eff}}$ so với `Base_16`. |
| **`TF2_refine` / `LT1_refine`** | **TF / LT** | 2.233 / 2.327 | 1.223× / 1.241× | 2.187 / 2.226 | 1.019× / 1.020× | Tốn 1.7× draft | **Thất bại:** Pass 2 tụt $\tau_{\text{eff}}$ (-0.09 đến -0.19) và tăng độ trễ. |

*(Lưu ý Định luật Amdahl tại 25K với `max_new_tokens=128`: Dù Decode Speedup đạt **1.44×–1.48×**, riêng **Target Prefill** chiếm ~7.77s / 9.95s AR [78%], khống chế trần E2E ở ~1.08–1.18× cho chuỗi 128 tokens; chuỗi sinh càng dài, E2E càng tiệm cận 1.48×.)*

![Hình 14 — Đột phá vdflash_fa và biên Pareto Nhóm A/B](figures/fig14_fa_breakthrough_and_ideas_pareto.png)

> **Hình 14.** *Trực quan hóa Bảng 5.3: (a) Chuyển từ `SDPA` sang `vdflash_fa` giảm 3.1–3.5× thời gian Verify và đưa 100% nhánh 25K vượt 1.0× AR; (b) Biên Pareto $\tau_{\text{eff}}$ vs Decode Speedup ở 25K khẳng định ưu thế tuyệt đối của Tree (`TF3_ddtree_n12`, `LT2_ddtree_n8`) và sự thất bại của Two-pass Refine; (c) Đối chứng trực tiếp 3K và 25K so với `F0_Normal`.* ([PDF Vector](figures/fig14_fa_breakthrough_and_ideas_pareto.pdf))

> **Chú giải chi tiết toàn bộ cơ chế & tên biến thể trong §5.3 *(trục kỹ thuật lõi bàn giao Phase Method)*:**
> - **Cơ chế kernel `vdflash_fa` (*Split-KV FlashAttention-2 + Exact FP32 LSE Merge*):** Cài đặt trực tiếp trên nhân PyTorch ([`fa_backend.py`](file:///home/hust/Phuc/VDFlash/src/train_VLM/fa_backend.py)), chia tách quá trình Target Verify thành 2 phần: (i) toàn bộ quá khứ **`K_past`** (25K tokens) chạy qua `_flash_attention_forward` giữ nguyên 2 KV heads gốc của GQA (loại bỏ hoàn toàn 4D mask và phép nhân bản KV 8×), xuất kết quả `out_p` kèm chuẩn hóa log-sum-exp FP32 (`lse_p`); (ii) khối tự chú ý rất nhỏ `Q × Q` giữa các token đang verify; sau đó hợp nhất chính xác theo toán học bằng công thức **LSE FP32 merge**.

> **Chú giải chi tiết các biến thể Nhóm A & Nhóm B (§5.3):**
> - **3 mốc đối chứng chuẩn (Baselines & Ablation):**
>   - **`F0_Normal`:** DFlash 3-layer giữ **100% visual**, giải mã nối tiếp tuyến tính 16 tokens (`1 anchor + 15 draft`, gọi là `Lin-16`).
>   - **`Base_16`:** Checkpoint **`S-Distill` (`Ret-10%` `temporal_spatial`)** chạy cùng chế độ tuyến tính `Lin-16`.
>   - **`F0_DDTree_N12`:** Biến thể kiểm chứng chéo (*Ablation*) gắn cây `DDTree-N12` thẳng lên `F0` (`100%` visual) để tách riêng lợi ích của Tree Decoding khỏi phần tăng thêm do nén `V10%`.
> - **Nhóm A — Các ý tưởng *Training-Free* (không train lại, áp dụng ngay lúc suy luận trên nền `Base_16`):**
>   - **`TF3_ddtree_n12` *(và biến thể `N8`)*:** Kết hợp **`V10% Self-Distill` + cấu trúc cây `DDTree` ngân sách `N=12` nút** (`13` tokens verify, hoặc `N=8` nút / `9` tokens). Thay vì rải 15 token nối đuôi phẳng, cây tập trung ứng viên đa nhánh vào Slot 1–2 nên đạt hiệu năng **dẫn đầu tuyệt đối §5.3**.
>   - **`TF1_trunc6`:** Rút ngắn cứng kích thước block verify tuyến tính từ 16 xuống chỉ **6 tokens** (`1 anchor + 5 draft`, `verify_horizon=5`) để giảm khối lượng tính toán cho mỗi vòng Target Verify.
>   - **`TF1_conf`:** Cắt ngắn động theo xác suất tích lũy (`cum_prob >= 0.03`, kẹp trong `[3, 8]` tokens, trung bình còn `4.6–4.8` tokens/vòng) — kỳ vọng dừng sớm khi Drafter mất tự tin ở slot xa.
>   - **`TF4_query_guided`:** Lai chọn 10% visual tokens bằng **5% `temporal_spatial` đều + 5% token có độ tương đồng cosine cao nhất** với truy vấn văn bản cuối prompt.
>   - **`TF2_refine`:** Suy đoán **2 lượt tự hiệu chỉnh (*2-pass refinement*)**: Pass 1 khóa tối đa 3 slot đầu có xác suất $\ge 0.70$ nhồi vào đầu vào Pass 2 và dùng lại Draft KV để dự đoán tiếp các slot sau — thực nghiệm thất bại vì tốn 1.7× thời gian draft mà không sửa được lỗi phân phối tại Slot 1–2.
> - **Nhóm B — Các biến thể *Light-Training* (fine-tune nhẹ 4 epochs trên 250 video tách biệt `100 VideoChair + 150 MVBench`):**
>   - **`LT2_ddtree_n8` (`target_ce γ=3` + `DDTree-N8`):** Fine-tune Student chỉ dùng `target_ce` thuần (bỏ teacher KL) kèm hệ số trọng số suy giảm theo hàm mũ **`exp(-(slot-1)/3)` (`γ = 3`)** nhằm dồn trọng tâm học thật chuẩn Slot 1–2, rồi chạy với cây `DDTree-N8`.
>   - **`LT1_refine` (`m ∈ {0,1,2,3}`):** Fine-tune thêm phép huấn luyện khử nhiễu theo tiền tố sạch (*2-step prefix reveal*, để lộ ngẫu nhiên `m` token đúng đầu block khi train) nhằm khớp với `TF2_refine`, nhưng vẫn cho kết quả âm tính.

> **Định luật Amdahl & cấu trúc chi phí ở 25K (`§5.3`, `max_new_tokens=128`):**
> - Vì pha `Prefill` (chỉ chạy 1 lần lúc đọc video) chiếm tới **78%** tổng thời gian AR ở đoạn sinh 128 tokens, giới hạn tăng tốc E2E tuân theo $S_{\text{E2E}} = 1 / (0.78 + 0.22/S_{\text{Decode}})$ — nên `Decode 1.48×` tương ứng `E2E 1.077×` ở 128 tokens, và sẽ tiệm cận `1.48×` khi sinh câu trả lời dài hơn.

---

## CHƯƠNG 6 — Nhóm 6: Đối Chuẩn SOTA Baselines Đa Phương Thức (Track 1: 3B & Track 2: 7B)

> **Tóm tắt chương (23/11/2026 — [Báo cáo Baselines 3B & 7B](file:///home/hust/Phuc/VDFlash/markdown/Paper_Baselines_Comparison_20261123/bao_cao_so_sanh_baselines_3b_va_7b.md), [unified_summary.json](file:///home/hust/Phuc/VDFlash/markdown/Paper_Baselines_Comparison_20261123/unified_summary.json)):**  
> • **Câu hỏi cốt lõi:** Hệ thống đề xuất (`V10% Self-Distill + Tree + vdflash_fa`) đứng ở đâu khi đặt cạnh các SOTA Multimodal Speculative Decoding official (`ViSpec`, `GLANCE`, `MSD`, `Sparrow`, `SpecVLM`)?  
> • **Quy mô:** `VDC50` ($N=25$/budget, `max_new_tokens=128`, 95% bootstrap CI), tách bạch 2 track công bằng theo checkpoint official (Track 1: 3B với 13 biến thể; Track 2: 7B).  
> • **Kết luận chính:** Trên 3B, `GLANCE_N63_V10` dẫn đầu tuyệt đối ở 13K–25K (Decode **1.595×**, E2E **1.087×**, -90% Draft KV) còn `ViSpec-3B` sụp xuống dưới 1.0×; trên 7B, `MSD-7B` Full rơi xuống **0.946×** ở 13K và bật lại **1.491×** ngay khi cắt 0% visual — đồng nhất hoàn toàn với nguyên lý của `Sparrow-7B`.

### 6.1. Track 1 — `Qwen2.5-VL-3B-Instruct` (`400 → 3K → 13K → 25K`, 13 biến thể)

**Bảng 6.1 — Đối chuẩn Track 1 trên `Qwen2.5-VL-3B-Instruct` (VDC50, $N=25$/budget)**

| Phương pháp (3B) | $\tau_{\text{eff}}$ (400 $\to$ 3K $\to$ 13K $\to$ 25K) | `Decode Speedup` (400 $\to$ 25K) | `E2E Speedup` @25K [95% CI] | `Draft KV` @25K | Nhận xét đối chuẩn |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`GLANCE_N63_V10`** *(Ours V10% + $N=63$)* | **3.712 $\to$ 3.655 $\to$ 3.564 $\to$ 3.513** | **2.185× $\to$ 2.077× $\to$ 1.616× $\to$ 1.595×** | **1.087×** [1.080, 1.095] | **2,513** (-90%) | **Dẫn đầu 13K–25K**, vượt cả `GLANCE_N63_Full` với 1/10 KV. |
| `GLANCE_N63_Full` *(Full + $N=63$)* | 3.785 $\to$ 3.636 $\to$ 3.414 $\to$ 3.328 | 2.273× $\to$ 2.060× $\to$ 1.514× $\to$ 1.443× | 1.071× [1.064, 1.078] | 24,737 | Nhỉnh hơn ở 400, nhưng suy giảm nhanh hơn V10% từ 3K $\to$ 25K. |
| **`TF3_ddtree_n12`** *(Ours V10% + $N=12$)* | 3.097 $\to$ 3.080 $\to$ 2.918 $\to$ 2.916 | 2.054× $\to$ 2.001× $\to$ 1.545× $\to$ 1.450× | 1.070× [1.063, 1.077] | **2,513** (-90%) | Dẫn đầu nhóm cây gọn $N=12$ (vượt `GLANCE_N12_Full` từ 3K+). |
| `F0_Normal` *(DFlash Full Lin-16)* | 2.423 $\to$ 2.360 $\to$ 2.184 $\to$ 2.201 | 1.709× $\to$ 1.608× $\to$ 1.158× $\to$ 1.074× | 1.014× [1.006, 1.022] | 24,737 | Baseline chuẩn nhưng KV lớn và bị trần Slot 1–2. |
| **`ViSpec_3B`** *(Official HF)* | 3.121 $\to$ 2.956 $\to$ 2.175 $\to$ 2.038 | 1.782× $\to$ 1.625× $\to$ 0.895× $\to$ 0.793× | **0.931×** [0.924, 0.938] | — | **Sụp đổ ở 13K–25K** (chậm hơn AR cả Decode lẫn E2E). |

### 6.2. Track 2 — `Qwen2.5-VL-7B-Instruct` (`400 → 3K → 13K`)

**Bảng 6.2 — Đối chuẩn Track 2 trên `Qwen2.5-VL-7B-Instruct` (VDC50, $N=25$/budget)**

| Baseline Official / Ablation (7B) | $\tau_{\text{eff}}$ (400 $\to$ 3K $\to$ 13K) | `Decode Speedup` (400 $\to$ 13K) | `E2E Speedup` @13K [95% CI] | Thiết bị (13K) | Quy luật đối xứng với Track 1 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Sparrow_7B`** *(Official)* | 4.113 $\to$ 3.877 $\to$ 3.819 | **2.384× $\to$ 2.199× $\to$ 2.223×** | **1.351×** [1.338, 1.365] | `auto` (2-GPU) | Đứng đầu 7B nhờ bỏ visual KV dài ở draft + tree verification. |
| **`MSD_cut_0_7B`** *(cắt 0% vis)* | 4.216 $\to$ 4.045 $\to$ 3.718 | 1.759× $\to$ 1.688× $\to$ 1.491× | 1.138× [1.129, 1.148] | `cuda:0` (3090) | Chỉ bỏ visual ở draft (không train lại), Decode 13K bật 0.946× $\to$ 1.491×. |
| `SpecVLM_prune_MSD_7B` *(10%)* | 4.242 $\to$ 3.940 $\to$ 3.288 | 1.748× $\to$ 1.606× $\to$ 1.293× | 1.089× [1.076, 1.101] | `cuda:0` (3090) | Khôi phục ổn định trên AR, tương đương `MSD_cut_10_7B` (1.301×). |
| `ViSpec_7B` *(Official)* | 3.224 $\to$ 2.807 $\to$ 2.417 | 1.862× $\to$ 1.596× $\to$ 1.399× | 1.154× [1.142, 1.167] | `auto` (2-GPU) | Giảm dần $\tau_{\text{eff}}$ khi ngữ cảnh dài lên (3.22 $\to$ 2.42). |
| **`MSD_7B`** *(Official, 100% vis)* | 4.237 $\to$ 3.472 $\to$ 2.687 | 1.757× $\to$ 1.397× $\to$ **0.946×** | **0.979×** [0.970, 0.987] | `cuda:0` (3090) | **Visual Overcrowding:** Từ đỉnh 4.237 (400) rớt xuống **chậm hơn AR** ở 13K. |

![Hình 15 — Đối chuẩn SOTA Baselines đa phương thức (Track 1: 3B & Track 2: 7B)](figures/fig15_paper_baselines_3b_7b.png)

> **Hình 15.** *Trực quan hóa Bảng 6.1 & Bảng 6.2: (a) Track 1 (3B): `GLANCE_N63_V10` và `TF3_ddtree_n12` giữ gia tốc cao từ 400 $\to$ 25K còn `ViSpec-3B` rơi dưới 1.0× từ 13K; (b) Track 2 (7B): Hiện tượng Visual Overcrowding trên `MSD-7B` (0.946× @13K) được giải tỏa khi cắt/tỉa visual ở draft, đồng nhất với `Sparrow-7B`; (c) Biên Pareto Draft KV vs Decode Speedup tại 25K (3B).* ([PDF Vector](figures/fig15_paper_baselines_3b_7b.pdf))

> **Chú giải các hệ SOTA Baselines & cấu hình đối chuẩn (§6.1 – §6.2):**
> - **Phân tách `Track 1 (3B)` vs `Track 2 (7B)`:** Chia hai track riêng khớp chính xác kích thước Target model (`Qwen2.5-VL-3B` vs `7B`) và bộ checkpoint tác giả công bố công khai để đối chuẩn công bằng trên cùng runner/GPU.
> - **`GLANCE_N63_V10` / `GLANCE_N63_Full` / `GLANCE_N12_Full`:** Tích hợp thuật toán *best-first budget tree* của **`GLANCE`** (`build_budget_tree` chọn tối đa `N=63` hoặc `N=12` nút xác suất cao nhất từ 1 lượt block DFlash). **`GLANCE_N63_V10`** ghép cây `GLANCE` lên checkpoint **`V10% Self-Distill`** (tiết kiệm 90% Draft KV, đứng đầu Track 1 từ 13K–25K), còn `*_Full` chạy trên checkpoint `F0` 100% visual.
> - **`ViSpec-3B` / `ViSpec-7B` & `Sparrow-7B`:** **`ViSpec`** là baseline official của `JLKang/ViSpec` (đã vá giới hạn tĩnh 4K/8K và lỗi tràn RAM mặt nạ dày để chạy được tới 25K, không đổi thuật toán cốt lõi); **`Sparrow-7B`** là baseline official của `fourss/Sparrow` — bỏ visual KV dài ở Drafter kết hợp verify theo cây, đạt hiệu năng ổn định nhất Track 2.
> - **`MSD_cut_0_7B`, `SpecVLM_prune_MSD_7B` & `Visual Overcrowding`:** **`Visual Overcrowding`** là tên gọi trong Track 2 cho sự sụp đổ của `MSD-7B` bản giữ 100% visual khi quá đông patch thị giác ở 13K (`0.946×`). **`MSD_cut_0_7B`** chỉ cắt 0% visual khỏi Drafter lúc suy luận (không train lại), còn **`SpecVLM_prune_MSD_7B`** gắn bộ tỉa 2 giai đoạn **`Stage-I + Stage-II`** (giữ 10% visual) của `SpecVLM` trực tiếp lên `MSD-7B`.

---

## CHƯƠNG 7 — Tổng Kết Insights & Bản Thiết Kế Chuyển Giao Sang Phase Method

> **Tóm tắt chương:** Chương cuối tổng hợp toàn bộ bằng chứng Tier 1–2 thành **Ma trận Insight $\to$ Thiết kế Kiến trúc** (**Bảng 7.1**, **Hình 16**), chốt danh sách **6 nhánh đã bác bỏ** để không lặp lại (**Bảng 7.2**), và khóa **5 khoảng trống thực nghiệm (Open Gaps)** cần thực hiện khi bước vào Phase Method.

### 7.1. Ma trận Insight $\rightarrow$ Thiết kế Method

**Bảng 7.1 — Ánh xạ 5 trụ cột Insight đã chứng minh sang quyết định kiến trúc cho Phase Method**

| # | Trụ cột Insight đã kiểm chứng | Bằng chứng định lượng cốt lõi | Quyết định kiến trúc cho **Phase Method** |
| :---: | :--- | :--- | :--- |
| **1** | **Target Text States $H[T]$ là kênh mang thông tin thị giác chủ đạo** | • Triệt tiêu video ở Target (`A`) làm DFlash sụt **~32%** prefix (audit 09/11 = 0.000); giữ $H_G[V]$ không cứu được ($I=-0.033$).<br>• `DSpark Phase 1` (thuần text) giữ **98.77%** hiệu năng; `Cut` thắng `Full` **+17.7%** trên Content Words (L18). | Giữ **100% $H[T]$**, loại bỏ gánh nặng lưu trữ toàn bộ $H[V]$ trong Draft KV cache. |
| **2** | **Nén đều 10% (`temporal_spatial`) vượt cả `0% Cut` (vùng ngắn) lẫn `100% Full` (vùng dài)** | • Attention L18 phân tán (Top 10% = 18.66% mass) $\to$ không tồn tại 1–5% hotspot.<br>• Cắt 0% tụt $\tau_{\text{eff}}$ ở 400–3K (-0.073..-0.095) & `VideoChair` (-0.147).<br>• Giữ **10% `temporal_spatial`** giảm **9.4× Draft KV**, chọn chỉ **0.64–2.73 ms**, vượt `prefix` ở 3K (+0.031). | Dùng bộ chọn **`temporal_spatial` 10%** cố định theo không gian–thời gian kèm M-RoPE gốc (không dùng dynamic attention scoring). |
| **3** | **Dual Self-Distillation (`Target CE + Full-DFlash KL`) lấp đầy khoảng trống phân phối của Student 10%** | • Chỉ 148 steps trên 1,593 mẫu: phục hồi hoàn toàn 400 (-0.008 non-inf), vượt `F0` ở 3K (+0.038), 13K (+0.044), 25K (+0.090) & `VideoChair` (+0.040).<br>• Replay: giảm Slot-1 hazard (33.4% $\to$ 30.8%), giảm 15.4% JSD @25K, thêm +668 hit mới @3K. | Huấn luyện Student nén ngữ cảnh bằng **Self-Distillation 2 nguồn** (cân bằng khả năng bám teacher ở chuỗi dài và bám target ở chuỗi ngắn). |
| **4** | **Slot 1–2 là điểm nghẽn chí tử của Linear Diffusion, nhưng Recall@K của Drafter rất cao** | • $>75\%$ thất bại rơi vào Slot 1–2; 0/17,998 block ăn trọn 15/15.<br>• Nhưng ở Slot 1, R@1 = 66.2%, **R@2 = 79.8%**, **R@5 = 90.1%**. | Kết hợp **Non-linear Tree Drafting (`DDTree-N12` / `GLANCE-N63`)** để chuyển Recall@2–5 thành $\tau_{\text{eff}} = 2.9\text{–}3.5+$ (hiệp đồng V10%: +0.169 $\tau_{\text{eff}}$ so với `F0+DDTree` @25K). |
| **5** | **FlashAttention Split-KV GQA LSE là bắt buộc để biến $\tau_{\text{eff}}$ thành E2E Speedup ở $\ge 13\text{K}$** | • `SDPA` Verify 25K tốn 96–101 ms/vòng (kéo E2E xuống 0.74×–0.82×).<br>• `vdflash_fa` giảm Verify **3.1–3.5×** (29–31 ms/vòng), đưa 100% nhánh vượt 1.0× AR (`GLANCE_N63_V10`: Decode 1.595× / E2E 1.087× @25K). | Chuẩn hóa **`vdflash_fa`** làm inference/verification kernel mặc định cho toàn bộ Phase Method và đánh giá paper. |

![Hình 16 — Sơ đồ kiến trúc tổng hợp chuyển giao sang Phase Method](figures/fig16_method_design_blueprint.png)

> **Hình 16.** *Sơ đồ kiến trúc tổng hợp chuyển giao sang Phase Method: ánh xạ trực tiếp 3 nhóm insight đã chứng minh thành 3 module cốt lõi, đi kèm danh sách các nhánh đã loại bỏ và các khoảng trống cần khóa.* ([PDF Vector](figures/fig16_method_design_blueprint.pdf))

---

### 7.2. Danh sách các hướng đã bác bỏ (Không lặp lại trong Phase Method)

**Bảng 7.2 — Các nhánh thực nghiệm cho kết quả âm tính hoặc không hiệu quả**

| Hướng đã khảo sát | Kết quả thực nghiệm | Lý do loại bỏ |
| :--- | :--- | :--- |
| **Verify-Attention Dynamic Pruning (`M0–M5`)** | Tốn 7.6–8.3 ms/decode ở $N=50$ (~0.5 ms ở 2.5K); không thắng đồng thời $\tau_{\text{eff}}$ & E2E ở ~2.5K; 13K OOM. | Attention L18 quá phân tán; chi phí thu Q/K & top-k động không bù được lợi ích so với `temporal_spatial` 10% (0.6–2.7 ms). |
| **Block-Level Adaptive MLP Retention Router** | Offline Test Utility 1.246 < Static 1.276 (router gần như chỉ chọn 0%). | Không vượt được static retention tối ưu; giữ dense KV bank để gather từng block vẫn tốn bộ nhớ. |
| **Two-Pass Iterative Refinement (`TF2_refine`, `LT1_refine`)** | Tụt $\tau_{\text{eff}}$ (-0.09 đến -0.19) và tốn 1.7× thời gian draft. | Truyền lại draft pass 1 không sửa được lỗi phân phối ở Slot 1–2 mà cộng thẳng độ trễ. |
| **Query-Guided Selection (`TF4_query_guided`)** | Ngang hoặc hơi kém `Base_16` (-0.042 @3K, -0.019 @25K). | Không mang lại giá trị gia tăng so với `temporal_spatial` tĩnh đơn giản. |
| **Zeroing Visual Features (`Zero-100%`)** | Luôn cho $\tau_{\text{eff}}$ **tệ nhất** trong 6 điều kiện trên cả 5 cấu hình 3-layer. | Giữ hàng vạn key rỗng gây nhiễu cấu trúc vị trí và pha loãng softmax mà không mang thông tin. |
| **Đo chất lượng bằng Automated LLM-Judge không hiệu chỉnh (`H-C`)** | Chạm sàn 1/5 ở 100% mẫu. | Không đủ độ nhạy phân biệt điều kiện; phải dùng metric tác vụ chuẩn (Accuracy, CHAIR/Obj-Recall, ROUGE-L) và benchmark có ground truth. |

---

### 7.3. Năm khoảng trống thực nghiệm (Open Gaps) cần khóa khi bước vào Phase Method

1. **Ablation Loss Components cho Self-Distillation (Nhóm 3):** Hiện mới có 1 checkpoint `recipe='dual'` (`CE + KL`). Cần huấn luyện và đối chứng đủ 3 biến thể **`target_ce` only**, **`teacher_kl` only**, và **`gated_kd`** trên cùng 1,593 mẫu / 148 steps để chứng minh đóng góp từng thành phần loss trong bài báo.
2. **Đánh giá trên Benchmark Temporal / Counting / Short-Event có độ nhạy thị giác cao:** `VDC50` và `VideoChair` thiên về mô tả tổng thể, còn `MVBench` trắc nghiệm quá ngắn (1–4 tokens). Cần bổ sung benchmark dài có annotation hành động/thứ tự/đếm (như `LongVideoBench`, `VideoMME`, hoặc subset temporal có câu trả lời trung bình–dài) để khẳng định **V10% Self-Distill** bảo toàn grounding thị giác tinh vi.
3. **Giải bài toán Prefill Bottleneck ở ngữ cảnh siêu dài ($\ge 25\text{K}$):** Tại 25K (`max_new_tokens=128`), riêng ViT + LLM Prefill chiếm ~7.77s / 9.95s (78%), khiến Decode Speedup 1.60× chỉ chuyển thành E2E 1.09×. Phase Method cần chốt rõ phạm vi: (a) đánh giá kịch bản sinh dài hơn (256–512 tokens, nơi E2E tiệm cận 1.60×), hoặc (b) tích hợp nén token trước/trong prefill để đẩy E2E vượt trần Amdahl.
4. **Quyết định phạm vi Checkpoint mở rộng:** Chốt xem có cần bổ sung 2 nhánh còn trống trong `HUGGING_FACE.md`/`HF_checkpoint.md`: (a) mở rộng `DFlash` V10% Self-Distill lên **7B (`Qwen2.5-VL-7B`)** để ghép đối xứng với Track 2; và (b) đánh giá bổ sung 4 cấu hình Layer Selection Phase 1 (step 6129) hoặc `DSpark high-only` nếu cần cho phần ablation.
5. **Multi-seed & Equivalence Testing:** Bổ sung kiểm định đa seed và ấn định trước biên non-inferiority / equivalence margin ($\Delta = -0.05$) ngay từ đầu cho toàn bộ bảng ablation chính thức của bài báo.

> **Chú giải khái niệm khóa nghiệm thu (§7.3):**
> - **3 biến thể ablation loss cần bổ sung (`target_ce only`, `teacher_kl only`, `gated_kd`):** Bản hiện tại mới dùng `dual` (`CE + KL`). Trong code huấn luyện [`dflash_self_distill.py`](file:///home/hust/Phuc/VDFlash/src/train_Dflash_SpecForge/specforge/algorithms/common/dflash_self_distill.py), **`target_ce only`** chỉ bám nhãn token thật của Target; **`teacher_kl only`** chỉ ép bám phân phối của thầy `Full-DFlash`; còn **`gated_kd`** là biến thể KL có cổng lọc — chỉ tính mất mát KL tại các vị trí slot mà **chính thầy dự đoán đúng** token của Target (`teacher_ids == target_ids`), tránh ép Student học theo các dự đoán sai của Teacher.
> - **Biên kiểm định tương đương / không thua kém (*Non-inferiority margin*, $\Delta = -0.05$):** Quy chuẩn thống kê khóa trước cho bài báo: một cấu hình nén ngữ cảnh được công nhận *"không thua kém"* (*non-inferior*) bản gốc nếu cận dưới của khoảng tin cậy 95% CI cho $\Delta\tau_{\text{eff}}$ nằm cao hơn **`-0.05` tokens/vòng**.
