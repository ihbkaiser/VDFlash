# Tổng Hợp Các Hiệu Ứng Tiềm Năng & Lộ Trình Đề Xuất Cho Long-Video VLM Speculative Decoding

> **Mục đích tài liệu:** Chuyển hóa toàn bộ kho bằng chứng thực nghiệm (hơn **56,000 lượt đo** từ tháng 08/2026 đến 17/12/2026 trên `Qwen2.5-VL-3B`, `Qwen2-VL-7B`, `Qwen2.5-VL-7B`) thành **7 hiệu ứng cơ chế cốt lõi** kèm số liệu đối chứng, biểu đồ minh họa, ví dụ thực tế và **3 nhánh đề xuất Method có tính học thuật rõ ràng** cho bài toán **Long-Video VLM Speculative Decoding**.  
> **Cập nhật mới nhất (17/12/2026):** Đã tích hợp thêm bộ dữ liệu **Rung 1 mật độ mịn (`Ret01`, `Ret02`, `Ret05`, `Ret15`, `Ret20`)** vừa hoàn tất tại các ngưỡng `400, 13,000, 25,000` trên `MSD-d1 / d3 / d5`, xác nhận trực tiếp định luật chuyển pha theo số key tuyệt đối `K = r · L`.

---

## Tóm Tắt Điều Hành: Vì Sao Cần Chuyển Hướng Câu Chuyện?

Trong giai đoạn trước, nhánh kết hợp **`Visual-10% Self-Distillation + GLANCE + vdflash_fa`** đã giúp đạt tốc độ dẫn đầu Track 1 (`DSR = 1.595×–1.78×`, `ESR = 1.087×–1.143×` ở `25K`). Tuy nhiên, nếu viết bài báo chỉ quanh tổ hợp này, câu chuyện rất dễ bị reviewer phản biện là **ghép kỹ thuật sẵn có (*engineering assembly*)**:

1. `vdflash_fa` là tối ưu kernel FlashAttention Split-KV; `GLANCE` là thuật toán dựng cây có sẵn.
2. Trên cùng GPU `NVIDIA L4` (`vdflash_fa`, `GLANCE N=63` ở `25K`), `DFlash Sparrow-Smatched Cut` đạt `τ_effective = 3.386` (`ESR = 1.143×, DSR = 1.78×`), vượt cả `DFlash V10% Self-Distill` (`3.306–3.334`).
3. Chiến lược tỉa theo tỷ lệ phần trăm cố định (`Ret-10%`) **sẽ sụp đổ khi video dài lên `50K–100K` tokens**, vì `10%` của `100K` (`10,000` keys) đã vượt xa ngưỡng tới hạn `K_crit` của Softmax sink.

Ngược lại, khi nhìn sâu vào toàn bộ các tập log giải phẫu, **7 hiệu ứng thực nghiệm định lượng** nổi lên như một câu chuyện khoa học mạch lạc từ **Chẩn đoán nghịch lý** → **Cơ chế vật lý/toán học** → **Thiết kế kiến trúc gốc**:

1. **Hiệu ứng 1 — Định luật Data-Collapse theo số key tuyệt đối `K = r · L`:** Giảm 50% của video 25K cho điểm sụp **giống hệt** giữ 100% của video 13K trên cả 4 model độc lập; mọi đường cong tách rời theo `%` đều hội tụ thành **một đường cong duy nhất** theo `K`.
2. **Hiệu ứng 2 — *Zero-Key Positional Sink* & *Depth-Amplified Collapse*:** Đặt toàn bộ vector visual bằng `0` (`Zero-100%`) vẫn hút **73%–87%** attention mass ở 25K và làm drafter sụp gần như y hệt `Full`; tăng chiều sâu AR drafter `1L → 5L` làm sụp nặng hơn ở `Full` (`1.55 → 1.27`) nhưng bật cao hơn khi `Cut` (`3.35 → 3.92`).
3. **Hiệu ứng 3 — Bất đối xứng kênh `H[T] >> H[V]` & *Pre-nominal Visual Anchoring*:** Triệt tiêu video ở Target làm DFlash rớt **-32.4%** dù giữ `100% H_G[V]` thật (`I = -0.033`), trong khi trên chính thực từ thị giác ở L18, `Cut` lại thắng `Full` **+17.7%** (`58.3% vs 40.6%`).
4. **Hiệu ứng 4 — Phổ Attention L18 phân tán (*Diffuse*) & Nghịch lý `2.6%` Thực từ vs `20.2%` Liên từ:** Top-10% visual tokens ở Target L18 chỉ giữ **18.66%** mass (không có hotspot), lý giải vì sao pruning động `M0–M5` thất bại và chứng minh **compression toàn cục** đúng nguyên lý hơn **top-k selection**.
5. **Hiệu ứng 5 — *Slot-1 Hazard*, *Hidden Top-K Recall* (`R@5 = 90.1%`) & Trần Factorized `3.39 vs 3.92+`:** Block tuyến tính `16` tokens có `0/17,998` vòng ăn đủ `15/15`; cây `GLANCE` hạ Slot-1 hazard giảm `4–5×` và khuếch đại lợi ích `VisualCut` (hiệp đồng siêu cộng), nhưng 1-pass factorized DFlash vẫn bị trần ở `3.386` (kém `MSD-d5 Cut = 3.924` tới `+0.54` tokens).
6. **Hiệu ứng 6 — Đảo chiều kinh tế phần cứng ở 25K (*Memory-Bound Verify*):** Trên `NVIDIA L4` với `vdflash_fa`, pha `Draft` chỉ chiếm **12%** decode (`0.37s`), còn `Verify` chiếm **88%** (`2.85s`). Trên `RTX 3090`, tăng số token verify `Q = 5 → 15` chỉ làm `Verify` tăng `+1.6 ms` (`28.9 → 30.5 ms`), nghĩa là đòn bẩy tăng `τ` (giảm số vòng verify) giá trị gấp ~8× so với nén `Draft`.
7. **Hiệu ứng 7 — Động lực phi dừng theo *Anchor* (`2.5×`) & *Target Margin* (`5.4×`):** Acceptance tăng dọc câu (`1.42 → 3.25`) và phân tách `5.4×` theo `top1–top2 margin` của Target (`0.57 → 3.03`) — tín hiệu miễn phí có sẵn từ bonus token vòng trước để điều biến hình dạng cây động (`0` tham số).

![F0 · Bản đồ tiến hóa từ 7 hiệu ứng đến 3 nhánh đề xuất](figures/F0_research_map_effects_to_proposals.png)

## Mục Lục Nhanh

<div class="toc-wrap">

| Phần | Nội dung trọng tâm | Hình & Bảng chính |
|---|---|---|
| **[Phần 1 · Phá Bẫy Visual Context](#phần-1--phá-bẫy-visual-context-hiệu-ứng-1--2)** | Hiệu ứng 1 (`K = r·L` Data-Collapse + Rung 1) & Hiệu ứng 2 (`Zero-Key Sink` + `Depth Collapse`) → **Nhánh A1: `O(1)` Visual Memory / Log-Count Softmax Debiasing** | `F1`, `F2` · Bảng 1.1, 1.2 · `data_collapse_k_law.csv`, `zero_key_sink_decomposition.csv` |
| **[Phần 2 · Giải Mã Kênh Truyền Thị Giác](#phần-2--giải-mã-kênh-truyền-thị-giác-hiệu-ứng-3--4)** | Hiệu ứng 3 (`H[T] >> H[V]`, `G/A/N`, `Pre-nominal Anchoring`) & Hiệu ứng 4 (`Diffuse L18`, `2.6%` vs `20.2%`) → **Nhánh A2: High-Layer `H[T]` + Compression thay Pruning** | `F3`, `F4` · Bảng 2.1, 2.2 + Ví dụ câu & token thực |
| **[Phần 3 · Phá Trần Acceptance Bằng Cây Có Điều Kiện](#phần-3--phá-trần-acceptance-bằng-cây-có-điều-kiện-hiệu-ứng-5)** | Hiệu ứng 5 (`Slot-1 Hazard`, `R@5=90.1%`, Hiệp đồng `VisualCut × Tree`, Trần `3.39 vs 3.92+`) → **Nhánh B: Tree-Native + 2-Stage Conditioned Tree Diffusion** | `F5` · Bảng 3.1 |
| **[Phần 4 · Đòn Bẩy Phần Cứng & Cây Động Phi Dừng](#phần-4--đòn-bẩy-phần-cứng--cây-động-phi-dừng-hiệu-ứng-6--7)** | Hiệu ứng 6 (`Verify = 88% Decode`, Roofline, Amdahl `78%` Prefill) & Hiệu ứng 7 (`Anchor 2.5×`, `Margin 5.4×`) → **Nhánh C: Margin-Adaptive Tree + Long-Output/Multi-Turn QA** | `F6`, `F7` · Bảng 4.1 · `hardware_l4_verify_breakdown.csv` |
| **[Phần 5 · Chiến Lược Đóng Gói Bài Báo & Lộ Trình Kiểm Chứng](#phần-5--chiến-lược-đóng-gói-bài-báo--lộ-trình-kiểm-chứng)** | Chọn 1 trong 3 câu chuyện đơn hay kiến trúc thống nhất, Bảng ma trận đối chiếu, Phản biện Reviewer & Kế hoạch kiểm chứng Rung 0–2 | `F8` · Bảng 5.1, 5.2 · `effects_to_proposals_matrix.csv` |

</div>

---

## Phần 1 · Phá Bẫy Visual Context (Hiệu Ứng 1 & 2)

### 1.1. Hiệu ứng 1: Định luật Data-Collapse theo số key tuyệt đối `K = r · L` (không theo tỷ lệ `%`)

**Quan sát thực nghiệm:** Khi vẽ `τ_effective` theo tỷ lệ phần trăm giữ lại (`0% → 100%`), bốn mức độ dài video (`400`, `3,000`, `13,000`, `25,000` visual tokens) tạo ra bốn đường cong tách biệt hoàn toàn. Nhưng ngay khi đổi trục hoành sang **số visual keys tuyệt đối giữ lại `K = r · L`**, tất cả các đường cong của cả 4 budget **sụp vào đúng một đường cong phổ quát (Data Collapse)** cho từng mô hình.

**Bằng chứng định lượng (bao gồm dữ liệu Rung 1 mới nhất ngày 17/12/2026 tại `400`, `13K`, `25K`):**

| Cặp đối chứng cùng `K` | Model | Cấu hình A (Video ngắn, giữ nhiều %) | `K_A` (keys) | `τ_eff (A)` | Cấu hình B (Video dài, tỉa sâu %) | `K_B` (keys) | `τ_eff (B)` | Chênh lệch `|A − B|` |
|---|---|---|---:|---:|---|---:|---:|---:|
| **Ngưỡng ~13K keys** | `Sparrow-Paper` | `13K Full (100%)` | `13,362` | **2.358** | `25K Ret50 (50%)` | `12,339` | **2.358** | **0.000** |
| **Ngưỡng ~13K keys** | `MSD-d5 (5L)` | `13K Full (100%)` | `13,362` | **1.437** | `25K Ret50 (50%)` | `12,339` | **1.442** | **0.005** |
| **Ngưỡng ~13K keys** | `MSD-d1 (1L)` | `13K Full (100%)` | `13,362` | **1.659** | `25K Ret50 (50%)` | `12,339` | **1.701** | **0.042** |
| **Ngưỡng ~6.5K keys** | `Sparrow-Paper` | `13K Ret50 (50%)` | `6,681` | **2.697** | `25K Ret25 (25%)` | `6,170` | **2.659** | **0.038** |
| **Ngưỡng ~2.8K keys** | `Sparrow-Paper` | `13K Ret25 (25%)` | `3,341` | **3.136** | `25K Ret10 (10%)` | `2,469` | **3.164** | **0.028** |
| **Ngưỡng ~2.8K keys** | `MSD-d1 (1L)` | `3K Full (100%)` | `3,082` | **2.281** | `25K Ret10 (10%)` | `2,469` | **2.289** | **0.008** |
| **Ngưỡng ~2.7K keys** | `MSD-d5 (5L)` | `3K Full (100%)` | `3,082` | **2.059** | `13K Ret20` *(Rung 1)* | `2,672` | **2.117** | **0.058** |
| **Ngưỡng ~250–500 keys** | `MSD-d5 (5L)` | `400 Full (100%)` | `399` | **3.703** | `25K Ret01 / Ret02` *(Rung 1)* | `247 / 494` | **3.522 / 3.283** | Khớp dốc `K_crit` |

**Dữ liệu Rung 1 (tỉa mịn `1%–20%`) lần đầu khóa được vị trí vách đá chuyển pha:**
- Tại `25K` trên `MSD-d5`: từ `Cut (0%) = 3.924` → `Ret01 (247 keys) = 3.522` → `Ret02 (494 keys) = 3.283` → `Ret05 (1,234 keys) = 2.592` → `Ret10 (2,468 keys) = 2.162` → `Ret15 (3,702 keys) = 1.873` → `Ret20 (4,936 keys) = 1.741`.
- Trên `MSD-d1` tại `25K`: `Cut = 3.353` → `Ret01 = 3.262` → `Ret02 = 2.899` → `Ret05 = 2.445` → `Ret10 = 2.289` → `Ret15 = 2.164`.
- Tức là ngay cả ở `Ret05` (`5%`), khi video dài `25K` (`1,234` visual keys), hiệu năng của `MSD-d5` đã mất tới **`1.33` tokens/vòng** (`3.924 → 2.592`); còn ở `400` tokens thì `Ret20` (`80` keys) vẫn giữ nguyên đỉnh **`4.138`**!

![F1 · Định luật Data-Collapse theo số key tuyệt đối K = r·L](figures/F1_key_count_data_collapse_law.png)

> **Ví dụ minh họa trực quan:** Hãy tưởng tượng một video 1 giờ có `100,000` visual tokens. Các phương pháp tỉa theo tỷ lệ phần trăm phổ biến như `SpecVLM` hay `Visual-10%` giữ lại `10%`, tức **`10,000` visual keys** trong Draft KV cache. Theo định luật Data-Collapse trên Hình `F1b`, `10,000` keys nằm gọn trong vùng sụp đổ sâu (`K >> K_crit`), kéo `Sparrow` từ `3.42 → ~2.5` và `MSD-d5` từ `3.92 → ~1.5`, dù tỷ lệ giữ lại vẫn là `10%`.

---

### 1.2. Hiệu ứng 2: *Zero-Key Positional Sink* & *Depth-Amplified Collapse*

**Quan sát thực nghiệm (lật đổ trực giác phổ biến):** Cho đến nay, các bài báo `Sparrow`, `ViSpec`, `SpecVLM` đều ngầm giả định: *"Visual tokens dài làm drafter sụp đổ vì feature thị giác chứa nhiều nhiễu / sai lệch domain so với text, và nếu dùng drafter nhiều tầng hơn thì khả năng lọc nhiễu sẽ tốt hơn."* Thực nghiệm có kiểm soát `Full / Zero / Cut` trên 9 checkpoint và chuỗi `MSD 1L / 3L / 5L` **bác bỏ cả hai giả định này**:

| Mô hình (tại `25K`) | `τ_eff` (`Full / Zero / Cut`) | `Δ(Zero − Full)` *(Xóa giá trị = 0)* | `Δ(Cut − Zero)` *(Xóa vị trí/key)* | Tỷ trọng cứu vãn từ `Cut − Zero` | `Visual Mass` (`Full` vs `Zero`) |
|---|---|---:|---:|---:|---:|
| **`MSD-d1` (1L)** | `1.550 / 2.734 / 3.353` | `+1.184` | `+0.619` | `34.3%` | `75.3%` vs `54.3%` |
| **`MSD-d3` (3L)** | `1.226 / 1.214 / 3.608` | **`-0.011`** | **`+2.394`** | **`100.5%`** | `83.4%` vs `82.2%` |
| **`MSD-d5` (5L)** | `1.269 / 1.289 / 3.924` | **`+0.020`** | **`+2.635`** | **`99.2%`** | `82.6%` vs `86.6%` |
| **`Sparrow-Paper` (IVSB)** | `2.109 / 2.454 / 3.228` | `+0.345` | **`+0.774`** | **`69.2%`** | `71.8%` vs **`73.0%`** |
| **`DFlash Smatched`** | `1.752 / 2.083 / 2.245` | `+0.331` | `+0.162` | `32.9%` | `53.7%` vs `36.8%` |
| **`DFlash Balanced`** | `2.250 / 2.125 / 2.232` | `-0.125` | `+0.107` | *(Zero tệ nhất)* | `45.0%` vs `29.9%` |

**Hai phát hiện cốt lõi từ Bảng trên và Hình `F2`:**
1. **Zero-Key Positional Sink:** Khi gán **100% vector visual bằng `0`** (`Zero-100%` — không còn một bit thông tin nhiễu hình ảnh nào!), `Sparrow-Paper` vẫn rót **`73.0%`** attention mass vào các vị trí rỗng này (`69.2%` sự hồi phục đến từ việc xóa vị trí `Cut − Zero`). Trên `MSD-d3` và `MSD-d5`, `Zero-100%` thậm chí **không cứu được chút nào** (`-0.011` và `+0.020`), vẫn rót **`82.2%–86.6%`** attention vào vector `0`!
2. **Depth-Amplified Collapse:** Ở `25K Full`, `MSD-d3` và `MSD-d5` sụp **nặng hơn** `MSD-d1` (`1.226` và `1.269` so với `1.550`) vì tầng sâu khuếch đại visual sink (`MSD-d5`: `L0 = 95.7%`, `L1 = 71.2%`, `L2 = 71.2%`, `L3 = 77.1%`, `L4 = 97.1%` visual mass, đẩy chú ý vào text `Gen Target + Curr Draft` xuống đáy `5.3%–14.2%`). Nhưng ngay khi `Cut` bỏ visual keys, chiều sâu lại mở khóa đúng thứ tự sức mạnh **`3.353 (1L) → 3.608 (3L) → 3.924 (5L)`**.

**Cơ chế toán học giải thích trọn vẹn Hiệu ứng 1 & 2:**
Trong phép Attention chuẩn dùng chung một mẫu số Softmax cho cả `K_vis` visual keys và `K_text` text keys:

> `Attention(q) = [ ∑_{j∈T} exp(s_j)·v_j  +  ∑_{i∈V} exp(s_i)·v_i ] / [ Z_text + ∑_{i∈V} exp(qᵀ · W_K · (h_i + b_K) / √d) ]`

Ngay cả khi gán `h_i = 0` (`Zero-100%`), thành phần bias / chuẩn hóa `LayerNorm` / `RMSNorm` + tương tác `RoPE` tạo ra một đóng góp trung bình dương `w̄_0 > 0` trên mỗi visual key. Khi số lượng `K = |V|` tăng lên `25,000`, tổng `K · w̄_0` áp đảo hoàn toàn `Z_text` (vốn chỉ có vài chục đến vài trăm token sinh ra). Cơ chế `IVSB` của `Sparrow` chỉ làm giảm `w̄` nên dời ngưỡng gãy `K_crit` từ `~1,000` lên `~3,000` — vượt qua `3,000` vẫn sụp theo đúng quy luật `K · w̄ >> Z_text`.

![F2 · Zero-Key Positional Sink và Nghịch lý Depth-Amplified Collapse](figures/F2_zero_key_sink_and_depth_amplification.png)

### 1.3. Câu chuyện & Nhánh Đề Xuất A1 (từ Hiệu ứng 1 & 2)

> **Câu chuyện mở đầu bài báo:** Các phương pháp Long-Video Speculative Decoding hiện tại chọn hai cực sai lầm: giữ/tỉa `%` visual token (sẽ gãy theo định luật `K = r·L` khi video kéo dài) hoặc cắt bỏ `100%` visual (`Cut-0%`, làm mất thông tin ở video ngắn `400–3K` và đầu câu). Nguyên nhân sâu xa không nằm ở giá trị feature thị giác mà nằm ở **sự phình to tuyến tính của mẫu số Softmax theo số key `K`**.

**Hai cơ chế đề xuất trực tiếp (có thể test nhanh không cần huấn luyện lớn):**
1. **Constant-Budget `O(1)` Visual Memory (`K_const ≤ 64–128 << K_crit`):** Dùng một tầng Perceiver / Cross-Attention Pooler nhẹ (hoặc Adaptive Spatio-Temporal Token Merging) để nén toàn bộ `H[V]` dài `400–100,000` tokens về đúng **`K_const` latent slots cố định** (ví dụ `64` hoặc `128` slots, dưới xa ngưỡng `K_crit`). Kết quả: Draft KV cache và độ trễ Draft trở thành **`O(1)` bất biến theo độ dài video**, không bao giờ kích hoạt Positional Sink.
2. **Decoupled Visual Cross-Attention hoặc Log-Count Softmax Debiasing:**
   - *Decoupled Cross-Attention:* Tách riêng attention cho text prefix (`Z_text`) và attention cho visual (`Z_vis`), cộng lại qua cổng học được `g ∈ [0, 1]`. Khi tách mẫu số, visual không bao giờ bóp nghẹt `Z_text`.
   - *Log-Count Softmax Debiasing (Zero-parameter hoặc 1 scalar α):* Trong logits attention tới visual keys `s_i`, trừ đi lượng bù **`α · log(K / K_0)`** (trong đó `K` là số visual keys hiện có trong Draft KV, `K_0 ≈ 400`). Về toán học, `∑_{i=1..K} exp(s_i - log(K/K_0)) = (K_0 / K) · ∑ exp(s_i)`, giữ tổng trọng số visual ở mức hằng số tương đương video `400` tokens bất chấp `K = 25K` hay `100K`!

---

## Phần 2 · Giải Mã Kênh Truyền Thị Giác (Hiệu Ứng 3 & 4)

### 2.1. Hiệu ứng 3: Bất đối xứng kênh `H[T] >> H[V]` & *Pre-nominal Visual Anchoring*

**Quan sát thực nghiệm:** Nếu giảm hoặc nén `H[V]` xuống `O(1)` trong Drafter, liệu mô hình có bị "mù" khi sinh các từ miêu tả vật thể/hành động? Bộ 3 chứng cứ độc lập chứng minh **Target Text Hidden States `H[T]` đã đóng vai trò là kênh truyền tải thị giác chủ đạo**:

| Kiểm định nhân quả / Thực nghiệm | Thiết lập & Quy mô | Kết quả cốt lõi | Ý nghĩa cơ chế |
|---|---|---|---|
| **1. Can thiệp nhân quả `G/A/N`** *(Audit 09/11, sai số pre-visual = `0.000`)* | `12` video 3K (`1,053` blocks/nhánh); giữ nguyên `H_G[V]` nhưng thay `H_G[T] → H_A[T]` (Target mù video) | `G Full = 1.390 → A Full = 0.939` (**`-32.4%`**); `Primary Interaction I = -0.0331 [-0.080, +0.022]` | Giữ `100% H_G[V]` thật **không cứu được** khi `H[T]` thiếu tín hiệu video; còn `N` (nhiễu L2) chỉ giảm nhẹ (`1.310`). |
| **2. Target L18 Grounding Audit** *(1,200 tokens, 25 video)* | Tách theo phân vị chú ý L18 (`p50=1.11`, `p75=1.51`, `p90=1.97`) + phân tích ngữ nghĩa | Top 25% Heavy: `Cut = 67.0% > Full = 60.7%` (**`+6.33%`**, CI `[+1.33%, +11.00%]`). Riêng **Content Words (53%)**: `Cut = 58.3% > Full = 40.6%` (**`+17.7%`**). | Ngay tại những từ đòi hỏi nhìn video rõ nhất (`'dirt bike'`, `'butterfly stroke'`, `'hammer'`), `H[T]` đủ gánh và `Cut` tránh được nhiễu Softmax của `Full`. |
| **3. Đối xứng ngược `EXP2` vs `EXP3`** *(`VDC-100`, `49,848` vs `11,409` records)* | Ghép cặp cùng `anchor`: cắt visual (`EXP2`) vs cắt lịch sử text `H[T]` (`EXP3`: `RECENT8..128`) | Cắt visual ở `13K–25K` **tăng** `τ` (`+0.13..+0.27`); nhưng cắt text `H[T]` **luôn giảm** `τ` ở mọi budget (`RECENT128`: `-0.06..-0.18`; `RECENT8`: `-0.18..-0.42`). | Drafter cần **100% lịch sử `H[T]`**, không được cắt text cache để nhường chỗ cho visual cache! |

**Ví dụ cụ thể về cơ chế *Pre-nominal Visual Anchoring* (từ dữ liệu thật trong Báo cáo 17):**
Khi trích xuất Top 25% token hút attention thị giác mạnh nhất tại Target Layer 18, bên cạnh 53% thực từ (`'swims'`, `'butterfly stroke'`, `'hammer'`, `'underwater'`), có tới **47% lại là hư từ** (`'a'` xuất hiện 59 lần ở Heavy/Ultra, `'In'`, `'with'`, `'an'`). Xét câu thực tế từ tập mẫu:

> `"... watching two men [In] a [gym] throw [a] [hammer] into [a] [cage] ..."`

Tại vị trí mạo từ `[a]` trước `[hammer]`, để chọn đúng `'a'` (số ít) thay vì `'the'` hay `'two'`, **chính Target Model đã dồn attention L18 vào video ngay tại hư từ đệm**, nén đặc trưng của `'hammer'` vào text hidden state `h_t` trước khi phát ra danh từ. Do đó khi Drafter đọc `h_t` của Target, nó đã nhận sẵn "gói thông tin thị giác" được Target giải mã sẵn.

### 2.2. Hiệu ứng 4: Phổ Attention L18 phân tán (*Diffuse*) & Nghịch lý `2.6%` Thực từ vs `20.2%` Liên từ

**Quan sát thực nghiệm:**
1. **Không tồn tại 1–5% Hotspot để Pruning động:** Phân tích phân bố chú ý tại `Retrieval Core Layer 18` cho thấy Top-1% visual tokens chỉ chiếm **`2.48%`** tổng mass, Top-10% chỉ chiếm **`18.66%`**, và phải lấy tới Top-50% mới gom được **`66.52%`** mass. Vì tín hiệu thị giác trải rộng toàn cục, các thuật toán chọn KV động dựa trên attention score như `M0 (FastKV)`, `M1 (DFlash-MQ)`, `M2 (SnapKV)`, `M3 (RocketKV)`, `M5 (Deep Sink)` đều thất bại (tốn thêm `7.6–8.3 ms/decode` ở `N=50`, `25 ms/step` trong `EXP2` VDC-100, hoặc OOM ở 13K mà không vượt được `temporal_spatial` tĩnh chỉ mất `0.64–2.73 ms`).
2. **Nghịch lý tần suất cấp Token (`18,991` vị trí & `27,340` vòng trên `MSD-7B`):** Bóc tách tỷ lệ chấp nhận từng từ cho thấy một sự đánh đổi cực đoan:

| Phân nhóm Token | Ví dụ thực tế từ CSV gốc (`acc_100` vs `acc_0`) | `Full-100%` | `Cut-0%` | Chênh lệch (`Cut − Full`) | Tỷ trọng xuất hiện |
|---|---|---:|---:|---:|---|
| **Thực từ thị giác** | `' standing'` (`221/233` vs `156/225`), `' clock'` (`265/270` vs `210/256`), `' person'` (`87.3%` vs `80.9%`), `' background'` (`92.9%` vs `89.4%`) | **87.3% – 98.2%** | 69.3% – 89.4% | **-25.5 đến -3.5 pp** *(Full thắng!)* | **~2.6%** tổng output |
| **Liên từ & Rẽ nhánh** | `' and'` (`78/1156` vs `928/1148`), `' then'` (`33/247` vs `180/249`), `' on'` (`22/101` vs `86/87`), `','` (`22.8%` vs `73.7%`), `' of'` (`27.2%` vs `77.9%`) | **6.75% – 27.2%** | **72.3% – 98.9%** | **+50.6 đến +77.1 pp** *(Full sụp!)* | **>20.2%** tổng output |
| **Mở câu & Khung câu** | `'The'` đầu bài (`9/56` vs `52/56`), `' The'` sau dấu `.` (`24/591` vs `253/600`), `' scene'` (`25.9%` vs `84.4%`), `' video'` (`38.2%` vs `69.8%`) | **4.06% – 38.2%** | **42.2% – 92.9%** | **+31.7 đến +76.8 pp** | Nhóm `Hard` đầu câu |
| **Cụm cố định** | `' variety'` (`99.7%`), `' objects'` (`99.0%`), `' followed'` (`98.5%`) | 92.9% – 99.7% | 91.8% – 98.5% | ~0 pp | ~39% (`EASY`) |

![F3 · Kênh Text States H[T] và Phổ Attention Phân Tán L18](figures/F3_text_channel_ht_and_diffuse_l18.png)

![F4 · Nghịch lý cấp Token 2.6% Thực từ vs 20.2% Liên từ và 4 Hạng mục Vòng Draft](figures/F4_token_roles_2_6_vs_20_2_paradox.png)

### 2.3. Câu chuyện & Nhánh Đề Xuất A2 (từ Hiệu ứng 3 & 4)

> **Hệ quả trực tiếp cho thiết kế:**
> 1. Vì Target Attention L18 mang tính **phân tán (diffuse)**, **Compression/Pooling toàn cục** (nén toàn khung hình/clip vào ít vector) về mặt nguyên lý vượt trội hơn **Selection/Pruning** (chỉ giữ `10%` patch và vứt bỏ `90%` patch còn lại).
> 2. Vì **100% lịch sử `H[T]`** là mạch dẫn chính (`DFlash Sparrow-E2` đọc text tầng cao `[26, 28, 30, 32, 34]` đạt `τ = 3.364` khi Cut + G63, cao hơn `Balanced 3.234`), kiến trúc lý tưởng cho Drafter là **High-Layer Text Backbone (`100% H[T]`) + `O(1)` Global Compressed Visual Memory**. Ở video ngắn nó giữ nguyên ưu thế `Full` trên nhóm thực từ `2.6%` (`standing`, `clock`); ở video dài `25K–100K` nó hoàn toàn bảo vệ nhóm `>20.2%` liên từ/mở câu (`' and'`, `' The'`, `','`).

---

## Phần 3 · Phá Trần Acceptance Bằng Cây Có Điều Kiện (Hiệu Ứng 5)

### 3.1. Hiệu ứng 5: *Slot-1 Hazard*, *Hidden Top-K Recall* (`90.1%`), Hiệp đồng *VisualCut × Tree* & Trần `3.39 vs 3.92+`

**Quan sát thực nghiệm (3 lớp bằng chứng ghép khít):**

1. **Lãng phí cực lớn ở Block phẳng (`Linear-16`):** Qua `17,998` vòng draft trên `DFlash Balanced`, số vòng được Target chấp nhận trọn `15/15` tokens là **`0 / 17,998` (`0.00%`)**! Hơn **`75%`** số block bị từ chối ngay tại **Slot 1–2** (`33.8%–49.2%` gãy ngay tại Slot 1 ở chế độ sinh tự do `25K`), và xác suất sống sót (*Survival*) rơi về gần `0` từ Slot `8–10`.
2. **Năng lực Top-K ẩn cực cao & Đòn bẩy `GLANCE`:** Dù Top-1 tại Slot 1 chỉ đúng `66.2%`, ngay trong cùng ma trận logit 1 lượt của DFlash, **`Recall@2 = 79.8%` và `Recall@5 = 90.1%`**. Khi thay kiểm chứng tuyến tính bằng cây `GLANCE N=63`, `Slot-1 Hazard` rơi mạnh **`4–5×`** xuống còn **`6.4%–9.6%`**, đẩy `τ_effective` tại `25K` từ `2.25 → 3.39` (`+1.14` tokens) với đúng **1 lượt forward** (`0.37–0.41s`).
3. **Hiệp đồng siêu cộng (*Super-additive Synergy*) giữa `VisualCut` và `Tree`:** Lợi ích của `VisualCut / V10%` **lớn hơn khi ghép với cây** so với khi chạy block tuyến tính, vì giảm visual sink làm sạch đồng thời cả ứng viên **Top-2..Top-5** tại Slot 1–2 mà chỉ cấu trúc cây mới thu hoạch được:
   - `V10% Self-Distill` vs `F0 Full` ở `25K`: Linear `Base_16` chỉ hơn `+0.116` (`2.317 vs 2.201`), nhưng khi gắn cây `DDTree-N12` khoảng cách giãn thành **`+0.169`** (`2.916 vs 2.747`).
   - `DFlash Sparrow-Smatched` (`Cut − Full` ở `25K`): Linear chỉ tăng `+0.493` (`1.752 → 2.245`), nhưng `GLANCE N=30` nhảy **`+0.634`** và `GLANCE N=63` nhảy **`+0.715`** (`2.660 → 3.386`).
   - `DFlash Sparrow-E2` (`Cut − Full` ở `25K`): Linear tăng `+0.153`, nhưng `GLANCE N=63` tăng **`+0.202`** (`3.169 → 3.364`).
4. **Trần cấu trúc `3.39` vs `3.92+`:** Dù đã gắn cây lớn nhất (`GLANCE N=63`), mọi checkpoint DFlash hiện có tại `25K` vẫn bị kẹt dưới trần **`τ_eff = 3.386`** (`Smatched Cut G63`), trong khi **`MSD-d3 Cut` đạt `3.608`** và **`MSD-d5 Cut` đạt `3.924`** (`+0.54` tokens cao hơn DFlash!).

**Tại sao DFlash bị kẹt ở trần `3.39` trong khi AR-5L đạt `3.924`?**
DFlash dự đoán phân phối **độc lập biên (factorized marginal)** tại mọi slot `k = 1..15` chỉ điều kiện trên `anchor`: `P(x_k | anchor)`. Do đó, trên cây `GLANCE` có `63` nút:
- Nếu tại Slot 1 có `4` ứng viên cạnh tranh (`' a'`, `' the'`, `' two'`, `' an'`), phân phối ở Slot 2 của DFlash **giống hệt nhau cho cả 4 nhánh** — nó không biết nhánh con đang đi qua `' two'` (cần danh từ số nhiều `'men'`) hay đi qua `' a'` (cần danh từ số ít `'man'`).
- Kết quả là cây của `DFlash + GLANCE` chỉ mạnh ở Depth 1–2 (diệt Slot-1 Hazard xuống `6.4%–9.6%`) rồi nhanh chóng cụt ở Depth 3–5 vì thiếu **phụ thuộc có điều kiện theo nhánh (*branch-conditional dependency*)**.

![F5 · Slot-1 Hazard, Recall@K, Hiệp đồng VisualCut x Tree và Trần 3.39 vs 3.92+](figures/F5_slot_hazard_recall_and_tree_synergy.png)

### 3.2. Câu chuyện & Nhánh Đề Xuất B (từ Hiệu ứng 5)

> **Tại sao `TF2_refine` / `LT1_refine` cũ thất bại nhưng hướng cây có điều kiện lại cực kỳ hứa hẹn?**
> Trong thử nghiệm ngày 22/11, `TF2_refine` chạy Pass 1 → khóa một prefix tuyến tính → chạy Pass 2 trên **đúng 1 nhánh duy nhất** nên không chữa được lỗi Slot 1–2 (lỗi đã xảy ra ngay từ đầu!), lại tốn `1.7×` thời gian draft và giảm `τ` (`-0.09` đến `-0.19`).

**Hai cải tiến trọng tâm của Nhánh B để phá trần `3.39 → 4.0+`:**
1. **Tree-Native Training Objective:** Hiện tại tất cả checkpoint `DFlash` được train bằng Linear Block Cross-Entropy (`gamma = 7.0`, chỉ thưởng Top-1 trên chuỗi thẳng). Cần huấn luyện lại phần head/diffusion với hàm mất mát **Top-K / Expected Tree Acceptance** (ví dụ: soft-label / multi-candidate margin hoặc loss ưu tiên cao cả Top-2..Top-5 ở các slot đầu `k=1..3` nơi cây phân nhánh mạnh nhất).
2. **2-Stage Conditioned Parallel Tree Expansion (Mở rộng cây 2 pha song song theo lô):**
   - **Pha 1 (1 forward, batch = 1):** DFlash xuất phân phối cho Slot `1..2`, trích xuất **`M` nhánh gốc có xác suất cao nhất** (ví dụ `M = 4..8` nhánh ở depth 1–2, tận dụng `Recall@5 = 90.1%`).
   - **Pha 2 (1 forward song song, batch = `M` nhánh, dùng chung `O(1)` Draft KV cache):** Nối token của mỗi nhánh sống vào đầu block và chạy **song song 1 lượt duy nhất cho cả `M` nhánh** để sinh phân phối **có điều kiện thực sự** cho Depth `2..6`! Tổng số forward của Drafter vẫn chỉ là **2 lần** (ít hơn hẳn `5` bước tuần tự của `MSD-d5`!), không lặp lại sai lầm 1-nhánh của `TF2_refine`, nhưng khôi phục toàn bộ phụ thuộc ngữ pháp giữa `' two' → ' men'` vs `' a' → ' man'`.

---

## Phần 4 · Đòn Bẩy Phần Cứng & Cây Động Phi Dừng (Hiệu Ứng 6 & 7)

### 4.1. Hiệu ứng 6: Đảo chiều kinh tế phần cứng ở `25K` (*Memory-Bound Verify* vs *Draft*) & Bẫy Amdahl `78%`

**Quan sát thực nghiệm trên cùng GPU `NVIDIA L4` (`vdflash_fa`, `25K`):**

| Mô hình & Cấu hình (`L4 25K FA`) | `τ_eff` | `Draft` (s) | `Verify` (s) | `Verify / Decode` | `DSR` (Decode Speedup) | `ESR` (E2E Speedup) | Draft KV (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`DFlash Smatched Cut (G63)`** | **3.386** | **0.37** | **2.85** | **88.5%** | **1.78×** | **1.143×** | `0.54` |
| **`DFlash V10% Full (G63)`** | 3.334 | 0.41 | 2.90 | 87.6% | **1.73×** | **1.135×** | `72.84` |
| **`DFlash E2 Cut (G63)`** | **3.364** | **0.38** | **2.86** | **88.3%** | **1.77×** | **1.139×** | `0.53` |
| **`Sparrow-Paper Cut (Max30)`** | 3.232 | 0.77 | 2.84 | 78.7% | 1.52× | 1.104× | `1.32` |
| **`Sparrow-Paper Full (Max30)`** | 2.123 | 1.93 | 4.36 | 69.3% | 0.88× | 0.962× | `194.13` |
| **`MSD-d1 Cut (Max59)`** | 3.384 | 1.50 | 2.73 | 64.5% | 1.31× | 1.069× | `0.17` |
| **`MSD-d1 Full (Max59)`** | 1.555 | 4.24 | 5.92 | 58.3% | 0.54× | 0.809× | `24.27` |

**Hai quy luật phần cứng quyết định hướng tối ưu:**
1. **Verify chiếm `88%` thời gian Decode và đang bị Memory-Bandwidth Bound:** Khi đã chuyển sang `vdflash_fa` ở `25K` (`RTX 3090`), một bước AR đơn (`Q=1`) tốn `18.2 ms` chủ yếu để đọc `25K` KV cache từ VRAM. Nhưng verify song song `Q = 4.6` (`TF1_conf`), `Q = 9.0` (`N8`), `Q = 13.0` (`N12`), và `Q = 15.2` (`Base_16`) chỉ tốn lần lượt **`28.9 ms` → `29.2 ms` → `29.4 ms` → `30.5 ms`**! Tăng gấp `3×` số token kiểm chứng chỉ làm độ trễ mỗi vòng verify tăng thêm **`+1.6 ms` (`+5.5%`)**. Điều này mở ra **"vùng miễn phí tính toán" (free roofline headroom)** để verify các cây lớn hơn (`N = 63..96` nút) miễn là cây đó đẩy được `τ_eff` lên `3.9–4.3` nhằm cắt giảm mạnh số vòng `Verify`.
2. **Trần Amdahl của Prefill (`78%` tổng thời gian ở `128` output tokens):** Trên `RTX 3090` ở `25K` (`max_new_tokens=128`), riêng `Prefill` đã tốn `7.77s` / `9.95s` (`78%`), nên dù `DSR = 1.78×`, `ESR` chỉ hiện `~1.14×`. Nhưng khi kéo dài câu trả lời sang **`256–512+` tokens** (Video Dense Captioning / Video-CoT) hoặc **Multi-Turn Long-Video QA** (tái sử dụng cùng `25K` Target KV cache qua `4–8` lượt hỏi đáp), tỷ trọng Prefill giảm còn `<20%–35%` và **`ESR` tiệm cận trực tiếp `DSR` (`1.6×–1.9×`)**.

![F6 · Đảo chiều kinh tế phần cứng 25K: Verify = 88% Decode, Memory-Bound Roofline và Amdahl](figures/F6_hardware_verify_roofline_and_amdahl.png)

### 4.2. Hiệu ứng 7: Tính phi dừng theo *Vị trí Output (`anchor`)* & *Độ bất định Target (`margin/entropy`)*

**Quan sát thực nghiệm:**
- **Biến thiên `2.5×` dọc theo chiều dài câu trả lời:** Trên `VDC-100 EXP2/EXP3`, acceptance tăng liên tục từ **`~1.0–1.45`** ở đầu câu (`anchor < 20`) lên **`~1.5–1.9`** ở giữa (`30–140`) và đạt đỉnh **`~2.9–3.3`** ở cuối câu (`anchor 240–252`). Trên `MSD-7B` (`msd_iteration_milestones.csv`), `21.5%` vòng `Hard` tập trung ở `0–10%` đầu bài: tại `Iter 0 → 1 → 2`, `Full-100%` chỉ đạt **`0.18 → 0.00 → 0.26`**, trong khi `Cut-0%` đạt **`2.78 → 2.70 → 2.68`**.
- **Biến thiên `5.4×` theo độ bất định của Target (`Entropy` & `Top1−Top2 Margin`):** Chia decile theo `top1–top2 margin` của Target tại anchor cho thấy acceptance trải dài từ **`0.57` (khó nhất)** đến **`3.03` (dễ nhất)** trên `MSD` (`5.3×`), và **`0.63 → 2.66`** trên `Sparrow` (`4.2×`).

![F7 · Động lực phi dừng theo Anchor (2.5×) và Target Margin (5.4×)](figures/F7_nonstationary_anchor_and_entropy.png)

### 4.3. Câu chuyện & Nhánh Đề Xuất C (từ Hiệu ứng 6 & 7)

> **Vì sao `Block-Level MLP Router` cũ thất bại (Utility `1.246 < 1.276`), nhưng *Margin-Adaptive Tree Shaping* lại khả thi với `0` tham số?**
> Router cũ cố đoán xem nên giữ `0% / 10% / 100%` visual trên một **block tuyến tính cố định**, nơi dư địa Oracle giữa `0%` và `100%` chỉ là `+0.08..+0.19` tokens. Ngược lại, trong dựng cây trên nền `vdflash_fa` memory-bound, **tổng ngân sách nút `N` có thể giữ gần cố định (ví dụ `N=63`) nhưng hình dạng cây cần biến thiên theo độ bất định**:

1. **Margin-Adaptive Tree Shaping (`0` tham số, `0 ms` overhead):** Tại mỗi vòng verify, Target bắt buộc trả về logits của bonus token (anchor cho vòng tiếp theo). Lấy trực tiếp **`m = p_top1 − p_top2`** của bonus token này để tự động đổi cấu trúc cây trong `GLANCE` / `2-Stage Tree`:
   - **Khi `m` nhỏ / đầu câu / ngay sau dấu chấm `.` (rủi ro Slot-1 cao):** Dồn ngân sách cây vào **bề rộng ở Depth 1–2** (cây **Rộng–Nông**, ví dụ top-8 ở Depth 1, cắt sâu ở Depth 4+) để diệt `Slot-1 Hazard`.
   - **Khi `m` lớn / cuối câu (chuỗi dễ đoán, `τ > 3`):** Dồn ngân sách cây vào **chiều sâu ở Depth 3–8** (cây **Sâu–Hẹp**, ví dụ top-2 ở Depth 1, kéo sâu tới Depth 8–10) để ăn dài chuỗi một lần mà **vẫn chỉ tốn ~30 ms verify**!
2. **Selective 2-Stage Trigger (chỉ bật Pha 2 khi có lợi):** Dùng chính `m` (và xác suất nhánh gốc Pha 1) để chỉ kích hoạt Pha 2 ở các vòng có cơ hội ăn sâu (tiết kiệm chi phí Draft trên những vòng quá dễ hoặc quá bế tắc).

---

## Phần 5 · Chiến Lược Đóng Gói Bài Báo & Lộ Trình Kiểm Chứng

![F8 · So sánh 3 nhánh độc lập và Kiến trúc thống nhất](figures/F8_three_proposals_and_unified_architecture.png)

### 5.1. Ma trận đối chiếu 3 nhánh độc lập vs 1 hệ thống thống nhất

| Tiêu chí so sánh | **Nhánh A** *(O(1) Visual Memory / Log-Count Bias)* | **Nhánh B** *(2-Stage Conditioned Tree-Native)* | **Nhánh C** *(Margin-Adaptive FlashVerify + Long-Output)* | **Hệ thống Thống nhất (`A + B + C`)** |
|---|---|---|---|---|
| **Hiệu ứng gốc khai thác** | E1 (`K=r·L`), E2 (`Zero-Key Sink`), E3 (`H[T]`), E4 (`Diffuse L18`) | E5 (`Slot-1 Hazard`, `R@5=90.1%`, trần `3.39 vs 3.92+`) | E6 (`Verify 88%`, roofline), E7 (`Anchor 2.5×`, `Margin 5.4×`) | Toàn bộ E1 → E7, mỗi module khớp đúng 1 nút thắt |
| **Điểm mới học thuật** | Phá vỡ định luật sụp đổ theo `K_crit` ở long video (`400 → 100K+`) | Phá trần độc lập biên của Block Diffusion bằng 2-Pass có điều kiện | Biến roofline memory-bound + margin miễn phí thành tốc độ thực | Kiến trúc Long-Video Speculative Decoding hoàn chỉnh |
| **Độ phức tạp triển khai** | Trung bình (training `O(1)` pooler/cross-attn; Log-Bias test trong 1 ngày) | Trung bình–Cao (loss Tree-Native + 2-stage batch kernel) | Thấp (`0` tham số cho Router + eval script mới) | Gắn ghép từng bước theo mô-đun |
| **Rủi ro chính cần kiểm soát** | Mất chi tiết fine-grained trên tác vụ đếm/temporal nếu nén `K` quá nhỏ | Nếu Pha 2 tốn >0.3s sẽ ăn mất lợi ích cắt vòng Verify | Amdahl 78% Prefill nếu chỉ báo cáo caption ngắn `128` tokens | Phải tách ablation rõ đóng góp từng mảnh (`A`, `B`, `C`) |

### 5.2. Checklist Phản Biện Reviewer (bắt buộc xử lý trong thiết kế thực nghiệm)

1. **Vượt qua trần Amdahl `78%` Prefill ở `25K`:** Ngoài `VDC-50 (128 tok)`, bắt buộc chạy thêm **2 kịch bản chuẩn Long-Video thực tế**:
   - *Long-Output Dense Video Description / Video-CoT (`max_new_tokens = 256–512`)* để chứng minh `E2E Speedup` tiệm cận `Decode Speedup`.
   - *Multi-Turn Long-Video QA (`4–8` lượt hỏi liên tiếp trên cùng video `25K–50K`)* nơi Prefill chỉ chạy `1` lần đầu, giúp `E2E Speedup` đạt `1.5×–1.9×`.
2. **Kiểm định bảo toàn grounding thị giác thật (khác với `VDC-50` dễ đoán):** Giữ nguyên khuyến nghị trong [BAO_CAO_TONG_HOP §7.3](file:///home/hust/Phuc/VDFlash/markdown/Tong_Hop_Thuc_Nghiem_PreMethod_20261126/BAO_CAO_TONG_HOP_THUC_NGHIEM_VA_INSIGHTS.md#L748-L753) — kiểm tra `VideoMME` / `LongVideoBench` / `VidHalluc` / `VideoChair` với `Exact/Task Metric Parity` và biên không thua kém `Δ ≥ -0.05`.
3. **Chống ghép trick (*Ablation sạch*):** Luôn tách 4 nấc trên **cùng Target & cùng GPU**:
   - `Baseline`: `DFlash Full + Linear-16` (`SDPA` vs `vdflash_fa`)
   - `+ Nhánh A`: `O(1) Visual Memory / Log-Bias` (so với `Ret-10%` ở cả `25K` lẫn **`50K–64K`**!)
   - `+ Nhánh B`: `2-Stage Conditioned Tree` (so với `GLANCE N=63` 1-pass trên `τ_eff` & `Verify rounds`)
   - `+ Nhánh C`: `Margin-Adaptive Tree Shaping` (so với cây hình dạng tĩnh ở cùng `N` nút).

### 5.3. Lộ trình kiểm chứng rẻ nhất trước khi train lớn (Rung 0 → Rung 2)

| Rung kiểm chứng | Thời gian & Chi phí GPU | Thí nghiệm cụ thể | Tiêu chí Go / No-Go |
|---|---|---|---|
| **Rung 0 (Training-Free, ~2–3h)** | `1` GPU (`L4` hoặc `RTX 3090`), không train | 1) Test **Log-Count Softmax Debiasing** (`s_i - α·log(K/400)`) trên `Sparrow-Paper` & `MSD-d5` ở `13K–25K`.<br>2) Test **Margin-Adaptive Tree Shaping** trên `DFlash + GLANCE N=63` tại `25K` (`0` param). | Log-Bias cứu `MSD-d5 Full 25K` từ `1.27 → >2.5`; Margin Shaping nâng `DFlash G63` thêm `≥ +0.10..+0.20 τ`. |
| **Rung 1 (Simulation / Oracle, ~3–4h)** | `1` GPU, dùng checkpoint `DFlash Smatched/Bal` sẵn có | Chạy **2-Stage Conditioned Tree** bản prototype lúc inference: Pass 1 lấy Top-`M` nhánh Slot 1 (`M=4..6`), Pass 2 chạy batch `M` forward tiếp theo để dựng cây Depth `2..6`, đo `τ_eff` và `Draft + Verify time` ở `25K` `vdflash_fa`. | `τ_eff` ở `25K` vượt trần `3.39` lên `≥ 3.7–3.9` và tổng `(Draft + Verify)` giảm ít nhất `10%` so với `1-pass G63`. |
| **Rung 2 (Train nhẹ & Stress-Test 50K+)** | `4×B200` (hoặc `2×3090`), train nhẹ vài giờ | Train **`O(1)` Visual Memory (`K=64/128`) + High-Layer `H[T]`** kết hợp **Tree-Native Loss**; stress-test từ **`400 → 25K → 50K+`** và **Multi-Turn Video QA**. | Không sụp tại `50K+` (`τ_eff` giảm `<10%` so với `3K`, vượt hẳn `Ret-10%` ở `50K+`), `DSR ≥ 2.0×`, `E2E Multi-Turn ≥ 1.6×`. |

---

## Phụ Lục Nguồn Dữ Liệu & Tái Lập

- **Script tái lập báo cáo & 9 bộ hình vẽ:** [`scripts/build_research_story_longvideo_report.py`](../../scripts/build_research_story_longvideo_report.py)
- **4 Bảng CSV trích xuất (`tables/`):** [`data_collapse_k_law.csv`](tables/data_collapse_k_law.csv) · [`zero_key_sink_decomposition.csv`](tables/zero_key_sink_decomposition.csv) · [`hardware_l4_verify_breakdown.csv`](tables/hardware_l4_verify_breakdown.csv) · [`effects_to_proposals_matrix.csv`](tables/effects_to_proposals_matrix.csv)
- **9 Bộ hình 300 DPI + PDF vector (`figures/`):** `F0` (Bản đồ tổng thể) · `F1` (Data-Collapse `K = r·L` + Rung 1) · `F2` (Zero-Key Sink & Depth Collapse) · `F3` (`H[T] >> H[V]` & L18 Diffuse Pareto) · `F4` (Nghịch lý Token `2.6%` vs `20.2%`) · `F5` (Slot-1 Hazard, `R@5`, Synergy & Trần `3.39 vs 3.92+`) · `F6` (L4 Verify 88%, Roofline & Amdahl) · `F7` (Anchor `2.5×` & Margin `5.4×`) · `F8` (So sánh 3 nhánh & Kiến trúc thống nhất).
- **Kho tài liệu nguồn đã đối soát:** [Siêu tổng hợp 7 checkpoints](../Sieu_tonghop_danhgia_checkpoints/README.md) · [Siêu tổng hợp MSD 1/3/5 layers](../Sieu_tonghop_MSD_1_3_5_layers/README.md) · [Báo cáo tổng hợp Pre-Method](../Tong_Hop_Thuc_Nghiem_PreMethod_20261126/BAO_CAO_TONG_HOP_THUC_NGHIEM_VA_INSIGHTS.md) · [VDC100 MSD vs Sparrow](../12_12_26/DFlash_VDC100_Summary.md) · [Token-Level Grounding L18](../Visualcut_retention_report/raw_reports/17_Comprehensive_Token_Level_Visual_Grounding_Analysis.md) · [Training-Free & Light-Training `vdflash_fa`](../DFlash_Visual10_TrainingFree_LightTraining_20261122/bao_cao_thu_nghiem_cai_tien_training_free_va_light_training.md).
