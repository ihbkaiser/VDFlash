# Draft Ý Tưởng Paper: *Two Interfaces, One Bottleneck*

> **Trạng thái tài liệu:** Bản nháp cấu trúc & lập luận chi tiết để đọc duyệt, chỉnh sửa và chốt thực nghiệm Method.
> **Nguồn số liệu:** Toàn bộ số liệu định lượng trong tài liệu và hình vẽ được trích xuất nguyên vẹn từ 3 báo cáo đã chốt trong `markdown/21_12_26/`:
> - [Bao_cao_Hoan_thien_Insights_E1_E2_E3_E6.pdf](Bao_cao_Hoan_thien_Insights_E1_E2_E3_E6.pdf)
> - [Bao_cao_tong_hop_MSD_1_3_5_layers.pdf](Bao_cao_tong_hop_MSD_1_3_5_layers.pdf)
> - [Tree-Draft Block-Diffusion cho Long-Context VLM.pdf](Tree-Draft%20Block-Diffusion%20cho%20Long-Context%20VLM.pdf)
>
> **Hình vẽ tái lập được:** Mọi hình PNG (300 DPI) nằm trong `figures/` và được sinh từ [figures/generate_figures.py](figures/generate_figures.py). Có thể sửa nhãn/màu/số liệu trực tiếp trong script rồi chạy `python3 markdown/21_12_26/figures/generate_figures.py`.

---

## 0. Tổng Quan Câu Chuyện & Nguyên Lý Thống Nhất

### 0.1. Tiêu đề gợi ý (chọn theo venue)
- **Hướng ML Tổng quát (ICLR / ICML / NeurIPS):**
  *Two Interfaces, One Bottleneck: Diagnosing and Resolving Long-Context Collapse in Block-Diffusion Tree Speculative Decoding*
- **Hướng Thị giác / Đa phương thức (CVPR / ICCV):**
  *Context Dilution Meets Parallel Blindness: Length-Invariant Block-Diffusion Tree Decoding for Long-Video VLMs*

### 0.2. Nguyên lý thống nhất (Unifying Principle)
Mọi **One-Pass Block-Diffusion Tree Drafter** trên Long-Video VLM đều vận hành qua **đúng hai giao diện xác suất nối tiếp**:
1. **Giao diện 1 (`Context → Block`):** Cách drafter đọc ngữ cảnh thị giác dài (25K+ token) để sinh phân phối biên trong 1 lượt chạy.
2. **Giao diện 2 (`Block → Tree`):** Cách drafter biến các phân phối biên thành cây ứng viên trong giới hạn ngân sách xác minh của phần cứng.

**Điểm khóa liên kết hai giao diện:** Vị trí **Top-20% token nhạy thị giác ($d_t$)** chính là tâm chấn của cả hai giao diện:
- Ở **Giao diện 1**, cắt mù ảnh (`No-Visual`) phá hỏng đúng nhóm Top-20% $d_t$ (và làm đảo dấu tốc độ trên `DFlash-Bal`).
- Ở **Giao diện 2**, các vị trí neo thị giác giàu bất định chính là nơi cây phân phối biên độc lập sụp đổ mạnh nhất vì **Parallel Blindness** và ràng buộc **cây lồng nhau**.

![Teaser: Two Interfaces, One Bottleneck](figures/fig1_teaser_two_interfaces.png)
*Hình 1 (Teaser): Mạch lập luận xuyên suốt từ sự thất bại của AR Drafter và Block-Diffusion ngây thơ ở 25K → Chẩn đoán 2 giao diện khóa nhau tại Top-20% $d_t$ → Thiết kế tối giản 2 mô-đun `M1 + M2` ánh xạ 1-1.*

### 0.3. Bản nháp Abstract (English — sẵn sàng chỉnh sửa)
> Speculative decoding for long-video vision-language models (VLMs) promises lossless acceleration, yet standard remedies—ratio-based visual compression, deeper autoregressive (AR) drafters, or naive one-pass block-diffusion trees—collapse at 25K+ visual tokens. In this paper, we argue that long-context video drafting is governed by two coupled probabilistic interfaces: **Context → Block** and **Block → Tree**. Through controlled causal interventions across architectures (AR MSD 1L/3L/5L and block-diffusion DFlash 3L), checkpoints, and scales (3B and 7B; 19,200+ MSD diagnostic cases plus RTX 3090 latency profiling), we establish three empirical laws on the Context → Block interface: **(1)** acceptance length $\tau$ collapses with **absolute visual token count $K$**, not retention ratio $r\%$ (phase transition at $N_{\text{vis}} \approx 150\text{--}600$); **(2)** the culprit is **depth-amplified softmax dilution by visual keys** rather than noisy values—on 3L/5L MSD, zeroing visual values rescues $\approx 0\%$ of lost $\tau$, whereas a pure logit bias $-\alpha\log(K/K_0)$ recovers **100%** of $\tau$ on full 25K context without dropping a single token; and **(3)** visual KV utility follows a **heavy-tail distribution ($d_t$)**: text-first allocation dominates globally, yet nearly all real visual KV benefit concentrates in the top 20% visually sensitive positions, explaining why blind visual removal reverses latency on `DFlash-Bal`. Fixing Context → Block lifts RTX 3090 speedup from `1.06×` to `1.58×` (`78×` lower draft KV read), but immediately exposes the **Block → Tree** ceiling: target verification consumes `85–89%` of decode time, GQA attention rooflines cap optimal tree size at `32–64` nodes, and independent block-diffusion marginals suffer a depth 2–5 accuracy cliff (`76.2% → 41.9%`) due to parallel blindness. Driven 1-to-1 by these laws, we design a minimal two-module method—**[MethodName]**: **(M1)** a length-invariant, $d_t$-aware bounded-$K$ context interface with layer-wise logit debiasing, and **(M2)** a parallel first-order parent-conditioned tree head bounded by the GQA roofline. *[Placeholder: final speedup numbers vs AR, Full, Ret 1%, No-Visual, and M1×M2 2×2 ablation results].*

---

## 1. Introduction & Cấu Trúc Đóng Góp

### 1.1. Ba ngộ nhận phổ biến cần lật đổ ngay đoạn mở đầu
1. *"Giữ một tỷ lệ cố định $r\%$ visual tokens (vd. 10%) là đủ chống sụp đổ khi video dài lên."* → **Sai.** Sụp đổ bám vào số lượng tuyệt đối $K$, không bám vào $r\%$.
2. *"Drafter nhiều tầng dự đoán tốt hơn, hoặc cắt sạch ảnh (`No-Visual`) luôn an toàn."* → **Sai cả hai.** Drafter sâu khuếch đại softmax dilution (sụp nặng nhất ở 25K Full); cắt mù ảnh đảo dấu tốc độ trên `DFlash-Bal` và đánh hỏng Top-20% $d_t$.
3. *"Cứ mở rộng cây trên bộ sinh 1 lượt (hoặc tinh chỉnh hình dạng cây / router động) là tiếp tục tăng tốc."* → **Sai.** Điểm gãy GQA khóa cây tối ưu về 32–64 nút; router cây động OOF cho `-0.006`; nút thắt thật là phụ thuộc nội khối (Parallel Blindness).

### 1.2. Bốn đóng góp chính (Contributions)
| # | Đóng góp | Loại | Trạng thái |
|---|---|---|---|
| **C1** | **Đối chứng nhân quả AR vs Block-Diffusion theo chiều sâu (1L/3L/5L)** chứng minh *Long-Context Draft Tax* và *Nghịch lý Chiều sâu* trên cùng Target 3B & cùng `DATA_CONTRACT` (19,200 ca). | Diagnosis | **ĐÃ CÓ ĐỦ** |
| **C2** | **Ba định luật của giao diện `Context → Block`**: Absolute-$K$ Scaling Law, Depth-Amplified Softmax Dilution (đẳng thức $V=0$ + kiểm chứng 7B + phục hồi 100% bằng logit debiasing), và Heavy-Tail $d_t$ Allocation Paradox. | Diagnosis | **ĐÃ CÓ ĐỦ** |
| **C3** | **Bóc tách giới hạn `Block → Tree` trên phần cứng thực** (RTX 3090 Verify 85–89%, đường hòa vốn $\tau_{\text{eff}} \ge 3.82$, GQA Roofline 32–64 nút, và 3 nhánh âm tính loại trừ mẹo cây hình học / nén tĩnh). | Diagnosis + Systems | **ĐÃ CÓ ĐỦ** |
| **C4** | **Kiến trúc tối giản 2 mô-đun (`M1 + M2`) ánh xạ 1-1 từ chẩn đoán** kèm ablation `2×2` chứng minh hai mô-đun là điều kiện cần và đủ của nhau để vượt đường hòa vốn mà vẫn bảo toàn Top-20% $d_t$. | Method | **CẦN CODE & TRAIN** |

---

## 2. Chẩn Đoán Nhân Quả (45% Trọng Lượng Paper — Đã Chốt Bằng Chứng)

### 2.1. Tại sao Long-Video VLM bắt buộc dùng One-Pass Block-Diffusion? (Đối chứng MSD 1L / 3L / 5L)
Phần này trả lời dứt điểm câu hỏi của reviewer: *"Tại sao không tiếp tục tối ưu drafter tự hồi quy (AR) nhiều tầng?"*

- **Thiết lập sạch:** `MSD-d1` (1L), `MSD-d3` (3L), `MSD-d5` (5L) dùng chung Target `Qwen2.5-VL-3B-Instruct`, chung `DATA_CONTRACT`, `1D-RoPE`, `epoch=40` (Shared-AR cho d3/d5 trên RTX 3090 / A4000).
- **Cái chết kép của AR Drafter nhiều tầng ở 25K:**
  1. **Long-Context Draft Tax $O(\gamma L)$:** Tại 25K `vdflash_fa` Full (RTX 3090), riêng bước Draft của `MSD-d3` tốn `6.15s` và `MSD-d5` tốn **`9.09s`** (gần bằng toàn bộ thời gian decode AR `10.11s`), kéo `ESR` tụt xuống `0.568×` (d3) / `0.491×` (d5). Draft KV cache phình tuyến tính `1 : 3 : 5` (`24.27 → 72.80 → 121.33 MiB`).
  2. **Nghịch lý Chiều sâu (Depth Paradox):** Thêm tầng giúp `400 Full` tăng (`3.273 → 3.703`) và `Cut` luôn dẫn đầu (`5L Cut = 4.451` @ 400, `3.924` @ 25K). Nhưng ở `25K Full`, chiều sâu lớn **sụp sâu hơn** (`25K/400`: `0.474×` ở 1L → `0.422×` ở 3L → `0.343×` ở 5L).
  3. **Bằng chứng cơ chế S3 (tại sao tầng sâu sụp nặng hơn):** Đặt `value = 0` (`Zero − Full`) cứu **65.7%** độ sụp trên 1L (`+1.184`), nhưng cứu **`~0%`** trên 3L (`-0.011`) và 5L (`+0.020`) — gần 100% hồi phục đến từ cắt bỏ key (`Cut − Zero = +2.394 / +2.635`). Lý do: Visual Mass tại 25K Zero vẫn ở mức **`82.2%` (3L) / `86.6%` (5L)** so với `54.3%` (1L).

![MSD Depth Paradox & Draft Tax](figures/fig2_msd_depth_paradox.png)
*Hình 2: Bằng chứng đối chứng MSD 1L/3L/5L chứng minh AR drafter nhiều tầng bị kẹt bởi Draft Tax (A) và nghịch lý chiều sâu khuếch đại softmax dilution qua key (B, C).*

> **Câu nối sang §2.2:** *Vì AR nhiều tầng tốn $O(\gamma L)$, ta buộc chuyển sang One-Pass Block-Diffusion (DFlash). Thế nhưng ngay cả DFlash + cây 63 nút ở Full 25K trên RTX 3090 vẫn chỉ đạt `1.06×` (Video-MME) / `1.22×` (VDC). Ta phải mổ xẻ Giao diện 1 (`Context → Block`).*

---

### 2.2. Giao diện 1 (`Context → Block`): Định luật Absolute-$K$ & Depth-Amplified Softmax Dilution

- **Định luật 1 — Absolute-$K$ Scaling Law (bác bỏ nén theo tỷ lệ $r\%$):**
  - Trên `Video-MME` ($N=100$, `DFlash-Smatched`), khi cố định $K$ (`K = 64, 256, 512, 2048`), mọi khoảng tin cậy 95% của độ trôi `Δτ(25K) − Δτ(3K)` đều cắt 0 (`+0.003` đến `+0.059`). Ngược lại, giữ tỷ lệ phần trăm `r%` (`Ret 1%, 5%, 10%, 25%, Full`) gây sụp đơn điệu (`-0.009` → `-0.037` → `-0.090` → `-0.179` → `-0.425`).
  - Khảo sát mật độ cao Rung 1 trên MSD xác nhận điểm chuyển pha không nằm ở một `%` cố định mà neo vào **`N_vis ≈ 150–600` visual tokens tuyệt đối**.
- **Định luật 2 — Depth-Amplified Softmax Dilution (bác bỏ giả thuyết "nhiễu nội dung $V$"):**
  - Trên **Full 25K**, chỉ cần cộng độ lệch âm **$\Delta b = -\alpha \log(K / K_0)$** ($K_0 = 400$) vào attention logit của visual keys — **không xóa bất kỳ một visual token nào** — `Video-MME` hồi phục từ **`0.945 → 1.596`** (vượt nhẹ `No-Vis = 1.593`), `VDC` hồi phục từ **`0.914 → 1.367`** (vs `No-Vis = 1.362`), trong khi tỷ trọng chú ý $p_V$ giảm mượt từ `63.7% → 1.7%`.
  - **Tổng quát hóa qua kiến trúc & quy mô 7B (`2×2` KV intervention, 12K, $M=20$):** Hiện tượng pha loãng thuần (`FM−FV0`) giữ nguyên trên cả `MSD-3B 5L` (`+0.583`) lẫn `MSD-7B 1L` (`+0.380`). Riêng đường lan truyền cache đa tầng (`MM−FM`) chỉ xuất hiện ở `5L` (`+0.445`) và **bằng `0.000` tuyệt đối trên `1L` (20/20 video)** — khóa chặt kết luận chiều sâu quyết định khuếch đại cache.

![Interface 1: Absolute-K & Logit Debiasing](figures/fig3_interface1_absolute_k_dilution.png)
*Hình 3: (A) Độ trôi `Δτ(25K)−Δτ(3K)` khẳng định quy luật $K$ tuyệt đối. (B) Phạt logit $-\alpha\log(K/K_0)$ phục hồi 100% $\tau$ không cần xóa token. (C) Kiểm chứng trên `MSD-3B (5L)` vs `MSD-7B (1L)`.*

---

### 2.3. Giao diện 1 (tiếp): Nghịch Lý Phân Bổ — Global Text-First vs Heavy-Tail $d_t$

Nếu chỉ đọc §2.2, phản xạ tự nhiên của reviewer sẽ là: *"Thế sao không bỏ luôn ảnh (`No-Visual`) như Sparrow?"* Phần này đóng chết cánh cửa đó bằng 3 bằng chứng:

1. **Ở mức trung bình, Text-First thắng áp đảo Visual-Heavy (cùng ngân sách 512):**
   - `VDC`: `1.345` vs `1.132` (`+0.214`); `Video-MME`: `1.578` vs `1.084` (`+0.494`, $p_{\text{holm}}=0.0005$), gần bằng `No-Visual` (`1.588`).
   - Lý do: $H[\text{Text}]$ đã mang sẵn tín hiệu video từ các tầng giữa của Target (chứng minh qua `Real−Swap = +0.111/+0.153`).
2. **Nhưng giá trị của visual KV thật mang phân bố đuôi nặng cực đoan ($d_t$):**
   - Khi đối chứng `Real 10% − Swap-V` ở 25K, **Top-20% vị trí nhạy thị giác ($d_t$ cao)** thu về `+0.198` (`Bal VDC`), `+0.112` (`Smatched VDC`), `+0.108` (`Bal VMME`), `+0.077` (`Smatched VMME`) — tất cả CI 95% dương chặt.
   - Ngược lại, **Bot-80% $d_t$** gần như bằng 0 trên `Video-MME` (`+0.006` và `-0.002`).
3. **Hệ quả thực tế: Cắt mù `No-Visual` gây đảo dấu tốc độ xuyên checkpoint:**
   - Trên `DFlash-Smatched` (`VDC 25K`), `No-Visual` (`11.21 ms/tok`) nhanh hơn `Full` (`13.92 ms/tok`).
   - **Trên `DFlash-Bal` (`VDC 25K`), kết quả đảo ngược:** `Full` (`11.62 ms/tok`, $\tau=3.373$) nhanh hơn `No-Visual` (`11.76 ms/tok`, $\tau=3.223$). Kết hợp với kết quả tài liệu (GLANCE giảm còn 80% trên DocVQA khi bỏ ảnh thô), **cắt mù `No-Visual` không an toàn làm chiến lược mặc định.**

![Law 3: Heavy-Tail Allocation Paradox](figures/fig4_interface1_allocation_paradox_dt.png)
*Hình 4: (A) Text-First thắng Visual-Heavy ở iso-budget 512. (B) Lợi ích visual KV thật tập trung ở Top-20% $d_t$. (C) Đảo dấu độ trễ thực tế trên `DFlash-Bal` khi cắt mù `No-Visual`.*

---

### 2.4. Giao diện 2 (`Block → Tree`): Trần Verify, Đường Hòa Vốn Roofline & *Why Naive Fixes Fail*

Sau khi gỡ Giao diện 1 bằng cách chặn $K$ nhỏ (RTX 3090, FlashAttention, cây 63 nút, `M=20`), speedup tăng vọt **`1.06× → 1.58×`** (Video-MME) và Draft KV read giảm **`78×`** (`6,869 → 88 MiB`), bảo toàn **100%** độ chính xác `Video-MME MCQ` (`56.0%`). Nhưng nó lập tức đụng **Trần 2**:

1. **Target Verify thống trị 88.3–88.6% thời gian giải mã** (Hình 5A) và theo phân tích Roofline (từ survey [Tree-Draft Block-Diffusion](Tree-Draft%20Block-Diffusion%20cho%20Long-Context%20VLM.pdf)), cường độ số học của chú ý giảm gấp hệ số GQA ($R_{\text{attn}} = R_{\text{GEMM}}/G$), khóa ngân sách cây tối ưu ở **`32–64` nút** khi ngữ cảnh dài (không thể mở rộng 128–256 nút như trên văn bản ngắn).
2. **Đường hòa vốn nghiêm ngặt (Hình 5B):** Để thắng baseline nhanh nhất (`No-Vis τ=3.626` VMME; `Ret 1% τ=3.413` VDC) ít nhất **`5%`**, mỗi 5% phụ phí vòng đòi hỏi tăng thêm **`+0.19` $\tau_{\text{eff}}$**. Ngay cả ở **`0%` phụ phí**, Method bắt buộc phải vượt **`τ_eff ≥ 3.82` (VMME) / `3.59` (VDC)**.
3. **Parallel Blindness & Bước tụt khe 2–5:** Trên phân phối biên độc lập của 1-pass Block-Diffusion, độ chính xác có điều kiện tụt mạnh **`76.2% → 41.9%`** ở độ sâu 2–5; đồng thời trần xác suất chấp nhận lý thuyết tại khe 6 bị chặn ở **71%** (sàn thông tin bậc 0 = `0.286`), và cây xây từ phân phối biên độc lập bị kẹt bởi **ràng buộc cây lồng nhau** (*nested-tree constraint*).
4. **Ba nhánh đã loại bỏ — *Why Naive Fixes Fail* (Hình 5C):**
   - *Tinh chỉnh hình dạng cây:* Tương tác hình dạng cây × ngữ cảnh thị giác **đảo dấu theo checkpoint** (`+0.183` Smatched vs `-0.174` Bal).
   - *Router chọn cây động:* Kết quả OOF âm **`-0.006`** (pre-draft) / **`-0.004`** (pre-verify), so với trần oracle `+0.116`.
   - *Nén tĩnh visual KV (`L18 Top-256` / `MeanPool 256`):* Đánh hỏng nặng nhất đúng nhóm Top-20% $d_t$ (**`-0.078`** / **`-0.083`**).

![Interface 2: Verify Wall, Break-Even & Negative Results](figures/fig5_interface2_roofline_breakeven.png)
*Hình 5: (A) Độ trễ thực tế RTX 3090 bị chặn bởi Target Verify 88%. (B) Đường hòa vốn $\tau_{\text{eff}}$ bắt buộc vượt `3.82` (VMME) để thắng $\ge 5\%$. (C) Ba nhánh giải pháp ngây thơ đã bị thực nghiệm bác bỏ.*

---

## 3. Thiết Kế Method Đề Xuất: `M1 + M2` (Ánh Xạ 1-1 Từ Chẩn Đoán)

> **Nguyên tắc chống "kitchen sink":** Không bê nguyên 5 tầng `VisTree-Diff` từ báo cáo khảo sát vào paper này. Chỉ giữ **đúng 2 mô-đun tối giản** giải quyết trực tiếp 2 giao diện vừa chẩn đoán — không thêm thành phần trang trí nào không có chẩn đoán chống lưng.

![Proposed Method Architecture: M1 + M2](figures/fig6_method_architecture.png)
*Hình 6: Kiến trúc đề xuất gồm 2 mô-đun gọn liên kết chặt với từng định luật chẩn đoán (`Fixes Law 1/2/3`, `Fixes Draft Tax`, `Fixes 76%→42% Cliff`, `Fixes GQA Roofline`).*

### 3.1. Mô-đun 1 (`Context → Block`): Length-Invariant, $d_t$-Aware Context Interface
1. **Bounded-$K$ Text-First Interface *(Gỡ Định luật 1 & Khủng hoảng KV)*:**
   - Khóa ngân sách visual KV theo **số lượng tuyệt đối $K_{\text{abs}} \le 256$** (thay vì `%r`), giữ nguyên toàn bộ cửa sổ văn bản gần (`Recent` text + $H[\text{Text}]$).
   - Bộ nhớ đệm Draft KV cố định $O(1)$ bất kể video dài 25K, 40K hay 128K token.
   - *(Tùy chọn mở rộng cho CVPR/ICCV):* Truy hồi $K_{\text{abs}}$ token thị giác bằng khóa truy vấn gần nhất kết hợp khử thiên lệch biên (kiểu HIPPO/Uni-LaSpec) thay cho nén tĩnh L18/MeanPool.
2. **Depth-Safe Visual Logit Debiasing *(Gỡ Định luật 2)*:**
   - Tiêm độ lệch theo tầng $\Delta b_\ell = -\alpha_\ell \log(K / K_0)$ vào attention logit của visual keys. Triệt tiêu sự leo thang $p_V$ qua các lớp sâu (áp dụng đồng nhất cho cả DFlash 3L/5L lẫn MSD 3L/5L) mà **không xóa thông tin thị giác khi cần**.
   - *(Mở rộng nhẹ theo Law 3):* Gating nhẹ $\alpha_\ell(x_t)$ — phạt mạnh ở 80% token đệm, nới lỏng ở token bất định thị giác cao.
3. **Multi-Length & $d_t$-Weighted Training *(Gỡ Định luật 3, 0% phụ phí suy luận)*:**
   - Trong lúc huấn luyện, lấy mẫu đa ngân sách $K \in \{0, 256, 3K, 25K\}$ để triệt tiêu lệch pha thưa/đầy đủ (tránh sụp đổ 16K kiểu BudgetDraft).
   - Tái trọng số hàm loss dựa trên $d_t$ để ưu tiên học tốt **Top-20% vị trí nhạy thị giác**, bảo vệ an toàn đa-checkpoint (`Smatched` & `Bal`).

### 3.2. Mô-đun 2 (`Block → Tree`): Roofline-Bounded, Parent-Conditioned Tree Head
1. **Parallel 1st-Order Parent-Conditioned Edge Head *(Gỡ Parallel Blindness & Bước tụt 76%→42%)*:**
   - Xương sống 1-pass Block-Diffusion sinh đồng thời Top-$M$ ($M=16$) ứng viên biên cho mỗi khe trong khối $B=16$.
   - Ngay phía trên, gắn **1 đầu hiệu chỉnh cạnh bậc 1 song song** (Low-rank Bigram / SwiGLU kiểu UBTree/TreeFlash) tính đồng loạt ma trận chuyển tiếp cha–con trên lưới $M \times M$ trong **1 kernel duy nhất (~0.2–1.0 ms, ~0.5–2.5% phụ phí vòng)**.
   - Phá bỏ ràng buộc cây lồng nhau và loại bỏ **85.7%–100%** sàn thông tin Parallel Blindness (từ `0.286` xuống `≤ 0.041`). **Không dùng GRU tuần tự, không dùng CPU sync.**
2. **Platt-Calibrated, Roofline-Bounded Anisotropic Tree Builder *(Gỡ GQA Roofline)*:**
   - Hiệu chuẩn xác suất cạnh bằng Platt 2 tham số khớp riêng trên tập cạnh có tổ tiên được chấp nhận (hướng tới `ECE ≈ 0.01`, tránh lỗi dừng sớm).
   - Mở rộng siêu cây song song theo độ sâu (host-sync-free) và cắt tỉa toàn cục về ngân sách **`N_tree ≤ 32–64` nút** theo điểm gãy GQA Roofline.
   - Cây tự động mang hình thái **bất đẳng hướng**: vươn sâu mảnh trên 80% đoạn văn bản entropy thấp, mở rộng nhánh cục bộ tại 20% vị trí neo thị giác bất định cao.

### 3.3. Tại sao `M1` và `M2` là điều kiện cần và đủ của nhau?
Đây là câu trả lời đanh thép nhất chống phản biện *"2 phần ghép cơ học"*:
- **Có `M2`, thiếu `M1` (Full 25K):** Softmax Dilution phá nát phân phối biên ngay từ tầng 0 ($p_V = 63.7\%$, $\tau = 0.945$), nên đầu hiệu chỉnh bậc 1 chỉ đang xếp hạng lại **tập Top-$M$ toàn rác**.
- **Có `M1`, thiếu `M2` (Bounded-$K$ đơn thuần):** $\tau_{\text{eff}}$ dừng quanh `3.41–3.63`, chưa vượt được đường hòa vốn $\ge 5\%$ (`3.82` VMME) vì vẫn chịu bước tụt khe 2–5 (`76.2% → 41.9%`) do Parallel Blindness.
- **Có cả `M1 + M2`:** `M1` cung cấp phân phối biên sạch + bảo vệ Top-20% $d_t$; `M2` phá độc lập liên khe ở phụ phí $\approx 0\%$ để đẩy $\tau_{\text{eff}}$ vượt thẳng **`3.82+`**.

---

## 4. Ma Trận Thực Nghiệm Cần Chạy Cho Paper (Sẵn Sàng Điền Số)

### Bảng 1 · Main Benchmark (RTX 3090, tách bạch `Decode Speedup` & `End-to-End Speedup`)
| Phương pháp | Video-MME (25K) $\tau_{\text{eff}}$ / ms·tok⁻¹ / Speedup | VDC (25K) $\tau_{\text{eff}}$ / ms·tok⁻¹ / Speedup | VideoChair / VidHalluc / MVBench | Draft KV Read (MiB) | Video-MME MCQ Parity |
|---|---|---|---|---|---|
| Target AR | — / `16.95` / `1.00×` | — / — / `1.00×` | — | 0 | `56.0%` (ref) |
| MSD-5L Full (AR drafter) | — | — | `2.47 / 2.21 / 1.44` (τ) | `121.3` (cache) | — |
| DFlash Full 25K | `~2.4` / `15.92` / `1.06×` | — / — / `1.22×` | TBD | `6,869` | `100%` |
| DFlash Ret 1% | — / `10.80` / `1.57×` | `3.413` / — / `1.53×` | TBD | `~88` | `100%` |
| DFlash Text-First 512 | — / `10.75` / `1.58×` | — | TBD | `~88` | `100%` |
| DFlash No-Visual ($K=0$) | `3.626` / `10.71` / `1.58×` | — | TBD | `~0` | `100%` |
| **Ours (`M1 + M2`)** | **[TARGET: ≥3.82 / <10.2 / >1.66×]** | **[TARGET: ≥3.59]** | **[TBD]** | **`O(1)` (~88)** | **`100%`** |

### Bảng 2 · Ablation Bắt Buộc `2×2` (`M1 × M2` ở 25K — Chứng minh Cộng Hưởng)
| Cấu hình | M1 (Context → Block) | M2 (Block → Tree) | $\tau_{\text{eff}}$ (VMME 25K) | Độ trễ (ms/tok) | Top-20% $d_t$ ($\Delta\tau$) | Head Ovhd (ms) |
|---|---|---|---|---|---|---|
| Baseline | ✗ (Full 25K) | ✗ (Marginal tree) | ~`2.4` (collapsed) | `15.92` (`1.06×`) | ref | `0.0` |
| `+M2 only` | ✗ (Full 25K) | ✓ (1st-order edge) | **[Dự đoán: vẫn sụp]** | **[Dự đoán: <1.2×]** | — | `~0.5` |
| `+M1 only` | ✓ (Bounded-$K$ + debias) | ✗ (Marginal tree) | `~3.63` (under `3.82`) | `10.75` (`1.58×`) | **Protected** | `0.0` |
| **`+M1 + M2`** | ✓ | ✓ | **[TARGET: >3.82]** | **[TARGET: <10.2]** | **Protected** | `~0.5` |

### Bảng 3 · Generalization, An Toàn Đa-Checkpoint & Độ Sâu
- **Multi-checkpoint safety:** Chạy đầy đủ latency thật trên cả `DFlash-Smatched` lẫn **`DFlash-Bal`** (lấp khoảng trống của Report 1 §6.4), chứng minh `M1 + M2` thắng `No-Visual` rõ rệt trên `Bal`.
- **Multi-scale:** Kiểm chứng `M1` (logit debiasing + bounded-$K$) và `M2` trên ít nhất **1 mô hình 7B/8B** (`Qwen2.5-VL-7B` hoặc `Qwen3-VL-8B`).
- **Tùy chọn cực mạnh cho CVPR / ICCV:** Bổ sung **1 tập tài liệu/OCR dài** (`DocVQA` / `MMLongBench-Doc`) để chốt đòn hạ `No-Visual` (vì bỏ ảnh thô mất tới 20% $\tau$ trên OCR/DocVQA).

---

## 5. Ranh Giới Tuyên Bố (Claim Boundaries — Bắt Buộc Giữ Sạch)

Để tránh mất điểm uy tín trước reviewer kỹ tính:
1. **Không gọi `24f vs 48f` là iso-$L$ tuyệt đối** — luôn ghi rõ phạm vi độ dài kiểm chứng.
2. **Không gọi BF16 chuỗi dài ~240 token là "bit-exact lossless"** — báo cáo song song **Dual-Protocol Accuracy**: `Video-MME MCQ 100% parity` + giải thích sai số tích lũy BF16 GEMV/GEMM.
3. **Luôn tách bạch `Decode Speedup` và `End-to-End Speedup`** (gồm ViT + Prefill), vì giới hạn Amdahl của prefill ở 25K–128K token làm tỷ số đầu-cuối phụ thuộc độ dài đầu ra.
4. **Mọi số liệu `ms/tok` xuyên mô hình** luôn ghi rõ GPU (RTX 3090 / A4000 / L4) và backend attention (`vdflash_fa` vs `sdpa`).

---

## 6. Ghi Chú Chỉnh Sửa & Bước Tiếp Theo

Khi anh đọc lại bản nháp này, có thể quyết định trực tiếp 4 điểm sau trước khi code Method:
1. **Tên gọi Method (`[MethodName]`):** Chọn tên ngắn, dễ nhớ cho cả 2 mô-đun (ví dụ: *AnchorTree*, *DebiasTree*, *InvarDiff*, hoặc *VTree-Diff*).
2. **Mức độ phức tạp của `M1` bản v1:** Bắt đầu tối giản bằng `Bounded-K (K=256) + Layer-wise Logit Debiasing (-α_ℓ log(K/K₀)) + Multi-length training` trước, hay tích hợp ngay `Query-Conditioned Sparse Visual Anchor`?
3. **Thiết kế cụ thể của đầu bậc 1 trong `M2`:** Low-rank Bigram MLP (nhẹ nhất, ~0.2–0.5 ms, kiểu UBTree) hay SwiGLU edge head (kiểu TreeFlash)?
4. **Tập benchmark chốt hạ:** Giữ `Video-MME + VDC + VideoChair/VidHalluc/MVBench` (đủ cho ICLR/ICML/NeurIPS), hay thêm 1 tập `DocVQA / MMLongBench-Doc` (tối ưu cho CVPR/ICCV)?
