# Thiết Kế Phương Pháp: **CoTree-DFlash**
### *Coupled-Context & Coupled-Tree Block-Diffusion for Long-Video VLM Speculative Decoding*

> **Mục tiêu tài liệu:** Trình bày chi tiết, trực quan và dễ hiểu toàn bộ thiết kế **CoTree-DFlash** — từ động cơ, bằng chứng thực nghiệm đã kiểm chứng, kiến trúc 2 mô-đun, hàm loss liên kết biểu diễn ẩn kề nhau, quy trình huấn luyện gọn nhẹ kiểu **Sparrow (ACL 2026)**, cho đến lộ trình kiểm chứng và ánh xạ trực tiếp vào mã nguồn `src/train_VLM/` & `src/infer/`.
>
> **Nguồn bằng chứng liên kết:**
> - [Bao_cao_Hoan_thien_Insights_E1_E2_E3_E6.pdf](Bao_cao_Hoan_thien_Insights_E1_E2_E3_E6.pdf) (Bốn phát hiện E1–E3 & hệ thống RTX 3090 E6)
> - [Bao_cao_tong_hop_MSD_1_3_5_layers.pdf](Bao_cao_tong_hop_MSD_1_3_5_layers.pdf) (Đối chứng chiều sâu AR MSD 1L/3L/5L, 19,200 ca)
> - [Tree-Draft Block-Diffusion cho Long-Context VLM.pdf](Tree-Draft%20Block-Diffusion%20cho%20Long-Context%20VLM.pdf) (Survey tree-drafting, parallel blindness & GQA roofline)
> - [2026.acl-long.450.pdf](../../externals/Sparrow/2026.acl-long.450.pdf) (Sparrow, ACL 2026 — chuẩn tham chiếu về thiết kế hoàn chỉnh & huấn luyện 2 giai đoạn gọn nhẹ)

---

## 0. Tóm Tắt Một Câu (Đọc Hiểu Trong 30 Giây)

> **CoTree-DFlash** giữ xương sống sinh 1 lượt (**one-pass block-diffusion**) như DFlash, nhưng sửa đồng thời **đúng 2 mối nối** gây sụp đổ trên video dài 25K+ token:
> 1. **LICI (`Context → Block`):** Chặn cứng bộ nhớ thị giác của Draft ở **$K_{\text{vis}} \le 256$** + phạt nhẹ logit thị giác theo tầng có cổng mềm để **chống loãng softmax** mà vẫn **giữ được đường nhìn hình cho 20% chữ nội dung quan trọng (Top-20% $d_t$)**.
> 2. **AC-Tree (`Block → Tree`):** Dùng **loss liên kết bước chuyển ẩn kề nhau ($\mathcal{L}_{\text{adj}}$)** kết hợp **đầu cạnh bậc 1 song song ($g_\phi$)** và **bộ dựng cây Platt trên GPU (`N_tree ≤ 48–64`)** để phá *Parallel Blindness* mà chỉ tốn **~0.45 ms/vòng (~1.2% phụ phí)**.

![Kiến trúc tổng thể CoTree-DFlash](figures/fig7_cotree_overview.png)
*Hình 1: Toàn cảnh kiến trúc **CoTree-DFlash** với 2 mô-đun tối giản (`LICI` + `AC-Tree`) gắn nhãn 1-1 về từng định luật chẩn đoán. Tổng phụ phí suy luận tăng thêm chỉ khoảng `+0.45 ms/vòng` so với ~`38 ms` thời gian Verify trên RTX 3090.*

---

## 1. Động Cơ & Ánh Xạ 1-1 Từ Insight Đến Thiết Kế

Mọi quyết định kiến trúc trong CoTree-DFlash đều có **một bằng chứng thực nghiệm cụ thể chống lưng** (không có thành phần "trang trí"). Bảng dưới đây nối thẳng từ **Hiện tượng → Nguyên nhân → Thiết kế khắc phục**:

| # | Insight đã kiểm chứng | Bằng chứng số liệu chính | Hệ quả thiết kế trong CoTree-DFlash |
|---|---|---|---|
| **I0** | **Draft Tax & Nghịch lý chiều sâu của AR Drafter** | MSD 5L Full 25K: Draft mất `9.09s` (gần bằng AR `10.11s`, `ESR = 0.491×`). Độ giữ lại `25K/400` tụt: `0.474×` (1L) → `0.422×` (3L) → `0.343×` (5L). | **Chọn xương sống One-Pass Block-Diffusion (`DFlash`)** thay vì AR drafter nhiều tầng như MSD/Sparrow. |
| **I1** | **Quy luật số token tuyệt đối $K$** *(bác bỏ nén `%r`)* | `K=64..2048` phẳng khi video dài 8× (`3K→25K`, mọi CI 95% cắt 0). `Ret 5%..Full` rơi đơn điệu (`-0.037 → -0.425`). Điểm chuyển pha ở `N_vis ≈ 150–600`. | **Bounded-$K$ Cache ($K_{\text{vis}} \le 256$):** khóa Draft KV ở mức $O(1)$ (`~88 MiB` đọc KV vs `6,869 MiB` Full). |
| **I2** | **Pha loãng Attention (Softmax Dilution)** khuếch đại qua tầng | Trên MSD 3L/5L 25K, `V=0` cứu `~0%` (`-0.011 / +0.020`, `VM(Zero)=82.2% / 86.6%`). Phạt logit $-\alpha\log(K/K_0)$ trên **Full 25K** hồi phục `100%` (`0.945→1.596` VMME; `0.914→1.367` VDC). Lặp lại ở 7B (`+0.541`). | **Layer-Wise Visual Logit Debiasing** $\Delta b_\ell = -\alpha_\ell\log(K/K_0)$ tiêm bằng `score_mod` (train) và Split-KV LSE (inference), không xóa mù visual token. |
| **I3** | **Nghịch lý phân bổ & Đuôi nặng Top-20% $d_t$** | Iso-budget 512: Text-First thắng Visual-Heavy (`+0.214` VDC, `+0.494` VMME). Nhưng lợi ích KV thị giác thật dồn vào **Top-20% $d_t$** (`+0.198 / +0.108` Bal; `+0.112 / +0.077` Smatched; Bot-80% `≈ 0`). Cắt mù `No-Visual` **đảo dấu tốc độ trên `DFlash-Bal`** (`11.76` vs Full `11.62 ms/tok`). | **Không cắt sạch ảnh (`K=0`) mặc định:** giữ `Text-First` + `K_vis ≤ 256` + **Cổng mềm $g_\ell(h_t)$** + **$d_t$-weighted training loss**. |
| **I4** | **Trần Verify 85–89% & GQA Roofline 32–64 nút** | Target Verify chiếm `85.4–88.6%` thời gian giải mã trên RTX 3090. Muốn thắng `≥5%` phải đạt **`τ_eff ≥ 3.82` (VMME) / `3.59` (VDC)** ở `0%` phụ phí. Mỗi `+5%` phụ phí đòi hỏi `+0.19 τ_eff`. | **Khóa `N_tree ≤ 48–64` nút**, xây cây **host-sync-free trên GPU** (`~0.05 ms`), giữ tổng phụ phí `< 1.5%`. |
| **I5** | **Parallel Blindness & Bước tụt khe 2–5** | Phân phối biên độc lập tụt độ chính xác từ **`76.2% → 41.9%`** ở bước 2–5; trần chấp nhận khe 6 bị chặn ở sàn lỗi `0.286`; cây lồng nhau lãng phí ngân sách lặp con giống hệt nhau. | **$\mathcal{L}_{\text{adj}}$** (ép quỹ đạo ẩn $h_k \to h_{k+1}$) + **Parallel 1st-Order Edge Head $g_\phi$** (chấm $M\times M$ cặp cha–con trong 1 kernel, bỏ `85.7–100%` sàn lỗi). |
| **I6** | **3 nhánh âm tính đã bị bác bỏ** | Nén tĩnh `L18 Top-256` / `MeanPool 256` phá Top-20% $d_t$ (`-0.078 / -0.083`). Router chọn cây động OOF âm (`-0.006`). Hình dạng cây × visual đảo dấu theo checkpoint (`+0.183` vs `-0.174`). | **Loại bỏ hoàn toàn** nén attention tĩnh, router cây động và luật chỉnh cây cứng theo checkpoint. |

> **Nhắc lại trực quan về Top-20% $d_t$ (từ Báo cáo E1–E6 §4.2):**
> Trong câu `"một người đàn ông mặc áo đỏ đang nhảy qua hàng rào"`, 80% token như `một`, `mặc`, `áo`, `đang`, `qua` chỉ cần đọc ngữ pháp phía trước là đoán ra ($d_t \approx 0$). Chỉ ~20% token nội dung như **`đàn ông`**, **`đỏ`**, **`nhảy`**, **`hàng rào`** là *bắt buộc phải nhìn đúng video* ($d_t = \log p_{\text{tgt}}(y_t|V_{\text{thật}}) - \log p_{\text{tgt}}(y_t|V_{\text{tráo}}) \ge P_{80}$). Cắt sạch ảnh hay nén tĩnh sẽ gãy chuỗi đúng tại 20% chữ này.

Để xem biểu đồ gốc chứng minh các insight trên, xem lại [fig2](figures/fig2_msd_depth_paradox.png) (MSD 1L/3L/5L), [fig3](figures/fig3_interface1_absolute_k_dilution.png) (Absolute-$K$ & Debiasing), [fig4](figures/fig4_interface1_allocation_paradox_dt.png) (Allocation Paradox & $d_t$), và [fig5](figures/fig5_interface2_roofline_breakeven.png) (Verify Wall & Break-even).

---

## 2. Đặt Cạnh Sparrow (ACL 2026): Học Gì & Vượt Ở Đâu?

CoTree-DFlash có cấu trúc **chặt chẽ và đầy đủ ngang tầm một bài ACL/ICLR như [Sparrow](../../externals/Sparrow/2026.acl-long.450.pdf)**, nhưng giải quyết được 3 hạn chế gốc rễ của Sparrow:

| Khía cạnh | Sparrow (`2026.acl-long.450.pdf`) | **CoTree-DFlash (Đề xuất)** |
|---|---|---|
| **Họ Draft Model** | AR 1 tầng (`EAGLE/MSD` style) → dựng cây sâu tốn $D$ bước tuần tự | **One-Pass Block-Diffusion** (`DFlash`, 3–5 tầng, khối `B=16`) → 1 lượt sinh cả khối |
| **Xử lý video dài (25K)** | `HSR-VATA`: bỏ **100%** ảnh lúc inference (`K=0`) → hỏng Top-20% $d_t$, không an toàn cho `DFlash-Bal` hay OCR/DocVQA | **`LICI`**: giữ `Text-First` + `K_vis ≤ 256` + **Logit Debiasing có cổng mềm** → vừa chống loãng vừa bảo vệ Top-20% $d_t$ |
| **Tín hiệu thị giác lúc train** | `IVSB` (ghép tầng giữa $m^*=L/2$) + `MTP` (cuộn đệ quy 2 bước) | 5 tầng Target context sẵn có + **Multi-$K$ sampling** + **$d_t$-weighted loss** + **`L_gate`** |
| **Cơ chế dựng cây** | Dynamic AR tree (`30-4-8` / `48-5-10`) cần nhiều lượt gọi draft | **`AC-Tree`**: $\mathcal{L}_{\text{adj}}$ + **1st-order parallel edge head** + **Platt-calibrated GPU Top-$N$** |
| **Kinh tế dữ liệu huấn luyện** | Rẻ: 68K ShareGPT + 68K LLaVA (không cần train full 25K video) | **Giữ nguyên ưu thế rẻ** (Stage 1+2 trên text/ảnh ngắn), cộng thêm **Stage 3 rất nhẹ** (2K–5K video thật) |

---

## 3. Giải Mã Trực Quan Hai Câu Hỏi Cốt Lõi Trước Khi Xem Công Thức

### 3.1. Tại sao chỉ thêm "loss liên kết ẩn $(h_k, h_{k+1})$" thì CHƯA đủ để dựng cây tốt?

Đây là điểm tinh tế về mặt toán học giúp thiết kế của chúng ta chặt chẽ hơn trước reviewer:

- **Điều loss $\mathcal{L}_{\text{adj}}$ trên $(h_k, h_{k+1})$ LÀM ĐƯỢC:**
  Trong `DFlash` gốc ([losses.py](../../src/train_VLM/losses.py)), mỗi khe $k=1..15$ chỉ nhận loss CE độc lập. Thêm loss khớp **bước chuyển ẩn** $\Delta \hat{h}_k = \hat{h}_{k+1} - \hat{h}_k$ với Target (chứ **không** kéo $\cos(h_k, h_{k+1}) \to 1$, vì kéo hai vector giống nhau sẽ làm mô hình lặp chữ!) ép quỹ đạo ẩn trơn tru, tăng độ chính xác khe 2–5 với **0% phụ phí suy luận**.
- **Điều loss $\mathcal{L}_{\text{adj}}$ ĐỨNG MỘT MÌNH KHÔNG LÀM ĐƯỢC:**
  Khi suy luận 1 lượt trên `[y₀, MASK, ..., MASK]`, ở khe $k+1$ chỉ tồn tại **đúng 1 vector $h_{k+1}$ duy nhất**. Dù $h_{k+1}$ tốt đến đâu, nếu chỉ nhân với `LMHead`, cả hai nút anh em **`đỏ`** và **`xanh`** ở khe trước vẫn buộc phải nhìn thấy **cùng một bảng xếp hạng token con** (ràng buộc cây lồng nhau / *nested-tree constraint*).
- **Giải pháp hợp nhất của CoTree-DFlash:**
  `L_adj` làm cho cặp vector **$(h_k, h_{k+1})$ mang đúng hình học chuyển tiếp** → **đầu cạnh song song $g_\phi$** đọc trực tiếp cặp $(h_k, h_{k+1})$ cùng embedding ứng viên cha $e(u)$ để chấm điểm riêng cho từng nhánh **`đỏ → đang → nhảy`** vs **`xanh → đứng → nhìn`**. Gradient từ $\mathcal{L}_{\text{edge}}$ chảy ngược lại vào $h_k, h_{k+1}$, giúp chúng thực sự trở thành **biểu diễn ẩn sinh ra để dựng cây**.

### 3.2. Cây của CoTree-DFlash trông khác gì cây ngây thơ?

![So sánh trực quan cây biên độc lập và cây CoTree-DFlash](figures/fig9_cotree_tree_comparison.png)
*Hình 2: Minh họa trực quan trên câu `"một người đàn ông mặc áo [đỏ/xanh] đang [nhảy/chạy] qua hàng rào"`. Cây biên độc lập (A) bị ép lặp thứ tự con giống hệt nhau dưới cả `đỏ` và `xanh`. Cây **CoTree-DFlash** (B) vừa phân nhánh khác nhau theo nút cha (`đỏ→đang→nhảy` vs `xanh→đứng→nhìn`), vừa tự co mảnh trên từ ngữ pháp dễ (`Bot-80% d_t`) và phình rộng tại chữ nội dung thị giác (`Top-20% d_t`).*

---

## 4. Chi Tiết Thiết Kế Hai Mô-đun (Sẵn Sàng Cài Đặt)

### 4.1. Mô-đun 1 — **LICI**: Length-Invariant, $d_t$-Preserving Context Interface

Mục tiêu: Làm cho phân phối đầu vào của Draft **gần như bất biến** dù video dài `3K`, `12K` hay `25K+`, đồng thời bảo toàn tín hiệu cho nhóm **Top-20% $d_t$**.

#### Thành phần 1A: Text-First Bounded-$K$ KV Cache *(Gỡ Insight I1 & Khủng hoảng KV)*
- Giữ **100% token văn bản** (prompt + mọi token đã sinh; bảo toàn `H[Text]` và ưu tiên văn bản gần nhất `Recent`).
- Lấy mẫu đều theo không-thời gian để giữ tối đa **$K_{\text{vis}} = \min(L_{\text{vis}}, K_{\max})$** visual token với **$K_{\max} = 256$**.
- Tuyệt đối **không** dùng `L18 Attention Top-256` hay `MeanPool 256` (đã chứng minh phá Top-20% $d_t$ ở Insight I6).
- **Lợi ích hệ thống:** Bộ nhớ đệm Draft KV cố định $O(1)$ (`~88 MiB` đọc KV mỗi lượt sinh thay vì `6,869 MiB` ở Full 25K — giảm `78×`).

#### Thành phần 1B: Layer-Wise Visual Logit Debiasing + Soft Query Gate *(Gỡ Insight I2 & I3)*
Tại mỗi tầng Draft $\ell \in \{1..L_d\}$, cộng độ lệch âm **chỉ lên các khóa thị giác $j \in \mathcal{V}$**:

$$b_{\ell, t, j} = \begin{cases} -\big(1 - g_\ell(h_t)\big)\, \alpha_\ell \, \log\!\left(\max\!\left(1, \dfrac{K_{\text{vis}}}{K_0}\right)\right) & \text{nếu } j \in \mathcal{V} \\[6pt] 0 & \text{nếu } j \in \mathcal{T} \cup \mathcal{B} \end{cases}$$

- **$K_0 = 256$:** mốc chuẩn hóa.
- **$\alpha_\ell > 0$:** tham số vô hướng học được theo từng tầng/head (khởi tạo `1.0`) — cho phép tầng sâu khử pha loãng mạnh hơn (khớp Insight I2).
- **$g_\ell(h_t) = \sigma\!\big(w_\ell^\top \operatorname{RMSNorm}(h_t) + c_\ell\big) \in (0, 1)$:** cổng cực nhẹ (`d → 1`, ~`0.01 ms`). Khởi tạo $c_\ell = -2.0$ để mặc định phạt mạnh ở 80% token đệm và **mở van** khi gặp vị trí bất định thị giác (Top-20% $d_t$).
- **Mẹo cài đặt tốc độ cao (0% tràn VRAM):**
  - *Lúc train:* Dùng `score_mod` tích hợp ngay trong `flex_attention` ([model.py](../../src/train_VLM/model.py#L140-L202)).
  - *Lúc inference:* Vì $b_{\ell,t,j}$ giống nhau với mọi khóa $j \in \mathcal{V}$, tách KV thành $\mathcal{V}$ ($\le 256$) và $\mathcal{T} \cup \mathcal{B}$, chạy FlashAttention rồi cộng thẳng $-\Delta_{\ell, t}$ vào $\text{LSE}_{\mathcal{V}}$ và gộp bằng công thức **Split-KV LSE** đã có sẵn trong [fa_backend.py](../../src/train_VLM/fa_backend.py#L59-L106). Phụ phí `< 0.05 ms/vòng`.

---

### 4.2. Mô-đun 2 — **AC-Tree**: Adjacent-Coupled Parallel Transition Head & GPU Tree Builder

Mục tiêu: Phá **Parallel Blindness**, hạ mạnh bước tụt khe 2–5 (`76.2% → 41.9%`), và xây cây bất đẳng hướng **không đồng bộ CPU** trong trần GQA `32–64` nút.

#### Thành phần 2A: Parallel 1st-Order Adjacent Edge Head $g_\phi$ *(Gỡ Insight I5)*
Sau 1 lượt forward của DFlash, ta có chuỗi ẩn $h_1, \dots, h_H$ ($H = B - 1 = 15$) và logit biên $\ell_k = \log\operatorname{softmax}(W_{\text{lm}} h_k)$.

1. Lấy `Top-M` ứng viên biên mỗi khe ($M = 16$): chỉ số $C_k \in \mathbb{Z}^M$ và điểm biên $\ell_k(C_k) \in \mathbb{R}^M$.
2. Tái dùng bảng nhúng/unembedding đóng băng của Target ($e(u), u_v$ — **không gọi lại 152K LM head**), chiếu vào không gian hạng thấp $r = 256$:
   $$q_k(u) = \operatorname{SwiGLU}_r\!\Big(W_{p1}\,\hat{h}_k + W_{p2}\,\hat{h}_{k+1} + W_e\, e(u)\Big) \in \mathbb{R}^r, \qquad u \in C_k$$
   $$k_{k+1}(v) = W_c\,\hat{h}_{k+1} + W_v\, u_v \in \mathbb{R}^r, \qquad v \in C_{k+1}$$
   $$\Delta s_{k\to k+1}(u, v) = \frac{1}{\sqrt{r}}\, q_k(u)^\top k_{k+1}(v) \in \mathbb{R}^{(H-1)\times M \times M}$$
   $$\tilde{\ell}_{k+1\mid k}(v \mid u) = \log\operatorname{softmax}_{v \in C_{k+1}}\!\Big(\ell_{k+1}(v) + \gamma_{\text{res}}\, \Delta s_{k\to k+1}(u, v)\Big)$$
3. **Zero-Init Residual:** Khởi tạo $\gamma_{\text{res}} = 0$ để khi warm-start từ checkpoint DFlash có sẵn, bước 0 giữ nguyên hành vi gốc và hội tụ cực mượt.
4. **Chi phí siêu nhỏ (Qwen2.5-VL-3B, $d=2048, r=256, M=16, H=15$):**
   - Tham số tăng thêm: **`~3.2M`** (`~6.4 MB` BF16).
   - 1 phép `torch.bmm([14, 16, 256], [14, 256, 16])` → **`~0.25–0.45 ms`** trên RTX 3090.

#### Thành phần 2B: GPU-Native Platt-Calibrated Anisotropic Tree Builder *(Gỡ Insight I4)*
Thay thế `heapq` trên CPU trong [qwen25vl_ddtree.py](../../src/infer/qwen25vl_ddtree.py#L43-L133) bằng thuật toán song song 100% trên GPU:

1. **Hiệu chuẩn Platt 2 tham số $(a, b)$** (khớp riêng trên tập cạnh có tổ tiên được chấp nhận — kiểu TreeSpark để tránh ECE cao gây dừng sớm):
   $$\hat{p}_{\text{acc}}(u \to v) = \sigma\!\big(a \cdot \tilde{\ell}_{k+1\mid k}(v \mid u) + b\big) \in (0, 1)$$
2. **Mở rộng theo tầng hoàn toàn trên GPU:**
   - Tầng 1: lấy `Top-W` nút đầu ($W = 8\text{–}12$), xác suất tiếp cận $R(v_1) = \hat{p}_{\text{acc}}(\text{root}\to v_1)$.
   - Tầng $k = 2 \dots D_{\max}$ ($D_{\max} = 8\text{–}10$): tính song song $R_{\text{child}} = R_{\text{parent}}[:, \text{None}] \cdot \hat{p}_{\text{acc}}[k-1, \text{parent\_rank}, :]$, giữ `Top-W` nút cao nhất mỗi tầng.
3. **Cắt tỉa toàn cục (Global Top-$N_{\text{tree}}$):**
   - Gộp mọi nút ứng viên (`≤ 80–120` nút) và chọn **`Top-(N_tree - 1)`** theo $R$ với **`N_tree = 48` hoặc `64`** (khớp điểm gãy GQA Roofline).
   - **Tự động đảm bảo tính đóng của cây:** Vì $\hat{p}_{\text{acc}} \in (0, 1)$, luôn có $R(\text{con}) \le R(\text{cha})$ → bất kỳ nút nào lọt Top-$N$ đều **chắc chắn có cha nằm trong cây**, không cần vòng lặp kiểm tra/sửa cây trên CPU!
   - **Dựng mặt nạ tổ tiên `[N_tree, N_tree]` trên GPU** chỉ bằng $D_{\max}$ phép nhảy chỉ số (`~0.03 ms`), truyền thẳng vào `vdflash_fa` Split-KV Tree Verify.

---

## 5. Thiết Kế 4 Hàm Loss & Lộ Trình Huấn Luyện 4 Giai Đoạn

![Pipeline huấn luyện và dòng chảy gradient 4 loss](figures/fig8_cotree_training_pipeline.png)
*Hình 3: Lộ trình huấn luyện 4 giai đoạn theo triết lý tiết kiệm của Sparrow (95% train trên text/ảnh ngắn, chỉ adapt nhẹ trên 2K–5K video dài) và vai trò riêng của 4 hàm loss.*

### 5.1. Công thức hàm loss tổng thể
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{marg}}^{(d_t)} + \lambda_{\text{adj}}\, \mathcal{L}_{\text{adj}} + \lambda_{\text{edge}}\, \mathcal{L}_{\text{edge}}^{\text{tree}} + \lambda_{\text{reg}}\, \mathcal{L}_{\text{gate}}$$

*(Gợi ý khởi tạo: $\lambda_{\text{adj}} = 0.5$, $\lambda_{\text{edge}} = 1.0$, $\lambda_{\text{reg}} = 0.05$, $\lambda_d = 0.5\text{–}1.0$, $\beta = 0.3$.)*

1. **$\mathcal{L}_{\text{marg}}^{(d_t)}$ — Marginal Loss có trọng số $d_t$ + Top-$M$ Target KL (`0 ms` overhead):**
   $$\mathcal{L}_{\text{marg}}^{(d_t)} = \frac{1}{Z} \sum_{t} w_{\text{vis}}(t) \sum_{k=1}^{H} e^{-(k-1)/\gamma} \Big[(1-\beta)\,\operatorname{CE}(\ell_{t,k}, y_{t+k}) + \beta\,\operatorname{KL}\!\big(p^{\text{tgt}}_{\text{top-}M}(\cdot \mid y_{<t+k}) \,\|\, p_{t,k}\big)\Big]$$
   - $w_{\text{vis}}(t) = 1 + \lambda_d \cdot \operatorname{clip}(d_t, 0, 2.0)$ → ưu tiên học chắc đúng **Top-20% token nhạy thị giác**.
   - `Top-16` KL chỉ tốn **~96 byte/token** trong teacher cache (~`3.2 GB` cho 68K mẫu) nhưng nuôi dưỡng đa nhánh hợp lệ cho cây tốt hơn nhiều so với one-hot CE.

2. **$\mathcal{L}_{\text{adj}}$ — Adjacent Hidden Transition Alignment (`0 ms` overhead):**
   - Đặt $\hat{h}_{t,k} = \operatorname{RMSNorm}(h_{t,k})$ và $\Delta \hat{h}_{t,k} = \hat{h}_{t,k+1} - \hat{h}_{t,k}$. Dùng trạng thái sâu nhất của Target **đã có sẵn trong `teacher_cache`** (không cần chạy lại Target!):
     $$\mathcal{L}_{\text{adj}} = \sum_{k=1}^{H-1} w_k^{\text{depth}} \Big[\operatorname{SmoothL1}\!\big(\Delta \hat{h}_{t,k},\; \Delta \hat{h}^{\text{tgt}}_{t+k}\big) + 0.5\,\big(1 - \cos(\Delta \hat{h}_{t,k},\; \Delta \hat{h}^{\text{tgt}}_{t+k})\big)\Big]$$
   - Nhấn mạnh $w_k^{\text{depth}}$ ở khe **`k = 1..5`** (nơi độ chính xác đang tụt `76.2% → 41.9%`).

3. **$\mathcal{L}_{\text{edge}}^{\text{tree}}$ — Tree-Native Conditional Edge Loss (`~0.35 ms` overhead):**
   - Tập ứng viên con lúc train khớp phân phối inference: $\tilde{C}_{t, k+1} = \operatorname{Top-}(M{-}1)(\ell_{t,k+1}.\text{detach}()) \cup \{y_{t+k+1}\}$.
   - $\mathcal{L}_{\text{edge}}^{\text{tree}} = \sum_{k=1}^{H-1} w_k^{\text{edge}} \big[\operatorname{CE}(\tilde{\ell}_{k+1\mid k}(\cdot\mid y_{t+k}), y_{t+k+1}) + \beta_{\text{edge}}\,\operatorname{KL}_{\tilde{C}}(p^{\text{tgt}} \,\|\, \tilde{p}_{k+1\mid k})\big]$.
   - **Wrong-parent dropout (`p = 0.25`):** Thỉnh thoảng thay cha đúng $y_{t+k}$ bằng một ứng viên anh em sai $\hat{u} \in C_{t,k} \setminus \{y_{t+k}\}$ (vai trò tương đương MTP của Sparrow) để tránh quá khớp.

4. **$\mathcal{L}_{\text{gate}}$ — Soft Visual Gate Regularizer (`~0.01 ms` overhead):**
   - $\mathcal{L}_{\text{gate}} = \operatorname{BCE}\!\big(g_\ell(h_t),\; \mathbf{1}[d_t \ge P_{80}]\big)$.
   - Dạy cổng **chỉ dùng nhãn $d_t$ lúc train**; lúc inference cổng tự đoán từ $h_t$ mà **không cần $d_t$** hay chạy thêm Target.

### 5.2. Tóm tắt 4 giai đoạn huấn luyện
| Giai đoạn | Dữ liệu | Mục tiêu chính | Lưu ý thực tế |
|---|---|---|---|
| **Stage 1** | `68K ShareGPT` (text-only) | Học nền ngôn ngữ + `g_φ` + `L_adj` | Có thể **warm-start** từ checkpoint Stage 1 sẵn có (chỉ cần ~2 epochs). |
| **Stage 2** | `68K LLaVA-Pretrain` (ảnh ngắn ~256 vis tok) | Học `LICI` + **Multi-$K$** (`{0,32,64,128,256,Full}`, `K_sim ∈ [256,25K]`) + **$d_t$** | Rẻ ngang Stage 2 hiện tại; cache thêm 1 lượt `Blank/No-Vis` để lấy `d_t` và `Top-16` target log-prob. |
| **Stage 3** | `2K–5K` video dài thật (`3K–16K` vis tok) | Thích nghi với `H[Text]` video dài thật ở `K_vis ≤ 256` | LR thấp `1e-4`, 1–2 epochs; **bắt buộc tách rời** khỏi Video-MME / VDC / MVBench. |
| **Stage 4** | `~100` video validation | Fit **2 số vô hướng Platt $(a, b)$** bằng L-BFGS | Chỉ mất `~5 phút`, hạ `ECE → ~0.01`. |

---

## 6. Ánh Xạ Vào Codebase & Kế Hoạch Kiểm Chứng 3 Nấc

### 6.1. Các file cần chạm tới (Thay đổi gọn, không phá code cũ)
- [src/train_VLM/model.py](../../src/train_VLM/model.py): Thêm `alpha_l`, `gate_proj` (`d → 1`), `score_mod` cho `flex_attention` trong `DFlashAttention`; thêm class `AdjacentEdgeHead` (`g_φ`).
- [src/train_VLM/losses.py](../../src/train_VLM/losses.py): Bổ sung `d_t` weight, `Top-M KL`, `adjacent_transition_loss` (`L_adj`), `conditional_edge_loss` (`L_edge`), `gate_bce_loss` (`L_gate`).
- [src/train_VLM/teacher_cache.py](../../src/train_VLM/teacher_cache.py) & [cached_trainer.py](../../src/train_VLM/cached_trainer.py): Lưu thêm `d_t` + `top16_ids/logp` (tùy chọn backward-compatible) và hỗ trợ Multi-$K$ visual sampling.
- [src/train_VLM/fa_backend.py](../../src/train_VLM/fa_backend.py): Thêm nhánh Split-KV LSE debiasing cho tập visual keys $\mathcal{V}$ ($\le 256$).
- [src/infer/qwen25vl_ddtree.py](../../src/infer/qwen25vl_ddtree.py): Thêm `build_cotree_gpu(...)` thay CPU `heapq` + nạp cặp tham số Platt `(a, b)`.

### 6.2. Kiểm chứng rẻ trước khi đốt GPU full (Rung 0 → 1 → 2)
1. **Rung 0 (Chưa train lại):** Ghép `LICI` (`K=256` + Split-KV LSE debiasing) + `build_cotree_gpu` (tạm tắt `g_φ`) → xác nhận phụ phí `< 0.1 ms/vòng` và bỏ hẳn CPU heap sync.
2. **Rung 1 (Warm-start nhanh `10K` mẫu, 1–2 epochs):** Train `g_φ` + `L_adj` + `L_edge` trên `DFlash-Smatched` / `DFlash-Bal` → kiểm tra 3 cổng Go/No-Go:
   - `τ_eff` trên Video-MME 25K có **vượt ngưỡng hòa vốn `3.82`** không?
   - Lát cắt **Top-20% $d_t$** có giữ/tăng dương không?
   - Có hết đảo dấu trên **`DFlash-Bal`** không?
3. **Rung 2 (Full paper runs):** Chạy Stage 2 + Stage 3 + Stage 4 và hoàn thiện 3 bảng chính: Main Table (RTX 3090 `vdflash_fa`, tách `Decode` vs `End-to-End`), Ablation `2×2` (`LICI × AC-Tree`), và Ablation tách từng loss (`L_adj`, `L_edge`, `Top-M KL + d_t`, `Platt + N_tree`).

---

## 7. Checklist Ranh Giới An Toàn Khi Viết Paper
- Không gọi đầu ra BF16 chuỗi dài ~240 token là *"bit-exact lossless"* — báo cáo `Video-MME MCQ 100% parity` (56.0%) kèm giải thích sai số BF16.
- Luôn tách rõ **`Decode Speedup`** và **`End-to-End Speedup`** (gồm ViT + Prefill).
- Luôn ghi rõ **GPU + attention backend** (`RTX 3090`, `vdflash_fa` vs `sdpa`) trên mọi bảng `ms/tok`.
- Với `CoTree-DFlash`, mọi số `τ_eff` và `ms/tok` chỉ được điền sau khi chạy thực nghiệm thật (tuyệt đối không điền trước số dự đoán).
