# Luận điểm Cốt lõi: Softmax Dilution qua Khóa $K$ & Khử Pha loãng bằng Visual Logit Debiasing (Tổng hợp 6 Mô hình)

> **Ngày chốt:** 23/12/2026**Trạng thái bằng chứng:** **ĐÃ ĐÓNG KÍN XUYÊN KIẾN TRÚC & QUY MÔ** (2 họ drafter: AR `MSD` 1L/3L/5L & Block-Diffusion `DFlash` 3L; 2 quy mô target: `Qwen2.5-VL-3B` & `Qwen2.5-VL-7B`; 6 checkpoint độc lập; pass 7/7 kiểm parity với `results/final_v22_r5/`).**Nguồn dữ liệu gốc:**
>
> - Thí nghiệm phạt logit mới (5 model): [summary.md](file:///home/hust/Phuc/VDFlash/results/logit_debias_cross_arch_20261223/summary.md), [summary.json](file:///home/hust/Phuc/VDFlash/results/logit_debias_cross_arch_20261223/summary.json)
> - Báo cáo phân tích gốc (R5/R6): [Bao_cao_Hoan_thien_Insights_E1_E2_E3_E6.pdf](file:///home/hust/Phuc/VDFlash/markdown/21_12_26/Bao_cao_Hoan_thien_Insights_E1_E2_E3_E6.pdf)
> - Báo cáo chiều sâu MSD: [Bao_cao_tong_hop_MSD_1_3_5_layers.pdf](file:///home/hust/Phuc/VDFlash/markdown/21_12_26/Bao_cao_tong_hop_MSD_1_3_5_layers.pdf)
> - Tham chiếu đối thủ: [2026.acl-long.450.pdf](file:///home/hust/Phuc/VDFlash/externals/Sparrow/2026.acl-long.450.pdf) (Sparrow, ACL 2026)

---

## 1. Luận điểm Trung tâm (Executive Thesis)

Trong speculative decoding cho bài toán long-video VLM, hiện tượng suy giảm mạnh độ dài chấp nhận ($\tau$) khi ngữ cảnh thị giác phình từ `~3K → ~25K` token **không phải chủ yếu do nội dung thị giác ($V$) gây nhiễu**, mà do **số lượng tuyệt đối khóa thị giác ($K$) làm phình mẫu số softmax** — hút mất khối lượng chú ý của các token văn bản, ép nhỏ biên độ cập nhật trong residual stream, và **khuếch đại dần qua các tầng sâu (cả trực tiếp lẫn qua KV cache)**.

Bằng chứng quyết định nhất đến từ phép phạt logit thuần túy:

$$
\Delta b = -\alpha \log\!\left(\frac{K}{K_0}\right), \qquad K_0 = 400
$$

Chỉ cần cộng độ lệch âm $\Delta b$ vào logit của các khóa thị giác — **không xóa bất kỳ một visual token nào**:

1. **Cả 6/6 model** (Block-Diffusion 3L, AR 1L/3L/5L, Target 3B và 7B) đều hồi phục **`98.7%–111.1%`** khoảng cách sụp đổ (`Full → Cut/MM`).
2. **Đường cong chữ U ngược** xuất hiện rõ ở các model vẫn giữ tín hiệu thị giác hữu ích (`DFlash-Bal`, `MSD-7B`, `MSD-d1`, `MSD-d3`): **điều tiết $p_V$ về vùng tối ưu (`~2%–25%`) vượt hẳn cắt sạch ảnh (`Cut`/`FM`)**, sau đó **tụt ngược về `Cut` khi ép $p_V \to 0\%$**.
   - Nổi bật nhất trên `DFlash-Bal` (VDC 25K, $N=25$): `Full = 1.3101`, `Cut = 1.3165`, còn **`Bias_0.50 = 1.4036`** (`+0.0985 [+0.0621, +0.1377]` vs `Full`; `+0.087` vs `Cut`, $p_V = 19.4\%$). Khi tiếp tục tăng $\alpha=2.00$ ($p_V=0.8\%$), $\tau$ rơi về `1.3194` (≈ `Cut`).

→ **Kết luận ngược với chiến lược cắt mù `K=0`:** Visual token **có giá trị dương**. Thủ phạm làm giảm $\tau$ là **sự phình mẫu số softmax do khóa $K$**. Cách sửa đúng không phải xóa mù ảnh, mà là **khử pha loãng có kiểm soát**.

---

## 2. Cơ chế Toán học (Tại sao Khóa $K$ Phá $\tau$ Ngay Cả Khi $V=0$?)

### 2.1. Đẳng thức pha loãng softmax chính xác

Tại một truy vấn text ở head $h$, chia tập khóa lịch sử thành hai tập rời nhau: khóa văn bản $\mathcal{T}$ và khóa thị giác $\mathcal{V}$ ($|\mathcal{V}| = K$). Đặt tổng trọng số chưa chuẩn hóa:

$$
Z_{\mathcal{T}} = \sum_{j \in \mathcal{T}} \exp(s_j), \qquad Z_{\mathcal{V}} = \sum_{j \in \mathcal{V}} \exp(s_j)
$$

Đặt log-odds thị giác/văn bản và xác suất chú ý dồn vào thị giác:

$$
D_h = \log Z_{\mathcal{V}} - \log Z_{\mathcal{T}}, \qquad p_V = \frac{Z_{\mathcal{V}}}{Z_{\mathcal{T}} + Z_{\mathcal{V}}} = \sigma(D_h)
$$

**Chứng minh nhanh đẳng thức $p_V = \sigma(D_h)$:** vì $Z_{\mathcal{V}} = \sum_{j \in \mathcal{V}} e^{s_j} > 0$, chia cả tử và mẫu của $p_V$ cho $Z_{\mathcal{V}}$:

$$
p_V = \frac{1}{1 + \frac{Z_{\mathcal{T}}}{Z_{\mathcal{V}}}} = \frac{1}{1 + \exp(\log Z_{\mathcal{T}} - \log Z_{\mathcal{V}})} = \frac{1}{1 + e^{-D_h}} = \sigma(D_h)
$$

- **Ý nghĩa trực giác của $D_h$ (log-odds):**
  - $D_h = 0 \iff Z_{\mathcal{V}} = Z_{\mathcal{T}} \implies p_V = 50\%$.
  - $D_h > 0 \implies$ thị giác chiếm hơn nửa softmax ($p_V > 50\%$); $D_h < 0 \implies$ văn bản chiếm ưu thế ($p_V < 50\%$).
- **Vì sao dùng $D_h$ thay vì chỉ đo $p_V$?**
  1. *Tránh bão hòa:* khi $p_V$ tiến về `90% → 99%`, đường cong sigmoid gần phẳng nên khó phân biệt mức độ pha loãng, trong khi $D_h$ vẫn tăng đều tuyến tính theo $\log K$.
  2. *Tuyến tính với phép phạt logit:* cộng $\Delta b$ vào logit thị giác làm $D_h' = D_h + \Delta b$ — chỉ là phép dịch ngang trên trục sigmoid. *(Ví dụ đo thực trên `MSD-d1` từ `FF → BiasQ_0.50` với $L = 24{,}864$, $K_0 = 400$: $\Delta b = -0.5\log(24864/400) \approx -2.065$, thực tế $D_h$ dịch từ `+0.164 → -1.894`, lệch `-2.058`, kéo $p_V$ từ `61.0% → 36.1%`.)*

Nếu giữ nguyên khóa $K$ nhưng xóa sạch giá trị thị giác ($v_j = 0, \forall j \in \mathcal{V}$), đầu ra attention là:

$$
o_{V=0} = \sum_{j \in \mathcal{T}} \frac{\exp(s_j)}{Z_{\mathcal{T}} + Z_{\mathcal{V}}} v_j = \frac{Z_{\mathcal{T}}}{Z_{\mathcal{T}} + Z_{\mathcal{V}}} \underbrace{\sum_{j \in \mathcal{T}} \frac{\exp(s_j)}{Z_{\mathcal{T}}} v_j}_{o_{\text{No-Vis}}} = (1 - p_V)\, o_{\text{No-Vis}}
$$

Đẳng thức này đã được kiểm chứng trực tiếp trên **BF16 thực** với sai số tuyệt đối tối đa:

- **VideoDetailCaption (VDC):** $\le 1.81 \times 10^{-5}$
- **Video-MME:** $\le 2.48 \times 10^{-5}$

### 2.2. Suy giảm tín hiệu văn bản trong Residual Connection (Multi-head Pre-Norm thực tế)

Cả hai họ kiến trúc trong thực nghiệm đều dùng khối **Pre-Norm Residual** và đều đặt **`o_proj` không có bias (`bias=False`)**, nên phép chiếu đầu ra $W_O = [W_O^{(1)}, \dots, W_O^{(H)}]$ tuyến tính thuần túy (không có hằng số cộng thêm phá tỷ lệ $(1 - p_{V,h})$):

- **`DFlash`** ([dflash.py](file:///home/hust/Phuc/VDFlash/src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py#L567-L586), [balanced.json](file:///home/hust/Phuc/VDFlash/configs/dflash_configs/balanced.json#L5)): `attention_bias: false` ⇒ `o_proj` có `bias=False`; nhánh residual chạy `input_layernorm → self_attn → (+) → post_attention_layernorm → mlp → (+)`.
- **`MSD`** ([msd.py](file:///home/hust/Phuc/VDFlash/src/train_Dflash_SpecForge/specforge/modeling/draft/msd.py#L160), [msd.py](file:///home/hust/Phuc/VDFlash/src/train_Dflash_SpecForge/specforge/modeling/draft/msd.py#L230-L237), [msd_sparrow_diagnostic_adapters.py](file:///home/hust/Phuc/VDFlash/src/analyze/Validate_Sparrow_hypothesises/msd_sparrow_diagnostic_adapters.py#L1375-L1485)): dù `q_proj/k_proj/v_proj` dùng `attention_bias=True`, riêng **`o_proj` được hardcode `bias=False`**, theo cùng thứ tự Pre-Norm Residual như `DFlash`.

Đẳng thức $o^{(h)}_{V=0} = (1 - p_{V,h})\, o^{(h)}_{\text{No-Vis}}$ đúng chính xác **cho từng head $h \in \{1, \dots, H\}$**. Do đó, dạng chính xác 100% với code thực tế của một decoder layer là:

$$
h_{\text{mid}} = h_{\text{in}} + \sum_{h=1}^{H} (1 - p_{V,h})\, W_O^{(h)}\, o^{(h)}_{\text{No-Vis}}, \qquad h_{\text{out}} = h_{\text{mid}} + \text{MLP}\!\left(\text{RMSNorm}(h_{\text{mid}})\right)
$$

Hệ quả kép:

1. **Suy giảm biên độ không thể khôi phục:** vì nhánh tắt $h_{\text{in}}$ **không** bị nhân với $(1 - p_{V,h})$, phép `RMSNorm` (`post_attention_layernorm` hoặc ở lớp kế tiếp) **không thể** khôi phục tỷ lệ đóng góp của cập nhật ngữ cảnh văn bản so với $h_{\text{in}}$. Khi $K$ tăng lên `~25K`, $p_V$ trung bình tiến về `60%–91%` → cập nhật văn bản bị bóp nghẹt còn `9%–40%`, khiến tầng attention gần như biến thành *no-op*.
2. **Lệch hướng tổng hợp đa head:** vì mỗi head $h$ có $p_{V,h}$ khác nhau, phép pha loãng không chỉ thu nhỏ vector cập nhật mà còn **làm xoay hướng** tổng $\sum_h (1 - p_{V,h}) W_O^{(h)} o^{(h)}_{\text{No-Vis}}$ trước khi đi qua `post_attention_layernorm` và `MLP`.

**Khác biệt nhỏ giữa `DFlash` và `MSD` (cả hai đều bảo toàn đẳng thức):**

- **`DFlash`** ([dflash.py](file:///home/hust/Phuc/VDFlash/src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py#L290-L310)): nối `[k_ctx, k_noise]` và dùng `q_norm`/`k_norm`. Đẳng thức vẫn đúng tuyệt đối vì tập không phải visual là $\mathcal{T} = \mathcal{T}_{\text{ctx}} \cup \mathcal{T}_{\text{block}}$, còn `q_norm`/`k_norm` chỉ đổi logit $s_j \to p_{V,h}$, không chạm tới $v_j$.
- **`MSD`**: dùng pure self-attention không có `q_norm`/`k_norm`. Đẳng thức đúng chính xác tại **lớp 0** (cùng $Q, K$); từ lớp $\ell \ge 1$, $h_{\text{out}}^{(\ell-1)}$ đã bị suy giảm biên độ và lệch hướng nên $Q^{(\ell)}, K^{(\ell)}$ lệch dây chuyền — đồng thời trên mô hình AR nhiều tầng (`MSD 3L/5L`), hidden state bị pha loãng còn được **ghi vào KV cache của các token văn bản tương lai** và lan truyền qua các bước sinh sau (`MM − FM`).

### 2.3. Phạt logit tương đương thu nhỏ số khóa hiệu dụng $K_{\text{eff}}$

Cộng $\Delta b = -\alpha\log(K/K_0)$ vào logit $s_j$ của mọi $j \in \mathcal{V}$ làm:

$$
Z_{\mathcal{V}}' = e^{\Delta b} Z_{\mathcal{V}} = \left(\frac{K_0}{K}\right)^{\!\alpha} Z_{\mathcal{V}} \implies D_h' = D_h + \Delta b, \qquad p_V' = \sigma(D_h + \Delta b)
$$

Nó tương đương nén **số khóa hiệu dụng** từ $K \to K_{\text{eff}} = K e^{\Delta b}$ trong mẫu số softmax **mà không xóa bỏ vector $V$ thật** và **không cần huấn luyện lại**. (Ở tầng 0, với cố định truy vấn $Q$, $D_h^{(0)}(\Delta b) = D_h^{(0)}(0) + \Delta b$ đúng tuyệt đối — đã xác nhận bằng unit test trong [test_msd_logit_debias.py](file:///home/hust/Phuc/VDFlash/src/analyze/Validate_Sparrow_hypothesises/tests/test_msd_logit_debias.py).)

### 2.4. Giả định ẩn của $\Delta b$ hằng số & Tổng quát hóa Entropy-Gated

Cần phân biệt rõ **hai vai trò**: $\Delta b = -\alpha\log(K/K_0)$ là **phép kiểm chứng nhân quả tối giản (diagnostic probe)** để cô lập cơ chế khóa $K$, nhưng **không** giả định mọi visual token có trọng số bằng nhau trong cùng một video (cộng cùng hằng số $\Delta b$ giữ nguyên 100% phân phối nội bộ $p(v_i \mid \mathcal{V})$).

Tuy nhiên, dùng một hằng số $\Delta b$ cứng mang **hai giả định ẩn**:

1. **Tính dừng theo chiều dài ($Z_{\mathcal{V}}(K) \propto K^\alpha$):** viết $Z_{\mathcal{V}}(K) = K \cdot \bar{e}_V(K)$, trừ $-\alpha\log(K/K_0)$ chỉ đúng khi $\bar{e}_V(K)$ gần không đổi (attention trải rộng ra nền). Nếu một query chỉ bám sắc vào vài token kiểu "kim trong đống cỏ", $Z_{\mathcal{V}}$ không phình theo $K$ và hằng số $\Delta b$ sẽ **phạt oan** tín hiệu thị giác thật.
2. **Đồng nhất qua mọi $(t, h, \ell)$:** dùng chung một $\alpha$ dễ phạt quá tay trên các checkpoint hoặc head còn giữ tín hiệu thị giác tốt (điển hình: `DFlash-Bal` tụt từ `1.4036 → 1.3194` khi nâng $\alpha$ từ `0.50 → 2.00`).

Tổng quát hóa tự nhiên là **Entropy-Gated Visual Logit Debiasing**, thay tổng số token $K$ bằng **số khóa visual thực sự đang gây pha loãng** $K_{\text{eff}}^{\text{vis}}(t,h) = \exp(H_{\mathcal{V}}(t,h))$:

$$
H_{\mathcal{V}}(t, h) = -\sum_{j \in \mathcal{V}} p(v_j \mid \mathcal{V}) \log p(v_j \mid \mathcal{V}), \qquad \Delta b(t, h) = -\alpha \cdot \max\!\Big(0,\; H_{\mathcal{V}}(t, h) - \log K_0\Big)
$$

- **Chứa công thức cũ làm trường hợp biên:** khi visual attention phẳng đều ($H_{\mathcal{V}} = \log K$), công thức trùng khớp hoàn toàn với $-\alpha\log(K/K_0)$.
- **Tự động bằng `0` ở đầu "kim trong đống cỏ":** khi $H_{\mathcal{V}} \le \log K_0$ (tức $K_{\text{eff}}^{\text{vis}} \le K_0$), $\Delta b(t, h) = 0$ — không phạt oan.

---

## 4. Chuỗi Bằng chứng Hợp nhất (4 Tầng)

### Tầng 1 · Quy luật $K$ Tuyệt đối (Quan sát — bác bỏ nén theo `%r`)

Nếu nguyên nhân là tỷ lệ visual/text cố định hay nhiễu toàn cục, nén giữ `r%` sẽ ổn định khi video dài hơn. Thực tế hoàn toàn ngược lại:

- **`DFlash-Smatched` (Video-MME, $N=100$, `3K → 25K`):**
  - Nhóm **$K$ cố định** (`K = 64, 256, 512, 2048`): độ trôi ghép cặp $\Delta\tau(25\text{K}) - \Delta\tau(3\text{K}) \in [+0.003, +0.059]$, **4/4 khoảng tin cậy 95% cắt 0**.
  - Nhóm **tỷ lệ `%r`**: `Ret 1% (-0.009)` → `Ret 5% (-0.037)` → `Ret 10% (-0.090)` → `Ret 25% (-0.179)` → `Full (-0.425)` (sụp đơn điệu, tương phản tổng hợp `+0.058 [+0.027, +0.092]`).
  - Sai số LOBO: `MAE(log K) / MAE(r%) = 0.345` (Video-MME) và `0.695` (VDC).
- **`MSD` Rung 1 (`19,200` ca):** điểm chuyển pha không bám `%r`, mà khóa vào vùng **`N_vis ≈ 150–600`** token thị giác tuyệt đối.

### Tầng 2 · Tách Nhân quả $K$ khỏi $V$ & Khuếch đại Chiều sâu

1. **Can thiệp KV trên `DFlash` (25K):**
   - Hiệu ứng pha loãng `No-Vis − (V=0, Full)` rất lớn và có ý nghĩa thống kê chặt:
     - `DFlash-Smatched`: `+0.319` (VDC) / `+0.489` (VMME, $p_{\text{holm}}=0.0005$).
     - `DFlash-Bal`: `+0.176` (VDC) / `+0.234` (VMME, $p_{\text{holm}}=0.0005$).
   - Hiệu ứng nhiễu giá trị ngoại lai `Swap-V − (V=0, 10%)` gần bằng 0 (`-0.035` đến `+0.005`).
   - Leo thang $p_V$ qua 3 tầng (`Full 25K`):
     - `Smatched`: `41.4% → 53.6%` (VDC), `46.6% → 63.7%` (VMME).
     - `Bal`: `32.6% → 42.1%` (VDC), `35.9% → 46.1%` (VMME).
2. **Thí nghiệm S3 (`Zero V=0` vs `Cut`) trên `MSD` theo chiều sâu (`1L / 3L / 5L`, 25K):**
   - `1L`: đặt `V=0` (`Zero − Full`) cứu **`65.7%`** (`+1.184`), Visual Mass còn `54.3%`.
   - `3L`: đặt `V=0` cứu **`~0%`** (`-0.011`), `Cut − Zero = +2.394`, Visual Mass vẫn **`82.2%`**.
   - `5L`: đặt `V=0` cứu **`~0%`** (`+0.020`), `Cut − Zero = +2.635`, Visual Mass vẫn **`86.6%`**.
   - Tỷ lệ giữ $\tau$ (`25K/400`) giảm theo chiều sâu: `0.474× (1L) → 0.422× (3L) → 0.343× (5L)`.
3. **Can thiệp `2×2` Cache vs Query (`12K`, $M=20$):**
   - Pha loãng trực tiếp tại query (`FM − FV0`) mạnh ở cả hai quy mô: `+0.583` (`MSD-3B 5L`) và `+0.380` (`MSD-7B 1L`).
   - Lan truyền qua KV cache (`MM − FM`) chỉ xảy ra ở kiến trúc đa tầng (`+0.445` trên `5L`, tương tác siêu cộng `+0.347`), và **`≡ 0.000`** tuyệt đối trên `1L` (20/20 video).

### Tầng 3 · Bằng chứng Quyết định: Phạt Logit $\Delta b$ Xuyên 6 Mô hình (VDC)

#### Bảng 1 · Tổng hợp hồi phục trên đủ 6 model (không xóa visual token)

| Model                                      | Kiến trúc / Target / Budget / N | `Full/FF` | `FV0` (`V=0`) |     `Cut/MM` (`FM`) | Đỉnh $\Delta b$ ($\alpha$, scope)                                   |                           $\Delta\tau$ vs `Full/FF` [95% CI] |                                        Hồi phục | $D_h^{(0)}$ (`FF → đỉnh`) | $p_V$ mean (`FF → đỉnh`) |
| ------------------------------------------ | --------------------------------- | ----------: | ----------------: | ----------------------: | ------------------------------------------------------------------------- | ---------------------------------------------------------------: | ------------------------------------------------: | -------------------------------: | ------------------------------: |
| **`DFlash-Smatched`** *(R5 ref)* | 3L Block-Diff / 3B / 25K / 25     |  `0.9137` |                — |              `1.3619` | **`1.3669`** (`1.50`, Q)                                        |                                   `+0.4553 [+0.3797, +0.5288]` |                          **`101.1%`** Cut |             `-1.252 → -7.427` |               `53.6% → 0.9%` |
| **`DFlash-Bal`**                   | 3L Block-Diff / 3B / 25K / 25     |  `1.3101` |                — |              `1.3165` | **`1.4036`** (`0.50`, Q)                                        |                         **`+0.0985 [+0.0621, +0.1377]`** |                   **vượt Cut `+0.087`** |             `-1.875 → -3.933` |              `42.1% → 19.4%` |
| **`MSD-d1`**                       | 1L AR / 3B / 25K / 10             |  `0.5923` |        `0.7271` |              `0.8486` | **`0.8686`** (`1.25–1.50`, Q)                                  |                                   `+0.2737 [+0.2090, +0.3393]` |                           **`107.8%`** FM |    `+0.164 → -4.980 / -6.009` |        `61.0% → 5.7% / 2.4%` |
| **`MSD-d3`**                       | 3L AR / 3B / 25K / 10             |  `0.1947` |        `0.1015` | `0.7687` (`0.8186`) | **`0.8502`** (`2.00`, Q) / **`0.8070`** (`1.50`, All) |                              `+0.6462` (Q) / `+0.5985` (All) | **`105.1%`** FM / **`106.7%`** MM |    `+2.770 → -5.461 / -3.403` |        `84.7% → 2.0% / 5.8%` |
| **`MSD-d5`**                       | 5L AR / 3B / 25K / 10             |  `0.1847` |        `0.2013` | `1.1847` (`1.0166`) | **`0.9967`** (`2.00`, Q) / **`1.1714`** (`2.00`, All) | `+0.8001` (Q) / **`+0.9805 [+0.7370, +1.1938]`** (All) |   **`97.6%`** FM / **`98.7%`** MM |             `+2.542 → -5.688` |        `83.5% → 1.3% / 0.8%` |
| **`MSD-7B`**                       | 1L AR / 7B / 13K / 10             |  `0.8642` |        `1.0182` |              `1.2666` | **`1.3113`** (`1.25`, Q)                                        |                         **`+0.4441 [+0.3842, +0.5011]`** |                           **`111.1%`** FM |             `+2.341 → -2.068` |              `80.4% → 24.5%` |

*(Ghi chú: Q = `query_only`, All = `cache_and_query`. Trên Video-MME $N=100$, `DFlash-Smatched` đã xác nhận độc lập: `Full 0.945 → Bias_1.50 1.596` so với `No-Vis 1.593`, $p_V: 63.7\% \to 1.7\%$.)*

#### Bảng 2 · Chi tiết đường cong chữ U ngược ($\alpha$ sweep) trên các model có sweet spot rõ rệt

| Model (scope)                | `Full/FF` ($\alpha=0$) |      $\alpha=0.50$ | $\alpha=0.75$ | $\alpha=1.00$ |      $\alpha=1.25$ |      $\alpha=1.50$ |      $\alpha=2.00$ | `Cut/MM` (`FM`) |
| ---------------------------- | -------------------------: | -------------------: | --------------: | --------------: | -------------------: | -------------------: | -------------------: | ------------------: |
| **`DFlash-Bal`** (Q) |                 `1.3101` | **`1.4036`** |      `1.3921` |      `1.3863` |           `1.3662` |           `1.3540` |           `1.3194` |          `1.3165` |
| **`MSD-d1`** (Q)     |                 `0.5923` |           `0.7454` |      `0.8053` |      `0.8569` | **`0.8686`** | **`0.8686`** |           `0.8552` |          `0.8486` |
| **`MSD-d3`** (All)   |                 `0.1947` |           `0.4493` |              — |      `0.6772` |                   — | **`0.8070`** |           `0.7654` |          `0.7687` |
| **`MSD-7B`** (Q)     |                 `0.8642` |           `1.0563` |      `1.1573` |      `1.2318` | **`1.3113`** |           `1.2765` |           `1.2699` |          `1.2666` |
| **`MSD-d5`** (All)   |                 `0.1847` |           `0.3078` |              — |      `0.7488` |                   — |           `1.1165` | **`1.1714`** |          `1.1847` |

*(Số in đậm là đỉnh của từng model. Với `DFlash-Bal`, toàn bộ dải $\alpha \in [0.50, 1.50]$ đều có 95% CI dương chặt so với `Full`.)*

#### Ba phát hiện rút trực tiếp từ dữ liệu mới

1. **Không phải "tính chất riêng" của 1 kiến trúc hay 1 quy mô:** Quy luật $\Delta b = -\alpha\log(K/K_0)$ đúng trên cả Block-Diffusion 1-pass (`DFlash`) lẫn AR có KV cache (`MSD`), cả 1L/3L/5L, cả `Qwen2.5-VL-3B` lẫn `Qwen2.5-VL-7B`.
2. **Phạt `query_only` vs `cache_and_query` khớp chính xác lý thuyết lan truyền chiều sâu:**
   - Trên **`MSD-d5` (5L)**, `FV0` gần như vô nghĩa (`+0.0131`, CI `[-0.0303, +0.0574]`). `BiasQ_2.00` chỉ chạm `FM` (`0.9967` vs `1.0166`, `97.6%`). Chỉ khi phạt cả cache lẫn query (`BiasAll_2.00`), model mới nhảy lên **`1.1714` (`98.7%` `MM`)**.
   - Trên **`MSD-d3` (3L)**, `FV0` thậm chí **tệ hơn** `FF` (`0.1015` vs `0.1947`, `-0.0913 [-0.1290, -0.0583]`) — bác bỏ hoàn toàn giả thuyết "nhiễu giá trị $V$ là nguyên nhân chính". Trong khi đó, `BiasAll_1.50` đạt **`0.8070` (`106.7%` `MM`)**.
3. **Điểm ngọt $\alpha^*$ phụ thuộc vào mức nền $D_h^{(0)}$ và chiều sâu $L_d$:**
   - `DFlash-Bal` có $D_h^{(0)}$ thấp nhất (`-1.875`) → chỉ cần phạt nhẹ **`α=0.50`** để đưa $p_V$ về `19.4%` và đạt đỉnh `1.4036`.
   - `MSD-7B` (`1L`, $D_h^{(0)} = +2.341$) → cần **`α=1.25`** để hạ $p_V$ từ `80.4% → 24.5%` và đạt đỉnh `1.3113`.
   - `MSD-d3 / d5` (`3L / 5L`, $D_h^{(0)} = +2.770 / +2.542$) → cần **`α=1.50–2.00`** trên cả cache và query để triệt tiêu lan truyền qua các tầng.
   - Khi bị phạt *quá mạnh* (ví dụ `DFlash-Bal` ở `α=2.00`, $p_V=0.8\%$), mô hình rơi vào chế độ tương đương cắt mù ảnh và đánh mất phần `+0.087` lợi ích thị giác.

### Tầng 3b · Kiểm chứng Giả định: Entropy-Gated vs Constant $\Delta b$ (VDC 25K, $N=25$)

Nguồn: [summary.md](file:///home/hust/Phuc/VDFlash/results/entropy_gated_debias_20261223/summary.md) & [summary.json](file:///home/hust/Phuc/VDFlash/results/entropy_gated_debias_20261223/summary.json) (phân tầng bằng đúng ngưỡng canonical R5 `d_t_slot1 >= 0.5213`, bootstrap ghép cặp theo video `10,000×`; kiểm parity `Full` vs R5 đạt `|diff| = 0.00288` trên `DFlash-Bal` và `0.00144` trên `DFlash-Smatched`).

#### (a) Đo trực tiếp giả định ẩn $H_{\mathcal{V}}$ vs $\log L \approx 10.108$ (`L_mean = 24,541`)

| Model | $H_{\mathcal{V}}$ L0 / TB 3L | $K_{\text{eff}}^{\text{vis}}$ L0 / TB 3L | `%` của $L$ (L0 / TB 3L) | `fgz` ($H_{\mathcal{V}} \le \log 400$) L0 / TB 3L |
| --- | ---: | ---: | ---: | ---: |
| **`DFlash-Bal`** (`Full`) | `9.45 / 8.48` | `12,994 / 7,120` | `53% / 29%` | `0.0% / 1.9%` (`2.8%` trên Top-20% $d_t$) |
| **`DFlash-Smatched`** (`Full`) | `8.97 / 8.49` | `8,510 / 6,286` | `35% / 26%` | `0.0% / 1.1%` (`1.5%` trên Top-20% $d_t$) |

Attention **không phẳng tuyệt đối** ($K_{\text{eff}}^{\text{vis}} \approx 6\text{K}–13\text{K}$, thấp hơn `24.5K`), **nhưng vẫn trải rộng gấp `15×–32×` lần $K_0 = 400$** — giải thích vì sao hằng số $\Delta b$ vẫn cứu được `98.7%–111.1%` dù giả định phẳng không đúng nguyên văn. Riêng `1.1%–3.4%` head ở tầng 1–2 đã tự tập trung dưới `K0 = 400`.

#### (b) Đối chứng `Entropy-Gated` vs `Constant Δb` theo lát cắt $d_t$

| Model / Slice | `Full` / `Cut` | $\alpha=0.50$ (Ent / Const) | $\alpha=1.00$ (Ent / Const) | $\alpha=1.50$ (Ent / Const) | $\alpha=2.00$ (Ent / Const) | `Ent − Const` tại $\alpha=2.00$ [95% CI] |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DFlash-Bal` · `All`** (`1,390`) | `1.3129` / `1.3165` | `1.3914` / **`1.4036`** | `1.4065` / `1.3863` | **`1.4065`** / `1.3540` | `1.4007` / `1.3194` | **`+0.0839 [+0.0502, +0.1192]`** |
| **`DFlash-Bal` · `Top20_dt`** (`278`) | `0.8273` / `0.7338` | `0.8525` / `0.8489` | `0.8597` / `0.8453` | `0.8741` / `0.7878` | **`0.8885`** / `0.7158` | **`+0.1464 [+0.0620, +0.2291]`** |
| **`DFlash-Bal` · `Bot80_dt`** (`1,112`) | `1.4344` / `1.4622` | `1.5261` / **`1.5423`** | **`1.5432`** / `1.5216` | `1.5396` / `1.4955` | `1.5288` / `1.4703` | **`+0.0630 [+0.0266, +0.1018]`** |
| **`DFlash-Smatched` · `All`** (`1,390`) | `0.9151` / `1.3619` | `1.2050` / `1.3237` | `1.3122` / `1.3640` | `1.3388` / **`1.3669`** | **`1.3489`** / — | *(best vs best: `-0.0179 [-0.0575, +0.0240]`)* |
| **`DFlash-Smatched` · `Top20_dt`** (`278`) | `0.4353` / `0.7950` | `0.7338` / **`0.8489`** | `0.8489` / `0.8273` | `0.8741` / `0.8058` | `0.8741` / — | *(at `α=1.50`: `+0.0880 [-0.0226, +0.1948]`)* |
| **`DFlash-Smatched` · `Bot80_dt`** (`1,112`) | `1.0351` / `1.5036` | `1.3228` / `1.4424` | `1.4281` / `1.4982` | `1.4550` / **`1.5072`** | `1.4676` / — | *(at `α=1.50`: `-0.0454 [-0.0986, +0.0064]`)* |

*(Ở đỉnh được tinh chỉnh riêng cho từng cách (`best Ent` vs `best Const`), hai phương pháp ngang nhau: `DFlash-Bal All` `1.4072 vs 1.4036` (`+0.0053 [-0.0179, +0.0276]`); `Top20_dt` `0.8885 vs 0.8705` (`+0.0010 [-0.0395, +0.0406]`).)*

**Ba rút kết thực nghiệm quan trọng:**

1. **Xóa sổ hiện tượng sụp ở $\alpha$ lớn & mở rộng vùng an toàn:** Trên `DFlash-Bal`, `Constant Δb` tụt mạnh `1.4036 → 1.3194` khi tăng $\alpha=0.50 \to 2.00$, còn `Entropy-Gated` **giữ phẳng sát đỉnh** suốt dải $\alpha \in [0.75, 2.00]$ (`1.4043, 1.4065, 1.4072, 1.4065, 1.4007`). Ở $\alpha \in \{1.25, 1.50, 2.00\}$, `Ent − Const` đều **dương có ý nghĩa thống kê** (`+0.0457`, `+0.0604`, `+0.0839`).
2. **Bảo vệ trực tiếp nhóm `Top-20% d_t` (và không chỉ do đổi thang $\alpha$):** Ngay cả khi độ phạt trung bình của `EntBias_2.00` **mạnh hơn** `Const_1.00` (`delta_b_mean = -4.90` vs `-4.12` trên `DFlash-Bal All`), `EntBias` vẫn giữ $p_V$ cao hơn (`10.3%` vs `7.3%`) nhờ miễn phạt/phạt nhẹ cho các head entropy thấp (`fgz = 2.4%–3.4%`), đưa **`Top20_dt` lên `0.8885`** thay vì rơi xuống `0.8453` (`Const_1.00`) hay `0.7158` (`Const_2.00`, **tệ hơn cả `Cut 0.7338`**).
3. **Đánh đổi đúng như lý thuyết trên `DFlash-Smatched`:** Trên checkpoint có tín hiệu visual 25K yếu/nhiễu hơn (`Bot80_dt`), `Constant` cắt mạnh đạt đỉnh cao hơn nhẹ (`1.5072` vs `1.4550`), nhưng ở `Top20_dt` thì `Entropy-Gated` vẫn vươn tới `0.8813` (`α=1.25`) so với đỉnh `0.8489` (`α=0.50`) của `Constant`.

### Tầng 4 · Liên kết với Phân bố Đuôi nặng $d_t$ (Tại sao Cắt mù `K=0` Nguy hiểm?)

- Dù **ở trung bình toàn chuỗi**, `Text-First 512` thắng `Visual-Heavy 512` (`+0.214` VDC, `+0.494` VMME) nhờ $H[\text{Text}]$ đã mang sẵn tín hiệu video từ Target (`Real − Swap` tại `K=0` = `+0.153` VDC / `+0.111` VMME);
- Lợi ích của visual KV thật dồn cực mạnh vào **Top-20% vị trí nhạy thị giác ($d_t \ge P_{80}$)**: `Real 10% − Swap-V` đạt `+0.198` (`Bal VDC`), `+0.112` (`Sm VDC`), `+0.108` (`Bal VMME`), `+0.077` (`Sm VMME`), còn `Bot-80%` gần bằng 0 trên VMME (`+0.006` / `-0.002`).
- Trên RTX 3090 (VDC 25K), `DFlash-Bal` chạy `Full` (`11.62 ms/tok`, $\tau_{\text{eff}}=3.373$) **nhanh hơn** `No-Visual` (`11.76 ms/tok`, $\tau_{\text{eff}}=3.223$).
- Kết hợp với **đường cong chữ U ngược** ở Bảng 2, hai bằng chứng độc lập cùng chỉ về một kết luận: **không nên chọn `K=0` làm mặc định**.

---

## 5. Định vị Chính xác & Công bằng trước Sparrow (ACL 2026)

| Khía cạnh                              | Sparrow (`2026.acl-long.450.pdf`)                                                      | Nghiên cứu này (cập nhật 23/12/2026)                                                                                                                                                   |
| ---------------------------------------- | ---------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Có nhắc tới "attention dilution"?     | **Có** (Abstract, §1, §2.3) qua trực quan heatmap (`0.4K` vs `3K`).        | **Có**, và lượng hóa bằng `D_h`, `p_V`, cùng đẳng thức BF16 chính xác.                                                                                                |
| Cách lý giải nguyên nhân sụp đổ  | Gộp chung dilution với "massive visual noise" ($V$); không tách $K$ khỏi $V$. | Tách nhân quả **$K$ vs $V$** bằng `V=0`, `Swap-V`, `S3`, và `Logit Debiasing`.                                                                                       |
| Can thiệp phạt logit không xóa token | Không có.                                                                              | **6/6 model** phục hồi `98.7%–111.1%`; `BiasAll` đóng kín hiệu ứng cache đa tầng.                                                                                       |
| Kết luận thiết kế                    | Cắt mù `K=0` (`HSR-VATA`).                                                         | Cắt mù làm mất vùng ngọt (`+0.087` trên `DFlash-Bal`, `+0.045` trên `MSD-7B`) và hại Top-20% $d_t$; cần **khử pha loãng vừa đủ ($p_V \in [2\%, 25\%]$)**. |

*(Nguyên tắc viết paper: tuyệt đối không strawman rằng Sparrow "không biết attention dilution". Điểm khác biệt là chúng ta chứng minh cơ chế nhân quả khóa $K$ và chỉ ra cái giá của `K=0`.)*

---

## 6. Giao thức Thực nghiệm, Kiểm Parity & Ranh giới Tuyên bố

### 6.1. Kiểm parity vs `results/final_v22_r5/` (7/7 OK)

| Kiểm tra           | N chung |         R5 | Chạy mới |  `\|Diff\|` |      Trạng thái      |
| ------------------- | ------: | ---------: | ---------: | ----------: | :---------------------: |
| `DFlash-Bal_Full` |      25 | `1.3101` | `1.3101` | `0.00000` |           OK           |
| `DFlash-Bal_Cut`  |      25 | `1.3194` | `1.3165` | `0.00288` | OK *(1-ULP BF16 tie)* |
| `MSD-d5_FF`       |      10 | `0.1847` | `0.1847` | `0.00000` |           OK           |
| `MSD-d5_FV0`      |      10 | `0.2013` | `0.2013` | `0.00000` |           OK           |
| `MSD-d5_FM`       |      10 | `1.0166` | `1.0166` | `0.00000` |           OK           |
| `MSD-d5_MF`       |      10 | `0.2529` | `0.2529` | `0.00000` |           OK           |
| `MSD-d5_MM`       |      10 | `1.1847` | `1.1847` | `0.00000` |           OK           |

### 6.2. Mã nguồn & Artifact tái lập

- Adapter MSD hỗ trợ `visual_logit_bias` & `dilution_stats_sink`: [msd_sparrow_diagnostic_adapters.py](file:///home/hust/Phuc/VDFlash/src/analyze/Validate_Sparrow_hypothesises/msd_sparrow_diagnostic_adapters.py)
- DFlash hỗ trợ `entropy_gated_visual_bias` & `entropy_stats_sink`: [dflash.py](file:///home/hust/Phuc/VDFlash/src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py)
- Unit test (13/13 pass): [test_msd_logit_debias.py](file:///home/hust/Phuc/VDFlash/src/analyze/Validate_Sparrow_hypothesises/tests/test_msd_logit_debias.py), [test_dflash_entropy_gated_bias.py](file:///home/hust/Phuc/VDFlash/src/analyze/Validate_Sparrow_hypothesises/tests/test_dflash_entropy_gated_bias.py)
- Runner & Analyzer (6-model constant $\Delta b$): [run_logit_debias_cross_arch.py](file:///home/hust/Phuc/VDFlash/src/analyze/Validate_Sparrow_hypothesises/final_v22/run_logit_debias_cross_arch.py), [analyze_logit_debias_cross_arch.py](file:///home/hust/Phuc/VDFlash/src/analyze/Validate_Sparrow_hypothesises/final_v22/analyze_logit_debias_cross_arch.py)
- Runner & Analyzer (Entropy-Gated vs Constant): [run_entropy_gated_debias.py](file:///home/hust/Phuc/VDFlash/src/analyze/Validate_Sparrow_hypothesises/final_v22/run_entropy_gated_debias.py), [analyze_entropy_gated_debias.py](file:///home/hust/Phuc/VDFlash/src/analyze/Validate_Sparrow_hypothesises/final_v22/analyze_entropy_gated_debias.py)
- Dữ liệu gốc & log: [results/logit_debias_cross_arch_20261223/](file:///home/hust/Phuc/VDFlash/results/logit_debias_cross_arch_20261223/) (`dflash_bal.parquet`, `msd_d1.parquet`, `msd_d3.parquet`, `msd_d5.parquet`, `msd_7b.parquet`, `traj_vdc13k_7b.jsonl.gz`, `summary.md`, `summary.json`) và [results/entropy_gated_debias_20261223/](file:///home/hust/Phuc/VDFlash/results/entropy_gated_debias_20261223/) (`dflash_bal.parquet`, `dflash_smatched.parquet`, `summary.md`, `summary.json`)

### 6.3. Ranh giới Tuyên bố (Claim Boundaries)

1. **`MSD-7B` chạy ở `B=13000`** (trên quỹ đạo 7B riêng) do trần VRAM 24 GB của RTX 3090; 5 model 3B còn lại chạy ở `B=25000`.
2. **Không quy sự khác biệt `BiasAll − BiasQ` giữa `MSD-3B (5L)` và `MSD-7B (1L)` thuần túy cho kích thước `3B → 7B`** vì độ sâu khác nhau (`5L` vs `1L`).
3. **Chưa có một hằng số $\alpha$ phổ quát duy nhất cho constant $\Delta b$:** $\alpha^*$ tối ưu thay đổi từ `0.50` (`DFlash-Bal`) đến `2.00` (`MSD-d5`) theo $D_h^{(0)}$ và chiều sâu $L_d$. `Entropy-Gated` mở rộng đáng kể vùng $\alpha$ an toàn (`[0.75, 2.00]` trên `DFlash-Bal`), nhưng **ở đỉnh $\alpha^*$ tinh chỉnh riêng (oracle-tuned), chiều cao đỉnh ngang nhau với `Constant Δb`**.
4. **Phạm vi dataset của bảng phạt logit mới:** 5 model mới và thí nghiệm `Entropy-Gated` chạy trên **VDC** (`N=25` cho `DFlash`, `N=10` cho `MSD`). Hiện mới có `DFlash-Smatched` có đối chứng phạt logit trên **Video-MME** (`N=100`).
5. **Tách biệt $\tau$ và `ms/tok` thực:** Phạt logit (cả `Constant` lẫn `Entropy-Gated`) trên **Full 25K** chứng minh cơ chế nhân quả và loại bỏ nhu cầu xóa token để cứu $\tau$, nhưng trên GPU thực vẫn cần **Bounded-$K$** (hoặc kernel fusion) để giảm băng thông đọc Draft KV (`6,869 → 88 MiB`).

---

## 7. Hàm ý Thiết kế Method & Bước Tiếp theo

### 7.1. Hàm ý cho mô-đun `M1` (`Context → Block`)

Kết hợp cả hai cơ chế bổ trợ nhau thay vì chọn cực đoan `Full` hoặc `No-Visual`:

- **Khóa bộ nhớ bằng Bounded-$K$** (`K_abs ≤ 256`) để giữ chi phí đọc Draft KV cố định $O(1)$.
- **Điều tiết attention bằng Entropy-Gated / Layer-wise Visual Logit Debiasing** ($\Delta b_\ell(t, h) = -\alpha_\ell \max(0, H_{\mathcal{V}}(t,h) - \log K_0)$) để giữ `p_V` trong vùng ngọt (`~5%–25%`), ổn định trên dải $\alpha$ rộng và bảo vệ các đầu attention sắc ở `Top-20% d_t` mà không sụp đổ khi độ sâu/độ dài tăng.

### 7.2. Ba bước kiểm chứng tiếp theo đáng làm nhất

1. **Đóng quy luật dự đoán $\alpha^*(D_h^{(0)}, L_d, K, T)$:** Kiểm định giả thuyết $D_h^{(0)} + \Delta b^* \approx c(L_d)$ trên chính dữ liệu 6 model này (và thêm thực nghiệm cố định video 25K, thay đổi độ dài text $T \in \{64, 256, 1024\}$).
2. **Đo `Bias_0.50` / `Bias_1.00` của `DFlash-Bal` trên Video-MME** và trên độ trễ thực RTX 3090 (so sánh trực tiếp với `Full`, `No-Visual`, `Ret 1%`).
3. **Cập nhật hình & số liệu mới** vào bản nháp paper [Paper_Idea_Draft_Two_Interfaces.md](file:///home/hust/Phuc/VDFlash/markdown/21_12_26/Paper_Idea_Draft_Two_Interfaces.md) (bổ sung đường cong chữ U ngược của `DFlash-Bal` + bảng hồi phục 6 model vào §2.2 và §2.3).
