# Tổng hợp Kết quả Nghiên cứu Sprint (23–28/12/2026)

> **Thư mục báo cáo thống nhất:** `markdown/28_12_26/` (gộp từ `markdown/23_12_26/` và `markdown/24_12_26/`)  
> **Ngày tổng hợp:** 28/12/2026  
> **Phạm vi nghiên cứu:** 4 trụ cột thực nghiệm xuyên 2 họ drafter (Block-Diffusion `DFlash` 3L và Autoregressive `MSD` 1L/3L/5L), 2 quy mô target (`Qwen2.5-VL-3B` và `Qwen2.5-VL-7B`), bao gồm chẩn đoán can thiệp cơ chế, kiểm chứng giá trị thông tin thị giác, tổng quát hóa sang ngữ cảnh text dài, và chẩn đoán toàn diện 3 checkpoint `MSD Video Phase-2` (`15,600` ca).

---

## 1. Mục lục thư mục `markdown/28_12_26/`

### 1.1. Các báo cáo chính trong thư mục này

| Báo cáo | Định dạng | Ngày chốt | Vai trò trong Sprint |
|---|---|---|---|
| [Softmax_Dilution_va_Logit_Debiasing_6_Models.md](Softmax_Dilution_va_Logit_Debiasing_6_Models.md) | Markdown | 23/12/2026 | Trụ cột 1: Chứng minh cơ chế Softmax Dilution qua khóa $K$ và khử pha loãng bằng Visual Logit Debiasing (Constant & Entropy-Gated) trên 6 mô hình. |
| [Visual_tok_co_mang_thong_tin.md](Visual_tok_co_mang_thong_tin.md) | Markdown | 24/12/2026 | Trụ cột 2: 6 nhóm bằng chứng độc lập khẳng định visual token mang thông tin dự đoán hữu ích (phân bố đuôi nặng `Top20_dt`) và phân tách 2 kênh thị giác. |
| [Bao_cao_Text_vs_Visual_Collapse_Threshold.md](Bao_cao_Text_vs_Visual_Collapse_Threshold.md) · [PDF](Bao_cao_Text_vs_Visual_Collapse_Threshold.pdf) | Markdown & PDF | 24/12/2026 | Trụ cột 3: Kiểm chứng sụp đổ `τ` trên text dài (prefill và generated tới 25K, free-running tới 4K) đối xứng với visual dài trên 6 mô hình. |
| [Bao_cao_Tong_hop_MSD_Video_Phase2_1_3_5_layers.md](Bao_cao_Tong_hop_MSD_Video_Phase2_1_3_5_layers.md) · [PDF](Bao_cao_Tong_hop_MSD_Video_Phase2_1_3_5_layers.pdf) | Markdown & PDF | 27/12/2026 | Trụ cột 4: Chẩn đoán toàn diện 3 checkpoint `MSD Video Phase-2` (`d1/d3/d5`, `ep 20`, `1,593` video LLaVA-Video) và đối chiếu với bản train trên ảnh (`ep 40`). |
| `figures/` (30 tệp) | PNG & PDF | 25–27/12/2026 | `F0`–`F11` (PDF + PNG, 300 dpi) cho báo cáo MSD Video Phase-2 và `fig1`–`fig6` (PNG) cho báo cáo Text vs Visual Collapse. |
| `tables/` (13 tệp) | CSV | 27/12/2026 | 13 bảng số liệu `msd_video_*.csv` phục vụ đối chiếu và tái lập báo cáo MSD Video Phase-2. |

### 1.2. Các báo cáo đơn lẻ & tài liệu liên quan ở thư mục anh em

| Tài liệu | Vai trò |
|---|---|
| [Sieu_tonghop_MSD_video_1_3_5_layers/README.md](../Sieu_tonghop_MSD_video_1_3_5_layers/README.md) | Bản siêu tổng hợp `MSD Video Phase-2` tại cấu trúc thư mục theo họ checkpoint (giữ nguyên song song). |
| [Baocao_MSD_d1_video_3B_20261226/bao_cao.md](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) | Báo cáo chẩn đoán chi tiết đơn lẻ `MSD-Qwen2.5VL-3B-d1-video` (1L). |
| [Baocao_MSD_d3_video_3B_20261226/bao_cao.md](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) | Báo cáo chẩn đoán chi tiết đơn lẻ `MSD-Qwen2.5VL-3B-d3-video` (3L). |
| [Baocao_MSD_d5_video_3B_20261226/bao_cao.md](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) | Báo cáo chẩn đoán chi tiết đơn lẻ `MSD-Qwen2.5VL-3B-d5-video` (5L). |
| [Sieu_tonghop_MSD_1_3_5_layers/README.md](../Sieu_tonghop_MSD_1_3_5_layers/README.md) | Đối chứng tham chiếu `MSD Image Phase-2` (`ep 40`). |
| [docs/text_collapse_threshold_design_20261224.md](../../docs/text_collapse_threshold_design_20261224.md) | Thiết kế thực nghiệm chi tiết cho trụ cột Text vs Visual Collapse. |

---

## 2. Bức tranh tổng thể Sprint: Mạch câu hỏi nghiên cứu 4 Trụ cột

```mermaid
flowchart TD
    Q0["Hiện tượng ban đầu: τ sụp mạnh khi ngữ cảnh video dài (3K → 25K)"] --> P1["Trụ cột 1: Softmax Dilution qua khóa K & Logit Debiasing (6 model)"]
    P1 --> P2["Trụ cột 2: Visual token có mang thông tin hữu ích? (6 bằng chứng)"]
    P1 --> P3["Trụ cột 3: Lỗi riêng của Visual hay quy luật chung của Long Context?"]
    P2 --> C["Hội tụ nguyên lý thiết kế"]
    P3 --> C
    P4["Trụ cột 4: Huấn luyện Video Phase-2 (MSD 1L/3L/5L, 15,600 ca)"] --> C
    C --> D1["Khử dilution (Entropy-Gated / Content Gating) để bảo toàn tín hiệu"]
    C --> D2["Bounded-K / Ret10 / Cut bắt buộc trên GPU thực để giữ KV & compute O(1)"]
```

| Trụ cột | Câu hỏi nghiên cứu cốt lõi | Phạm vi thực nghiệm | Kết luận | Số liệu neo chính |
|---|---|---|---|---|
| **1. Cơ chế Softmax Dilution** | Có phải số lượng tuyệt đối khóa $K$ làm phình mẫu số softmax gây sụp `τ` (kể cả khi `V=0`)? | 6 model (`DFlash` 2, `MSD` 4; Target 3B & 7B), Constant & Entropy-Gated $\Delta b$, VDC (parity 7/7 vs R5) | **Xác nhận.** Cơ chế đúng xuyên kiến trúc, chiều sâu và quy mô. | Constant $\Delta b$ hồi phục **`98.7%–111.1%`** mà không xóa token nào; Entropy-Gated giữ phẳng **`1.401–1.407`** suốt $\alpha \in [0.75, 2.00]$ trên `DFlash-Bal`. |
| **2. Giá trị thông tin Visual** | Visual token có mang thông tin dự đoán hữu ích cho drafter hay chỉ toàn nhiễu? | 6 nhóm bằng chứng trên VDC ($N=25$/$10$) và Video-MME ($N=100$), tách 2 kênh trực tiếp & gián tiếp | **Xác nhận (đuôi nặng).** Lợi ích dồn mạnh vào `Top20_dt`; bác bỏ cắt mù `K=0`. | `DFlash-Bal Bias_0.50` vượt `Cut` **`+0.0946 [+0.0547, +0.1350]`**; `Top20_dt Ret10−SwapV`: **`+0.1981`** (VDC) / **`+0.1077`** (VMME); `G63 Full` nhanh hơn `Cut` (`11.62` vs `11.76 ms/tok`). |
| **3. Phổ quát hóa sang Text dài** | Sụp đổ `τ` là lỗi riêng của visual token hay xảy ra y hệt trên text dài? | 6 model, 4 kịch bản có kiểm soát tới `25K` + free-running `≤ 4K`; `476,678` dòng core + `960,880` dòng C-Probe | **Xác nhận (quy luật chung).** Cả 6/6 model sụp mạnh trên text dài (prefill & generated). | Text prefill giảm **`59%–83%`**, text sinh ra giảm **`70%–90%`** (`400 → 25K`); text cũ hút **`79%–94%`** attention; phạt nhẹ logit hồi phục **`97%–101%`** (`DFlash`, `MSD-d3/d5`). |
| **4. Khắc phục qua Huấn luyện** | Fine-tune video (`MSD Video Phase-2`) có chấm dứt sụp đổ `Full 25K` và đạt speedup thực tế không? | `MSD d1/d3/d5` (`ep 20`, `1,593` video, `1D-RoPE`), `15,600` ca (`1A/1A-FA/1B/2/3`), Shared-AR | **Chấm dứt sụp `τ_eff`, nhưng cần `Cut/Ret10` cho tốc độ GPU.** | `25K Full / 400 Full` = **`0.953×–0.957×`** (vs `0.343×–0.474×` bản ảnh); `Visual Mass` còn **`3.2%–5.4%`**; trên `25K vdflash_fa (3090)`, `Full` **`0.803×–0.969×`** vs `Cut/Ret10` **`1.011×–1.032×`**. |

---

## 3. Trụ cột 1 — Cơ chế Softmax Dilution qua khóa $K$ & Visual Logit Debiasing xuyên 6 mô hình

Nguồn chi tiết: [Softmax_Dilution_va_Logit_Debiasing_6_Models.md](Softmax_Dilution_va_Logit_Debiasing_6_Models.md).

### 3.1. Cơ chế toán học và lan truyền chiều sâu

1. **Đẳng thức pha loãng softmax chính xác:** Chia khóa lịch sử thành khóa text $\mathcal{T}$ và khóa visual $\mathcal{V}$ ($|\mathcal{V}|=K$), với log-odds $D_h = \log Z_{\mathcal{V}} - \log Z_{\mathcal{T}}$ và $p_V = \sigma(D_h)$. Khi giữ nguyên khóa $K$ nhưng đặt $v_j = 0, \forall j \in \mathcal{V}$:
   $$o^{(h)}_{V=0} = (1 - p_{V,h})\, o^{(h)}_{\text{No-Vis}}$$
   Đẳng thức được kiểm chứng trên BF16 thực với sai số tuyệt đối tối đa $\le 1.81 \times 10^{-5}$ (VDC) và $\le 2.48 \times 10^{-5}$ (Video-MME).
2. **Suy giảm trong khối Pre-Norm Residual (`o_proj` không bias):** Cả `DFlash` lẫn `MSD` đều dùng `o_proj(bias=False)`. Nhánh tắt $h_{\text{in}}$ không bị nhân với $(1 - p_{V,h})$, nên `RMSNorm` không thể khôi phục tỷ lệ cập nhật ngữ cảnh văn bản so với $h_{\text{in}}$. Ngoài ra, $p_{V,h}$ khác nhau giữa các head làm xoay hướng tổng hợp trước `MLP`.
3. **Khuếch đại qua chiều sâu và KV cache:** Trên kiến trúc 1 lớp (`MSD-7B 1L`), can thiệp `2×2` cho thấy hiệu ứng qua KV cache `MM − FM ≡ 0.000` (20/20 video), trong khi trên kiến trúc đa tầng (`MSD-3B 5L`), `MM − FM = +0.445` (tương tác siêu cộng `+0.347`). Thí nghiệm `S3` (`25K`) cũng xác nhận `Zero − Full` cứu **`65.7%`** ở `1L`, nhưng chỉ **`~0%`** ở `3L` (`-0.011`) và `5L` (`+0.020`).

### 3.2. Constant Visual Logit Debiasing xuyên 6 mô hình (VDC, không xóa token)

Chỉ cần cộng $\Delta b = -\alpha \log(K / K_0)$ ($K_0 = 400$) vào logit các khóa visual (giữ nguyên 100% token và vector $V$), toàn bộ **6/6 mô hình** đều hồi phục **`98.7%–111.1%`** khoảng cách sụp đổ (`Full/FF → Cut/MM/FM`), đạt parity `7/7 OK` với `results/final_v22_r5/` (`|diff| = 0.00000` trên 6 phép đo, `0.00288` trên `DFlash-Bal_Cut` do 1-ULP BF16 tie).

| Model | Kiến trúc / Target / Budget / $N$ | `Full/FF` | `Cut/MM` (`FM`) | Đỉnh $\Delta b$ ($\alpha$, scope) | $\Delta\tau$ vs `Full/FF` [95% CI] | Hồi phục | $p_V$ mean (`FF → đỉnh`) |
|---|---|---:|---:|---|---:|---:|---:|
| **`DFlash-Smatched`** *(R5 ref)* | 3L Block-Diff / 3B / 25K / 25 | `0.9137` | `1.3619` | `1.3669` (`1.50`, Q) | `+0.4553 [+0.3797, +0.5288]` | **`101.1%`** Cut | `53.6% → 0.9%` |
| **`DFlash-Bal`** | 3L Block-Diff / 3B / 25K / 25 | `1.3101` | `1.3165` | **`1.4036`** (`0.50`, Q) | `+0.0985 [+0.0621, +0.1377]` | **vượt Cut `+0.087`** | `42.1% → 19.4%` |
| **`MSD-d1`** | 1L AR / 3B / 25K / 10 | `0.5923` | `0.8486` (`FM`) | `0.8686` (`1.25–1.50`, Q) | `+0.2737 [+0.2090, +0.3393]` | **`107.8%`** FM | `61.0% → 5.7% / 2.4%` |
| **`MSD-d3`** | 3L AR / 3B / 25K / 10 | `0.1947` | `0.7687` (`0.8186`) | `0.8502` (`2.00`, Q) / `0.8070` (`1.50`, All) | `+0.6462` (Q) / `+0.5985` (All) | **`105.1%`** FM / **`106.7%`** MM | `84.7% → 2.0% / 5.8%` |
| **`MSD-d5`** | 5L AR / 3B / 25K / 10 | `0.1847` | `1.1847` (`1.0166`) | `0.9967` (`2.00`, Q) / `1.1714` (`2.00`, All) | `+0.8001` (Q) / `+0.9805 [+0.7370, +1.1938]` (All) | **`97.6%`** FM / **`98.7%`** MM | `83.5% → 1.3% / 0.8%` |
| **`MSD-7B`** | 1L AR / 7B / 13K / 10 | `0.8642` | `1.2666` (`FM`) | `1.3113` (`1.25`, Q) | `+0.4441 [+0.3842, +0.5011]` | **`111.1%`** FM | `80.4% → 24.5%` |

- Trên **`MSD-d5` (5L)**, chỉ phạt `query_only` chạm `FM` (`0.9967` vs `1.0166`, `97.6%`); cần phạt cả `cache_and_query` (`BiasAll_2.00 = 1.1714`) mới chạm `MM` (`98.7%`).
- Trên **Video-MME** ($N=100$), `DFlash-Smatched` đã xác nhận độc lập: `Full 0.945 → Bias_1.50 1.596` so với `No-Vis 1.593` ($p_V: 63.7\% \to 1.7\%$).
- Quy luật $K$ tuyệt đối cũng được xác nhận độc lập trên `DFlash-Smatched` (Video-MME, $N=100$): giữ $K$ cố định (`64, 256, 512, 2048`) có 4/4 CI 95% của độ trôi `25K − 3K` cắt `0`, trong khi giữ tỷ lệ `%r` sụp đơn điệu (`Ret 1% -0.009` → `Full -0.425`).

### 3.3. Entropy-Gated Visual Logit Debiasing (VDC 25K, $N=25$)

Tổng quát hóa $\Delta b(t, h) = -\alpha \cdot \max(0, H_{\mathcal{V}}(t, h) - \log K_0)$ thay tổng số token $K$ bằng số khóa visual thực sự đang gây pha loãng $K_{\text{eff}}^{\text{vis}} = \exp(H_{\mathcal{V}})$:

- **Đo trực tiếp $K_{\text{eff}}^{\text{vis}}$ (`L_mean = 24,541`):** `DFlash-Bal` đạt `12,994` (L0) / `7,120` (TB 3L, `29%` của $L$); `DFlash-Smatched` đạt `8,510` (L0) / `6,286` (TB 3L, `26%` của $L$). Attention không phẳng tuyệt đối nhưng vẫn rộng gấp `15×–32×` lần $K_0 = 400$.
- **Xóa sụp đổ ở $\alpha$ lớn trên `DFlash-Bal`:** `Constant Δb` tụt mạnh `1.4036 → 1.3194` khi tăng $\alpha = 0.50 \to 2.00$, còn `Entropy-Gated` giữ phẳng sát đỉnh (`1.4043, 1.4065, 1.4072, 1.4065, 1.4007` suốt $\alpha \in [0.75, 2.00]$). Tại $\alpha = 2.00$: `Ent − Const = +0.0839 [+0.0502, +0.1192]` trên `All` (`1,390` anchors).
- **Bảo vệ nhóm nhạy thị giác `Top20_dt`:** Trên `DFlash-Bal Top20_dt` (`278` anchors) tại $\alpha = 2.00$, `EntBias` đạt **`0.8885`** so với `Const_2.00 = 0.7158` (**`+0.1464 [+0.0620, +0.2291]`**; tệ hơn cả `Cut 0.7338`). Ngay cả khi độ phạt trung bình của `EntBias_2.00` mạnh hơn `Const_1.00` (`-4.90` vs `-4.12`), `EntBias` vẫn giữ $p_V$ cao hơn (`10.3%` vs `7.3%`) nhờ miễn phạt cho `2.4%–3.4%` head có entropy thấp (`fgz`).
- **Đỉnh oracle-tuned ngang nhau:** Khi tinh chỉnh riêng $\alpha^*$ tốt nhất cho từng cách, hai phương pháp ngang nhau (`DFlash-Bal All`: `1.4072` vs `1.4036`, `+0.0053 [-0.0179, +0.0276]`; `Top20_dt`: `0.8885` vs `0.8705`, `+0.0010 [-0.0395, +0.0406]`).

---

## 4. Trụ cột 2 — Visual token có mang thông tin dự đoán hữu ích (Phân bố đuôi nặng `Top20_dt` & 2 kênh)

Nguồn chi tiết: [Visual_tok_co_mang_thong_tin.md](Visual_tok_co_mang_thong_tin.md).

Để tránh ngộ nhận "visual vô ích" do bị che lấp bởi Softmax Dilution tại `Full 25K`, nghiên cứu tách rõ **2 kênh thông tin thị giác** (kênh trực tiếp qua Visual KV và kênh gián tiếp qua $H[\text{Text}]$) và tổng hợp **6 nhóm bằng chứng độc lập**:

| # | Nhóm bằng chứng | Kết quả định lượng tiêu biểu [95% CI] | Ý nghĩa |
|---|---|---|---|
| **1** | Cố định $K$: `Real − Swap-V` / `Real − V=0` & `MSD-d3 FV0 − FF` | `DFlash-Bal Top20_dt Ret10−SwapV`: **`+0.1981 [+0.1093, +0.2855]`** (VDC), **`+0.1077 [+0.0619, +0.1542]`** (VMME); `DFlash-Smatched Top20_dt`: `+0.1116` (VDC), `+0.0766` (VMME); `MSD-d3 FV0−FF`: **`-0.0913 [-0.1290, -0.0583]`** | Dưới cùng số khóa $K$ (dilution giống hệt), vector $V$ khớp video thật tạo lợi ích dương chặt; đối chứng `SwapV − V0_Ret10` gần `0` (`-0.0347` đến `+0.0045`). |
| **2** | Đường cong chữ U ngược của Constant $\Delta b$ | `DFlash-Bal Bias_0.50 = 1.4036` ($p_V=19.4\%$): **`+0.0946 [+0.0547, +0.1350]` vs `Cut`**; ép $\alpha=2.00$ ($p_V=0.8\%$) tụt về `1.3194` (`+0.0048`, cắt `0`). 3 model khác (`MSD-7B`, `d1`, `d3`) cũng đạt đỉnh `105.1%–111.1%` rồi tụt về `FM/MM`. | Nếu $V$ chỉ là nhiễu, không mức $p_V > 0$ nào có thể vượt `Cut/FM/MM`. |
| **3** | Entropy-Gated $\Delta b$ vs `Cut` & `Const` | `DFlash-Bal Top20_dt EntBias_2.00`: **`+0.1240 [+0.0288, +0.2169]` vs `Cut`**, **`+0.1464 [+0.0620, +0.2291]` vs `Const_2.00`**. Tỷ lệ head gom sắc `fgz` luôn cao hơn ở `Top20_dt` (`2.8%–3.4%` vs `1.6%–2.1%` trên `Bal`). | Bảo vệ các head chú ý sắc mang lại lợi ích thật ngay tại vị trí nhạy thị giác. |
| **4** | `K256/Ret10` vs `Cut` & phản chứng nén tĩnh `E4` ($K=256$) | `Bal Ret10−Cut`: `+0.0770` (VDC `All`), `+0.0959` (VMME `Top20_dt`); `Bal Full−Cut` trên VMME `Top20_dt`: `+0.0851 [+0.0150, +0.1539]`. Phản chứng `E4` trên `Bal Top20_dt`: `MeanPool256−K256 =` **`-0.0828 [-0.1439, -0.0307]`**, `L18AttnTop256−K256 =` **`-0.0779 [-0.1485, -0.0091]`**. | Tập visual nhỏ vượt `Cut`; làm mờ hoặc chọn lệch ở cùng $K=256$ phá đúng nhóm `Top20_dt` (còn `Bot80_dt` gần `0`). |
| **5** | Đo tốc độ GPU thực (`RTX 3090`, `f4_b2_tree`, VDC 25K, $N=10$) | `DFlash-Bal G63 Full`: **`11.6159 ms/tok`**, $\tau_{\text{eff}} = 3.3726$ vs `Cut`: `11.7612 ms/tok`, $\tau_{\text{eff}} = 3.2229$. Ngược lại, `DFlash-Smatched G30` đảo dấu (`Cut 11.2174` vs `Full 14.0748 ms/tok`). | Trên `DFlash-Bal G63`, lợi ích thông tin ảnh bù thừa cả thuế dilution lẫn chi phí đọc KV 25K. |
| **6** | Kênh gián tiếp qua $H[\text{Text}]$ (`A5`, khi đã cắt `K=0`) | `DFlash-Bal G − S`: **`+0.1526 [+0.1005, +0.2038]`** (VDC), **`+0.1114 [+0.0802, +0.1426]`** (VMME). | Giải thích vì sao `Bot80_dt` ít cần visual KV trực tiếp, nhưng `H[Text]` không thay thế được kênh trực tiếp ở `Top20_dt`. |

- **Phân bố đuôi nặng (`d_t_slot1`):** Hơn 50% vị trí sinh có $d_t \approx 0$ (`p50 = +0.0205` VDC, `+0.0115` VMME), nhưng `p80` đạt `0.5213` (VDC) / `0.3944` (VMME) và `p90 > 1.13–1.31` nats — đúng nơi visual KV quyết định.
- **Định vị công bằng trước Sparrow (ACL 2026):** Không strawman rằng Sparrow "không biết attention dilution" (Sparrow có nhắc qua heatmap `0.4K` vs `3K`). Khác biệt cốt lõi là nghiên cứu này **tách nhân quả $K$ khỏi $V$** và chỉ ra cái giá của chiến lược cắt mù `K=0` (`HSR-VATA`): mất điểm ngọt `+0.087` (`DFlash-Bal`) / `+0.045` (`MSD-7B`) và làm tổn hại trực tiếp `Top20_dt`.

---

## 5. Trụ cột 3 — Phổ quát hóa sang Text dài: Quy luật chung của Long Context

Nguồn chi tiết: [Bao_cao_Text_vs_Visual_Collapse_Threshold.md](Bao_cao_Text_vs_Visual_Collapse_Threshold.md) ([PDF](Bao_cao_Text_vs_Visual_Collapse_Threshold.pdf)).

Thực nghiệm kiểm chứng trên `25` tài liệu dài sạch (`≥ 26,500` token: `9` GovReport + `16` NarrativeQA) và `25` video chuẩn hóa `~402` visual token (`476,678` dòng core + `960,880` dòng C-Probe, `sha_mismatches = 0`, sai số đẳng thức BF16 `max_abs_err = 2.48e-05`).

### 5.1. Bảng đối xứng Visual dài vs Text dài (`400 → 25K` token)

| Mô hình (Lớp / Target) | Visual `τ` (`400→25K`) | Visual giảm | Visual `% Attn` (25K) | Text prefill `τ` (`400→25K`) | Text prefill giảm | Text sinh ra `τ` (`400→25K`) | Text sinh giảm | Text `% Attn` (25K) | Text phạt nhẹ → `τ` (hồi phục) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`DFlash-Bal`** (3L / 3B) | `1.55 → 1.25` | `-19%` | `45%` | `1.39 → 0.57` | **`-59%`** | `3.31 → 0.79` | **`-76%`** | **`79%`** | `1.13` (**`101%`**) |
| **`DFlash-Smatched`** (3L / 3B) | `1.38 → 0.75` | `-46%` | `54%` | `1.34 → 0.22` | **`-83%`** | `3.36 → 0.34` | **`-90%`** | **`84%`** | `1.06` (**`101%`**) |
| **`MSD-d1`** (1L / 3B) | `2.29 → 0.55` | `-76%` | `75%` | `1.21 → 0.37` | **`-69%`** | `2.10 → 0.63` | **`-70%`** | **`90%`** | `0.77` (`75%`, chưa bão hòa) |
| **`MSD-d3`** (3L / 3B) | `1.91 → 0.23` | `-88%` | `83%` | `1.67 → 0.37` | **`-78%`** | `3.00 → 0.50` | **`-83%`** | **`92%`** | `1.05` (**`97%`**) |
| **`MSD-d5`** (5L / 3B) | `2.72 → 0.27` | `-90%` | `83%` | `1.83 → 0.43` | **`-76%`** | `3.19 → 0.55` | **`-83%`** | **`89%`** | `1.33` (**`98%`**) |
| **`MSD-7B`** (1L / 7B) | `1.18 → 0.86` *(3K→13K)* | `-27%` | `80%` | `1.31 → 0.24` | **`-82%`** | `2.11 → 0.33` | **`-84%`** | **`94%`** | `0.73` (`61%`, chưa bão hòa) |

### 5.2. Bốn phát hiện cốt lõi

1. **Sụp đổ không đặc thù cho Visual:** Cả `6/6` mô hình mất **`59%–83%`** `τ` trên text đầu vào dài và **`70%–90%`** `τ` trên text sinh ra dài. Trong thí nghiệm tự sinh tự do (`≤ 4,096` token, lọc lặp `rep_8 ≤ 0.15`), vượt qua mốc `3K` token việc cắt đoạn cũ giúp `τ` bật tăng ở `DFlash-Smatched` (`1.78 → 3.08`), `DFlash-Bal` (`2.84 → 3.61`), `MSD-d1` (`2.02 → 2.25`), và `MSD-7B` (`1.21 → 1.52`).
2. **Đè bẹp đối xứng trong Attention:** Tại `25K`, text cũ hút **`79%–94%`** attention. Khi đặt `400` token video cạnh `25K` token text, lượng text đè bẹp phần attention dành cho video từ `4.3%–32.2%` xuống chỉ còn **`0.45%–4.23%`**, khiến hiệu ứng `Full − CutVis` hội tụ về `~0.00` (`-0.01` đến `+0.02`).
3. **Tách `Dilution` vs `RoPE` (`1_pure`, 25K):** Trên `DFlash-Bal`, gần như 100% nguyên nhân là pha loãng attention (`Δ_dil = +0.549 [+0.425, +0.746]`, `Δ_rope = +0.011 [-0.004, +0.027]`). Trên `MSD`, lệch vị trí `RoPE` cộng thêm một phần suy giảm có ý nghĩa thống kê (`Δ_rope = +0.143` trên `d5` đến `+0.279` trên `d3`; `MSD-7B`: `+0.170`).
4. **Can thiệp & quy tắc bộ nhớ:** Xóa trắng nội dung text cũ (`VoldZero`) **không chữa được** (tụt sâu trên `MSD-d3`: `0.37 → 0.06`, `MSD-d5`: `0.43 → 0.10`, `DFlash-Smatched`: `0.22 → 0.12`). Phạt nhẹ logit hồi phục **`97%–101%`** trên `DFlash` & `MSD-d3/d5`. Giữ số lượng token cố định (`64 / 256 / 512`) giữ `τ` phẳng, còn giữ theo `%r` suy giảm đơn điệu khi `L` tăng.

---

## 6. Trụ cột 4 — Khắc phục qua Huấn luyện: Chẩn đoán `MSD Video Phase-2` (`1L/3L/5L`, `15,600` ca)

Nguồn chi tiết: [Bao_cao_Tong_hop_MSD_Video_Phase2_1_3_5_layers.md](Bao_cao_Tong_hop_MSD_Video_Phase2_1_3_5_layers.md) ([PDF](Bao_cao_Tong_hop_MSD_Video_Phase2_1_3_5_layers.pdf)).

Tất cả 3 checkpoint (`d1`, `d3`, `d5`) được init từ Phase-1 `epoch_20` (text-only), fine-tune Phase-2 Video trên **`1,593` video LLaVA-Video**, `20 epochs` (`1,980 steps`, `lr=5e-5`, `gb=16`, `rope_mode=1d`, `4×B200`), và đánh giá Shared-AR trên `Qwen2.5-VL-3B-Instruct` (`3/3 COMPLETE`, `5,200` ca/checkpoint, tổng `15,600` ca).

### 6.1. Đối chiếu Video Phase-2 (`ep 20`) vs Image Phase-2 (`ep 40`)

| Depth | `25K Full` `τ_eff` (`Vid / Img`, `%`) | Bền vững `25K/400 Full` (`Vid / Img`) | `1B` Visual Mass `25K Full` (`Vid / Img`) | `2` Replay `25K JSD` (`Vid / Img` bit) | `2` Top-1 đổi `25K` (`Vid / Img`) | `25K Zero`: Visual Mass (`τ_eff`) |
|---:|---|---|---|---:|---:|---|
| **1L (`d1`)** | **`3.316`** / `1.550` (**`+113.9%`**) | **`0.955×`** / `0.474×` | **`3.2%`** / `75.3%` | **`0.0230`** / `0.8516` | **`13.7%`** / `93.1%` | `7.8%` (`3.344`) |
| **3L (`d3`)** | **`3.760`** / `1.226` (**`+206.8%`**) | **`0.957×`** / `0.422×` | **`4.6%`** / `83.4%` | **`0.0700`** / `0.9260` | **`18.8%`** / `97.7%` | **`52.2%`** (`2.766`) |
| **5L (`d5`)** | **`3.941`** / `1.269` (**`+210.5%`**) | **`0.953×`** / `0.343×` | **`5.4%`** / `82.6%` | **`0.0143`** / `0.9215` | **`10.1%`** / `96.8%` | **`54.0%`** (`2.654`) |

- **Cơ chế đã học là Content Gating (không phải miễn nhiễm vị trí):** Trên `25K Full`, cả 3 checkpoint tự triệt tiêu Visual Attention Sink (`Visual Mass` chỉ `3.2%–5.4%`, riêng `L0` của `d5` là `15.63%`, các tầng `L1–L4` đều dưới `4.5%`). Tuy nhiên, ở `25K Zero` (giữ nguyên vị trí, đặt feature visual bằng `0`), `Visual Mass` của `d3/d5` bật mạnh lên **`52.2% / 54.0%`** và kéo `τ_eff` tụt xuống `2.766 / 2.654`. Điều này chứng tỏ mô hình video nhận diện và cổng hóa token visual dựa trên *nội dung feature*.
- **Lưu ý riêng cho `d3` tại `13K`:** `d3` có sụt cục bộ ở `13K Cut` (`3.239` vs `3.742` Full; `Replay 13K ΔHit@1 = -10.06 pp`), do đó nếu dùng `d3` tại `13K` nên ưu tiên `Ret10`.

### 6.2. Khoảng cách giữa `τ_effective` và tốc độ GPU thực (`vdflash_fa`)

| Checkpoint (`13K: A4000 \| 25K: 3090`) | `13K Full` (`ESR / DSR`) | `13K Ret10` (`ESR / DSR`) | `13K Cut` (`ESR / DSR`) | `25K Full` (`ESR / DSR`) | `25K Ret10` (`ESR / DSR`) | `25K Cut` (`ESR / DSR`) | `25K` Draft time (`Full → Cut`) | Peak KV `25K` (`F → R10 → C`) |
|---|---|---|---|---|---|---|---:|---:|
| **`MSD-d1-vid` (1L)** | `1.021× / 1.171×` | `1.068× / 1.392×` | **`1.072× / 1.399×`** | `0.969× / 0.876×` | `1.025× / 1.137×` | **`1.031× / 1.164×`** | `1.18s → 0.55s` | `24.27 → 2.58 → 0.16 MiB` |
| **`MSD-d3-vid` (3L)** | `0.962× / 0.924×` | **`1.061× / 1.346×`** | `1.042× / 1.246×` | `0.879× / 0.621×` | `1.022× / 1.123×` | **`1.030× / 1.168×`** | `2.37s → 0.66s` | `72.80 → 7.73 → 0.50 MiB` |
| **`MSD-d5-vid` (5L)** | `0.889× / 0.739×` | `1.051× / 1.290×` | **`1.058× / 1.319×`** | `0.803× / 0.475×` | `1.011× / 1.060×` | **`1.032× / 1.182×`** | `3.52s → 0.74s` | `121.33 → 12.88 → 0.83 MiB` |

Dù `τ_eff` tại `25K Full` đã rất cao (`3.360–3.981`), chi phí tính toán và đọc `Draft KV` của `25K` token khiến bước `Draft` chậm hơn AR ở nhánh `Full` (`ESR 0.803×–0.969×`). **Do đó, `Cut` hoặc `Ret10` vẫn bắt buộc ở context dài `25K`** để đạt tăng tốc thực (`ESR 1.011×–1.032×`, `DSR 1.060×–1.182×`) và cắt giảm Draft KV tới `146×`.

### 6.3. Khái quát hóa Held-out (`VideoChair`, `VidHalluc`, `MVBench` — RTX 3090)

- **Bảo toàn chất lượng tác vụ (answer accuracy ≠ `τ_effective`):** Trên `VidHalluc` (`accuracy = 0.800`) và `MVBench` (`accuracy = 0.640`), cả 3 depth và 3 arm (`Full/Ret10/Cut`) đều giữ **`Δacc = 0.000`** so với AR. Trên `VideoChair`, `gt_object_recall` (`AR = 0.160`) chênh `-0.005` đến `+0.004`, `ROUGE-L` (`AR = 0.143`) chênh `0.000` đến `+0.004`.
- **Tốc độ & Parity:** `VideoChair` đạt `ESR = 1.12×–1.16×` với `Ret10/Cut` (`τ_eff` lên tới `4.300` trên `d5 Ret10`); `VidHalluc` (`91%–92%` parity) và `MVBench` (`100%` parity) ở mức `ESR 0.90×–0.99×` do câu trả lời ngắn.

---

## 7. Tổng hợp liên ngành & Ma trận hàm ý thiết kế

Bốn trụ cột trong Sprint hội tụ về **ba nguyên lý thống nhất**:

1. **Softmax Dilution theo khóa $K$ tuyệt đối là quy luật phổ quát (không phụ thuộc modality):** Xảy ra đối xứng trên cả Visual dài lẫn Text dài (prefill và generated), xuyên kiến trúc AR (`MSD`) và Block-Diffusion (`DFlash`), xuyên 1L/3L/5L và 3B/7B.
2. **Bảo toàn tín hiệu thị giác có ích (`Top20_dt`) đòi hỏi khử pha loãng có chọn lọc, không phải cắt mù `K=0`:** Cả cơ chế training-free (`Entropy-Gated Δb`) lẫn huấn luyện nhận thức video (`Video Phase-2 Content Gating`) đều triệt tiêu sụp đổ `τ` mà vẫn giữ lại thông tin có ích.
3. **Trên GPU thực tế, sửa `τ` chưa đủ — vẫn cần `Bounded-K`:** Dù `MSD Video Phase-2` đã đưa `25K Full` lên `τ_eff = 3.360–3.981`, chi phí `Draft + KV` ở 25K vẫn đẩy `ESR` xuống dưới `1.0×`. Hệ thống triển khai cần kết hợp **giới hạn số token cố định (`Bounded-K`)** để giữ KV/compute $O(1)$ với **khử pha loãng có kiểm soát**.

### Ma trận so sánh 4 đòn bẩy đã kiểm chứng

| Đòn bẩy | Cần train lại? | Chữa sụp `τ` @ 25K? | Bảo toàn `Top20_dt`? | Giảm Draft KV / `Draft time` GPU? | Rủi ro / Giới hạn chính |
|---|---|---|---|---|---|
| **Constant $\Delta b = -\alpha\log(K/K_0)$** | Không | **Có** (`98.7%–111.1%` visual; `97%–101%` text 3L/5L/DFlash) | Một phần (tốt ở $\alpha^*$ nhỏ, sụp nếu $\alpha$ quá lớn) | **Không** (nếu chạy trên Full 25K) | Không có $\alpha$ phổ quát; `Const_2.00` phá `Top20_dt` (`0.7158 < Cut 0.7338`). |
| **Entropy-Gated $\Delta b(t,h)$** | Không | **Có** (giữ phẳng `1.401–1.407` suốt $\alpha \in [0.75, 2.00]$) | **Có** (`0.8885`, `+0.1464` vs `Const_2.00`) | **Không** (nếu chạy trên Full 25K) | Đỉnh oracle-tuned ngang Constant; mới đo trên `DFlash` (VDC 25K). |
| **Bounded-$K$ (`K_abs ≤ 256` / `Ret10` / `Cut`)** | Không | **Có** (giữ `τ` phẳng `3K → 25K`, khác `%r`) | Phụ thuộc cách chọn (`K256/Ret10` tốt; `MeanPool256` phá `Top20_dt`) | **Có** (giảm Draft KV tới **`146×`**, `ESR > 1.0×`) | Cắt mù `K=0` làm mất lợi ích `Top20_dt` (`+0.087` trên `DFlash-Bal`). |
| **Video Phase-2 Training (`1,593` videos, `ep 20`)** | **Có** (`4×B200`) | **Có** (`25K/400 = 0.953×–0.957×`) | Chưa đo lát cắt `Top20_dt` trực tiếp; `Full` vượt `Cut` trên `d3` | **Không** (`25K Full ESR = 0.803×–0.969×`) | `25K Zero` bật sink lại (`52%–54%`); `400 Cut` thấp hơn bản ảnh `6.5%–7.8%`; vẫn cần `Cut/Ret10` trên GPU thực. |

---

## 8. Ranh giới Tuyên bố (Claim Boundaries) & Kế hoạch Sprint tiếp theo

### 8.1. Ranh giới tuyên bố hợp nhất

- **Cỡ mẫu & độ tin cậy thống kê:** Chỉ `DFlash-Bal` ($N=25$) có CI 95% dương chặt khi so đỉnh $\Delta b$ với `Cut` (`+0.0946` Constant, `+0.0999` Entropy-Gated). Trên `MSD-d1/d3/7B` ($N=10$), cả 3 model tạo đỉnh chữ U ngược vượt `FM/MM` (`105.1%–111.1%`) nhưng CI 95% còn cắt `0`.
- **Phạm vi budget & dataset:** `MSD-7B` (nhánh visual debiasing) chạy ở `B = 13,000` do trần VRAM 24 GB RTX 3090. Bảng 6-model constant $\Delta b$ và `Entropy-Gated` mới chạy trên **VDC** (trừ `DFlash-Smatched` đã có đối chứng phạt logit trên Video-MME $N=100$).
- **Không quy mọi khác biệt cho 1 biến đơn lẻ:** Không quy chênh lệch `BiasAll − BiasQ` giữa `MSD-3B (5L)` và `MSD-7B (1L)` thuần túy cho kích thước `3B → 7B` (do khác độ sâu). Đối chiếu `MSD Video ep20` vs `Image ep40` khác cả dữ liệu lẫn số epoch nên là so sánh chế độ huấn luyện tổng thể.
- **Phần cứng & ngữ nghĩa metric:** Trong `MSD Video Phase-2`, `13K vdflash_fa` chạy trên `RTX A4000` còn `25K` chạy trên `RTX 3090` nên không so tuyệt đối `ESR/DSR` giữa hai GPU. `τ_effective` đo số token chấp nhận/vòng (độ căn chỉnh draft–target), không đồng nhất với answer accuracy.
- **Điểm chưa bão hòa ở Text collapse:** Trên `1_pure`, hai mô hình 1L (`MSD-d1`, `MSD-7B`) chưa bão hòa ở $\alpha = 2.0$ (còn `20%–28%` attention ở text cũ). Tự sinh tự do ở vùng `3K–4K` còn ít mẫu (`n=3` cho 3B, `n=10` cho 7B) do mô hình thường dừng câu sớm.

### 8.2. Bước tiếp theo ưu tiên cho Sprint kế tiếp

1. **Mở rộng thực nghiệm `Entropy-Gated` & `Bias_0.50/1.00` sang Video-MME và GPU thực (`RTX 3090`):** Kết hợp `Bounded-K` (`K_abs ≤ 256`) + `Entropy-Gated Δb` để đo đồng thời `τ`, `Top20_dt`, và `ms/tok` thực tế.
2. **Đóng quy luật dự đoán $\alpha^*(D_h^{(0)}, L_d, K, T)$ & kiểm tra `MSD-d1/7B` ở $\alpha = 3.0–4.0$ (text):** Kiểm định giả thuyết $D_h^{(0)} + \Delta b^* \approx c(L_d)$ trên bộ dữ liệu 6 model sẵn có và bổ sung sweep độ dài text $T$.
3. **Đo `Top20_dt` và `Entropy-Gated` / `Bounded-K` trên `MSD Video Phase-2`:** Kiểm chứng liệu ghép `Ret10/K256` với `Entropy-Gated Δb` có giải quyết đồng thời khoảng trống tốc độ `25K` lẫn hiện tượng `Zero` sink trên `d3/d5` hay không.
4. **Cập nhật bản nháp paper:** Đưa bảng hồi phục 6 model, đường cong chữ U ngược của `DFlash-Bal`, kết quả đối xứng Text vs Visual Collapse, và đối chứng `MSD Video Phase-2` vào bản thảo paper hiện hành.
