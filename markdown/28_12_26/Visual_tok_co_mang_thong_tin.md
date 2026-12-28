# Tổng hợp Thực nghiệm & Bằng chứng: Visual Tokens Có Mang Thông tin Hữu ích cho Drafter

> **Ngày chốt:** 24/12/2026  
> **Giả thuyết được kiểm chứng:** Visual token **có mang thông tin dự đoán thực sự hữu ích** cho drafter trong speculative decoding cho long-video VLM (bác bỏ giả thuyết "visual token vô ích hoặc chỉ toàn nhiễu").  
> **Báo cáo đồng hành (cơ chế khóa $K$ & Softmax Dilution):** [Softmax_Dilution_va_Logit_Debiasing_6_Models.md](file:///home/hust/Phuc/VDFlash/markdown/28_12_26/Softmax_Dilution_va_Logit_Debiasing_6_Models.md)  
> **Nguồn dữ liệu gốc:**
> - R5 (VDC 25K, $N=25$ / $N=10$): [scorecard_e1_e7.json](file:///home/hust/Phuc/VDFlash/results/final_v22_r5/scorecard_e1_e7.json), [f1_target.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r5/f1_target.parquet), [f2_instr.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r5/f2_instr.parquet), [f2_a1_25k.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r5/f2_a1_25k.parquet), [f2_a2d.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r5/f2_a2d.parquet), [f2_swapv.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r5/f2_swapv.parquet), [f2_b1.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r5/f2_b1.parquet), [f4_b2_tree.jsonl](file:///home/hust/Phuc/VDFlash/results/final_v22_r5/f4_b2_tree.jsonl)
> - R6 (Video-MME 25K, $N=100$): [scorecard_r6_holm005.json](file:///home/hust/Phuc/VDFlash/results/final_v22_r6/scorecard_r6_holm005.json), [scorecard_r6_holm005.md](file:///home/hust/Phuc/VDFlash/results/final_v22_r6/scorecard_r6_holm005.md), [f1_target.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r6/f1_target.parquet), [f2_instr.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r6/f2_instr.parquet), [f2_a1_25k.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r6/f2_a1_25k.parquet), [f2_a2d.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r6/f2_a2d.parquet), [f2_swapv.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r6/f2_swapv.parquet)
> - Constant Visual Logit Debiasing (6 model, VDC): [summary.md](file:///home/hust/Phuc/VDFlash/results/logit_debias_cross_arch_20261223/summary.md), [summary.json](file:///home/hust/Phuc/VDFlash/results/logit_debias_cross_arch_20261223/summary.json)
> - Entropy-Gated Debiasing (2 model `DFlash`, VDC 25K, $N=25$): [summary.md](file:///home/hust/Phuc/VDFlash/results/entropy_gated_debias_20261223/summary.md), [summary.json](file:///home/hust/Phuc/VDFlash/results/entropy_gated_debias_20261223/summary.json), [dflash_bal.parquet](file:///home/hust/Phuc/VDFlash/results/entropy_gated_debias_20261223/dflash_bal.parquet), [dflash_smatched.parquet](file:///home/hust/Phuc/VDFlash/results/entropy_gated_debias_20261223/dflash_smatched.parquet)

---

## 1. Luận điểm Trung tâm & Khung Phân tách Hai Kênh Thông tin Thị giác

**Kết luận trực tiếp:** Visual token **có mang thông tin dự đoán thực sự hữu ích cho drafter**, đặc biệt tập trung theo phân bố đuôi nặng ở **Top-20% vị trí nhạy thị giác ($d_t \ge Q_{80}$)**.

Lý do chỉ so sánh thô `Full 25K` với `Cut` dễ gây ngộ nhận "visual vô ích": ở `Full 25K`, **tác động dương của nội dung $V_{\mathcal{V}}$** bị che lấp bởi **tác động âm của Softmax Dilution do ~25K khóa $K_{\mathcal{V}}$**. Muốn đo đúng giá trị của visual token, phải **tách $V$ khỏi $K$** bằng cách cố định chính xác số lượng khóa $K$ hoặc khử pha loãng softmax bằng phép phạt logit $\Delta b$.

Để tránh nhập nhằng về mặt nhân quả, toàn bộ bằng chứng dưới đây được tách rõ thành **hai kênh truyền thông tin thị giác**:

1. **Kênh trực tiếp (Direct Visual KV):** drafter chú ý trực tiếp vào cặp $(K_{\mathcal{V}}, V_{\mathcal{V}})$ của video (Bằng chứng 1–5).
2. **Kênh gián tiếp qua Text Hidden ($H[\text{Text}]$):** Target VLM đã nén ngữ nghĩa toàn cục của video vào hidden state của các text token trước khi drafter chạy (Bằng chứng 6).

### Tổng quan 6 nhóm bằng chứng độc lập

| # | Nhóm thí nghiệm | Cách tách Softmax Dilution | Phạm vi (Model / Dataset / $N$) | Hiệu ứng tiêu biểu [95% CI] | Kết luận |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | `Real − Swap-V` & `Real − V=0` (kèm `MSD-d3` `FV0 vs FF`) | Cố định tuyệt đối số khóa $K$ (dilution giống hệt nhau) | `DFlash-Bal` & `Smatched` / VDC ($N=25$) & Video-MME ($N=100$); `MSD-d3` / VDC ($N=10$) | `Top20_dt Ret10−SwapV`: `+0.1981 [+0.1093, +0.2855]` (`Bal` VDC), `+0.1077 [+0.0619, +0.1542]` (`Bal` VMME); `MSD-d3 FV0−FF`: `-0.0913 [-0.1290, -0.0583]` | Nội dung $V_{\mathcal{V}}$ khớp video thật tạo lợi ích dương chặt |
| **2** | Đường cong chữ U ngược của Constant $\Delta b$ | Giữ nguyên 100% $(K, V)$, chỉ dịch $D_h$ bằng $\Delta b$ | 6 model (`DFlash` 2, `MSD` 4) / VDC ($N=25$ hoặc $10$) | `DFlash-Bal Bias_0.50 − Cut`: **`+0.0946 [+0.0547, +0.1350]`** ($p_V=19.4\%$); ép $p_V \to 0.8\%$ tụt về `Cut` | Giữ $p_V$ vừa phải vượt hẳn cắt sạch ảnh `Cut/FM/MM` |
| **3** | Entropy-Gated $\Delta b(t,h)$ vs `Cut` & `Const` | Miễn phạt/phạt nhẹ head entropy thấp (`fgz`) | `DFlash-Bal` & `Smatched` / VDC 25K ($N=25$) | `DFlash-Bal Top20_dt EntBias_2.00`: **`+0.1240 [+0.0288, +0.2169]` vs `Cut`**, **`+0.1464 [+0.0620, +0.2291]` vs `Const_2.00`** | Bảo toàn head thị giác sắc nâng mạnh `Top20_dt` |
| **4** | `K256 / Ret10` vs `Cut` & phản chứng nén tĩnh `E4` | Cùng $K$ nhỏ (`K=256`), thay cách nén/chọn token | `DFlash-Bal` & `Smatched` / VDC ($N=25$) & Video-MME ($N=100$) | `Bal Ret10−Cut`: `+0.0770 [+0.0428, +0.1121]` (VDC); `E4 MeanPool256−K256 Top20_dt`: **`-0.0828 [-0.1439, -0.0307]`** | Tập visual nhỏ vượt `Cut`; làm mờ/chọn lệch phá đúng `Top20_dt` |
| **5** | Đo tốc độ thực trên GPU (`RTX 3090`, `f4_b2_tree`) | So sánh đầu-cuối thực tế `Full` vs `Cut` | `DFlash-Bal` & `Smatched` / VDC 25K ($N=10$) | `DFlash-Bal G63 Full`: `11.62 ms/tok`, $\tau_{\text{eff}}=3.373$ vs `Cut`: `11.76 ms/tok`, $\tau_{\text{eff}}=3.223$ | Trên `Bal G63`, lợi ích ảnh bù thừa cả dilution lẫn chi phí đọc KV 25K |
| **6** | Kênh gián tiếp qua Text Hidden (`A5`, `K=0`) | Cắt sạch visual KV (`Cut`), thay/xáo/bỏ video ở Target prefill | `DFlash-Bal` / VDC ($N=25$) & Video-MME ($N=100$) | `G − S`: `+0.1526 [+0.1005, +0.2038]` (VDC), `+0.1114 [+0.0802, +0.1426]` (VMME) | Target đã chưng cất thông tin video vào $H[\text{Text}]$, nhưng không thay thế được `Top20_dt` |

---

## 2. Bằng chứng 1 — Khóa chặt số khóa $K$: Ảnh Thật vs Ảnh Video Khác (`Real − Swap-V`) và vs Xóa Giá trị (`Real − V=0`)

Khi cố định chính xác số khóa thị giác $K$ (cùng `Ret10%` hoặc cùng `Full`), mẫu số softmax $Z_{\mathcal{V}}$ do số lượng khóa gây ra là giống hệt nhau giữa các điều kiện. Do đó, mọi chênh lệch $\Delta\tau > 0$ đều bắt nguồn thuần túy từ **nội dung vector giá trị $V_{\mathcal{V}}$**.

### Bảng 1A · Đối chứng phân tầng theo `d_t_slot1` trên `DFlash` (25K)

Ngưỡng phân tầng $Q_{80}$ canonical: **`0.5213`** trên VDC ($N=25$, `n_anc=1,390`); **`0.3944`** trên Video-MME ($N=100$, `n_anc=6,033`). Mọi khoảng tin cậy đều tính bằng bootstrap ghép cặp theo video (`10,000×`).

| Dataset / Model | Slice (`n_anc`) | `Ret10` / `r10%` | `SwapV` | `V0_Ret10` | `Full` | `V0_Full` | `Ret10 − SwapV` [95% CI] | `Ret10 − V0_Ret10` [95% CI] | `Full − V0_Full` [95% CI] |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **VDC 25K · `DFlash-Bal`** | `All` (`1,390`) | `1.3878` | `1.2885` | `1.2827` | `1.3101` | `1.1432` | **`+0.1091 [+0.0602, +0.1569]`** | **`+0.1136 [+0.0677, +0.1603]`** | **`+0.1685 [+0.1182, +0.2196]`** |
| **VDC 25K · `DFlash-Bal`** | **`Top20_dt`** (`278`) | `0.7842` | `0.6007` | `0.6727` | `0.8237` | `0.5396` | **`+0.1981 [+0.1093, +0.2855]`** | **`+0.1149 [+0.0314, +0.1967]`** | **`+0.2731 [+0.1743, +0.3716]`** |
| **VDC 25K · `DFlash-Bal`** | `Bot80_dt` (`1,112`) | `1.5387` | `1.4604` | `1.4353` | `1.4317` | `1.2941` | `+0.0865 [+0.0324, +0.1388]` | `+0.1146 [+0.0576, +0.1729]` | `+0.1356 [+0.0797, +0.1930]` |
| **VDC 25K · `DFlash-Smatched`** | `All` (`1,390`) | `1.3209` | `1.2978` | `1.3086` | `0.9137` | `1.0388` | `+0.0271 [-0.0043, +0.0573]` | `+0.0166 [-0.0188, +0.0526]` | `-0.1298 [-0.1782, -0.0795]` |
| **VDC 25K · `DFlash-Smatched`** | **`Top20_dt`** (`278`) | `0.8129` | `0.7266` | `0.7518` | `0.4388` | `0.5504` | **`+0.1116 [+0.0398, +0.1881]`** | **`+0.0904 [+0.0002, +0.1872]`** | `-0.0925 [-0.2182, +0.0258]` |
| **VDC 25K · `DFlash-Smatched`** | `Bot80_dt` (`1,112`) | `1.4478` | `1.4406` | `1.4478` | `1.0324` | `1.1610` | `+0.0159 [-0.0273, +0.0603]` | `+0.0118 [-0.0322, +0.0580]` | `-0.1293 [-0.1892, -0.0689]` |
| **VMME 25K · `DFlash-Bal`** | `All` (`6,033`) | `1.6058` | `1.5772` | `1.5760` | `1.4369` | `1.3534` | **`+0.0270 [+0.0071, +0.0472]`** | **`+0.0312 [+0.0144, +0.0478]`** | **`+0.0835 [+0.0559, +0.1130]`** |
| **VMME 25K · `DFlash-Bal`** | **`Top20_dt`** (`1,207`) | `0.7697` | `0.6578` | `0.6603` | `0.7730` | `0.5667` | **`+0.1077 [+0.0619, +0.1542]`** | **`+0.1134 [+0.0637, +0.1663]`** | **`+0.1888 [+0.1334, +0.2450]`** |
| **VMME 25K · `DFlash-Bal`** | `Bot80_dt` (`4,826`) | `1.8150` | `1.8071` | `1.8050` | `1.6030` | `1.5501` | `+0.0062 [-0.0124, +0.0251]` | `+0.0121 [-0.0026, +0.0271]` | `+0.0520 [+0.0226, +0.0837]` |
| **VMME 25K · `DFlash-Smatched`** | `All` (`6,033`) | `1.4717` | `1.4585` | `1.4928` | `0.9453` | `1.1021` | `+0.0138 [-0.0009, +0.0286]` | `-0.0209 [-0.0438, +0.0006]` | `-0.1585 [-0.2083, -0.1131]` |
| **VMME 25K · `DFlash-Smatched`** | **`Top20_dt`** (`1,207`) | `0.7473` | `0.6727` | `0.7092` | `0.5012` | `0.5046` | **`+0.0766 [+0.0408, +0.1127]`** | `+0.0304 [-0.0081, +0.0669]` | `-0.0171 [-0.0727, +0.0369]` |
| **VMME 25K · `DFlash-Smatched`** | `Bot80_dt` (`4,826`) | `1.6529` | `1.6550` | `1.6888` | `1.0564` | `1.2516` | `-0.0023 [-0.0181, +0.0134]` | `-0.0337 [-0.0592, -0.0099]` | `-0.1954 [-0.2511, -0.1458]` |

*(Lưu ý: trên `DFlash-Smatched`, `Full − V0_Full` âm trên `All`/`Bot80_dt` phản ánh checkpoint yếu tín hiệu thị giác bị nhiễu $V$ nhẹ ở `Full 25K`, nhưng ngay trên cùng checkpoint đó, `Ret10 − SwapV` ở `Top20_dt` vẫn **dương chặt** trên cả VDC lẫn Video-MME.)*

### Đối chứng bổ sung trên AR đa tầng & kiểm tra nhiễu giá trị (`SwapV − V0_Ret10`)

- **`MSD-d3` (3L AR, VDC 25K, $N=10$):** Xóa sạch nội dung $V$ (`FV0 = 0.1015`) làm $\tau$ **tệ hơn hẳn** so với giữ nguyên $V$ thật (`FF = 0.1947`), chênh lệch **`-0.0913 [-0.1290, -0.0583]`**. Ngay cả dưới dilution nặng nhất ($p_V = 84.7\%$), giá trị $V$ thật vẫn hữu ích hơn vector `0`.
- **Đối chứng nhiễu giá trị (`SwapV − V0_Ret10`):** gần bằng `0` hoặc hơi âm — chứng tỏ phần vượt trội của `Ret10` đến từ **thông tin khớp video thật**, không phải chỉ do vector khác `0`:
  - `DFlash-Bal`: `+0.0045 [-0.0308, +0.0418]` (VDC), `+0.0042 [-0.0114, +0.0196]` (Video-MME).
  - `DFlash-Smatched`: `-0.0104 [-0.0351, +0.0131]` (VDC), `-0.0347 [-0.0590, -0.0132]` (Video-MME).

---

## 3. Bằng chứng 2 — Đường Cong Chữ U Ngược khi Khử Dilution bằng Constant $\Delta b$ (Giữ nguyên 100% $V_{\mathcal{V}}$)

**Lập luận phản chứng:** Nếu $V_{\mathcal{V}}$ không mang thông tin hữu ích (hoặc chỉ gây nhiễu), thì giữ bất kỳ khối lượng chú ý $p_V > 0$ nào cũng không thể vượt được `Cut / FM / MM`, và đường cong $\tau(\alpha)$ chỉ có thể tăng đơn điệu rồi bão hòa tại `Cut`.

Thực nghiệm phạt logit $\Delta b = -\alpha \log(K/400)$ (giữ nguyên **100% khóa $K$ và giá trị $V$ thật**, không xóa token nào) trên 6 model (VDC) cho kết quả ngược lại: **4/6 model đạt đỉnh cao hơn `Cut/FM/MM`**, và khi ép $\alpha$ quá lớn ($p_V \to 0\%$) thì $\tau$ **tụt ngược về đúng `Cut/FM/MM`**.

### Bảng 2 · Đối chứng đỉnh $\Delta b$ vs `Cut / FM / MM` trên 6 model (VDC)

| Model (Kiến trúc / Target / Budget / $N$) | `Full/FF` | `Cut/MM` (`FM`) | Điểm ngọt $\Delta b$ ($\alpha$, scope) | $p_V$ mean | Chênh lệch vs `Cut/MM` (`FM`) [95% CI] | Hồi phục | Khi ép $\alpha$ lớn ($\alpha=2.00$) |
| :--- | ---: | ---: | :--- | ---: | :---: | ---: | :--- |
| **`DFlash-Bal`** (3L, 3B, 25K, $N=25$) | `1.3101` | `1.3165` | **`Bias_0.50 = 1.4036`** (Q) | `19.4%` | **`+0.0946 [+0.0547, +0.1350]`** | **vượt Cut** | `1.3194` ($p_V=0.8\%$, `vs Cut: +0.0048 [-0.0040, +0.0135]`) |
| **`MSD-7B`** (1L, 7B, 13K, $N=10$) | `0.8642` | `1.2666` (`FM`) | **`BiasQ_1.25 = 1.3113`** (Q) | `24.5%` | `+0.0472 [-0.0259, +0.1161]` | `111.1%` FM | `1.2699` ($p_V=3.6\%$, `vs FM: +0.0059 [-0.0375, +0.0399]`) |
| **`MSD-d1`** (1L, 3B, 25K, $N=10$) | `0.5923` | `0.8486` (`FM`) | **`BiasQ_1.25/1.50 = 0.8686`** (Q) | `5.7% / 2.4%` | `+0.0136 [-0.0276, +0.0517]` / `+0.0170 [-0.0147, +0.0521]` | `107.8%` FM | `0.8552` ($p_V=0.3\%$, `vs FM: +0.0049 [-0.0092, +0.0219]`) |
| **`MSD-d3`** (3L, 3B, 25K, $N=10$) | `0.1947` | `0.7687` (`0.8186`) | **`BiasAll_1.50 = 0.8070`** (All) | `5.8%` | `+0.0427 [-0.0193, +0.1036]` | `106.7%` MM | `0.7654` ($p_V=1.0\%$, `vs MM: -0.0033 [-0.0345, +0.0281]`) |
| **`DFlash-Smatched`** (3L, 3B, 25K, $N=25$, R5 ref) | `0.9137` | `1.3619` | `Bias_1.50 = 1.3669` (Q) | `0.9%` | `+0.0061 [-0.0032, +0.0171]` | `101.1%` Cut | — |
| **`MSD-d5`** (5L, 3B, 25K, $N=10$) | `0.1847` | `1.1847` (`1.0166`) | `BiasAll_2.00 = 1.1714` (All) | `0.8%` | `-0.0131 [-0.0613, +0.0333]` | `98.7%` MM | *(đã đạt đỉnh tại $\alpha=2.00$)* |

- **Diễn biến trọn vẹn trên `DFlash-Bal` ($N=25$):**
  - `Bias_0.50`: `1.4036` ($p_V=19.4\%$, **`vs Full = +0.0985 [+0.0621, +0.1377]`**, **`vs Cut = +0.0946 [+0.0547, +0.1350]`**)
  - `Bias_0.75`: `1.3921` ($p_V=12.1\%$)
  - `Bias_1.00`: `1.3863` ($p_V=7.3\%$, **`vs Cut = +0.0721 [+0.0487, +0.0984]`**)
  - `Bias_1.50`: `1.3540` ($p_V=2.5\%$, **`vs Cut = +0.0405 [+0.0212, +0.0608]`**)
  - `Bias_2.00`: `1.3194` ($p_V=0.8\%$, `vs Cut = +0.0048 [-0.0040, +0.0135]`)
- **Đỉnh `BiasQ` phụ trên `MSD-d3`:** `BiasQ_2.00 = 0.8502` (`105.1%` `FM`, `vs MM = +0.0904 [-0.0472, +0.2626]`).
- **Tính trung thực thống kê:** Trên `DFlash-Bal` ($N=25$), phần vượt `Cut` dương **có ý nghĩa thống kê chặt suốt dải $\alpha \in [0.50, 1.50]$**. Trên `MSD-d1 / d3 / 7B` ($N=10$), cả 3 model đều tạo đỉnh chữ U ngược cao hơn `FM/MM` (`105.1%–111.1%`) rồi tụt về `FM/MM` ở $\alpha=2.00$, nhưng khoảng tin cậy 95% vs `FM/MM` còn cắt `0` do cỡ mẫu nhỏ ($N=10$).

---

## 4. Bằng chứng 3 — Entropy-Gated $\Delta b$: Bảo vệ Các Head Thị giác Sắc Đẩy `Top20_dt` Vượt Xa `Cut` và `Constant Δb`

Phép phạt $\Delta b(t,h) = -\alpha \max(0, H_{\mathcal{V}}(t,h) - \log 400)$ **miễn phạt hoàn toàn** cho các head đang bám sắc dưới $K_0=400$ token thị giác (`fgz`) và chỉ phạt các head đang trải rộng gây dilution. Nếu các head bám sắc này thực sự đọc được thông tin ảnh hữu ích, `Entropy-Gated` phải bảo toàn tốt hơn `Constant Δb` và vượt xa `Cut` trên **`Top20_dt`**.

### Bảng 3 · Đối chứng `EntBias` vs `Cut` và `Constant Δb` (VDC 25K, $N=25$, $Q_{80}=0.5213$)

| Model / Slice (`n_anc`) | `Full` / `Cut` | Arm `EntBias` | `Ent` $\tau$ | `Const` $\tau$ | `Ent − Cut` [95% CI] | `Ent − Const` [95% CI] | `p_V` mean | `fgz` (mean) |
| :--- | :---: | :--- | ---: | ---: | :---: | :---: | ---: | ---: |
| **`DFlash-Bal` · `All`** (`1,390`) | `1.3129` / `1.3165` | `EntBias_1.25` | **`1.4072`** | `1.3662` | **`+0.0999 [+0.0554, +0.1439]`** | **`+0.0457 [+0.0041, +0.0858]`** | `15.5%` | `2.4%` |
| **`DFlash-Bal` · `All`** (`1,390`) | `1.3129` / `1.3165` | `EntBias_2.00` | `1.4007` | `1.3194` | **`+0.0887 [+0.0536, +0.1256]`** | **`+0.0839 [+0.0502, +0.1192]`** | `10.3%` | `2.4%` |
| **`DFlash-Bal` · `Top20_dt`** (`278`) | `0.8273` / `0.7338` | `EntBias_1.00` | `0.8597` | `0.8453` | **`+0.1015 [+0.0016, +0.1928]`** | `-0.0057 [-0.0814, +0.0612]` | `23.7%` | `3.4%` |
| **`DFlash-Bal` · `Top20_dt`** (`278`) | `0.8273` / `0.7338` | **`EntBias_2.00`** | **`0.8885`** | `0.7158` | **`+0.1240 [+0.0288, +0.2169]`** | **`+0.1464 [+0.0620, +0.2291]`** | `14.6%` | `3.4%` |
| **`DFlash-Bal` · `Bot80_dt`** (`1,112`) | `1.4344` / `1.4622` | `EntBias_1.00` | **`1.5432`** | `1.5216` | **`+0.0901 [+0.0318, +0.1494]`** | `+0.0248 [-0.0182, +0.0705]` | `17.1%` | `2.1%` |
| **`DFlash-Bal` · `Bot80_dt`** (`1,112`) | `1.4344` / `1.4622` | `EntBias_2.00` | `1.5288` | `1.4703` | **`+0.0720 [+0.0338, +0.1115]`** | **`+0.0630 [+0.0266, +0.1018]`** | `9.2%` | `2.1%` |
| **`DFlash-Smatched` · `Top20_dt`** (`278`) | `0.4353` / `0.7950` | **`EntBias_1.25`** | **`0.8813`** | `0.8237` | `+0.0970 [-0.0093, +0.2036]` | `+0.0721 [-0.0309, +0.1767]` | `18.5%` | `4.2%` |
| **`DFlash-Smatched` · `Top20_dt`** (`278`) | `0.4353` / `0.7950` | `EntBias_1.50` | `0.8741` | `0.8058` | `+0.0916 [-0.0154, +0.1949]` | `+0.0880 [-0.0226, +0.1948]` | `15.4%` | `4.3%` |

- **Dấu vết cơ chế trong entropy head (`fgz`):** tỷ lệ head tự gom sắc dưới $K_0=400$ luôn **cao hơn ở `Top20_dt` so với `Bot80_dt`**:
  - `DFlash-Bal`: `Top20_dt = 2.8%–3.4%` vs `Bot80_dt = 1.6%–2.1%`.
  - `DFlash-Smatched`: `Top20_dt = 1.5%–4.5%` vs `Bot80_dt = 1.0%–3.4%`.
- **Không phải chỉ do đổi thang $\alpha$:** `EntBias_2.00` trên `DFlash-Bal All` có độ phạt trung bình **mạnh hơn** `Const_1.00` (`delta_b_mean = -4.90` vs `-4.12`), nhưng vẫn giữ $p_V$ cao hơn (`10.3%` vs `7.3%` trên `All`; `14.6%` trên `Top20_dt`) và đạt `Top20_dt` cao hơn (`0.8885` vs `0.8453`, trong khi `Const_2.00` tụt xuống `0.7158` — **tệ hơn cả `Cut 0.7338`**). Điều này khẳng định các head entropy thấp thực sự giữ thông tin thị giác có giá trị.

---

## 5. Bằng chứng 4 — Giữ Ít Visual Token Vật Lý (`K256 / Ret10%`) Thắng `Cut` & Nén Tĩnh (`E4`) Phá Đúng `Top20_dt`

### 5.1. Giữ tập nhỏ visual token vật lý vượt `Cut`

| Dataset / Model | Slice (`n_anc`) | So sánh | $\tau$ arm | $\tau$ `Cut` | Chênh lệch [95% CI] |
| :--- | :--- | :--- | ---: | ---: | :---: |
| **VDC 25K · `DFlash-Bal`** ($N=25$) | `All` (`1,390`) | `Ret10 − Cut` | `1.3878` | `1.3194` | **`+0.0770 [+0.0428, +0.1121]`** |
| **VDC 25K · `DFlash-Bal`** ($N=25$) | `All` (`1,390`) | `K256 − Cut` | `1.3511` | `1.3194` | **`+0.0323 [+0.0172, +0.0472]`** |
| **VMME 25K · `DFlash-Bal`** ($N=100$) | `All` (`6,033`) | `K256 − Cut` | `1.6043` | `1.5911` | **`+0.0133 [+0.0020, +0.0246]`** |
| **VMME 25K · `DFlash-Bal`** ($N=100$) | **`Top20_dt`** (`1,207`) | `Ret10 − Cut` | `0.7697` | `0.6761` | **`+0.0959 [+0.0415, +0.1516]`** |
| **VMME 25K · `DFlash-Bal`** ($N=100$) | **`Top20_dt`** (`1,207`) | `Full − Cut` | `0.7730` | `0.6761` | **`+0.0851 [+0.0150, +0.1539]`** |

Đáng chú ý trên Video-MME `DFlash-Bal Top20_dt`: **ngay cả khi chịu đủ 25K dilution**, `Full` (`0.7730`) vẫn vượt `Cut` (`0.6761`) một khoảng **`+0.0851 [+0.0150, +0.1539]`**.

### 5.2. Phản chứng từ nén tĩnh `E4` tại cùng ngân sách $K=256$ (VDC 25K, $N=25$)

Giữ cùng số lượng token $K=256$ (mức dilution tương đương nhau), nhưng thay bằng các phương pháp làm mờ (`MeanPool256`) hoặc chọn lệch theo layer giữa của Target (`L18AttnTop256`):

| Model | Phương pháp `E4` | `All` vs `K256` [95% CI] | **`Top20_dt` vs `K256` [95% CI]** | `Bot80_dt` vs `K256` [95% CI] |
| :--- | :--- | :---: | :---: | :---: |
| **`DFlash-Bal`** | `L18AttnTop256` | `-0.0246 [-0.0482, -0.0015]` | **`-0.0779 [-0.1485, -0.0091]`** | `-0.0089 [-0.0292, +0.0117]` |
| **`DFlash-Bal`** | `MeanPool256` | `-0.0274 [-0.0440, -0.0111]` | **`-0.0828 [-0.1439, -0.0307]`** | `-0.0118 [-0.0266, +0.0037]` |
| **`DFlash-Bal`** | `Random256` | `-0.0088 [-0.0230, +0.0052]` | `-0.0357 [-0.0745, +0.0002]` | `+0.0005 [-0.0137, +0.0141]` |
| **`DFlash-Smatched`** | `L18AttnTop256` | `-0.0051 [-0.0239, +0.0132]` | `-0.0220 [-0.0559, +0.0080]` | `+0.0025 [-0.0194, +0.0235]` |
| **`DFlash-Smatched`** | `MeanPool256` | `-0.0117 [-0.0253, +0.0010]` | `-0.0159 [-0.0343, +0.0000]` | `-0.0110 [-0.0286, +0.0054]` |
| **`DFlash-Smatched`** | `Random256` | `+0.0174 [+0.0031, +0.0319]` | `+0.0298 [+0.0037, +0.0584]` | `+0.0154 [-0.0028, +0.0347]` |

**Ý nghĩa:** Trên `DFlash-Bal`, việc làm mờ (`MeanPool256`) hay chọn lệch (`L18AttnTop256`) ở cùng $K=256$ **phá mạnh đúng nhóm `Top20_dt`** (`-0.0779` và `-0.0828`, CI âm chặt), còn `Bot80_dt` gần `0`. Nếu drafter không khai thác nội dung chi tiết bên trong visual token, phép nén tĩnh tại cùng $K=256$ không thể gây sụp khu trú như vậy.

---

## 6. Bằng chứng 5 & 6 — Đảo Dấu Tốc Độ Thực trên GPU (`RTX 3090`) & Kênh Gián Tiếp qua Text Hidden (`A5`)

### 6.1. Bằng chứng 5 — Đo tốc độ đầu-cuối thực tế trên RTX 3090 (`f4_b2_tree.jsonl`, VDC 25K, $N=10$)

| Model | Tree Mode | Điều kiện | `ms/tok` | $\tau_{\text{eff}}$ | $\tau_{\text{proposal}}$ | Spec Decode (s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **`DFlash-Bal`** | **`G63`** | **`Full`** | **`11.6159`** | **`3.3726`** | **`2.3821`** | `2.9004` |
| **`DFlash-Bal`** | **`G63`** | `Cut` | `11.7612` | `3.2229` | `2.2301` | `2.8496` |
| **`DFlash-Bal`** | `G30` | `Full` | `11.4978` | **`3.1701`** | **`2.1775`** | `2.8185` |
| **`DFlash-Bal`** | `G30` | `Cut` | `11.4544` | `3.0735` | `2.0846` | `2.8770` |
| `DFlash-Smatched` | `G30` | `Full` | `14.0748` | `2.5857` | `1.5915` | `3.4262` |
| `DFlash-Smatched` | `G30` | `Cut` | **`11.2174`** | **`3.1327`** | **`2.1422`** | `2.7460` |

Trên `DFlash-Bal · G63`, lợi ích thông tin của visual token đủ lớn để **bù thừa cả thuế Softmax Dilution lẫn chi phí băng thông đọc 25K KV cache**, giúp `Full` đạt $\tau_{\text{eff}}$ cao hơn (`3.373` vs `3.223`) và tốc độ `ms/tok` nhanh hơn `Cut` (`11.62` vs `11.76 ms/tok`). Ngược lại, `DFlash-Smatched` đảo dấu hoàn toàn (`Cut 11.22` vs `Full 14.07 ms/tok`). *(Ghi chú: trung bình `Spec Decode (s)` ở `G63 Full` slightly cao hơn `Cut` do khác biệt phân bố độ dài/round theo mẫu, nhưng `ms/tok` chuẩn hóa theo token sinh ra của `Full` thấp hơn.)*

### 6.2. Bằng chứng 6 — Kênh thông tin thị giác gián tiếp qua Text Hidden (`A5`, khi đã cắt `K=0`)

Ngay cả khi drafter **không đọc trực tiếp bất kỳ visual KV nào** (`Cut`, $K=0$), thay đổi video ở bước Target prefill (`G` = đúng video, `S` = video khác, `A` = xáo/biến đổi, `N` = không video) làm $\tau$ của `DFlash-Bal` tụt mạnh:

| Dataset ($N$) | `G` (đúng) | `S` (khác) | `A` (xáo) | `N` (trống) | `G − S` [95% CI] | `G − A` [95% CI] | `G − N` [95% CI] |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **VDC 25K** ($N=25$) | `1.3194` | `1.1712` | `1.1568` | `1.1914` | **`+0.1526 [+0.1005, +0.2038]`** | **`+0.1659 [+0.1179, +0.2174]`** | **`+0.1330 [+0.0857, +0.1846]`** |
| **Video-MME 25K** ($N=100$) | `1.5911` | `1.4794` | `1.5034` | `1.5024` | **`+0.1114 [+0.0802, +0.1426]`** *(p>0: 9.999e-5)* | **`+0.0930 [+0.0610, +0.1239]`** | **`+0.0901 [+0.0626, +0.1173]`** |

**Liên kết giữa hai kênh:** `A5` giải thích vì sao **`Bot80_dt` ít cần visual KV trực tiếp** (Target đã nén sẵn ngữ cảnh toàn cục của video vào $H[\text{Text}]$). Tuy nhiên, **Bằng chứng 1–5** chứng minh kênh gián tiếp $H[\text{Text}]$ **không thay thế được kênh trực tiếp ở `Top20_dt`**.

---

## 7. Bản chất Đuôi nặng ($d_t$), Ranh giới Tuyên bố & Danh mục Artifact

### 7.1. Phân bố phân vị `d_t_slot1` (đo trực tiếp mức độ phụ thuộc thị giác của Target)

| Dataset (`n_anchors`) | `p10` | `p25` | `p50` | `p75` | `p80` ($Q_{80}$) | `p90` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **VDC** (`1,390`, `variant=='S'`) | `-0.1963` | `-0.0336` | `+0.0205` | `+0.3636` | **`+0.5213`** | **`+1.3070`** |
| **Video-MME** (`6,033`, `variant=='S'`) | `-0.1760` | `-0.0313` | `+0.0115` | `+0.2561` | **`+0.3944`** | **`+1.1296`** |

Hơn 50% vị trí sinh có $d_t \approx 0$ (chủ yếu dựa ngôn ngữ / đã đủ trong $H[\text{Text}]$). Tuy nhiên, ở đuôi trên (**`Top-20%`**), $d_t \ge 0.39–0.52$ nats (và **`p90 > 1.13–1.31` nats**) — đúng nơi visual token mang thông tin dự đoán quyết định cho cả Target lẫn Drafter.

### 7.2. Ranh giới Tuyên bố (Claim Boundaries)

1. **Không tuyên bố visual token giúp ích đồng đều ở mọi token:** giá trị thực của visual KV trực tiếp mang **phân bố đuôi nặng (`Top20_dt`)** và phụ thuộc độ mạnh thị giác của checkpoint (`DFlash-Bal` > `DFlash-Smatched`).
2. **Mức độ chắc chắn thống kê theo cỡ mẫu:** chỉ `DFlash-Bal` ($N=25$) có khoảng tin cậy 95% dương chặt khi so đỉnh $\Delta b$ với `Cut` (`+0.0946` Constant, `+0.0999` Entropy-Gated). Trên `MSD-d1 / d3 / 7B` ($N=10$), cả 3 model đều tạo đỉnh chữ U ngược vượt `FM/MM` (`105.1%–111.1%`), nhưng 95% CI so với `FM/MM` còn cắt `0`.
3. **Phạm vi budget & dataset:** `MSD-7B` chạy ở `B=13000` (do trần VRAM 24 GB RTX 3090); thí nghiệm `Entropy-Gated` và bảng 6-model $\Delta b$ hiện chạy trên **VDC** (chưa có đối chứng phạt logit trên Video-MME cho 5 model mới ngoài `DFlash-Smatched`).
4. **Không suy diễn thành "nên giữ Full 25K thô":** chứng minh visual token có thông tin hữu ích bác bỏ cắt mù `K=0`, nhưng trên GPU thực vẫn cần kết hợp **Bounded-$K$** (để giảm băng thông đọc Draft KV) với **Entropy-Gated Visual Logit Debiasing** (để khử dilution mà vẫn bảo toàn `Top20_dt`).

### 7.3. Danh mục Artifact nguồn

| Thành phần | Artifact |
| :--- | :--- |
| R5 VDC (scorecard, $d_t$, `SwapV`, `V0`, `E4`, `A5`, RTX 3090) | [scorecard_e1_e7.json](file:///home/hust/Phuc/VDFlash/results/final_v22_r5/scorecard_e1_e7.json), [f1_target.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r5/f1_target.parquet), [f2_instr.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r5/f2_instr.parquet), [f2_a1_25k.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r5/f2_a1_25k.parquet), [f2_a2d.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r5/f2_a2d.parquet), [f2_swapv.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r5/f2_swapv.parquet), [f2_b1.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r5/f2_b1.parquet), [f4_b2_tree.jsonl](file:///home/hust/Phuc/VDFlash/results/final_v22_r5/f4_b2_tree.jsonl) |
| R6 Video-MME (Holm-Bonferroni, $d_t$, `SwapV`, `V0`, `A5`) | [scorecard_r6_holm005.json](file:///home/hust/Phuc/VDFlash/results/final_v22_r6/scorecard_r6_holm005.json), [scorecard_r6_holm005.md](file:///home/hust/Phuc/VDFlash/results/final_v22_r6/scorecard_r6_holm005.md), [f1_target.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r6/f1_target.parquet), [f2_instr.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r6/f2_instr.parquet), [f2_a1_25k.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r6/f2_a1_25k.parquet), [f2_a2d.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r6/f2_a2d.parquet), [f2_swapv.parquet](file:///home/hust/Phuc/VDFlash/results/final_v22_r6/f2_swapv.parquet) |
| Cross-arch Constant Visual Logit Debiasing (6 model) | [summary.md](file:///home/hust/Phuc/VDFlash/results/logit_debias_cross_arch_20261223/summary.md), [summary.json](file:///home/hust/Phuc/VDFlash/results/logit_debias_cross_arch_20261223/summary.json) |
| Entropy-Gated vs Constant $\Delta b$ (VDC 25K, $N=25$) | [summary.md](file:///home/hust/Phuc/VDFlash/results/entropy_gated_debias_20261223/summary.md), [summary.json](file:///home/hust/Phuc/VDFlash/results/entropy_gated_debias_20261223/summary.json), [dflash_bal.parquet](file:///home/hust/Phuc/VDFlash/results/entropy_gated_debias_20261223/dflash_bal.parquet), [dflash_smatched.parquet](file:///home/hust/Phuc/VDFlash/results/entropy_gated_debias_20261223/dflash_smatched.parquet) |
| Báo cáo cơ chế Softmax Dilution (đồng hành) | [Softmax_Dilution_va_Logit_Debiasing_6_Models.md](file:///home/hust/Phuc/VDFlash/markdown/28_12_26/Softmax_Dilution_va_Logit_Debiasing_6_Models.md) |
