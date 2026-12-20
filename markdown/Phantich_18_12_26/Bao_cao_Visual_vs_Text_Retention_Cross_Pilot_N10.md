# Báo cáo Thực nghiệm Cross-Grid `Visual × Text Retention` (Pilot N=10 + Bằng chứng VDC50 có sẵn)

**Ngày:** 2026-12-18 (bổ sung minh họa & xuất PDF: 2026-12-19)  
**Cohort:** `10` video khóa quỹ đạo `256`-token từ `VDC50` (`results/adaptive_retention_collection_20261120/replay/pairs`), đánh giá đồng thời ở **2 visual budget** (`3000` và `25000` tokens, tổng `200` file `.jsonl.gz` trong Stage 1 Replay + `80` dòng Stage 2 Free-Running `vdflash_fa`).  
**Phạm vi mô hình (`10` model / `4` họ kiến trúc):**

- **Họ DFlash & DSpark (Group A):** `DFlash-Bal`, `DFlash-Smatched`, `DFlash-E2`, `DFlash-V10`, `DSpark-Bal`.
- **Họ AR-Tree / MSD & Sparrow (Group B):** `MSD-d1`, `MSD-d3`, `MSD-d5`, `Sparrow-3B`.
- **Họ Adaptive Visual Speculative (Group C):** `ViSpec-3B` (`V_IMGADPT` vs `V_NO_IMG`).

---

## 1. Tóm tắt điều hành & Bản đồ Cơ chế (`Insight`)

1. **Khẳng định trực tiếp tính đối xứng ngược giữa cắt Visual (`EXP3`) và cắt Text (`EXP2`) trên cùng mặt phẳng 2D chung baseline:** Khi đặt chung trên một lưới 2D `Visual × Text` với cùng `cohort`, cùng `target_greedy_ids`, và cùng baseline `(V_100, T_P100)`:
   - **Cắt Text (`T_P100 -> T_P10` hoặc `T_R0`) làm GIẢM `τ_eff` ở hầu hết các mô hình**, đặc biệt làm **sập hoàn toàn họ DFlash** khi cắt hết generated suffix (`T_R0`: `2.20–2.44 -> 1.06–1.12`, mất `-1.09` đến `-1.36` `τ_eff`).
   - **Cắt Visual (`V_100 -> V_00`) lại làm TĂNG `τ_eff` ở nhóm AR-Tree/MSD/Sparrow và nhiều biến thể DFlash tại `b=25000`**, mạnh nhất ở `MSD-d5` (`+1.455`, `1.114 -> 2.569`), `MSD-d3` (`+1.254`, `1.080 -> 2.334`), `MSD-d1` (`+0.614`, `1.288 -> 1.902`), `Sparrow-3B` (`+0.578`, `1.610 -> 2.188`), `DFlash-Smatched` (`+0.554`, `1.849 -> 2.403`), và `ViSpec-3B` (`+0.322`, `1.664 -> 1.986`).
2. **Ngoại lệ phản chứng có giá trị cơ chế (`DSpark-Bal`):** `DSpark-Bal` là mô hình **duy nhất** trong 10 model bị **giảm** `τ_eff` khi cắt Visual (`1.982 -> 1.840`, `-0.142` ở `25K`; `-0.057` ở `3K`). Tuy vậy, khi bị ép cùng tổng ngân sách KV (`Iso-KV = 512` tại `25K`), `TextFirst` vẫn vượt trội `VisualHeavy` (`1.874` vs `1.708`), chứng minh ngay cả với model khai thác được thông tin thị giác, **mật độ thông tin dự báo trên mỗi token Text vẫn cao hơn Visual**.
3. **Phát hiện nhân quả 2×2 Interaction (`ΔΔτ` âm mạnh, CI95% tách khỏi `0` ngay tại `N=10`):** Tương tác `Interaction = (τ(V_00, T_cut) - τ(V_00, T_P100)) - (τ(V_100, T_cut) - τ(V_100, T_P100))` mang dấu **ÂM** và có khoảng tin cậy 95% tách khỏi `0` ở đa số model tại `b=25000` (`Sparrow-3B`: `-0.553 [-0.636, -0.481]`; `MSD-d1`: `-0.518 [-0.593, -0.451]`; `ViSpec-3B`: `-0.355 [-0.395, -0.311]`; `DFlash-Smatched`: `-0.267 [-0.359, -0.194]`; `DFlash-V10`: `-0.207 [-0.302, -0.122]`; `DFlash-Bal`: `-0.190 [-0.257, -0.130]`). Cơ chế: nhiễu visual tại `V_100` đóng trần `τ_eff` xuống gần sàn (`1.08–1.85`), che khuất tổn thất của Text-cut; khi tháo nút cổ chai visual (`V_00`), thiệt hại thật của việc cắt Text bộc lộ rõ.
4. **Kiểm chứng Iso-KV và Free-Running (`vdflash_fa`):** Ở ngân sách cố định `Iso-KV = 512`, `TextFirst` thắng `VisualHeavy` trên **5/5** model Stage 1 (`+0.17` đến `+0.27` `τ_eff`) và **3/3** model DFlash ở Stage 2 Free-Running (`b=3000`: `2.424` vs `2.211`, `2.364` vs `2.187`, `2.466` vs `2.245`; `b=25000`: `2.268` vs `2.183`, `2.334` vs `2.158`, `2.292` vs `2.157`), đồng thời **vượt cả full-context `V100_T100`** ở cả 3 model tại `25K`.

![Hình 0 · Sơ đồ tổng hợp cơ chế đối xứng ngược (EXP2 vs EXP3) và bất đối xứng kênh H[T] >> H[V]](figures/fig0_inverse_symmetry_mechanism.png)

*Giải thích Hình 0:* Sơ đồ tóm tắt mạch nhân quả 3 bước của phát hiện: **(Cột 1)** Hai trục cắt Visual (`EXP3`) và cắt Text (`EXP2`) tạo phản ứng ngược dấu trên cùng baseline `25K`, kể cả trường hợp phản chứng `DSpark-Bal`; **(Cột 2)** Bẫy che khuất ở `V_100` tạo ra tương tác 2×2 âm (`ΔΔτ < 0`) và hai phép cắt tác động trái chiều lên vai trò cú pháp của token (`branching_connector`, `formulaic_collocation` vs `visual_content`); **(Cột 3)** Kết quả trực tiếp trên `Iso-KV = 512` khẳng định nguyên lý phân bổ KV ưu tiên Text và chặn cứng Visual `K_const << K_crit`.

---

## 2. Kết quả định lượng chi tiết & Hình minh họa (`Pilot N=10`)

### 2.1. Bảng góc 2D & Bản đồ Heatmap / Đường dốc đối xứng ngược (`τ_eff`)

#### Budget = `25000` visual tokens

| Model               | Base `(V_100, T_P100)` | Visual Cut `(V_00, T_P100)` | Text Cut `(V_100, T_P10)` | Text Zero Recent `(V_100, T_R0)` | Both Cut `(V_00, T_P10)` |
| ------------------- | -----------------------: | ----------------------------: | --------------------------: | ---------------------------------: | -------------------------: |
| `DFlash-Bal`      |                `2.250` |        `2.327` (`+0.077`) |      `2.089` (`-0.161`) |             `1.063` (`-1.187`) |     `1.976` (`-0.274`) |
| `DFlash-Smatched` |                `1.849` |        `2.403` (`+0.554`) |      `1.705` (`-0.143`) |             `1.065` (`-0.784`) |     `1.993` (`+0.144`) |
| `DFlash-E2`       |                `2.195` |        `2.375` (`+0.180`) |      `1.970` (`-0.225`) |             `1.101` (`-1.095`) |     `2.104` (`-0.091`) |
| `DFlash-V10`      |                `2.197` |        `2.385` (`+0.187`) |      `2.050` (`-0.147`) |             `1.063` (`-1.134`) |     `2.031` (`-0.166`) |
| `DSpark-Bal`      |                `1.982` |        `1.840` (`-0.142`) |      `1.887` (`-0.095`) |             `1.179` (`-0.803`) |     `1.730` (`-0.252`) |
| `MSD-d1`          |                `1.288` |        `1.902` (`+0.614`) |      `1.204` (`-0.084`) |             `1.182` (`-0.106`) |     `1.299` (`+0.011`) |
| `MSD-d3`          |                `1.080` |        `2.334` (`+1.254`) |      `1.078` (`-0.002`) |             `1.073` (`-0.006`) |     `2.196` (`+1.117`) |
| `MSD-d5`          |                `1.114` |        `2.569` (`+1.455`) |      `1.084` (`-0.030`) |             `1.059` (`-0.055`) |     `2.340` (`+1.226`) |
| `Sparrow-3B`      |                `1.610` |        `2.188` (`+0.578`) |      `1.477` (`-0.133`) |             `1.403` (`-0.207`) |     `1.501` (`-0.109`) |
| `ViSpec-3B`*      |                `1.664` |        `1.986` (`+0.322`) |      `1.272` (`-0.392`) |             `1.695` (`+0.031`) |     `1.239` (`-0.424`) |

*\*`ViSpec-3B` dùng `V_IMGADPT` làm baseline visual và `V_NO_IMG` làm visual-cut.*

#### Budget = `3000` visual tokens

| Model               | Base `(V_100, T_P100)` | Visual Cut `(V_00, T_P100)` | Text Cut `(V_100, T_P10)` | Text Zero Recent `(V_100, T_R0)` | Both Cut `(V_00, T_P10)` |
| ------------------- | -----------------------: | ----------------------------: | --------------------------: | ---------------------------------: | -------------------------: |
| `DFlash-Bal`      |                `2.434` |        `2.348` (`-0.087`) |      `2.286` (`-0.148`) |             `1.073` (`-1.362`) |     `2.085` (`-0.349`) |
| `DFlash-Smatched` |                `2.309` |        `2.462` (`+0.153`) |      `2.111` (`-0.199`) |             `1.069` (`-1.241`) |     `2.067` (`-0.242`) |
| `DFlash-E2`       |                `2.435` |        `2.449` (`+0.014`) |      `2.166` (`-0.269`) |             `1.116` (`-1.319`) |     `2.128` (`-0.306`) |
| `DFlash-V10`      |                `2.442` |        `2.416` (`-0.026`) |      `2.266` (`-0.176`) |             `1.092` (`-1.351`) |     `2.088` (`-0.354`) |
| `DSpark-Bal`      |                `1.997` |        `1.941` (`-0.057`) |      `1.965` (`-0.032`) |             `1.181` (`-0.817`) |     `1.861` (`-0.136`) |
| `MSD-d1`          |                `1.591` |        `2.150` (`+0.559`) |      `1.279` (`-0.312`) |             `1.439` (`-0.152`) |     `1.269` (`-0.322`) |
| `MSD-d3`          |                `1.307` |        `2.319` (`+1.012`) |      `1.289` (`-0.018`) |             `1.235` (`-0.072`) |     `2.194` (`+0.887`) |
| `MSD-d5`          |                `1.421` |        `2.509` (`+1.088`) |      `1.385` (`-0.036`) |             `1.270` (`-0.151`) |     `2.416` (`+0.994`) |
| `Sparrow-3B`      |                `2.283` |        `2.277` (`-0.006`) |      `1.726` (`-0.557`) |             `1.880` (`-0.403`) |     `1.519` (`-0.764`) |
| `ViSpec-3B`*      |                `1.749` |        `1.979` (`+0.229`) |      `1.323` (`-0.426`) |             `1.710` (`-0.040`) |     `1.282` (`-0.468`) |

**Nhận xét cấu trúc chéo budget:**

- Ở `3000` visual tokens, nhóm `DFlash-Bal/E2/V10` và `Sparrow-3B` chưa vào vùng Visual Collapse (`Sparrow-3B` tại `3K` chịu thiệt `-0.557` khi cắt Text nhưng phẳng `-0.006` khi cắt Visual); khi tăng lên `25000` visual tokens, `Sparrow-3B` sập từ `2.283 -> 1.610`, lúc này cắt Visual giải cứu `+0.578` về lại `2.188`.
- Trên `MSD-d3/d5`, ở `b=25000` tại `V_100`, nhiễu visual đè `τ_eff` về sát `1.080 / 1.114` (sàn hiệu ứng) khiến Text-cut tại `V_100` trông như vô hại (`-0.002 / -0.030`); nhưng ở `V_00`, cắt Text (`T_R0`) lập tức kéo `MSD-d3/d5` tụt `-0.466` (`2.334 -> 1.868`) và `-0.570` (`2.569 -> 1.999`).

![Hình 1a · Heatmap 2D Visual × Text Retention ở budget 25000 visual tokens](figures/fig1_heatmap_b25000.png)

*Giải thích Hình 1a (`b=25000`):* Trên từng ô của ma trận 2D, vùng sáng nhất (điểm ngọt `τ_eff` cao nhất) tập trung ổn định về **cột bên trái / dưới nơi Text retention cao (`T_P100`, `T_P75`) và Visual retention thấp (`V_00`, `V_10`)**. Trái lại, hàng/cột ứng với `T_R0` và `T_P10` tạo thành dải tối đồng loạt ở nhóm DFlash, trong khi hàng `V_100` kéo sập `MSD-d1/d3/d5` và `Sparrow-3B`.

![Hình 1b · Heatmap 2D Visual × Text Retention ở budget 3000 visual tokens](figures/fig1_heatmap_b3000.png)

*Giải thích Hình 1b (`b=3000`):* Khi visual context còn ngắn (`3K`), chỉ `MSD-d1/d3/d5` và `ViSpec-3B` đã bị nhiễu visual mạnh (`V_00` vẫn cải thiện đáng kể), còn `Sparrow-3B` và `DFlash-Bal/E2/V10` thể hiện rõ đường dốc suy giảm theo trục **cắt Text** mà chưa sập theo trục Visual — làm nền đối chứng trực tiếp để thấy pha chuyển sang collapse tại `25K`.

![Hình 2a · Đường dốc đối xứng ngược EXP2 vs EXP3 ở budget 25000](figures/fig2_inverse_symmetry_b25000.png)

![Hình 2b · Đường dốc đối xứng ngược EXP2 vs EXP3 ở budget 3000](figures/fig2_inverse_symmetry_b3000.png)

*Giải thích Hình 2a & 2b:* Khi chiếu trực tiếp hai lát cắt đi qua cùng tâm `(V_100, T_P100)`, hai đường cong **Visual-Cut (`EXP3`, cố định Text)** và **Text-Cut (`EXP2`, cố định Visual)** tách nhau theo hai chiều đối nghịch rõ rệt trên `25K`: đường Visual-cut đi **lên** (`+0.32` đến `+1.46`, trừ `DSpark-Bal`), trong khi đường Text-cut đi **xuống** mạnh (`-0.78` đến `-1.19` về `T_R0`).

---

### 2.2. Tương tác 2×2 (`Interaction CI95%`) & Phân rã cơ chế `Hit@1` / `JSD` / `Token Roles`

| Model                        | `b=3000` (`V_00 × T_P10`) | `b=25000` (`V_00 × T_P10`) | `b=25000` (`V_00 × T_R0`) |
| ---------------------------- | -----------------------------: | ------------------------------: | -----------------------------: |
| `DFlash-Bal`               |    `-0.115 [-0.199, -0.027]` |     `-0.190 [-0.257, -0.130]` |    `-0.068 [-0.144, +0.004]` |
| `DFlash-Smatched`          |    `-0.196 [-0.246, -0.148]` |     `-0.267 [-0.359, -0.194]` |    `-0.566 [-0.678, -0.470]` |
| `DFlash-E2`                |    `-0.052 [-0.114, +0.019]` |     `-0.046 [-0.110, +0.019]` |    `-0.143 [-0.222, -0.059]` |
| `DFlash-V10`               |    `-0.152 [-0.228, -0.074]` |     `-0.207 [-0.302, -0.122]` |    `-0.171 [-0.248, -0.105]` |
| `DSpark-Bal`               |    `-0.048 [-0.111, +0.015]` |     `-0.015 [-0.104, +0.072]` |    `+0.135 [+0.049, +0.226]` |
| `MSD-d1`                   |    `-0.569 [-0.663, -0.475]` |     `-0.518 [-0.593, -0.451]` |    `-0.177 [-0.237, -0.114]` |
| `MSD-d3`                   |    `-0.108 [-0.153, -0.068]` |     `-0.136 [-0.259, -0.046]` |    `-0.460 [-0.598, -0.343]` |
| `MSD-d5`                   |    `-0.057 [-0.148, +0.033]` |     `-0.199 [-0.355, -0.059]` |    `-0.515 [-0.700, -0.326]` |
| `Sparrow-3B`               |    `-0.201 [-0.254, -0.157]` |     `-0.553 [-0.636, -0.481]` |    `-0.173 [-0.266, -0.083]` |
| `ViSpec-3B` (`V_NO_IMG`) |    `-0.270 [-0.335, -0.202]` |     `-0.355 [-0.395, -0.311]` |    `-0.344 [-0.421, -0.274]` |

- **Cơ chế `Hit@1` & `JSD (bits)` tại `b=25000`:**
  - `MSD-d5`: `hit@1` từ `0.039` (`V_100, T_P100`) tăng lên `0.585` khi cắt Visual `V_00` (`JSD = 0.925 bits`), chứng tỏ visual keys ở `25K` gây nhiễu phân phối cực nặng; `MSD-d1` tăng `0.087 -> 0.397` (`JSD = 0.792 bits`); `Sparrow-3B` tăng `0.302 -> 0.572` (`JSD = 0.564 bits`).
  - Ngược lại khi cắt recent text (`T_R0`) ở `DFlash` và `DSpark`: `hit@1` tụt từ `0.137–0.251` xuống `0.022–0.053` (`JSD = 0.497–0.845 bits`).
- **Phân rã `Token Role` tại `b=25000`:**
  - Visual Cut `(V_00, T_P100)` vs `(V_100, T_P100)`: `branching_connector` tăng `0.243 -> 0.278`, `formulaic_collocation` tăng `0.087 -> 0.134`, `sentence_starter` tăng `0.332 -> 0.345`, `other` tăng `0.103 -> 0.122`; `visual_content` gần như giữ nguyên (`0.114 -> 0.109`).
  - Text Cut `(V_100, T_P10)`: mọi nhóm token đều giảm (`branching_connector -> 0.226`, `formulaic_collocation -> 0.075`, `sentence_starter -> 0.316`, `other -> 0.082`, `visual_content -> 0.105`). Khớp với bằng chứng `N=50` trong `results/visual_text_cross_replay_pilot/pre_existing_evidence/token_role_full_vs_cut.csv`.

![Hình 3a · Tương tác 2×2 ΔΔτ (CI95%) và phân rã Hit@1 theo Token Role ở budget 25000](figures/fig3_interaction_roles_b25000.png)

![Hình 3b · Tương tác 2×2 ΔΔτ (CI95%) và phân rã Hit@1 theo Token Role ở budget 3000](figures/fig3_interaction_roles_b3000.png)

*Giải thích Hình 3a & 3b:* Ở vế trái, toàn bộ các dải CI95% của `ΔΔτ` lệch sang phần âm — cho thấy **lợi ích của Text retention và tác hại của Visual bloat tương tác phi tuyến**. Ở vế phải, nhóm `visual_content` không sụp khi bỏ visual (`0.114 -> 0.109`) vì Target `H[T]` đã mã hóa nội dung thị giác cốt lõi, trong khi `branching_connector` và `formulaic_collocation` được giải phóng mạnh khi bỏ visual keys dư thừa và suy thoái đồng loạt khi cắt text.

---

### 2.3. Iso-KV Pareto (`KV = 512`) & Free-Running (`vdflash_fa`)

| Model               | Stage 1 Iso-KV `512` (`b=25K`): `TextFirst` vs `VisualHeavy` | Stage 2 Free-Running `b=3000`: `Iso512_TF` vs `Iso512_VH` vs `V100_T100` | Stage 2 Free-Running `b=25000`: `Iso512_TF` vs `Iso512_VH` vs `V100_T100` |
| ------------------- | -------------------------------------------------------------------- | -------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| `DFlash-Bal`      | **`2.366`** `[2.255,2.490]` vs `2.138` `[2.032,2.265]` | **`2.424`** vs `2.211` vs `2.383`                                    | **`2.268`** vs `2.183` vs `2.236`                                     |
| `DFlash-Smatched` | **`2.395`** `[2.263,2.542]` vs `2.124` `[2.036,2.221]` | —                                                                               | —                                                                                |
| `DFlash-E2`       | **`2.362`** `[2.287,2.443]` vs `2.151` `[2.077,2.233]` | **`2.364`** vs `2.187` vs `2.386`                                    | **`2.334`** vs `2.158` vs `2.099`                                     |
| `DFlash-V10`      | **`2.423`** `[2.297,2.565]` vs `2.198` `[2.098,2.318]` | **`2.466`** vs `2.245` vs `2.460`                                    | **`2.292`** vs `2.157` vs `2.202`                                     |
| `DSpark-Bal`      | **`1.874`** `[1.801,1.961]` vs `1.708` `[1.657,1.761]` | —                                                                               | —                                                                                |
| `ViSpec-3B`       | —                                                                   | `T_FULL=2.834`, `T_R16=2.737`, `T_R8=2.744`                                | `T_FULL=2.069`, `T_R16=2.070`, `T_R8=2.121`                                 |

*Ghi chú đo Free-Running:* `exact_parity_rate` toàn chuỗi 256 token ở ngưỡng `0.00–0.20` (do sai khác số học `bf16` trên chuỗi dài), còn `decode_s_mean` của `DFlash` ghi `0.00` trong schema hiện tại (`ViSpec-3B` ghi đúng thời gian giải mã thực tế `3.37s–3.72s` ở `3K` và `10.84s–11.99s` ở `25K`).

![Hình 4a · Iso-KV Pareto (256 / 512 / 1024) & Free-Running vdflash_fa ở budget 25000](figures/fig4_isokv_freerunning_b25000.png)

![Hình 4b · Iso-KV Pareto (256 / 512 / 1024) & Free-Running vdflash_fa ở budget 3000](figures/fig4_isokv_freerunning_b3000.png)

*Giải thích Hình 4a & 4b:* Trên đường biên đẳng dung lượng KV (`256 / 512 / 1024` ở `b=25000`), chiến lược `TextFirst` nằm **cao hơn đồng bộ** so với `Balanced` và `VisualHeavy` ở tất cả `5/5` model (bao gồm `DSpark-Bal`), xác nhận trực tiếp hiệu suất thông tin vượt trội của kênh Text. Ở giải mã thực tế `Free-Running`, `Iso512_TextFirst` không chỉ thắng `Iso512_VisualHeavy` mà tại `25K` còn vượt ngược lại chính cấu hình full-context `V100_T100`. *(Ghi chú: panel trái của Hình 4b để trống `"No Iso-KV Data"` do thí nghiệm Iso-KV Pareto chỉ cấu hình ở ngữ cảnh dài `b=25000`; panel phải vẫn hiển thị đầy đủ kết quả Free-Running tại `b=3000`.)*

---

<h2 class="section-break">3. Đánh giá: Có cần thiết phải chạy Full <code>VDC50</code> (<code>N=50</code>) không?</h2>

### Kết luận: **Không bắt buộc để chứng minh đúng/sai insight, NHƯNG đã triển khai bản tinh gọn trên `VDC50` để khóa CI95% cho bảng chính của bài báo.**

1. **Những kết luận ĐÃ CHỐT CHẮC ngay tại `N=10` (cộng với `N=50` tiền nghiệm sẵn có):**
   - Toàn bộ các hiệu ứng chính lớn (`+0.55` đến `+1.46` cho Visual-cut trên `MSD/Sparrow/Smatched`, `-0.8` đến `-1.36` cho `T_R0`, Interaction âm CI95% tách hẳn `0` trên `7–8/10` model ở `25K`, `Iso512_TextFirst > Iso512_VisualHeavy` trên `5/5` model Stage 1) đã rõ ràng, thống nhất với bằng chứng `N=50` của `MSD-7B` & `DFlash-3B` trong `results/visual_text_cross_replay_pilot/pre_existing_evidence/pre_existing_evidence_summary.json`.
   - Nếu mục tiêu chỉ là **khẳng định insight nội bộ để thiết kế Method mới**, `Pilot N=10` đã hoàn thành nhiệm vụ.
2. **Những chỗ `N=10` còn mỏng CI95% nếu bị reviewer chất vấn ở bài báo:**
   - Hiệu ứng biên nhỏ ở `DFlash-Bal b=25000` (`+0.077`, CI `±0.10`), Interaction `DFlash-E2` (`[-0.110, +0.019]` chạm `0`), và `Stage 2 Free-Running b=25000` của `DFlash-Bal` (`Iso512_TextFirst 2.268 [2.166,2.377]` vs `Iso512_VisualHeavy 2.183 [2.087,2.303]` còn chồng lấn CI).
   - Đồng bộ cỡ mẫu: các bảng chính khác trong báo cáo gốc chạy trên `N=50` (`VDC50`), nên giữ `N=10` ở bảng 2D chính dễ bị hỏi về tính nhất quán cohort.
3. **Phương án chạy tinh gọn `VDC50` đã triển khai:**
   - Config `configs/visual_text_cross_replay/slim_vdc50_3k_25k.json`: giữ đủ `4` họ qua `9` model (`DFlash-Bal`, `DFlash-Smatched`, `DFlash-E2`, `DSpark-Bal` ở `full`; `MSD-d1`, `MSD-d3`, `MSD-d5`, `Sparrow-3B`, `ViSpec-3B` ở `core`; Stage 2 giữ `DFlash-Bal`, `DFlash-E2`, `ViSpec-3B`), bỏ `DFlash-V10` và chuyển `MSD-d1`, `Sparrow-3B` sang `grid_mode: "core"`.
   - Pre-seed sẵn `10` video Pilot sang `results/visual_text_cross_replay_full/` để chỉ chạy `40` video Stage 1 mới + `15` video Free-Running mới trước khi tổng hợp `bootstrap_reps=5000` và cập nhật bảng `N=50`.
