# Báo cáo Tổng hợp: DFlash-MSD (`middle_high_2`) & DFlash-Sparrow (`Sparrow v2`) trên VDC100

> **Nguồn tổng hợp:** [DFlash_MSD_candidate.pdf](DFlash_MSD_candidate.pdf) · [DFlash_Sparrow_candidate.pdf](DFlash_Sparrow_candidate.pdf)  
> **Supervisor:** `Dr. Dinh Anh Dung` · **Bản chất:** Tổng hợp từ snapshot thực nghiệm hiện có (không chạy inference mới)  
> **Quy ước trong biểu đồ:** **MSD (`middle_high_2`)** = nét liền / cột đặc · **Sparrow (`Sparrow v2`)** = nét đứt / cột gạch chéo · Dấu `~` = giá trị đọc xấp xỉ từ biểu đồ gốc

---

## 1. Tóm tắt điều hành (Executive Summary)

1. **Chỉ ngữ cảnh ngắn (`3K`) cho tăng tốc thực tế:** Trên `EXP1`, cả MSD và Sparrow chỉ chạy nhanh hơn `TARGET_AR` ở `3K` (`~1.19x–1.43x` và `~1.19x–1.39x`). Ở `13K` (`~0.89x–0.94x`) và `25K` (`~0.74x–0.90x`), thời gian kiểm chứng (`verify_s`) và tạo nháp (`draft_s`) lớn hơn phần tiết kiệm được, làm tốc độ chung chậm hơn baseline.
2. **Lọc bớt visual tokens giúp tăng số token chấp nhận ở ngữ cảnh dài (`13K`, `25K`):** Trên `EXP2`, cả `RETAIN25`, `RETAIN10` và `CUT` đều cho acceptance cao hơn `FULL` ở `13K`/`25K`. Tuy nhiên, `RETAIN10/25` tốn thêm `~0.025s/step` chi phí chọn lọc (`selection_s`), trong khi `CUT` gần như miễn phí (`~0.0006s/step`).
3. **Sparrow hưởng lợi rõ hơn MSD khi cắt toàn bộ visual tokens (`CUT`):** Ở cả `3K`, `13K` và `25K`, mức cải thiện tăng thêm của Sparrow so với MSD khi dùng `CUT` đều dương và có ý nghĩa thống kê (`+0.107` đến `+0.180`).
4. **Acceptance phụ thuộc mạnh vào vị trí trong câu trả lời và vị trí slot dự đoán:**
   - **Càng về cuối câu trả lời (`anchor` lớn), acceptance càng cao:** Tăng từ `~1.0–1.45` ở đầu câu lên `~2.9–3.3` ở cuối (`anchor 240–256`). Nếu không ghép cặp cùng vị trí `anchor`, số liệu thô sẽ bị đánh lừa (ví dụ `RECENT128` ở `EXP3` có trung bình thô cao nhất chỉ vì nó chỉ xuất hiện từ `anchor >= 160`).
   - **Chỉ các slot dự đoán đầu (`1..8`) đóng góp thực chất:** Xác suất từng slot (`marginal`) có dạng chữ U (đáy `~0.12–0.16` ở slot `7–8`, bật lại `~0.34–0.37` ở slot `15`), nhưng xác suất cả tiền tố đúng liên tiếp (`survival`) rơi về `~0` ngay từ slot `8–10`.
5. **Hạn chế dữ liệu cần lưu ý:** Chuỗi output `EXP1` của MSD và Sparrow bị lưu giống hệt nhau trên toàn bộ `1.200` cấu hình; MSD còn `42` file lỗi manifest mismatch ở `EXP2`. Vì vậy chưa thể kết luận dứt điểm về độ tương đương (`parity`) giữa 2 checkpoint từ snapshot này.

---

## 2. Giải thích nhanh thuật ngữ & Thiết lập thí nghiệm

### Bảng thuật ngữ cốt lõi (để đọc biểu đồ nhanh)

| Thuật ngữ | Ý nghĩa đơn giản |
| :--- | :--- |
| **Acceptance length** | Số token dự đoán đúng liên tiếp trung bình trong mỗi vòng draft (tối đa `15`; chưa tính token bonus). |
| **Budget (`3K`, `13K`, `25K`)** | Độ dài ngữ cảnh visual tokens danh nghĩa của video đầu vào (thực tế: `3K ~+0.5%`, `13K ~+9%` / `~14.2K`, `25K ~-3%` / `~24.2K`). |
| **Cap (`32 / 64 / 128 / 256`)** | Giới hạn độ dài tối đa của câu trả lời trong `EXP1` (sinh tự do, có thể dừng sớm nếu gặp `EOS`). |
| **Anchor** | Vị trí hiện tại trong câu trả lời nơi mô hình bắt đầu đề xuất `15` token tiếp theo (`EXP2`: stride `4`; `EXP3`: stride `32`). |
| **Proposal slot (`1..15`)** | Thứ tự từng token trong 1 block `15` token được draft đề xuất cùng lúc. |
| **`Marginal` (`Pk`)** | Tỷ lệ khớp đúng riêng lẻ tại vị trí slot `k` (không yêu cầu các slot trước `k` phải đúng). |
| **`Survival` (`1..k`)** | Tỷ lệ toàn bộ tiền tố từ slot `1` đến `k` **đều đúng liên tiếp** — đây là yếu tố trực tiếp tạo ra acceptance length. |
| **`Conditional`** | Xác suất slot `k` đúng **với điều kiện** các slot `1..k-1` đã đúng (`survival(k) / survival(k-1)`). |
| **Eligibility bias** | Thiên lệch mẫu khi một phương pháp chỉ chạy được ở một số vị trí nhất định (vd. `RECENT128` cần ít nhất 128 token lịch sử nên chỉ chạy được từ `anchor >= 160`). |

### So sánh 2 Checkpoint & 3 Giao thức thí nghiệm

| Thành phần | DFlash-MSD (`middle_high_2`) | DFlash-Sparrow (`Sparrow v2`) |
| :--- | :--- | :--- |
| **Target Model** | `Qwen2.5-VL-3B-Instruct` (`BF16/SDPA`, rev `66285546d2b821cf421d4f5eb2576359d3770cd3`) | Giống MSD |
| **Dataset** | `VDC100` (100 video × 3 budgets `3K`/`13K`/`25K` = 300 trajectories, seed `42`) | Giống MSD |
| **Draft Checkpoint** | `middle_high_2` (phase 2, step `6375`) | `Sparrow version2` (phase 2, step `6372`) |
| **Kiến trúc Draft** | `3` layers, block `16`, `15` proposals, `FlexAttention` | `3` layers, block `16`, `15` proposals, `FlexAttention` |
| **Hidden Layers / Projector** | Target `[17,28,30,32,34]` | Text `[26,28,30,32,34]`, Visual `[13,15,17,19,21]`, `fixed_mean` |
| **Phương pháp thống kê** | Bootstrap `10.000` lần theo video (seed `20261211`), 95% CI pointwise | Giống MSD |

```mermaid
flowchart LR
    D["VDC100 (100 videos x 3 budgets)"] --> E1["EXP1: Free Generation\n1.200 paired configs\nCap: 32 / 64 / 128 / 256"]
    D --> E2["EXP2: Visual Selection Replay\n49.848 records, stride 4\nFULL / RETAIN25 / RETAIN10 / CUT"]
    D --> E3["EXP3: Text History Replay\n11.409 records, stride 32\nFULL_TEXT / RECENT8..128 / UNIFORM32 / RANDOM32"]
```

> **Lưu ý giao thức:** `EXP2` và `EXP3` chỉ xét các anchor còn ít nhất `15` token chuẩn phía sau để đối chiếu. Việc chọn lọc token chỉ tác động lên attention của mô hình draft (*logical gathering*), **không** nén physical KV cache của target.

---

## 3. Kết quả chi tiết theo từng thí nghiệm

### 3.1. EXP1 — Hiệu năng thực tế khi sinh tự do (Free Generation)

> **Kết luận chính:** Acceptance length ở `13K`/`25K` vẫn đạt `~1.0–1.5`, nhưng không đủ bù chi phí `verify_s` và `prefill_s` tăng mạnh theo độ dài ngữ cảnh, nên chỉ `3K` tăng tốc thực sự.

![EXP1 Acceptance & Speedup](figures/fig1_exp1_speedup_acceptance.png)

| Budget | MSD Acceptance | Sparrow Acceptance | MSD Speedup vs AR | Sparrow Speedup vs AR |
| :--- | :---: | :---: | :---: | :---: |
| **3K** | `~1.42–1.65` | `~1.47–1.59` | **`~1.19x–1.43x`** (`~40–79` TPS) | **`~1.19x–1.39x`** (`~40–77` TPS) |
| **13K** | `~1.09–1.53` | `~1.30–1.53` | `~0.89x–0.92x` | `~0.89x–0.94x` |
| **25K** | `~0.97–1.30` | `~1.17–1.28` | `~0.74x–0.88x` | `~0.74x–0.90x` |

![EXP1 Latency & Memory (MSD vs Sparrow)](figures/fig2_exp1_latency_memory.png)

- **Độ trễ & Bộ nhớ (MSD và Sparrow gần như tương đương):**
  - `prefill_s` tăng ~10x từ `3K` (`~0.43s`) → `13K` (`~2.45s` MSD / `~2.42s` Sparrow) → `25K` (`~4.33s` MSD / `~4.29s` Sparrow).
  - `draft_s`: `~0.05–0.51s` (MSD) và `~0.05–0.53s` (Sparrow); `verify_s`: `~0.3–4.9s` (MSD) và `~0.3–5.0s` (Sparrow).
  - Peak GPU memory: `~8.7–8.8 GiB` (`3K`) → `~11.0 GiB` (`13K`) → `~13.0–13.1 GiB` (`25K`).
- **Độ dài sinh thực tế & Exact parity:** Độ dài sinh bám sát cap tới `128` (`~32` ở cap 32, `~64` ở cap 64, `~121–124` ở cap 128) và đạt trung bình `~175–185` ở cap `256` do gặp `EOS`. Exact parity giảm dần theo độ dài từ `~0.68–0.72` (cap 32) xuống `~0.14–0.20` (cap 256) trên cả 2 checkpoint.

#### Phân rã theo vị trí Proposal Slot (`1..15`, cap 256)

![EXP1 Proposal Slot Curves](figures/fig6_proposal_slot_curves.png)

Tính trên các vòng đầy đủ không terminal tại cap `256` (MSD: `3K` `6.992` vòng, `13K` `7.046` vòng, `25K` `7.731` vòng; Sparrow: `3K` `7.204` vòng, `13K` `7.068` vòng, `25K` `7.869` vòng):

- **`Marginal` (`Pk`) có dạng chữ U ở cả 2 checkpoint:** Cao ở slot `1` (`~0.64–0.70`), chạm đáy ở slot `7–8` (`~0.12–0.16`), rồi tăng ngược lại ở slot `15` (`~0.34–0.37`). Ngữ cảnh ngắn giữ lợi thế `3K > 13K > 25K` ở các slot `1–7` rồi hội tụ ở `8–15`.
- **`Survival` (`1..k`) suy giảm hàm mũ về `~0`:** Slot `1` `~0.64–0.70` → slot `2` `~0.34–0.43` → slot `3` `~0.16–0.24` → slot `4` `~0.07–0.13` → slot `6` `~0.015–0.035` → gần như bằng `0` từ slot `8–10` trở đi (`3K > 13K > 25K` nhất quán). Điều này cho thấy các slot từ `9..15` dù có `marginal` tăng lại nhưng hầu như không góp thêm token vào prefix được chấp nhận.
- **`Conditional`:** Từ `~0.64–0.70` ở slot `1`, giảm xuống `~0.48–0.58` (`3K`/`13K`) và `~0.35–0.44` (`25K`) ở slot `4–6`; từ slot `>= 8` dao động mạnh (`0` hoặc `1.0`) do số mẫu còn sống quá ít.

---

### 3.2. EXP2 — Ảnh hưởng của việc cắt/lọc Visual Tokens (Paired vs `FULL`)

> **Kết luận chính:** Lọc bớt visual tokens giúp tăng acceptance ở ngữ cảnh dài (`13K`, `25K`) trên cả 2 checkpoint, nhưng chỉ `CUT` có chi phí chọn lọc đủ nhỏ (`~0.0006s/step`) để khả thi về mặt tốc độ.

![EXP2 Visual Selection & Overhead](figures/fig3_exp2_visual_selection.png)

#### 1. Tác động tổng thể theo Budget (`95% CI` ghép cặp so với `FULL`)

| Budget | MSD (`Δ vs FULL`, 95% CI) | Sparrow (`Δ vs FULL`, 95% CI) | Chi phí `selection_s / step` (MSD ≈ Sparrow) |
| :--- | :--- | :--- | :--- |
| **3K** | `CUT` `~-0.15`, `RETAIN10` `~-0.05`, `RETAIN25` `~0.00` | `~+0.025` đến `+0.028` | `FULL`: `0s` |
| **13K** | `RETAIN10/25` `~+0.14–0.16`, `CUT` `~+0.06` | `~+0.15` đến `+0.17` | `CUT`: `~0.0006s/step` |
| **25K** | `RETAIN10/25` `~+0.22–0.23`, `CUT` `~+0.13` | `CUT` `~+0.265`, `RETAIN10` `~+0.25`, `RETAIN25` `~+0.21` | `RETAIN10/25`: `~0.025s/step` |

#### 2. Diễn biến theo vị trí trong câu trả lời (`anchor 4..252`) và Proposal Slot (`1..15`)

![Acceptance theo vị trí Output Anchor](figures/fig5_position_anchor_trends.png)

- **Theo vị trí `anchor` (gộp budget, stride `4`):**
  - **Acceptance tăng mạnh về cuối câu:** Bắt đầu ở `~1.0–1.45` (`anchor < 20`), đi ngang `~1.5–1.9` (`30–140`), leo dốc `~2.0–2.5` (`150–230`), và đạt đỉnh `~2.9–3.3` (`240–252`). Ở Sparrow, `FULL` thấp hơn nhóm cắt/lọc trên hầu như toàn bộ câu trả lời (`anchor 4..252`); ở MSD, `FULL` chỉ hụt rõ ở nửa đầu (`anchor < 150`).
  - **Độ trễ theo anchor:** `FULL` có `draft_s` thấp nhất (`~0.0132–0.0135s` tới `anchor 200`, giảm xuống `~0.0121s` ở `anchor 252`); `CUT` (`~0.0141–0.0143s`) và `RETAIN10/25` (`~0.0142–0.0145s`) cao hơn `~0.001s` rồi cùng giảm sau `anchor > 220`. `selection_s` của `RETAIN10/25` giữ `~0.025–0.026s` và giảm nhẹ về `~0.020s` ở `anchor 252`.
- **Theo proposal slot (`1..15`):**
  - Ở `3K`: `CUT` của MSD hơi thấp hơn `FULL` ở slot `1–4` (`~0.70` vs `~0.74` ở slot `1`), còn Sparrow cả 4 nhánh gần như trùng nhau (`~0.73` ở slot `1`).
  - Ở `13K` và `25K`: `RETAIN25/RETAIN10/CUT` vượt `FULL` xuyên suốt các slot đầu-giữa (ví dụ ở `25K` slot `1`: `~0.72` vs `~0.68` của `FULL`; `survival` slot `4`: `~0.12–0.13` vs `~0.08–0.09`). `marginal` giảm từ `~0.68–0.74` (slot `1`) xuống `~0.07–0.10` (slot `14–15`), còn `conditional` ở `25K` giữ `~0.45–0.56` cho nhóm lọc visual so với `~0.36–0.50` của `FULL` ở slot `3–6`.

---

### 3.3. EXP3 — Ảnh hưởng của cắt lịch sử văn bản & Độ khó Target Token

> **Kết luận chính:** Giữ nguyên lịch sử văn bản (`FULL_TEXT`) luôn tốt nhất khi ghép cặp công bằng theo cùng `anchor`. Ngoài ra, độ dễ/khó của token đích (entropy, top1–top2 margin) tương quan rất mạnh với acceptance.

![EXP3 Paired & Target Difficulty](figures/fig7_exp3_paired_and_difficulty.png)

- **1. Diễn biến theo vị trí `anchor` (`32, 64, ..., 256`, gộp budget):**
  - `FULL_TEXT` tăng đều từ đầu đến cuối: `~1.42` (`32`) → `~1.69` (`64`) → `~1.57` (`96`) → `~1.63–1.80` (`128`) → `~1.72–1.97` (`160`) → `~1.81–2.06` (`192`) → `~2.18–2.43` (`224`) → `~3.25` (`256`).
  - Các cửa sổ lịch sử ngắn (`RECENT8`, `UNIFORM32`, `RECENT16`) chững quanh `~1.25–1.55` tới `anchor 224` và chỉ lên `~1.66–2.07` ở `anchor 256`. `RECENT128` chỉ chạy từ `anchor 160` và bám sát `FULL_TEXT` (`~1.68–1.91` → `~3.10–3.19` ở `256`).
  - `draft_s` giữ `~0.0135–0.0138s` (`32–192`) rồi giảm về `~0.0122–0.0124s` ở `256`; `selection_s` giữ `~0.0032–0.0034s` rồi giảm về `~0.0027–0.0029s` ở `256`.
- **2. Cảnh báo thiên lệch mẫu (Eligibility Bias) & Kết quả ghép cặp (`95% CI vs FULL_TEXT`):**
  - Nếu nhìn trung bình thô không ghép cặp, `RECENT128` trông như cao hơn cả `FULL_TEXT` (`~2.33–2.53` ở MSD, `~2.10–2.24` ở Sparrow tại `3K/13K`) **chỉ vì `RECENT128` chỉ hợp lệ từ `anchor >= 160`**, nơi acceptance vốn cao sẵn.
  - Khi **ghép cặp đúng cùng anchor**, hầu hết phương án cắt lịch sử đều làm **giảm** acceptance (`Δ < 0`): `UNIFORM32` & `RECENT8` tệ nhất (`~-0.30` đến `-0.42` ở `3K/13K`, `~-0.18` đến `-0.24` ở `25K`); `RECENT128` ít hụt nhất (`~-0.16` MSD / `~-0.06` Sparrow ở `3K`; `~-0.07` MSD / `~-0.18` Sparrow ở `13K`; `~-0.08` đến `-0.11` ở `25K`, CI chạm `0` ở `25K`, `3K` Sparrow và `13K` MSD). Theo proposal slot, `RECENT8`/`UNIFORM32` cũng suy giảm `survival` nhanh nhất.
- **3. Độ khó Target Token:** Acceptance giảm mạnh khi độ bất định (entropy) tăng (MSD `~3.1 → ~0.57`; Sparrow `~2.75 → ~0.62`) và tăng mạnh khi khoảng cách xác suất `top1–top2 margin` lớn (MSD `~0.57 → ~3.03`; Sparrow `~0.63 → ~2.66`).

---

## 4. So sánh tương tác giữa Sparrow và MSD (Mục 10 — Báo cáo Sparrow)

Phép đo tương tác: `(Sparrow treatment − Sparrow FULL) − (MSD treatment − MSD FULL)`.  
**Cách hiểu:** Giá trị **dương** nghĩa là phương pháp cắt/lọc đó giúp **Sparrow cải thiện nhiều hơn** so với MSD (so với baseline `FULL` của từng mô hình).

![Section 10 Interaction 95% CI](figures/fig4_sec10_interaction_ci.png)

| Thí nghiệm | Budget | Treatment | Tương tác `[95% CI]` | Quy mô mẫu |
| :--- | :---: | :--- | :---: | :--- |
| **EXP2** | `3K` | `RETAIN25` | `+0.025 [-0.010; +0.059]` | 4354 anchors, 100 videos |
| **EXP2** | `3K` | `RETAIN10` | **`+0.075 [+0.032; +0.116]`** | 4354 anchors, 100 videos |
| **EXP2** | `3K` | `CUT` | **`+0.180 [+0.131; +0.230]`** | 4354 anchors, 100 videos |
| **EXP2** | `13K` | `RETAIN25` | `+0.013 [-0.031; +0.060]` | 4054 anchors, 100 videos |
| **EXP2** | `13K` | `RETAIN10` | `+0.004 [-0.049; +0.058]` | 4054 anchors, 100 videos |
| **EXP2** | `13K` | `CUT` | **`+0.107 [+0.054; +0.157]`** | 4054 anchors, 100 videos |
| **EXP2** | `25K` | `RETAIN25` | `-0.013 [-0.058; +0.031]` | 4054 anchors, 100 videos |
| **EXP2** | `25K` | `RETAIN10` | `+0.016 [-0.034; +0.066]` | 4054 anchors, 100 videos |
| **EXP2** | `25K` | `CUT` | **`+0.135 [+0.080; +0.191]`** | 4054 anchors, 100 videos |
| **EXP3** *(nổi bật)* | `3K` | `RECENT64` | **`+0.113 [+0.021; +0.209]`** | 314 anchors, 86 videos |
| **EXP3** *(nổi bật)* | `25K` | `RECENT16` | **`-0.119 [-0.219; -0.023]`** | 469 anchors, 100 videos |

> **Lưu ý:** Đây là so sánh giữa 2 hệ thống đã được huấn luyện độc lập (khác checkpoint và lịch sử huấn luyện), không phải ablation thuần kiến trúc; các khoảng tin cậy chưa hiệu chỉnh đa kiểm định và chưa bao gồm `RANDOM32`.

---

## 5. Tổng hợp Trạng thái các Giả thuyết (H1–H10)

| Nhóm | Giả thuyết | Kết luận hiện tại | Lý do / Thiếu hụt chính |
| :--- | :---: | :--- | :--- |
| **Visual Context** | `H1` | Bằng chứng một phần | Các budget khác nhau đồng thời cả input thị giác lẫn độ khó target |
| **Interference** | `H2` | Chưa xác lập | Thiếu attention telemetry và can thiệp có kiểm soát |
| **Pruning** | `H3` | Chưa xác lập (`partial > CUT`) | Biểu đồ ghép cặp `EXP2` mới chỉ so trực tiếp với `FULL` |
| **History** | `H4`, `H5` | Cần kiểm tra thêm / Chưa đủ | `EXP3` khác `EXP1` cap; `RANDOM32` thiếu plot ghép cặp theo seed |
| **Speed & Cost** | `H6`, `H7` | Xác nhận nguyên tắc | Acceptance ≠ tốc độ thực; `verify_s` lớn, phải đo e2e theo cap/budget |
| **Cross-Model** | `H8`, `H9` | Không thể kết luận | Lỗi lưu trùng output `EXP1` và chưa rõ provenance |
| **Difficulty** | `H10` | Tương quan mô tả | Entropy/margin có tương quan nhưng không chứng minh nhân quả budget |

---

## 6. Rủi ro dữ liệu & Khuyến nghị tiếp theo

> [!WARNING]
> **3 vấn đề chưa giải quyết trong snapshot:**
> 1. **Trùng output `EXP1`:** Chuỗi sinh của MSD và Sparrow giống hệt nhau trên toàn bộ `1.200` configs dù first proposals khác nhau — không dùng được để đối chiếu parity.
> 2. **Lỗi `EXP2` MSD:** Có `42` file lỗi manifest mismatch; các anchor thay thế đã đủ nhưng chưa xác minh retry provenance.
> 3. **Thiếu xác minh môi trường:** Chưa kiểm tra checksum weights MSD, driver version từng job, mapping `Original50/New50`, và native attention telemetry trên GPU (`USE_PYTORCH_KERNEL_CACHE=0` đã dùng cho check CUDA integer prod).

**Khuyến nghị hành động:**

- Chạy lại hoặc kiểm tra log lưu trữ `EXP1` để tách bạch output thực tế của MSD (`middle_high_2`) vs Sparrow (`Sparrow v2`).
- Xác minh checksum weights MSD, mapping `Original50/New50`, và retry provenance cho `42` file `EXP2`.
- Nếu mục tiêu là tăng tốc thực tế ở `13K`/`25K`, ưu tiên giảm `verify_s` và thử nghiệm phương án cắt/lọc nhẹ như `CUT` (`~0.0006s/step`) thay vì selection tốn `~0.025s/step`.
