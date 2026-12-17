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
| **Budget (`3K`, `13K`, `25K`)** | Độ dài ngữ cảnh visual tokens danh nghĩa của video đầu vào (thực tế: `3K ~+0.5%`, `13K ~+9.4%` / `~14.25K`, `25K ~-3.1%` / `~24.2K`; có ~5–6 video outlier mỗi nhóm, vd. `13K` có mẫu xuống `-6.5%`). |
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

#### Phân tách `EXP1` theo từng `cap (32 / 64 / 128 / 256)` × `budget` (Hình 4–14 gốc)

| Budget | Cap | MSD Acc / Eff | Sparrow Acc / Eff | TARGET_AR TPS | MSD / Sparrow TPS | MSD / Sparrow Speedup | `draft_s` (MSD / Sparrow) | `verify_s` (MSD / Sparrow) | Exact Parity | Len |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **3K** | `32` | `~1.42 / 2.42` | `~1.47 / 2.47` | `~34.5` | `~40.3 / 40.5` | `~1.19x / 1.19x` | `~0.052s / 0.053s` | `~0.31s / 0.31s` | `~0.71` | `~32` |
| **3K** | `64` | `~1.58 / 2.58` | `~1.54 / 2.54` | `~45.0` | `~57.8 / 57.2` | `~1.29x / 1.27x` | `~0.092s / 0.097s` | `~0.59s / 0.60s` | `~0.53` | `~64` |
| **3K** | `128` | `~1.58 / 2.58` | `~1.53 / 2.53` | `~52.2` | `~71.6 / 70.5` | `~1.36x / 1.34x` | `~0.174s / 0.187s` | `~1.11s / 1.12s` | `~0.35` | `~121–124` |
| **3K** | `256` | `~1.65 / 2.65` | `~1.59 / 2.59` | `~55.0` | `~79.3 / 77.3` | `~1.43x / 1.39x` | `~0.254s / 0.275s` | `~1.63s / 1.66s` | `~0.20` | `~185` |
| **13K** | `32` | `~1.09 / 2.09` | `~1.30 / 2.30` | `~11.0` | `~10.1 / 10.3` | `~0.92x / 0.94x` | `~0.081s / 0.076s` | `~0.64s / 0.61s` | `~0.68` | `~32` |
| **13K** | `64` | `~1.25 / 2.25` | `~1.35 / 2.35` | `~18.7` | `~16.7 / 16.8` | `~0.90x / 0.91x` | `~0.155s / 0.144s` | `~1.21s / 1.18s` | `~0.42` | `~64` |
| **13K** | `128` | `~1.42 / 2.42` | `~1.44 / 2.44` | `~27.9` | `~24.8 / 24.8` | `~0.89x / 0.89x` | `~0.253s / 0.263s` | `~2.18s / 2.16s` | `~0.23` | `~121–124` |
| **13K** | `256` | `~1.53 / 2.53` | `~1.53 / 2.53` | `~32.8` | `~29.6 / 29.7` | `~0.89x / 0.89x` | `~0.366s / 0.371s` | `~3.07s / 3.07s` | `~0.18` | `~175` |
| **25K** | `32` | `~0.97 / 1.97` | `~1.17 / 2.17` | `~6.8` | `~6.0 / 6.1` | `~0.88x / 0.90x` | `~0.107s / 0.101s` | `~1.03s / 0.96s` | `~0.72` | `~32` |
| **25K** | `64` | `~1.14 / 2.14` | `~1.22 / 2.22` | `~12.1` | `~10.0 / 10.1` | `~0.83x / 0.84x` | `~0.195s / 0.194s` | `~1.90s / 1.83s` | `~0.46` | `~64` |
| **25K** | `128` | `~1.24 / 2.24` | `~1.26 / 2.26` | `~19.7` | `~15.1 / 15.2` | `~0.77x / 0.77x` | `~0.347s / 0.358s` | `~3.47s / 3.45s` | `~0.21` | `~121–124` |
| **25K** | `256` | `~1.30 / 2.30` | `~1.28 / 2.28` | `~24.2` | `~18.0 / 18.0` | `~0.74x / 0.74x` | `~0.509s / 0.529s` | `~4.88s / 4.97s` | `~0.14` | `~176` |

- **Quy luật theo `cap` (độ dài output) bị ẩn nếu gộp khoảng:**
  - **Acceptance tăng đơn điệu theo `cap`** trên cả 2 model và cả 3 budget (do về cuối câu dễ đoán hơn). Tại `cap 32` ở `13K`/`25K`, Sparrow đạt acceptance cao hơn MSD (`~1.30/1.17` vs `~1.09/0.97`), rồi hội tụ tại `cap 256` (`~1.53` ở `13K`, `~1.28–1.30` ở `25K`).
  - **Speedup đi ngược chiều giữa `3K` và `25K` khi `cap` tăng:** Ở `3K`, output càng dài speedup càng tăng (`~1.19x → ~1.43x`/`~1.39x`) nhờ khấu hao `prefill_s`. Ngược lại ở `25K`, output càng dài speedup càng tụt (`~0.88–0.90x → ~0.74x`) vì chi phí tích lũy `verify_s` lớn gấp `~6.4x` (`3K`) đến `~9.6x` (`25K`) so với `draft_s`.
  - *(Lưu ý: `EXP1` không có đường diễn biến acceptance theo vị trí `anchor` bên trong câu trả lời; phân tích theo `anchor` chỉ có ở `EXP2`/`EXP3` replay).*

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

| Budget | MSD (`Δ vs FULL`, 95% CI ghép cặp — Hình 31) | Sparrow (`Δ vs FULL`, 95% CI ghép cặp — Hình 31) | Chi phí `selection_s / step` (MSD ≈ Sparrow) |
| :--- | :--- | :--- | :--- |
| **3K** | `RETAIN25`: `~0.00 [-0.03; +0.03]`<br>`RETAIN10`: `~-0.05 [-0.09; -0.01]`<br>`CUT`: `~-0.16 [-0.20; -0.11]` | `RETAIN25`: `~+0.025 [+0.006; +0.045]`<br>`RETAIN10`: `~+0.028 [+0.004; +0.053]`<br>`CUT`: `~+0.027 [+0.001; +0.052]` | `FULL`: `0s` |
| **13K** | `RETAIN25`: `~+0.14 [+0.10; +0.17]`<br>`RETAIN10`: `~+0.16 [+0.11; +0.21]`<br>`CUT`: `~+0.06 [+0.01; +0.11]` | `RETAIN25`: `~+0.15 [+0.11; +0.19]`<br>`RETAIN10`: `~+0.16 [+0.12; +0.20]`<br>`CUT`: `~+0.17 [+0.12; +0.22]` | `CUT`: `~0.0006s/step` |
| **25K** | `RETAIN25`: `~+0.23 [+0.19; +0.26]`<br>`RETAIN10`: `~+0.23 [+0.19; +0.27]`<br>`CUT`: `~+0.13 [+0.08; +0.18]` | `RETAIN25`: `~+0.21 [+0.17; +0.25]`<br>`RETAIN10`: `~+0.25 [+0.21; +0.29]`<br>`CUT`: `~+0.265 [+0.23; +0.30]` | `RETAIN10/25`: `~0.025s/step` |

- **Khác biệt phản ứng `partial` (`RETAIN10/25`) vs `CUT` giữa 2 mô hình (Hình 18 & 31):**
  - Trên **MSD**, giữ lại một phần (`RETAIN10/25`) vượt rõ `CUT` ở cả `13K` (`~+0.14–0.16` vs `~+0.06`) và `25K` (`~+0.23` vs `~+0.13`), đồng thời tránh được sụt giảm ở `3K` (`CUT ~-0.16`). Đường mô tả trung bình `E2 treatment` (Hình 18) của MSD cũng cho thấy `RETAIN10/25` (`~1.98–2.00` ở `13K`, `~1.69` ở `25K`) cao hơn `CUT` (`~1.92` và `~1.59`).
  - Trên **Sparrow**, `CUT` không bị phạt ở `3K` (`~+0.027`) và ngang hoặc nhỉnh hơn `RETAIN10/25` ở `13K`/`25K` (`~+0.17` và `~+0.265`; Hình 18: `~1.92` và `~1.67`). Tuy nhiên, báo cáo gốc chưa có biểu đồ ghép cặp trực tiếp giữa `RETAIN` và `CUT` (`H3`).

#### 2. Diễn biến theo vị trí trong câu trả lời (`anchor 4..252`) và Proposal Slot (`1..15`)

![Acceptance theo vị trí Output Anchor](figures/fig5_position_anchor_trends.png)

- **Theo vị trí `anchor` (gộp budget, stride `4`):**
  - **Acceptance tăng mạnh về cuối câu:** Bắt đầu ở `~1.0–1.45` (`anchor < 20`), đi ngang `~1.5–1.9` (`30–140`), leo dốc `~2.0–2.5` (`150–230`), và đạt đỉnh `~2.9–3.3` (`240–252`). Ở Sparrow, `FULL` thấp hơn nhóm cắt/lọc trên hầu như toàn bộ câu trả lời (`anchor 4..252`); ở MSD, `FULL` chỉ hụt rõ ở nửa đầu (`anchor < 150`).
  - **Độ trễ theo anchor:** `FULL` có `draft_s` thấp nhất (`~0.0132–0.0135s` tới `anchor 200`, giảm xuống `~0.0121s` ở `anchor 252`); `CUT` (`~0.0141–0.0143s`) và `RETAIN10/25` (`~0.0142–0.0145s`) cao hơn `~0.001s` rồi cùng giảm sau `anchor > 220`. `selection_s` của `RETAIN10/25` giữ `~0.025–0.026s` và giảm nhẹ về `~0.020s` ở `anchor 252`.
- **Theo proposal slot (`1..15`, tách theo budget — Hình 22–30):**
  - Khác với `EXP1` (marginal hình chữ U bật lại ở slot 15), trong `EXP2` (chỉ xét các anchor còn >= 15 token tương lai, stride 4), **`marginal` giảm đơn điệu tới slot 14–15** (`~0.68–0.74` xuống `~0.07–0.10`) trên mọi budget.
  - Ở `3K`: `CUT` của MSD hơi thấp hơn `FULL` ở slot `1–5` (`~0.70` vs `~0.74` ở slot `1`), còn Sparrow cả 4 nhánh gần như trùng nhau (`~0.73` ở slot `1`). `Conditional` giữ quanh `~0.58–0.70` tới slot `12` rồi giảm ở slot `14–15`.
  - Ở `13K` và `25K`: `RETAIN25/RETAIN10/CUT` vượt `FULL` xuyên suốt các slot đầu-giữa (ví dụ ở `25K` slot `1`: `~0.72` vs `~0.68` của `FULL`; `survival` slot `4`: `~0.12–0.13` vs `~0.08–0.09`). `Conditional` ở `25K` giữ `~0.45–0.56` cho nhóm lọc visual ở slot `3–6` so với `~0.36–0.50` của `FULL` (`FULL` rơi về `0` từ slot `10`, nhóm lọc giữ sống tới slot `11`).

---

### 3.3. EXP3 — Ảnh hưởng của cắt lịch sử văn bản & Độ khó Target Token

> **Kết luận chính:** Giữ nguyên lịch sử văn bản (`FULL_TEXT`) luôn tốt nhất khi ghép cặp công bằng theo cùng `anchor`. Ngoài ra, độ dễ/khó của token đích (entropy, top1–top2 margin) tương quan rất mạnh với acceptance.

![EXP3 Paired & Target Difficulty](figures/fig7_exp3_paired_and_difficulty.png)

#### 1. Diễn biến theo vị trí `anchor` (`32, 64, ..., 256`, gộp budget — Hình 33–35)

- **Phân bậc rõ rệt theo độ dài cửa sổ lịch sử (từ `anchor 160` tới `256`):** `FULL_TEXT` (`~3.25` ở `256`) > `RECENT128` (`~3.10–3.19`) > `RECENT64` (`~2.61–2.85`) > `RECENT32` (`~2.21–2.27`) > `RECENT16` (`~2.06–2.07`) > `UNIFORM32` / `RECENT8` (`~1.66–1.72`).
- `FULL_TEXT` tăng đều từ đầu đến cuối: `~1.42` (`32`) → `~1.69` (`64`) → `~1.57` (`96`) → `~1.63–1.80` (`128`) → `~1.72–1.97` (`160`) → `~1.81–2.06` (`192`) → `~2.18–2.43` (`224`) → `~3.25` (`256`).
- Các cửa sổ ngắn (`RECENT8`, `UNIFORM32`, `RECENT16`) chững quanh `~1.20–1.55` tới `anchor 224` và chỉ bật lên `~1.66–2.07` ở `anchor 256`. `RECENT128` chỉ chạy từ `anchor 160` và bám sát `FULL_TEXT` (`~1.68–1.91` → `~3.10–3.19` ở `256`).
- `draft_s` giữ `~0.0135–0.0138s` (`32–192`, một số nhánh cắt có gai spike lên `~0.0150–0.0157s`) rồi giảm về `~0.0122–0.0124s` ở `256`; `selection_s` giữ `~0.0032–0.0034s` rồi giảm về `~0.0027–0.0029s` ở `256`.

#### 2. Cảnh báo thiên lệch mẫu (Eligibility Bias) & Đầy đủ 6 nhánh ghép cặp (`95% CI vs FULL_TEXT`, Hình 32 & 45)

- Nếu nhìn trung bình thô không ghép cặp (Hình 32), `RECENT128` trông như cao hơn cả `FULL_TEXT` (`~2.33–2.53` ở MSD, `~2.10–2.24` ở Sparrow tại `3K/13K`) **chỉ vì `RECENT128` chỉ hợp lệ từ `anchor >= 160`**, nơi acceptance vốn cao sẵn.
- Khi **ghép cặp đúng cùng anchor** (Hình 45), mọi phương án cắt lịch sử đều có trung bình điểm âm (`Δ < 0`), mức hụt tỷ lệ nghịch với số token giữ lại:

| Budget | `RECENT128` (MSD / Sparrow) | `RECENT64` (MSD / Sparrow) | `RECENT32` (MSD / Sparrow) | `RECENT16` (MSD / Sparrow) | `RECENT8` (MSD / Sparrow) | `UNIFORM32` (MSD / Sparrow) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **3K** | `~-0.16` / `~-0.06*` | `~-0.25` / `~-0.13` | `~-0.19` / `~-0.19` | `~-0.27` / `~-0.29` | `~-0.31` / `~-0.37` | `~-0.38` / `~-0.40` |
| **13K** | `~-0.07*` / `~-0.18` | `~-0.17` / `~-0.12` | `~-0.16` / `~-0.14` | `~-0.24` / `~-0.30` | `~-0.35` / `~-0.42` | `~-0.33` / `~-0.36` |
| **25K** | `~-0.09*` / `~-0.11*` | `~-0.10` / `~-0.07*` | `~-0.08` / `~-0.13` | `~-0.16` / `~-0.22` | `~-0.18` / `~-0.24` | `~-0.17` / `~-0.30` |

*(Dấu `*`: `95% CI` chạm hoặc vượt nhẹ mốc `0`. Theo proposal slot ở Hình 36–44, `RECENT8` và `UNIFORM32` cũng suy giảm `survival` nhanh nhất ở mọi budget).*

#### 3. Độ khó Target Token

- Acceptance giảm mạnh khi độ bất định (entropy) tăng (MSD `~3.1 → ~0.57`; Sparrow `~2.75 → ~0.62`) và tăng mạnh khi khoảng cách xác suất `top1–top2 margin` lớn (MSD `~0.57 → ~3.03`; Sparrow `~0.63 → ~2.66`).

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

#### Đầy đủ 16 hàng `EXP3` còn lại từ Mục 10 — Báo cáo Sparrow (trang 4)

| Budget | Treatment | Tương tác `[95% CI]` | Quy mô mẫu |
| :---: | :--- | :---: | :--- |
| `3K` | `RECENT128` | `+0.093 [-0.027; +0.248]` | 162 anchors, 53 videos |
| `3K` | `RECENT32` | `+0.000 [-0.104; +0.104]` | 414 anchors, 100 videos |
| `3K` | `RECENT16` | `-0.024 [-0.136; +0.085]` | 514 anchors, 100 videos |
| `3K` | `RECENT8` | `-0.059 [-0.182; +0.054]` | 514 anchors, 100 videos |
| `3K` | `UNIFORM32` | `-0.016 [-0.185; +0.152]` | 414 anchors, 100 videos |
| `13K` | `RECENT128` | `-0.119 [-0.326; +0.057]` | 132 anchors, 44 videos |
| `13K` | `RECENT64` | `+0.048 [-0.082; +0.191]` | 274 anchors, 81 videos |
| `13K` | `RECENT32` | `+0.021 [-0.122; +0.172]` | 372 anchors, 98 videos |
| `13K` | `RECENT16` | `-0.052 [-0.150; +0.044]` | 472 anchors, 100 videos |
| `13K` | `RECENT8` | `-0.078 [-0.211; +0.053]` | 472 anchors, 100 videos |
| `13K` | `UNIFORM32` | `-0.026 [-0.211; +0.159]` | 372 anchors, 98 videos |
| `25K` | `RECENT128` | `-0.094 [-0.319; +0.063]` | 118 anchors, 45 videos |
| `25K` | `RECENT64` | `-0.038 [-0.117; +0.038]` | 269 anchors, 89 videos |
| `25K` | `RECENT32` | `-0.058 [-0.140; +0.028]` | 369 anchors, 100 videos |
| `25K` | `RECENT8` | `-0.055 [-0.168; +0.053]` | 469 anchors, 100 videos |
| `25K` | `UNIFORM32` | `-0.127 [-0.275; +0.016]` | 369 anchors, 100 videos |

- **Xu hướng đối lập giữa `EXP2` và `EXP3`:** Trong `EXP2` (cắt visual), Sparrow hưởng lợi rõ hơn MSD khi dùng `CUT` (`+0.107` đến `+0.180`). Ngược lại trong `EXP3` (cắt text history), đa số giá trị tương tác của Sparrow hơi âm hoặc chạm `0` (như `25K RECENT16` `-0.119`), cho thấy Sparrow nhạy cảm với việc mất lịch sử văn bản ít nhất ngang hoặc hơn MSD.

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

---

## 7. Bản đồ tra cứu nhanh toàn bộ 47 hình gốc (MSD & Sparrow)

| Nhóm thực nghiệm | Hình gốc (trang) | Nội dung chính | Trạng thái trong Summary |
| :--- | :--- | :--- | :--- |
| **A. Hiệu chuẩn dữ liệu** | Hình 1–3 (tr. 5–7) | Phân phối visual tokens thực tế & sai lệch `nominal vs actual` (`D01–D03`) | Đã tóm tắt tại Mục 2 |
| **B. EXP1 theo `cap` × `budget`** | Hình 4–14 (tr. 8–18) | `Acceptance`, `Effective`, `AR/DFlash TPS`, `Speedup`, `draft_s`, `verify_s`, `prefill_s`, `Memory`, `Parity`, `Length` | **Đã bổ sung đầy đủ** tại Mục 3.1 |
| **C. EXP1 Proposal Slot** | Hình 15–17 (tr. 19–21) | `Marginal` (chữ U), `Survival` (`~0` từ slot 8–10), `Conditional` tại `cap 256` | Đã tóm tắt tại Mục 3.1 |
| **D. EXP2 Visual Selection** | Hình 18–31 (tr. 22–35) | `E2 treatment`, diễn biến theo `anchor 4..252`, `slot` tách riêng `3K/13K/25K`, và `E2 ghép cặp 95% CI` | **Đã bổ sung chi tiết** `CI`, `partial vs CUT` & `slot` tại Mục 3.2 |
| **E. EXP3 Text History** | Hình 32–45 (tr. 36–49) | `E3 treatment` (`eligibility bias`), `anchor 32..256`, `slot` tách riêng `3K/13K/25K`, và `E3 ghép cặp 6 nhánh` | **Đã bổ sung đầy đủ** `6` nhánh tại Mục 3.3 |
| **F. Độ khó Target Token** | Hình 46–47 (tr. 50–51) | `Entropy` & `top1–top2 margin` theo decile trên canonical `FULL EXP2` | Đã tóm tắt tại Mục 3.3 |
| **G. Tương tác Cross-Model** | Mục 10 (tr. 4 Sparrow) | `27` phép so tương tác `(Sparrow − MSD)` cho `EXP2` (9 hàng) & `EXP3` (18 hàng) | **Đã bổ sung đủ 27 hàng** tại Mục 4 |
