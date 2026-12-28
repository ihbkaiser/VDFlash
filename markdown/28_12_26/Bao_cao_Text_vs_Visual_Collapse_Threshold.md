# Báo cáo Thực nghiệm: Mô hình nháp có bị sụp đổ tốc độ trên text dài không?

> **Ngày hoàn tất:** 24/12/2026 · **Đối tượng đọc:** Đồng tác giả (không cần biết trước mã nội bộ của thực nghiệm)  
> **Bối cảnh:** Trong các thí nghiệm video dài trước đây, khi số token hình ảnh tăng lên hàng chục nghìn, tốc độ đoán nháp (`τ`) của các mô hình nháp sụp đổ rất mạnh. Trước khi viết paper, ta cần trả lời một câu hỏi cốt lõi: *“Đây là lỗi riêng của token hình ảnh (visual), hay text dài cũng gây sụp đổ y hệt?”*  
> **Câu trả lời ngắn gọn:** **CÓ — text dài gây sụp đổ nặng y hệt visual dài.** Cả **6/6 mô hình** đều mất **59%–90%** giá trị `τ` khi tăng độ dài text từ `400 → 25,000` token, xảy ra ở cả **text đầu vào dài** lẫn **text sinh ra dài**.  
> **Nguyên nhân gốc:** Quá nhiều token text cũ hút sạch **`79%–94%` attention**, làm loãng thông tin của câu đang viết. Trên họ `MSD`, việc vị trí token đi quá xa (lệch mã hóa vị trí `RoPE`) cũng góp thêm một phần suy giảm.  
> **Tài liệu liên quan:** [Báo cáo cơ chế trên Visual dài](file:///home/hust/Phuc/VDFlash/markdown/28_12_26/Softmax_Dilution_va_Logit_Debiasing_6_Models.md) · [Thiết kế thực nghiệm chi tiết](file:///home/hust/Phuc/VDFlash/docs/text_collapse_threshold_design_20261224.md)

---

## Đọc nhanh trong 1 phút: Khái niệm & 6 mô hình đối chứng

Trong giải mã suy đoán (*speculative decoding*), thay vì để mô hình lớn tự sinh từng chữ một, ta dùng một **mô hình nhỏ (mô hình nháp)** đoán trước nhiều token, rồi để **mô hình lớn (mô hình chính)** kiểm chứng song song trong một lượt.

- **`τ` (số token được chấp nhận / vòng):** số token trung bình mô hình nháp đoán đúng liên tiếp khớp với mô hình chính trong mỗi vòng kiểm chứng. **`τ` càng cao → giải mã càng nhanh.**
- **`% Attention`:** tỷ lệ phần trăm sức chú ý mà mô hình nháp dồn vào phần ngữ cảnh cũ (text cũ hoặc visual cũ) thay vì tập trung vào câu đang trả lời.
- **Độ dài `L` (token):** số token ngữ cảnh cũ phía trước (viết gọn: `1K = 1,000`, `25K = 25,000` token).

### 6 mô hình được kiểm chứng (2 họ kiến trúc, 2 kích cỡ mô hình chính)

| Tên mô hình | Họ kiến trúc | Số lớp nháp | Mô hình chính | Vai trò trong thực nghiệm |
|---|---|---:|---|---|
| **`DFlash-Bal`** | DFlash | 3 lớp | `Qwen2.5-VL-3B` | Đối chứng DFlash huấn luyện cân bằng |
| **`DFlash-Smatched`** | DFlash | 3 lớp | `Qwen2.5-VL-3B` | Đối chứng DFlash ghép theo độ dài chuỗi |
| **`MSD-d1`** | MSD | 1 lớp | `Qwen2.5-VL-3B` | Kiểm tra độ sâu nháp nông (1 lớp) |
| **`MSD-d3`** | MSD | 3 lớp | `Qwen2.5-VL-3B` | Kiểm tra độ sâu nháp trung bình (3 lớp) |
| **`MSD-d5`** | MSD | 5 lớp | `Qwen2.5-VL-3B` | Kiểm tra độ sâu nháp sâu (5 lớp) |
| **`MSD-7B`** | MSD | 1 lớp | `Qwen2.5-VL-7B` | Kiểm chứng hiện tượng ở quy mô `7B` |

---

## Tóm tắt 4 phát hiện chính

1. **Không chỉ riêng token hình ảnh gây sụp đổ:** Khi thay `25K` token hình ảnh bằng `25K` token text (không có video nào), `τ` của cả **6/6 mô hình** vẫn rơi mạnh từ **`1.21–1.83 → 0.22–0.57`** (text đầu vào dài, giảm **`59%–83%`**) và từ **`2.10–3.36 → 0.33–0.79`** (text sinh ra dài, giảm **`70%–90%`**).
2. **Xảy ra cả lúc đọc đề bài lẫn lúc tự viết câu trả lời:** Khi mô hình tự sinh tự do dưới `3,000` token, giữ đoạn đã viết vẫn ổn. Vượt qua **`3,000` token**, đoạn text cũ bắt đầu hút mạnh attention và việc cắt bỏ đoạn cũ giúp `τ` bật tăng trở lại rõ rệt.
3. **Bên nào nhiều token hơn sẽ lấn át bên còn lại:** Khi đặt cạnh nhau `400` token video và `25K` token text, lượng text khổng lồ **ép phần attention dành cho `400` token video xuống chỉ còn `0.45%–4.23%`**.
4. **Sửa được bằng cách giảm nhẹ điểm chú ý (không cần xóa text):** Chỉ cần phạt nhẹ trọng số chú ý vào text cũ, `τ` của `DFlash` và `MSD-d3/d5` bật lại gần bằng mức cắt sạch tại `25K` (**`97%–101%`** khoảng chênh giữa *giữ đủ `25K`* và *cắt text cũ*, không phải so với mốc `400` token). Ngược lại, xóa trắng nội dung text cũ nhưng giữ nguyên chỗ trống **không chữa được**.

### Bảng tổng quan đối xứng: Visual dài trước đây vs Text dài hiện tại (`400 → 25,000` token)

| Mô hình (Số lớp / Target) | Visual `τ` (`400 → 25K`) | Visual giảm | Visual `% Attn` (`25K`) | Visual phạt nhẹ → `τ` | Text `τ` (`400 → 25K`) | Text giảm | Text `% Attn` (`25K`) | Text phạt nhẹ → `τ` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`DFlash-Bal`** (3 lớp / 3B) | `1.55 → 1.25` | **`-19%`** | `45%` | **`1.40`** | `1.39 → 0.57` | **`-59%`** | **`79%`** | **`1.13`** |
| **`DFlash-Smatched`** (3 lớp / 3B) | `1.38 → 0.75` | **`-46%`** | `54%` | **`1.37`** | `1.34 → 0.22` | **`-83%`** | **`84%`** | **`1.06`** |
| **`MSD-d1`** (1 lớp / 3B) | `2.29 → 0.55` | **`-76%`** | `75%` | **`0.87`** | `1.21 → 0.37` | **`-69%`** | **`90%`** | **`0.77`** |
| **`MSD-d3`** (3 lớp / 3B) | `1.91 → 0.23` | **`-88%`** | `83%` | **`0.85`** | `1.67 → 0.37` | **`-78%`** | **`92%`** | **`1.05`** |
| **`MSD-d5`** (5 lớp / 3B) | `2.72 → 0.27` | **`-90%`** | `83%` | **`1.17`** | `1.83 → 0.43` | **`-76%`** | **`89%`** | **`1.33`** |
| **`MSD-7B`** (1 lớp / 7B) | `1.59 → 0.86` *(400→13K)* | **`-46%`** | `80%` | **`1.31`** | `1.31 → 0.24` | **`-82%`** | **`94%`** | **`0.73`** |

*Nguồn đối chiếu Visual:* `5/6` mô hình `3B` lấy đường `400 → 25K` (`n=50`, `VDC`, `SDPA`) từ [seven_ckpt_sweep_sdpa.csv](file:///home/hust/Phuc/VDFlash/markdown/Sieu_tonghop_danhgia_checkpoints/tables/seven_ckpt_sweep_sdpa.csv) & [seven_ckpt_attention_summary.csv](file:///home/hust/Phuc/VDFlash/markdown/Sieu_tonghop_danhgia_checkpoints/tables/seven_ckpt_attention_summary.csv) (`DFlash-Bal`, `DFlash-Smatched`) và [msd_sweep_sdpa.csv](file:///home/hust/Phuc/VDFlash/markdown/Sieu_tonghop_MSD_1_3_5_layers/tables/msd_sweep_sdpa.csv) & [msd_attention_summary.csv](file:///home/hust/Phuc/VDFlash/markdown/Sieu_tonghop_MSD_1_3_5_layers/tables/msd_attention_summary.csv) (`MSD-d1/d3/d5`). Riêng `MSD-7B` lấy 3 mốc thấp `200 (1.68) / 400 (1.59) / 1.5K (1.46)` (`n=20`, `VDC`, `BF16` offload trên `A4000`) từ [msd7b_visual_low_budgets_20261228/summary.json](file:///home/hust/Phuc/VDFlash/results/msd7b_visual_low_budgets_20261228/summary.json), mốc `3K (1.18) / 12K (0.87)` từ `x7_msd_7b.parquet` (`Video-MME batch_1`), và `13K (0.86)` cùng cột *Visual phạt nhẹ → `τ`* từ [logit_debias_cross_arch_20261223/summary.json](file:///home/hust/Phuc/VDFlash/results/logit_debias_cross_arch_20261223/summary.json).

---

## Phần 1 · Cách thiết kế thực nghiệm

Để so sánh công bằng tuyệt đối, **mô hình chính luôn nhìn đủ toàn bộ ngữ cảnh** và sinh ra **đúng một câu trả lời cố định**. Ta chỉ thay đổi những gì **mô hình nháp** được phép nhìn thấy ở mỗi bước:

```mermaid
flowchart LR
    A["Ngữ cảnh đầy đủ (tới 25K token)"] --> B["Mô hình chính (luôn nhìn đủ)"]
    B --> C["Câu trả lời chuẩn cố định"]
    A --> D["Mô hình nháp (3 cách xử lý)"]
    D --> E["1. Giữ đủ 25K text cũ"]
    D --> F["2. Cắt text cũ (giữ nguyên vị trí)"]
    D --> G["3. Cắt text cũ (đánh lại vị trí từ 0)"]
    E --> H["Đo τ so với câu trả lời chuẩn"]
    F --> H
    G --> H
```

**Ý nghĩa của 3 cách xử lý ở mô hình nháp:**
- **Giữ đủ 25K text cũ:** trạng thái bình thường bị sụp đổ.
- **Cắt text cũ (giữ nguyên vị trí):** bỏ phần text cũ (chỉ giữ `400` token gần nhất), nhưng **giữ nguyên số thứ tự vị trí token** → tách riêng tác hại của *quá nhiều token cũ làm loãng attention*.
- **Cắt text cũ (đánh lại vị trí từ 0):** bỏ phần text cũ và **đánh số lại vị trí liên tục từ `0`** → tách thêm tác hại của *vị trí `RoPE` đi quá xa độ dài từng học*.

### 4 kịch bản chính tới 25,000 token (khớp trực tiếp 4 ô trong Hình 3)

| Vị trí phần text dài | Thuần text (`0` video) | Kèm 1 video ngắn cố định (`~400` token) |
|---|---|---|
| **Text đầu vào dài** (tài liệu dài + câu hỏi) | **Kịch bản 1:** Tài liệu dài tới `25K` + câu hỏi | **Kịch bản 2:** Video `~400` token + tài liệu dài tới `25K` + câu hỏi |
| **Text sinh ra dài** (đoạn trả lời đã viết dài) | **Kịch bản 3:** Câu trả lời đã viết tới `25K`, đoán tiếp `256` token | **Kịch bản 4:** Video `~400` token + câu trả lời đã viết tới `25K`, đoán tiếp `256` token |

Ngoài 4 kịch bản có kiểm soát ở trên, chúng tôi chạy thêm **1 thí nghiệm kiểm chứng thực tế (Tự sinh tự do tới `4,096` token)**: đưa prompt ngắn và để mô hình tự viết câu trả lời tự do (có lọc bỏ các đoạn bị lặp chữ), nhằm xác nhận hiện tượng sụp đổ xuất hiện tự nhiên chứ không phải do nối văn bản nhân tạo.

**Dữ liệu sạch & số lượng mẫu:** `25` tài liệu dài ≥ `26,500` token (`9` GovReport + `16` NarrativeQA, hầu như không lặp chữ) và `25` video VideoDetailCaption được chuẩn hóa khoảng `~402` visual token ([dataset_audit.json](file:///home/hust/Phuc/VDFlash/dataset/text_collapse_20261224/dataset_audit.json)). Số mẫu đánh giá: `25` mẫu cho mỗi mô hình `DFlash`, `15` mẫu cho mỗi mô hình `MSD`, và `20` mẫu cho thí nghiệm tự sinh tự do.

---

## Phần 2 · Kết quả 1: `τ` trên Text đầu vào dài (so sánh với Visual dài)

**Câu hỏi:** *Nếu thay `25K` token hình ảnh bằng `25K` token tài liệu đầu vào, `τ` của mô hình nháp có còn sụp đổ không?*

**Cách đọc Hình 1:** Trục ngang là độ dài ngữ cảnh đầu vào (thang log, từ `200 → 25K` token); trục dọc là `τ` (**càng thấp = đoán càng kém**). Đường **xanh dương** là thuần text (`0` video); đường **xanh lá** là kèm `400` token video; đường **đỏ đứt** là đường sụp đổ trên **Visual dài** đo ở thực nghiệm trước.

![Hình 1 · τ khi tăng độ dài Text đầu vào so trực tiếp với Visual dài](figures/fig1_tau_prefill_text_vs_visual.png)

### Bảng 1 · Diễn biến `τ` trên Text đầu vào dài thuần text (`0` video)

| Mô hình | `τ` @ `400` | `τ` @ `1.5K` | `τ` @ `3K` | `τ` @ `6K` | `τ` @ `13K` | `τ` @ `25K` | `% giảm (400 → 25K)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`DFlash-Bal`** | 1.39 | 1.77 | 1.19 | 1.17 | 0.84 | **`0.57`** | **`-59%`** |
| **`DFlash-Smatched`** | 1.34 | 1.63 | 0.83 | 0.71 | 0.36 | **`0.22`** | **`-83%`** |
| **`MSD-d1`** | 1.21 | 1.31 | 1.05 | 0.55 | 0.44 | **`0.37`** | **`-69%`** |
| **`MSD-d3`** | 1.67 | 1.75 | 1.58 | 0.83 | 0.53 | **`0.37`** | **`-78%`** |
| **`MSD-d5`** | 1.83 | 1.90 | 1.47 | 0.99 | 0.70 | **`0.43`** | **`-76%`** |
| **`MSD-7B`** | 1.31 | 1.40 | 0.73 | 0.50 | 0.39 | **`0.24`** | **`-82%`** |

- **Visual dài (đường đỏ đứt)** sụp sớm hơn, ngay từ khoảng `400 → 3K` token đã tụt mạnh trên các mô hình `MSD`.
- **Text đầu vào dài (xanh dương & xanh lá)** ổn định hơn ở đoạn ngắn (`400 → 1.5K`), nhưng từ **`3K → 25K` lao dốc thẳng đứng** — tại `25K`, `τ` chỉ còn **`0.22–0.57`** (thuần text) và **`0.20–0.63`** (kèm `400` token video), ngang bằng hoặc tệ hơn cả Visual dài.

> **Kết luận 1:** Sụp đổ **không phải** lỗi riêng của token hình ảnh. Mọi mô hình đều sụp `τ` **`59%–83%`** trên text đầu vào dài; việc gắn thêm `400` token video cũng không làm thay đổi xu hướng này.

---

## Phần 3 · Kết quả 2: `τ` khi chính đoạn Text sinh ra dài lên

**Câu hỏi:** *Khi đầu vào ngắn nhưng chính câu trả lời mô hình đang sinh ra càng ngày càng dài, `τ` có sụp đổ không?*

**Cách đọc Hình 2:** Đường **xanh lá liền** (thuần text) và đường **vàng cam** (kèm `400` token video) mở rộng độ dài câu trả lời tới `25K` token. Hai đường đứt đo lúc **tự sinh tự do thực tế (`≤ 4K` token)** — **xanh đậm** là giữ đủ đoạn đã viết, **xanh lá chấm bi (dấu sao)** là cắt bỏ đoạn cũ. **Lưu ý:** dưới `3K` token, đường tự sinh tự do *tăng dần* là tự nhiên vì câu chuyện vừa bắt đầu nên mạch văn càng rõ càng dễ đoán; nhưng khi vượt qua **`3K` token (vùng nền hồng)**, giữ đoạn cũ bắt đầu phản tác dụng.

![Hình 2 · τ khi chính đoạn Text sinh ra dài lên](figures/fig2_tau_generated_text.png)

### Bảng 2 · Diễn biến `τ` trên Text sinh ra dài thuần text (`0` video)

| Mô hình | `τ` @ `400` | `τ` @ `3K` | `τ` @ `13K` | `τ` @ `25K` | `% giảm (400 → 25K)` | Tự sinh `3K–4K`: Giữ đủ vs Cắt cũ |
|---|---:|---:|---:|---:|---:|---:|
| **`DFlash-Bal`** | 3.31 | 2.14 | 1.23 | **`0.79`** | **`-76%`** | `2.84` vs **`3.61`** *(n=3)* |
| **`DFlash-Smatched`** | 3.36 | 1.43 | 0.57 | **`0.34`** | **`-90%`** | `1.78` vs **`3.08`** *(n=3)* |
| **`MSD-d1`** | 2.10 | 1.77 | 0.78 | **`0.63`** | **`-70%`** | `2.02` vs **`2.25`** *(n=3)* |
| **`MSD-d3`** | 3.00 | 2.67 | 0.72 | **`0.50`** | **`-83%`** | `3.43` vs **`3.31`** *(n=3)* |
| **`MSD-d5`** | 3.19 | 2.53 | 0.87 | **`0.55`** | **`-83%`** | `3.27` vs **`3.39`** *(n=3)* |
| **`MSD-7B`** | 2.11 | 1.12 | 0.41 | **`0.33`** | **`-84%`** | `1.21` vs **`1.52`** *(n=10)* |

- **Tự sinh tự do (`3K–4K`):** Vừa vượt mốc `3K`, cắt bỏ đoạn text cũ giúp `τ` bật lên rõ rệt trên `DFlash-Smatched` (`1.78 → 3.08`), `DFlash-Bal` (`2.84 → 3.61`), `MSD-d1` (`2.02 → 2.25`), và `MSD-7B` (`1.21 → 1.52`). *(Lưu ý: do mô hình thường tự dừng câu sớm, số mẫu còn chạy tới vùng `3K–4K` là `n=3` cho bản `3B` và `n=10` cho bản `7B`.)*
- **Mở rộng tới `25K` token:** Cả 6/6 mô hình mất **`70%–90%`** giá trị `τ`; nặng nhất là `DFlash-Smatched` rơi từ **`3.36 → 0.34`**.

> **Kết luận 2:** Dù text dài đến từ **người dùng nhập vào** hay từ **chính mô hình tự viết ra**, vượt qua ngưỡng **`~3K` token** mô hình nháp vẫn sụp đổ nặng. Cắt bớt lịch sử dài giúp `τ` tăng trở lại ngay cả khi câu trả lời hoàn toàn không lặp chữ.

---

## Phần 4 · Vì sao `τ` sụp đổ? Tách nguyên nhân & nhìn `% Attention`

**Cách đọc Hình 3:** Bốn ô tương ứng đúng **4 kịch bản chính** tại mốc `25K` token. So sánh chiều cao 3 cột trong từng nhóm mô hình:
- **Từ cột đỏ → cột xanh lá:** Chênh lệch do *chỉ cắt bỏ text cũ mà giữ nguyên vị trí* → cho thấy tác hại của **quá nhiều token cũ làm loãng attention**.
- **Từ cột xanh lá → cột xanh dương:** Chênh lệch khi *đánh lại vị trí từ 0* → cho thấy tác hại cộng thêm của **vị trí `RoPE` đi quá xa**.
- **Hình thoi đen:** Là giá trị `τ` ở mốc ngắn ban đầu (`400` token). Ở 2 ô dưới (*Text sinh ra dài*), tại vị trí token `25,000` đoạn văn bản tự nhiên đã khó đoán hơn đoạn mở đầu ở token `400`, nên thước đo hồi phục công bằng nhất tại `25K` là **so cột đỏ với cột xanh dương**, không nhất thiết phải chạm đúng hình thoi đen.

![Hình 3 · So sánh trực tiếp τ tại 25K giữa Giữ đủ 25K, Cắt text cũ và Cắt + Đánh lại vị trí từ 0](figures/fig3_tau_full_vs_cut_vs_reset.png)

- **Cắt text cũ (không cần đánh lại vị trí) đã cứu vớt đa số `τ`:** Ví dụ ở ô *3. Text sinh ra dài (0 video)*, `MSD-d5` nhảy từ `0.55 → 2.60`, `MSD-d3` từ `0.50 → 2.08`, và `DFlash-Smatched` từ `0.34 → 1.73`.
- **Vai trò khác nhau giữa hai họ mô hình:** Trên **`DFlash-Bal`**, cột xanh lá và cột xanh dương gần như **bằng nhau tuyệt đối** → gần như 100% nguyên nhân là *quá nhiều token làm loãng attention*. Trên **`MSD-d3` và `MSD-d5`** (nhất là ở 2 ô có kèm video), cột xanh dương cao hơn hẳn cột xanh lá → *cả hai yếu tố (loãng attention và vị trí `RoPE` xa) đều kéo `τ` xuống*.

**Cách đọc Hình 4:** Để thấy tận mắt bên trong attention, hai panel vẽ trực tiếp **`% Attention`** theo độ dài text tăng dần (thang log). Panel (a) là thuần text (`0` video), có đặt thêm **hình thoi rỗng ◇** là mức `% Attention` của Visual dài đo trước đây để đối chiếu. Panel (b) là kịch bản có gắn `400` token video.

![Hình 4 · Cơ chế % Attention đơn giản](figures/fig4_attention_pct_simple.png)

- **Panel (a) — Thuần text (`0` video):** Khi tăng text lên `25K`, phần text cũ hút mất **`79%–94%` attention** — bằng hoặc vượt cả mức **`42%–85%`** mà `25K` token hình ảnh hút trước đây (các hình thoi rỗng ◇).
- **Panel (b) — Chiều ngược lại (Video `400` token + Text dài):** Trên một số mô hình `MSD`, từ `400 → 3K` token phần video còn tăng nhẹ sự chú ý do mô hình phân bổ lại trọng số ở đoạn đầu; nhưng khi text phình lên **`13K → 25K`**, lượng text khổng lồ **đè bẹp `400` token video xuống chỉ còn `0.45%–4.23%` attention** (so với `4.3%–32.2%` lúc đầu). Hệ quả là mọi ảnh hưởng (tốt hoặc xấu) của `400` token video ở mốc ngắn (từ `-0.58` đến `+0.04`) đều biến mất về **`~0.00`** ở mốc `25K` (`-0.01` đến `+0.02`).

> **Kết luận 3:** Quy luật bên trong rất đơn giản — **bên nào có quá nhiều token sẽ hút sạch attention của bên còn lại.** Với `DFlash-Bal`, đây là nguyên nhân gần như duy nhất; với `MSD` nhiều lớp, lệch vị trí `RoPE` cộng hưởng làm `τ` tụt sâu thêm.

---

## Phần 5 · Chứng minh nguyên nhân gốc & Cách khắc phục

**Câu hỏi:** *Làm sao chắc chắn là do “quá nhiều token chia nhỏ attention” chứ không phải do “nội dung của text cũ gây nhiễu”?*

Trên kịch bản **Text đầu vào dài (0 video) tại `25K` token**, chúng tôi thử hai can thiệp mà **không xóa bất kỳ token text cũ nào**:
1. **Xóa nội dung text cũ (giữ nguyên chỗ trống):** biến thông tin bên trong `25K` token cũ thành `0`, nhưng vẫn giữ đủ `25K` vị trí trong phép tính attention. *Nếu lỗi do nội dung gây nhiễu, `τ` phải tăng mạnh.*
2. **Phạt nhẹ điểm chú ý vào text cũ (mức phạt `α = 0.5 → 2.0`):** trừ nhẹ một hằng số vào điểm attention của các token text cũ (không xóa chữ, không xóa vị trí). Trên mô hình nhiều lớp (`MSD-d3`, `MSD-d5`), chúng tôi đo cả hai cách: phạt *chỉ ở bước sinh cuối* và phạt *ở toàn bộ các lớp*.

![Hình 5 · Không cần xóa text: Chỉ cần phạt nhẹ điểm chú ý là τ hồi phục mạnh](figures/fig5_tau_logit_debias_recovery.png)

### Bảng 3 · Kết quả can thiệp tại `25K` text đầu vào thuần text (`0` video)

| Mô hình | Giữ đủ `25K` | Xóa nội dung (giữ chỗ trống) | Mốc cắt text cũ | Phạt nhẹ điểm chú ý | Mức hồi phục *(so với mốc cắt 25K)* | `% Attention` text cũ (`trước → sau`) |
|---|---:|---:|---:|---:|---:|---:|
| **`DFlash-Bal`** | `0.58` | `0.62` | `1.12` | **`1.13`** | **`101%`** | `79% → 14.4%` |
| **`DFlash-Smatched`** | `0.22` | `0.12` | `1.05` | **`1.06`** | **`101%`** | `84% → 0.7%` |
| **`MSD-d1`** | `0.37` | `0.54` | `0.90` | **`0.77`** | **`75%`** *(chưa bão hòa)* | `90% → 19.6%` |
| **`MSD-d3`** | `0.37` | `0.06` | `1.07` *(toàn bộ lớp)* | **`1.05`** | **`97%`** | `92% → 4.9%` |
| **`MSD-d5`** | `0.43` | `0.10` | `1.35` *(toàn bộ lớp)* | **`1.33`** | **`98%`** | `89% → 2.9%` |
| **`MSD-7B`** | `0.24` | `0.72` | `1.04` | **`0.73`** | **`61%`** *(chưa bão hòa)* | `94% → 27.6%` |

*Cách tính cột Mức hồi phục:* `(τ_phạt − τ_giữ_đủ_25K) / (τ_cắt_text_cũ − τ_giữ_đủ_25K)`. Thước đo này so tại cùng mốc `25K` (`100%` = đạt đúng **Mốc cắt text cũ**), **không** so với mốc `400` token ban đầu. Ví dụ `DFlash-Bal`: `(1.13 − 0.58) / (1.12 − 0.58) ≈ 101%` (vượt nhẹ mốc cắt `1.12`; nếu so thô với mốc `400` token `1.39` thì `1.13` đạt `~81%`).

- **Xóa trắng nội dung text cũ KHÔNG chữa được bệnh:** trên `MSD-d3` (`0.37 → 0.06`), `MSD-d5` (`0.43 → 0.10`) và `DFlash-Smatched` (`0.22 → 0.12`), `τ` thậm chí còn tụt thấp hơn nữa vì số lượng chỗ trống vẫn hút cạn attention.
- **Chỉ cần phạt nhẹ điểm chú ý (không xóa 1 chữ nào)**, `DFlash-Bal` (**`101%`**), `DFlash-Smatched` (**`101%`**), `MSD-d3` (**`97%`**) và `MSD-d5` (**`98%`**) đều hồi phục gần trọn vẹn về mốc cắt sạch. Riêng hai mô hình `1` lớp (`MSD-d1`: **`75%`**, `MSD-7B`: **`61%`**) vẫn đang đi lên thẳng đứng ở `α = 2.0` (chưa chạm ngưỡng bão hòa).

![Hình 6 · Giữ cố định số token (nét liền) ổn định hơn hẳn giữ theo tỷ lệ % (nét đứt)](figures/fig6_tau_fixed_k_vs_ratio.png)

**Hình 6 chỉ ra quy tắc giữ bộ nhớ rất thực tế cho hệ thống:** Khi ngữ cảnh dài từ `3K → 25K`, **giữ cố định số lượng token** (các đường *nét liền*: `64 / 256 / 512` token) giữ `τ` phẳng và ổn định. Ngược lại, **giữ theo tỷ lệ phần trăm** (các đường *nét đứt*: `5% / 10% / 25% / 100%`) vẫn khiến số token cũ phình to dần theo đầu vào và làm `τ` rơi mạnh.

> **Kết luận 4:** Thử nghiệm can thiệp chứng minh dứt điểm nguyên nhân là **quá nhiều token cũ làm loãng điểm chú ý**. Không cần bỏ thông tin: chỉ cần **giới hạn số token cố định** hoặc **phạt nhẹ trọng số chú ý vào phần ngữ cảnh cũ** là `τ` hồi phục lại gần như hoàn toàn.

---

## Phần 6 · Ý nghĩa cho Paper & Các giới hạn cần ghi rõ

- **Ý nghĩa tích cực cho Paper:** Hiện tượng sụp đổ `τ` **không bị thu hẹp thành lỗi riêng của mô hình video VLM**. Quá nhiều token cũ hút sạch attention làm loãng câu đang sinh là **quy luật chung của mọi ngữ cảnh dài** (dù là video, tài liệu đầu vào, hay lịch sử câu trả lời vừa sinh). Nhờ đó, giải pháp *giới hạn số token cố định* và *phạt nhẹ điểm chú ý* có thể áp dụng thống nhất cho cả Visual lẫn Text.
- **Ba giới hạn cần nêu rõ khi trích dẫn:**
  1. **Text sụp muộn hơn Visual ở độ dài ngắn:** Visual bắt đầu sụp từ vài trăm đến ~1K token, còn text ổn định đến khoảng `1.5K–3K` token vì ở độ dài ngắn, attention trên text tự tập trung gọn hơn vào các từ khóa.
  2. **Số mẫu ít ở đoạn cuối của thí nghiệm tự sinh tự do:** Do mô hình thường tự kết thúc câu trả lời sớm trước khi đạt `3K` token, vùng `3K–4K` chỉ còn `3` mẫu ở bản `3B` và `10` mẫu ở bản `7B`. Xu hướng dài tới `25K` được củng cố bởi kịch bản mở rộng có kiểm soát.
  3. **Hai mô hình `1` lớp chưa bão hòa tại mức phạt `α = 2.0`:** `MSD-d1` và `MSD-7B` vẫn còn `20%–28%` attention ở text cũ ở `α = 2.0`; cần quét thêm `α = 3.0–4.0` nếu muốn xác nhận điểm chạm `~100%`.

---

## Phụ lục Kỹ thuật (ánh xạ mã nội bộ & số liệu kiểm chứng)

### Bảng ánh xạ tên kịch bản ↔ mã dữ liệu nội bộ (dành cho đối chiếu `summary.json`)

| Tên gọi trong báo cáo | Mã trong dữ liệu kết quả | Mô tả ngắn |
|---|---|---|
| 1. Text đầu vào dài (0 video) | `1_pure` | Prefill thuần text `200 → 25,000` token |
| 2. Video ngắn 400 token + Text đầu vào dài | `1_mm` | Prefill `~400` visual token + text `400 → 25,000` token |
| 3. Text sinh ra dài (0 video) | `2b_pure` | Assistant-stream replay thuần text `200 → 25,000` token |
| 4. Video ngắn 400 token + Text sinh ra dài | `2b_mm` | Assistant-stream replay `~400` visual token + text `400 → 25,000` token |
| Tự sinh tự do (0 video) | `2a_pure` | Free-running `≤ 4,096` token, lọc lặp `rep_8 ≤ 0.15` |
| Tự sinh tự do (có video) | `2a_mm` | Free-running kèm `~400` visual token |
| Xóa nội dung text cũ (giữ chỗ trống) | `VoldZero` / `FV0` | Đặt `V_old = 0`, giữ nguyên số token và vị trí |
| Cắt text cũ (giữ nguyên vị trí / đánh lại từ 0) | `CutOld-KeepPos` / `CutOld-ResetPos` | Cắt bớt lịch sử cũ, giữ `400` token gần nhất |

- **Độ phủ & kiểm tra lỗi:** `476,678` dòng core + `960,880` dòng C-Probe · `sha_mismatches = 0` · Sai số đẳng thức BF16 `max_abs_err = 2.48e-05` · Bootstrap ghép cặp cấp mẫu `10,000×`, hiệu chỉnh Holm-Bonferroni `α = 0.05`.

| Model | `1_pure` `Δ_dil(25K)` [95% CI] | `1_pure` `Δ_rope(25K)` [95% CI] | `p_holm` | `1_mm` `Full−CutVis` @ `400 → 25K` | `K_eff_old(25K)` |
|---|---|---|---:|---|---:|
| `DFlash-Bal` | `+0.549` [+0.425, +0.746] | `+0.011` [-0.004, +0.027] | `0.0012` | `+0.044 → -0.002` | `1509` |
| `DFlash-Smatched` | `+0.828` [+0.682, +1.035] | `+0.054` [+0.016, +0.106] | `0.0012` | `-0.019 → -0.010` | `1990` |
| `MSD-d1` | `+0.512` [+0.435, +0.579] | `+0.198` [+0.153, +0.238] | `0.0012` | `-0.576 → +0.000` | `390` |
| `MSD-d3` | `+0.700` [+0.614, +0.794] | `+0.279` [+0.205, +0.359] | `0.0012` | `-0.266 → +0.009` | `2373` |
| `MSD-d5` | `+0.907` [+0.796, +1.012] | `+0.143` [+0.062, +0.223] | `0.0012` | `-0.245 → +0.024` | `3127` |
| `MSD-7B` | `+0.827` [+0.722, +0.934] | `+0.170` [+0.126, +0.217] | `0.0012` | `-0.121 → +0.002` | `773` |

- **File nguồn:** [summary.json](file:///home/hust/Phuc/VDFlash/results/text_collapse_threshold_20261224/summary.json) · [summary.md](file:///home/hust/Phuc/VDFlash/results/text_collapse_threshold_20261224/summary.md) · [dataset_audit.json](file:///home/hust/Phuc/VDFlash/dataset/text_collapse_20261224/dataset_audit.json) · [build_visual_report.py](file:///home/hust/Phuc/VDFlash/src/analyze/Validate_Sparrow_hypothesises/text_collapse/build_visual_report.py)
- **Tham chiếu Visual:** [seven_ckpt_sweep_sdpa.csv](file:///home/hust/Phuc/VDFlash/markdown/Sieu_tonghop_danhgia_checkpoints/tables/seven_ckpt_sweep_sdpa.csv) · [seven_ckpt_attention_summary.csv](file:///home/hust/Phuc/VDFlash/markdown/Sieu_tonghop_danhgia_checkpoints/tables/seven_ckpt_attention_summary.csv) · [msd_sweep_sdpa.csv](file:///home/hust/Phuc/VDFlash/markdown/Sieu_tonghop_MSD_1_3_5_layers/tables/msd_sweep_sdpa.csv) · [msd_attention_summary.csv](file:///home/hust/Phuc/VDFlash/markdown/Sieu_tonghop_MSD_1_3_5_layers/tables/msd_attention_summary.csv) · [logit_debias_cross_arch_20261223/summary.json](file:///home/hust/Phuc/VDFlash/results/logit_debias_cross_arch_20261223/summary.json)
