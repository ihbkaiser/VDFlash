# Phân tích Thực nghiệm & Bốn Phát hiện Cốt lõi về Speculative Decoding cho Video-VLM Ngữ cảnh Dài

**Ngày:** 20/12/2026  
**Mục đích:** Tài liệu tổng hợp bằng chứng cho chương **Analysis** của paper và làm cơ sở thảo luận thiết kế **Phương pháp (Method)** cùng nhóm đồng tác giả.  
**Phạm vi đánh giá:** Hai bộ dữ liệu (`VideoDetailCaption` và `Video-MME`), hai họ kiến trúc mô hình nháp (`DFlash` và `MSD`), hai quy mô mô hình đích (`Qwen2.5-VL-3B` và `Qwen2.5-VL-7B`).

> **Trạng thái tài liệu:** Báo cáo này khép lại toàn bộ giai đoạn **phân tích thực nghiệm** theo chuỗi bằng chứng *Quan sát → Cơ chế nhân quả → Phân bổ ngữ cảnh → Triển khai hệ thống*. Quyết định thiết kế **Phương pháp (Method)** được giữ mở để nhóm đồng tác giả thống nhất sau khi đọc tài liệu này.

---

## Tóm tắt Điều hành (Executive Summary)

**Bối cảnh & Câu hỏi trung tâm:** Trong *speculative decoding* cho Video-VLM, một mô hình nháp nhẹ (**Draft**) đề xuất trước nhiều token và mô hình chính lớn (**Target**) kiểm chứng song song trong một lượt tính toán nhằm tăng tốc sinh văn bản mà không làm giảm chất lượng. Tuy nhiên, khi video dài lên khiến số lượng token thị giác tăng gấp **8×** (`~3,000 → ~25,000` token), hiệu quả dự đoán nháp suy giảm nghiêm trọng. Báo cáo này trả lời bốn câu hỏi trọng tâm: *(1) Suy giảm phụ thuộc vào tỷ lệ hay số lượng token thị giác tuyệt đối? (2) Nguyên nhân nhân quả thực sự là gì và có lặp lại ở kiến trúc/quy mô lớn hơn không? (3) Nên ưu tiên giữ token văn bản hay thị giác khi ngân sách bị giới hạn? (4) Những phát hiện này chuyển thành tốc độ thực tế trên GPU và độ chính xác benchmark ra sao?*

### Bốn Thông điệp Cốt lõi (đọc nhanh trong 60 giây)

1. **Quy luật số token tuyệt đối:** Khi chiều dài video tăng gấp `8×`, số token được chấp nhận (`τ`) suy giảm theo **số lượng token thị giác tuyệt đối `K`**, không theo tỷ lệ phần trăm `r%`. Giữ cố định `K = 2,048` cho đường cong gần như phẳng (chênh lệch chỉ `0.015` trên `Video-MME`), trong khi giữ theo tỷ lệ `25%` rơi mạnh `−0.225` và giữ toàn bộ (`Full`) rơi `−0.471`.
2. **Cơ chế pha loãng attention (Softmax Dilution):** Nguyên nhân chính là lượng lớn khóa thị giác cạnh tranh khối lượng chú ý trong softmax, làm loãng tín hiệu văn bản và còn **khuếch đại dần qua chiều sâu các lớp Draft** (từ `46.6% → 63.7%` trên `DFlash-Smatched`, và tạo tương tác siêu cộng `+0.347` trên `MSD-3B` 5 lớp). Chỉ cần phạt nhẹ logit thị giác mà **không xóa một token hình ảnh nào**, điểm chấp nhận của `Full 25K` hồi phục vượt nhẹ mức cắt sạch hình ảnh. Hiệu ứng pha loãng trực tiếp lặp lại mạnh khi nâng mô hình đích lên `7B` (`+0.541`).
3. **Nghịch lý phân bổ — ưu tiên văn bản toàn cục, giá trị hình ảnh ở đuôi nặng:** Dưới cùng một ngân sách chính xác `512` token, ưu tiên văn bản thắng ưu tiên hình ảnh áp đảo (`+0.214` trên `VideoDetailCaption`, **`+0.494`** trên `Video-MME`). Tuy vậy, không được cắt sạch hình ảnh một cách mù quáng: gần như toàn bộ lợi ích của KV thị giác thật dồn vào **Top-20% vị trí nhạy hình ảnh nhất** (`+0.108` trên `DFlash-Bal`, `+0.077` trên `DFlash-Smatched`), trong khi `80%` vị trí còn lại gần như bằng `0`.
4. **Kinh tế phần cứng & bảo toàn độ chính xác:** Trên GPU `RTX 3090` (FlashAttention, chuỗi sinh dài `~240` token ở `25K` visual tokens), giới hạn `K` nhỏ đẩy tốc độ từ `1.22× → 1.53×` (`VideoDetailCaption`) và từ `1.06× → 1.58×` (`Video-MME`), giảm băng thông đọc Draft KV `75–78×` và giữ nguyên **`56.0%` độ chính xác trắc nghiệm chính thức trên `Video-MME` (`100%` khớp tuyệt đối từng token và đáp án)**. Do bước kiểm chứng của Target chiếm **`85.4–88.6%`** thời gian giải mã, muốn nhanh hơn baseline thêm `≥ 5%` ở mức `0%` phụ phí phải đạt `τ ≥ 3.593` (`VideoDetailCaption`) / `3.817` (`Video-MME`).

### Bảng Tổng hợp Bốn Phát hiện Chính cho Chương Analysis

| Phát hiện | Tầng bằng chứng | `VideoDetailCaption` (`N=25` / `10`) | `Video-MME` (`N=100` / `20`) | Hàm ý cho Thiết kế Phương pháp |
|---|---|---|---|---|
| **1 · Quy luật `K` tuyệt đối** | Quan sát | Tỷ số sai số dự báo chéo độ dài `log K / %` = **`0.695`**; đối chứng 24 vs 48 khung hình có CI cắt `0` | Tỷ số `log K / %` = **`0.345`** (trên `τ`) và **`0.385`** (trên `Δτ`); độ trôi `25K−3K` của `K=64..2048` cắt `0` vs `r5%..Full` âm đơn điệu (`+0.058 [+0.027, +0.092]`) | Mọi cơ chế giữ ngữ cảnh phải bị chặn theo **`K` tuyệt đối**, không dùng tỷ lệ `%` cố định |
| **2 · Softmax Dilution & Chiều sâu** | Cơ chế nhân quả | `No-Vis − (V=0, Full)` = **`+0.319`** (`Smatched`); phạt logit hồi phục `0.914 → 1.367` (vượt `No-Vis 1.362`); `MSD-3B 25K` trực tiếp **`+0.828`** | `No-Vis − (V=0, Full)` = **`+0.489`** (`p_holm = 0.0005`); phạt logit `0.945 → 1.596` (vượt `No-Vis 1.593`); `MSD-7B 1L` trực tiếp **`+0.541 / +0.380`**, lan truyền cache **`≡ 0`** vs `MSD-3B 5L` **`+0.445`** | Có thể khử pha loãng bằng hiệu chỉnh logit/attention thay vì xóa mù quáng; chú ý khuếch đại ở Draft nhiều lớp |
| **3 · Ưu tiên Văn bản & Đuôi nặng `d_t`** | Phân bổ & Độ nhạy | `Text-First 512 − Visual-Heavy 512` = **`+0.214`**; `H[Text]` thật − tráo = **`+0.153`**; Top-20% `d_t`: **`Bal +0.198 / Sm +0.112`** | `Text-First 512 − Visual-Heavy 512` = **`+0.494`** (`p_holm = 0.0005`); `H[Text]` thật − tráo = **`+0.111`** (`p < 1e-4`); Top-20% `d_t`: **`Bal +0.108 / Sm +0.077`** vs Bot-80% **`≈ 0`** | Giữ ưu tiên văn bản; bảo vệ nhóm token nhạy hình ảnh (`d_t` cao) thay vì cắt sạch `No-Visual` |
| **4 · Kinh tế GPU & Bảo toàn MCQ** | Triển khai hệ thống | `AR 17.00 → Full 13.92 → Ret 1% 11.08 ms/tok` (**`1.53×`**); Verify **`85.4%`**; trên `Bal`, `Full (11.62)` nhanh hơn `No-Vis (11.76)` | **MCQ chuẩn (`N=100`):** `56.0%`, **`100%` khớp tuyệt đối**; **Chuỗi dài (`M=20`):** `AR 16.95 → Full 15.92 (1.06×) → No-Vis 10.71 / TF512 10.75 ms/tok` (**`1.58×`**); Verify **`88.6%`** | Cần tăng `τ` thực mà giữ phụ phí mỗi vòng gần `0%`; `No-Visual` không an toàn đa-checkpoint |

---

## Phần 1 — Thiết lập Bài toán, Mô hình, Dữ liệu & Thước đo

### 1.1 Mô hình & Kiến trúc Kiểm chứng

Chúng tôi cố ý kiểm tra hiện tượng trên **hai họ kiến trúc Draft khác nhau** và **hai quy mô mô hình Target** để tránh kết luận chỉ đúng trên một điểm mô hình cụ thể:

| Vai trò | Tên gọi | Kiến trúc / Huấn luyện | Mục đích trong nghiên cứu |
|---|---|---|---|
| **Target (3B)** | `Qwen2.5-VL-3B-Instruct` | VLM gốc xử lý video đa khung hình (3 tỷ tham số) | Mô hình kiểm chứng chính cho đa số thí nghiệm và đo tốc độ thực |
| **Target (7B)** | `Qwen2.5-VL-7B-Instruct` | VLM gốc quy mô lớn hơn (7 tỷ tham số) | Kiểm chứng cơ chế pha loãng attention khi tăng quy mô mô hình |
| **Draft (chính)** | `DFlash-Smatched` | 3 lớp Transformer, block size 16, huấn luyện khớp ngữ cảnh ngắn | Đại diện nhạy cảm rõ nhất với suy giảm theo độ dài video |
| **Draft (đối chứng)** | `DFlash-Bal` | 3 lớp Transformer, block size 16, huấn luyện cân bằng dữ liệu đa dạng | Kiểm chứng tính bền vững của phát hiện trên một checkpoint khác |
| **Draft (họ thứ 2, 3B)** | `MSD-3B` (5 lớp) | Draft tự hồi quy có KV cache riêng, 5 lớp (`RoPE 1D`) | Kiểm tra lan truyền pha loãng qua KV cache nhiều lớp ở họ kiến trúc khác |
| **Draft (họ thứ 2, 7B)** | `MSD-7B` (1 lớp) | Draft tự hồi quy có KV cache riêng, 1 lớp (`hidden=3584`) | Kiểm tra cơ chế pha loãng trực tiếp trên quy mô Target `7B` |

### 1.2 Hai Bộ dữ liệu & Hai Giao thức Đánh giá

- **`VideoDetailCaption` (`25` video mô tả dài, `48` khung hình):** Gồm `13` video tỷ lệ `4:3` và `12` video `16:9`. Dùng toàn bộ `25` video cho các thí nghiệm can thiệp/phân tích chất lượng dự đoán nháp; dùng nhóm con `10` video cho đo tốc độ thực trên GPU.
- **`Video-MME` (`100` video phân tầng: `50` video trung bình + `50` video dài):** Chọn từ `483` video hợp lệ (loại bỏ `117` tệp lớn hơn `250 MB` để đảm bảo xử lý đồng nhất), chia đều `5` lô × `20` video. Đánh giá theo **hai giao thức tách biệt**:
  1. **Trắc nghiệm chuẩn (MCQ, 1–2 token):** Dùng đúng prompt chính thức của `Video-MME` để kiểm chứng bảo toàn độ chính xác benchmark (`AR`, `Full`, `K=256`, `Ret 1%` trên đủ `100` video).
  2. **Sinh giải thích chi tiết (`~240` token, `6,033` vị trí neo):** Bỏ danh sách phương án `Options:` để tránh rò rỉ đáp án, dùng để đo suy giảm ngữ cảnh dài, thực hiện các phép can thiệp cơ chế và đo độ trễ sinh thực tế (nhóm con `20` video đầu được dùng chung quỹ đạo sinh cho cả đối chứng `MSD-3B/7B` lẫn đo độ trễ trên `RTX 3090`).

*(Lưu ý kỹ thuật: Mọi phép tráo đổi video donor đều ghép cặp rời nhau không tự tráo và kiểm tra khớp chính xác lưới không-thời gian `video_grid_thw` cùng vị trí RoPE không gian; toàn bộ các lượt chạy GPU sử dụng selector thống nhất và không có lỗi fallback sang kernel attention chậm.)*

### 1.3 Thước đo & Chú giải Nhanh các Điều kiện Giữ Ngữ cảnh

- **`τ` (Mean Accepted Prefix):** Số token trung bình liên tiếp của mô hình nháp khớp đúng dự đoán của Target trong một bước kiểm chứng (không tính bonus token; giá trị càng cao, tiềm năng tăng tốc càng lớn).
- **`τ_eff` (Effective Accepted Tokens / Round):** Số token thực sự được phát sinh trung bình mỗi vòng kiểm chứng khi chạy end-to-end trên GPU.
- **`ms/token` & `Speedup`:** Độ trễ thực trung bình để sinh một token và tỷ lệ tăng tốc so với giải mã tự hồi quy chuẩn (`AR`).
- **Các điều kiện giữ token thị giác (`K` trên tổng `L` token thị giác của video):**
  - `Full`: Giữ `100%` token thị giác.
  - `No-Visual (K=0)`: Cắt bỏ hoàn toàn khóa/giá trị thị giác (`visual KV`) khỏi mô hình nháp.
  - `K=64 / 256 / 512 / 2048`: Giữ **cố định đúng số lượng nguyên `K`** token thị giác bất kể video dài hay ngắn.
  - `Ret 1% / 5% / 10% / 25%`: Giữ **theo tỷ lệ phần trăm `r%`** tổng số token thị giác (`⌈r × L⌉`).

**Ba tầng bằng chứng tách bạch:** Chúng tôi luôn phân biệt rõ *(i) Quan sát* (mô tả xu hướng `τ`, không tự suy ra nhân quả), *(ii) Cơ chế nhân quả* (can thiệp có kiểm soát lên từng thành phần attention/KV để chứng minh nguyên nhân), và *(iii) Triển khai hệ thống* (đo độ trễ `ms/token` thật trên GPU `RTX 3090` độc quyền và độ chính xác benchmark). Toàn bộ khoảng tin cậy 95% và kiểm định giả thuyết dùng **video-paired bootstrap `10,000×`** (lấy mẫu lại theo đơn vị video để tránh phồng cỡ mẫu) và hiệu chỉnh đa kiểm định **Holm-Bonferroni ở mức `α = 0.05`**.

---

## Phần 2 — Phát hiện 1 (Quan sát): Suy giảm Phụ thuộc Số lượng Token Thị giác Tuyệt đối (`K`), Không theo Tỷ lệ (`%`)

> **Câu hỏi & Kết luận:** Khi độ dài ngữ cảnh thị giác tăng `8×` (`~3.0K → ~24.3K` token), chất lượng dự đoán nháp suy giảm theo tỷ lệ phần trăm `r%` hay theo số lượng token thị giác tuyệt đối `K`?  
> **Kết luận:** Trên cả hai bộ dữ liệu, các đường cong **hội tụ chặt theo `K` tuyệt đối** và **tách rời mạnh theo `r%`**. Thiết kế giữ ngữ cảnh thị giác vì thế bắt buộc phải bị chặn theo **`K` tuyệt đối**, không phải `%`.

![Phát hiện 1 trên Video-MME (N=100, DFlash-Smatched): Hội tụ theo số token tuyệt đối K, tách rời theo tỷ lệ %, và độ trôi ghép cặp 25K − 3K](figures/fig6_r6_e1_klaw_videomme.png)

### 2.1 Ma trận 30 Điều kiện trên `Video-MME` (`DFlash-Smatched`, `N=100`, trung bình theo vị trí neo)

| Điều kiện | Ngân sách `3K` (`L ≈ 3,038`) | Ngân sách `12K` (`L ≈ 11,742`) | Ngân sách `25K` (`L ≈ 24,298`) | Độ trôi `τ(25K) − τ(3K)` |
|---|---|---|---|---:|
| **No-Visual** (`K=0`) | `1.638` (`K=0`, `0.0%`) | `1.615` (`K=0`, `0.0%`) | `1.593` (`K=0`, `0.0%`) | `−0.045` *(nền quỹ đạo)* |
| **K=64** | `1.632` (`K=64`, `2.1%`) | `1.611` (`K=64`, `0.5%`) | `1.590` (`K=64`, `0.3%`) | `−0.042` |
| **K=256** | `1.616` (`K=256`, `8.4%`) | `1.608` (`K=256`, `2.2%`) | `1.574` (`K=256`, `1.1%`) | `−0.042` |
| **K=512** | `1.587` (`K=512`, `16.9%`) | `1.586` (`K=512`, `4.4%`) | `1.564` (`K=512`, `2.1%`) | `−0.023` |
| **K=2048** | **`1.482`** (`K=2,048`, `67.4%`) | **`1.497`** (`K=2,048`, `17.4%`) | **`1.492`** (`K=2,048`, `8.4%`) | **`+0.010` (biên độ `0.015`)** |
| **Ret 1%** | `1.632` (`K=31`, `1.0%`) | `1.618` (`K=118`, `1.0%`) | `1.576` (`K=243`, `1.0%`) | `−0.056` |
| **Ret 5%** | `1.621` (`K=153`, `5.0%`) | `1.577` (`K=587`, `5.0%`) | `1.536` (`K=1,215`, `5.0%`) | `−0.085` |
| **Ret 10%** | `1.610` (`K=304`, `10.0%`) | `1.538` (`K=1,174`, `10.0%`) | `1.472` (`K=2,431`, `10.0%`) | **`−0.138`** |
| **Ret 25%** | `1.569` (`K=759`, `25.0%`) | `1.462` (`K=2,936`, `25.0%`) | `1.344` (`K=6,075`, `25.0%`) | **`−0.225` (gấp `15×` K=2048)** |
| **Full** | `1.417` (`K=3,038`, `100.0%`) | `1.204` (`K=11,742`, `100.0%`) | `0.945` (`K=24,298`, `100.0%`) | **`−0.471`** |

*(Đối chiếu trên `VideoDetailCaption`, `N=25`: xu hướng lặp lại tương tự với `K=2,048: 1.350 / 1.201 / 1.334` so với `Full: 1.299 / 0.988 / 0.914`.)*

### 2.2 Hai Kiểm chứng Độc lập & Đối chứng trên `DFlash-Bal`

Để kiểm định khách quan trục `log K` có dự báo tốt hơn trục `r%` hay không, chúng tôi dùng **Leave-One-Budget-Out (LOBO)** — khớp đường cong trơn trên 2 mức độ dài video rồi đo sai số tuyệt đối trung bình (`MAE`) khi dự đoán mức thứ 3 (tỷ số `MAE(log K) / MAE(r%) < 1` nghĩa là `log K` tốt hơn):

| Ước lượng LOBO (miền chung `K ≤ 2,048`) | Bộ dữ liệu | `MAE(log K)` | `MAE(r%)` | Tỷ số `log K / r%` | Ghi chú phương pháp |
|---|---|---:|---:|---:|---|
| Đường cong quần thể trên `τ` | `VideoDetailCaption` (`N=25`) | `0.0902` | `0.1299` | **`0.695`** | Ước lượng gốc trên tập đầu |
| Đường cong quần thể trên `τ` | `Video-MME` (`N=100`) | `0.0189` | `0.0547` | **`0.345`** | Sai số nhỏ hơn gần **`2.9×`** |
| Đường cong quần thể trên `Δτ = τ − τ_NoVis` | `Video-MME` (`N=100`) | `0.0122` | `0.0316` | **`0.385 [0.152, 1.885]`** | Đã trừ độ lệch nền `No-Visual` giữa 3 độ dài |
| *Kiểm tra độ nhạy từng video (chưa trừ nền)* | `Video-MME` (`N=100`) | `0.4532` | `0.4683` | *`0.968`* | *Nhiễu liên-video (`SD ≈ 0.45`) che lấp đường cong* |

*(Minh bạch thống kê: Trên `Δτ`, ước lượng điểm `0.385` thấp hơn ngưỡng `0.80` hơn 2 lần, nhưng do chỉ có 3 mức độ dài nên khi bootstrap tái khớp spline 4 nút, phần ngoại suy biên tạo đuôi phải rộng `[0.152, 1.885]`, dẫn đến `p_boot = 0.190`. Vì vậy chúng tôi bổ sung kiểm chứng **trực tiếp không dùng spline** dưới đây.)*

**Kiểm chứng trực tiếp không phụ thuộc đường cong — Độ trôi ghép cặp video `Δτ(25K) − Δτ(3K)` (`N=100`, bootstrap `10,000×`):**

| Điều kiện `K` cố định | `Δτ(25K) − Δτ(3K)` [95% CI] | Điều kiện theo tỷ lệ `%` | `Δτ(25K) − Δτ(3K)` [95% CI] |
|---|---|---|---|
| **K=64** | `+0.003 [−0.011, +0.017]` | **Ret 1%** | `−0.009 [−0.027, +0.009]` |
| **K=256** | `+0.006 [−0.021, +0.035]` | **Ret 5%** | **`−0.037 [−0.072, −0.003]`** |
| **K=512** | `+0.023 [−0.015, +0.064]` | **Ret 10%** | **`−0.090 [−0.141, −0.040]`** |
| **K=2048** | `+0.059 [−0.008, +0.132]` | **Ret 25%** | **`−0.179 [−0.257, −0.102]`** |
| | | **Full** | **`−0.425 [−0.560, −0.297]`** |

- **Tương phản tổng hợp** giữa trung bình `|độ trôi|` của nhóm tỷ lệ (`Ret 5%, 10%, 25%`) trừ nhóm cố định (`K=64..2,048`): **`+0.058 [+0.027, +0.092]`** (hoàn toàn dương, tách hẳn khỏi `0`). Toàn bộ 4/4 điều kiện cố định `K` đều có khoảng tin cậy cắt `0` dù video dài gấp `8×`, trong khi mọi điều kiện tỷ lệ từ `Ret 5%` trở lên đều tụt có ý nghĩa thống kê.
- **Đối chứng trên checkpoint thứ hai (`DFlash-Bal`, ngân sách `25K`, trung bình theo neo / theo video):**
  - `VideoDetailCaption` (`N=25`): `Full = 1.310 / 1.300`, `No-Visual = 1.319 / 1.308`, **`K=256 = 1.351 / 1.340`**, **`Ret 10% = 1.388 / 1.385`**.
  - `Video-MME` (`N=100`): `Full = 1.437 / 1.430`, `No-Visual = 1.591 / 1.581`, **`K=256 = 1.604 / 1.594`**, **`Ret 10% = 1.606 / 1.594`**.
  - Giữ một lượng nhỏ cố định (`K=256`) vượt cả `Full` lẫn `No-Visual` trên `DFlash-Bal` ở cả hai bộ dữ liệu, và ngang/sát `Ret 10%` vốn phải giữ tới `~2,431` token thị giác ở `25K`.

### 2.3 Đối chứng Mật độ Khung hình (`24 khung hình nét cao` vs `48 khung hình nén thấp`, ngân sách xấp xỉ `~12K`)

Để kiểm tra xem số khung hình hay độ phân giải có gây hiệu ứng lớn tại cùng cỡ ngân sách token thị giác hay không, chúng tôi đối chiếu hiệu số `τ(24f nét cao) − τ(48f nén thấp)`:

| Điều kiện | `VideoDetailCaption` (`N=25`) [95% CI] | `Video-MME` (`N=100`) [95% CI] |
|---|---|---|
| **No-Visual** | `+0.063 [−0.045, +0.169]` (`SD=0.283`) | `−0.104 [−0.297, +0.075]` (`SD=0.952`) |
| **K=256** | `+0.065 [−0.041, +0.174]` (`SD=0.284`) | `−0.097 [−0.290, +0.083]` (`SD=0.953`) |
| **Ret 10%** | `+0.089 [−0.024, +0.206]` (`SD=0.303`) | `−0.077 [−0.268, +0.100]` (`SD=0.934`) |
| **Full** | `+0.039 [−0.056, +0.130]` (`SD=0.246`) | `−0.064 [−0.223, +0.086]` (`SD=0.786`) |

*Giới hạn bắt buộc ghi rõ:* Đây chỉ là đối chứng **ngân sách xấp xỉ** (không phải khớp chính xác tuyệt đối số token `L`): trên `VideoDetailCaption`, `0/25` video khớp tuyệt đối (nhóm `4:3` lệch `4.07%`, nhóm `16:9` lệch `15.15%`); trên `Video-MME`, `0/100` video khớp tuyệt đối (trung bình `12,151` vs `11,734` token, độ lệch tương đối trung bình `4.45%`, trung vị và lớn nhất `5.00%`). Mọi khoảng tin cậy đều cắt `0` với độ lệch chuẩn liên-video lớn do khác biệt quỹ đạo sinh giữa 24 và 48 khung hình.

---

## Phần 3 — Phát hiện 2 (Cơ chế Nhân quả): Pha loãng Attention (`Softmax Dilution`), Khuếch đại theo Chiều sâu & Tính Tổng quát sang `7B`

> **Hai giả thuyết cạnh tranh:** Khi Draft nhìn thấy quá nhiều token thị giác, `τ` sụp đổ là do *(a) nội dung giá trị thị giác (`V`) gây nhiễu*, hay do *(b) lượng lớn khóa thị giác (`K`) hút mất khối lượng softmax khỏi các token văn bản (Softmax Dilution)*?  
> **Kết luận:** **Softmax Dilution là cơ chế chi phối.** Nó khuếch đại dần qua các lớp của `DFlash`, phục hồi hoàn toàn khi phạt logit thị giác mà không xóa key, và chuyển quy mô mạnh sang **`MSD-7B`**. Ngoài ra, mô hình Draft nhiều lớp (`MSD-3B`, 5 lớp) còn cộng hưởng thêm **lan truyền pha loãng qua KV cache** — điều bằng đúng `0` ở mô hình 1 lớp (`MSD-7B`).

![Phát hiện 2 (Cơ chế nhân quả): Can thiệp KV trên DFlash 25K, đường cong phạt logit thị giác trên 2 bộ dữ liệu, và đối chứng kiến trúc MSD-3B (5 lớp) vs MSD-7B (1 lớp)](figures/fig7_r6_e2_mechanism_msd_3b_7b.png)

### 3.1 Các Phép Can thiệp KV Nhân quả trên `DFlash` (`25K`)

Để tách bạch tác động của **khóa `K` (cạnh tranh softmax)** và **giá trị `V` (nội dung hình ảnh)** tại cùng một truy vấn `Q` sau bước projection và RoPE, chúng tôi thực hiện bốn phép can thiệp có kiểm soát:

- **Đặt `V = 0` (`V=0, Full` hoặc `V=0, 10%`):** Xóa sạch thông tin hình ảnh nhưng **giữ nguyên khóa `K` trong mẫu số softmax** để cô lập thuần túy hiệu ứng pha loãng.
- **Ẩn toàn bộ thị giác (`No-Visual`):** Xóa cả `K` lẫn `V` thị giác khỏi attention.
- **Tráo đổi `V` từ video khác (`Swap-V`):** Giữ nguyên `K` thật nhưng thay nội dung `V` của một video donor khác để đo giá trị thông tin của nội dung thị giác thật ở cùng `K`.
- **Tráo đổi cả `K` lẫn `V` (`Swap-KV`):** Xoay khóa donor về đúng hệ tọa độ RoPE của video gốc để tách riêng vai trò sai lệch của `K`.

**Xác minh đẳng thức toán học trên BF16 thực:** Với cố định truy vấn `Q` tầng 1, đầu ra khi đặt `V = 0` tuân theo chính xác $o_{V=0} = (1 - p_V) \cdot o_{\text{No-Vis}}$, trong đó $p_V = \sigma(D_h)$ là tổng xác suất attention dồn vào token thị giác và $D_h$ là chênh lệch log-odds thị giác so với văn bản. Sai số lớn nhất đo được trên BF16 chỉ ở mức **`≤ 1.81e-5`** (`VideoDetailCaption`) và **`≤ 2.48e-5`** (`Video-MME`).

**Khuếch đại pha loãng qua chiều sâu ngay trong 3 lớp của `DFlash` (`Full 25K`):**

| Mô hình Draft | Bộ dữ liệu | `p_V` tầng 0 → TB 3 lớp | `D_h` tầng 0 → TB 3 lớp | Diễn giải |
|---|---|---:|---:|---|
| **`DFlash-Smatched`** | `VideoDetailCaption` | `41.4%` → **`53.6%`** | `−1.252` → **`+0.021`** | Khối lượng attention thị giác tăng **`+12.2`** điểm % |
| **`DFlash-Smatched`** | `Video-MME` | `46.6%` → **`63.7%`** | `−0.654` → **`+0.917`** | Tăng mạnh **`+17.1`** điểm % (chiếm gần 2/3 softmax!) |
| **`DFlash-Bal`** | `VideoDetailCaption` | `32.6%` → **`42.1%`** | `−1.875` → **`−0.688`** | Tăng `+9.5` điểm % (mức nền thấp hơn `Smatched`) |
| **`DFlash-Bal`** | `Video-MME` | `35.9%` → **`46.1%`** | `−1.553` → **`−0.427`** | Tăng `+10.2` điểm % |

**Bốn hiệu ứng nhân quả trên `25K` (trung bình ghép cặp theo video, 95% CI):**

| Hiệu ứng Can thiệp (`25K`) | `Smatched` (`VDC`, `N=25`) | `Smatched` (`VMME`, `N=100`) | `Bal` (`VDC`, `N=25`) | `Bal` (`VMME`, `N=100`) |
|---|---|---|---|---|
| **`No-Vis − (V=0, Full)`** *(pha loãng + lan truyền)* | `+0.319 [+0.262, +0.382]` | **`+0.489 [+0.403, +0.585]`** | `+0.176 [+0.139, +0.215]` | **`+0.234 [+0.185, +0.294]`** |
| **`Real 10% − Swap-V`** *(nội dung V thật, cùng K)* | `+0.027 [−0.004, +0.058]` | `+0.014 [−0.001, +0.028]` | **`+0.109 [+0.057, +0.157]`** | **`+0.027 [+0.007, +0.047]`** |
| **`Swap-V − (V=0, 10%)`** *(nhiễu V ngoại lai, cùng K)* | `−0.010 [−0.035, +0.013]` | **`−0.035 [−0.059, −0.013]`** | `+0.005 [−0.031, +0.042]` | `+0.004 [−0.011, +0.020]` |
| **`Swap-KV − Swap-V`** *(lệch K của donor)* | `−0.028 [−0.060, +0.002]` | `+0.009 [−0.005, +0.023]` | `−0.005 [−0.034, +0.021]` | **`−0.020 [−0.035, −0.005]`** |

*(Giá trị `τ` trung bình theo video trên `Video-MME 25K`: `DFlash-Smatched`: `Full=0.941`, `(V=0, Full)=1.099`, `No-Vis=1.588`, `Ret 10%=1.471`, `(V=0, 10%)=1.492`, `Swap-V=1.457`, `Swap-KV=1.466`. `DFlash-Bal`: `Full=1.430`, `(V=0, Full)=1.347`, `No-Vis=1.581`, `Ret 10%=1.594`, `(V=0, 10%)=1.562`, `Swap-V=1.567`, `Swap-KV=1.547`.)*

**Nhận xét:** Pha loãng softmax (`No-Vis − (V=0, Full)`) còn **lớn hơn rõ rệt trên `Video-MME`** ở cả hai checkpoint (`+0.489` và `+0.234`, `p_holm = 0.0005`). Trong khi đó, lợi ích trung bình của nội dung hình ảnh thật (`Real 10% − Swap-V`) khá nhỏ và phụ thuộc checkpoint vì phần lớn trong `240+` vị trí sinh ra không đòi hỏi nhìn hình (được giải thích đầy đủ ở Phần 4.2).

### 3.2 Bằng chứng Nhân quả Trực tiếp: Phạt Logit Thị giác (`Visual Logit Debiasing`) Không Cần Xóa Token

Nếu suy giảm thực sự đến từ việc các khóa thị giác cạnh tranh softmax quá mạnh, thì chỉ cần trừ đi một độ lệch hằng $\Delta b = -\alpha \log(K / K_0)$ (với $K_0 = 400$) vào attention logit của nhóm token thị giác trên **`Full 25K`** — trong khi **giữ nguyên toàn bộ 100% token thị giác** — `τ` phải phục hồi:

| Hệ số phạt `α` | `VideoDetailCaption`: `τ` / `p_V` / `D_h` (`No-Vis = 1.362`) | `Video-MME`: `τ` / `p_V` / `D_h` (`No-Vis = 1.593`) |
|---:|---|---|
| **`0.0` (Full gốc)** | `0.914` / `53.6%` / `+0.021` | `0.945` / `63.7%` / `+0.917` |
| **`0.5`** | `1.324` / `20.1%` / `−2.361` | `1.446` / `27.0%` / `−1.944` |
| **`1.0`** | **`1.364`** / `5.1%` / `−4.445` | `1.573` / `7.6%` / `−4.261` |
| **`1.5`** | **`1.367`** / `1.0%` / `−6.503` | **`1.596`** / `1.7%` / `−6.351` |

Trên **cả hai bộ dữ liệu**, `α = 1.5` phục hồi `τ` hoàn toàn về mức **nhỉnh hơn cả `No-Visual`** (`+0.453` trên `VideoDetailCaption`, **`+0.651`** trên `Video-MME`) mà không loại bỏ một visual key nào.

### 3.3 Kiểm chứng Chéo Kiến trúc & Quy mô: `MSD-3B (5 lớp)` vs `MSD-7B (1 lớp)` (`M=20`)

Trong `MSD` (mô hình nháp tự hồi quy có KV cache riêng), chúng tôi chạy thiết kế can thiệp `2 × 2` tách bạch **trạng thái KV cache lịch sử** (`F` = Full visual, `M` = No-Visual) và **truy vấn ở bước dự đoán hiện tại** (`F` = Full, `V0` = đặt `V=0`, `M` = No-Visual): ký hiệu `XY` có `X` là cache và `Y` là bước hiện tại (`FF, FV0, MF, FM, MM`).

| Mô hình (Số lớp) | Ngân sách (Peak VRAM) | `FF / FV0 / MF / FM / MM` | Trực tiếp `FM − FF` | Pha loãng thuần `FM − FV0` | Lan truyền cache `MM − FM` | Cache khi `Full` `MF − FF` | Tương tác 2 chiều |
|---|---|---|---:|---:|---:|---:|---:|
| **`MSD-3B` (5 lớp)** | `3K` (`8.47 GiB`) | `1.597 / 1.760 / 1.663 / 1.784 / 1.867` | **`+0.187`** `[+0.114, +0.261]` | `+0.024` `[−0.016, +0.064]` | `+0.082` `[−0.015, +0.171]` | **`+0.066`** `[+0.007, +0.117]` | `+0.016` `[−0.066, +0.108]` |
| **`MSD-3B` (5 lớp)** | `12K` (`10.67 GiB`) | `0.332 / 0.461 / 0.431 / 1.044 / 1.489` | **`+0.712`** `[+0.603, +0.808]` | **`+0.583`** `[+0.468, +0.696]` | **`+0.445`** `[+0.199, +0.735]` | **`+0.098`** `[+0.053, +0.143]` | **`+0.347`** `[+0.119, +0.618]` |
| **`MSD-7B` (1 lớp)** | `3K` (`16.70 GiB`) | `1.182 / 1.292 / 1.182 / 1.492 / 1.492` | **`+0.310`** `[+0.240, +0.380]` | **`+0.200`** `[+0.136, +0.261]` | **`≡ 0.000`** | **`≡ 0.000`** | **`≡ 0.000`** |
| **`MSD-7B` (1 lớp)** | `12K` (`18.97 GiB`) | `0.874 / 1.036 / 0.874 / 1.416 / 1.416` | **`+0.541`** `[+0.464, +0.620]` | **`+0.380`** `[+0.297, +0.455]` | **`≡ 0.000`** | **`≡ 0.000`** | **`≡ 0.000`** |

*(Tham chiếu `MSD-3B` 5 lớp trên `VideoDetailCaption 25K`, `N=10`: `FM − FF = +0.828`, `FM − FV0 = +0.815`, `MM − FM = +0.165 [−0.023, +0.314]`, tương tác 2 chiều `+0.097`.)*

**Hai phát hiện chính:**
1. **Pha loãng trực tiếp tại query chuyển quy mô mạnh sang Target `7B`:** Trên `MSD-7B`, loại bỏ visual ở bước hiện tại tăng `τ` **`+0.541` (`FM − FF`)** và **`+0.380` (`FM − FV0`)** ở `12K` (`p_holm = 0.0005`), khẳng định vấn đề không chỉ giới hạn ở mô hình nhỏ `3B`.
2. **Bất biến kiến trúc theo chiều sâu (`1 lớp` vs `5 lớp`):**
   - Ở `MSD-7B` (**1 lớp**), K/V của các token văn bản ở tầng 0 chỉ phụ thuộc trực tiếp vào hidden states từ Target nên **không tồn tại đường lan truyền qua nhiều lớp Draft**: `MM − FM ≡ 0.000` và `MF − FF ≡ 0.000` chính xác tuyệt đối trên cả **`20/20` video** ở cả `3K` và `12K`.
   - Ngược lại, ở `MSD-3B` (**5 lớp**) tại `12K`, pha loãng qua cache lịch sử **cộng hưởng siêu cộng**: `MM − FM = +0.445`, `MF − FF = +0.098`, tương tác 2 chiều **`+0.347 [+0.119, +0.618]`** — khớp nhất quán với hiện tượng `p_V` leo thang từ tầng 0 lên trung bình 3 lớp trong `DFlash` (Mục 3.1).
   - *Ranh giới tuyên bố:* Vì `MSD-7B` có `1` lớp còn `MSD-3B` có `5` lớp, sự khác biệt ở `MM − FM` phải được diễn giải là **hệ quả của chiều sâu kiến trúc (`1` lớp vs `5` lớp)**, **không** quy thuần túy cho kích thước mô hình `3B → 7B`.

---

## Phần 4 — Phát hiện 3 (Phân bổ Ngữ cảnh & Độ nhạy Thị giác): Ưu tiên Văn bản Toàn cục, nhưng Giá trị Hình ảnh Tập trung vào Top-20% Vị trí

> **Nghịch lý cần giải thích:** Nếu ưu tiên văn bản thắng áp đảo ở mức trung bình toàn bộ chuỗi, tại sao ta vẫn không nên cắt bỏ sạch hình ảnh (`No-Visual`)?  
> **Kết luận:** Vì phần lớn các token văn bản trong một câu trả lời dài không cần nhìn hình (dự đoán được từ ngữ cảnh văn bản đã chứa sẵn thông tin video từ Target). Gần như **toàn bộ lợi ích của KV thị giác thật dồn vào Top-20% vị trí nhạy hình ảnh nhất** (`d_t` cao); cắt mù quáng sẽ đánh mất đúng những token quan trọng nhất này.

![Phát hiện 3: Phân bổ ngân sách chính xác 512 token, tín hiệu thị giác ẩn trong trạng thái văn bản (K=0), và phân tầng lợi ích hình ảnh theo độ nhạy d_t](figures/fig8_r6_e3_allocation_t1_transfer.png)

### 4.1 Ba Bằng chứng Phân bổ Văn bản so với Thị giác

| Thí nghiệm | `VideoDetailCaption` (`N=25`) | `Video-MME` (`N=100`) | Ý nghĩa |
|---|---|---|---|
| **Cùng ngân sách chính xác `512` token** (`Smatched`, `25K`) | `Text-First = 1.345` (`354.8V/157.2T`), `Visual-Heavy = 1.132` (`461.2V/50.8T`), `No-Visual = 1.344` | **`Text-First = 1.578`** (neo `1.581`; `311.4V/200.6T`), **`Visual-Heavy = 1.084`** (neo `1.066`; `425.9V/86.1T`), `No-Visual = 1.588` (neo `1.593`) | Cả `6,033` vị trí neo đều khớp đúng `V + T = 512` |
| **Chênh lệch `Text-First 512 − Visual-Heavy 512`** | **`+0.214 [+0.147, +0.301]`** | **`+0.494 [+0.350, +0.673]`** (`p_holm = 0.0005`) | Mạnh **gấp `2.3×`** trên `Video-MME`; ưu tiên văn bản thắng áp đảo |
| **So với cắt sạch: `Text-First 512 − No-Visual`** | `+0.001 [−0.020, +0.023]` | **`−0.010 [−0.026, +0.006]`** | Hòa `No-Visual` → là **phát hiện phân bổ**, không phải Method đứng riêng |
| **Tín hiệu hình ảnh trong trạng thái văn bản `H[Text]`** (`DFlash-Bal`, `K=0`, `25K`) | Thật `1.308`, Không video `1.175`, Tráo video `1.155`, Khung trắng `1.142` | Thật `1.581`, Không video `1.491`, Tráo video `1.469`, Khung trắng `1.488` | Ngay cả khi Draft **không thấy visual KV**, văn bản từ Target vẫn mang tín hiệu video |
| **Hiệu số `Thật − Tráo` (cũng xem `Thật − Trắng / Không video`)** | `+0.153` (`+0.166` / `+0.133`) | **`+0.111 [+0.080, +0.143]`** (`p(μ>0) < 1e-4`; `+0.093` / `+0.090`) | Chắc chắn dương (`> 0`); kiểm định khóa trước `H0: μ ≤ +0.10` cho `p_holm = 0.381` |
| **Ưu tiên văn bản gần nhất** (`DFlash-Bal`, `25K`) | **`Recent 32 − Uniform 32 = +0.086 [+0.035, +0.137]`** | *(chỉ chạy trên `VideoDetailCaption`)* | Token văn bản ngay trước vị trí dự đoán có giá trị cao nhất |

### 4.2 Phân tầng Đuôi nặng theo Độ nhạy Thị giác của từng Token ($d_t$)

Chúng tôi đo mức độ Target model thực sự cần nhìn đúng video để dự đoán token kế tiếp $y_t$:

$d_t = \log p_{\text{Target}}(y_t \mid V_{\text{thật}}, y_{<t}) - \log p_{\text{Target}}(y_t \mid V_{\text{tráo}}, y_{<t})$

Phân bố $d_t$ có **đuôi phải rất nặng** (phần lớn token gần như không đổi khi tráo video):
- **`VideoDetailCaption` (`1,390` vị trí):** `d_t` tại vị trí đầu `[P10..P90] = [−0.196, −0.034, +0.020, +0.364, +1.307]`, **`P80 = +0.521`** *(trung bình 15 token `[P10..P90] = [−0.004, +0.066, +0.210, +0.483, +0.936]`)*.
- **`Video-MME` (`6,033` vị trí):** `d_t` tại vị trí đầu `[P10..P90] = [−0.176, −0.031, +0.012, +0.256, +1.130]`, **`P80 = +0.394`** *(trung bình 15 token `[P10..P90] = [−0.026, +0.022, +0.149, +0.443, +0.981]`)*.

Khi chia đôi thành **Top-20% vị trí nhạy hình ảnh nhất** (`d_t ≥ P80`) so với **80% vị trí còn lại**, lợi ích của KV thị giác thật (`Real 10% − Swap-V`, `25K`) tách biệt rất sắc nét:

| Mô hình Draft | `VDC` Top-20% (`n=278`) | `VDC` Bot-80% (`n=1,112`) | `Video-MME` Top-20% (`n=1,207`) | `Video-MME` Bot-80% (`n=4,826`) |
|---|---|---|---|---|
| **`DFlash-Bal`** | **`+0.198 [+0.109, +0.289]`** | `+0.087 [+0.033, +0.137]` | **`+0.108 [+0.062, +0.154]`** | **`+0.006 [−0.012, +0.025]`** |
| **`DFlash-Smatched`** | **`+0.112 [+0.038, +0.187]`** | `+0.016 [−0.028, +0.061]` | **`+0.077 [+0.040, +0.114]`** | **`−0.002 [−0.018, +0.013]`** |

Trên **`Video-MME`**, lợi ích ở 80% vị trí còn lại **sụp xuống đúng `0`** (`+0.006` trên `Bal`, `−0.002` trên `Smatched`), còn toàn bộ hiệu quả dồn về Top-20% nhạy hình ảnh — lặp lại chính xác quy luật trên `VideoDetailCaption`.

---

## Phần 5 — Phát hiện 4 (Triển khai Hệ thống): Hiệu năng Thực tế trên GPU & Bảo toàn Độ chính xác Benchmark

> **Câu hỏi triển khai:** Khi chạy thực tế end-to-end trên GPU đơn `RTX 3090` (FlashAttention, cây dự đoán 63 nút), những phát hiện trên đem lại tốc độ và tiết kiệm bộ nhớ thực sự ra sao? Độ chính xác trên benchmark chuẩn có được bảo toàn không?  
> **Kết luận:** Giữ `K` nhỏ tăng tốc từ **`1.06–1.22× → 1.53–1.58×`** so với `AR`, giảm **`75–78×`** băng thông đọc Draft KV, và bảo toàn **`100%` đáp án lẫn độ chính xác trắc nghiệm chính thức (`56.0%`) trên `Video-MME`**. Điểm nghẽn lớn nhất hiện tại là bước kiểm chứng của Target (**`85.4–88.6%`** thời gian giải mã).

![Phát hiện 4 (Triển khai trên RTX 3090, FlashAttention): Bảo toàn 100% độ chính xác Video-MME MCQ, độ trễ sinh chuỗi dài, và đường hòa vốn cần đạt để tăng tốc thêm ≥5%](figures/fig9_r6_e6_deployment_dual_protocol.png)

### 5.1 Bảng 1 — Kinh tế Phần cứng khi Sinh Chuỗi Dài (`~240` token, `25K` visual tokens, `RTX 3090` độc quyền, `DFlash-Smatched`)

| Bộ dữ liệu | Chiến lược | `ms/tok` | Speedup | `τ_eff` | `ms/vòng` | Verify% | Draft% | Compact% | KV Read (MiB) | KV Res (MiB) | Peak VRAM (GiB) | Exact Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`VDC`** (`N=10`, 3 lặp) | AR (chuẩn) | `17.00` | `1.00×` | — | — | — | — | — | — | — | — | `1.000` |
| **`VDC`** | Full | `13.92` | `1.22×` | `2.805` | `38.93` | `86.1%` | `9.8%` | `2.3%` | `6,484.9` | `72.71` | `14.78` | `0.100` |
| **`VDC`** | Text-First 512 | `11.67` | `1.46×` | `3.320` | `39.19` | `85.3%` | `6.9%` | `2.3%` | `114.3` | `2.23` | `14.78` | `0.100` |
| **`VDC`** | Ret 10% | `11.38` | `1.49×` | `3.280` | `39.32` | `85.1%` | `6.9%` | `2.3%` | `567.8` | `8.02` | `14.78` | `0.000` |
| **`VDC`** | No-Visual | `11.21` | `1.52×` | `3.400` | `38.85` | `86.2%` | `6.8%` | `2.3%` | `35.6` | `0.85` | `14.78` | `0.000` |
| **`VDC`** | K=256 | `11.15` | `1.52×` | `3.413` | `39.42` | `84.9%` | `6.7%` | `2.3%` | `89.0` | `1.58` | `14.78` | `0.000` |
| **`VDC`** | **`Ret 1%`** | **`11.08`** | **`1.53×`** | **`3.413`** | **`39.17`** | **`85.4%`** | **`6.7%`** | **`2.3%`** | **`86.5`** | **`1.56`** | `14.78` | `0.100` |
| **`VMME`** (`M=20`) | AR (chuẩn) | `16.95` | `1.00×` | `1.000` | — | — | — | — | — | — | — | `1.000` |
| **`VMME`** | Full | `15.92` | `1.06×` | `2.569` | `38.89` | `86.0%` | `9.7%` | `2.3%` | `6,869.3` | `71.97` | `14.24` | `0.100` |
| **`VMME`** | Ret 1% | `10.80` | `1.57×` | `3.513` | `37.70` | `88.6%` | `7.0%` | `2.4%` | `87.9` | `1.63` | `14.24` | `0.150` |
| **`VMME`** | K=256 | `10.80` | `1.57×` | `3.533` | `37.70` | `88.6%` | `7.0%` | `2.4%` | `91.2` | `1.68` | `14.24` | `0.100` |
| **`VMME`** | Text-First 512 | `10.75` | **`1.58×`** | `3.625` | `37.81` | `88.3%` | `7.2%` | `2.4%` | `101.3` | `2.18` | `14.24` | `0.100` |
| **`VMME`** | **`No-Visual`** | **`10.71`** | **`1.58×`** | **`3.626`** | **`37.74`** | **`88.6%`** | **`7.0%`** | **`2.4%`** | **`41.6`** | **`0.94`** | `14.24` | `0.050` |

- **Bằng chứng đa-checkpoint chống lại `No-Visual` mặc định:** Trên `DFlash-Bal` (`VideoDetailCaption`, `25K`, `N=10`), kết quả **đảo ngược hoàn toàn**: `Full` (`11.62 ms/tok`, `τ_eff = 3.373`) **nhanh hơn** `No-Visual` (`11.76 ms/tok`, `τ_eff = 3.223`). Điều này khẳng định cắt sạch hình ảnh không an toàn làm chiến lược mặc định.
- **Lưu lượng bộ nhớ vs Peak VRAM:** Từ `Full` xuống `Ret 1%`, lưu lượng đọc Draft KV giảm **`75.0×`** (`VDC`: `6,484.9 → 86.5 MiB`) và **`78.1×`** (`Video-MME`: `6,869.3 → 87.9 MiB`); bộ nhớ Draft KV thường trú giảm **`46.6× / 44.2×`**. Tuy nhiên, **Peak VRAM toàn cục giữ nguyên** (`14.78 / 14.24 GiB`) vì trọng số mô hình và Target KV cache (`~866–874 MiB`) chiếm ưu thế. *(Thời gian xây cây `0.9–1.0%`, xây mask `0.3%`, Prefill `7.50–7.57 s` trên `Video-MME`.)*
- **Đường hòa vốn triển khai** (mức `τ_eff` tối thiểu để nhanh hơn baseline nhanh nhất thêm **`≥ 5%`**: $\tau \ge (\tau_{\text{base}}/0.95)\times(1+\text{overhead})$):

| Phụ phí mỗi vòng | `VDC` vs `Ret 1%` (`τ_base = 3.413`) | `Video-MME` vs `No-Visual` (`τ_base = 3.626`) | `Δτ` cần tăng thêm trên `Video-MME` |
|---:|---:|---:|---:|
| **`0%`** | `3.593` (`+0.180`) | **`3.817`** | **`+0.191`** |
| **`5%`** | `3.772` (`+0.359`) | **`4.008`** | **`+0.382`** |
| **`10%`** | `3.952` (`+0.539`) | **`4.199`** | **`+0.573`** |
| **`20%`** | `4.311` (`+0.898`) | **`4.580`** | **`+0.954`** |

### 5.2 Bảng 2 — Bảo toàn Độ chính xác `Video-MME` Trắc nghiệm & Giải thích Sai lệch BF16 Chuỗi dài

| Chiến lược (Trắc nghiệm chuẩn, `N=100`, `RTX 3090`) | Accuracy Chung | Trung bình (`N=50`) | Dài (`N=50`) | Khớp đáp án với AR | Khớp token tuyệt đối | Prefill (s) | `ms/tok` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **AR (chuẩn)** | **`56.0%`** | `64.0%` | `48.0%` | `100.0%` | `100.0%` | `7.54` | `9.13` |
| **Full** | **`56.0%`** | `64.0%` | `48.0%` | **`100.0%`** | **`100.0%`** | `7.61` | `31.20` |
| **K=256** | **`56.0%`** | `64.0%` | `48.0%` | **`100.0%`** | **`100.0%`** | `7.62` | `19.37` |
| **Ret 1%** | **`56.0%`** | `64.0%` | `48.0%` | **`100.0%`** | **`100.0%`** | `7.55` | `19.37` |

- **Trên trắc nghiệm chuẩn (`1–2` token):** Mọi cấu hình đều đạt **`100.0%` khớp tuyệt đối token và đáp án**, bảo toàn nguyên vẹn **`56.0%`** độ chính xác. *(Chú ý: `ms/tok` của speculative decoding cao hơn `AR` khi chỉ sinh 1–2 token vì vẫn phải trả phí cố định 1 vòng draft/verify; lợi ích tăng tốc thể hiện rõ ở sinh chuỗi dài `~240` token với mức **`1.57–1.58×`**.)*
- **Tại sao `Exact Parity` ở chuỗi dài `~240` token chỉ ở mức `0.050–0.150`?** Trong Bảng 1, cột `Exact Parity` tính theo trọng số video (`0.050–0.150`); nếu tính theo từng lượt chạy (`40` lượt/chiến lược) là `Full = 0.050` (trung vị vị trí lệch đầu tiên `23.5`), `K=256 = 0.050` (`56.0`), `No-Visual = 0.075` (`39.0`), `Text-First 512 = 0.100` (`78.0`), `Ret 1% = 0.125` (`56.0`). Phép chẩn đoán chỉ chạy Target model đã loại trừ hoàn toàn lỗi mask hay RoPE: nguyên nhân gốc là **sai số làm tròn `BF16` (`~0.125–0.25`) giữa phép nhân vector–ma trận (`q=1` ở `AR`) và ma trận–ma trận (`q=16/64` ở Verify)** tại `2–11` vị trí hòa điểm có biên độ logit sát nhau (`margin < 0.10`). *(Chuỗi sinh tự do dài `~240` token không phải là thước đo accuracy chính thức của `Video-MME`.)*

---

## Phần 6 — Các Hướng Đã Loại trừ (Phụ lục), Kiểm định Thống kê & Ranh giới Tuyên bố

### 6.1 Ba Hướng Đã Kiểm chứng và Loại khỏi Thiết kế Chính (đưa vào Phụ lục)

- **Tương tác hình dạng cây × ngữ cảnh thị giác đảo dấu theo checkpoint (bỏ nhánh vẽ lại nháp có điều kiện):** Hiệu số tương tác trên `DFlash-Smatched` dương (**`+0.183 [+0.104, +0.266]`**), nhưng trên `DFlash-Bal` lại **đảo dấu âm (`−0.174 [−0.291, −0.069]`)** — do `Bal` còn khai thác được thông tin từ KV thị giác thật.
- **Chọn/nén token thị giác tĩnh (`L18 Attention Top-256` & `MeanPool 256`):** Tại `K = 256`, cả hai đều **thua chọn tĩnh đơn giản (`Static256`)** lần lượt `−0.005 / −0.025` và `−0.012 / −0.027`, và còn gây hại nặng nhất ở đúng Top-20% vị trí nhạy hình ảnh (`−0.078 / −0.083`).
- **Bộ định tuyến động chọn hình dạng cây dự đoán:** Mức trần lý thuyết (oracle 4 cây) chỉ đạt `+0.116`; bộ định tuyến ngoài mẫu (OOF router) cho **`−0.006 [−0.016, +0.004]`** khi ra quyết định trước bước draft và `−0.004` trước bước verify. Cây mặc định `(12, 15)` đã sát biên trên.

### 6.2 Tổng hợp Kiểm định Giả thuyết Khóa trước trên `Video-MME` (Holm-Bonferroni `α = 0.05`)

| Giả thuyết Khóa trước | Phát hiện | Ước lượng chính [95% CI] | Ngưỡng kiểm định | `p_raw` | `p_holm` | Bác bỏ `H0` |
|---|---|---|---|---:|---:|---|
| Pha loãng trên `DFlash-Smatched 25K` (`No-Vis − V=0`) | 2 | **`+0.489 [+0.403, +0.585]`** | `≥ +0.10` | `9.999e-05` | **`0.0005`** | **Có** |
| Pha loãng trực tiếp trên `MSD-7B 1L 12K` (`FM−FF / FM−FV0`) | 2 | **`+0.541 / +0.380`** | cả hai `≥ +0.10` | `9.999e-05` | **`0.0005`** | **Có** |
| Ưu tiên văn bản cùng ngân sách `512` (`Text-First − Visual-Heavy`) | 3 | **`+0.494 [+0.350, +0.673]`** | `≥ +0.05` | `9.999e-05` | **`0.0005`** | **Có** |
| Tín hiệu video trong `H[Text]` khi `K=0` (`Thật − Tráo`) | 3 | **`+0.111 [+0.080, +0.143]`** | `≥ +0.10` | `0.2476` | `0.3808` | Chưa *(ngưỡng chặt)* |
| LOBO quần thể `Δτ`: `MAE(log K) / MAE(r%)` *(trên `τ`: `0.345`)* | 1 | **`0.385 [0.152, 1.885]`** | `≤ 0.80` | `0.1904` | `0.3808` | Chưa *(đuôi spline)* |

*Đọc trung thực 2 giả thuyết chưa vượt `p_holm < 0.05`:* (1) Với `H[Text]`, xác suất hiệu ứng dương `p(μ > 0) = 9.999e-05` (cận dưới CI là `+0.080`), nhưng ngưỡng khóa trước cực chặt `H0: μ ≤ +0.10` cần cỡ mẫu lớn hơn do `SE ≈ 0.016`. (2) Với LOBO trên `Δτ`, ước lượng điểm `0.385` tốt hơn ngưỡng `0.80` hơn `2×`, nhưng ngoại suy spline trên chỉ 3 mức độ dài sinh đuôi phải rộng; bằng chứng trực tiếp không dùng spline ở Mục 2.2 (`+0.058 [+0.027, +0.092]`) đã tách hoàn toàn khỏi `0`.

### 6.3 Ranh giới Tuyên bố khi Viết Paper

| Được phép khẳng định | Cần tránh / Không tuyên bố |
|---|---|
| `τ` suy giảm theo số token thị giác tuyệt đối `K` (LOBO `0.695` VDC, `0.345/0.385` Video-MME; độ trôi ghép cặp `K=64..2,048` cắt `0` vs `Ret 5%..Full` âm) | Không tuyên bố kiểm định bootstrap spline 3 mức độ dài đã đạt `p_holm < 0.05` |
| Softmax dilution chuyển giao sang `Video-MME` (`+0.489`) và `MSD-7B` (`+0.541 / +0.380`); phạt logit hồi phục vượt `No-Visual` mà không xóa key | Không quy toàn bộ khác biệt lan truyền cache (`MSD-3B 5L +0.445` vs `MSD-7B 1L ≡ 0`) cho quy mô `3B → 7B` (có khác biệt chiều sâu `1` vs `5` lớp) |
| Trong ngân sách `512` token, ưu tiên văn bản thắng áp đảo (`+0.214` / `+0.494`); lợi ích thị giác thật tập trung ở Top-20% `d_t` | Không gọi đối chứng `24f vs 48f` là `iso-L` chính xác; không coi `Text-First 512` là method mới; không gọi `Thật − Tráo` ở `K=0` là grounding tuyệt đối |
| Bảo toàn `56.0%` trắc nghiệm chính thức `Video-MME` (`100%` khớp đáp án); sinh chuỗi dài tăng tốc `1.53× / 1.58×`, Verify chiếm `85.4–88.6%` | Không tuyên bố "bit-exact lossless" ở `BF16` cho chuỗi dài `~240` token; không báo cáo kết quả sinh tự do chuỗi dài như accuracy chính thức của `Video-MME` |

### 6.4 Giới hạn Phạm vi Thực nghiệm

1. **Phát hiện 1:** Quét đầy đủ 30 điều kiện (`3K/12K/25K`) thực hiện trên `DFlash-Smatched`; `DFlash-Bal` hiện mới đo đối chứng ở `25K` (`No-Visual`, `K=256`, `Ret 10%`, `Full`).
2. **Phát hiện 2:** Đối chứng `MSD-7B (1 lớp)` vs `MSD-3B (5 lớp)` tồn tại khác biệt chiều sâu; đường cong phạt logit thị giác hiện mới quét trên `DFlash-Smatched` (chưa quét `α` trên `DFlash-Bal`).
3. **Phát hiện 3:** Thí nghiệm ưu tiên văn bản gần nhất (`Recent 32 − Uniform 32`) chỉ đo trên `VideoDetailCaption`; thí nghiệm ngân sách `512` chạy trên `Smatched`, thí nghiệm `H[Text]` chạy trên `Bal`.
4. **Phát hiện 4:** Đo độ trễ thực tế chuỗi dài trên `Video-MME` mới đo ở `3B / batch=1 / RTX 3090` (chưa đo độ trễ cuối-tới-cuối trên `DFlash-Bal`, mô hình `7B`, hay GPU `A100/H100`).

---

## Phần 7 — Định hướng Thiết kế Phương pháp (Method) & Câu hỏi Thảo luận Nhóm

### 7.1 Bốn Ràng buộc Thiết kế Rút ra Trực tiếp từ Thực nghiệm

1. **Chặn theo `K` tuyệt đối hoặc hiệu chỉnh theo `log(K / K_0)`:** Tuyệt đối không dùng tỷ lệ giữ `r%` cố định khi video có thể kéo dài lên `25K+` token.
2. **Không cắt sạch hình ảnh (`No-Visual`) làm mặc định:** Chiến lược này thua `Ret 10%` và `K=256` trên `DFlash-Bal` ở cả đo lường ngoại tuyến lẫn tốc độ thực (`11.76 > 11.62 ms/tok`), đồng thời làm mất toàn bộ lợi ích ở Top-20% vị trí nhạy thị giác (`d_t`).
3. **Nhắm đúng nút thắt `Target Verify` (`85.4–88.6%`) và độ sâu nháp `2–5`:** Mỗi `5%` phụ phí mỗi vòng đòi hỏi tăng thêm `~+0.19` `τ_eff` chỉ để hòa vốn. Đồng thời, độ chính xác có điều kiện của mô hình nháp tụt mạnh từ `76.2% → 41.9%` khi đi sâu từ bước 2 đến bước 5 — đây là dư địa lớn nhất để cải thiện `τ`.
4. **Không quay lại hai nhánh đã cho kết quả âm sạch:** Chọn/nén token tĩnh (`L18 Attention Top-256`, `MeanPool 256`) và định tuyến động hình dạng cây dự đoán.

### 7.2 Ba Phương án Thiết kế Phương pháp Ứng viên

| Phương án | Ý tưởng cốt lõi | Ưu điểm nổi bật | Rủi ro / Thách thức | Khả năng vượt đường hòa vốn (`τ ≥ 3.82`) |
|---|---|---|---|---|
| **A · Điều khiển suy luận không cần huấn luyện lại** | Giữ `K` nhỏ tuyệt đối (`K ≈ 128–256`) + phạt logit thị giác `−α log(K/K_0)` (hoặc đóng/mở nhẹ theo tín hiệu nhạy thị giác) | `0` chi phí train; gắn ngay cho **`DFlash` + `MSD`, `3B` + `7B`**; bảo vệ Top-20% `d_t`; phụ phí `0–2%` | Khó vượt xa `Ret 1% / No-Visual` thêm `≥ 5%` chỉ trên `Smatched 3B` vì `Full + phạt logit` mới đạt `1.596` vs `No-Visual 1.593` | Mạnh về **tính phổ quát đa-checkpoint / đa-kiến trúc** |
| **B · Huấn luyện Draft bất biến với độ dài thị giác** | Fine-tune Draft có hiệu chỉnh prior `−α log(K/K_0)`, trộn đa độ dài video `3K–25K`, ưu tiên ngữ cảnh văn bản gần và tăng cường độ sâu bước `2–5` | Xử lý tận gốc hiện tượng `p_V` tăng qua tầng và cải thiện độ chính xác bước `2–5` (`76% → 42%`); **`0%` phụ phí khi chạy** | Tốn GPU huấn luyện; phải chứng minh không giảm tốc ở video ngắn `3K` và giữ `100%` khớp MCQ | **Cơ hội cao nhất** để vượt hẳn `τ ≥ 3.82` (nhanh hơn `≥ 5–10%`) |
| **C · Kết hợp (Plug-in + Tinh chỉnh nhẹ)** | Dùng phạt logit + chặn `K` nhỏ ở inference (giữ zero-shot cho `Bal`/`7B`) kết hợp tinh chỉnh nhẹ/adapter trên Draft `3B` | Vừa giữ được câu chuyện tổng quát, vừa tạo cú hích tốc độ thực rõ rệt trên benchmark chính | Hai thành phần → cần ablation sạch tách đóng góp từng phần | Cân bằng giữa **tính tổng quát** và **tốc độ hệ thống** |

### 7.3 Bốn Câu hỏi Cần Nhóm Đồng tác giả Chốt Trước khi Bắt đầu Thiết kế Method

1. **Định vị đóng góp chính của paper:** Nhắm hướng **plug-in không cần huấn luyện lại** (Phương án A, nhấn mạnh tính phổ quát trên `DFlash`, `MSD`, `3B`, `7B`) hay hướng **huấn luyện Draft mới** (Phương án B/C, nhắm vượt rõ rệt tốc độ `ms/token` của baseline mạnh nhất)?
2. **Thước đo thắng chính (Primary Win Metric):** Đánh giá thắng trên **riêng `DFlash-Smatched 3B`** (biên độ rất chật trước `Ret 1% / No-Visual`), hay trên **trung bình & trường hợp xấu nhất qua `Smatched + Bal + MSD-3B/7B`** (kèm tiêu chí bảo toàn Top-20% vị trí nhạy hình ảnh)?
3. **Phạm vi đo hệ thống bổ sung cho bảng Method:** Có cần bổ sung độ trễ thực tế cho **`DFlash-Bal` trên `Video-MME`**, mô hình **`7B`**, hoặc một GPU thứ hai (`A100/H100`) khi chạy đánh giá Method không?
4. **Cấu trúc Phụ lục (Appendix):** Giữ đầy đủ cả 3 mục phụ đã loại trừ (*đảo dấu tương tác cây*, *nén/chọn token tĩnh*, *định tuyến cây động*) trong Appendix để phòng thủ reviewer, hay rút gọn bớt?

---

## Phụ lục Tra cứu Nhanh — Đối chiếu Ký hiệu Nội bộ & Tệp Dữ liệu Gốc

*(Dành riêng cho các thành viên trực tiếp tái lập hoặc kiểm tra mã nguồn và dữ liệu gốc; người đọc bên ngoài có thể bỏ qua bảng này.)*

| Mục trong báo cáo | Ký hiệu nội bộ | Tệp dữ liệu / Báo cáo chi tiết |
|---|---|---|
| Phát hiện 1 (Quy luật `K` & `24f vs 48f`) | `E1`, `A1b`, `H1`, `13K_C` | [`report_tables_r5_r6_final.json`](report_tables_r5_r6_final.json) · [`scorecard_r6_holm005.json`](../../results/final_v22_r6/scorecard_r6_holm005.json) |
| Phát hiện 2 (Dilution, Debiasing, `MSD-3B/7B`) | `E2`, `A2-D`, `X7`, `H2a`, `H2b` | [`report_tables_r5_r6_final.json`](report_tables_r5_r6_final.json) · [`scorecard_r6_holm005.json`](../../results/final_v22_r6/scorecard_r6_holm005.json) |
| Phát hiện 3 (Phân bổ `512`, `H[Text]`, `d_t`) | `E3`, `A3`, `A4`, `A5`, `T1`, `H3a`, `H3b` | [`report_tables_r5_r6_final.json`](report_tables_r5_r6_final.json) · [`scorecard_r6_holm005.json`](../../results/final_v22_r6/scorecard_r6_holm005.json) |
| Phát hiện 4 (Triển khai RTX 3090 & Dual-Protocol) | `E6`, `G63`, `Stream 1/2`, `vdflash_fa` | [`table2_transfer_limits.md`](../../results/final_v22_r6/table2_transfer_limits.md) · [`parity_bf16_diagnosis.json`](../../results/final_v22_r5/parity_bf16_diagnosis.json) |
| 3 mục Phụ lục đã loại trừ | `E5`, `E4`, `E7` (`R5` Decision Gate) | [`Bao_cao_Toan_dien_Insights_R5_Decision_Gate.md`](Bao_cao_Toan_dien_Insights_R5_Decision_Gate.md) |
