# Thiết Kế Không Gian Model & Đề Xuất Method Cho Long-Video VLM Speculative Decoding

> **Tài liệu Phần 2 (Nối tiếp Phần 1):** Tài liệu này tiếp nối trực tiếp báo cáo phân tích hiện tượng và 7 hiệu ứng thực nghiệm tại [Phần 1 · Tổng hợp Hiệu ứng & Hướng Propose](../Tong_hop_Hieu_ung_va_Huong_Propose_LongVideo_20261217/README.md) ([PDF Phần 1](../Tong_hop_Hieu_ung_va_Huong_Propose_LongVideo_20261217/Bao_cao_Hieu_ung_va_Huong_Propose_LongVideo.pdf)).  
> **Mục tiêu:** Chưa khóa cứng sớm vào một mô hình duy nhất; thay vào đó, chuyển hóa chính xác **3 Trục lập luận từ Phần 1** thành **4 tầng thiết kế kiến trúc**, **9 tùy chọn cơ chế kèm công thức & điểm cắm codebase**, **3 Hệ thống Ứng viên** để lựa chọn hướng bài báo, và **Cây quyết định thực nghiệm Rung 0 → Rung 2** tốn chưa tới 1 ngày GPU trước khi huấn luyện quy mô lớn.

---

## Tóm Tắt Điều Hành & Bản Đồ 4 Tầng Thiết Kế

Phần 1 đã chứng minh 7 hiệu ứng thực nghiệm hội tụ về đúng **3 Trục lập luận** — và mỗi trục đặt ra những ràng buộc thiết kế cực kỳ cụ thể đối với bất kỳ kiến trúc Long-Video VLM Speculative Decoding nào:

1. **Trục 1 (Cơ chế sụp đổ `K = r · L` & `Zero-Key Sink`) → Tầng 1 (`Visual Attention & Quy mô KV`):** Mọi cơ chế tỉa theo `%` đều tất yếu sụp ở `50K–100K` tokens. Kiến trúc mới **bắt buộc** giữ tổng đóng góp visual vào mẫu số Softmax ở mức hằng số `O(1)` theo độ dài video `L` — thông qua **`O(1)` Latent Bottleneck (`K_const ≤ 64–128`)**, **Decoupled Cross-Attention**, hoặc **Log-Count Softmax Debiasing**.
2. **Trục 2 (Kênh `H[T] >> H[V]` & Phổ `Diffuse L18`) → Tầng 2 (`Conditioning & Nén`):** Phải giữ **`100%` lịch sử `H[T]`** (ưu tiên các tầng sâu `[26..34]`), và thay mọi bộ chọn cứng Top-K (`M0–M5`) bằng **Global Compression / Pooling toàn cục** trên đặc trưng thị giác tầng giữa (`L13–L21`).
3. **Trục 3 (Kinh tế `Verify = 88%` decode, Trần `3.39 vs 3.92+` & Phi dừng `Anchor/Margin`) → Tầng 3 & 4 (`Drafting, Loss & Runtime Tree`):** Tăng `τ_eff` để cắt số vòng `Verify` mang lại đòn bẩy tốc độ gấp ~8× nén `Draft`. Cần vượt trần độc lập biên của 1-pass Diffusion bằng **2-Stage Conditioned Parallel Tree + Tree-Native Loss**, kết hợp **Margin-Adaptive Tree Shaping (`0` tham số)** khai thác biến thiên `5.4×` của độ bất định Target.

![M0 · Ánh xạ từ 3 Trục lập luận sang 4 Tầng thiết kế và Anti-Patterns](figures/M0_3axes_to_4layers_design_blueprint.png)

## Mục Lục Nhanh

<div class="toc-wrap">

| Phần | Chủ đề trọng tâm | Hình & Bảng chính |
|---|---|---|
| **[Phần 1 · Tầng 1 (Từ Trục 1)](#phần-1--tầng-1-thiết-kế-visual-attention--quy-mô-kv-o1-từ-trục-1)** | Phá bẫy `K_crit` & `Zero-Key Sink`: 3 cơ chế (`1A` Bottleneck, `1B` Decoupled Cross-Attn, `1C` Log-Count Bias) + Bảng scaling KV tới `100K` | `M1` · Bảng 1.1, 1.2 · `kv_scaling_400_to_100k.csv` |
| **[Phần 2 · Tầng 2 (Từ Trục 2)](#phần-2--tầng-2-thiết-kế-conditioning-bất-đối-xứng--nén-toàn-cục-từ-trục-2)** | Kiến trúc `Modality-Asymmetric Taps` (`100% H[T]` tầng cao + `L13–21` Global Pooling) & `Text-State Visual Distillation` | `M2` · Bảng 2.1 |
| **[Phần 3 · Tầng 3 (Từ Trục 3a)](#phần-3--tầng-3-thiết-kế-bộ-sinh-2-stage-conditioned-tree--tree-native-loss-từ-trục-3)** | Phá trần factorized `3.39 → 4.0+`: thuật toán 2-Stage song song theo lô + Hàm mất mát Tree-Native + Biên Pareto L4 | `M3` · Bảng 3.1 |
| **[Phần 4 · Tầng 4 (Từ Trục 3b)](#phần-4--tầng-4-thiết-kế-runtime-margin-adaptive-tree--flashverify-từ-trục-3)** | `Margin-Adaptive Tree Shaping (0 param)`, mô hình lãi ròng khi đánh đổi `+6 ms Draft` lấy `+0.7 τ`, và hợp đồng đánh giá vượt Amdahl | `M4` · Bảng 4.1 |
| **[Phần 5 · Chốt Ứng Viên & Cây Quyết Định](#phần-5--so-sánh-3-hệ-thống-ứng-viên--cây-quyết-định-rung-0--rung-2)** | Chọn giữa `Ứng viên 1 (Constant-Vis)`, `Ứng viên 2 (CondTree-Diff)` hay `Ứng viên 3 (LongV-Spec)` + Cổng Go/No-Go `<1` ngày GPU | `M5`, `M6` · Bảng 5.1, 5.2 · `candidate_systems_comparison.csv`, `rung0_to_rung2_decision_gates.csv` |

</div>

---

## Phần 1 · Tầng 1: Thiết Kế Visual Attention & Quy Mô KV `O(1)` (Từ Trục 1)

### 1.1. Nguyên tắc bất biến & Những hướng đã bị loại
Phần 1 chỉ ra định luật sụp đổ phụ thuộc **tổng số visual keys `K = r · L`** (`Sparrow: 13K Full == 25K Ret50 = 2.358`; `MSD-d5: 13K Full = 1.437 ≈ 25K Ret50 = 1.442`) và ngay cả vector `= 0` vẫn hút `73%–87%` attention mass. Do đó:
- **Loại bỏ vĩnh viễn:** mọi phương án tỉa theo tỷ lệ `%` (`Ret-10%`, `SpecVLM`) vì ở `L = 100K`, `10%` vẫn tạo ra **`10,000` keys** (đã vượt xa `K_crit ≈ 250–3,000`).
- **Yêu cầu kiến trúc:** Hoặc **khóa cứng số lượng visual keys `K_const ≪ K_crit`**, hoặc **tách mẫu số Softmax của visual khỏi text**, hoặc **khử thiên lệch số lượng key trực tiếp trong logits Softmax**.

### 1.2. Ba tùy chọn thiết kế cụ thể cho Tầng 1

| Tùy chọn | Công thức / Cấu trúc toán học | Chi phí KV & Compute theo `L` | Độ khó & Chi phí train | Điểm tích hợp trong repo |
|---|---|---|---|---|
| **1A · Constant-Budget `O(1)` Visual Bottleneck** | Dùng `K_const ∈ {64, 128}` learnable queries `Q_lat` (Perceiver / 1-layer Cross-Attn) hoặc Adaptive Spatio-Temporal Pooling nén `H[V] ∈ R^(L×d)` thành `M_vis ∈ R^(K_const×d)`. **Không gán tọa độ 25K M-RoPE** cho `M_vis` (chỉ dùng 1D slot embedding cố định). | **KV = `O(1)` (`0.9 MiB` mãi mãi)**<br>Draft Forward = `O(1)` | Nhẹ (train pooler + post-train drafter ~300–1,000 steps) | `DFlashDraftModel` trong [`dflash.py`](../../src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py) |
| **1B · Decoupled Visual Cross-Attention** | Tách mỗi tầng Drafter thành 2 phép attention nối tiếp:<br>1) `h' = h + SelfAttn(h, KV_text)` (mẫu số `Z_text` **sạch 100%**)<br>2) `h'' = h' + tanh(α) · CrossAttn(h', KV_vis)` (mẫu số `Z_vis` riêng, khởi tạo `α = 0` giống Flamingo). | `KV_vis` có thể giữ `O(L)` hoặc ghép `1A` thành `O(1)`; **không bao giờ cướp mass khỏi `Z_text`** | Trung bình (thêm block Cross-Attn ở các tầng Draft) | `Qwen3DFlashDecoderLayer` trong [`dflash.py`](../../src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py) |
| **1C · Log-Count Softmax Debiasing** | Giữ nguyên kiến trúc Attention hiện có, nhưng trừ một độ lệch logarit vào attention logits của các visual keys `i ∈ V`:<br>`s'_i = s_i − α · log(max(K, K_0) / K_0)` với `K_0 ≈ 400`, `α ∈ [0.8, 1.2]`. | **0 thay đổi kiến trúc**; tổng trọng số visual `∑ exp(s'_i)` được chuẩn hóa về đúng mức video `K_0 = 400` | **`0` train** (Training-Free hoặc học 1 scalar `α` mỗi head) | `Qwen3DFlashAttention` trong [`dflash.py`](../../src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py) & [`msd.py`](../../src/train_Dflash_SpecForge/specforge/modeling/draft/msd.py) |

### 1.3. Đối chiếu Quy mô Draft KV Cache từ `400 → 100,000` tokens (`Qwen2.5-VL-3B`, `bf16`)

| Độ dài Video `L` | `Sparrow Full` (1L, 16KV MHA) | `MSD-d5 Full` (5L, 2KV) | `DFlash Full` (3L, 2KV) | `DFlash Ret-10%` (MiB / số keys) | **`O(1)` Bottleneck `K=128`** (3L) | **`O(1)` Bottleneck `K=64`** (3L) |
|---:|---:|---:|---:|---|---:|---:|
| **`400`** | `4.53 MiB` | `2.83 MiB` | `1.70 MiB` | `0.64 MiB` (`40` keys) | `0.90 MiB` | `0.71 MiB` |
| **`3,000`** | `24.84 MiB` | `15.53 MiB` | `9.32 MiB` | `1.41 MiB` (`300` keys) | `0.90 MiB` | `0.71 MiB` |
| **`13,000`** | `102.97 MiB` | `64.36 MiB` | `38.61 MiB` | `4.34 MiB` (`1,300` keys) | `0.90 MiB` | `0.71 MiB` |
| **`25,000`** | `196.72 MiB` | `122.95 MiB` | `73.77 MiB` | `7.85 MiB` (`2,500` keys) | `0.90 MiB` | `0.71 MiB` |
| **`50,000`** | `392.03 MiB` | `245.02 MiB` | `147.01 MiB` | `15.18 MiB` (**`5,000` keys > `K_crit`!**) | **`0.90 MiB`** | **`0.71 MiB`** |
| **`100,000`** | `782.66 MiB` | `489.16 MiB` | `293.49 MiB` | `29.82 MiB` (**`10,000` keys >> `K_crit`!**) | **`0.90 MiB`** | **`0.71 MiB`** |

![M1 · Khóa bất biến Softmax và Draft KV Scaling 400 đến 100K](figures/M1_axis1_softmax_debiasing_and_kv_scaling.png)

> **Điểm sáng cho bài báo:** Tùy chọn **1C (Log-Count Bias)** là thí nghiệm *Smoking-Gun* lý tưởng (mất ~2 giờ trên 1 GPU, 0 train) để chứng minh nhân quả cho Trục 1. Sau đó, **1A (`O(1)` Bottleneck)** — hoặc **1A kết hợp 1B (Decoupled Cross-Attn trên `K ≤ 128` slots)** — là giải pháp sản xuất hoàn hảo vì giải quyết đồng thời cả **Softmax Sink** lẫn **bùng nổ Draft KV / latency** tại `50K–100K`.

---

## Phần 2 · Tầng 2: Thiết Kế Conditioning Bất Đối Xứng & Nén Toàn Cục (Từ Trục 2)

### 2.1. Tại sao phải tách luồng Text vs Visual và thay Selection bằng Compression?
Từ Phần 1:
- Can thiệp `G/A/N` chứng minh **Target Text States `H[T]`** mang lượng thông tin thị giác áp đảo (`-32.4%` nếu Target mù, ngay cả khi Drafter vẫn giữ `100% H_G[V]`); còn `EXP3` chứng minh **cắt bất kỳ phần nào của lịch sử text `H[T]` (`RECENT8..128`) đều làm tụt `τ`**.
- Ngược lại, Target L18 chú ý vào visual theo kiểu **phân tán toàn cục** (`Top-10%` chỉ chứa `18.66%` mass), nên việc **chọn cứng 10% patch và vứt bỏ 90% patch** (`M0–M5`, `SnapKV`, `FastKV`) vừa chậm (`8–25 ms/step`) vừa làm mất >80% ngữ cảnh thị giác.

### 2.2. Ba tùy chọn thiết kế cụ thể cho Tầng 2

| Tùy chọn | Cơ chế thiết kế | Đóng góp cụ thể | Ghi chú kỹ thuật & Code hook |
|---|---|---|---|
| **2A · Modality-Asymmetric Layer Tapping** | Tách 2 nguồn trích feature từ Target `Qwen2.5-VL-3B` (36 tầng):<br>• **Text stream:** lấy **`100% H[T]`** từ 5 tầng sâu **`[26, 28, 30, 32, 34]`** qua Linear FC (`10,240 → 2,048`) — nơi Target đã tích hợp xong thông tin thị giác qua *Pre-nominal Anchoring*.<br>• **Visual stream:** chỉ lấy 5 tầng giữa **`[13, 15, 17, 19, 21]`** (vùng đỉnh Visual Attention Mass `L8–L21`, trước khi cosine hướng gốc mất `85–95%` ở tầng cuối). | Đã có tiền đề thực nghiệm mạnh từ `DFlash Sparrow-E2` (`25K Cut + G63 = 3.364` > `Balanced 3.234`, `Visual Mass Full 25K = 39.0%` thấp nhất nhóm DFlash). | Mở rộng `extract_context_feature()` trong [`dflash.py`](../../src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py) |
| **2B · Global Spatio-Temporal Compression** | Thay cho chọn thưa `temporal_spatial` (vứt 90% patch), áp dụng **Adaptive 3D Grid Pooling (T×H×W → T'×H'×W' = 64–128 slots)** hoặc **Token Merging theo độ tương đồng cục bộ** trên toàn bộ `100%` frame, chạy đúng **1 lần duy nhất sau Prefill** (`< 1 ms`). | Bảo toàn thông tin toàn cảnh cho nhóm **2.6% thực từ** (`standing`, `clock`, `person`) ở video ngắn mà không tạo nhiễu cho **>20.2% liên từ** (`and`, `The`, `,`) ở video dài. | Tiền xử lý 1 lần trong prefill hook của `DFlashDraftModel` |
| **2C · Text-State Visual Distillation** | Khởi tạo Student từ checkpoint Full-visual, ép Student đọc `100% H[T] + K_const` summary slots để khớp phân phối của Teacher Full-visual + Target CE (nhưng thêm cổng **Gated-KD**: chỉ học KL tại các vị trí Teacher dự đoán đúng Target). | Khắc phục hoàn toàn hiện tượng hụt nhẹ ở `400–3K` (`-0.08..-0.16 τ`) khi nén/cắt visual. | Mở rộng [`dflash_self_distill.py`](../../src/train_Dflash_SpecForge/specforge/algorithms/common/dflash_self_distill.py) |

![M2 · Kiến trúc Modality-Asymmetric Conditioning và Nén toàn cục thay cho Top-K Pruning](figures/M2_axis2_asymmetric_conditioning_architecture.png)

---

## Phần 3 · Tầng 3: Thiết Kế Bộ Sinh *2-Stage Conditioned Tree* & *Tree-Native Loss* (Từ Trục 3)

### 3.1. Khoảng trống `3.39 → 3.92+`: Khác biệt giữa *Factorized* và *Branch-Conditional*
Trên `NVIDIA L4` ở `25K` (`vdflash_fa`), `DFlash Smatched Cut + GLANCE N=63` chỉ tốn `0.37s` cho toàn bộ pha Draft (nhanh gấp `2.1×` Sparrow và `4.1×` MSD-d1), nhưng `τ_eff` bị khóa ở **`3.386`** — kém **`MSD-d5 Cut (3.924)`** tới **`+0.54` tokens/vòng**. Nguyên nhân gốc là sự độc lập biên của Block-Diffusion: mọi nhánh con ở Depth 2–3 chia sẻ cùng một phân phối `P(x_k | anchor)`, dẫn tới các tổ hợp sai cú pháp giữa Depth 1 và Depth 2 (ví dụ `'two' → 'man'` thay vì `'two' → 'men'`).

### 3.2. Ba tùy chọn thiết kế cụ thể cho Tầng 3

| Tùy chọn | Cơ chế hoạt động | Tại sao vượt qua giới hạn cũ? | Chi phí & Rủi ro |
|---|---|---|---|
| **3A · 2-Stage Conditioned Parallel Tree** *(Đòn bẩy mạnh nhất)* | **Pass 1 (`batch = 1`):** Chạy 1 lượt DFlash trên `anchor` → lấy phân phối Slot 1 (`R@5 = 90.1%`), chọn **`M` ứng viên gốc hàng đầu** (`M ∈ {4, 6, 8}`, vd: `['two', 'a', 'the', 'an']`).<br>**Pass 2 (`batch = M` song song, dùng chung `O(1)` Draft KV):** Ghép từng ứng viên gốc làm anchor mới cho mỗi phần tử trong batch `M`, chạy **1 lượt forward song song duy nhất** để sinh phân phối **có điều kiện thực sự `P(x_{2..6} | anchor, x_1^{(m)})`** cho từng nhánh → nạp vào `build_budget_tree` dựng cây tổng `N = 63` nút. | • Chỉ cần **2 lượt forward** (thay vì `5` bước tuần tự của AR-5L).<br>• Khác hoàn toàn `TF2_refine` cũ (chỉ sửa 1 nhánh tuyến tính nên vẫn chết ở Slot 1): Pass 2 phân nhánh ngay trên **Top-`M` gốc sống**, khôi phục hoàn toàn phụ thuộc ngữ pháp giữa cha và con! | Tăng Draft từ `~0.37s → ~0.55–0.62s` (L4), nhưng nếu đẩy `τ` từ `3.39 → 4.0+` sẽ cắt `Verify` từ `2.85s → ~2.35s` (**lãi ròng ~15–20% tốc độ decode!**). |
| **3B · Tree-Native Training Objective** | Thay Linear Block CE (`w_k = exp(-(k-1)/7)`, chỉ thưởng Top-1 thẳng hàng) bằng hàm mất mát khớp với verify cây:<br>1) **Early-Slot Steep Weighting (`γ = 2.0–3.0`)** + **Top-K / Soft-Target Calibration** (giữ xác suất sắc nét cho cả Top-2..Top-5 ở Slot 1–2 thay vì làm phân phối quá nhọn chỉ vào Top-1).<br>2) **Prefix-Revealed Branch Training:** Với xác suất `p = 0.5`, cho lộ `m ∈ {1, 2}` token đầu (cả token đúng lẫn nhiễu Top-2) để khớp chính xác phân phối đầu vào của **Pass 2** trong `3A`! | Loại bỏ hiện tượng lệch mục tiêu (*train-test mismatch*) giữa lúc train tuyến tính và lúc verify bằng cây `GLANCE` / `2-Stage`. | Không thêm bất kỳ độ trễ nào lúc inference; tận dụng thẳng pipeline post-training nhẹ `150–500` steps. |
| **3C · Lightweight Branch-Conditioning Head** *(Phương án thay thế cho 3A)* | Giữ **1 pass duy nhất** trên backbone 3 tầng DFlash, nhưng gắn thêm một đầu phụ trợ **1-layer Tiny Causal/Markov Transformer** (dimension nhỏ `d' = 512`, chỉ chạy trên `M` nhánh con × `4` depth, không nhìn 25K KV!) để điều kiện hóa cục bộ Depth `2..5` theo ứng viên Depth 1. | Tránh luôn Pass 2 qua backbone 3 tầng; khắc phục lỗi của `DSpark` cũ (vốn dùng `Markov Head` nhưng không gắn được với cây `GLANCE`). | Cần huấn luyện đầu phụ trợ mới; sức biểu diễn có điều kiện có thể thấp hơn `3A`. |

![M3 · So sánh 1-Pass Factorized vs 5-Step AR vs 2-Stage Conditioned Tree và Biên Pareto L4](figures/M3_axis3_2stage_conditioned_tree_vs_baselines.png)

---

## Phần 4 · Tầng 4: Thiết Kế Runtime *Margin-Adaptive Tree* & *FlashVerify* (Từ Trục 3)

### 4.1. Khai thác tín hiệu miễn phí `top1 − top2 margin` & Roofline `vdflash_fa`
Phần 1 phát hiện 2 tính chất phần cứng và thống kê khớp nhau hoàn hảo:
1. Trên `vdflash_fa` ở `25K` (`RTX 3090`), tăng số token verify `Q = 5 → 15` chỉ làm độ trễ tăng `+1.6 ms` (`28.9 → 30.5 ms`), và trên `L4` pha `Verify` chiếm **`88%`** thời gian decode (`2.85s` vs `Draft 0.37s`).
2. Độ dài chấp nhận biến thiên **`5.4×`** theo `top1–top2 margin` của Target (`0.57 → 3.03`) và **`2.5×`** theo tiến trình câu (`anchor 32 → 256`: `1.42 → 3.25`).

### 4.2. Hai cơ chế Runtime (0 tham số) & Quy chuẩn Đánh giá Vượt Trần Amdahl

| Thành phần Tầng 4 | Cơ chế cài đặt chi tiết | Điểm cắm Code & Lợi ích dự kiến |
|---|---|---|
| **4A · Margin-Adaptive Tree Shaping** *(Training-Free, 0 param)* | Ở cuối mỗi vòng Verify, Target trả về logits của bonus token (anchor mới). Tính miễn phí **`m = p_top1 − p_top2`**, truyền vào hàm dựng cây:<br>• **`m < 0.25`** (đầu câu, sau `.`, chuyển cảnh): **Cây Rộng–Nông** (`branch_k = 8`, `max_depth = 4`, dồn nút vào Depth 1–2 để diệt Slot-1 Hazard).<br>• **`0.25 ≤ m < 0.60`**: **Cây Cân bằng** (`branch_k = 4`, `max_depth = 6`).<br>• **`m ≥ 0.60`** (cuối câu, quán ngữ chắc chắn): **Cây Sâu–Hẹp** (`branch_k = 2`, `max_depth = 10`, ăn chuỗi dài; chỉ cần chạy Pass 2 với `M = 2` nhánh!). | Chỉnh trực tiếp `branch_k` / giới hạn depth trong `build_budget_tree()` tại [`externals/GLANCE/glance/tree.py`](../../externals/GLANCE/glance/tree.py). Chi phí `< 0.1 ms/vòng`, cùng tổng `N = 63` nút verify. |
| **4B · Split-KV FlashVerify (`vdflash_fa`)** | Bắt buộc dùng [`fa_backend.py`](../../src/train_VLM/fa_backend.py) cho cả Target Verify (giữ nguyên 2 KV heads GQA, gộp exact FP32 LSE) lẫn Draft Forward. Mở rộng kiểm thử xem ngưỡng roofline `N = 63 → 96` trên `RTX 3090 / L4 / H200` nằm ở đâu. | Biến mỗi `+0.5..+0.7 τ_eff` thành **`+15%..+22%` Decode Speedup** thực đo. |
| **4C · Kịch bản Đánh giá Vượt Trần Amdahl Prefill (`78%`)** | Ở `25K` với `max_new_tokens = 128`, Prefill (`7.77s` trên `3090`, `14.70s` trên `L4`) khóa E2E quanh `1.14×`. Bài báo cần đánh giá song song **3 chế độ**:<br>1) *Single-Turn 128 tok* (so trực tiếp bảng baseline cũ),<br>2) *Long-Output Dense Caption / Video-CoT (`256–512` tok)*,<br>3) *Multi-Turn Long-Video QA (`4–8` lượt hỏi trên cùng KV video `25K–50K`)* — nơi `E2E Speedup` tiệm cận trực tiếp `DSR` (`1.6×–1.9×`). | Hóa giải triệt để câu hỏi phản biện chí mạng nhất của Reviewer về ý nghĩa thực tế của speedup trên video dài. |

![M4 · Margin-Adaptive Tree Shaping và Mô hình kinh tế đánh đổi Draft-Verify ở 25K](figures/M4_axis3_margin_adaptive_and_verify_leverage.png)

---

## Phần 5 · So Sánh 3 Hệ Thống Ứng Viên & Cây Quyết Định (Rung 0 → Rung 2)

Thay vì nhồi nhét tất cả 9 tùy chọn vào một kiến trúc nặng nề, bảng và hình dưới đây đóng gói thành **3 Hệ thống Ứng viên rõ nét** — mỗi ứng viên tương ứng với một định vị bài báo khác nhau:

![M5 · So sánh 3 Hệ thống Ứng viên để chọn hướng bài báo](figures/M5_three_candidate_paper_systems.png)

### 5.1. Bảng đối chiếu 3 Hệ thống Ứng viên

| Tiêu chí | **Ứng viên 1 · `Constant-Vis / SoftCap`** *(Mũi khoan Trục 1 + 2)* | **Ứng viên 2 · `CondTree-Diff`** *(Mũi khoan Trục 3)* | **Ứng viên 3 · `LongV-Spec`** *(Ghép tối giản Trục 1 + 2 + 3)* |
|---|---|---|---|
| **Thành phần cốt lõi** | `High-Layer H[T] [26..34]` + **`O(1)` Visual Bottleneck (`K ≤ 128`)** + `Decoupled Cross-Attn` (kèm `Log-Count Bias` làm baseline 0-train) | **`Tree-Native Loss`** + **`2-Stage Conditioned Parallel Tree`** + **`Margin-Adaptive Tree Shaping`** + `vdflash_fa` | Ghép đúng 1 mảnh tốt nhất mỗi tầng: `O(1)` Bottleneck + `2-Stage Cond. Tree` + `Margin Shaping` + `vdflash_fa` |
| **Điểm mới học thuật** | **Cao nhất về cơ chế (9.5/10):** Định luật `K=r·L` + `Zero-Key Sink` + giao diện `O(1)` dùng chung cho cả AR (`MSD`) lẫn Diffusion (`DFlash`). | **Cao nhất về tốc độ thực (8.8/10):** Phá trần factorized `3.39 → 4.0+` của Diffusion, đạt `DSR > 2.0×` ở `25K`. | **Toàn diện nhất (9.3/10):** Giải trọn chuỗi từ `Visual Sink` tới `Verify Bottleneck` ở `400 → 100K`. |
| **Rủi ro & Chi phí kỹ thuật** | Thấp–Trung bình; cực sạch để viết ablation và bảo vệ trước Reviewer lý thuyết. | Trung bình–Cao; cần tối ưu batched Pass 2 để giữ tổng `Draft < 0.6s`. | Cao hơn (khối lượng ablation lớn: phải chứng minh từng mảnh A, B, C đều có ý nghĩa thống kê độc lập). |
| **Hội nghị mục tiêu phù hợp** | **ICML / NeurIPS / ICLR** (Discovery + Principled Mechanism) | **MLSys / ICML / CVPR** (Fast Long-Video Decoding) | **NeurIPS / ICLR / CVPR** (Flagship Long-Video VLM Framework) |

### 5.2. Cây Quyết Định Thực Nghiệm Rung 0 → Rung 2 (`< 1` ngày GPU để chốt phương án)

Không cần đoán bằng cảm tính — chạy đúng **3 phép kiểm chứng Rung 0 (tổng ~5.5 giờ trên 1 GPU, 0 giờ train)** để số liệu tự chỉ ra Ứng viên thắng cuộc:

| Rung | Thí nghiệm kiểm chứng | Thời gian & Tài nguyên | Tiêu chí Go / No-Go | Quyết định rút ra |
|---|---|---|---|---|
| **Rung 0A** *(Trục 1)* | 1) Áp **Log-Count Softmax Bias** (`s_i − α·log(K/400)`) lên `MSD-d5` & `Sparrow` ở `25K Full`.<br>2) Quét `K = r·L` trên `DFlash Smatched / Bal` (`400 → 25K / 40K`). | `~2h` trên `1` GPU (`0` train) | `MSD-d5 Full 25K` bật từ `1.27 → ≥ 2.50` mà **không xóa key nào**. | **PASS** → Khóa *smoking-gun* Trục 1, đẩy mạnh **Ứng viên 1** (hoặc **3**). |
| **Rung 0B-1** *(Trục 3)* | Gắn **Margin-Adaptive Tree Shaping** (`branch_k` theo `p_top1 − p_top2` bonus token) vào `DFlash + GLANCE N=63` tại `25K`. | `~1.5h` trên `1` GPU (`0` train) | Tăng `≥ +0.10..+0.20 τ_eff` ở đúng `N=63` nút, `0` tăng `verify/round`. | **PASS** → Tích hợp miễn phí vào mọi hệ thống cuối. |
| **Rung 0B-2** *(Trục 3)* | Chạy prototype **2-Stage Conditioned Tree** (`Pass 1` chọn Top-`M` nhánh gốc `M=4..6` → `Pass 2` batch `M` nhánh) trên `DFlash Smatched/Bal Cut` tại `25K vdflash_fa`. | `~2h` trên `1` GPU (`0` train) | `τ_eff` vượt trần `3.39 → ≥ 3.75` **VÀ** tổng `(Draft + Verify)` giảm **`≥ 10%`** so với 1-pass `G63`. | **PASS** → Mở khóa **Ứng viên 2** (hoặc **3** nếu 0A cũng PASS). |
| **Rung 1** *(Train nhẹ)* | Huấn luyện nhẹ kiến trúc thắng cổng Rung 0 (`O(1)` Visual Bottleneck / `Tree-Native Loss`) và stress-test tại **`50K–64K`**. | `0.5–1` ngày (`4×B200` / `2×3090`) | Không sụp ở `50K+` (vượt xa `Ret-10%`), `DSR ≥ 2.0×` ở `25K`. | Chốt duy nhất 1 kiến trúc chính thức. |
| **Rung 2** *(Full Paper)* | Chạy đủ bảng: `VDC-50 (400–50K)`, **Long-Output (`512` tok)**, **Multi-Turn QA (`4–8` lượt)**, `VideoChair`, `VidHalluc`, `MVBench`, `LongVideoBench/VideoMME`, đối xứng `3B` & `7B`. | `2–3` ngày | `Multi-Turn E2E ≥ 1.6×`, Task Parity trong biên không thua kém `Δ ≥ -0.05`. | Hoàn tất toàn bộ số liệu bài báo. |

![M6 · Cây quyết định thực nghiệm Rung 0 đến Rung 2](figures/M6_decision_tree_rung0_to_rung2.png)

---

## Phụ Lục Nguồn Liên Kết & Tái Lập

- **Tài liệu Phần 1 (Phân tích Hiện tượng & 7 Hiệu ứng):** [README.md](../Tong_hop_Hieu_ung_va_Huong_Propose_LongVideo_20261217/README.md) · [PDF Phần 1](../Tong_hop_Hieu_ung_va_Huong_Propose_LongVideo_20261217/Bao_cao_Hieu_ung_va_Huong_Propose_LongVideo.pdf)
- **Script tái lập Phần 2 & 7 bộ hình vẽ (`M0–M6`):** [`scripts/build_method_design_space_longvideo_report.py`](../../scripts/build_method_design_space_longvideo_report.py)
- **4 Bảng CSV thiết kế (`tables/`):** [`design_axes_to_options.csv`](tables/design_axes_to_options.csv) · [`kv_scaling_400_to_100k.csv`](tables/kv_scaling_400_to_100k.csv) · [`candidate_systems_comparison.csv`](tables/candidate_systems_comparison.csv) · [`rung0_to_rung2_decision_gates.csv`](tables/rung0_to_rung2_decision_gates.csv)
- **7 Bộ hình 300 DPI + PDF vector (`figures/`):** `M0` (Bản đồ 3 Trục → 4 Tầng & Anti-Patterns) · `M1` (Tầng 1: Softmax Debiasing & KV Scaling tới `100K`) · `M2` (Tầng 2: Asymmetric Conditioning & Global Compression) · `M3` (Tầng 3: 2-Stage Conditioned Tree & Pareto L4) · `M4` (Tầng 4: Margin-Adaptive Tree & Mô hình Kinh tế Verify) · `M5` (3 Hệ thống Ứng viên) · `M6` (Cây Quyết định Rung 0 → Rung 2).
- **Mã nguồn tích hợp mục tiêu:** [`dflash.py`](../../src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py) · [`msd.py`](../../src/train_Dflash_SpecForge/specforge/modeling/draft/msd.py) · [`dflash_self_distill.py`](../../src/train_Dflash_SpecForge/specforge/algorithms/common/dflash_self_distill.py) · [`tree.py`](../../externals/GLANCE/glance/tree.py) · [`fa_backend.py`](../../src/train_VLM/fa_backend.py).
