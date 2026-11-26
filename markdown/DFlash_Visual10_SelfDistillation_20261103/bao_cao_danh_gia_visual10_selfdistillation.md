# Báo cáo đánh giá hiệu quả DFlash Visual-10% Self-Distillation

**Ngày hoàn thành:** 2026-11-22  
**Target model:** `Qwen/Qwen2.5-VL-3B-Instruct` (`bfloat16`, `sdpa`)  
**Draft student được đánh giá:** `visual10-1593-b200-batch4-accumfix-latest` (3-layer balanced `[1, 9, 17, 25, 33]`, giữ 10% visual tokens bằng `temporal_spatial`, train bằng công thức `dual` = Target CE + Full-DFlash KL)  
**Đối chứng nền:** `qwen25vl-3b-dflash-llava68k-h32-depth3-latest` (Phase 2 gốc, cùng kiến trúc 3-layer balanced `[1, 9, 17, 25, 33]`)  
**Phạm vi dữ liệu:** **900 mẫu suy luận tự do** (VDC50 $\times$ 4 budgets + VideoChair + VidHalluc + MVBench) và **100 cặp fixed-trajectory replay** (`138.571` vị trí draft trên VDC50 ở 3K và 25K).  
**Thước đo chính:** $\tau_{\mathrm{effective}}$ (số token hiệu dụng mỗi vòng xác minh, đã gồm 1 target bonus token), paired $\Delta\tau$ với bootstrap 95% CI cấp video (`2.000` lần lấy mẫu lại, seed `20261122`), speedup thực tế trên GPU, peak Draft KV cache, JSD full-vocabulary và phân rã 4 nhóm đúng/sai.

---

## Tóm tắt điều hành (Executive Summary)

1. **Giữ vững và vượt cả Full-visual DFlash gốc (`F0`) trên chuỗi dài lẫn vùng nhạy cảm 3K:** Trên VDC50 (`N=50` ghép cặp), `S-Distill` (10% visual) vượt `S0` (10% chưa fine-tune) có ý nghĩa thống kê ở **400** (`+0.043 [+0.001, +0.083]`), **3K** (`+0.068 [+0.040, +0.095]`) và **25K** (`+0.035 [+0.006, +0.063]`); đồng thời **đạt biên non-inferiority `> -0.05` tại 400** (`-0.008 [-0.048, +0.033]`) và **vượt `F0` (100% visual) có ý nghĩa thống kê tại 3K (`+0.038`), 13K (`+0.044`) và 25K (`+0.090`)**. Ngược lại, cắt 10% không train (`S0`) làm tụt $\tau$ rõ rệt ở 400 (`-0.051`) và 3K (`-0.029`), còn cắt sạch 0% (`C0`) tụt sâu ở 400–13K (`-0.073` đến `-0.095`).
2. **Khái quát tốt sang tập held-out ngoài VDC50:** Trên **VideoChair (`N=100`)**, `S-Distill` đạt $\tau_{\mathrm{effective}} = 2.539$, vượt cả `S0` (`+0.061 [+0.037, +0.084]`), `F0` (`+0.040 [+0.002, +0.075]`) và `C0` (`+0.147 [+0.121, +0.173]`), đạt E2E speedup **`1.352×`** (nhanh nhất trong 4 nhánh). Trên **VidHalluc (`N=100`)**, `S-Distill` đạt $\tau = 2.284$ (vượt `C0` `+0.093 [+0.031, +0.158]`) và giữ nguyên **81.0% accuracy** đúng bằng Target AR. Trên **MVBench (`N=500`)** với đáp án trắc nghiệm 1–4 token, cả 3 nhánh giảm/cắt visual đều giữ 100% parity và 64.2% accuracy, nhỉnh hơn `F0` về $\tau$ (`1.677` vs `1.583`).
3. **Giảm tới 9.4× Draft KV Cache và 35.4% thời gian Draft Forward, nhưng Target Verifier vẫn là nút thắt E2E ở 13K–25K:** Nhờ cơ chế compact KV cache thật sự trong `spec_generate`, bộ nhớ Draft KV giảm từ `72.83 MB` xuống `7.77 MB` ở 25K (**9.4×**), thời gian draft forward giảm từ `218.7 ms` xuống `141.2 ms` (**1.55×**), còn chi phí bộ chọn `temporal_spatial` chỉ tốn `0.64–2.73 ms` (`< 0.03%` E2E). Tuy nhiên, tại 13K và 25K trên RTX 3090, cả `F0` lẫn `S-Distill` đều có E2E speedup `< 1×` (`0.782×` ở 13K, `0.741×` ở 25K) vì `target_verifier` 16-token block tốn `3.43–5.57 s` trên KV cache target khổng lồ.
4. **Cơ chế cải thiện được xác nhận bằng Fixed-Trajectory Replay (Nhóm 2):** Trên đúng cùng target trajectory và anchors, `S-Distill` giảm **tỷ lệ reject ngay tại Slot 1** từ `33.4% → 30.8%` (3K) và `34.8% → 32.2%` (25K). Tại **25K**, `S-Distill` kéo phân phối gần `F0` hơn rõ rệt (**JSD giảm 15.4%**: `0.0755 → 0.0639` bits, CI `[-0.0134, -0.0098]`), vừa **thu hồi +207 vị trí `F0` đúng** mà `S0` bỏ lỡ, vừa **giữ và tăng thêm +225 vị trí đúng riêng của nhánh 10%**. Tại **3K**, `S-Distill` tăng mạnh `target-hit@1` (`0.2021 → 0.2114`, `+0.0093 [+0.0069, +0.0117]`) nhờ bù thêm `+668` vị trí đúng nơi `F0` sai.
5. **Giới hạn phạm vi:** Do hiện tại chỉ có 1 checkpoint đã train (`recipe='dual'`), báo cáo này xác nhận hiệu quả tổng thể của checkpoint `visual10-1593` so với `F0 / S0 / C0 / AR`, chưa tách riêng đóng góp của `CE` vs `KL` vs `Gate` (sẽ cần các checkpoint ablation `target_ce`, `teacher_kl`, `gated`). Ngoài ra, suy luận `bfloat16` block-verify gặp dao động 1-ULP ở các ca caption dài (`greedy_parity_rate = 14–28%` đồng loạt ở cả 4 nhánh, gồm cả `F0`), dù chất lượng văn bản (ROUGE-L, Object Recall, Accuracy) hầu như không đổi.

---

## 1. Nhóm 0 — Kiểm định Checkpoint, Môi trường & Sửa lỗi Pipeline Đo

### 1.1. Nguồn gốc & thông số Checkpoint

| Thuộc tính | `F0 / S0 / C0` (Phase 2 gốc) | `S-Distill` (`visual10-1593`) |
|---|---|---|
| Nguồn HF | [`Tphuc15/qwen25vl-3b-depth1-depth3`](https://huggingface.co/datasets/Tphuc15/qwen25vl-3b-depth1-depth3) | [`ihbkaiser/qwen25vl-3b-msd-checkpoints`](https://huggingface.co/datasets/ihbkaiser/qwen25vl-3b-msd-checkpoints) |
| File cục bộ | [`training_state.pt`](../../dataset/qwen25vl-3b-depth1-depth3/qwen25vl-3b-dflash-llava68k-h32-depth3-latest/training_state.pt) | [`training_state.pt`](../../artifacts/ihbkaiser_qwen25vl-3b-msd-checkpoints/extracted/visual10-1593-b200-batch4-accumfix-latest/training_state.pt) |
| SHA-256 | — | `90426b9e…fb04a5b` (`504,416,283` bytes; zip: `0d80acb3…f7d14a`) |
| Kiến trúc & Target layers | 3 layers, `[1, 9, 17, 25, 33]`, `252,199,680` params (`bf16`) | Giống hệt (khớp `36/36` keys) |
| Công thức train | Phase 2 LLaVA-68K (`step 6375`, epoch 6) | `dflash_self_distill=True`, `recipe='dual'`, `λ_KD=0.5`, `T=1.0` |
| Cấu hình retention | Full (`100%`) lúc train | `retention=0.1`, `selector='temporal_spatial'` |
| Quy mô post-training | — | `1,593` mẫu, `world_size=4` (B200), `batch_size=4`, `accum=2`, `3` epochs (`148` global steps) |
| Mức thay đổi trọng số | Điểm khởi tạo (`teacher`) | `22/36` linear tensors đã cập nhật (`max_diff=0.000977`, L2 `0.120–0.831`); 14 tensor 1D RMSNorm giữ nguyên trong bf16 |

### 1.2. Môi trường phần cứng & phân bổ GPU

Để tối ưu tốc độ mà vẫn đảm bảo **mọi đối chứng ghép cặp và phép đo speedup cùng nằm trên một GPU**, chiến dịch chạy song song trên 2 GPU như sau:
- **GPU 0 (`NVIDIA GeForce RTX 3090`, 24 GB):** Nhóm 2 Replay (`3K & 25K`, 100 cặp), VDC50 `13K` (50 mẫu), VDC50 `25K` (50 mẫu, peak VRAM đo được `14.88 GB`).
- **GPU 1 (`NVIDIA RTX A4000`, 16 GB):** VDC50 `400` (50 mẫu), VDC50 `3K` (50 mẫu), VideoChair (100 mẫu), VidHalluc (100 mẫu), MVBench (500 mẫu từ `mvbench100`), peak VRAM `8.21–8.97 GB`.
- **Runtime:** Python 3.10 + `torch 2.5.1+cu121`, `transformers 4.57.1`, `decord 0.6.0`, Target `bfloat16` (`sdpa`), Draft `bfloat16` (`sdpa`), `block_size=16`, warmup trước khi tính timing.

### 1.3. Hai lỗi kỹ thuật đã phát hiện & vá trước khi chạy khảo sát

1. **Lỗi gọi `target.generate(...)` trong [`evaluate_visual10_selfdistill.py`](../../src/train_VLM/evaluate_visual10_selfdistill.py#L115-L125):** Truyền trực tiếp `position_ids` vào `target.generate()` làm crash trên `transformers 4.57.1` (`RuntimeError: [16, 6302] vs [16, 3152]`), đồng thời không truyền `repetition_penalty=1.0, temperature=None` khiến `target.generate()` tự áp `repetition_penalty=1.05` từ `generation_config.json` của Qwen2.5-VL-3B. Đã sửa cho đồng nhất với `prepare_responses.py`.
2. **Lỗi đo chéo độ trễ `visual_selection_time_s` trong [`dflash.py`](../../src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py#L788-L842):** Thiếu `synchronize_target_device()` trước `selection_started = time.perf_counter()` khiến thao tác `.cpu()` của bộ chọn bị tính gộp thời gian chờ `target_prefill` bất đồng bộ trên GPU (đo nhầm thành `2.51 s` ở 25K). Sau khi đồng bộ CUDA đúng chuẩn khi `profile_timing=True`, thời gian chọn visual thực tế ở 25K chỉ còn **`2.73 ms`**.

---

## 2. Nhóm 1 (E1–E2) — Acceptance trên VDC50 qua 4 Visual Budgets (`N=50`)

Tất cả 50 video trong `dataset/VideoDetailCaption/test.jsonl` đều đã calibrate thành công (`50/50`) tại 4 ngưỡng token thị giác (`400, 3.000, 13.000, 25.000`) trong [`calibration.jsonl`](../../results/adaptive_retention_collection_20261120/calibration/calibration.jsonl), với `max_new_tokens=128`. Toàn bộ bộ đối chứng `F0` (Base 100%), `S0` (Base 10% `temporal_spatial`), `C0` (Base 0% Cut) và `S-Distill` (`visual10-1593` @ 10% `temporal_spatial`) dùng chung Target AR trên cùng GPU.

![VDC50 Acceptance and Contrasts](figures/fig1_vdc50_tau_and_contrasts.png)

### 2.1. Bảng tổng hợp $\tau_{\mathrm{effective}}$ và $\tau_{\mathrm{proposal}}$ (95% Bootstrap CI cấp video)

| Budget | `F0` (Base 100%) | `S0` (Base 10%) | `C0` (Base 0% Cut) | `S-Distill` (Visual-10%) | Micro $\tau_{\mathrm{eff}}$ (`F0` / `S0` / `C0` / `S-Distill`) |
|---:|---:|---:|---:|---:|---|
| **400** | 2.534 [2.434, 2.638] | 2.483 [2.386, 2.585] | 2.439 [2.341, 2.545] | **2.526 [2.435, 2.617]** | 2.454 / 2.406 / 2.354 / **2.458** |
| **3K** | 2.364 [2.300, 2.437] | 2.335 [2.273, 2.402] | 2.283 [2.219, 2.350] | **2.402 [2.337, 2.470]** | 2.339 / 2.310 / 2.257 / **2.377** |
| **13K** | 2.245 [2.193, 2.303] | 2.275 [2.215, 2.334] | 2.172 [2.108, 2.241] | **2.290 [2.230, 2.350]** | 2.229 / 2.255 / 2.148 / **2.269** |
| **25K** | 2.236 [2.185, 2.289] | 2.290 [2.236, 2.348] | 2.213 [2.154, 2.273] | **2.325 [2.268, 2.383]** | 2.217 / 2.269 / 2.189 / **2.304** |

### 2.2. Các tương phản ghép cặp (Paired Contrasts $\Delta\tau_{\mathrm{effective}}$)

| Budget | `S-Distill − S0` *(Lợi ích train)* | `S-Distill − F0` *(So với Full 100%)* | `S-Distill − C0` *(So với Cut 0%)* | `S0 − F0` *(Cắt 10% chưa train)* | `C0 − F0` *(Cắt 0% chưa train)* |
|---:|---:|---:|---:|---:|---:|
| **400** | **+0.0428 [+0.0005, +0.0825]** | −0.0080 [−0.0482, +0.0325] | **+0.0865 [+0.0443, +0.1276]** | **−0.0508 [−0.0797, −0.0242]** | **−0.0946 [−0.1256, −0.0623]** |
| **3K** | **+0.0675 [+0.0400, +0.0954]** | **+0.0381 [+0.0105, +0.0669]** | **+0.1193 [+0.0864, +0.1518]** | **−0.0294 [−0.0524, −0.0054]** | **−0.0812 [−0.1164, −0.0457]** |
| **13K** | +0.0147 [−0.0066, +0.0373] | **+0.0444 [+0.0155, +0.0721]** | **+0.1175 [+0.0839, +0.1519]** | **+0.0297 [+0.0020, +0.0545]** | **−0.0731 [−0.1077, −0.0411]** |
| **25K** | **+0.0346 [+0.0061, +0.0632]** | **+0.0895 [+0.0507, +0.1279]** | **+0.1118 [+0.0725, +0.1511]** | **+0.0549 [+0.0156, +0.0931]** | −0.0223 [−0.0735, +0.0245] |

**Nhận xét chính từ E1–E2:**
- **Đạt chuẩn ở 400 & bứt phá ở 3K:** Ở budget ngắn (400) và trung bình (3K) — hai vùng mà cắt visual trước đây gây sụt giảm $\tau$ có ý nghĩa (`S0 − F0 = -0.051` và `-0.029`) — `S-Distill` khôi phục hoàn toàn độ chấp nhận ở 400 (cận dưới CI `-0.0482 > -0.05`, đồng thời cao hơn `S0` `+0.043`) và **vượt `F0` có ý nghĩa thống kê ở 3K** (`+0.038`).
- **Giữ vững vị thế ở context dài (13K–25K):** Trên video dài, `S0` (10% chưa train) vốn đã nhỉnh hơn `F0` nhờ giảm nhiễu attention dư thừa, và `S-Distill` tiếp tục đẩy mức vượt `F0` lên `+0.044` (13K) và **`+0.090`** (25K), đồng thời bỏ xa `C0` (`+0.112` đến `+0.118`), chứng minh **giữ 10% visual tốt hơn hẳn cắt sạch 0%** ngay cả ở context rất dài.

---

## 3. Nhóm 1 (E3 & E4) — Tốc độ GPU thực tế, Bộ nhớ KV và Khảo sát Bộ chọn (`S-Distill` @ 100% / `prefix`)

![VDC50 Speedup and Draft KV](figures/fig2_vdc50_speed_and_kv.png)

### 3.1. Phân rã độ trễ, Speedup và Draft KV Cache trên VDC50

| Budget (GPU) | Nhánh | Target AR (s) | Spec E2E (s) | E2E Speedup [95% CI] | Decode Speedup [95% CI] | Prefill (s) | Selection (ms) | Draft Fwd (ms) | Verifier (s) | Draft KV (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **400** *(A4000)* | `F0` (100%) | 2.723 | 1.595 | 1.730 [1.680, 1.787] | 1.852 [1.784, 1.928] | 0.188 | 0.00 | 189.2 | 1.204 | 1.68 |
| | `S0` (10%) | 2.723 | 1.619 | 1.708 [1.658, 1.761] | 1.825 [1.754, 1.904] | 0.186 | 0.64 | 190.8 | 1.228 | 0.63 |
| | `C0` (0%) | 2.723 | 1.651 | 1.678 [1.626, 1.733] | 1.791 [1.717, 1.871] | 0.187 | 0.28 | 194.1 | 1.255 | 0.51 |
| | **`S-Distill`** | 2.723 | **1.594** | **1.729 [1.678, 1.784]** | **1.848 [1.781, 1.920]** | 0.190 | 0.64 | **186.1** | 1.205 | **0.63 (2.7×↓)** |
| **3K** *(A4000)* | `F0` (100%) | 4.815 | 4.209 | 1.149 [1.130, 1.170] | 1.269 [1.231, 1.311] | 1.822 | 0.00 | 236.5 | 2.137 | 9.57 |
| | `S0` (10%) | 4.815 | 4.208 | 1.149 [1.131, 1.169] | 1.268 [1.233, 1.308] | 1.808 | 1.18 | 222.1 | 2.162 | 1.44 |
| | `C0` (0%) | 4.815 | 4.263 | 1.135 [1.116, 1.154] | 1.240 [1.205, 1.277] | 1.808 | 0.29 | 224.5 | 2.215 | 0.54 |
| | **`S-Distill`** | 4.815 | **4.143** | **1.167 [1.149, 1.186]** | **1.303 [1.266, 1.342]** | 1.807 | 1.42 | **215.4** | **2.104** | **1.44 (6.6×↓)** |
| **13K** *(3090)* | `F0` (100%) | 5.735 | 7.454 | 0.771 [0.763, 0.780] | 0.538 [0.525, 0.551] | 3.772 | 0.00 | 181.7 | 3.487 | 39.69 |
| | `S0` (10%) | 5.735 | 7.377 | 0.779 [0.770, 0.788] | 0.549 [0.535, 0.563] | 3.775 | 2.16 | 142.1 | 3.444 | 4.45 |
| | `C0` (0%) | 5.735 | 7.555 | 0.761 [0.751, 0.772] | 0.525 [0.509, 0.541] | 3.776 | 0.31 | 144.9 | 3.619 | 0.54 |
| | **`S-Distill`** | 5.735 | **7.352** | **0.782 [0.772, 0.792]** | **0.554 [0.540, 0.569]** | 3.768 | 2.10 | **141.3** | **3.427** | **4.45 (8.9×↓)** |
| **25K** *(3090)* | `F0` (100%) | 9.942 | 13.744 | 0.725 [0.716, 0.734] | 0.373 [0.362, 0.385] | 7.720 | 0.00 | 218.7 | 5.791 | 72.83 |
| | `S0` (10%) | 9.942 | 13.548 | 0.735 [0.727, 0.744] | 0.384 [0.374, 0.396] | 7.735 | 3.17 | 143.2 | 5.652 | 7.77 |
| | `C0` (0%) | 9.942 | 13.723 | 0.726 [0.717, 0.736] | 0.376 [0.365, 0.388] | 7.709 | 0.33 | 141.8 | 5.857 | 0.53 |
| | **`S-Distill`** | 9.942 | **13.450** | **0.741 [0.732, 0.750]** | **0.392 [0.381, 0.404]** | 7.722 | 2.73 | **141.2** | **5.570** | **7.77 (9.4×↓)** |

**Diễn giải thực tế về hiệu năng hệ thống:**
- **Mức giảm phía Drafter đạt đúng kỳ vọng thiết kế:** Ở 25K, bộ nhớ Draft KV nén thật giảm **9.4×** (`72.83 MB → 7.77 MB`), thời gian `draft_forward` giảm **35.4%** (`218.7 ms → 141.2 ms`), và chi phí chọn `temporal_spatial` chỉ tốn `2.73 ms` (`0.02%` E2E).
- **Nút thắt thực sự ở 13K–25K nằm tại Target Verifier:** Trong tổng thời gian `13.45 s` ở 25K, `target_prefill` chiếm `7.72 s`, `target_verifier` (xác minh 16 tokens mỗi vòng trên KV cache 25K của target, ~880 MB) chiếm **`5.57 s`**, còn `draft_forward` chỉ chiếm **`0.14 s` (`1.0%`)**. Vì chi phí verify một block 16 tokens trên context 25K đắt gấp ~5–6× một bước decode AR 1 token trong khi $\tau_{\mathrm{eff}} = 2.325 < 5.5$, speculative decoding (cả `F0` lẫn `S-Distill`) đều chậm hơn AR ở 13K–25K trên RTX 3090. Lợi ích thực dụng nhất của `S-Distill` ở 13K–25K là giảm bộ nhớ draft KV và cải thiện nhẹ độ trễ hơn `F0` (`13.74 s → 13.45 s`), còn ở **400 & 3K** thì `S-Distill` đạt E2E speedup **`1.729×`** và **`1.167×`** vượt Target AR.

### 3.2. Thực nghiệm E4 — Giữ lại năng lực Full-Visual & vai trò bộ chọn `temporal_spatial` (`N=50`)

| Budget | `S_distill` (10% `temporal_spatial`) | `S_distill_full` (100% visual) | `S_distill_prefix` (10% `prefix`) | `S_distill_full − F0` | `S_distill − S_distill_prefix` |
|---:|---:|---:|---:|---:|---:|
| **400** | 2.526 [2.435, 2.617] | 2.533 [2.447, 2.623] | 2.519 [2.432, 2.606] | −0.0008 [−0.0462, +0.0403] | +0.0072 [−0.0220, +0.0386] |
| **3K** | **2.402 [2.337, 2.470]** | 2.375 [2.313, 2.443] | 2.371 [2.303, 2.443] | +0.0104 [−0.0200, +0.0396] | **+0.0313 [+0.0022, +0.0588]** |

Hai kết luận rõ ràng từ E4:
1. Khi cấp lại 100% visual cho checkpoint đã train 10% (`S_distill_full`), $\tau_{\mathrm{effective}}$ ngang bằng `F0` (`-0.0008` ở 400; `+0.0104` ở 3K), chứng tỏ **student không bị quên cách khai thác full visual**.
2. Tại 3K, chọn 10% bằng `temporal_spatial` vượt chọn `prefix` có ý nghĩa thống kê (`+0.0313 [+0.0022, +0.0588]`), xác nhận việc giữ độ phủ đều theo thời gian/không gian đóng góp trực tiếp vào hiệu quả của 10%.

---

## 4. Nhóm 1 (Mở rộng Held-Out) — VideoChair, VidHalluc và MVBench

Cả 3 benchmark held-out đều chạy trên `RTX A4000` (`nframes=12, min_pixels=max_pixels=200704`, ~1,512–1,680 visual tokens).

![Held-out Benchmarks](figures/fig3_heldout_benchmarks.png)

### 4.1. Tổng hợp Acceptance, Speedup và Draft KV

| Benchmark (N, max_new_tokens) | Nhánh | $\tau_{\mathrm{effective}}$ [95% CI] | Micro $\tau_{\mathrm{eff}}$ | E2E Speedup [95% CI] | Decode Speedup [95% CI] | Draft Fwd (ms) | Draft KV (MB) | Greedy Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **VideoChair** *(N=100, 128 tok)* | `F0` | 2.498 [2.433, 2.569] | 2.453 | 1.328 [1.302, 1.356] | 1.526 [1.477, 1.579] | 205.9 | 5.19 | 22.0% |
| | `S0` | 2.478 [2.410, 2.552] | 2.432 | 1.332 [1.304, 1.361] | 1.531 [1.479, 1.583] | 196.7 | 0.98 | 22.0% |
| | `C0` | 2.391 [2.328, 2.458] | 2.349 | 1.300 [1.272, 1.327] | 1.472 [1.424, 1.521] | 203.0 | 0.51 | 22.0% |
| | **`S-Distill`** | **2.539 [2.476, 2.607]** | **2.497** | **1.352 [1.324, 1.382]** | **1.566 [1.515, 1.621]** | **191.5** | **0.98 (5.3×↓)** | 22.0% |
| **VidHalluc** *(N=100, 128 tok)* | `F0` | 2.229 [2.090, 2.387] | 2.121 | 1.043 [1.029, 1.058] | 1.258 [1.158, 1.368] | 31.6 | 4.73 | 92.0% |
| | `S0` | 2.244 [2.102, 2.402] | 2.143 | 1.040 [1.025, 1.055] | 1.194 [1.100, 1.300] | 26.9 | 0.69 | 92.0% |
| | `C0` | 2.191 [2.060, 2.332] | 2.106 | 1.043 [1.029, 1.058] | 1.241 [1.148, 1.342] | 26.9 | 0.24 | 92.0% |
| | **`S-Distill`** | **2.284 [2.142, 2.451]** | **2.168** | 1.038 [1.024, 1.052] | 1.187 [1.082, 1.297] | **26.9** | **0.69 (6.9×↓)** | 92.0% |
| **MVBench** *(N=500, 64 tok)* | `F0` | 1.583 [1.496, 1.667] | 1.903 | 0.981 [0.975, 0.986] | 0.728 [0.667, 0.793] | 12.9 | 5.02 | 100.0% |
| | `S0` | 1.686 [1.586, 1.789] | 2.014 | 0.994 [0.989, 0.999] | 0.843 [0.779, 0.913] | 8.5 | 0.72 | 100.0% |
| | `C0` | **1.706 [1.602, 1.812]** | **2.033** | 0.995 [0.989, 1.000] | 0.855 [0.786, 0.926] | 8.0 | 0.24 | 100.0% |
| | `S-Distill` | 1.677 [1.583, 1.776] | 2.015 | 0.993 [0.988, 0.999] | 0.845 [0.782, 0.910] | 8.4 | 0.72 (7.0×↓) | 100.0% |

**Các tương phản $\Delta\tau_{\mathrm{effective}}$ trên tập Held-out:**
- **VideoChair (`N=100`):** `S-Distill − S0 = +0.0608 [+0.0374, +0.0835]`; `S-Distill − F0 = +0.0403 [+0.0024, +0.0749]`; `S-Distill − C0 = +0.1473 [+0.1210, +0.1727]`. Kết quả tái lập hoàn hảo phát hiện ở VDC50 3K: trên bài toán sinh caption chi tiết giàu đối tượng, `S-Distill` vượt cả 3 đối chứng một cách rõ ràng.
- **VidHalluc (`N=100`):** `S-Distill − C0 = +0.0925 [+0.0308, +0.1577]` (vượt hẳn 0% Cut); `S-Distill − S0 = +0.0394 [-0.0252, +0.1098]` và `S-Distill − F0 = +0.0543 [-0.0180, +0.1325]` (xu hướng dương nhưng CI chứa 0 do phần lớn câu trả lời BinaryQA/MCQ ngắn chỉ 1–3 vòng).
- **MVBench (`N=500`):** Vì prompt yêu cầu `"Only give the best option."` nên phần lớn câu trả lời chỉ dài 1–4 token (kết thúc trong 1–2 vòng), dẫn đến `S-Distill` vượt `F0` (`+0.0943 [+0.0656, +0.1262]`) nhưng tương đương `S0` (`-0.0092 [-0.0364, +0.0165]`) và `C0` (`-0.0285 [-0.0593, +0.0010]`).

### 4.2. Bảo toàn chất lượng đầu ra & Parity

| Benchmark | Chỉ số chất lượng | Target AR | `F0` / `S0` / `C0` / `S-Distill` |
|---|---|---:|---:|
| **VDC50 (400 / 3K / 13K / 25K)** | ROUGE-L vs ref caption | `0.212 / 0.230 / 0.227 / 0.226` | `0.207 / 0.231 / 0.229 / 0.229` *(y hệt nhau cả 4 nhánh)* |
| **VideoChair (`N=100`)** | ROUGE-L max / GT-object recall *(proxy)* | `0.1447 / 0.1602` | `0.1424 / 0.1617` *(y hệt nhau cả 4 nhánh)* |
| **VidHalluc (`N=100`)** | Accuracy (`ACH` / `STH` / `TSH`) | **81.0%** (`86.7% / 65.0% / 80.0%`) | **81.0%** (`86.7% / 65.0% / 80.0%`) *(y hệt nhau cả 4 nhánh)* |
| **MVBench (`N=500`)** | Accuracy (5 tasks $\times$ 100) | **64.2%** (`AP=50%, AS=68%, MA=91%, MD=42%, OI=70%`) | **64.2%** *(y hệt nhau cả 4 nhánh)* |

**Giải thích hiện tượng Greedy Parity (`14%–28%` trên caption dài vs `92%–100%` trên QA ngắn):**  
Trên tất cả các tập, **cả 4 nhánh (`F0`, `S0`, `C0`, `S-Distill`) đều cho cùng một tỷ lệ parity chính xác đến từng phần trăm và cùng vị trí phân kỳ trung bình (`token thứ ~39–47`)**. Như đã xác minh trực tiếp trên logits ở bước kiểm định (top-1 `15.7500` vs top-2 `15.6875`, chênh `0.0625 = 1 ULP bf16`), sự phân kỳ này xuất phát từ thứ tự cộng dấu phẩy động của **Target Verifier khi xác minh 16 tokens cùng lúc so với AR 1 token**, hoàn toàn không phải do cắt 10% visual hay self-distillation. Chỉ số ROUGE-L, Object Recall và Accuracy trên cả 4 benchmark xác nhận chất lượng ngữ nghĩa được bảo toàn nguyên vẹn.

---

## 5. Nhóm 2 (E5–E6) — Chẩn đoán cơ chế trên Fixed-Trajectory Replay (`3K & 25K`)

Để loại bỏ hoàn toàn sai khác do block boundaries hoặc 1-ULP divergence, Nhóm 2 chạy lại đúng 100 cặp (`50` video VDC50 $\times$ `{3K, 25K}`) trên cùng `target_greedy_ids`, cùng `target_hidden` teacher-forced và cùng danh sách anchors lưu trong [`results/adaptive_retention_collection_20261120/replay/pairs/`](../../results/adaptive_retention_collection_20261120/replay/pairs/). Tổng cộng: **`4.550` blocks / `66.161` vị trí ở 3K** và **`4.981` blocks / `72.410` vị trí ở 25K**.

![Replay Survival and JSD](figures/fig4_replay_survival_hazard_jsd.png)

### 5.1. E5 — Độ dài Prefix chấp nhận, Survival và First-Rejection Hazard

| Budget | Nhánh | Mean Prefix $L$ [95% CI] | $\Delta L$ (`S-Distill − arm`) [95% CI] | Survival $k=1 / 2 / 3$ | Hazard Slot $1 / 2 / 3$ | Target-Hit@1 (Slot 1 / 2 / 3) |
|---:|---|---:|---:|---|---|---|
| **3K** | `F0` (100%) | 1.429 [1.361, 1.491] | **+0.056 [+0.033, +0.080]** | `67.3% / 39.0% / 19.5%` | `32.8% / 42.2% / 50.3%` | `67.3% / 49.2% / 36.4%` |
| | `S0` (10%) | 1.407 [1.342, 1.469] | **+0.078 [+0.056, +0.100]** | `66.6% / 38.0% / 19.2%` | `33.4% / 43.1% / 49.9%` | `66.6% / 48.6% / 36.5%` |
| | `C0` (0%) | 1.371 [1.307, 1.437] | **+0.113 [+0.085, +0.140]** | `65.9% / 36.9% / 18.1%` | `34.1% / 44.1% / 51.4%` | `65.9% / 47.1% / 35.1%` |
| | **`S-Distill`** | **1.485 [1.414, 1.554]** | — | **`69.3% / 40.1% / 21.1%`** | **`30.8% / 42.3% / 47.8%`** | **`69.3% / 50.6% / 38.0%`** |
| **25K** | `F0` (100%) | 1.246 [1.199, 1.292] | **+0.118 [+0.099, +0.137]** | `65.2% / 33.4% / 15.0%` | `34.8% / 49.0% / 55.2%` | `65.2% / 43.7% / 31.9%` |
| | `S0` (10%) | 1.346 [1.294, 1.398] | +0.017 [−0.002, +0.037] | `66.7% / 36.0% / 17.9%` | `33.3% / 46.2% / 50.6%` | `66.7% / 45.9% / 33.4%` |
| | `C0` (0%) | 1.280 [1.229, 1.333] | **+0.084 [+0.061, +0.108]** | `64.9% / 34.3% / 16.6%` | `35.1% / 47.3% / 51.7%` | `64.9% / 44.2% / 32.1%` |
| | **`S-Distill`** | **1.364 [1.316, 1.412]** | — | **`67.8% / 37.0% / 18.0%`** | **`32.2% / 45.6% / 51.8%`** | **`67.8% / 47.2% / 34.6%`** |

### 5.2. E6 — Căn chỉnh phân phối (Full-Vocab JSD) & Ma trận 4 nhóm so với `F0`

| Budget | Nhánh | Full-Vocab JSD vs `F0` (bits) | Target-Hit@1 toàn bộ | `Both Hit` (`F0=1, arm=1`) | `F0 Only` (`F0=1, arm=0`) | `Arm Only` (`F0=0, arm=1`) | `Both Miss` (`F0=0, arm=0`) |
|---:|---|---:|---:|---:|---:|---:|---:|
| **3K** *(66,161 pos)* | `S0` | **0.0327 [0.0303, 0.0352]** | 0.2021 [0.1951, 0.2090] | 11,603 (17.54%) | **1,597 (2.41%)** | 1,623 (2.45%) | 51,338 |
| | `C0` | 0.0775 [0.0720, 0.0836] | 0.1987 [0.1918, 0.2052] | — | — | — | — |
| | **`S-Distill`** | 0.0384 [0.0363, 0.0408] | **0.2114 [0.2049, 0.2177]** | 11,567 (17.48%) | 1,633 (2.47%) | **2,291 (3.46%, +668)** | 50,670 |
| **25K** *(72,410 pos)* | `S0` | 0.0755 [0.0718, 0.0796] | 0.1923 [0.1867, 0.1981] | 10,880 (15.03%) | 2,223 (3.07%) | 3,013 (4.16%) | 56,294 |
| | `C0` | 0.1532 [0.1454, 0.1613] | 0.1867 [0.1805, 0.1928] | — | — | — | — |
| | **`S-Distill`** | **0.0639 [0.0609, 0.0673]** | **0.1986 [0.1930, 0.2042]** | **11,087 (15.31%, +207)** | **2,016 (2.78%, −207)** | **3,238 (4.47%, +225)** | 56,069 |

**Giải mã cơ chế từ Replay (E5–E6):**
1. **Lý do chính làm $\tau$ tăng nằm ở 2 slot đầu:** `S-Distill` cải thiện trực tiếp `Slot-1` và `Slot-2` `target-hit@1` cao nhất trong cả 4 nhánh ở cả 3K (`69.3% / 50.6%`) và 25K (`67.8% / 47.2%`), kéo theo tỷ lệ survival $P(L \ge k)$ tăng đều qua $k=1 \dots 4$.
2. **Sự cộng hưởng của hai nguồn supervision (`CE + KL`) thể hiện rõ ở hai chế độ khác nhau:**
   - Ở **25K** (nơi phân phối `S0` lệch khỏi `F0` nhiều nhất, `JSD=0.0755`), `S-Distill` kéo JSD giảm mạnh **`-0.0116 [-0.0134, -0.0098]` bits (-15.4%)**, thu hồi `+207` vị trí mà `F0` vốn đúng nhưng `S0` mất, đồng thời vẫn tăng thêm `+225` vị trí đúng mới (`F0=0, arm=1`) nhờ nhánh Target CE.
   - Ở **3K** (nơi `F0` và `S0` đã gần nhau sẵn, `JSD=0.0327`), `S-Distill` dịch nhẹ khỏi `F0` (`+0.0058` bits) **theo hướng đúng Target hơn**: số vị trí `S-Distill` đúng trong khi `F0` sai tăng vọt **`+668` vị trí** (`1,623 → 2,291`), giúp `target-hit@1` chung tăng `+0.0093 [+0.0069, +0.0117]` so với `S0` và `+0.0098 [+0.0074, +0.0122]` so với `F0`.

---

## 6. Kết luận tổng thể & Hướng tiếp theo

- **Hiệu quả thực nghiệm của ý tưởng Visual-10% Self-Distillation được xác nhận rõ rệt ở cấp Drafter:** Chỉ cần **148 optimizer steps** trên 1,593 video với 10% visual context (`temporal_spatial`), `S-Distill` **xóa bỏ hoàn toàn sụt giảm acceptance ở 400–3K**, **vượt hẳn Full-visual DFlash 100% ở 3K, 13K, 25K và VideoChair**, **giảm Draft KV cache tới 9.4×**, **tăng tốc draft forward tới 1.55×**, và **bảo toàn nguyên vẹn chất lượng đầu ra** trên cả 4 benchmark.
- **Giới hạn & Khoảng trống còn lại:**
  1. **Chưa tách riêng đóng góp của `CE`, `KL` và `Gate` (Nhóm 3):** Cần train bổ sung các checkpoint đối chứng `target_ce`, `teacher_kl`, `gated`, `gated_mean_scaled` trên cùng 1,593 mẫu / 148 steps để khẳng định vai trò từng thành phần trong hàm loss.
  2. **Nút thắt Target Verifier ở context 13K–25K:** Giảm 90% visual của draft đã giải quyết xong chi phí bộ nhớ và thời gian phía drafter (`141 ms`, `7.8 MB`), nhưng E2E ở 13K–25K vẫn chậm hơn Target AR (`0.74–0.78×`) vì Target vẫn giữ và verify trên toàn bộ 13K–25K KV cache. Muốn đạt E2E speedup `> 1×` ở video dài 13K–25K, bước tiếp theo cần kết hợp tối ưu/nén KV hoặc kernel verify phía Target (hoặc tăng $\tau_{\mathrm{eff}}$ lên mức $> 4–5$) cùng với drafter Visual-10%.

---

## 7. Tài liệu nguồn & Truy vết Artifacts

- Bundle thống kê JSON đầy đủ (toàn bộ CI, quality, survival, hazard, 4-group): [`analysis_bundle.json`](../../results/visual10_selfdistill_eval_20261122/analysis/analysis_bundle.json)
- Dữ liệu gốc Nhóm 1 (per-sample JSONL + summaries): [`results/visual10_selfdistill_eval_20261122/`](../../results/visual10_selfdistill_eval_20261122/) (`vdc50_400`, `vdc50_3000`, `vdc50_13000`, `vdc50_25000`, `videochair`, `vidhalluc`, `mvbench`)
- Dữ liệu gốc Nhóm 2 (100 cặp replay `.jsonl.gz`): [`replay_3k_25k/pairs/`](../../results/visual10_selfdistill_eval_20261122/replay_3k_25k/pairs/)
- Scripts tái lập: [`run_visual10_paired_eval.py`](../../src/analyze/Validate_Sparrow_hypothesises/run_visual10_paired_eval.py) · [`run_visual10_distribution_replay.py`](../../src/analyze/Validate_Sparrow_hypothesises/run_visual10_distribution_replay.py) · [`analyze_visual10_selfdistill_report.py`](../../src/analyze/Validate_Sparrow_hypothesises/analyze_visual10_selfdistill_report.py)
- Hình xuất bản (PNG 300 dpi + PDF vector): [`fig1_vdc50_tau_and_contrasts.png`](figures/fig1_vdc50_tau_and_contrasts.png) · [`fig2_vdc50_speed_and_kv.png`](figures/fig2_vdc50_speed_and_kv.png) · [`fig3_heldout_benchmarks.png`](figures/fig3_heldout_benchmarks.png) · [`fig4_replay_survival_hazard_jsd.png`](figures/fig4_replay_survival_hazard_jsd.png)
