# Tổng hợp Chẩn đoán Toàn diện 3 Checkpoint MSD (Depth 1 · Depth 3 · Depth 5 — Qwen2.5-VL-3B)

Tài liệu nghiên cứu tổng hợp toàn bộ **hồ sơ kiến trúc & huấn luyện (§2)**, **Scorecard C1–C5 (§3)**, **5 nhóm thực nghiệm chẩn đoán chuẩn (`1A`, `1A-FA`, `1B`, `2`, `3`)**, **3 chiều insight bổ sung (`S1`, `S2`, `S3`)**, **đối chứng ghép cặp `D5 − D3` trên Shared-AR (§9)** và **đối soát lịch sử với các bản checkpoint/eval cũ (§10)** trên cùng Target **`Qwen/Qwen2.5-VL-3B-Instruct` (`bf16`)**:
- **`MSD-Qwen2.5VL-3B-d1` (`1L`, 2026-12-08):** `COMPLETE (0 ô thiếu)`, `5,400` ca/cặp (`results/checkpoint_diagnostics_20261208/shared`).
- **`MSD-Qwen2.5VL-3B-d3` (`3L`, 2026-12-17):** `COMPLETE (0 ô thiếu)`, `5,400` ca/cặp, chạy Shared-AR cùng `d5` (`results/checkpoint_diagnostics_msd_d3_d5_20261217/shared`).
- **`MSD-Qwen2.5VL-3B-d5` (`5L`, 2026-12-17):** `COMPLETE (0 ô thiếu)`, `5,400` ca/cặp, chạy Shared-AR cùng `d3` (`results/checkpoint_diagnostics_msd_d3_d5_20261217/shared`).
- **Tổng quy mô dữ liệu:** **`16,200`** ca/cặp trên `VDC-50` (`400 → 25K`), `1A-FA`, `1B` (đến từng tầng `0..4`), `2` (`Replay`), và `3` (`VideoChair 100`, `VidHalluc 100`, `MVBench 500`).

> **Quy ước phần cứng & công bằng:** `msd_d3` và `msd_d5` chạy **Shared-AR** trên cùng GPU tại mỗi phép đo (`RTX 3090` cho `400 SDPA`, `25K SDPA/FA` và cả 3 `Held-out`; `RTX A4000` cho `3K SDPA` và `13K SDPA/FA`), nên mọi so sánh `D5 − D3` (cả `τ` lẫn `ESR/DSR`) đều ghép cặp hoàn toàn. `msd_d1` trước đó chạy `400/3K SDPA` trên `RTX A4000` và `13K/25K/Held-out` trên `NVIDIA L4`. Khi đối chiếu tốc độ (`ESR/DSR`) giữa `d1` và `d3/d5`, luôn đọc kèm cột GPU; các metric `τ_proposal`, `τ_effective`, `Parity`, `Draft KV`, `Group 1B`, `Group 2`, `S1–S3` và `Group 3 Quality` là **bất biến phần cứng**.

## Mục lục (Điều hướng nhanh)

<div class="toc-wrap">

| Phần | Mục | Nội dung chính | Hình / Bảng trọng tâm |
|---|---|---|---|
| **Phần I · Nền tảng & Hồ sơ** | [1. Thiết lập Thực nghiệm & Độ phủ](#1-thiết-lập-thực-nghiệm--độ-phủ-dữ-liệu-complete-33) | Hợp đồng dữ liệu `VDC-50`, 3 bộ Held-out, ma trận `19,200` ca | Bảng 1 |
| | [2. Hồ sơ Kiến trúc, Huấn luyện & Quy mô Tài nguyên](#2-hồ-sơ-kiến-trúc-huấn-luyện--quy-mô-tài-nguyên-1l-vs-3l-vs-5l) | `MSDDraftModel` (`16Q/2KV`), `fc([e; h])`, `1D-RoPE`, KV scaling | **`F0`** · Bảng 2 |
| | [3. Scorecard Tổng hợp C1–C5 (3 Checkpoints)](#3-scorecard-tổng-hợp-c1c5-3-checkpoints) | Bảng chấm điểm 5 chiều trên cùng `epoch=40` | Bảng 3 |
| **Phần II · 5 Nhóm Chẩn đoán** | [4. Nhóm 1A · Visual Retention (SDPA, 400 → 25K)](#4-nhóm-1a--visual-retention-sdpa-400--25k--độ-sụp-đổ-context-dài) | Đường cong 12 chế độ (Rung 0 + Rung 1) & chuyển pha theo `N_vis` | `F1`, `F2`, `F11`, `F12` · Bảng 4.1, 4.2 |
| | [5. Nhóm 1A-FA · Triển khai Thực tế (vdflash_fa vs sdpa)](#5-nhóm-1a-fa--triển-khai-thực-tế-vdflash_fa-vs-sdpa-13k--25k-latency--draft-kv) | `ESR ×`, `DSR ×`, phân rã `Prefill + Verify + Draft` & KV | `F3`, `F4` · Bảng 5.1, 5.2 |
| | [6. Nhóm 1B · VisualCut & Cơ chế Attention theo Tầng](#6-nhóm-1b--visualcut--cơ-chế-attention-sink-theo-tầng-400--25k) | `Full vs Zero vs Cut`, `Visual Mass` từng tầng `L0..L4` | `F5` · Bảng 6 |
| | [7. Nhóm 2 · Fixed-Trajectory Replay (Full vs Cut)](#7-nhóm-2--fixed-trajectory-replay-full-vs-cut-400--25k) | `JSD (bit)`, `Top-1 đổi %`, `Hit@1` trên quỹ đạo AR cố định | `F6` · Bảng 7 |
| | [8. Nhóm 3 · Khái quát hóa Held-out](#8-nhóm-3--khái-quát-hóa-held-out-videochair-vidhalluc-mvbench) | `VideoChair (100)`, `VidHalluc (100)`, `MVBench (500)`, Parity & Quality | `F7`, `F8` · Bảng 8 |
| **Phần III · Cơ chế & Tổng kết** | [9. Insight S1 · S2 · S3 & Đối chứng Ghép cặp D5 − D3](#9-insight-s1--s2--s3--đối-chứng-ghép-cặp-d5--d3-trên-shared-ar) | Slot hazard/survival, tiến trình 3 đoạn, `Zero−Full`/`Cut−Zero` & `D5−D3` | `F9`, `F10` · Bảng 9.1, 9.2 |
| | [10. Đối soát Lịch sử & Kết luận Quy luật theo Depth](#10-đối-soát-lịch-sử-quy-luật-theo-depth--khuyến-nghị) | Đối chiếu `6_10_26` & `2026-12-16` và khuyến nghị chọn depth | Bảng 10 |
| | [11. Phụ lục Bảng CSV, Hình Vẽ & Nguồn Tái Lập](#11-phụ-lục-bảng-csv-hình-vẽ--nguồn-tái-lập) | Trọn bộ `13` CSV, `13` bộ hình 300 dpi & báo cáo đơn lẻ | Links tái lập |

</div>

<div style="page-break-after: always;"></div>

## 1. Thiết lập Thực nghiệm & Độ phủ Dữ liệu (`COMPLETE 3/3`)

Mọi phép đo tuân thủ [Template chẩn đoán](../TEMPLATE_CHAN_DOAN_CHECKPOINT.md) trên `VDC-50` (`50` video × `4` budget `400 / 3,000 / 13,000 / 25,000`, `12` frames @ `200,704` px, `decord`, `max_new_tokens=128`, bootstrap cụm `2,000` lần seed `20261204`) và 3 bộ Held-out (`VideoChair N=100`, `VidHalluc N=100`, `MVBench N=500`, `max_new_tokens=64` cho MVBench).

| Nhóm thực nghiệm | Cấu hình đo | Số ca / checkpoint | Tổng 3 checkpoints | Trạng thái |
|---|---|---:|---:|---|
| `1A` · Visual retention (`SDPA`) | `4` budgets × `7` arms (`Full, Ret75..10, Cut, Zero`) × `50` video | `1,400` | `4,200` | COMPLETE (`0` thiếu) |
| `1A-FA` · Triển khai (`vdflash_fa`) | `2` budgets (`13K, 25K`) × `3` arms (`Full, Ret10, Cut`) × `50` video | `300` | `900` | COMPLETE (`0` thiếu) |
| `1B` · Attention (`Mechanisms`) | `4` budgets × `6` điều kiện (`full, ret75..25, cut, zero`) × `50` video | `1,200` | `3,600` | COMPLETE (`0` thiếu) |
| `2` · Fixed-trajectory replay | `4` budgets × `50` cặp `Full/Cut` (`cap=128` tokens) | `200` | `600` | COMPLETE (`0` thiếu) |
| `3` · Held-out benchmarks | `3` arms (`Full, Ret10, Cut`) × (`100 + 100 + 500`) mẫu | `2,100` | `6,300` | COMPLETE (`0` thiếu) |
| `1A-Rung1` · Fine retention (`SDPA`) | `4` budgets × `5` arms (`Ret20, Ret15, Ret05, Ret02, Ret01`) × `50` video | `1,000` | `3,000` | COMPLETE (`0` thiếu) |
| **Tổng cộng** | *(Tính thêm `200` AR + kiểm định preflight)* | **`6,400`** | **`19,200`** | **COMPLETE (`3/3`)** |

## 2. Hồ sơ Kiến trúc, Huấn luyện & Quy mô Tài nguyên (`1L` vs `3L` vs `5L`)

Cả 3 checkpoint chia sẻ cùng **Target Model** `Qwen/Qwen2.5-VL-3B-Instruct` (`36` tầng, `d=2048`), cùng `DATA_CONTRACT` (`contract_sha256 = 8fad88004af036437e82aa12c4dfec1ad2bf593b6a468b82e75b7a944b645b73`), cùng `rope_mode = 1d`, cùng `epoch = 40` (curriculum `20` ep text + `20` ep visual), cùng đầu chiếu `fc([e_{t+1}; h_last[t]])` và cùng cấu trúc cây suy luận AR **`depth=5, top_k=10, max=59`** — nên mọi khác biệt hành vi phản ánh thuần túy **tác động của chiều sâu drafter (`1L` vs `3L` vs `5L`)**.

![F0 · Hồ sơ Kiến trúc, Huấn luyện & Quy mô Tài nguyên 3 Checkpoint MSD](figures/F0_msd3_architecture_and_training.png)

| Checkpoint | Layers · Heads | Non-Emb / Total Params | `embed_tokens` diff vs `d1` | Peak Draft KV `25K` (`Full → Ret10 → Cut`) | Báo cáo đơn lẻ | Nguồn trọng số |
|---|---:|---:|---:|---|---|---|
| [MSD-Qwen2.5VL-3B-d1](../Baocao_MSD_d1_3B_20261208/bao_cao.md) | `1L · 16Q / 2KV (GQA)` | `85.47M / 396.63M` | `0.0 (mốc gốc)` | `24.27 → 2.58 → 0.17 MiB` | [bao_cao.md](../Baocao_MSD_d1_3B_20261208/bao_cao.md) | `checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d1` |
| [MSD-Qwen2.5VL-3B-d3](../Baocao_MSD_d3_3B_20261217/bao_cao.md) | `3L · 16Q / 2KV (GQA)` | `239.62M / 550.79M` | `0.0 (khớp bit-for-bit)` | `72.80 → 7.73 → 0.50 MiB` | [bao_cao.md](../Baocao_MSD_d3_3B_20261217/bao_cao.md) | `checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d3` |
| [MSD-Qwen2.5VL-3B-d5](../Baocao_MSD_d5_3B_20261217/bao_cao.md) | `5L · 16Q / 2KV (GQA)` | `393.78M / 704.94M` | `0.0 (khớp bit-for-bit)` | `121.33 → 12.88 → 0.82 MiB` | [bao_cao.md](../Baocao_MSD_d5_3B_20261217/bao_cao.md) | `checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d5` |

## 3. Scorecard Tổng hợp C1–C5 (3 Checkpoints)

| Checkpoint | Trạng thái | C1 · Δτ_eff (`Cut − Full`) ở `400 / 25K` | C2 · Replay 25K (`JSD / Top-1 đổi / ΔHit@1`) | C3 · Bền vững Full (`13K/400 · 25K/400`) | C4 · ESR FA đỉnh (GPU) | C5 · Held-out (`ô điểm · Parity`) |
|---|---|---|---|---|---|---|
| [MSD-d1 (1L)](../Baocao_MSD_d1_3B_20261208/bao_cao.md) | COMPLETE | `+0.473 [+0.387, +0.557]` / `+1.803 [+1.730, +1.873]` | 0.8516 bit / 93.1% / +40.21 pp | 0.507× · 0.474× | 1.109× (DSR 1.301× · 13K Cut, L4) | 9/9 · 27.0%–100.0% |
| [MSD-d3 (3L)](../Baocao_MSD_d3_3B_20261217/bao_cao.md) | COMPLETE | `+1.363 [+1.263, +1.470]` / `+2.382 [+2.167, +2.586]` | 0.9260 bit / 97.7% / +46.82 pp | 0.449× · 0.422× | 1.016× (DSR 1.141× · 25K Cut, 3090) | 9/9 · 24.0%–100.0% |
| [MSD-d5 (5L)](../Baocao_MSD_d5_3B_20261217/bao_cao.md) | COMPLETE | `+0.748 [+0.670, +0.826]` / `+2.655 [+2.456, +2.839]` | 0.9215 bit / 96.8% / +50.55 pp | 0.388× · 0.343× | 1.019× (DSR 1.148× · 25K Cut, 3090) | 9/9 · 24.0%–100.0% |

## 4. Nhóm 1A · Visual Retention (`SDPA`, `400 → 25K`) & Độ sụp đổ Context Dài

![F1 · So sánh τ_effective (Full vs Cut) qua 4 budget & Đường cong Retention 25K](figures/F1_msd3_visual_cut_sweep.png)

![F2 · Độ bền vững context dài Full & Ma trận Retention 25K](figures/F2_msd3_long_context_collapse.png)

![F11 · Đường cong Visual Retention 12 chế độ (Rung 0 + Rung 1) qua cả 4 Context Length (400 → 25K)](figures/F11_msd3_retention_4contexts.png)

![F12 · Quy luật sụp đổ theo Số Visual Tokens tuyệt đối N_vis (Rung 0 + Rung 1)](figures/F12_msd3_retention_vs_nvis.png)

### 4.1. Tổng hợp Rung 0 (`Full, Ret75..10, Cut, Zero`) qua 4 Context Length

| Checkpoint | `400` Full → Cut (`Δτ`) | `3K` Full → Cut (`Δτ`) | `13K` Full → Cut (`Δτ`) | `25K` Full → Cut (`Δτ`) | `25K` Ret75 / Ret50 / Ret25 | `25K` Ret10 / Zero |
|---|---|---|---|---|---|---|
| [MSD-d1 (1L)](../Baocao_MSD_d1_3B_20261208/bao_cao.md) | 3.273 → 3.746 (+0.473) | 2.281 → 3.533 (+1.253) | 1.659 → 3.349 (+1.690) | 1.550 → 3.353 (+1.803) | 1.590 / 1.701 / 2.009 | 2.289 / 2.734 |
| [MSD-d3 (3L)](../Baocao_MSD_d3_3B_20261217/bao_cao.md) | 2.902 → 4.265 (+1.363) | 1.743 → 3.761 (+2.018) | 1.305 → 2.781 (+1.477) | 1.226 → 3.608 (+2.382) | 1.266 / 1.323 / 1.406 | 1.881 / 1.214 |
| [MSD-d5 (5L)](../Baocao_MSD_d5_3B_20261217/bao_cao.md) | 3.703 → 4.451 (+0.748) | 2.059 → 4.192 (+2.133) | 1.437 → 3.198 (+1.762) | 1.269 → 3.924 (+2.655) | 1.318 / 1.442 / 1.635 | 2.162 / 1.289 |

**Phân tích Nhóm 1A (hai chế độ tách biệt giữa `Full` và `Cut` theo chiều sâu):**
- **Ở context ngắn (`400 Full`) và ở mọi ngưỡng `Cut` (`400 / 3K / 25K`), `MSD-d5` dẫn đầu toàn bảng về $\tau_{\text{eff}}$:** `400 Full` tăng từ `3.273` (`1L`) lên `3.703` (`5L`); `Cut` đạt `4.451` (`400`), `4.192` (`3K`), `3.924` (`25K`). Riêng `MSD-d3` có `400 Full` thấp hơn `d1` (`2.902` vs `3.273`) nhưng vượt `d1` khi `Cut` (`4.265` vs `3.746` ở `400`; `3.608` vs `3.353` ở `25K`).
- **Ở context dài `Full` (`13K` & `25K`), chiều sâu lớn không chống được sụp đổ mà còn sụp sâu hơn:** `25K Full` tụt về `1.550` (`d1`, `0.474×`), `1.226` (`d3`, `0.422×`) và `1.269` (`d5`, `0.343×`). Ngược lại, mức hồi phục `Δτ(Cut − Full)` tại `25K` tăng đơn điệu theo depth: **`+1.803` (`1L`) → `+2.382` (`3L`) → `+2.655` (`5L`)**.

### 4.2. Khảo sát Mật độ cao Rung 1 (`Ret20, Ret15, Ret05, Ret02, Ret01`) & Điểm chuyển pha theo `N_vis`

| Budget (`N_vis Full`) | Checkpoint | `Ret20` | `Ret15` | `Ret10` *(Rung 0)* | `Ret05` | `Ret02` | `Ret01` | `Cut` *(Rung 0)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `400` (~399) | [MSD-d1 (1L)](../Baocao_MSD_d1_3B_20261208/bao_cao.md) | 3.704 | 3.688 | 3.726 | 3.718 | 3.722 | 3.720 | 3.746 |
|  | [MSD-d3 (3L)](../Baocao_MSD_d3_3B_20261217/bao_cao.md) | 3.617 | 3.770 | 3.921 | 4.013 | 4.126 | 4.211 | 4.265 |
|  | [MSD-d5 (5L)](../Baocao_MSD_d5_3B_20261217/bao_cao.md) | 4.138 | 4.191 | 4.270 | 4.392 | 4.477 | 4.454 | 4.451 |
| `3K` (~3,082) | [MSD-d1 (1L)](../Baocao_MSD_d1_3B_20261208/bao_cao.md) | 2.879 | 3.012 | 3.289 | 3.425 | 3.471 | 3.487 | 3.533 |
|  | [MSD-d3 (3L)](../Baocao_MSD_d3_3B_20261217/bao_cao.md) | 2.586 | 2.676 | 2.841 | 3.119 | 3.389 | 3.495 | 3.761 |
|  | [MSD-d5 (5L)](../Baocao_MSD_d5_3B_20261217/bao_cao.md) | 3.292 | 3.480 | 3.676 | 3.832 | 4.043 | 4.121 | 4.192 |
| `13K` (~13,362) | [MSD-d1 (1L)](../Baocao_MSD_d1_3B_20261208/bao_cao.md) | 2.267 | 2.311 | 2.407 | 2.742 | 3.222 | 3.291 | 3.349 |
|  | [MSD-d3 (3L)](../Baocao_MSD_d3_3B_20261217/bao_cao.md) | 1.804 | 2.004 | 2.247 | 2.461 | 2.655 | 2.733 | 2.781 |
|  | [MSD-d5 (5L)](../Baocao_MSD_d5_3B_20261217/bao_cao.md) | 2.117 | 2.201 | 2.401 | 2.814 | 3.129 | 3.132 | 3.198 |
| `25K` (~24,679) | [MSD-d1 (1L)](../Baocao_MSD_d1_3B_20261208/bao_cao.md) | 2.084 | 2.164 | 2.289 | 2.445 | 2.899 | 3.262 | 3.353 |
|  | [MSD-d3 (3L)](../Baocao_MSD_d3_3B_20261217/bao_cao.md) | 1.496 | 1.618 | 1.881 | 2.329 | 2.579 | 2.887 | 3.608 |
|  | [MSD-d5 (5L)](../Baocao_MSD_d5_3B_20261217/bao_cao.md) | 1.741 | 1.873 | 2.162 | 2.592 | 3.283 | 3.522 | 3.924 |

**Phát hiện chính từ Rung 1 (`15 arms × 4 budgets`, `results/checkpoint_diagnostics_msd_rung1_20261217/shared`):**
- **Điểm gãy không cố định theo `% retention`, mà dịch sang trái theo chiều tăng context và neo vào số visual tokens tuyệt đối `N_vis ≈ 150–600`:** Tại `400`, `Ret20` chỉ còn `~80` tokens nên `d1` đã bão hòa gần `Cut` (`3.704` vs `3.746`), còn `d3/d5` vẫn tăng đều tới `Ret01` (`4.5` tokens: `4.211 / 4.454`). Ngược lại ở `25K`, `Ret10` vẫn còn `~2,468` tokens (chưa đủ cứu); cú nhảy dựng đứng xảy ra từ **`Ret05` (`1,235` tokens) → `Ret02` (`494` tokens) → `Ret01` (`247` tokens)**: `d1` tăng `2.445 → 2.899 → 3.262`, `d3` tăng `2.329 → 2.579 → 2.887`, và `d5` bứt mạnh nhất **`2.592 → 3.283 → 3.522`** (`+0.930` chỉ trong đoạn `5% → 1%`).
- **Khoảng hở còn lại ngay cả ở `Ret01` (`25K`):** Với `~247` visual tokens còn giữ tại `25K Ret01`, `d1` gần chạm `Cut` (`3.262` vs `3.353`, hụt `0.091`), trong khi `d3` và `d5` vẫn còn khoảng hở lần lượt `0.721` (`2.887` vs `3.608`) và `0.402` (`3.522` vs `3.924`) — khẳng định các tầng sâu `3L/5L` nhạy với ngay cả vài trăm visual tokens cuối cùng.

## 5. Nhóm 1A-FA · Triển khai Thực tế (`vdflash_fa` vs `sdpa`, `13K` & `25K`), Latency & Draft KV

![F3 · Speedup ESR qua SDPA và vdflash_fa](figures/F3_msd3_speedup_all_budgets.png)

![F4 · Decode Speedup DSR, Draft KV Cache và Phân rã Latency 25K FA](figures/F4_msd3_dsr_and_kv.png)

### 5.1. Bảng so sánh triển khai `vdflash_fa` (`13K` & `25K`) và Draft KV Cache

| Checkpoint (`GPU 13K / 25K`) | `13K` Full (`τ / ESR / DSR`) | `13K` Ret10 (`τ / ESR / DSR`) | `13K` Cut (`τ / ESR / DSR`) | `25K` Full (`τ / ESR / DSR`) | `25K` Ret10 (`τ / ESR / DSR`) | `25K` Cut (`τ / ESR / DSR`) | Draft KV `25K` (`F → R10 → C` MiB) |
|---|---|---|---|---|---|---|---|
| [MSD-d1 (1L)](../Baocao_MSD_d1_3B_20261208/bao_cao.md) (`L4`) | 1.664 / **0.788×** / 0.618× | 2.384 / **0.960×** / 0.917× | 3.366 / **1.109×** / 1.301× | 1.555 / **0.809×** / 0.543× | 2.310 / **0.965×** / 0.883× | 3.384 / **1.069×** / 1.306× | `24.27 → 2.58 → 0.17` |
| [MSD-d3 (3L)](../Baocao_MSD_d3_3B_20261217/bao_cao.md) (`A4000/3090`) | 1.305 / **0.638×** / 0.347× | 2.244 / **0.921×** / 0.815× | 2.781 / **0.983×** / 1.061× | 1.225 / **0.568×** / 0.224× | 1.875 / **0.852×** / 0.560× | 3.581 / **1.016×** / 1.141× | `72.80 → 7.73 → 0.50` |
| [MSD-d5 (5L)](../Baocao_MSD_d5_3B_20261217/bao_cao.md) (`A4000/3090`) | 1.434 / **0.581×** / 0.292× | 2.378 / **0.905×** / 0.782× | 3.196 / **0.999×** / 1.116× | 1.261 / **0.491×** / 0.175× | 2.160 / **0.863×** / 0.581× | 3.878 / **1.019×** / 1.148× | `121.33 → 12.88 → 0.82` |

### 5.2. Phân rã Latency `AR vs Spec` (`vdflash_fa` vs `sdpa` tại `25K`) & Peak VRAM

| Checkpoint (`GPU 25K`) | `25K SDPA` Cut (`ESR / DSR`) | `25K FA` Full: `AR / Spec` (`Prefill + Verify + Draft` s) | `25K FA` Cut: `AR / Spec` (`Prefill + Verify + Draft` s) | Peak VRAM `25K FA` (GiB) |
|---|---|---|---|---|
| [MSD-d1 (1L)](../Baocao_MSD_d1_3B_20261208/bao_cao.md) (`L4`) | 0.930× / 0.795× | 20.34 / 25.15 (`14.75 + 5.92 + 4.24`) | 20.34 / 19.03 (`14.69 + 2.73 + 1.50`) | 15.16 |
| [MSD-d3 (3L)](../Baocao_MSD_d3_3B_20261217/bao_cao.md) (`3090`) | 0.798× / 0.489× | 10.11 / 17.81 (`7.94 + 3.63 + 6.15`) | 10.11 / 9.99 (`7.92 + 1.32 + 0.71`) | 14.80 |
| [MSD-d5 (5L)](../Baocao_MSD_d5_3B_20261217/bao_cao.md) (`3090`) | 0.817× / 0.514× | 10.11 / 20.62 (`7.94 + 3.49 + 9.09`) | 10.11 / 9.95 (`7.93 + 1.20 + 0.79`) | 14.80 |

**Phân tích triển khai 1A-FA:**
- **Độ trễ `Draft Forward` phình mạnh theo depth, gần như xóa sạch lợi thế $\tau_{\text{eff}}$ của `3L/5L` ở `Full`:** Tại `25K FA Full` trên `RTX 3090`, riêng pha `Draft` của `d3` tốn `6.15s` và `d5` tốn `9.09s` (gần bằng toàn bộ thời gian AR `10.11s`!), kéo `ESR` xuống `0.568×` (`d3`) và `0.491×` (`d5`).
- **Khi `Cut + vdflash_fa`, `Draft` rút `~7–11×` và cả 3 depth đều vượt ngưỡng `1.0×` tại `25K`:** `d3` giảm `Draft` xuống `0.71s` (`ESR = 1.016×`, `DSR = 1.141×`); `d5` giảm `Draft` xuống `0.79s` (`ESR = 1.019×`, `DSR = 1.148×`).

## 6. Nhóm 1B · VisualCut & Cơ chế Attention Sink theo Tầng (`400 → 25K`)

![F5 · Attention Sink & Phân bố Visual Attention theo tầng Draft](figures/F5_msd3_attention_sinks.png)

| Checkpoint | `400` `τ_eff` (`F / Z / C`) | `25K` `τ_eff` (`F / Z / C`) | `Visual Mass` `400 → 3K → 13K → 25K Full` (%) | `25K` `Visual Mass` (`Full vs Zero`) | `25K` `Gen Target` (`Full → Cut`) | `25K` `Curr Draft` (`Full → Cut`) |
|---|---|---|---|---|---|---|
| [MSD-d1 (1L)](../Baocao_MSD_d1_3B_20261208/bao_cao.md) | 3.273 / 3.764 / 3.746 | 1.550 / 2.734 / 3.353 | 17.1 → 41.4 → 66.8 → 75.3 | 75.3% / 54.3% | 10.6% → 17.4% | 7.5% → 17.8% |
| [MSD-d3 (3L)](../Baocao_MSD_d3_3B_20261217/bao_cao.md) | 2.902 / 4.246 / 4.265 | 1.226 / 1.214 / 3.608 | 18.9 → 47.8 → 78.5 → 83.4 | 83.4% / 82.2% | 4.5% → 25.4% | 0.8% → 16.1% |
| [MSD-d5 (5L)](../Baocao_MSD_d5_3B_20261217/bao_cao.md) | 3.703 / 3.901 / 4.451 | 1.269 / 1.289 / 3.924 | 17.4 → 55.2 → 76.4 → 82.6 | 82.6% / 86.6% | 10.8% → 31.9% | 3.4% → 19.4% |

**Bằng chứng cơ chế Group 1B (vì sao `d3`/`d5` bị attention sink nặng hơn `d1` ở `25K`):**
- **Chiều sâu tăng kéo theo `Visual Mass` ở `25K Full` và `25K Zero` tăng mạnh hơn:** Trong khi `d1` giữ `Visual Mass 25K Full = 75.3%` và giảm còn `54.3%` ở `Zero`, thì `d3` vọt lên `83.4%` (`Zero = 82.2%`) và `d5` đạt `82.6%` (`Zero = 86.6%`). Kết quả là tại `25K Full`, tỷ trọng chú ý còn lại cho `Gen Target` + `Curr Draft` ở `d3` chỉ còn `5.3%` và `d5` còn `14.2%`.
- **Phân bố theo từng tầng Draft (`25K Full`, `F5c`):** `MSD-d1 (1L)`: L0=75.2%; `MSD-d3 (3L)`: L0=97.8%, L1=70.8%, L2=81.5%; `MSD-d5 (5L)`: L0=95.7%, L1=71.2%, L2=71.2%, L3=77.1%, L4=97.1% — các tầng giữa/sâu không lọc bớt visual sink mà duy trì/khuếch đại attention đổ vào visual keys.

## 7. Nhóm 2 · Fixed-Trajectory Replay (`Full vs Cut`, `400 → 25K`)

![F6 · Replay Fixed-Trajectory Full vs Cut](figures/F6_msd3_replay_mechanics.png)

| Checkpoint | `400` (`JSD / Top-1 đổi / Full→Cut Hit@1 / Δ`) | `3K` (`JSD / Top-1 đổi / Full→Cut Hit@1 / Δ`) | `13K` (`JSD / Top-1 đổi / Full→Cut Hit@1 / Δ`) | `25K` (`JSD / Top-1 đổi / Full→Cut Hit@1 / Δ [CI]`) |
|---|---|---|---|---|
| [MSD-d1 (1L)](../Baocao_MSD_d1_3B_20261208/bao_cao.md) | 0.1616 / 37.5% / 43.6%→52.6% (+9.01 pp) | 0.5564 / 72.4% / 20.6%→48.8% (+28.25 pp) | 0.7963 / 88.8% / 9.0%→46.2% (+37.17 pp) | 0.8516 / 93.1% / 6.1%→46.3% (**+40.21** [+38.69, +41.63]) |
| [MSD-d3 (3L)](../Baocao_MSD_d3_3B_20261217/bao_cao.md) | 0.3571 / 56.4% / 36.8%→61.3% (+24.52 pp) | 0.7998 / 89.2% / 9.9%→52.7% (+42.82 pp) | 0.8658 / 97.2% / 2.2%→31.3% (+29.16 pp) | 0.9260 / 97.7% / 2.1%→49.0% (**+46.82** [+42.19, +50.89]) |
| [MSD-d5 (5L)](../Baocao_MSD_d5_3B_20261217/bao_cao.md) | 0.1874 / 39.6% / 51.1%→64.7% (+13.54 pp) | 0.6542 / 81.8% / 17.6%→58.4% (+40.79 pp) | 0.8491 / 93.2% / 5.3%→39.0% (+33.69 pp) | 0.9215 / 96.8% / 2.8%→53.4% (**+50.55** [+46.66, +54.03]) |

**Phân tích Nhóm 2:**
- Tại `400`, `MSD-d5` đạt `Replay Hit@1 Full = 51.14%` (cao hơn `d1` `43.62%` và `d3` `36.82%`), xác nhận thêm tầng tăng độ chính xác next-token khi context chưa ngập visual.
- Tại `25K`, sự lệch phân phối (`JSD = 0.852–0.926` bit, `Top-1 đổi 93.1%–97.7%`) đẩy `Hit@1 Full` của `d3/d5` xuống `2.15% / 2.81%`, và `Cut` khôi phục thẳng lên **`48.97% / 53.36%`** (`+46.82` / **`+50.55 pp`**).

## 8. Nhóm 3 · Khái quát hóa Held-out (`VideoChair`, `VidHalluc`, `MVBench`)

![F7 · Held-out τ_effective và Speedup ESR trên 3 checkpoints MSD](figures/F7_msd3_heldout_tau_speed.png)

![F8 · Held-out DSR, Parity và Sai khác Chất lượng](figures/F8_msd3_heldout_quality_parity.png)

| Checkpoint (`GPU`) | VideoChair `τ_eff` (F / R10 / C) | VideoChair `ESR · DSR · Parity · ΔRecall / ΔROUGE-L` | VidHalluc `τ_eff` (F / R10 / C) | VidHalluc `ESR · DSR · Parity · ΔAcc` | MVBench `τ_eff` (F / R10 / C) | MVBench `ESR · DSR · Parity · ΔAcc` |
|---|---|---|---|---|---|---|
| [MSD-d1 (1L)](../Baocao_MSD_d1_3B_20261208/bao_cao.md) (`L4`) | 2.465 / 3.590 / 3.654 | 1.12–1.54× · 1.15–1.68× · 27–30% · -0.004..-0.003 (3/3) · RL +0.001..+0.002 | 2.757 / 4.211 / 4.228 | 1.00–1.11× · 1.03–1.37× · 91–94% · 0.000 (3/3) | 1.715 / 2.497 / 2.616 | 0.94–0.99× · 0.63–0.86× · 100–100% · 0.000 (3/3) |
| [MSD-d3 (3L)](../Baocao_MSD_d3_3B_20261217/bao_cao.md) (`3090`) | 2.305 / 3.327 / 4.213 | 0.72–1.18× · 0.67–1.25× · 24–30% · -0.004..+0.002 (3/3) · RL +0.001..+0.004 | 1.961 / 3.348 / 4.237 | 0.80–0.98× · 0.47–0.95× · 91–93% · 0.000 (3/3) | 1.533 / 3.794 / 5.144 | 0.87–0.96× · 0.30–0.61× · 100–100% · 0.000 (3/3) |
| [MSD-d5 (5L)](../Baocao_MSD_d5_3B_20261217/bao_cao.md) (`3090`) | 2.469 / 3.974 / 4.443 | 0.68–1.15× · 0.63–1.21× · 24–32% · -0.003..+0.001 (3/3) · RL +0.001..+0.002 | 2.208 / 4.052 / 4.731 | 0.77–0.98× · 0.43–0.95× · 94–95% · 0.000 (3/3) | 1.441 / 3.213 / 3.021 | 0.84–0.95× · 0.25–0.59× · 100–100% · 0.000 (3/3) |

## 9. Insight `S1 · S2 · S3` & Đối chứng Ghép cặp `D5 − D3` trên Shared-AR

![F9 · Insight S1: Rủi ro trượt tại Slot 1 và Prefix Survival 25K](figures/F9_msd3_s1_slot_survival.png)

![F10 · Insight S2 & S3: Tiến trình câu 3 phần và Bóc tách Zero vs Cut 25K](figures/F10_msd3_s2_s3_dynamics.png)

### 9.1. Bảng Insight `S1`, `S2`, `S3` tại `25K`

| Checkpoint | **S1 · Replay 25K** Slot-1 Hazard (`F → C`) | **S1 · Replay 25K** Survival @Slot-3 (`F → C`) | **S1 · Free 25K** Slot-1 Hazard (`F → C`) | **S2 · 25K Output 3 phần** `τ_eff Full` (`Đầu / Giữa / Cuối`) | **S2 · 25K** `0-accept` (`F → C`) | **S3 · 25K** `Δ(Zero−Full)` / `Δ(Cut−Zero)` |
|---|---|---|---|---|---|---|
| [MSD-d1 (1L)](../Baocao_MSD_d1_3B_20261208/bao_cao.md) | 81.8% → 40.2% | 0.1% → 11.1% | 54.1% → 8.2% | 1.56 / 1.55 / 1.53 | 54.1% → 8.2% | `+1.184` / `+0.619` |
| [MSD-d3 (3L)](../Baocao_MSD_d3_3B_20261217/bao_cao.md) | 94.2% → 37.9% | 0.0% → 16.5% | 77.7% → 11.5% | 1.20 / 1.22 / 1.25 | 77.7% → 11.5% | `-0.011` / `+2.394` |
| [MSD-d5 (5L)](../Baocao_MSD_d5_3B_20261217/bao_cao.md) | 90.9% → 35.2% | 0.0% → 17.9% | 75.0% → 6.4% | 1.21 / 1.27 / 1.32 | 75.0% → 6.4% | `+0.020` / `+2.635` |

**Phát hiện cơ chế nổi bật từ `S3`:** Trên `d1`, phần lớn cứu vãn đến từ xóa feature (`Zero − Full = +1.184`, `65.7%`), trong khi trên **`d3` và `d5` tại `25K`**, **`Zero` hầu như không cứu được gì (`Zero − Full = -0.012` và `+0.020`)** — gần như **100% hồi phục đến từ `Cut − Zero` (`+2.394` ở `d3` và `+2.635` ở `d5`)**, khớp hoàn toàn với quan sát `1B` rằng `d3/d5 Zero` vẫn rót `79.6%–83.9%` attention mass vào các visual keys rỗng!

### 9.2. Đối chứng Ghép cặp Hoàn hảo `D5 − D3` (Shared-AR trên cùng GPU)

| Dataset | Budget | GPU | Contrast | `Δτ_effective` (95% CI) | `ΔDSR` (95% CI) | `ΔESR` (95% CI) |
|---|---:|---|---|---|---|---|
| `vdc_sdpa` | 400 | 3090 | `D5_Full - D3_Full` | +0.801 [+0.716, +0.877] | +0.129x [+0.104, +0.152] | +0.119x [+0.096, +0.138] |
| `vdc_sdpa` | 400 | 3090 | `D5_Cut - D3_Cut` | +0.186 [+0.106, +0.267] | -0.076x [-0.112, -0.044] | -0.061x [-0.090, -0.036] |
| `vdc_sdpa` | 400 | 3090 | `D5_Zero - D3_Zero` | -0.345 [-0.440, -0.252] | -0.222x [-0.259, -0.187] | -0.190x [-0.217, -0.163] |
| `vdc_sdpa` | 3000 | A4000 | `D5_Full - D3_Full` | +0.316 [+0.285, +0.349] | +0.018x [+0.008, +0.028] | +0.016x [+0.008, +0.026] |
| `vdc_sdpa` | 3000 | A4000 | `D5_Cut - D3_Cut` | +0.431 [+0.267, +0.597] | +0.003x [-0.055, +0.061] | +0.019x [-0.016, +0.055] |
| `vdc_sdpa` | 3000 | A4000 | `D5_Zero - D3_Zero` | +0.200 [+0.134, +0.267] | -0.058x [-0.078, -0.037] | -0.036x [-0.051, -0.021] |
| `vdc_sdpa` | 13000 | A4000 | `D5_Full - D3_Full` | +0.132 [+0.110, +0.153] | -0.015x [-0.019, -0.012] | -0.025x [-0.030, -0.019] |
| `vdc_sdpa` | 13000 | A4000 | `D5_Cut - D3_Cut` | +0.417 [+0.198, +0.662] | +0.058x [+0.010, +0.111] | +0.029x [+0.002, +0.059] |
| `vdc_sdpa` | 13000 | A4000 | `D5_Zero - D3_Zero` | +0.121 [+0.104, +0.139] | -0.017x [-0.020, -0.015] | -0.026x [-0.031, -0.022] |
| `vdc_sdpa` | 25000 | 3090 | `D5_Full - D3_Full` | +0.044 [+0.025, +0.062] | -0.016x [-0.018, -0.014] | -0.035x [-0.039, -0.031] |
| `vdc_sdpa` | 25000 | 3090 | `D5_Cut - D3_Cut` | +0.316 [+0.209, +0.419] | +0.025x [+0.010, +0.039] | +0.019x [+0.008, +0.031] |
| `vdc_sdpa` | 25000 | 3090 | `D5_Zero - D3_Zero` | +0.075 [+0.059, +0.092] | -0.013x [-0.015, -0.011] | -0.029x [-0.033, -0.025] |
| `vdc_vdflash_fa` | 13000 | A4000 | `D5_Full - D3_Full` | +0.129 [+0.107, +0.152] | -0.054x [-0.060, -0.049] | -0.057x [-0.063, -0.052] |
| `vdc_vdflash_fa` | 13000 | A4000 | `D5_Ret10 - D3_Ret10` | +0.135 [+0.050, +0.213] | -0.033x [-0.062, -0.007] | -0.016x [-0.028, -0.004] |
| `vdc_vdflash_fa` | 13000 | A4000 | `D5_Cut - D3_Cut` | +0.416 [+0.189, +0.657] | +0.055x [-0.030, +0.144] | +0.017x [-0.008, +0.043] |
| `vdc_vdflash_fa` | 25000 | 3090 | `D5_Full - D3_Full` | +0.037 [+0.017, +0.057] | -0.050x [-0.053, -0.047] | -0.077x [-0.082, -0.073] |
| `vdc_vdflash_fa` | 25000 | 3090 | `D5_Ret10 - D3_Ret10` | +0.286 [+0.242, +0.328] | +0.021x [+0.009, +0.032] | +0.011x [+0.004, +0.017] |
| `vdc_vdflash_fa` | 25000 | 3090 | `D5_Cut - D3_Cut` | +0.297 [+0.190, +0.403] | +0.007x [-0.031, +0.043] | +0.003x [-0.006, +0.013] |
| `videochair` | heldout | 3090 | `D5_Full - D3_Full` | +0.164 [+0.125, +0.203] | -0.043x [-0.063, -0.024] | -0.038x [-0.055, -0.021] |
| `videochair` | heldout | 3090 | `D5_Ret10 - D3_Ret10` | +0.647 [+0.590, +0.704] | +0.079x [+0.059, +0.102] | +0.059x [+0.044, +0.075] |
| `videochair` | heldout | 3090 | `D5_Cut - D3_Cut` | +0.231 [+0.173, +0.288] | -0.038x [-0.070, -0.004] | -0.027x [-0.047, -0.007] |
| `vidhalluc` | heldout | 3090 | `D5_Full - D3_Full` | +0.247 [+0.068, +0.409] | -0.043x [-0.063, -0.026] | -0.027x [-0.038, -0.016] |
| `vidhalluc` | heldout | 3090 | `D5_Ret10 - D3_Ret10` | +0.704 [+0.506, +0.903] | +0.016x [-0.011, +0.042] | +0.007x [-0.004, +0.017] |
| `vidhalluc` | heldout | 3090 | `D5_Cut - D3_Cut` | +0.494 [+0.293, +0.701] | +0.000x [-0.039, +0.041] | -0.005x [-0.015, +0.005] |
| `mvbench` | heldout | 3090 | `D5_Full - D3_Full` | -0.092 [-0.124, -0.063] | -0.056x [-0.060, -0.051] | -0.033x [-0.036, -0.030] |
| `mvbench` | heldout | 3090 | `D5_Ret10 - D3_Ret10` | -0.581 [-0.724, -0.442] | -0.005x [-0.014, +0.005] | -0.004x [-0.006, -0.001] |
| `mvbench` | heldout | 3090 | `D5_Cut - D3_Cut` | -2.123 [-2.323, -1.909] | -0.019x [-0.032, -0.006] | -0.006x [-0.008, -0.004] |

## 10. Đối soát Lịch sử, Quy luật theo Depth & Khuyến nghị

| Bộ thực nghiệm | `d1` (`400 / 25K Full / 25K Cut`) | `d3` (`400 / 25K Full / 25K Cut`) | `d5` (`400 / 25K Full / 25K Cut`) | Ghi chú kiểm chứng |
|---|---|---|---|---|
| Báo cáo cũ (`6_10_26`) | Ước lượng `τ ≈ 0.15–0.20` | `τ = 0.000` (bug eval) | `τ = 0.379` | Harness eval cũ bị lỗi 0-shift & không KV cache |
| Bộ `M-RoPE` (`2026-12-16`) | `3.273 / 1.550 / 3.353` | `1.131 / 1.114 / 1.127` | `1.195 / 1.183 / 1.158` | Checkpoint `d3/d5` cũ bị lệch alignment trong lúc train |
| **Bộ chuẩn hóa (`2026-12-17`, `1D-RoPE, ep40`)** | **`3.273 / 1.550 / 3.353`** | **`2.902 / 1.226 / 3.608`** | **`3.703 / 1.269 / 3.924`** | **`COMPLETE 3/3` — khôi phục hoàn toàn và cùng `DATA_CONTRACT`** |

**Kết luận & Khuyến nghị chọn Depth cho MSD-Qwen2.5-VL-3B:**
1. **Không có một depth thắng tuyệt đối mọi chiều:** Tăng depth từ `1L → 3L → 5L` giúp **tăng $\tau_{\text{eff}}$ ở short context (`400`) và khi `Cut` visual** (`d5` đạt đỉnh `3.703` Full / `4.451` Cut ở `400` và `3.924` ở `25K Cut`), nhưng đồng thời làm **Visual Sink nặng hơn ở `Full` context dài** và làm **chi phí Draft Forward + Draft KV tăng tuyến tính `1 : 3 : 5`** (`24.27 → 72.80 → 121.33 MiB`).
2. **Khuyến nghị triển khai thực tế:** Nếu mục tiêu là **tối đa speedup end-to-end trên GPU nhỏ / long-context (`13K–25K`)**, chọn **`MSD-d1` (`1L`)** vì `Draft` chỉ mất `1.50s` (`Cut`) và Draft KV nhẹ nhất (`24.27 MiB → 0.17 MiB`). Nếu ưu tiên **độ dài chấp nhận $\tau_{\text{eff}}$ tối đa ở video ngắn/trung bình hoặc kết hợp `VisualCut` + `vdflash_fa`**, chọn **`MSD-d5` (`5L`)** (`ESR = 1.019× / DSR = 1.148×` ở `25K FA Cut`, `τ_eff = 4.443` VideoChair Cut, `4.731` VidHalluc Cut).

## 11. Phụ lục Bảng CSV, Hình Vẽ & Nguồn Tái Lập

- **13 bảng CSV (`tables/`):** [msd_profiles.csv](tables/msd_profiles.csv) · [msd_scorecard.csv](tables/msd_scorecard.csv) · [msd_sweep_sdpa.csv](tables/msd_sweep_sdpa.csv) · [msd_retention_dense_rung1.csv](tables/msd_retention_dense_rung1.csv) · [msd_deployment_fa.csv](tables/msd_deployment_fa.csv) · [msd_paired_d5_d3.csv](tables/msd_paired_d5_d3.csv) · [msd_attention_summary.csv](tables/msd_attention_summary.csv) · [msd_attention_layers.csv](tables/msd_attention_layers.csv) · [msd_replay_summary.csv](tables/msd_replay_summary.csv) · [msd_heldout_summary.csv](tables/msd_heldout_summary.csv) · [msd_s1_slots_25k.csv](tables/msd_s1_slots_25k.csv) · [msd_s2_thirds_25k.csv](tables/msd_s2_thirds_25k.csv) · [msd_s3_zero_cut_25k.csv](tables/msd_s3_zero_cut_25k.csv).
- **13 bộ hình 300 dpi (PDF + PNG, `figures/`):** `F0` (Kiến trúc & Quy mô) · `F1` (Cut vs Full & Sweep 25K) · `F2` (Long-context Collapse) · `F3` (ESR SDPA & FA) · `F4` (DSR, KV & Latency) · `F5` (Attention Sinks & Layer Profile) · `F6` (Replay) · `F7` (Held-out τ & ESR) · `F8` (Held-out DSR, Parity & Quality) · `F9` (S1 Slots) · `F10` (S2 Thirds & S3 Zero/Cut) · **`F11` (Rung 0 + Rung 1 · Đường cong Retention 12 chế độ)** · **`F12` (Rung 1 · Chuyển pha theo N_vis)**.
- **Báo cáo đơn lẻ & đối chứng:** [MSD-d1 (2026-12-08)](../Baocao_MSD_d1_3B_20261208/bao_cao.md) · [MSD-d3 (2026-12-17)](../Baocao_MSD_d3_3B_20261217/bao_cao.md) · [MSD-d5 (2026-12-17)](../Baocao_MSD_d5_3B_20261217/bao_cao.md) · [Siêu tổng hợp 7 checkpoints](../Sieu_tonghop_danhgia_checkpoints/README.md) · [Template chẩn đoán](../TEMPLATE_CHAN_DOAN_CHECKPOINT.md).
