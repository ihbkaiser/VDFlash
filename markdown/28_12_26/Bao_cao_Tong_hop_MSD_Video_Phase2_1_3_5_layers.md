# Tổng hợp Chẩn đoán Toàn diện 3 Checkpoint MSD Video Phase-2 (Depth 1 · Depth 3 · Depth 5 — Qwen2.5-VL-3B)

**Trạng thái tổng thể: `3/3 COMPLETE` (`0` ô thiếu).** Tất cả 3 checkpoint được đánh giá **Shared-AR** trên cùng Target **`Qwen/Qwen2.5-VL-3B-Instruct` (`bf16`)** từ `results/checkpoint_diagnostics_msd_video_20261226/shared`:
- Init từ Phase-1 `epoch_20` (text-only), fine-tune **Phase-2 Video** trên **1,593 video LLaVA-Video**, `20 epochs` (`1,980 steps`, `lr=5e-5`, `gb=16`, `rope_mode=1d`, `4×B200`).
- Nguồn archive: `ihbkaiser/qwen25vl-3b-msd-checkpoints/video-phase2-checkpoints.zip`.
- Tuân thủ cấu trúc template của [Siêu tổng hợp 7 checkpoints](../Sieu_tonghop_danhgia_checkpoints/README.md) và [Siêu tổng hợp MSD 1/3/5 layers](../Sieu_tonghop_MSD_1_3_5_layers/README.md) (Rung 0 đầy đủ; không bao gồm Rung 1 fine retention).

> **Tóm tắt 4 phát hiện chính:**
> 1. **Chấm dứt sụp đổ `Full` context dài (`13K–25K`):** Tỷ lệ bền vững `25K Full / 400 Full` đạt **`0.953×–0.957×`** (so với **`0.343×–0.474×`** ở bản train trên ảnh `epoch 40`). Tại `25K Full`, `τ_effective` tăng mạnh lên **`3.316` (`d1`, `+113.9%`)**, **`3.760` (`d3`, `+206.8%`)**, và **`3.941` (`d5`, `+210.5%`)**.
> 2. **Triệt tiêu tự nhiên Visual Attention Sink:** Trên `25K Full`, `Visual Mass` giảm từ `75.3%–83%` (bản ảnh) xuống chỉ còn **`3.2%` (`d1`)**, **`4.6%` (`d3`)**, **`5.4%` (`d5`)**; ở `Replay 25K`, `JSD (Full vs Cut)` chỉ **`0.0143–0.0700 bit`** (so với `0.85–0.93 bit` ở bản ảnh).
> 3. **Hiệu ứng vị trí vẫn còn tiềm ẩn dưới `Zero`:** Khi giữ nguyên vị trí token nhưng xóa feature visual (`25K Zero`), `Visual Mass` của `d3/d5` bật mạnh lên **`52.2% / 54.0%`** và `τ_eff` tụt xuống **`2.766 / 2.654`** — cho thấy mô hình video học *cổng hóa theo nội dung visual (content gating)* thay vì bỏ qua vị trí.
> 4. **Cần `Ret10`/`Cut` để tối ưu tốc độ thực tế `25K` dù `τ_eff Full` đã cao:** Do chi phí tính `Draft` + `Draft KV` tỷ lệ với số visual token, tại `25K vdflash_fa (RTX 3090)` nhánh `Full` chậm hơn AR (`0.803×–0.969×`), trong khi **`Cut`/`Ret10`** đạt **`1.011×–1.032×`** (`DSR 1.060×–1.182×`) và trên `13K (A4000)` đạt **`1.058×–1.072×`** (`DSR 1.319×–1.399×`).

> **Quy ước phần cứng & công bằng:** Toàn bộ 3 checkpoint (`d1`, `d3`, `d5`) chạy **Shared-AR** trên cùng GPU tại mỗi phép đo: **`RTX 3090`** cho `400 SDPA`, `25K SDPA/FA` và cả 3 bộ `Held-out`; **`RTX A4000`** cho `3K SDPA` và `13K SDPA/FA`. Mọi đối chiếu tốc độ (`ESR/DSR`) giữa `13K` và `25K` cần đọc kèm nhãn GPU; các metric `τ_effective`, `Parity`, `Draft KV`, `1B`, `2`, `S1–S3` và `Quality` là **bất biến phần cứng**.

## Mục lục (Điều hướng nhanh)

<div class="toc-wrap">

| Phần | Mục | Nội dung chính | Hình / Bảng trọng tâm |
|---|---|---|---|
| **Phần I · Nền tảng & Hồ sơ** | [1. Thiết lập Thực nghiệm & Độ phủ Dữ liệu](#1-thiết-lập-thực-nghiệm--độ-phủ-dữ-liệu) | `VDC-50`, 3 bộ Held-out, ma trận `15,600` ca | Bảng 1 |
| | [2. Hồ sơ Kiến trúc, Huấn luyện & Nguồn Lưu trữ](#2-hồ-sơ-kiến-trúc-huấn-luyện--nguồn-lưu-trữ) | `MSDDraftModel`, `1D-RoPE`, train log ep20 & Draft KV | **`F0`** · Bảng 2 |
| | [3. Scorecard Tổng hợp C1–C5](#3-scorecard-tổng-hợp-c1c5) | Chấm điểm 5 tiêu chí C1–C5 | Bảng 3 |
| **Phần II · 5 Nhóm Chẩn đoán** | [4. Nhóm 1A · Visual Retention (SDPA, 400 → 25K)](#4-nhóm-1a--visual-retention-sdpa-400--25k) | `Full → Cut`, `Ret75..Zero` & độ bền vững | `F1`, `F2` · Bảng 4 |
| | [5. Nhóm 1A-FA · Triển khai Thực tế (vdflash_fa)](#5-nhóm-1a-fa--triển-khai-thực-tế-vdflash_fa-13k--25k) | `ESR/DSR` 13K/25K & phân rã Latency + VRAM | `F3`, `F4` · Bảng 5.1, 5.2 |
| | [6. Nhóm 1B · VisualCut & Attention theo Tầng](#6-nhóm-1b--visualcut--cơ-chế-attention-theo-tầng-400--25k) | `Full vs Zero` & Visual Mass từng tầng `L0..L4` | `F5` · Bảng 6.1, 6.2 |
| | [7. Nhóm 2 · Fixed-Trajectory Replay](#7-nhóm-2--fixed-trajectory-replay-full-vs-cut-400--25k) | `JSD (bit)`, `Top-1 đổi %`, `Hit@1` | `F6` · Bảng 7 |
| | [8. Nhóm 3 · Khái quát hóa Held-out](#8-nhóm-3--khái-quát-hóa-held-out-videochair-vidhalluc-mvbench) | `VideoChair`, `VidHalluc`, `MVBench`, Parity & Quality | `F7`, `F8` · Bảng 8 |
| **Phần III · Cơ chế & Đối chiếu** | [9. Insight S1 · S2 · S3 & Paired Shared-AR](#9-insight-s1--s2--s3--đối-chứng-ghép-cặp-shared-ar-d3d1-d5d3-d5d1) | Slot hazard/survival, 3 đoạn, `Zero/Cut` & `D3/D5/D1` | `F9`, `F10` · Bảng 9.1, 9.2 |
| | [10. Đối chiếu Video Phase-2 vs Image Phase-2](#10-đối-chiếu-video-phase-2-1593-videos-ep-20-vs-image-phase-2-ep-40) | `1A/1B/2/3`, giới hạn & khuyến nghị triển khai | **`F11`** · Bảng 10.1, 10.2 |
| | [11. Phụ lục Bảng CSV, Hình Vẽ & Nguồn Tái Lập](#11-phụ-lục-bảng-csv-hình-vẽ--nguồn-tái-lập) | 13 CSV, 12 hình 300 dpi & báo cáo đơn lẻ | Links tái lập |

</div>

<div style="page-break-after: always;"></div>

## 1. Thiết lập Thực nghiệm & Độ phủ Dữ liệu

| Nhóm thực nghiệm | Cấu hình đo | Số ca / checkpoint | Tổng 3 checkpoints |
|---|---|---:|---:|
| `1A` · Visual retention (`SDPA`) | `4` budgets (`400/3K/13K/25K`) × `7` arms (`Full, Ret75..10, Cut, Zero`) × `50` video | `1,400` | `4,200` |
| `1A-FA` · Triển khai (`vdflash_fa`) | `2` budgets (`13K, 25K`) × `3` arms (`Full, Ret10, Cut`) × `50` video | `300` | `900` |
| `1B` · Attention (`Mechanisms`) | `4` budgets × `6` điều kiện (`full, ret75..25, cut, zero`) × `50` video | `1,200` | `3,600` |
| `2` · Fixed-trajectory replay | `4` budgets × `50` cặp `Full/Cut` (`cap=128` tokens) | `200` | `600` |
| `3` · Held-out benchmarks | `3` arms (`Full, Ret10, Cut`) × (`VideoChair 100 + VidHalluc 100 + MVBench 500`) | `2,100` | `6,300` |
| **Tổng cộng** | *(Shared-AR across `d1`, `d3`, `d5`)* | **`5,200`** | **`15,600`** |

## 2. Hồ sơ Kiến trúc, Huấn luyện & Nguồn Lưu trữ

![F0 · Kiến trúc và huấn luyện MSD Video Phase-2](figures/F0_msd_video_architecture_and_training.png)

| Checkpoint | Layers · Heads | Non-Emb / Total | `contract_sha256` | Train ep20 `loss / top1 / top3` | Peak KV 25K (`F → R10 → C`) | Báo cáo lẻ |
|---|---:|---:|---|---|---|---|
| [MSD-Qwen2.5VL-3B-d1-video](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) | `1L · 16Q / 2KV (GQA)` | `85.47M / 396.63M` | `8fad88004af0…` | `0.6751 / 0.8153 / 0.9374` | `24.27 → 2.58 → 0.16 MiB` | [bao_cao.md](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) |
| [MSD-Qwen2.5VL-3B-d3-video](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) | `3L · 16Q / 2KV (GQA)` | `239.62M / 550.79M` | `8fad88004af0…` | `0.5198 / 0.8761 / 0.9696` | `72.80 → 7.73 → 0.50 MiB` | [bao_cao.md](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) |
| [MSD-Qwen2.5VL-3B-d5-video](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) | `5L · 16Q / 2KV (GQA)` | `393.78M / 704.94M` | `8fad88004af0…` | `0.4528 / 0.9018 / 0.9801` | `121.33 → 12.88 → 0.83 MiB` | [bao_cao.md](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) |

## 3. Scorecard Tổng hợp C1–C5

| Checkpoint | Trạng thái | C1 · Δτ_eff `Cut − Full` (`400 / 25K`) | C2 · Replay 25K (`JSD / Top-1 đổi / ΔHit@1`) | C3 · Bền vững Full (`13K/400 · 25K/400`) | C4 · ESR FA đỉnh (GPU) | C5 · Held-out (`ô điểm · Parity`) |
|---|---|---|---|---|---|---|
| [MSD-d1-vid (1L)](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) | COMPLETE | `+0.030 [-0.047, +0.101]` / `+0.031 [-0.018, +0.077]` | 0.0230 bit / 13.7% / -0.10 pp | 0.961× · 0.955× | 1.072× (DSR 1.399× · 13K Cut, A4000) | 9/9 · 19.0%–100.0% |
| [MSD-d3-vid (3L)](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) | COMPLETE | `+0.047 [-0.000, +0.097]` / `-0.150 [-0.256, -0.054]` | 0.0700 bit / 18.8% / -2.65 pp | 0.952× · 0.957× | 1.061× (DSR 1.346× · 13K Ret10, A4000) | 9/9 · 25.0%–100.0% |
| [MSD-d5-vid (5L)](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) | COMPLETE | `-0.031 [-0.093, +0.027]` / `+0.065 [-0.005, +0.132]` | 0.0143 bit / 10.1% / -0.14 pp | 0.955× · 0.953× | 1.058× (DSR 1.319× · 13K Cut, A4000) | 9/9 · 25.0%–100.0% |

## 4. Nhóm 1A · Visual Retention (`SDPA`, `400 → 25K`)

![F1 · Visual Cut & Retention Sweep](figures/F1_msd_video_visual_cut_sweep.png)

![F2 · Long-context collapse](figures/F2_msd_video_long_context_collapse.png)

| Checkpoint | `400` Full → Cut (`Δτ`) | `3K` Full → Cut (`Δτ`) | `13K` Full → Cut (`Δτ`) | `25K` Full → Cut (`Δτ`) | `25K` Ret75 / Ret50 / Ret25 | `25K` Ret10 / Zero |
|---|---|---|---|---|---|---|
| [MSD-d1-vid (1L)](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) | 3.473 → 3.502 (+0.030) | 3.421 → 3.397 (-0.024) | 3.338 → 3.313 (-0.026) | 3.316 → 3.347 (+0.031) | 3.328 / 3.359 / 3.352 | 3.341 / 3.344 |
| [MSD-d3-vid (3L)](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) | 3.929 → 3.977 (+0.047) | 3.851 → 3.668 (-0.183) | 3.742 → 3.239 (-0.503) | 3.760 → 3.611 (-0.150) | 3.787 / 3.808 / 3.805 | 3.794 / 2.766 |
| [MSD-d5-vid (5L)](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) | 4.134 → 4.103 (-0.031) | 4.009 → 3.995 (-0.015) | 3.946 → 3.738 (-0.208) | 3.941 → 4.006 (+0.065) | 3.979 / 3.967 / 4.042 | 3.977 / 2.654 |

## 5. Nhóm 1A-FA · Triển khai Thực tế (`vdflash_fa`, `13K` & `25K`)

![F3 · Speedup SDPA vs vdflash_fa](figures/F3_msd_video_speedup_all_budgets.png)

![F4 · DSR, Draft KV & Latency](figures/F4_msd_video_dsr_and_kv.png)

### 5.1. Bảng đối chiếu `τ_eff / ESR / DSR` qua `13K` & `25K` (`vdflash_fa`)

| Checkpoint (`13K / 25K GPU`) | 13K Full (`τ / ESR / DSR`) | 13K Ret10 (`τ / ESR / DSR`) | 13K Cut (`τ / ESR / DSR`) | 25K Full (`τ / ESR / DSR`) | 25K Ret10 (`τ / ESR / DSR`) | 25K Cut (`τ / ESR / DSR`) |
|---|---|---|---|---|---|---|
| [MSD-d1-vid (1L)](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) (`13K: A4000 \| 25K: 3090`) | 3.310 / 1.021× / 1.171× | 3.304 / 1.068× / 1.392× | 3.280 / 1.072× / 1.399× | 3.360 / 0.969× / 0.876× | 3.361 / 1.025× / 1.137× | 3.360 / 1.031× / 1.164× |
| [MSD-d3-vid (3L)](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) (`13K: A4000 \| 25K: 3090`) | 3.728 / 0.962× / 0.924× | 3.651 / 1.061× / 1.346× | 3.197 / 1.042× / 1.246× | 3.786 / 0.879× / 0.621× | 3.804 / 1.022× / 1.123× | 3.669 / 1.030× / 1.168× |
| [MSD-d5-vid (5L)](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) (`13K: A4000 \| 25K: 3090`) | 3.923 / 0.889× / 0.739× | 3.912 / 1.051× / 1.290× | 3.759 / 1.058× / 1.319× | 3.981 / 0.803× / 0.475× | 4.001 / 1.011× / 1.060× | 4.018 / 1.032× / 1.182× |

### 5.2. Phân rã Latency `AR vs Spec` (`25K`) & Áp lực VRAM

| Checkpoint (`25K GPU`) | `25K SDPA` Cut (`ESR / DSR`) | `25K FA` Full: `AR / Spec` (s) [`Prefill + Draft + Verify`] | `25K FA` Cut: `AR / Spec` (s) [`Prefill + Draft + Verify`] | Peak VRAM 25K FA (GiB) |
|---|---|---|---|---:|
| [MSD-d1-vid (1L)](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) (`3090`) | 0.796× / 0.470× | 10.08 / 10.41 (`7.87 + 1.18 + 1.32`) | 10.08 / 9.78 (`7.87 + 0.55 + 1.32`) | 14.87 |
| [MSD-d3-vid (3L)](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) (`3090`) | 0.809× / 0.493× | 10.08 / 11.48 (`7.90 + 2.37 + 1.17`) | 10.08 / 9.80 (`7.88 + 0.66 + 1.22`) | 14.87 |
| [MSD-d5-vid (5L)](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) (`3090`) | 0.830× / 0.526× | 10.08 / 12.56 (`7.90 + 3.52 + 1.11`) | 10.08 / 9.77 (`7.89 + 0.74 + 1.11`) | 14.87 |

**Phân tích triển khai 1A-FA:** Fine-tune trên video đã **giải quyết triệt để vấn đề chất lượng đoán nháp (`τ_eff`)** ở `25K Full` (`3.360–3.981` vs `1.226–1.550` ở bản ảnh), nhưng **chưa loại bỏ chi phí tính toán & KV cache của chuỗi 25K token** trong bước `Draft` (`d5` tốn `3.52s` `Draft` ở `Full` so với `0.74s` ở `Cut`, khiến `Full` vẫn tốn `Draft + Verify` lớn hơn lợi ích tiết kiệm vòng verify so với `Cut`). Do đó, ở context dài `25K`, **`Cut` hoặc `Ret10` vẫn bắt buộc** để đạt tăng tốc thực tế (`ESR > 1.0×`, `DSR 1.06×–1.18×`) và giảm Draft KV tới `146×`.

## 6. Nhóm 1B · VisualCut & Cơ chế Attention theo Tầng (`400 → 25K`)

![F5 · Attention sinks & layer profile](figures/F5_msd_video_attention_sinks.png)

### 6.1. Tổng hợp `Visual Mass` qua 4 budget (`Full` vs `Zero`) & phân bố vùng tại `25K`

| Checkpoint | `Visual Mass` `400 → 3K → 13K → 25K Full` (%) | `25K` `Visual Mass` (`Full / Zero`) | `25K` `Gen Target` (`Full → Cut`) | `25K` `Curr Draft` (`Full → Cut`) |
|---|---|---|---|---|
| [MSD-d1-vid (1L)](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) | 0.2 → 0.8 → 2.1 → 3.2 | 3.2% / 7.8% | 17.7% → 19.2% | 15.8% → 17.1% |
| [MSD-d3-vid (3L)](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) | 0.5 → 1.3 → 3.2 → 4.6 | 4.6% / 52.2% | 28.4% → 26.7% | 14.9% → 14.4% |
| [MSD-d5-vid (5L)](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) | 0.6 → 1.7 → 3.5 → 5.4 | 5.4% / 54.0% | 34.0% → 31.8% | 17.8% → 16.6% |

### 6.2. `Visual Mass` theo từng tầng Draft (`L0..L4`) tại `25K Full` (%)

| Checkpoint | `L0` | `L1` | `L2` | `L3` | `L4` |
|---|---:|---:|---:|---:|---:|
| [MSD-d1-vid (1L)](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) | 3.23% | — | — | — | — |
| [MSD-d3-vid (3L)](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) | 7.71% | 1.00% | 4.92% | — | — |
| [MSD-d5-vid (5L)](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) | 15.63% | 2.02% | 1.46% | 3.33% | 4.45% |

**Phân tích cơ chế 1B:** Khác hẳn bản train trên ảnh (nơi `Visual Mass 25K Full` phình lên `75.3%–83.0%`), mô hình video **tự học cách triệt tiêu Visual Sink**: ngay cả ở `25K Full`, tổng `Visual Mass` chỉ **`3.2%–5.4%`** (riêng `L0` của `d5` cao nhất là `15.63%`, các tầng sâu `L1–L4` giữ dưới `4.5%`). Tuy nhiên, thí nghiệm **`Zero`** (giữ vị trí nhưng đặt giá trị feature visual = `0`) lộ ra điểm tinh tế: **`Visual Mass` ở `d3` bật từ `4.6% → 52.2%` và ở `d5` bật từ `5.4% → 54.0%`** (kéo `τ_eff` tụt xuống `2.766 / 2.654`), chứng tỏ mô hình video nhận diện và *bỏ qua token visual dựa vào đặc trưng nội dung (content gating)* — mất nội dung visual thật khiến attention quay lại hút vào các vị trí visual rỗng.

## 7. Nhóm 2 · Fixed-Trajectory Replay (`Full vs Cut`, `400 → 25K`)

![F6 · Fixed-trajectory replay](figures/F6_msd_video_replay.png)

| Checkpoint | Budget | JSD (bit) | Top-1 đổi (%) | Hit@1 Full | Hit@1 Cut | ΔHit@1 (pp) |
|---|---:|---:|---:|---:|---:|---:|
| [MSD-d1-vid (1L)](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) | 400 | 0.0021 | 3.9% | 47.23% | 47.31% | +0.09 |
| [MSD-d1-vid (1L)](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) | 3,000 | 0.0100 | 8.9% | 46.42% | 46.40% | -0.02 |
| [MSD-d1-vid (1L)](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) | 13,000 | 0.0158 | 12.0% | 45.61% | 44.91% | -0.69 |
| [MSD-d1-vid (1L)](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) | 25,000 | 0.0230 | 13.7% | 47.13% | 47.03% | -0.10 |
| [MSD-d3-vid (3L)](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) | 400 | 0.0019 | 4.4% | 55.59% | 55.47% | -0.12 |
| [MSD-d3-vid (3L)](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) | 3,000 | 0.0692 | 15.3% | 54.21% | 50.80% | -3.40 |
| [MSD-d3-vid (3L)](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) | 13,000 | 0.1977 | 36.2% | 52.70% | 42.64% | -10.06 |
| [MSD-d3-vid (3L)](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) | 25,000 | 0.0700 | 18.8% | 54.07% | 51.42% | -2.65 |
| [MSD-d5-vid (5L)](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) | 400 | 0.0015 | 3.4% | 57.42% | 57.39% | -0.03 |
| [MSD-d5-vid (5L)](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) | 3,000 | 0.0051 | 6.4% | 56.61% | 56.53% | -0.07 |
| [MSD-d5-vid (5L)](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) | 13,000 | 0.0717 | 18.6% | 56.14% | 52.03% | -4.11 |
| [MSD-d5-vid (5L)](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) | 25,000 | 0.0143 | 10.1% | 56.98% | 56.84% | -0.14 |

## 8. Nhóm 3 · Khái quát hóa Held-out (`VideoChair`, `VidHalluc`, `MVBench`)

> **Lưu ý diễn giải (`WORKFLOW_NOTES.md` §3):** `τ_effective` đo *độ dài token chấp nhận trung bình mỗi vòng xác minh* (căn chỉnh draft–target), **không phải** độ chính xác trả lời (answer accuracy). Chất lượng tác vụ thực tế được báo riêng ở cột `Quality (AR / Spec / Δ vs AR)`.

![F7 · Held-out speed](figures/F7_msd_video_heldout_speed.png)

![F8 · Held-out parity & quality](figures/F8_msd_video_heldout_quality_parity.png)

| Checkpoint (`GPU`) | Dataset | Arm | `τ_effective` | `ESR ×` | `DSR ×` | Parity | Quality metric (`AR / Spec / Δ vs AR`) |
|---|---|---|---:|---:|---:|---:|---|
| [MSD-d1-vid (1L)](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) (`3090`) | `videochair` | Full | 3.603 | 1.121× | 1.177× | 19.0% | `gt_object_recall`: 0.160 / 0.163 (+0.003); `ROUGE-L`: 0.143 / 0.145 (+0.003) |
| [MSD-d1-vid (1L)](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) (`3090`) | `videochair` | Ret10 | 3.607 | 1.136× | 1.194× | 32.0% | `gt_object_recall`: 0.160 / 0.158 (-0.002); `ROUGE-L`: 0.143 / 0.144 (+0.001) |
| [MSD-d1-vid (1L)](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) (`3090`) | `videochair` | Cut | 3.606 | 1.132× | 1.188× | 24.0% | `gt_object_recall`: 0.160 / 0.155 (-0.005); `ROUGE-L`: 0.143 / 0.143 (-0.000) |
| [MSD-d1-vid (1L)](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) (`3090`) | `vidhalluc` | Full | 3.757 | 0.975× | 0.904× | 91.0% | `accuracy`: 0.800 / 0.800 (+0.000) |
| [MSD-d1-vid (1L)](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) (`3090`) | `vidhalluc` | Ret10 | 3.569 | 0.983× | 0.928× | 91.0% | `accuracy`: 0.800 / 0.800 (+0.000) |
| [MSD-d1-vid (1L)](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) (`3090`) | `vidhalluc` | Cut | 3.644 | 0.986× | 0.954× | 91.0% | `accuracy`: 0.800 / 0.800 (+0.000) |
| [MSD-d1-vid (1L)](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) (`3090`) | `mvbench` | Full | 2.365 | 0.945× | 0.520× | 100.0% | `accuracy`: 0.640 / 0.640 (+0.000) |
| [MSD-d1-vid (1L)](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) (`3090`) | `mvbench` | Ret10 | 2.264 | 0.955× | 0.552× | 100.0% | `accuracy`: 0.640 / 0.640 (+0.000) |
| [MSD-d1-vid (1L)](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) (`3090`) | `mvbench` | Cut | 2.285 | 0.956× | 0.568× | 100.0% | `accuracy`: 0.640 / 0.640 (+0.000) |
| [MSD-d3-vid (3L)](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) (`3090`) | `videochair` | Full | 4.106 | 1.120× | 1.174× | 25.0% | `gt_object_recall`: 0.160 / 0.158 (-0.002); `ROUGE-L`: 0.143 / 0.144 (+0.001) |
| [MSD-d3-vid (3L)](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) (`3090`) | `videochair` | Ret10 | 4.111 | 1.155× | 1.226× | 27.0% | `gt_object_recall`: 0.160 / 0.161 (+0.001); `ROUGE-L`: 0.143 / 0.145 (+0.002) |
| [MSD-d3-vid (3L)](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) (`3090`) | `videochair` | Cut | 4.106 | 1.158× | 1.228× | 27.0% | `gt_object_recall`: 0.160 / 0.164 (+0.004); `ROUGE-L`: 0.143 / 0.145 (+0.003) |
| [MSD-d3-vid (3L)](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) (`3090`) | `vidhalluc` | Full | 3.488 | 0.943× | 0.768× | 92.0% | `accuracy`: 0.800 / 0.800 (+0.000) |
| [MSD-d3-vid (3L)](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) (`3090`) | `vidhalluc` | Ret10 | 3.551 | 0.972× | 0.879× | 91.0% | `accuracy`: 0.800 / 0.800 (+0.000) |
| [MSD-d3-vid (3L)](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) (`3090`) | `vidhalluc` | Cut | 3.512 | 0.978× | 0.908× | 92.0% | `accuracy`: 0.800 / 0.800 (+0.000) |
| [MSD-d3-vid (3L)](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) (`3090`) | `mvbench` | Full | 2.674 | 0.920× | 0.427× | 100.0% | `accuracy`: 0.640 / 0.640 (+0.000) |
| [MSD-d3-vid (3L)](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) (`3090`) | `mvbench` | Ret10 | 3.184 | 0.948× | 0.522× | 100.0% | `accuracy`: 0.640 / 0.640 (+0.000) |
| [MSD-d3-vid (3L)](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) (`3090`) | `mvbench` | Cut | 3.301 | 0.951× | 0.543× | 100.0% | `accuracy`: 0.640 / 0.640 (+0.000) |
| [MSD-d5-vid (5L)](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) (`3090`) | `videochair` | Full | 4.312 | 1.053× | 1.080× | 33.0% | `gt_object_recall`: 0.160 / 0.159 (-0.000); `ROUGE-L`: 0.143 / 0.146 (+0.003) |
| [MSD-d5-vid (5L)](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) (`3090`) | `videochair` | Ret10 | 4.300 | 1.116× | 1.170× | 25.0% | `gt_object_recall`: 0.160 / 0.159 (-0.001); `ROUGE-L`: 0.143 / 0.146 (+0.004) |
| [MSD-d5-vid (5L)](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) (`3090`) | `videochair` | Cut | 4.287 | 1.115× | 1.166× | 28.0% | `gt_object_recall`: 0.160 / 0.160 (+0.000); `ROUGE-L`: 0.143 / 0.145 (+0.002) |
| [MSD-d5-vid (5L)](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) (`3090`) | `vidhalluc` | Full | 3.817 | 0.908× | 0.675× | 92.0% | `accuracy`: 0.800 / 0.800 (+0.000) |
| [MSD-d5-vid (5L)](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) (`3090`) | `vidhalluc` | Ret10 | 3.934 | 0.954× | 0.828× | 92.0% | `accuracy`: 0.800 / 0.800 (+0.000) |
| [MSD-d5-vid (5L)](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) (`3090`) | `vidhalluc` | Cut | 3.918 | 0.962× | 0.861× | 92.0% | `accuracy`: 0.800 / 0.800 (+0.000) |
| [MSD-d5-vid (5L)](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) (`3090`) | `mvbench` | Full | 2.762 | 0.899× | 0.377× | 100.0% | `accuracy`: 0.640 / 0.640 (+0.000) |
| [MSD-d5-vid (5L)](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) (`3090`) | `mvbench` | Ret10 | 2.847 | 0.944× | 0.514× | 100.0% | `accuracy`: 0.640 / 0.640 (+0.000) |
| [MSD-d5-vid (5L)](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) (`3090`) | `mvbench` | Cut | 2.833 | 0.951× | 0.554× | 100.0% | `accuracy`: 0.640 / 0.640 (+0.000) |

## 9. Insight `S1 · S2 · S3` & Đối chứng Ghép cặp Shared-AR (`D3−D1`, `D5−D3`, `D5−D1`)

![F9 · Insight S1 slot hazard & survival](figures/F9_msd_video_s1_slot_survival.png)

![F10 · Insights S2 & S3](figures/F10_msd_video_s2_s3_dynamics.png)

### 9.1. Bảng Insight `S1`, `S2`, `S3` tại `25K`

| Checkpoint | **S1 · Replay 25K** Slot-1 Hazard (`F → C`) | **S1 · Replay 25K** Survival @Slot-3 (`F → C`) | **S1 · Free 25K** Slot-1 Hazard (`F → C`) | **S2 · 25K Output 3 phần** `τ_eff Full` (`Đầu / Giữa / Cuối`) | **S2 · 25K** `0-accept` (`F → C`) | **S3 · 25K** `Δ(Zero−Full)` / `Δ(Cut−Zero)` |
|---|---|---|---|---|---|---|
| [MSD-d1-vid (1L)](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) | 37.2% → 37.6% | 13.1% → 12.3% | 9.0% → 8.9% | 3.43 / 3.21 / 3.24 | 9.0% → 8.9% | `+0.028` / `+0.003` |
| [MSD-d3-vid (3L)](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) | 33.4% → 35.1% | 20.8% → 18.0% | 6.0% → 7.8% | 3.86 / 3.71 / 3.62 | 6.0% → 7.8% | `-0.994` / `+0.845` |
| [MSD-d5-vid (5L)](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) | 30.7% → 31.9% | 21.6% → 21.2% | 5.1% → 5.3% | 4.07 / 3.85 / 3.81 | 5.2% → 5.3% | `-1.287` / `+1.352` |

### 9.2. Đối chứng Ghép cặp Shared-AR (`D3−D1`, `D5−D3`, `D5−D1`)

| Dataset | Budget | GPU | Contrast | `Δτ_effective` (95% CI) | `ΔDSR` (95% CI) | `ΔESR` (95% CI) |
|---|---:|---|---|---|---|---|
| `vdc_sdpa` | 400 | 3090 | `D3_Full - D1_Full` | +0.457 [+0.373, +0.550] | -0.027x [-0.079, +0.021] | -0.021x [-0.061, +0.015] |
| `vdc_sdpa` | 400 | 3090 | `D3_Cut - D1_Cut` | +0.474 [+0.392, +0.557] | +0.042x [+0.002, +0.088] | +0.031x [-0.000, +0.068] |
| `vdc_sdpa` | 400 | 3090 | `D3_Zero - D1_Zero` | +0.490 [+0.403, +0.583] | +0.057x [-0.006, +0.141] | +0.037x [-0.005, +0.093] |
| `vdc_sdpa` | 400 | 3090 | `D5_Full - D3_Full` | +0.204 [+0.119, +0.287] | -0.069x [-0.098, -0.041] | -0.060x [-0.084, -0.037] |
| `vdc_sdpa` | 400 | 3090 | `D5_Cut - D3_Cut` | +0.126 [+0.049, +0.203] | -0.104x [-0.147, -0.068] | -0.086x [-0.119, -0.059] |
| `vdc_sdpa` | 400 | 3090 | `D5_Zero - D3_Zero` | -0.195 [-0.277, -0.115] | -0.244x [-0.332, -0.176] | -0.202x [-0.262, -0.156] |
| `vdc_sdpa` | 400 | 3090 | `D5_Full - D1_Full` | +0.661 [+0.572, +0.744] | -0.096x [-0.148, -0.053] | -0.082x [-0.122, -0.047] |
| `vdc_sdpa` | 400 | 3090 | `D5_Cut - D1_Cut` | +0.601 [+0.529, +0.671] | -0.062x [-0.090, -0.034] | -0.055x [-0.078, -0.032] |
| `vdc_sdpa` | 400 | 3090 | `D5_Zero - D1_Zero` | +0.294 [+0.225, +0.367] | -0.187x [-0.215, -0.160] | -0.165x [-0.189, -0.142] |
| `vdc_sdpa` | 25000 | 3090 | `D3_Full - D1_Full` | +0.444 [+0.388, +0.503] | -0.046x [-0.052, -0.040] | -0.037x [-0.041, -0.032] |
| `vdc_sdpa` | 25000 | 3090 | `D3_Cut - D1_Cut` | +0.263 [+0.152, +0.371] | +0.023x [+0.007, +0.037] | +0.013x [+0.002, +0.023] |
| `vdc_sdpa` | 25000 | 3090 | `D3_Zero - D1_Zero` | -0.578 [-0.637, -0.518] | -0.140x [-0.147, -0.132] | -0.130x [-0.136, -0.124] |
| `vdc_sdpa` | 25000 | 3090 | `D5_Full - D3_Full` | +0.181 [+0.113, +0.246] | -0.050x [-0.056, -0.044] | -0.047x [-0.052, -0.042] |
| `vdc_sdpa` | 25000 | 3090 | `D5_Cut - D3_Cut` | +0.395 [+0.291, +0.510] | +0.034x [+0.020, +0.049] | +0.021x [+0.012, +0.031] |
| `vdc_sdpa` | 25000 | 3090 | `D5_Zero - D3_Zero` | -0.113 [-0.169, -0.059] | -0.053x [-0.059, -0.048] | -0.068x [-0.075, -0.061] |
| `vdc_sdpa` | 25000 | 3090 | `D5_Full - D1_Full` | +0.625 [+0.551, +0.697] | -0.096x [-0.104, -0.089] | -0.083x [-0.090, -0.077] |
| `vdc_sdpa` | 25000 | 3090 | `D5_Cut - D1_Cut` | +0.658 [+0.581, +0.740] | +0.056x [+0.046, +0.068] | +0.034x [+0.027, +0.041] |
| `vdc_sdpa` | 25000 | 3090 | `D5_Zero - D1_Zero` | -0.691 [-0.766, -0.617] | -0.193x [-0.202, -0.185] | -0.198x [-0.206, -0.191] |
| `vdc_vdflash_fa` | 13000 | A4000 | `D3_Full - D1_Full` | +0.419 [+0.353, +0.482] | -0.247x [-0.266, -0.229] | -0.059x [-0.064, -0.054] |
| `vdc_vdflash_fa` | 13000 | A4000 | `D3_Ret10 - D1_Ret10` | +0.346 [+0.273, +0.423] | -0.046x [-0.076, -0.016] | -0.007x [-0.013, -0.001] |
| `vdc_vdflash_fa` | 13000 | A4000 | `D3_Cut - D1_Cut` | -0.083 [-0.229, +0.067] | -0.154x [-0.213, -0.095] | -0.030x [-0.043, -0.017] |
| `vdc_vdflash_fa` | 13000 | A4000 | `D5_Full - D3_Full` | +0.195 [+0.141, +0.247] | -0.186x [-0.198, -0.173] | -0.073x [-0.078, -0.068] |
| `vdc_vdflash_fa` | 13000 | A4000 | `D5_Ret10 - D3_Ret10` | +0.261 [+0.176, +0.341] | -0.056x [-0.085, -0.028] | -0.010x [-0.016, -0.004] |
| `vdc_vdflash_fa` | 13000 | A4000 | `D5_Cut - D3_Cut` | +0.562 [+0.382, +0.735] | +0.073x [+0.006, +0.138] | +0.015x [-0.001, +0.031] |
| `vdc_vdflash_fa` | 13000 | A4000 | `D5_Full - D1_Full` | +0.614 [+0.551, +0.674] | -0.433x [-0.450, -0.415] | -0.132x [-0.137, -0.127] |
| `vdc_vdflash_fa` | 13000 | A4000 | `D5_Ret10 - D1_Ret10` | +0.607 [+0.529, +0.682] | -0.102x [-0.134, -0.071] | -0.017x [-0.023, -0.011] |
| `vdc_vdflash_fa` | 13000 | A4000 | `D5_Cut - D1_Cut` | +0.479 [+0.376, +0.584] | -0.081x [-0.119, -0.043] | -0.014x [-0.023, -0.006] |
| `vdc_vdflash_fa` | 25000 | 3090 | `D3_Full - D1_Full` | +0.426 [+0.369, +0.485] | -0.255x [-0.271, -0.240] | -0.090x [-0.094, -0.086] |
| `vdc_vdflash_fa` | 25000 | 3090 | `D3_Ret10 - D1_Ret10` | +0.443 [+0.364, +0.514] | -0.014x [-0.040, +0.009] | -0.002x [-0.007, +0.002] |
| `vdc_vdflash_fa` | 25000 | 3090 | `D3_Cut - D1_Cut` | +0.309 [+0.187, +0.435] | +0.004x [-0.036, +0.045] | -0.001x [-0.009, +0.006] |
| `vdc_vdflash_fa` | 25000 | 3090 | `D5_Full - D3_Full` | +0.195 [+0.121, +0.267] | -0.146x [-0.155, -0.137] | -0.076x [-0.080, -0.072] |
| `vdc_vdflash_fa` | 25000 | 3090 | `D5_Ret10 - D3_Ret10` | +0.197 [+0.113, +0.285] | -0.063x [-0.088, -0.037] | -0.011x [-0.016, -0.006] |
| `vdc_vdflash_fa` | 25000 | 3090 | `D5_Cut - D3_Cut` | +0.349 [+0.238, +0.477] | +0.015x [-0.022, +0.056] | +0.003x [-0.004, +0.010] |
| `vdc_vdflash_fa` | 25000 | 3090 | `D5_Full - D1_Full` | +0.621 [+0.550, +0.691] | -0.401x [-0.419, -0.383] | -0.166x [-0.172, -0.161] |
| `vdc_vdflash_fa` | 25000 | 3090 | `D5_Ret10 - D1_Ret10` | +0.640 [+0.567, +0.712] | -0.077x [-0.098, -0.055] | -0.013x [-0.018, -0.009] |
| `vdc_vdflash_fa` | 25000 | 3090 | `D5_Cut - D1_Cut` | +0.658 [+0.592, +0.730] | +0.019x [-0.007, +0.047] | +0.002x [-0.003, +0.007] |
| `videochair` | heldout | 3090 | `D3_Full - D1_Full` | +0.503 [+0.449, +0.558] | -0.004x [-0.029, +0.021] | -0.001x [-0.018, +0.016] |
| `videochair` | heldout | 3090 | `D3_Ret10 - D1_Ret10` | +0.504 [+0.449, +0.564] | +0.031x [-0.002, +0.067] | +0.020x [-0.001, +0.042] |
| `videochair` | heldout | 3090 | `D3_Cut - D1_Cut` | +0.499 [+0.442, +0.554] | +0.040x [+0.004, +0.077] | +0.027x [+0.005, +0.049] |
| `videochair` | heldout | 3090 | `D5_Full - D3_Full` | +0.206 [+0.148, +0.264] | -0.093x [-0.121, -0.071] | -0.067x [-0.083, -0.052] |
| `videochair` | heldout | 3090 | `D5_Ret10 - D3_Ret10` | +0.189 [+0.131, +0.248] | -0.056x [-0.088, -0.026] | -0.039x [-0.059, -0.020] |
| `videochair` | heldout | 3090 | `D5_Cut - D3_Cut` | +0.181 [+0.127, +0.239] | -0.062x [-0.098, -0.025] | -0.044x [-0.065, -0.023] |
| `videochair` | heldout | 3090 | `D5_Full - D1_Full` | +0.709 [+0.654, +0.764] | -0.097x [-0.127, -0.067] | -0.067x [-0.086, -0.047] |
| `videochair` | heldout | 3090 | `D5_Ret10 - D1_Ret10` | +0.693 [+0.635, +0.754] | -0.025x [-0.052, +0.002] | -0.019x [-0.037, -0.002] |
| `videochair` | heldout | 3090 | `D5_Cut - D1_Cut` | +0.681 [+0.624, +0.739] | -0.022x [-0.048, +0.005] | -0.017x [-0.035, +0.001] |
| `vidhalluc` | heldout | 3090 | `D3_Full - D1_Full` | -0.268 [-0.509, -0.024] | -0.136x [-0.175, -0.097] | -0.033x [-0.042, -0.022] |
| `vidhalluc` | heldout | 3090 | `D3_Ret10 - D1_Ret10` | -0.018 [-0.231, +0.204] | -0.049x [-0.080, -0.017] | -0.011x [-0.020, -0.002] |
| `vidhalluc` | heldout | 3090 | `D3_Cut - D1_Cut` | -0.132 [-0.377, +0.109] | -0.046x [-0.083, -0.009] | -0.008x [-0.017, +0.002] |
| `vidhalluc` | heldout | 3090 | `D5_Full - D3_Full` | +0.328 [+0.155, +0.510] | -0.094x [-0.115, -0.073] | -0.035x [-0.043, -0.028] |
| `vidhalluc` | heldout | 3090 | `D5_Ret10 - D3_Ret10` | +0.383 [+0.192, +0.590] | -0.051x [-0.086, -0.015] | -0.017x [-0.028, -0.007] |
| `vidhalluc` | heldout | 3090 | `D5_Cut - D3_Cut` | +0.406 [+0.233, +0.589] | -0.047x [-0.080, -0.012] | -0.016x [-0.025, -0.006] |
| `vidhalluc` | heldout | 3090 | `D5_Full - D1_Full` | +0.060 [-0.196, +0.325] | -0.229x [-0.266, -0.191] | -0.068x [-0.078, -0.057] |
| `vidhalluc` | heldout | 3090 | `D5_Ret10 - D1_Ret10` | +0.365 [+0.095, +0.627] | -0.100x [-0.139, -0.063] | -0.028x [-0.040, -0.017] |
| `vidhalluc` | heldout | 3090 | `D5_Cut - D1_Cut` | +0.274 [+0.018, +0.519] | -0.093x [-0.129, -0.055] | -0.024x [-0.035, -0.013] |
| `mvbench` | heldout | 3090 | `D3_Full - D1_Full` | +0.309 [+0.211, +0.407] | -0.093x [-0.107, -0.080] | -0.024x [-0.027, -0.022] |
| `mvbench` | heldout | 3090 | `D3_Ret10 - D1_Ret10` | +0.921 [+0.790, +1.046] | -0.030x [-0.047, -0.014] | -0.007x [-0.010, -0.004] |
| `mvbench` | heldout | 3090 | `D3_Cut - D1_Cut` | +1.016 [+0.887, +1.150] | -0.025x [-0.043, -0.006] | -0.005x [-0.008, -0.003] |
| `mvbench` | heldout | 3090 | `D5_Full - D3_Full` | +0.088 [-0.014, +0.190] | -0.050x [-0.058, -0.040] | -0.021x [-0.023, -0.018] |
| `mvbench` | heldout | 3090 | `D5_Ret10 - D3_Ret10` | -0.337 [-0.486, -0.177] | -0.008x [-0.022, +0.007] | -0.004x [-0.006, -0.001] |
| `mvbench` | heldout | 3090 | `D5_Cut - D3_Cut` | -0.467 [-0.626, -0.307] | +0.011x [-0.005, +0.027] | +0.000x [-0.003, +0.003] |
| `mvbench` | heldout | 3090 | `D5_Full - D1_Full` | +0.397 [+0.312, +0.482] | -0.142x [-0.156, -0.130] | -0.045x [-0.048, -0.043] |
| `mvbench` | heldout | 3090 | `D5_Ret10 - D1_Ret10` | +0.583 [+0.496, +0.681] | -0.038x [-0.053, -0.024] | -0.011x [-0.014, -0.008] |
| `mvbench` | heldout | 3090 | `D5_Cut - D1_Cut` | +0.549 [+0.457, +0.648] | -0.014x [-0.032, +0.004] | -0.005x [-0.008, -0.002] |

## 10. Đối chiếu Video Phase-2 (1,593 videos, ep 20) vs Image Phase-2 (ep 40)

Đọc đối chứng từ `markdown/Sieu_tonghop_MSD_1_3_5_layers/tables/`. Chi tiết đầy đủ tại [msd_video_vs_image_comparison.csv](tables/msd_video_vs_image_comparison.csv).

![F11 · Video Phase-2 vs Image Phase-2](figures/F11_msd_video_vs_image_comparison.png)

### 10.1. Đối chiếu Nhóm 1A (`SDPA Full / Cut`, `400 → 25K`)

| Depth | Budget | Arm | Video ep20 `τ_eff` | Image ep40 `τ_eff` | `Δ(Video − Image)` | `%` |
|---:|---:|---|---:|---:|---:|---:|
| 1L | 400 | Full | 3.473 | 3.273 | +0.200 | +6.1% |
| 1L | 400 | Cut | 3.502 | 3.746 | -0.243 | -6.5% |
| 1L | 3,000 | Full | 3.421 | 2.281 | +1.140 | +50.0% |
| 1L | 3,000 | Cut | 3.397 | 3.533 | -0.136 | -3.9% |
| 1L | 13,000 | Full | 3.338 | 1.659 | +1.679 | +101.2% |
| 1L | 13,000 | Cut | 3.313 | 3.349 | -0.037 | -1.1% |
| 1L | 25,000 | Full | 3.316 | 1.550 | +1.766 | +113.9% |
| 1L | 25,000 | Cut | 3.347 | 3.353 | -0.005 | -0.2% |
| 3L | 400 | Full | 3.929 | 2.902 | +1.027 | +35.4% |
| 3L | 400 | Cut | 3.977 | 4.265 | -0.288 | -6.8% |
| 3L | 3,000 | Full | 3.851 | 1.743 | +2.108 | +121.0% |
| 3L | 3,000 | Cut | 3.668 | 3.761 | -0.093 | -2.5% |
| 3L | 13,000 | Full | 3.742 | 1.305 | +2.438 | +186.9% |
| 3L | 13,000 | Cut | 3.239 | 2.781 | +0.458 | +16.5% |
| 3L | 25,000 | Full | 3.760 | 1.226 | +2.535 | +206.8% |
| 3L | 25,000 | Cut | 3.611 | 3.608 | +0.003 | +0.1% |
| 5L | 400 | Full | 4.134 | 3.703 | +0.431 | +11.6% |
| 5L | 400 | Cut | 4.103 | 4.451 | -0.349 | -7.8% |
| 5L | 3,000 | Full | 4.009 | 2.059 | +1.951 | +94.7% |
| 5L | 3,000 | Cut | 3.995 | 4.192 | -0.197 | -4.7% |
| 5L | 13,000 | Full | 3.946 | 1.437 | +2.510 | +174.7% |
| 5L | 13,000 | Cut | 3.738 | 3.198 | +0.540 | +16.9% |
| 5L | 25,000 | Full | 3.941 | 1.269 | +2.672 | +210.5% |
| 5L | 25,000 | Cut | 4.006 | 3.924 | +0.081 | +2.1% |

### 10.2. Đối chiếu chéo `1B · 2 · 3` (`25K` & Held-out: Video ep20 vs Image ep40)

| Depth | `1B` Visual Mass `25K Full` (`Vid / Img`) | `2` Replay `25K JSD` (`Vid / Img` bit) | `2` Top-1 đổi `25K` (`Vid / Img`) | `3` VideoChair `Full` (`Vid / Img` `τ_eff`) | `3` VidHalluc `Full` (`Vid / Img` `τ_eff`) | `3` MVBench `Full` (`Vid / Img` `τ_eff`) |
|---:|---|---|---|---|---|---|
| 1L | 3.2% / 75.3% | 0.0230 / 0.8516 | 13.7% / 93.1% | 3.603 / 2.465 | 3.757 / 2.757 | 2.365 / 1.715 |
| 3L | 4.6% / 83.4% | 0.0700 / 0.9260 | 18.8% / 97.7% | 4.106 / 2.305 | 3.488 / 1.961 | 2.674 / 1.533 |
| 5L | 5.4% / 82.6% | 0.0143 / 0.9215 | 10.1% / 96.8% | 4.312 / 2.469 | 3.817 / 2.208 | 2.762 / 1.441 |

**Giới hạn & Khuyến nghị triển khai:**
- **Giới hạn:** (1) Hai họ checkpoint khác số epoch và dữ liệu Phase-2 (`ep 20` trên `1,593` video vs `ep 40` trên ảnh), nên đây là so sánh chế độ huấn luyện tổng thể chứ chưa cô lập hoàn toàn hiệu ứng số epoch. (2) Ở context rất ngắn **`400 Cut`**, bản video thấp hơn nhẹ bản ảnh (**`-6.5%` đến `-7.8%`**). (3) `13K` (`vdflash_fa`) chạy trên `RTX A4000` còn `25K` chạy trên `RTX 3090`, nên không so trực tiếp `ESR/DSR` tuyệt đối giữa hai budget khác GPU.
- **Khuyến nghị chọn Depth & Chế độ:**
  - **Tối đa tốc độ end-to-end (`ESR/DSR`) trên context dài:** chọn **`MSD-d1-vid (1L)`** kết hợp **`Cut` hoặc `Ret10`** (`13K A4000`: **`1.072× / DSR 1.399×`**; `25K 3090`: **`1.031× / DSR 1.164×`**, Draft KV chỉ `24.27 → 0.16 MiB`).
  - **Tối đa `τ_effective` và giữ `Full` ổn định mọi độ dài:** chọn **`MSD-d5-vid (5L)`** (`400 Full = 4.134`, `25K Full = 3.941`, `25K Cut = 4.006`, `VideoChair Full = 4.312`); khi triển khai `25K` trên `vdflash_fa`, bật **`Cut`** để đạt **`ESR = 1.032× / DSR = 1.182×`**.
  - **Lưu ý riêng cho `MSD-d3-vid (3L)`:** xuất hiện sụt cục bộ ở `13K Cut` (`3.239` vs `3.742` Full; `Replay 13K ΔHit@1 = -10.06 pp`), nên ưu tiên **`Ret10`** thay vì `Cut` nếu dùng `d3` ở `13K`.

## 11. Phụ lục Bảng CSV, Hình Vẽ & Nguồn Tái Lập

- **13 bảng CSV (`tables/`):** [msd_video_profiles.csv](tables/msd_video_profiles.csv) · [msd_video_scorecard.csv](tables/msd_video_scorecard.csv) · [msd_video_sweep_sdpa.csv](tables/msd_video_sweep_sdpa.csv) · [msd_video_deployment_fa.csv](tables/msd_video_deployment_fa.csv) · [msd_video_paired_contrasts.csv](tables/msd_video_paired_contrasts.csv) · [msd_video_attention_summary.csv](tables/msd_video_attention_summary.csv) · [msd_video_attention_layers.csv](tables/msd_video_attention_layers.csv) · [msd_video_replay_summary.csv](tables/msd_video_replay_summary.csv) · [msd_video_heldout_summary.csv](tables/msd_video_heldout_summary.csv) · [msd_video_s1_slots_25k.csv](tables/msd_video_s1_slots_25k.csv) · [msd_video_s2_thirds_25k.csv](tables/msd_video_s2_thirds_25k.csv) · [msd_video_s3_zero_cut_25k.csv](tables/msd_video_s3_zero_cut_25k.csv) · [msd_video_vs_image_comparison.csv](tables/msd_video_vs_image_comparison.csv).
- **12 bộ hình 300 dpi (PDF + PNG, `figures/`):** `F0`–`F10` và `F11` (Video vs Image).
- **Báo cáo đơn lẻ:** [MSD-d1-video](../Baocao_MSD_d1_video_3B_20261226/bao_cao.md) · [MSD-d3-video](../Baocao_MSD_d3_video_3B_20261226/bao_cao.md) · [MSD-d5-video](../Baocao_MSD_d5_video_3B_20261226/bao_cao.md) · [MSD 1/3/5 Image Reference](../Sieu_tonghop_MSD_1_3_5_layers/README.md).
