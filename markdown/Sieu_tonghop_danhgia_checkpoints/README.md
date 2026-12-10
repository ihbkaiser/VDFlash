# Siêu tổng hợp đánh giá 7 candidate checkpoint (Block-Diffusion vs Tree-Draft)

Tổng hợp toàn bộ dữ liệu thực nghiệm chẩn đoán trên nền target `Qwen/Qwen2.5-VL-3B-Instruct` (`bf16`) cho **7 candidate checkpoint** thuộc 2 nhánh kiến trúc:
- **5 checkpoint Block-Diffusion (05–07/12/2026):** Đã audit đủ **58/58 job chạy bù** (mỗi checkpoint **5.200 ca/cặp**, tổng **26.000 ca/cặp**). Trạng thái báo cáo ghi **INCOMPLETE theo §8** do thiếu một số chuỗi từng mẫu/CI sau khi compact `summary_only`.
- **2 checkpoint Tree-Draft mới (08–10/12/2026):** `MSD-Qwen2.5VL-3B-d1` (`depth=5, top_k=10, max_nodes=59, rope=1d`) và `Sparrow-Qwen2.5-VL-3B` (`depth=3, top_k=8, max_nodes=30, IVSB layer 18`). Đã chạy mới trọn bộ 5 nhóm và đạt trạng thái **COMPLETE** (`0` ô thiếu).

> **Lưu ý đối chiếu phần cứng:** Các mốc `400` & `3K` đo trên `NVIDIA RTX A4000`; `13K` & `25K` của 5 checkpoint cũ đo trên `NVIDIA GeForce RTX 3090` (riêng `DSpark 13K` trên `A4000`), còn `13K`, `25K` và `Held-out` của `MSD-d1` & `Sparrow-Paper` đo trên Colab `NVIDIA L4`. Chỉ số `ESR ×` dùng `Target AR` ghép cặp cùng phiên trên chính GPU đó; các chỉ số `τ_effective`, `Δτ_eff`, `Draft KV MiB`, `Replay JSD/Hit@1`, `Attention Mass`, `Parity` và `Quality` là bất biến phần cứng.

## 1. Chỉ mục & Scorecard tổng hợp C1–C5 (7 checkpoints)

| Checkpoint | Nhánh | Kiến trúc | Trạng thái | C1 · Δτ_eff (Cut−Full) ở 25K | C2 · Replay 25K (JSD / ΔHit@1) | C3 · Bền vững Full (13K/400 · 25K/400) | C4 · ESR FA cao nhất (GPU) | C5 · Held-out (ô điểm · Parity) |
|---|---|---|---|---|---|---|---|---|
| [DFlash Balanced](DFlash_Balanced/bao_cao.md) | Block-Diffusion | `DFlash (block=16)` | INCOMPLETE (§8) | -0.019 [-0.071, 0.033] | 0.1532 bit / +0.46 pp | 0.889× · 0.884× | 1.058× (13K Ret10, 3090) | 6/12 · 22.0%–100.0% |
| [DFlash Sparrow-E2](DFlash_Sparrow_E2/bao_cao.md) | Block-Diffusion | `DFlash + IVSB (E2)` | INCOMPLETE (§8) | 0.153 [0.120, 0.189] | 0.1169 bit / +1.73 pp | 0.873× · 0.838× | 1.048× (13K Cut, 3090) | 9/12 · 22.0%–100.0% |
| [DFlash Visual-10% Self-Distill](DFlash_Visual10_Self_Distill/bao_cao.md) | Block-Diffusion | `DFlash + Self-Distill 10%` | INCOMPLETE (§8) | 0.056 | 0.1816 bit / +1.16 pp | 0.878× · 0.859× | 1.053× (13K Ret10, 3090) | 3/12 · 22.0%–100.0% |
| [DFlash Sparrow-Smatched](DFlash_Sparrow_Smatched/bao_cao.md) | Block-Diffusion | `DFlash + IVSB (Smatched)` | INCOMPLETE (§8) | 0.493 [0.417, 0.573] | 0.3603 bit / +5.91 pp | 0.794× · 0.735× | 1.051× (13K Cut, 3090) | 9/12 · 22.0%–100.0% |
| [DSpark Balanced](DSpark_Balanced/bao_cao.md) | Block-Diffusion | `DSpark (block=16)` | INCOMPLETE (§8) | -0.122 | 0.3724 bit / -1.77 pp | 0.925× · 0.929× | 1.017× (13K Full, A4000) | 0/12 · 18.0%–100.0% |
| [MSD-Qwen2.5VL-3B-d1](../Baocao_MSD_d1_3B_20261208/bao_cao.md) | Tree-Draft | `Tree depth=5, top_k=10, max=59` | COMPLETE | 1.803 [1.730, 1.873] | 0.8516 bit / +40.21 pp | 0.507× · 0.474× | 1.109× (13K Cut, L4) | 9/9 · 27.0%–100.0% |
| [Sparrow-Qwen2.5-VL-3B](../Baocao_Sparrow_Paper_3B_20261208/bao_cao.md) | Tree-Draft | `Tree depth=3, top_k=8, max=30, IVSB L18` | COMPLETE | 1.119 [1.065, 1.173] | 0.6062 bit / +31.68 pp | 0.688× · 0.616× | 1.168× (13K Cut, L4) | 9/9 · 20.0%–100.0% |

## 2. Nhóm 1A · Phản ứng với Visual Cut & Độ sụp đổ Context Dài (`SDPA`, `400 → 25K`)

![F1 · Phản ứng Cut và Sweep 25K](figures/F1_7ckpt_visual_cut_sweep.png)

![F2 · Độ bền vững context dài Full](figures/F2_7ckpt_long_context_collapse.png)

| Checkpoint | 400 Full → Cut (Δτ) | 3K Full → Cut (Δτ) | 13K Full → Cut (Δτ) | 25K Full → Cut (Δτ) | 25K Ret10 τ_eff | 25K Zero τ_eff |
|---|---|---|---|---|---|---|
| [DFlash Bal](DFlash_Balanced/bao_cao.md) | 2.545 → 2.439 (-0.106) | 2.402 → 2.310 (-0.092) | 2.264 → 2.185 (-0.078) | 2.250 → 2.232 (-0.019) | 2.320 | 2.125 |
| [DFlash E2](DFlash_Sparrow_E2/bao_cao.md) | 2.495 → 2.491 (-0.004) | 2.392 → 2.417 (+0.025) | 2.178 → 2.249 (+0.071) | 2.091 → 2.245 (+0.153) | 2.253 | 2.201 |
| [DFlash V10](DFlash_Visual10_Self_Distill/bao_cao.md) | 2.553 → 2.469 (-0.084) | 2.400 → 2.352 (-0.048) | 2.242 → 2.219 (-0.023) | 2.192 → 2.248 (+0.056) | 2.344 | 2.151 |
| [DFlash Smatched](DFlash_Sparrow_Smatched/bao_cao.md) | 2.383 → 2.490 (+0.107) | 2.219 → 2.377 (+0.158) | 1.891 → 2.241 (+0.350) | 1.752 → 2.245 (+0.493) | 2.215 | 2.083 |
| [DSpark Bal](DSpark_Balanced/bao_cao.md) | 2.095 → 2.018 (-0.078) | 2.066 → 1.950 (-0.116) | 1.938 → 1.818 (-0.120) | 1.946 → 1.824 (-0.122) | 1.924 | 1.848 |
| [MSD-d1](../Baocao_MSD_d1_3B_20261208/bao_cao.md) | 3.273 → 3.746 (+0.473) | 2.281 → 3.533 (+1.253) | 1.659 → 3.349 (+1.690) | 1.550 → 3.353 (+1.803) | 2.289 | 2.734 |
| [Sparrow-Paper](../Baocao_Sparrow_Paper_3B_20261208/bao_cao.md) | 3.424 → 3.421 (-0.003) | 3.320 → 3.351 (+0.032) | 2.358 → 3.250 (+0.892) | 2.109 → 3.228 (+1.119) | 3.164 | 2.454 |

**Phân tích nhóm 1A (hai chế độ phân tách rõ theo kiến trúc):**
- **Hai checkpoint Tree-Draft (`MSD-d1` và `Sparrow-Paper`) bộc lộ hiệu ứng sụp đổ ngữ cảnh dài cực mạnh ở `Full`, nhưng bùng nổ khi `Cut`/`Ret10`:**
  - `MSD-d1` tụt từ `τ_eff = 3.273` (`400 Full`) xuống `1.659` (`13K Full`, mất `49.3%`) và **`1.550`** (`25K Full`, hệ số bền vững chỉ **`0.474×`**). Khi `Cut` bỏ visual KV của draft, `τ_eff` nhảy vọt trở lại **`3.353`** (`Δτ = +1.803` tại `25K`). Ngay cả `Ret10` giữ `10%` visual vẫn khôi phục lên `2.289` (`13K`: `2.407`).
  - `Sparrow-Paper 3B` (cơ chế `IVSB layer 18`) gần như miễn nhiễm với visual tokens trong vùng ngắn/trung (`400`: `Δτ = -0.003`; `3K`: `Δτ = +0.032`, `Full τ_eff = 3.320–3.424`), nhưng sụp mạnh khi vượt ra ngoài phân phối huấn luyện lên `13K` (`Full = 2.358`, `Δτ = +0.892`) và `25K` (`Full = 2.109`, `Δτ = +1.119`). Điểm đặc biệt của `Sparrow-Paper`: chỉ cần **`Ret10` (`2,468` visual tokens)** đã khôi phục gần như toàn bộ hiệu năng của `Cut` (`τ_eff = 3.164` vs `3.228` tại `25K`; `3.223` vs `3.250` tại `13K`).
- **Nhóm Block-Diffusion (`DFlash` / `DSpark`) bền vững hơn ở `Full`, ngoại trừ biến thể đồng hóa chiều dài ngắn `Sparrow-Smatched`:**
  - `DFlash Balanced` và `DFlash Visual-10% Self-Distill` giữ `Full` rất ổn định (`25K/400 = 0.884×` và `0.859×`), `Cut` gần như trung tính hoặc hơi giảm nhẹ ở `400–13K` (`Δτ = -0.106` đến `+0.056`), và đạt đỉnh nhẹ ở **`Ret10`** (`2.320` và `2.344` ở `25K SDPA`).
  - `DFlash Sparrow-E2` có cơ chế cân bằng rất sạch: ít bị tụt ở `Full` (`2.091` ở `25K`, `0.838×`), tăng nhẹ và đều khi `Ret10`/`Cut` (`2.253`/`2.245`, `Δτ = +0.153`).
  - `DFlash Sparrow-Smatched` phản ứng trung gian (`25K Full` tụt về `1.752`, `Cut` cứu lên `2.245`, `Δτ = +0.493`), tương đồng về bản chất với `Sparrow-Paper` ở mức độ nhẹ hơn.
  - `DSpark Balanced` là checkpoint duy nhất mà `Cut` làm giảm `τ_eff` ở mọi budget (`Δτ = -0.078` đến `-0.122`), cho thấy draft phụ thuộc trực tiếp vào visual context hơn dù mức `τ_eff` nền thấp (`1.82–2.10`).

## 3. Nhóm 1A & 1A-FA · Speedup Thực Đo (`ESR ×`, `DSR ×`) & Áp lực Draft KV Cache

![F3 · Speedup ESR 7 checkpoints qua các budget SDPA và vdflash_fa](figures/F3_7ckpt_speedup_all_budgets.png)

![F4 · Decode Speedup DSR và Draft KV Cache 25K](figures/F4_7ckpt_dsr_and_kv.png)

| Checkpoint (GPU) | 13K Full (τ / ESR) | 13K Ret10 (τ / ESR) | 13K Cut (τ / ESR) | 25K Full (τ / ESR) | 25K Ret10 (τ / ESR) | 25K Cut (τ / ESR) | KV 25K Full → Ret10 → Cut (MiB) |
|---|---|---|---|---|---|---|---|
| [DFlash Bal](DFlash_Balanced/bao_cao.md) (`3090`) | 2.225 / **1.039×** | 2.282 / **1.058×** | 2.176 / **1.047×** | 2.248 / **1.009×** | 2.350 / **1.031×** | 2.223 / **1.024×** | 72.84 → 7.77 → 0.54 |
| [DFlash E2](DFlash_Sparrow_E2/bao_cao.md) (`3090`) | 2.143 / **1.027×** | 2.231 / **1.046×** | 2.252 / **1.048×** | 2.089 / **0.998×** | 2.271 / **1.018×** | 2.285 / **1.019×** | 72.84 → 7.77 → 0.54 |
| [DFlash V10](DFlash_Visual10_Self_Distill/bao_cao.md) (`3090`) | 2.234 / **1.045×** | 2.312 / **1.053×** | 2.200 / **1.050×** | 2.191 / **1.011×** | 2.364 / **1.026×** | 2.242 / **1.026×** | 72.84 → 7.77 → 0.54 |
| [DFlash Smatched](DFlash_Sparrow_Smatched/bao_cao.md) (`3090`) | 1.907 / **0.996×** | 2.231 / **1.050×** | 2.247 / **1.051×** | 1.773 / **0.964×** | 2.247 / **1.020×** | 2.262 / **1.024×** | 72.84 → 7.77 → 0.54 |
| [DSpark Bal](DSpark_Balanced/bao_cao.md) (`A4000/3090`) | 1.958 / **1.017×** | 1.912 / **1.014×** | 1.846 / **1.006×** | 1.950 / **0.992×** | 1.937 / **0.999×** | 1.832 / **0.990×** | 72.81 → 7.74 → 0.51 |
| [MSD-d1](../Baocao_MSD_d1_3B_20261208/bao_cao.md) (`L4`) | 1.664 / **0.788×** | 2.384 / **0.960×** | 3.366 / **1.109×** | 1.555 / **0.809×** | 2.310 / **0.965×** | 3.384 / **1.069×** | 24.27 → 2.58 → 0.17 |
| [Sparrow-Paper](../Baocao_Sparrow_Paper_3B_20261208/bao_cao.md) (`L4`) | 2.350 / **1.016×** | 3.213 / **1.168×** | 3.216 / **1.168×** | 2.123 / **0.962×** | 3.215 / **1.101×** | 3.232 / **1.104×** | 194.13 → 20.60 → 1.32 |

**Phân tích triển khai & bộ nhớ Draft KV:**
- **Chi phí Draft KV Cache của `Sparrow-Paper` cao gấp ~8× `MSD-d1` và ~2.7× `DFlash` ở chế độ `Full`:** Tại `25K Full`, `Sparrow-Paper` chiếm tới **`194.13 MiB`** (`105.73 MiB` ở `13K`), so với `72.84 MiB` ở `DFlash` và chỉ `24.27 MiB` ở `MSD-d1`. Khi bật **`Ret10`**, Draft KV của `Sparrow-Paper` giảm **9.4×** (`194.13 → 20.61 MiB`), và ở **`Cut`** giảm **146×** (`→ 1.33 MiB`), đưa về cùng mặt bằng bộ nhớ cực nhẹ (`0.17 MiB` ở `MSD-d1 Cut`, `0.54 MiB` ở `DFlash Cut`).
- **Speedup thực tế (`vdflash_fa`) dưới `13K–25K`:**
  - Trên `NVIDIA L4`, khi dùng `Cut`/`Ret10`, `Sparrow-Paper` đạt **`1.168×`** ở `13K` (`Ret10` & `Cut`) và **`1.104×` / `1.101×`** ở `25K`; `MSD-d1 Cut` đạt **`1.109×`** (`13K`) và **`1.069×`** (`25K`), dù cả hai đều chậm hơn AR ở `25K Full` (`0.809×` và `0.962×`). Nguyên nhân: `Cut` vừa nâng `τ_eff` lên `3.21–3.38`, vừa cắt thẳng thời gian `Draft+Verify` của `MSD-d1` tại `25K FA` từ `4.24s + 5.92s` xuống còn `1.50s + 2.73s` (và `Sparrow-Paper` từ `1.93s + 4.36s` xuống `0.77s + 2.84s`).
  - Trên `RTX 3090`, nhóm `DFlash` đạt **`1.048×–1.058×`** ở `13K` và **`1.019×–1.031×`** ở `25K` (`Ret10` hoặc `Cut`), trong đó `DFlash Balanced` / `Visual-10%` / `Sparrow-E2` giữ được `DSR` dương (`1.12×–1.22×`), còn `DFlash Sparrow-Smatched Full` bị chậm hơn AR (`0.964×` ở `25K`).

## 4. Nhóm 1B & 2 · Cơ chế Attention Sink & Fixed-Trajectory Replay

![F5 · Replay Fixed-Trajectory Full vs Cut](figures/F5_7ckpt_replay_mechanics.png)

![F6 · Attention Sink vào Visual Context](figures/F6_7ckpt_attention_sinks.png)

| Checkpoint | Visual Mass Full (`400 → 25K`) | 400 Replay (JSD / Full → Cut Hit@1 / Δ) | 13K Replay (JSD / Full → Cut Hit@1 / Δ) | 25K Replay (JSD / Full → Cut Hit@1 / Δ) |
|---|---|---|---|---|
| [DFlash Bal](DFlash_Balanced/bao_cao.md) | 15.0% → 45.0% | 0.0622 / 21.3% → 20.7% (-0.61 pp) | 0.1499 / 18.5% → 18.3% (-0.24 pp) | 0.1532 / 18.2% → 18.7% (+0.46 pp) |
| [DFlash E2](DFlash_Sparrow_E2/bao_cao.md) | 7.1% → 39.0% | 0.0061 / 21.2% → 21.1% (-0.07 pp) | 0.0729 / 17.7% → 18.7% (+0.94 pp) | 0.1169 / 16.7% → 18.4% (+1.73 pp) |
| [DFlash V10](DFlash_Visual10_Self_Distill/bao_cao.md) | 18.8% → 52.4% | 0.0643 / 22.0% → 21.4% (-0.55 pp) | 0.1531 / 18.5% → 19.0% (+0.53 pp) | 0.1816 / 17.8% → 19.0% (+1.16 pp) |
| [DFlash Smatched](DFlash_Sparrow_Smatched/bao_cao.md) | 14.9% → 53.7% | 0.0556 / 20.5% → 21.0% (+0.45 pp) | 0.2386 / 15.0% → 18.8% (+3.74 pp) | 0.3603 / 12.7% → 18.6% (+5.91 pp) |
| [DSpark Bal](DSpark_Balanced/bao_cao.md) | 11.0% → 36.8% | 0.1692 / 24.8% → 23.6% (-1.11 pp) | 0.3361 / 23.1% → 20.7% (-2.33 pp) | 0.3724 / 23.4% → 21.6% (-1.77 pp) |
| [MSD-d1](../Baocao_MSD_d1_3B_20261208/bao_cao.md) | 17.1% → 75.3% | 0.1616 / 43.6% → 52.6% (+9.01 pp) | 0.7963 / 9.0% → 46.2% (+37.17 pp) | 0.8516 / 6.1% → 46.3% (+40.21 pp) |
| [Sparrow-Paper](../Baocao_Sparrow_Paper_3B_20261208/bao_cao.md) | 0.5% → 71.8% | 0.0026 / 64.8% → 64.6% (-0.24 pp) | 0.4688 / 33.9% → 58.2% (+24.27 pp) | 0.6062 / 27.4% → 59.1% (+31.68 pp) |

**Bằng chứng cơ chế thống nhất giữa Group 1B và Group 2 (giải thích nguyên nhân gốc rễ):**
1. **Cơ chế sụp đổ của `MSD-d1` là ngộp attention vào visual context dài:** Khi tăng context từ `400` lên `25K` dưới chế độ `Full`, `Visual Mass` trong attention của `MSD-d1` phình từ **`17.1%` → `41.4%` (`3K`) → `66.8%` (`13K`) → `75.3%` (`25K`)**, bóp nghẹt attention vào ngữ cảnh text đang sinh (`current_draft` giảm `14.3% → 7.5%`). Hệ quả trực tiếp trên `Replay`: `Hit@1` ở `Full` rơi tự do từ **`43.6%` (`400`) → `9.0%` (`13K`) → `6.1%` (`25K`)**, còn `Cut` giữ nguyên quỹ đạo ở **`46.3%`** (`ΔHit@1 = +40.21 pp`, `JSD = 0.8516 bit`).
2. **Cơ chế phân pha bất ngờ của `Sparrow-Paper 3B` (`IVSB` gãy ở ngoài ngưỡng dài):** Ở `400` và `3K`, `IVSB layer 18` đẩy `Visual Mass Full` xuống rất thấp (**`0.5%`** ở `400`, **`9.8%`** ở `3K`), nên `Full` gần như trùng `Cut` (`JSD = 0.003` và `0.028` bit; `Hit@1 Full` `64.8%` / `60.5%`). Nhưng khi lên `13K` và `25K`, cơ chế chọn lọc mềm không chặn nổi dòng visual token quá dài — `Visual Mass` nhảy vọt lên **`57.1%` (`13K`)** và **`71.8%` (`25K`)**, kéo `Hit@1 Full` tụt từ `60.5% → 33.9% → 27.4%` (`JSD = 0.6062 bit`, `ΔHit@1 Cut − Full = +31.68 pp`).
3. **Vì sao `DFlash` (nhất là `Sparrow-E2` và `Balanced`) kháng ngập tốt hơn nhiều ở `Full`:** Tại `25K Full`, `Visual Mass` của `DFlash Sparrow-E2` chỉ dừng ở **`39.0%`** (và `Balanced` `45.0%`), `JSD` giữ rất nhỏ (`0.1169` và `0.1532` bit), khiến độ lệch `ΔHit@1` chỉ **`+1.73 pp`** và **`+0.46 pp`**. Riêng `DFlash Sparrow-Smatched` để lọt nhiều visual mass hơn (`53.7%` ở `25K`), tạo độ lệch trung gian (`+5.91 pp`).

## 5. Nhóm 3 · Khái quát hóa trên 3 Benchmark Held-out (`VideoChair`, `VidHalluc`, `MVBench`)

![F7 · Held-out τ_effective và Speedup ESR trên 7 checkpoints](figures/F7_7ckpt_heldout_tau_speed.png)

| Checkpoint (GPU) | VideoChair `τ_eff` (Full / Ret10 / Cut) | VideoChair ESR / Parity / ΔRecall | VidHalluc `τ_eff` (Full / Ret10 / Cut) | VidHalluc ESR / Parity / ΔAcc | MVBench `τ_eff` (Full / Ret10 / Cut) | MVBench ESR / Parity / ΔAcc |
|---|---|---|---|---|---|---|
| [DFlash Bal](DFlash_Balanced/bao_cao.md) (`A4000`) | 2.493 / 2.477 / 2.389 | 1.29–1.34× / 22–22% / +0.001..+0.001 (2/3) | 1.985 / 2.011 / 2.018 | 1.03–1.04× / 92–92% / 0.000 (2/3) | 1.625 / 1.804 / 1.849 | 0.99–1.00× / 100–100% / 0.000 (2/3) |
| [DFlash E2](DFlash_Sparrow_E2/bao_cao.md) (`A4000`) | 2.436 / 2.457 / 2.445 | 1.30–1.31× / 22–22% / +0.001..+0.001 (3/3) | 2.338 / 2.406 / 2.364 | 1.05–1.05× / 92–92% / 0.000 (3/3) | 1.979 / 2.167 / 2.237 | 1.00–1.01× / 100–100% / 0.000 (3/3) |
| [DFlash V10](DFlash_Visual10_Self_Distill/bao_cao.md) (`A4000`) | 2.521 / 2.544 / 2.464 | 1.34–1.36× / 22–22% / +0.001..+0.001 (1/3) | 1.996 / 2.047 / 2.094 | 1.03–1.05× / 92–92% / 0.000 (1/3) | 1.576 / 1.723 / 1.820 | 0.99–1.01× / 100–100% / 0.000 (1/3) |
| [DFlash Smatched](DFlash_Sparrow_Smatched/bao_cao.md) (`A4000`) | 2.276 / 2.477 / 2.459 | 1.28–1.36× / 22–22% / +0.001..+0.001 (3/3) | 1.867 / 2.095 / 2.114 | 1.00–1.02× / 94–94% / 0.000 (3/3) | 1.712 / 1.726 / 1.815 | 1.00–1.01× / 100–100% / 0.000 (3/3) |
| [DSpark Bal](DSpark_Balanced/bao_cao.md) (`A4000`) | 2.115 / 2.077 / 1.975 | 1.15–1.19× / 18–18% / N/D | 1.328 / 1.320 / 1.320 | 0.92–0.93× / 91–91% / N/D | 1.374 / 1.385 / 1.393 | 0.97–0.97× / 100–100% / N/D |
| [MSD-d1](../Baocao_MSD_d1_3B_20261208/bao_cao.md) (`L4`) | 2.465 / 3.590 / 3.654 | 1.12–1.54× / 27–30% / -0.004..-0.003 (3/3) | 2.757 / 4.211 / 4.228 | 1.00–1.11× / 91–94% / 0.000 (3/3) | 1.715 / 2.497 / 2.616 | 0.94–0.99× / 100–100% / 0.000 (3/3) |
| [Sparrow-Paper](../Baocao_Sparrow_Paper_3B_20261208/bao_cao.md) (`L4`) | 3.377 / 3.382 / 3.368 | 1.79–1.79× / 20–31% / -0.004..-0.004 (3/3) | 3.116 / 3.204 / 3.230 | 1.18–1.18× / 91–92% / 0.000 (3/3) | 2.037 / 2.032 / 2.032 | 1.01–1.02× / 100–100% / 0.000 (3/3) |

**Phân tích chất lượng & tốc độ Held-out:**
- **Tính bảo toàn chất lượng tác vụ (Output Contract):** Trên `MVBench` (500 mẫu trắc nghiệm ngắn), cả **7/7 checkpoint** đạt **100% greedy parity** (và `ΔAccuracy = 0.000` ở mọi model có điểm). Trên `VidHalluc` (100 mẫu), tất cả đạt **91–94% parity** với `ΔAccuracy = 0.000` tuyệt đối. Trên `VideoChair` (mô tả dài 128 token), parity dao động `18–31%` do khác tie-break FP/BF16, nhưng sai khác `gt_object_recall` đều cực nhỏ (`-0.004` đến `+0.0015`).
- **Lợi thế `τ_effective` của Tree-Draft ở sinh tự do trên Video ngắn/trung bình:** Trên `VideoChair`, `MSD-d1 Cut/Ret10` (`3.654` / `3.590`) và `Sparrow-Paper` (`3.368–3.382`) đạt độ dài chấp nhận cao hơn ~`+0.9–1.2 token/vòng` so với nhóm `DFlash` (`2.28–2.54`). Trên `VidHalluc`, `MSD-d1 Cut` (`4.228`) và `Sparrow-Paper Cut` (`3.230`) cũng cao hơn rõ rệt (`DFlash`: `1.87–2.41`). Trên `MVBench` (câu trả lời cực ngắn, `max_new_tokens=64`), biên độ chênh lệch thu hẹp (`1.72–2.62` cho `MSD-d1`/`DFlash`, `2.03` cho `Sparrow-Paper`) vì phần lớn chuỗi kết thúc chỉ sau 1–3 token.

## 6. Kết luận tổng hợp & Khuyến nghị lựa chọn checkpoint

1. **Nếu cần triển khai thực tế ở context dài (`13K–25K` dưới `vdflash_fa`) với `Ret10` hoặc `Cut`:**
   - **Nhánh Tree-Draft:** **`Sparrow-Qwen2.5-VL-3B` (`Ret10` / `Cut`)** cho speedup trên `L4` cao nhất (**`1.168×`** ở `13K`, **`1.101×–1.104×`** ở `25K`) kèm `τ_eff ~3.22` ổn định và `Draft KV` giảm từ `194 MiB` xuống `20.6 MiB` (`Ret10`) / `1.33 MiB` (`Cut`). **`MSD-d1 Cut`** đạt `τ_eff` cao nhất (`3.366–3.384`) và `1.109×` (`13K`) / `1.069×` (`25K`), nhưng **không dùng được ở `Full`** (`0.788×–0.809×` FA; `1.550` SDPA) vì sụp đổ `Visual Mass` (`75.3%`).
   - **Nhánh Block-Diffusion (`RTX 3090`):** **`DFlash Balanced` / `DFlash Visual-10% Self-Distill` / `DFlash Sparrow-E2`** đạt **`1.048×–1.058×`** (`13K`) và **`1.019×–1.031×`** (`25K`), đồng thời **chịu tải tốt cả ở chế độ `Full`** mà không bị sụp đổ thảm khốc.
2. **Nếu yêu cầu độ bền vững ở chế độ `Full` (không được phép cắt/lọc visual context):** **`DFlash Balanced`** (`τ_eff = 2.250` ở `25K`, `25K/400 = 0.884×`) và **`DFlash Visual-10% Self-Distill`** / **`DFlash Sparrow-E2`** vượt trội rõ rệt so với hai tree-draft (`MSD-d1` rơi xuống `1.550`, `Sparrow-Paper` rơi xuống `2.109` kèm KV `194.13 MiB`).
3. **Bài học thiết kế rút ra:** `IVSB` ở `Sparrow-Paper` chỉ giữ được miễn nhiễm visual flood trong vùng độ dài được huấn luyện (`400–3K`, `Visual Mass < 10%`); muốn tree-draft chạy ổn định ở `13K–25K` mà không cần `Cut` cứng, cần kết hợp **training hoặc calibration chống tràn visual token ở budget cao (`13K–25K`)** (như cơ chế mà `DFlash Sparrow-E2` / `Visual-10%` đã kiểm soát `Visual Mass ≤ 39–52%`), hoặc triển khai trực tiếp với **`Ret10` / `Cut` dưới `vdflash_fa`**.

## 7. Phụ lục bảng số liệu & nguồn đối chiếu

- **Bảng CSV tổng hợp 7 checkpoints:** [Scorecard C1–C5](tables/seven_ckpt_scorecard.csv) · [Sweep SDPA](tables/seven_ckpt_sweep_sdpa.csv) · [Deployment FA](tables/seven_ckpt_deployment_fa.csv) · [Replay](tables/seven_ckpt_replay_summary.csv) · [Attention](tables/seven_ckpt_attention_summary.csv) · [Held-out](tables/seven_ckpt_heldout_summary.csv)
- **Báo cáo chi tiết từng checkpoint:**
  - Block-Diffusion (58/58 job audited, `INCOMPLETE §8`): [DFlash Balanced](DFlash_Balanced/bao_cao.md) · [DFlash Sparrow-E2](DFlash_Sparrow_E2/bao_cao.md) · [DFlash Visual-10% Self-Distill](DFlash_Visual10_Self_Distill/bao_cao.md) · [DFlash Sparrow-Smatched](DFlash_Sparrow_Smatched/bao_cao.md) · [DSpark Balanced](DSpark_Balanced/bao_cao.md)
  - Tree-Draft (`COMPLETE`): [MSD-Qwen2.5VL-3B-d1](../Baocao_MSD_d1_3B_20261208/bao_cao.md) · [Sparrow-Qwen2.5-VL-3B](../Baocao_Sparrow_Paper_3B_20261208/bao_cao.md)
- **Tài liệu chiến dịch & template:** [Audit 58/58 job và nguồn](../../results/checkpoint_followup_campaign_20261205/coverage_report.md) · [Kế hoạch chạy bù 5 checkpoint](KE_HOACH_THUC_NGHIEM_BO_SUNG_5_CHECKPOINT.md) · [Template chẩn đoán](../TEMPLATE_CHAN_DOAN_CHECKPOINT.md)
