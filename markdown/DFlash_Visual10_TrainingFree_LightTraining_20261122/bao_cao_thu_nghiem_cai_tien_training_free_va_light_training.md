# Báo cáo thử nghiệm các phương pháp cải tiến Training-Free (Nhóm A) & Light-Training (Nhóm B) cho Visual-10% DFlash trên FlashAttention

**Ngày cập nhật:** 2026-11-22  
**Target model:** `Qwen/Qwen2.5-VL-3B-Instruct` (`bfloat16`)  
**Attention backend:** **`vdflash_fa`** ([`fa_backend.py`](../../src/train_VLM/fa_backend.py) — PyTorch FlashAttention-2 + Split-KV GQA LSE merge cho cả Target ViT, Target Prefill, Target AR Decode, Target Linear Verify, Target DDTree Verify và Draft Forward; giữ nguyên bộ số đo baseline **`sdpa`** cũ để đối chiếu trực tiếp).  
**Hai mốc đối chứng song song:**
1. **`F0_Normal` (DFlash bình thường 100% visual):** `qwen25vl-3b-dflash-llava68k-h32-depth3-latest` (3 layers `[1, 9, 17, 25, 33]`, giữ **100%** visual tokens, verify chuỗi tuyến tính 16 token).
2. **`Base_16` (Visual-10% Self-Distillation chuẩn):** `visual10-1593-b200-batch4-accumfix-latest` (cùng 3 layers, giữ **10%** visual tokens bằng `temporal_spatial`, verify chuỗi tuyến tính 16 token).
*(Bổ sung nhánh `F0_DDTree_N12` — DFlash 100% visual gắn `DDTree-N12` — để tách riêng đóng góp của cấu trúc cây `DDTree` khỏi đóng góp của nén `Visual-10%` ở ngữ cảnh dài.)*

**Tập đánh giá:** 25 video đầu của VDC50 (ghép cặp cùng GPU ở 2 ngưỡng token thị giác: `3K` trên RTX A4000 16GB và `25K` trên RTX 3090 24GB; `max_new_tokens=128`; chạy lại toàn bộ 6 phiên đo trên `vdflash_fa`).  
**Thước đo:** $\tau_{\mathrm{effective}}$ (gồm bonus token), $\Delta\tau$ ghép cặp với cả **`F0_Normal`** và **`Base_16`** qua **2.000 lần bootstrap 95% CI**, E2E speedup và Decode-only speedup so với Target AR, Speedup trực tiếp so với **`F0_Normal`** và `Base_16`, phân rã độ trễ (`prefill`, `selection`, `draft`, `verify`, `ms/round`), `greedy_parity_rate`, và đối chiếu trực tiếp **`SDPA → FA`**.

---

## Tóm tắt điều hành (Executive Summary)

1. **Chuyển toàn bộ quy trình sang FlashAttention (`vdflash_fa`) phá vỡ ngưỡng `1.0× AR` ở `25K` trên mọi nhánh:**
   - Với `sdpa` trước đây, mọi bước verify `Q > 1` trên `25K` phải materialize 4D attention mask và `repeat_kv` 8× (`2 → 16` KV heads), khiến 1 bước verify đắt `95.9–100.7 ms` (gấp ~5.3× bước AR `18.2 ms`), kéo E2E `25K` xuống `0.736×–0.825× AR`.
   - Khi chuyển sang `vdflash_fa` (Split-KV `_flash_attention_forward` trên `K_past` không tạo 4D mask, giữ nguyên GQA `2` KV heads, gộp exact FP32 LSE với khối `Q × Q` cục bộ), **`verify/vòng` ở `25K` giảm ~3.3× từ `95.9–100.7 ms` xuống `28.6–30.6 ms`** (tổng thời gian `verify` giảm **3.10×–3.48×**), đưa **100% các nhánh ở `25K` vượt mốc `1.0× AR` (`1.014×–1.077×` E2E, `1.07×–1.48×` Decode-only)**.
2. **So với DFlash bình thường (`F0_Normal` 100% visual) trên `vdflash_fa`, `TF3_ddtree_n12` (`Visual-10% + DDTree-N12`, Training-Free) dẫn đầu toàn diện trên 100% (25/25) video:**
   - Tại **`3K`** (RTX A4000, `AR = 3.902 s`): $\tau_{\mathrm{effective}}$ tăng từ **`2.360 → 3.080`** (**`+0.720 [+0.630, +0.809]`**, thắng **25/25** mẫu), độ trễ giảm **`2.886 s → 2.543 s`**, đẩy **E2E speedup vs AR từ `1.356× → 1.538× [1.510, 1.566]`** (`Decode-only = 1.99×`), nhanh hơn `F0_Normal` **`1.136× [1.114, 1.157]`** trên **25/25** mẫu.
   - Tại **`25K`** (RTX 3090, `AR = 9.961 s`): $\tau_{\mathrm{effective}}$ tăng từ **`2.201 → 2.916`** (**`+0.715 [+0.643, +0.786]`**, thắng **25/25** mẫu), số vòng giảm `57.8 → 43.4` (`-24.9%`), `verify` giảm `1.769 s → 1.283 s` (`-27.5%`), `draft` giảm `0.224 s → 0.129 s` (`-42.4%`), tổng E2E giảm **`9.829 s → 9.313 s`** (`E2E vs AR = 1.070× [1.063, 1.077]`; trong `groupA_25k` đạt **`9.246 s`**, **`1.077× [1.070, 1.083]`**, `Decode-only = 1.48×`).
   - **Tác dụng hiệp đồng 10% visual + Tree tại `25K` giữ vững như cũ:** `TF3_ddtree_n12` vượt `F0_DDTree_N12` `+0.169` $\tau$ (`2.916` vs `2.747`) và nhanh hơn `0.126 s` (`9.313 s` vs `9.439 s`).
3. **Kết quả các nhánh còn lại giữ nguyên quy luật trên `vdflash_fa`:**
   - **Nhóm dẫn đầu (vượt mạnh cả `F0_Normal` và `Base_16`):** `TF3_ddtree_n12` (`+0.720` @ 3K; `+0.715` @ 25K vs `F0_Normal`), `LT2_ddtree_n8` (`+0.545` @ 3K; `+0.615` @ 25K vs `F0_Normal`), `TF3_ddtree_n8` (`+0.583` @ 3K; `+0.523` @ 25K vs `F0_Normal`).
   - **Nhóm trung bình (vượt `F0_Normal`, ngang `Base_16`):** `Base_16`, `LT2_16`, `TF1_trunc6`, `LT2_trunc6`, `TF1_conf`, `TF4_query_guided`. Trong đó **`TF1_trunc6` và `TF1_conf` cắt chiều dài verify về 4.6–5.9 tokens** giúp nhích nhẹ E2E speedup (`1.037× → 1.043×` @ 25K; `1.318× → 1.338×` @ 3K) nhờ `ver/rnd` giảm thêm `1.0–1.5 ms`.
   - **Nhóm kém hiệu quả:** `TF2_refine` và `LT1_refine` đều tụt $\tau$ (`-0.09` đến `-0.19` vs `Base_16`) và tốn gấp `~1.7×` thời gian draft cho Pass 2.

---

## 1. Đối chiếu trực tiếp `SDPA → FlashAttention (vdflash_fa)` ở 25K & 3K

![SDPA vs FlashAttention 25K](figures/fig9_sdpa_vs_fa_25k.png)

### 1.1. Tác động hệ thống tại `25K` (RTX 3090, `N=25`, `max_new_tokens=128`)

| Phiên / Nhánh | `SDPA` Total (s) | `SDPA` vs AR | **`FA` Total (s)** | **`FA` vs AR** | Speedup `FA / SDPA` | `Verify` (`SDPA → FA`) | Hệ số giảm `Verify` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `AR Target` (`f0_compare_25k`) | `9.735` | `1.000×` | `9.961` | `1.000×` | `0.977×` *(giữ nguyên Q=1)* | — | — |
| `F0_Normal` (100% Vis, Linear) | `13.260` | `0.736×` | **`9.829`** | **`1.014×`** | **`1.349×`** | `5.484 s → 1.769 s` | **`3.10×↓`** |
| `F0_DDTree_N12` (100% Vis, Tree) | `12.222` | `0.797×` | **`9.439`** | **`1.056×`** | **`1.295×`** | `4.393 s → 1.353 s` | **`3.25×↓`** |
| `Base_16` (Visual-10%, Linear) | `13.272` | `0.747×` | **`9.602`** | **`1.037×`** | **`1.382×`** | `5.418 s → 1.671 s` | **`3.24×↓`** |
| `TF3_ddtree_n8` (Visual-10%, Tree-8) | `12.403` | `0.798×` | **`9.344`** | **`1.065×`** | **`1.327×`** | `4.508 s → 1.354 s` | **`3.33×↓`** |
| **`TF3_ddtree_n12`** (Visual-10%, Tree-12) | `12.091` | `0.819×` | **`9.246`** | **`1.077×`** | **`1.308×`** | `4.204 s → 1.278 s` | **`3.29×↓`** |
| `LT2_16` (Target CE, 16-tok) | `13.142` | `0.750×` | **`9.550`** | **`1.037×`** | **`1.376×`** | `5.336 s → 1.654 s` | **`3.23×↓`** |
| **`LT2_ddtree_n8`** (Target CE + Tree-8) | `12.355` | `0.797×` | **`9.233`** | **`1.073×`** | **`1.338×`** | `4.508 s → 1.294 s` | **`3.48×↓`** |

### 1.2. Tác động tại `3K` (RTX A4000, `N=25`)

- `F0_Normal`: `verify 1.804 s → 1.478 s`, tổng `3.192 s → 2.886 s`, E2E vs AR tăng **`1.223× → 1.356×`**.
- `Base_16`: `verify 1.763 s → 1.442 s`, tổng `3.136 s → 2.830 s`, E2E vs AR tăng **`1.246× → 1.384×`**.
- `F0_DDTree_N12`: `verify 1.354 s → 1.145 s`, tổng `2.758 s → 2.569 s`, E2E vs AR tăng **`1.414× → 1.522×`**.
- **`TF3_ddtree_n12`:** `verify 1.356 s → 1.127 s`, tổng `2.757 s → 2.543 s`, E2E vs AR tăng **`1.414× → 1.538×`**.

---

## 2. Đối chứng trực tiếp trên cùng GPU với DFlash bình thường (`F0_Normal` & `F0_DDTree_N12`, `vdflash_fa`)

![Direct Paired Comparison vs Normal DFlash](figures/fig8_vs_normal_dflash.png)

### 2.1. Ngưỡng 3K visual tokens (`cuda:1` — RTX A4000, `AR = 3.902 s [3.859, 3.941]`)

| Nhánh | $\tau_{\mathrm{eff}}$ [95% CI] | $\Delta\tau$ vs `F0_Normal` [95% CI] *(Win $\tau$/t)* | Độ trễ (s) | E2E vs AR [95% CI] *(Decode)* | Speedup vs `F0_Normal` [95% CI] | Rounds (`ver ms/r`) | `ver` / `dft` (s) | Parity |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|
| `F0_Normal` *(100%)* | `2.360 [2.267, 2.468]` | `+0.000` *(—)* | `2.886` | `1.356× [1.327, 1.389]` *(`1.59×`)* | `1.000×` | `54.0` *(`27.4`)* | `1.478 / 0.224` | `16.0%` |
| `Base_16` *(10%)* | `2.424 [2.320, 2.534]` | `+0.064 [+0.012, +0.117]` *(64%/72%)* | `2.830` | `1.384× [1.353, 1.415]` *(`1.64×`)* | `1.021× [1.007, 1.034]` | `52.6` *(`27.4`)* | `1.442 / 0.209` | `12.0%` |
| `F0_DDTree_N12` *(100%)* | `3.024 [2.920, 3.127]` | `+0.663 [+0.600, +0.725]` *(100%/96%)* | `2.569` | `1.522× [1.494, 1.551]` *(`1.95×`)* | `1.124× [1.105, 1.141]` | `42.0` *(`27.3`)* | `1.145 / 0.192` | `0.0%` |
| **`TF3_ddtree_n12` *(10%)*** | **`3.080 [2.976, 3.183]`** | **`+0.720 [+0.630, +0.809]` *(100%/100%)*** | **`2.543`** | **`1.538× [1.510, 1.566]` *(`1.99×`)*** | **`1.136× [1.114, 1.157]`** | **`41.3` *(`27.3`)*** | **`1.127 / 0.180`** | `4.0%` |

### 2.2. Ngưỡng 25K visual tokens (`cuda:0` — RTX 3090, `AR = 9.961 s [9.878, 10.051]`)

| Nhánh | $\tau_{\mathrm{eff}}$ [95% CI] | $\Delta\tau$ vs `F0_Normal` [95% CI] *(Win $\tau$/t)* | Độ trễ (s) | E2E vs AR [95% CI] *(Decode)* | Speedup vs `F0_Normal` [95% CI] | Rounds (`ver ms/r`) | `ver` / `dft` (s) | Parity |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|
| `F0_Normal` *(100%)* | `2.201 [2.118, 2.275]` | `+0.000` *(—)* | `9.829` | `1.014× [1.006, 1.021]` *(`1.07×`)* | `1.000×` | `57.8` *(`30.6`)* | `1.769 / 0.224` | `12.0%` |
| `Base_16` *(10%)* | `2.317 [2.236, 2.390]` | `+0.116 [+0.053, +0.182]` *(76%/88%)* | `9.644` | `1.033× [1.025, 1.042]` *(`1.17×`)* | `1.019× [1.013, 1.026]` | `54.7` *(`30.6`)* | `1.675 / 0.145` | `16.0%` |
| `F0_DDTree_N12` *(100%)* | `2.747 [2.656, 2.836]` | `+0.546 [+0.490, +0.607]` *(100%/100%)* | `9.439` | `1.056× [1.049, 1.062]` *(`1.32×`)* | `1.041× [1.036, 1.047]` | `45.8` *(`29.5`)* | `1.353 / 0.196` | `40.0%` |
| **`TF3_ddtree_n12` *(10%)*** | **`2.916 [2.820, 3.014]`** | **`+0.715 [+0.643, +0.786]` *(100%/100%)*** | **`9.313`** | **`1.070× [1.063, 1.077]` *(`1.44×`)*** | **`1.055× [1.050, 1.061]`** | **`43.4` *(`29.5`)*** | **`1.283 / 0.129`** | `16.0%` |

---

## 3. Kết quả định lượng đầy đủ Nhóm A (Training-Free trên `vdflash_fa`, VDC50 `N=25`)

![Group A Training-Free](figures/fig5_groupA_training_free.png)

*Ghi chú:* $\Delta\tau$ vs `Base_16` đo ghép cặp trong cùng phiên `groupA`; $\Delta\tau$ vs `F0_Normal` đo ghép cặp theo từng `video_id` với nhánh `F0_Normal` tại Mục 2 (`vs_f0_cross`).

### 3.1. Ngưỡng 3K visual tokens (`cuda:1` — RTX A4000, `AR = 4.410 s [4.339, 4.479]`)

| Nhánh | $\tau_{\mathrm{eff}}$ [95% CI] | $\Delta\tau$ vs `F0_Normal` *(Win)* | $\Delta\tau$ vs `Base_16` [95% CI] | Độ trễ (s) | E2E vs AR *(Decode)* | Speedup vs `Base_16` | Rounds (`ver ms/r`) | `ver` / `dft` (s) | `vlen` | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base_16` | `2.424 [2.320, 2.534]` | `+0.064 [+0.012, +0.117]` *(64%)* | `+0.000` | `3.358` | `1.318×` *(`1.59×`)* | `1.000×` | `52.6` *(`29.6`)* | `1.554 / 0.216` | `15.2` | `12.0%` |
| `TF1_trunc6` | `2.413 [2.311, 2.513]` | `+0.053 [-0.028, +0.128]` *(60%)* | `-0.011 [-0.084, +0.058]` | `3.310` | `1.338×` *(`1.63×`)* | `1.016× [0.997, 1.033]` | `52.8` *(`28.7`)* | `1.514 / 0.216` | `5.9` | `0.0%` |
| `TF1_conf` | `2.425 [2.329, 2.526]` | `+0.065 [-0.005, +0.133]` *(60%)* | `+0.001 [-0.057, +0.060]` | `3.308` | `1.338×` *(`1.63×`)* | `1.016× [1.001, 1.031]` | `52.7` *(`28.6`)* | `1.507 / 0.218` | `4.8` | `8.0%` |
| `TF2_refine` | `2.233 [2.163, 2.303]` | `-0.127 [-0.203, -0.053]` *(20%)* | `-0.191 [-0.252, -0.128]` | `3.613` | `1.223×` *(`1.39×`)* | `0.929× [0.918, 0.941]` | `56.7` *(`29.6`)* | `1.676 / 0.361` | `15.2` | `24.0%` |
| `TF3_ddtree_n8` | `2.943 [2.853, 3.029]` | **`+0.583 [+0.504, +0.659]` *(100%)*** | **`+0.519 [+0.441, +0.596]`** | `3.079` | `1.435×` *(`1.88×`)* | `1.091× [1.072, 1.110]` | `42.9` *(`29.0`)* | `1.244 / 0.194` | `9.0` | `20.0%` |
| **`TF3_ddtree_n12`** | **`3.080 [2.976, 3.183]`** | **`+0.720 [+0.630, +0.809]` *(100%)*** | **`+0.656 [+0.576, +0.735]`** | **`3.029`** | **`1.459×` *(`1.94×`)*** | **`1.109× [1.090, 1.128]`** | **`41.3` *(`29.3`)*** | **`1.209 / 0.186`** | `13.0` | `4.0%` |
| `TF4_query_guided` | `2.382 [2.275, 2.492]` | `+0.022 [-0.046, +0.090]` *(44%)* | `-0.042 [-0.100, +0.013]` | `3.389` | `1.306×` *(`1.56×`)* | `0.992× [0.976, 1.005]` | `53.7` *(`29.6`)* | `1.587 / 0.220` | `15.3` | `8.0%` |

### 3.2. Ngưỡng 25K visual tokens (`cuda:0` — RTX 3090, `AR = 9.951 s [9.858, 10.044]`)

| Nhánh | $\tau_{\mathrm{eff}}$ [95% CI] | $\Delta\tau$ vs `F0_Normal` *(Win)* | $\Delta\tau$ vs `Base_16` [95% CI] | Độ trễ (s) | E2E vs AR *(Decode)* | Speedup vs `Base_16` | Rounds (`ver ms/r`) | `ver` / `dft` (s) | `vlen` | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base_16` | `2.317 [2.236, 2.390]` | `+0.116 [+0.053, +0.182]` *(76%)* | `+0.000` | `9.602` | `1.037×` *(`1.19×`)* | `1.000×` | `54.7` *(`30.5`)* | `1.671 / 0.144` | `15.2` | `16.0%` |
| `TF1_trunc6` | `2.289 [2.204, 2.368]` | `+0.088 [+0.017, +0.163]` *(76%)* | `-0.028 [-0.075, +0.024]` | `9.541` | `1.043×` *(`1.23×`)* | `1.006× [1.001, 1.012]` | `55.1` *(`29.0`)* | `1.598 / 0.145` | `5.9` | `28.0%` |
| `TF1_conf` | `2.250 [2.181, 2.315]` | `+0.049 [-0.003, +0.097]` *(68%)* | `-0.067 [-0.117, -0.021]` | `9.565` | `1.041×` *(`1.22×`)* | `1.004× [0.998, 1.010]` | `56.1` *(`28.9`)* | `1.624 / 0.149` | `4.6` | `32.0%` |
| `TF2_refine` | `2.187 [2.123, 2.248]` | `-0.014 [-0.077, +0.051]` *(36%)* | `-0.130 [-0.179, -0.082]` | `9.767` | `1.019×` *(`1.09×`)* | `0.983× [0.978, 0.990]` | `57.4` *(`30.5`)* | `1.750 / 0.231` | `15.3` | `24.0%` |
| `TF3_ddtree_n8` | `2.724 [2.636, 2.806]` | **`+0.523 [+0.455, +0.601]` *(100%)*** | **`+0.407 [+0.365, +0.450]`** | `9.344` | `1.065×` *(`1.39×`)* | `1.028× [1.024, 1.032]` | `46.4` *(`29.2`)* | `1.354 / 0.136` | `9.0` | `20.0%` |
| **`TF3_ddtree_n12`** | **`2.916 [2.820, 3.014]`** | **`+0.715 [+0.643, +0.786]` *(100%)*** | **`+0.599 [+0.538, +0.659]`** | **`9.246`** | **`1.077×` *(`1.48×`)*** | **`1.038× [1.034, 1.043]`** | **`43.4` *(`29.4`)*** | **`1.278 / 0.128`** | `13.0` | `16.0%` |
| `TF4_query_guided` | `2.298 [2.211, 2.380]` | `+0.097 [+0.023, +0.172]` *(68%)* | `-0.019 [-0.059, +0.027]` | `9.626` | `1.034×` *(`1.17×`)* | `0.998× [0.994, 1.002]` | `55.3` *(`30.5`)* | `1.687 / 0.145` | `15.2` | `28.0%` |

---

## 4. Kết quả định lượng đầy đủ Nhóm B (Light-Training trên 250 video, Held-out VDC50 `N=25` trên `vdflash_fa`)

![Group B Light-Training](figures/fig6_groupB_light_training.png)

*(Thiết lập huấn luyện giữ nguyên: 250 video tách biệt từ VideoChair + MVBench, `target_ce` với `loss_decay_gamma=3.0`, 4 epochs; `LT2` giảm `loss 2.5443 → 2.2993`, `LT1` giảm `loss 3.0067 → 2.6940`. Mục này đánh giá các checkpoint đó bằng backend `vdflash_fa`.)*

### 4.1. Held-out VDC50 @ 3K (`cuda:1` — RTX A4000, `AR = 4.648 s [4.593, 4.696]`)

| Nhánh | $\tau_{\mathrm{eff}}$ [95% CI] | $\Delta\tau$ vs `F0_Normal` *(Win)* | $\Delta\tau$ vs `Base_16` [95% CI] | Độ trễ (s) | E2E vs AR *(Decode)* | Speedup vs `Base_16` | Rounds (`ver ms/r`) | `ver` / `dft` (s) | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base_16` (`visual10-1593`) | `2.424 [2.320, 2.534]` | `+0.064 [+0.012, +0.117]` *(64%)* | `+0.000` | `3.556` | `1.311×` *(`1.60×`)* | `1.000×` | `52.6` *(`30.4`)* | `1.595 / 0.218` | `12.0%` |
| `LT2_16` (`target_ce`, $\gamma=3$) | `2.424 [2.324, 2.524]` | `+0.063 [-0.000, +0.132]` *(64%)* | `-0.000 [-0.069, +0.066]` | `3.543` | `1.315×` *(`1.60×`)* | `1.004× [0.988, 1.020]` | `52.5` *(`30.4`)* | `1.595 / 0.217` | `8.0%` |
| `LT2_trunc6` | `2.425 [2.310, 2.543]` | `+0.065 [-0.005, +0.138]` *(56%)* | `+0.001 [-0.067, +0.077]` | `3.507` | `1.330×` *(`1.64×`)* | `1.015× [0.998, 1.032]` | `52.9` *(`29.4`)* | `1.554 / 0.218` | `12.0%` |
| **`LT2_ddtree_n8`** | **`2.906 [2.823, 2.998]`** | **`+0.545 [+0.471, +0.612]` *(100%)*** | **`+0.482 [+0.409, +0.556]`** | **`3.266`** | **`1.425×` *(`1.88×`)*** | **`1.089× [1.070, 1.109]`** | **`43.6` *(`29.7`)*** | **`1.292 / 0.198`** | `16.0%` |
| `LT1_refine_16` (`ref=34.3`) | `2.327 [2.238, 2.421]` | `-0.034 [-0.119, +0.050]` *(40%)* | `-0.098 [-0.174, -0.017]` | `3.753` | `1.241×` *(`1.44×`)* | `0.948× [0.930, 0.967]` | `54.8` *(`30.4`)* | `1.664 / 0.368` | `20.0%` |
| `LT1_refine_trunc6` (`ref=34.7`) | `2.288 [2.205, 2.374]` | `-0.073 [-0.154, +0.004]` *(24%)* | `-0.136 [-0.201, -0.073]` | `3.742` | `1.245×` *(`1.45×`)* | `0.951× [0.936, 0.966]` | `55.7` *(`29.4`)* | `1.638 / 0.372` | `12.0%` |

### 4.2. Held-out VDC50 @ 25K (`cuda:0` — RTX 3090, `AR = 9.904 s [9.823, 9.988]`)

| Nhánh | $\tau_{\mathrm{eff}}$ [95% CI] | $\Delta\tau$ vs `F0_Normal` *(Win)* | $\Delta\tau$ vs `Base_16` [95% CI] | Độ trễ (s) | E2E vs AR *(Decode)* | Speedup vs `Base_16` | Rounds (`ver ms/r`) | `ver` / `dft` (s) | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base_16` (`visual10-1593`) | `2.317 [2.236, 2.390]` | `+0.116 [+0.053, +0.182]` *(76%)* | `+0.000` | `9.549` | `1.038×` *(`1.20×`)* | `1.000×` | `54.7` *(`30.1`)* | `1.647 / 0.143` | `16.0%` |
| `LT2_16` (`target_ce`, $\gamma=3$) | `2.301 [2.224, 2.380]` | `+0.100 [+0.049, +0.153]` *(72%)* | `-0.016 [-0.082, +0.042]` | `9.550` | `1.037×` *(`1.19×`)* | `1.000× [0.993, 1.006]` | `55.0` *(`30.1`)* | `1.654 / 0.144` | `16.0%` |
| `LT2_trunc6` | `2.295 [2.215, 2.374]` | `+0.094 [+0.034, +0.158]` *(72%)* | `-0.022 [-0.091, +0.041]` | `9.483` | `1.045×` *(`1.24×`)* | `1.007× [1.000, 1.013]` | `55.2` *(`28.6`)* | `1.577 / 0.144` | `24.0%` |
| **`LT2_ddtree_n8`** | **`2.816 [2.713, 2.916]`** | **`+0.615 [+0.525, +0.701]` *(96%)*** | **`+0.499 [+0.439, +0.561]`** | **`9.233`** | **`1.073×` *(`1.45×`)*** | **`1.034× [1.030, 1.039]`** | **`44.9` *(`28.8`)*** | **`1.294 / 0.131`** | `8.0%` |
| `LT1_refine_16` (`ref=35.0`) | `2.226 [2.145, 2.305]` | `+0.025 [-0.042, +0.087]` *(60%)* | `-0.091 [-0.151, -0.031]` | `9.718` | `1.020×` *(`1.09×`)* | `0.983× [0.977, 0.988]` | `57.3` *(`30.1`)* | `1.724 / 0.239` | `16.0%` |
| `LT1_refine_trunc6` (`ref=34.6`) | `2.217 [2.134, 2.299]` | `+0.016 [-0.053, +0.082]` *(56%)* | `-0.100 [-0.159, -0.050]` | `9.634` | `1.028×` *(`1.14×`)* | `0.991× [0.986, 0.996]` | `57.4` *(`28.6`)* | `1.640 / 0.239` | `24.0%` |

---

## 5. Phân rã nút thắt 25K sau khi dùng FlashAttention & Khuyến nghị tiếp theo

![25K Latency Breakdown on FlashAttention](figures/fig7_ideas_25k_latency_breakdown.png)

1. **Điều gì đã thay đổi hoàn toàn khi chuyển sang `vdflash_fa`?**
   - Ở `25K`, chi phí `Verify` không còn là nút thắt chết (`4.08–5.74 s → 1.28–1.77 s`, giảm **3.1–3.5×**), và chi phí từng vòng `ver/rnd` giảm từ **`~96–100 ms` xuống `28.6–30.6 ms`** (chỉ còn `~1.55–1.68×` 1 bước AR `18.2 ms`).
   - Do $\tau_{\mathrm{eff}} = 2.916 > 1.6$, phần Decode của **`TF3_ddtree_n12` đạt speedup `1.44×–1.48×` so với phần Decode của AR**, kéo **cả E2E (tính cả Prefill 7.8 s) vượt AR lên `1.070×–1.077×`**.
2. **Tại sao E2E ở `25K` tăng từ `1.00×` lên `1.077×` thay vì `1.5×` như ở `3K`?**
   - Theo định luật Amdahl: ở `25K` (`126.4` tokens sinh ra), riêng `Prefill` (ViT ~3.7 s + LLM prefill ~3.7–4.1 s) đã chiếm **`7.77 s` trên tổng `9.95 s` AR (`~78%`)**, còn toàn bộ 126 bước decode của AR chỉ chiếm `~2.18 s`. Do đó ngay cả khi tăng tốc phần decode lên `1.48×` (`2.18 s → 1.48 s`), trần lý thuyết E2E cho 128 output tokens trên context 25K vào khoảng `~1.08–1.18×` (câu trả lời càng dài hơn 128 tokens thì E2E speedup càng tiệm cận mức `1.48×` của Decode!).
3. **Khuyến nghị triển khai:**
   - Dùng **`Visual-10% + DDTree-N12` + `vdflash_fa`** làm cấu hình mặc định: vượt cả `F0_Normal` lẫn `Target AR` ở **cả 3K (`1.538×`) và 25K (`1.077×` / `1.48×` decode)**, giữ Draft KV nhỏ hơn `~9.4×`, không cần train lại.

---

## 6. Tài liệu & Mã nguồn liên quan

- Tài liệu thiết kế, kiến trúc `vdflash_fa` & lệnh tái lập: [`thiet_ke_trien_khai_va_tai_lap.md`](thiet_ke_trien_khai_va_tai_lap.md)
- Backend FlashAttention + Split-KV GQA LSE: [`fa_backend.py`](../../src/train_VLM/fa_backend.py) · Tests: [`test_fa_backend.py`](../../tests/test_fa_backend.py)
- Runner Nhóm A & `F0_Normal` (hỗ trợ `--attn-implementation`): [`run_visual10_training_free_ideas.py`](../../src/analyze/Validate_Sparrow_hypothesises/run_visual10_training_free_ideas.py)
- Runner Nhóm B (Light-Training): [`run_visual10_light_training.py`](../../src/analyze/Validate_Sparrow_hypothesises/run_visual10_light_training.py)
- Script tổng hợp bootstrap 95% CI & vẽ hình (`fig5`–`fig9`): [`analyze_visual10_ideas_report.py`](../../src/analyze/Validate_Sparrow_hypothesises/analyze_visual10_ideas_report.py)
- Báo cáo baseline gốc (`sdpa`, 900 mẫu & 100 replay): [`bao_cao_danh_gia_visual10_selfdistillation.md`](../DFlash_Visual10_SelfDistillation_20261103/bao_cao_danh_gia_visual10_selfdistillation.md)
- Bộ dữ liệu số đo FA & SDPA: [`results/visual10_ideas_fa_20261122/summary_report.json`](../../results/visual10_ideas_fa_20261122/summary_report.json) · [`results/visual10_ideas_20261122/summary_report.json`](../../results/visual10_ideas_20261122/summary_report.json)
