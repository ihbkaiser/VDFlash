# Báo Cáo Trực Quan So Sánh Toàn Diện Các Baseline Speculative Decoding Đa Phương Thức (Track 1: Qwen2.5-VL-3B & Track 2: Qwen2.5-VL-7B)

> **Thiết lập công bằng cho paper:** Toàn bộ baseline được chạy trên cùng tập mẫu hiệu chuẩn VDC50 (`N=25` mỗi mốc budget, `max_new_tokens=128`, ghép cặp với AR target trên chính runner của mỗi phương pháp). Do một số repo chỉ công bố checkpoint official cho **3B** (`ViSpec-3B`) hoặc **7B** (`MSD-7B`, `Sparrow-7B`, `ViSpec-7B`), **Track 1 (3B)** và **Track 2 (7B)** được tách riêng hoàn toàn. Báo cáo ưu tiên trình bày bằng **5 bộ biểu đồ đa metric** (với bootstrap 95% CI, `n_boot=1000`); toàn bộ số liệu chi tiết từng biến thể lưu tại [unified_summary.json](file:///home/hust/Phuc/VDFlash/markdown/Paper_Baselines_Comparison_20261123/unified_summary.json).

---

## 1. Thiết Lập Phần Cứng, Metric & Nguồn Checkpoint

- **Phần cứng:** `GPU 0` NVIDIA GeForce RTX 3090 (24 GB) & `GPU 1` NVIDIA RTX A4000 (16 GB).
- **Metric thống kê (`n_boot=1000, seed=42` trong [summarize_paper_baselines.py](file:///home/hust/Phuc/VDFlash/src/analyze/Validate_Sparrow_hypothesises/summarize_paper_baselines.py)):**
  - $\tau_{\text{effective}}$: Số token được chấp nhận hiệu dụng trung bình mỗi bước verify (gồm 1 bonus token).
  - $\text{E2E Speedup} = T_{\text{AR}} / T_{\text{SD}}$ và **Decode Speedup** $= (T_{\text{AR}} - T_{\text{prefill}}) / T_{\text{decode}}$ (chuẩn hóa thống nhất trên mọi runner để tách tốc độ decode khỏi khác biệt prefill theo GPU/backend).
  - Các metric bổ sung được vẽ trực quan gồm: **Prefill vs Decode Latency (s)**, **Draft KV Length (`draft_kv_len`)**, và **Exact Greedy Parity Rate**.
- **Nguồn checkpoint & ghi chú minh bạch:**
  - **Track 1 (`Qwen2.5-VL-3B-Instruct`, [run_gpu0_3b.sh](file:///home/hust/Phuc/VDFlash/results/paper_baselines_3b_20261123/run_gpu0_3b.sh), [run_gpu1_3b.sh](file:///home/hust/Phuc/VDFlash/results/paper_baselines_3b_20261123/run_gpu1_3b.sh)):** `F0` Full (`qwen25vl-3b-dflash-llava68k-h32-depth3-latest`), `Visual-10%` (`visual10-1593-b200-batch4-accumfix-latest`), [lt2_ckpt](file:///home/hust/Phuc/VDFlash/results/visual10_ideas_20261122/lt2_ckpt/training_state.pt), [lt1_ckpt](file:///home/hust/Phuc/VDFlash/results/visual10_ideas_20261122/lt1_ckpt/training_state.pt), tree decoder [externals/GLANCE/glance/tree.py](file:///home/hust/Phuc/VDFlash/externals/GLANCE/glance/tree.py) tích hợp qua [paper_baselines_lib.py](file:///home/hust/Phuc/VDFlash/src/analyze/Validate_Sparrow_hypothesises/paper_baselines_lib.py) (`vdflash_fa`), và official `ViSpec-3B` (`JLKang/ViSpec-Qwen2.5-VL-3B-Instruct`).
  - **Track 2 (`Qwen2.5-VL-7B-Instruct`, [target_local_7b.json](file:///home/hust/Phuc/VDFlash/results/paper_baselines_7b_20261123/target_local_7b.json), [run_all_7b.sh](file:///home/hust/Phuc/VDFlash/results/paper_baselines_7b_20261123/run_all_7b.sh)):** official `MSD-7B` (`lucylyn/MSD-Qwen2.5VL-7B-Instruct` kèm `MSD_cut_0_7B`, `MSD_cut_10_7B`, `SpecVLM_prune_MSD_7B`), official `Sparrow-7B` (`fourss/Sparrow`), và official `ViSpec-7B` (`JLKang/ViSpec-Qwen2.5-VL-7B-Instruct`).
  - *Lưu ý minh bạch:* Checkpoint `MSD-3B` local ngày 08/10 trong workspace có lỗi căn chỉnh nhãn 0-shift nên loại khỏi Track 1; với SpecVLM (không có checkpoint Qwen2.5-VL-7B độc lập), đánh giá Stage-I + Stage-II pruning (10%) gắn trực tiếp trên draft `MSD-7B`.

---

## 2. Track 1 — `Qwen2.5-VL-3B-Instruct` (`400 → 3K → 13K → 25K`, `N=25`)

### Hình 1: Scaling theo Visual Budget (`τ_eff`, Decode Speedup, E2E Speedup kèm 95% CI)
![Qwen2.5-VL-3B Scaling Across 4 Budgets](figures/track1_3b_scaling_4budgets.png)

### Hình 2: Heatmap Toàn Bộ 13 Biến Thể 3B (`τ_eff`, Decode Speedup & E2E Speedup)
![Qwen2.5-VL-3B Complete 13-Method Heatmap](figures/track1_3b_all_variants_heatmap.png)

### Hình 3: Phân Rã Độ Trễ (Prefill vs Decode), Pareto Nén Draft KV & Exact Greedy Parity
![Qwen2.5-VL-3B Latency Draft-KV Pareto and Parity](figures/track1_3b_latency_kv_parity.png)

*(Lưu ý GPU tại mốc `3K`: `f0_compare_3k` và `groupB_3k` chạy trên RTX 3090 `cuda:0` với prefill ~1.16–1.72s, còn `glance_3k` và `vispec_3k` chạy trên RTX A4000 `cuda:1` với prefill ~1.80–1.86s; vì vậy **Decode Speedup** ở Hình 1–2 phản ánh công bằng nhất phần draft+verify. Mốc `400` toàn bộ chạy `cuda:1`; `13K` & `25K` toàn bộ chạy `cuda:0`.)*

### Điểm nhấn cốt lõi trên Track 1 (3B)

| Đại diện tiêu biểu (3B) | $\tau_{\text{eff}}$ (`400 → 25K`) | Decode Speedup (`400 → 25K`) | E2E ở `25K` [95% CI] | Draft KV ở `25K` |
|---|---|---|---|---|
| **`GLANCE_N63_V10` (Ours V10% + GLANCE $N=63$)** | `3.712 → 3.655 → 3.564 → 3.513` | **`2.185x → 2.077x → 1.616x → 1.595x`** | **`1.087x`** [1.080, 1.095] | **`2,513`** (`-90%`) |
| `GLANCE_N63_Full` (Full + GLANCE $N=63$) | `3.785 → 3.636 → 3.414 → 3.328` | `2.273x → 2.060x → 1.514x → 1.443x` | `1.071x` [1.064, 1.078] | `24,737` |
| `TF3_ddtree_n12` (Ours V10% + DDTree $N=12$) | `3.097 → 3.080 → 2.918 → 2.916` | `2.054x → 2.001x → 1.545x → 1.450x` | `1.070x` [1.063, 1.077] | `2,513` (`-90%`) |
| `F0_Normal` (DFlash Full Linear-16) | `2.423 → 2.360 → 2.184 → 2.201` | `1.709x → 1.608x → 1.158x → 1.074x` | `1.014x` [1.006, 1.022] | `24,737` |
| `ViSpec_3B` (Official HF) | `3.121 → 2.956 → 2.175 → 2.038` | `1.782x → 1.625x → 0.895x → 0.793x` | **`0.931x`** [0.924, 0.938] | — |

- Hình 1–3 cho thấy hiệu ứng **cộng hưởng** rõ rệt: từ `3K` tới `25K`, **`GLANCE_N63_V10`** vừa giảm **~10× kích thước KV draft** (`2,513` vs `24,737` ở `25K`, Hình 3 giữa), vừa đạt **$\tau_{\text{eff}}$ và Decode Speedup cao hơn** chính `GLANCE_N63_Full` (`1.595x` vs `1.443x` ở `25K`).
- Trong nhóm cây gọn `N=12`, `TF3_ddtree_n12` giữ Decode Speedup `1.545x` (`13K`) và `1.450x` (`25K`), vượt `GLANCE_N12_Full` ở mọi mốc từ `3K` trở lên. Ngược lại, `ViSpec_3B` bị bùng nổ cả prefill lẫn decode ở `13K–25K` (Hình 3 trái), rơi xuống dưới `1.0x` AR.

---

## 3. Track 2 — `Qwen2.5-VL-7B-Instruct` (`400 → 3K → 13K`, `N=25`)

### Hình 4: So Sánh Các Baseline Official 7B (`τ_eff`, Decode Speedup, E2E Speedup kèm 95% CI)
![Qwen2.5-VL-7B Official Baselines Scaling](figures/track2_7b_official_baselines.png)

### Hình 5: Phân Rã Độ Trễ, Ablation "Visual Overcrowding" trên `MSD-7B` & Greedy Parity
![Qwen2.5-VL-7B Latency Ablation and Parity](figures/track2_7b_latency_kv_parity.png)

*(Ghi chú phần cứng: `MSD_*` và `SpecVLM_prune_MSD_7B` chạy vừa trên 1 GPU RTX 3090 ở cả `400 / 3K / 13K`. `Sparrow_7B` và `ViSpec_7B` chạy trên RTX 3090 tại `400 / 3K`, và chạy chế độ `auto` 2-GPU `RTX 3090 + RTX A4000` tại `13K`; Speedup tính trên cặp AR của chính mỗi runner.)*

### Điểm nhấn cốt lõi trên Track 2 (7B)

| Baseline Official (7B) | $\tau_{\text{eff}}$ (`400 → 3K → 13K`) | Decode Speedup (`400 → 3K → 13K`) | E2E ở `13K` [95% CI] | Thiết bị (`13K`) |
|---|---|---|---|---|
| **`Sparrow_7B`** (Official) | `4.113 → 3.877 → 3.819` | **`2.384x → 2.199x → 2.223x`** | **`1.351x`** [1.338, 1.365] | `auto` (2-GPU) |
| **`MSD_cut_0_7B`** (`MSD_7B` cắt 0% visual) | `4.216 → 4.045 → 3.718` | `1.759x → 1.688x → 1.491x` | `1.138x` [1.129, 1.148] | `cuda:0` (3090) |
| `MSD_cut_10_7B` (`MSD_7B` cắt 10% `T+S`) | `4.273 → 3.888 → 3.263` | `1.778x → 1.613x → 1.301x` | `1.093x` [1.082, 1.103] | `cuda:0` (3090) |
| `SpecVLM_prune_MSD_7B` (Stage-I+II 10%) | `4.242 → 3.940 → 3.288` | `1.748x → 1.606x → 1.293x` | `1.089x` [1.076, 1.101] | `cuda:0` (3090) |
| `MSD_7B` (Official, giữ 100% visual) | `4.237 → 3.472 → 2.687` | `1.757x → 1.397x → 0.946x` | **`0.979x`** [0.970, 0.987] | `cuda:0` (3090) |
| `ViSpec_7B` (Official) | `3.224 → 2.807 → 2.417` | `1.862x → 1.596x → 1.399x` | `1.154x` [1.142, 1.167] | `auto` (2-GPU) |

- **Bằng chứng trực quan từ Hình 4 & Hình 5 (giữa):** `MSD_7B` (100% visual) đạt đỉnh `tau=4.237` ở `400`, nhưng khi tăng budget lên `13K` đã rơi thẳng xuống `tau=2.687` và **chậm hơn AR (`E2E=0.979x`, `Decode=0.946x`)**. Chỉ cần cắt/tỉa visual ở draft (`MSD_cut_10_7B`, `SpecVLM_prune_MSD_7B`, `MSD_cut_0_7B`) mà không train lại, `Decode Speedup` ở `13K` phục hồi lên `1.293x–1.491x`.
- **`Sparrow_7B`** đứng đầu về độ ổn định ở cả 3 mốc (`Decode Speedup ~2.20x–2.38x`) vì loại bỏ gánh nặng KV visual dài ở draft và kết hợp tree verification — khớp hoàn toàn với kết luận trên Track 1 (`V10% + GLANCE/DDTree`).

---

## 4. Trạng Thái Lưu Trữ Trọng Số & Dọn Dung Lượng

Ổ đĩa `/` hiện còn ~`35 GB` trống (đã dọn các thư mục nháp `smoke_*`; giữ nguyên kết quả gốc và bộ trọng số trong `artifacts/`). Nếu cần giải phóng dung lượng cho thực nghiệm mới, có thể xóa các thư mục 7B/ViSpec đã lưu sẵn nguồn HF khôi phục:

- `artifacts/Qwen2.5-VL-7B-Instruct` (`16G`, HF: `Qwen/Qwen2.5-VL-7B-Instruct`)
- `artifacts/ViSpec-Qwen2.5-VL-7B-Instruct` (`3.4G`, HF: `JLKang/ViSpec-Qwen2.5-VL-7B-Instruct`)
- `artifacts/Sparrow-Qwen2.5-VL-7B` (`1.6G`, HF: `fourss/Sparrow`)
- `artifacts/MSD-Qwen2.5VL-7B-Instruct` (`1.5G`, HF: `lucylyn/MSD-Qwen2.5VL-7B-Instruct`)
- `artifacts/ViSpec-Qwen2.5-VL-3B-Instruct` (`1.6G`, HF: `JLKang/ViSpec-Qwen2.5-VL-3B-Instruct`)
- `artifacts/ihbkaiser_qwen25vl-3b-msd-checkpoints` (`3.5G`, HF: `ihbkaiser/qwen25vl-3b-msd-checkpoints` — đang chứa `Visual-10%` chính)
