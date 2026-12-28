# Thiết kế Thực nghiệm: Kiểm chứng Tính Đặc thù Modality của Ngưỡng Sụp đổ Hiệu dụng ($K_{\text{eff\_thresh}}$) — Text dài vs Visual dài (Option 1)

**Ngày thiết kế:** 24/12/2026  
**Thư mục kết quả:** `results/text_collapse_threshold_20261224/`  
**Thư mục dữ liệu:** `dataset/text_collapse_20261224/`  
**Phiên tmux chạy nền:** `text_collapse_20261224`

---

## 1. Câu hỏi Nghiên cứu & Giả thuyết Cạnh tranh (`K1–K4`)

### Câu hỏi trung tâm
Ngưỡng sụp đổ hiệu dụng ($K_{\text{eff\_thresh}}$) của mô hình nháp (`DFlash`, `MSD`) đã phát hiện trên visual tokens (`N_vis ≈ 150–600` trên `MSD`, tụt mạnh tới `25K` trên cả `DFlash` lẫn `MSD` — xem `markdown/Phantich_20_12_26/Bao_cao_Hoan_thien_Insights_E1_E2_E3_E6.md` và `markdown/23_12_26/Softmax_Dilution_va_Logit_Debiasing_6_Models.md`) có **thật sự chỉ đặc thù cho visual tokens**, hay cũng xuất hiện khi thay bằng **text dài** (cả **Text Prefill dài** lẫn **Text Sinh ra dài**, ở cả chế độ **thuần text `K_vis = 0`** lẫn **multimodal `K_vis ≈ 400` cố định**)?

### Bốn kết cục loại trừ nhau (khóa trước khi chạy)

| Mã | Dấu hiệu định lượng khóa trước | Kết luận khoa học |
|---|---|---|
| **K1 · Đặc thù Visual** | Ở cả `1-Pure/MM` & `2B-Pure/MM`, mọi `L ≤ 25K` có `Δ_dil(L) < 0.05` (hoặc 95% CI cắt `0`), `ρ(25K) > 0.85`, `K_eff_old` nhỏ/ổn định hơn rõ so với `K_eff_vis` | Ngưỡng sụp đổ $K_{\text{eff\_thresh}}$ là **đặc thù visual tokens** (do phân bố attention thị giác trải phẳng, không phải lỗi chiều dài chung của drafter). |
| **K2 · Softmax Dilution chung** | `Δ_dil(L) ≥ +0.10` (95% CI > 0), `Δ_rope ≈ 0`, `D_h_old` tăng theo $\log K_{\text{old}}$, và `V_old=0 / Δb` hồi phục `> 80%` | Cơ chế là **Softmax Dilution đa-modality**; đối chiếu trực tiếp $K_{\text{eff\_thresh}}^{\text{text}}$ vs $K_{\text{eff\_thresh}}^{\text{vis}}$ và khuếch đại chiều sâu `1L → 3L → 5L`. |
| **K3 · 1D RoPE Extrapolation** | `Full(L)` tụt ở `L` lớn, `Δ_dil ≈ 0`, chỉ `Δ_rope(L) ≥ +0.10` (95% CI > 0; `CutOld-ResetPos` hồi phục) | Text sụp do **ngoại suy 1D RoPE** vượt độ dài train — **khác bản chất** với sụp đổ visual (M-RoPE ngắn vẫn sụp do Softmax Dilution). |
| **K4 · Phân hóa Kiến trúc / Chế độ** | Ví dụ `DFlash` bền trên text nhưng `MSD 3L/5L` sụp, hoặc `2B` sụp khác `1`, hoặc `1-MM` khác `1-Pure` | Cô lập vai trò của `q_norm/k_norm` (`DFlash`), lan truyền KV cache (`MSD` đa tầng), và tương tác chéo `V_400 × L_text`. |

---

## 2. Sáu Mô hình Đối chứng & Checkpoint

| ID | Nhãn | Kiến trúc Draft | Target VLM | Đường dẫn checkpoint local | Tham chiếu Visual đã biết |
|---|---|---|---|---|---|
| `M1` | `DFlash-Bal` | 3L Block-Diffusion (`block=16`) | `Qwen/Qwen2.5-VL-3B-Instruct` | `dataset/qwen25vl-3b-depth1-depth3/qwen25vl-3b-dflash-llava68k-h32-depth3-latest/training_state.pt` (`configs/dflash_configs/balanced.json`) | `Full 25K: 1.310` vs `Bias 0.5: 1.404` (`p_V = 42.1%`) |
| `M2` | `DFlash-Smatched` | 3L Block-Diffusion (`block=16`) | `Qwen/Qwen2.5-VL-3B-Instruct` | `artifacts/outputs-sparrow-dflash-3b/outputs/phase2/qwen25vl-3b-dflash-llava68k-sparrow-smatched-depth3/qwen25vl-3b-dflash-llava68k-sparrow-smatched-depth3-step6372/training_state.pt` (`configs/dflash_configs/balanced.json`) | `3K→25K: 1.417→0.945` (`VMME`), `p_V = 53.6–63.7%` |
| `M3` | `MSD-d1` | 1L AR (KV cache) | `Qwen/Qwen2.5-VL-3B-Instruct` | `checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d1` | `25K/400 = 0.474×`, `p_V = 61.0%` |
| `M4` | `MSD-d3` | 3L AR (KV cache) | `Qwen/Qwen2.5-VL-3B-Instruct` | `checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d3` | `25K/400 = 0.422×`, `p_V = 84.7%` |
| `M5` | `MSD-d5` | 5L AR (KV cache) | `Qwen/Qwen2.5-VL-3B-Instruct` | `checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d5` | `25K/400 = 0.343×`, `p_V = 83.5%`, `MM−FM = +0.445` |
| `M6` | `MSD-7B` | 1L AR (KV cache) | `Qwen/Qwen2.5-VL-7B-Instruct` | `artifacts/MSD-Qwen2.5VL-7B-Instruct` | `12K–13K: FM−FF = +0.40..0.54`, `p_V = 80.4%` |

---

## 3. Ma trận 4 Track (Option 1) & Giao thức Ghép cặp

**Nguyên tắc khóa chung:**
- Target luôn chạy **full ngữ cảnh** để tạo 1 quỹ đạo greedy chuẩn `target_greedy_ids` (lưu kèm `target_sha256`).
- Feature của Draft thu thập từ **1 lượt forward teacher-forced duy nhất (`use_cache=False`)** theo `WORKFLOW_NOTES.md` §10.
- `sys_prefix` (system + user header, chứa `≥ 4` attention sink tokens) và `V_400` (nếu là MM) **luôn được bảo toàn**; không bao giờ cắt BOS/system.
- Cửa sổ cục bộ gần nhất cố định `W_LOCAL = 400`, khớp mốc `K_0 = 400`.

| Track | Loại ngữ cảnh | `K_vis` | Lưới độ dài text `L` (tokens) | Cỡ mẫu Rung 1 / Rung 2 | Độ dài đánh giá |
|---|---|---:|---|---:|---|
| **`1_pure`** | Long Text Prefill | `0` | `{200, 400, 800, 1500, 3000, 6000, 13000, 25000}` | `10` / `25` (`DFlash`), `15` (`MSD`) | `256` tokens sinh |
| **`1_mm`** | Short Visual + Long Text Prefill | `≈ 400` | `{400, 1500, 3000, 13000, 25000}` | `10` / `25` (`DFlash`), `15` (`MSD`) | `256` tokens sinh |
| **`2a_pure` & `2a_mm`** | Free-running long generation | `0` & `≈ 400` | Bin vị trí: `[0–200), [200–400), [400–800), [800–1.5K), [1.5K–3K), [3K–4K]` | `10` / `20` mẫu mỗi chế độ | Tới `4,096` tok (natural EOS) |
| **`2b_pure`** | Assistant-stream replay | `0` | `{200, 400, 800, 1500, 3000, 6000, 13000, 25000}` | `10` / `25` (`DFlash`), `15` (`MSD`) | `256` tokens tiếp nối |
| **`2b_mm`** | Short Visual + Assistant replay | `≈ 400` | `{400, 1500, 3000, 13000, 25000}` | `10` / `25` (`DFlash`), `15` (`MSD`) | `256` tokens tiếp nối |

### Ba Arm cốt lõi (+ 1 Arm chéo modality cho MM)
1. **`Full`**: Draft giữ toàn bộ `sys_prefix + [V_400] + M_old + T_local + gen` với `position_ids` gốc.
2. **`CutOld-KeepPos`** (khi `old_end > old_start`): Bỏ `M_old`, **giữ nguyên `position_ids` gốc** (bước nhảy `K_old`).
   - `Δ_dil(L) = τ(CutOld-KeepPos) − τ(Full)` → cô lập thuần túy **Softmax Dilution / số khóa `K_old`**.
3. **`CutOld-ResetPos`** (khi `old_end > old_start`): Bỏ `M_old`, **dịch trái `position_ids`** về liên tục không bước nhảy.
   - `Δ_rope(L) = τ(CutOld-ResetPos) − τ(CutOld-KeepPos)` → cô lập thuần túy **1D RoPE Extrapolation (Length-OOD)**.
4. **`CutVis-KeepText`** (riêng `1_mm` & `2b_mm`, tại `L = 400` và `L = max_L`): Bỏ `V_400`, giữ nguyên toàn bộ `M_old + T_local` → đo `25K` text có đè bẹp giá trị `400` visual tokens hay không.

### Nhánh Nhân quả Kích hoạt Có điều kiện (`C-Probe`)
Kích hoạt khi `(model, track)` có `Δ_dil(L) ≥ +0.05` (95% CI > 0) hoặc `ρ(L) ≤ 0.90` tại `13K` / `25K` — **luôn bao gồm đối chứng bắt buộc** `DFlash-Smatched` và `MSD-d5` trên `1_pure` tại `25K`:
- **`V_old = 0`**: Giữ `K_old`, đặt vector giá trị `M_old` bằng `0`.
- **Text Logit Debiasing**: $\Delta b = -\alpha \log(K_{\text{old}} / 400)$ với $\alpha \in \{0.5, 1.0, 1.5, 2.0\}$ (`query_only` cho mọi model; thêm `cache_and_query` cho `MSD-d3`, `MSD-d5`).
- **`MSD 2×2` Cache × Query (`FF / FV0 / MF / FM / MM`)** trên `M_old`.
- **Absolute-$K$ vs `%r` Probe** (chỉ khi `Δ_dil(max_L) ≥ +0.10`): `{64, 256, 512, 2048}` vs `{5%, 10%, 25%, Full}` tại `{3K, 13K, 25K}`.

---

## 4. Nguồn Dữ liệu

1. **Văn bản dài tự nhiên (`≥ 26,500` Qwen2.5 tokens, `rep_8 < 0.05`):**
   - `ccdv/govreport-summarization` (`document/test-00000-of-00001.parquet`)
   - `deepmind/narrativeqa` (`data/test-00000-of-00008.parquet`)
   - Tổng cộng `N = 25` tài liệu cân bằng (ưu tiên 13 GovReport + 12 NarrativeQA; bù từ nguồn còn lại nếu thiếu docs đủ dài), lưu token ID đã cắt chính xác `26,500` tokens tại `dataset/text_collapse_20261224/doc_pool.json.gz`.
2. **Video ngắn `K_vis ≈ 400` cố định (`1_mm`, `2a_mm`, `2b_mm`):**
   - `25` video VDC từ `results/final_v22_r5/cohort_r5.json`, dùng đúng cấu hình calibrated `target_visual_tokens = 400` trong `results/adaptive_retention_collection_20261120/calibration/calibration.jsonl` (`actual ∈ [350, 450]`).
3. **Free-running prompts (`2a_pure`, `2a_mm`):**
   - `20` prompt cấu trúc 12 mục đa chủ đề (`2a_pure`) và `20` video `400`-tok kèm prompt phân tích 10 mục (`2a_mm`).

---

## 5. Thước đo & Telemetry

- **Primary:** `accepted_prefix` (`τ_proposal`), `τ_eff = τ_proposal + 1`, `ρ(L) = τ(L) / τ(400)`, `Δ_dil(L)`, `Δ_rope(L)`, và `K_eff_thresh` (mốc `L` nhỏ nhất nội suy log-tuyến tính sao cho `ρ(L) ≤ 0.85` hoặc `Δ_dil(L) ≥ +0.10` với CI dưới `> 0`).
- **Attention mechanics (theo từng layer):** `p_old`, `d_h_old`, `h_old_mean`, `k_eff_old_mean = exp(H_old)`, `p_sink_mean` (4 token đầu), `p_vis400_mean` (MM tracks), `max_abs_err` (đẳng thức BF16 $o_{V=0} = (1 - p_{\text{old}})\, o_{\text{CutOld}}$).
- **Guardrails:** `target_entropy_mean`, `target_top1_margin_mean`, `rep_4`, `rep_8` (tách `2A` thành `Clean: rep_8 ≤ 0.15` vs `All`), `target_sha256` pairing, `peak_vram_gib`.
- **Thống kê:** Bootstrap ghép cặp cấp mẫu (`2,000×` Rung 1, `10,000×` Final), hiệu chỉnh Holm-Bonferroni `α = 0.05` qua 6 model.

---

## 6. Kiến trúc Thực thi 2 GPU trong `tmux`

- **GPU 0 (`cuda:0`, RTX 3090 24 GB):** Ưu tiên nhận mọi job nặng (`MSD-7B`, mọi job `3B` ở `L = 25K`, và `13K` nếu vượt VRAM A4000), sau đó work-steal các job còn lại để không bao giờ nhàn rỗi.
- **GPU 1 (`cuda:1`, RTX A4000 16 GB):** Chạy song song mọi job `3B` đủ VRAM (tự động requeue sang `gpu0_only` nếu lỗi OOM).
- **Tối ưu forward chia sẻ Target:**
  - `dflash_3b`: 1 lần Target forward cấp hidden cho cả `DFlash-Bal` & `DFlash-Smatched`.
  - `msd_3b`: 1 lần Target forward cấp hidden cho cả `MSD-d1`, `MSD-d3`, `MSD-d5`.
- **4 Wave tự động trong `scripts/run_text_collapse_tmux.sh`:**
  1. **Wave 1 (Rung 1 Pilot, `N = 10`)** → `analyze.py --stage rung1 --bootstrap-reps 2000` (xuất `rung1_gate.json`, `cprobe_triggers.json`).
  2. **Wave 2 (Rung 2 Full, `N = 25` DFlash / `15` MSD / `20` 2A)** — resume trực tiếp từ Wave 1, không tính lại mẫu cũ.
  3. **Wave 3 (`C-Probe` có điều kiện)** — chạy dựa trên `cprobe_triggers.json` + đối chứng bắt buộc.
  4. **Wave 4 (Phân tích Cuối & Báo cáo)** — xuất `summary.json`, `summary.md`, 4 hình `Fig A–D` và `markdown/24_12_26/Bao_cao_Text_vs_Visual_Collapse_Threshold.md`.

### Lệnh theo dõi & vận hành
```bash
tmux attach -t text_collapse_20261224
# Xem cửa sổ: 0=orchestrator, 1=gpu0_3090, 2=gpu1_a4000, 3=monitor
```
