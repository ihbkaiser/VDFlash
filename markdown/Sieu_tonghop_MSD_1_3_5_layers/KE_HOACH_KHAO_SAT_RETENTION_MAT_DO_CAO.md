# Kế hoạch Thực nghiệm Bổ sung: Đường cong Visual Retention Mật độ cao Theo Context Length (MSD 1L · 3L · 5L)

> **Tài liệu nguồn:** [README.md](README.md) · [msd_sweep_sdpa.csv](tables/msd_sweep_sdpa.csv) · [calibration.jsonl](../../results/adaptive_retention_collection_20261120/calibration/calibration.jsonl)  
> **Phạm vi:** Bổ sung cho 3 checkpoint `MSD-Qwen2.5VL-3B-d1` (`1L`), `MSD-Qwen2.5VL-3B-d3` (`3L`), `MSD-Qwen2.5VL-3B-d5` (`5L`) trên cùng Target `Qwen/Qwen2.5-VL-3B-Instruct` (`bf16`).

---

## 1. Hiện trạng Dữ liệu & Khoảng trống Cần Bổ sung

- **Đã có sẵn (chưa hiển thị hết trên `F1b`):** Bộ dữ liệu hiện tại đã chạy **7 chế độ** (`Full, Ret75, Ret50, Ret25, Ret10, Cut, Zero`) tại **4 mức context** (`400`, `3,000`, `13,000`, `25,000`). Tuy nhiên hình `F1b` mới vẽ riêng `25K`.
- **Hai khoảng trống độ phân giải:**
  1. **Trục Retention (`0% → 25%`):** Khoảng nhảy `Cut (0%) → Ret10 (10%) → Ret25 (25%)` quá thưa ngay tại vùng dốc đứng nhất (ví dụ ở `d5 @ 25K`, $\tau_{\text{eff}}$ rơi từ `3.924 → 2.162 → 1.635`). Chưa xác định được điểm uốn chính xác trong khoảng `1%–20%`.
  2. **Trục Context Length (`400 → 25,000`):** Còn khoảng hở lớn giữa `400 → 3,000` (nơi `d5 Full` giảm `3.703 → 2.059`) và `3,000 → 13,000` (`2.059 → 1.437`), cũng như `13,000 → 25,000`.

---

## 2. Experiment Card

| Hạng mục | Định nghĩa |
|---|---|
| **Research Question** | Đường cong $\tau_{\text{eff}}(r, L)$ của MSD `1L / 3L / 5L` sụp đổ theo **tỷ lệ `%` giữ lại (`r`)** hay theo **ngưỡng số visual token tuyệt đối (`K = r · L`)** trong KV cache của drafter? |
| **Hypothesis** | Nếu sụp đổ do số visual keys vượt ngưỡng gây attention sink (`K_crit`), điểm gãy trên trục tỷ lệ `r` sẽ dịch sang trái khi `L` tăng (`Ret25–50` ở `3K`, `Ret05–10` ở `13K`, `Ret02–05` ở `25K`) sao cho `K_crit = r · L` xấp xỉ hằng số theo từng depth. |
| **Baseline** | Kết quả `msd_sweep_sdpa.csv` tại `{400, 3K, 13K, 25K}` × `{Full, Ret75, Ret50, Ret25, Ret10, Cut, Zero}`. |
| **Single Variant** | Mở rộng lưới `(L, r)` với cùng selector `temporal_spatial`, cùng `run_visual10_paired_eval.py`, cùng `Shared-AR` cho cả 3 checkpoint `d1, d3, d5`. |
| **Primary Metric** | `tau_effective` (trên các vòng verify hợp lệ; bootstrap cụm 2,000 lần trên `VDC-50`, 95% CI). |
| **Guardrails** | `parity` (greedy match), `DSR`, `ESR`, `draft_kv_bytes_peak` (không thay đổi Target AR). |
| **Dataset / Split** | `VDC-50` (`dataset/VideoDetailCaption/test.jsonl`, `N=50` video, `max_new_tokens=128`). |
| **Compute Budget** | Tối đa `~7–9h` wall-clock trên 2 GPU (`RTX 3090` 24GB + `RTX A4000` 16GB) qua `flock` queue trong `tmux`. |

---

## 3. Thiết kế Lưới Thực nghiệm 2 Rung (Từ Rẻ đến Đầy đủ)

### Rung 0 (0 giờ GPU — Dựng hình ngay từ dữ liệu có sẵn)
- Vẽ lại bộ 4 đường cong retention (`400`, `3,000`, `13,000`, `25,000`) × `7` chế độ (`Full, Ret75, Ret50, Ret25, Ret10, Cut, Zero`) cho cả `d1, d3, d5` từ `tables/msd_sweep_sdpa.csv` hiện có.

### Rung 1 (Mật độ Retention mịn tại 4 Context sẵn có — Ước tính `~2.5–3.5h` trên 2 GPU)
- Giữ nguyên `4` budget đã calibrated: **`{400, 3,000, 13,000, 25,000}`**.
- Chạy bổ sung **5 mức retention** trong vùng dốc đứng: **`Ret01 (0.01), Ret02 (0.02), Ret05 (0.05), Ret15 (0.15), Ret20 (0.20)`** cho cả 3 model (`d1`, `d3`, `d5` — `15` arms, `Shared-AR`).
- Ghép với `7` mức cũ (`Cut, Ret10, Ret25, Ret50, Ret75, Full, Zero`) tạo thành **11 mức retention chuẩn**: `{0%, 1%, 2%, 5%, 10%, 15%, 20%, 25%, 50%, 75%, 100%}`.
- *Ghi chú tối ưu:* Vì `Ret01..Ret20` có $\tau_{\text{eff}}$ cao (`2.0–4.3`), số vòng verify ít hơn nhiều so với `Full/Ret75`, nên tốc độ chạy mỗi mẫu rất nhanh.

### Rung 2 (Mở rộng Context Length trung gian — Ước tính `~4–5h` trên 2 GPU)
- Tận dụng `candidate_measurements` đã đo sẵn cho cả 50 video trong [calibration.jsonl](../../results/adaptive_retention_collection_20261120/calibration/calibration.jsonl) (không cần decode lại video để calibrate):
  - **`700`** (`frames=4:max_pixels=301056`, ~`704` vis tokens)
  - **`1,600`** (`frames=6:max_pixels=401408`, ~`1,620` vis tokens)
  - **`6,500`** (`frames=24:max_pixels=401408`, ~`6,480` vis tokens)
  - **`17,500`** (`frames=64:max_pixels=401408`, ~`17,280` vis tokens)
- Tổng cộng đạt **8 mốc Context Length**: **`{400, 700, 1.6K, 3K, 6.5K, 13K, 17.5K, 25K}`**.
- Trên 4 mốc mới, chạy **8 mức retention cốt lõi**: `{Cut (0%), Ret02, Ret05, Ret10, Ret20, Ret25, Ret50, Full (100%)}` cho cả 3 model (`24` arms, `Shared-AR`).

---

## 4. Kế hoạch Triển khai Chi tiết

### Task 1: Vẽ ngay 4-panel đường cong retention từ dữ liệu có sẵn (Rung 0)
- **Files:** `scripts/build_super_report_msd_3_depths.py`
- **Deliverable:** Hình bổ sung 4-panel (`400 / 3K / 13K / 25K`) hiển thị toàn bộ 7 chế độ `Full..Zero` cho `d1, d3, d5`.

### Task 2: Tạo calibration file cho 4 context length trung gian từ `candidate_measurements`
- **Files:** Tạo `scripts/build_dense_calibration.py` + test `tests/test_dense_calibration.py`.
- **Logic:** Đọc `results/adaptive_retention_collection_20261120/calibration/calibration.jsonl`, với mỗi `sample_id` chọn candidate gần nhất cho `target_visual_tokens in {700, 1600, 6500, 17500}`, xuất `results/checkpoint_diagnostics_msd_dense_retention_20261217/calibration_dense.jsonl` và kiểm tra đủ `50/50` mẫu `status == "ok"` cho mỗi budget.

### Task 3: Chạy Rung 1 & Rung 2 trên 2 GPU bằng hàng đợi `flock` trong `tmux`
- **Files:** Tạo `scripts/run_msd_dense_retention_balanced.sh`.
- **Phân tải 2 GPU (an toàn VRAM 16GB):**
  - `GPU 0` (`cuda:0`, RTX 3090 24GB): ưu tiên `25,000` (Rung 1) và `17,500` (Rung 2), sau đó kéo tiếp các budget nhỏ hơn.
  - `GPU 1` (`cuda:1`, RTX A4000 16GB): chạy `13,000`, `6,500`, `3,000`, `1,600`, `700`, `400` (LPT order, tự động fallback về `gpu0_only` nếu có OOM).
- **Smoke gate trước khi chạy full:** `--limit 2` cho `17,500` trên `cuda:0` và `6,500` trên `cuda:1` để xác nhận VRAM và `calibration_dense.jsonl`.

### Task 4: Tổng hợp bảng & 2 hình mới bổ sung vào Báo cáo 3-Depth
- **Files:** Cập nhật `scripts/build_super_report_msd_3_depths.py` (thêm loader cho thư mục dense retention nếu tồn tại).
- **Deliverables bổ sung vào `markdown/Sieu_tonghop_MSD_1_3_5_layers/`:**
  - Bảng CSV: `tables/msd_dense_retention_surface.csv`
  - Hình `F11`: **4–8 panel đường cong $\tau_{\text{eff}}(r)$ theo từng Context Length (`400 → 25K`)** (trục x là tỷ lệ `%` visual giữ lại).
  - Hình `F12`: **Đồ thị kiểm định `K_crit`: $\tau_{\text{eff}}$ theo số visual tokens giữ lại tuyệt đối `K = r · L` (trục log)** + heatmap 2D `(Context Length × Retention %)` cho `d1`, `d3`, `d5`.
  - Cập nhật `README.md` và `Bao_cao_tong_hop_MSD_1_3_5_layers.pdf`.
