# Kế hoạch thực nghiệm cuối: Tree-Matched GLANCE (`N=30`, `N=63`) cho 4 Checkpoint DFlash

Kế hoạch này chốt toàn bộ cấu hình, đường dẫn trọng số, thứ tự chạy trên Colab **`NVIDIA L4`**, dự toán thời gian/CU và chuẩn hợp nhất vào [Báo cáo siêu tổng hợp 7 checkpoints](README.md) để đối chiếu công bằng **cùng verify topology (Tree Verify)** giữa **4 checkpoint `DFlash`** và 2 checkpoint Tree-Draft (`MSD-d1`, `Sparrow-Paper`).

## 1. Phạm vi & Cấu hình đã khóa

- **Target model:** `Qwen/Qwen2.5-VL-3B-Instruct` (`bf16`, target config `configs/sparrow_e2_3b_eval/target_local_3b.json`, sha256 prefix `a2612de2`).
- **4 checkpoint `DFlash` (đã xác minh tồn tại trên đĩa local):**

| ID ngắn | Tên hiển thị | Đường dẫn checkpoint | Draft config | Dung lượng gốc → tối ưu upload (`weights-only`) |
|---|---|---|---|---|
| `balanced` | `DFlash Balanced` | `dataset/qwen25vl-3b-depth1-depth3/qwen25vl-3b-dflash-llava68k-h32-depth3-latest/training_state.pt` | `configs/dflash_configs/balanced.json` | `3.3 GiB` → `~482 MiB` |
| `e2` | `DFlash Sparrow-E2` | `artifacts/sparrow-version2/checkpoints/phase2/qwen25vl-3b-dflash-llava68k-sparrow-version2-sparrow-e2-d3/qwen25vl-3b-dflash-llava68k-sparrow-version2-sparrow-e2-d3-step6372/training_state.pt` | `artifacts/sparrow-version2/configs/qwen2.5-vl-3b-sparrow-e2.json` | `3.3 GiB` → `~482 MiB` |
| `sdistill` | `DFlash Visual-10% Self-Distill` | `artifacts/ihbkaiser_qwen25vl-3b-msd-checkpoints/extracted/visual10-1593-b200-batch4-accumfix-latest/training_state.pt` | `configs/dflash_configs/balanced.json` | `482 MiB` → `482 MiB` |
| `smatched` | `DFlash Sparrow-Smatched` | `artifacts/outputs-sparrow-dflash-3b/outputs/phase2/qwen25vl-3b-dflash-llava68k-sparrow-smatched-depth3/qwen25vl-3b-dflash-llava68k-sparrow-smatched-depth3-step6372/training_state.pt` | `configs/dflash_configs/balanced.json` | `3.3 GiB` → `~482 MiB` |

> **Lý do tách `DSpark Balanced` ra khỏi batch này:** `DSparkDraftModel` ([dspark.py](../../src/train_Dflash_SpecForge/specforge/modeling/draft/dspark.py)) dùng `markov_head` phụ thuộc token kề trước, không tương thích trực tiếp giả định phân phối biên độc lập `[block=16, vocab]` của `externals/GLANCE/glance/tree.py` nếu chưa viết adapter cây riêng. Giữ `DSpark` ở nhãn `Native Default` (`N/A` cho Tree-Matched).

- **Cơ chế dựng cây & Attention Backend:**
  - Bộ dựng cây: **`GLANCE`** (`build_budget_tree`, `glance_tree_mask`, `children_of` trong [externals/GLANCE/glance/tree.py](../../externals/GLANCE/glance/tree.py) gọi qua `run_glance_tree_variant` trong [paper_baselines_lib.py](../../src/analyze/Validate_Sparrow_hypothesises/paper_baselines_lib.py#L268)).
  - Hai ngân sách cây: **`N = 30`** (khớp trần `max_nodes=30` của `Sparrow-Paper`) và **`N = 63`** (chuẩn `GLANCE`, đối chiếu với `max_nodes=59` của `MSD-d1`), `branch_k = 12`, `block_size = 16`.
  - Backend duy nhất: **`vdflash_fa`** (`src/train_VLM/fa_backend.py`) cho cả Target Prefill, Target AR Decode, Target Tree Verify và Draft Forward.
- **Tập dữ liệu, Budgets & Arms:**
  - Dataset: **`VDC-50`** (cùng `50` video ID calibrated ở cả `4` budget: **`400`, `3,000`, `13,000`, `25,000`**, `12` frames, `max_new_tokens = 128`, `greedy`, `bf16`, `seed = 20261204`).
  - Arms mỗi `(budget × checkpoint × tree)`: **`Full`** (`visual_retention = None`, giữ 100% visual KV) và **`Cut`** (`visual_retention = 0.0`, xóa sạch visual KV khỏi drafter).
  - **Không chạy lại Nhóm `1B` (Attention) & `2` (Replay):** Hai nhóm này rollout tuyến tính trên đúng quỹ đạo AR cố định (`không dùng tree`), nên dữ liệu đã audit của 4 checkpoint `DFlash` tiếp tục dùng chung trực tiếp.

## 2. Ma trận Khối lượng & Thứ tự Bước chạy trên Colab `NVIDIA L4`

Thứ tự thực thi **giảm dần theo budget (`25K → 13K → 3K → 400`)** để kiểm chứng ngay ngưỡng VRAM đỉnh ở `25K` (~`15.2 GiB` trên `L4 22.0 GiB`) từ bước đầu tiên. Mỗi bước chạy **1 lượt Target AR dùng chung (`50` mẫu)** rồi chạy tuần tự `16` arm speculative (`4 ckpts × 2 trees × 2 arms`), tổng **4 bước (`3,200 ca spec + 200 ca AR = 3,400 lượt đo`)**:

| Bước | Job / Budget (`VDC-50`, `vdflash_fa`) | AR dùng chung | Speculative (`4 ckpt × 2 cây × Full/Cut`) | Số lượng arm | Thời gian ước tính (`L4`) | CU dự kiến (`2.73 CU/giờ`) |
|---|---|---:|---:|---:|---:|---:|
| **0 · Preflight** | Strip optimizer (`3.3G → 482M`) + Smoke `1` mẫu `Cut/Full` (`N=30,63`) ở `400/25K` | `—` | Verify logits/KV/`tree_mask`/round logs | `—` | `~0.25 giờ` | `~0.7 CU` |
| **Step 1** | `vdc50_25000_fa_glance` | `50` (`17.0 min`) | `4 × 2 × 2 × 50 = 800` (~`19.5s/ca`) | `16 arms` | **~4.62 giờ** | **~12.6 CU** |
| **Step 2** | `vdc50_13000_fa_glance` | `50` (`11.0 min`) | `4 × 2 × 2 × 50 = 800` (~`11.6s/ca`) | `16 arms` | **~2.76 giờ** | **~7.5 CU** |
| **Step 3** | `vdc50_3000_fa_glance` | `50` (`4.0 min`) | `4 × 2 × 2 × 50 = 800` (~`3.45s/ca`) | `16 arms` | **~0.83 giờ** | **~2.3 CU** |
| **Step 4** | `vdc50_400_fa_glance` | `50` (`2.3 min`) | `4 × 2 × 2 × 50 = 800` (~`1.55s/ca`) | `16 arms` | **~0.38 giờ** | **~1.0 CU** |
| **Overhead** | Upload SSH (~`1.9 GiB` ckpts + `VDC` cache), load model & sync artifact về local | `—` | `4` bước tải về `results/glance_tree_4dflash_20261211/` | `—` | **~0.65 giờ** | **~1.8 CU** |
| **TỔNG** | **Toàn bộ chiến dịch Tree-Matched (`4 DFlash`)** | **`200`** | **`3,200`** (`3,400` lượt đo) | **`64` ô kết quả** | **~9.49 giờ** | **~25.9 CU** *(dư ~70.4 CU)* |

*(Tài khoản Colab `/home/hust/.config/gcloud-colab` hiện có **`96.29 CU`**, hoàn toàn dư dả và không cần xin VM song song; dự phòng an toàn tối đa `< 30 CU` kể cả khi phải retry nhẹ.)*

## 3. Yêu cầu Kỹ thuật & Checklist Bàn giao Dữ liệu

Trước khi mở VM Colab, runner hợp nhất cho chiến dịch này cần bảo đảm đầy đủ các hạng mục theo [Template chẩn đoán](../TEMPLATE_CHAN_DOAN_CHECKPOINT.md):
1. **Chuẩn bị trọng số gọn (local):** Trích `model` weights only từ `training_state.pt` cho `Balanced`, `Sparrow-E2`, `Sparrow-Smatched` (giữ SHA-256 kiểm chứng khi load qua `warm_start_draft_model`), giảm dung lượng upload từ `~10.4 GiB` xuống `~1.9 GiB`.
2. **Đóng gói runner sạch (`run_dflash_glance_tree_eval.py` + unit test):**
   - Kế thừa trực tiếp `run_glance_tree_variant` ([paper_baselines_lib.py](../../src/analyze/Validate_Sparrow_hypothesises/paper_baselines_lib.py#L268)) và `build_records_for_dataset` ([run_visual10_paired_eval.py](../../src/analyze/Validate_Sparrow_hypothesises/run_visual10_paired_eval.py)).
   - Bổ sung ghi đủ các trường bắt buộc tương thích bộ phân tích mới: `tau_proposal`, `tau_effective`, `esr`, `dsr`, `prefill_s`, `select_s`, `draft_s`, `verify_s`, `decode_s`, `total_s`, `draft_kv_bytes_peak` (lấy qua `_dynamic_cache_bytes(d_cache)`), `greedy_parity`, `first_divergence`, `accepted_draft_tokens_per_round`, `proposal_capacity_per_round`, `valid_rounds`.
   - Hỗ trợ **checkpoint/resume từng sample ID** vào `samples.jsonl` nguyên tử như `run_msd_sparrow_diagnostics`.
3. **Vận hành Colab an toàn (`tmux`):** Dùng lại kiến trúc `colab ssh` + `worker` poll trong `tmux`, tải xong từng step về `results/glance_tree_4dflash_20261211/vdc50_<budget>_fa_glance/`, và **tự động `colab stop`** ngay khi Step 4 hoàn tất để không cháy CU chờ rỗi.
4. **Cập nhật báo cáo siêu tổng hợp sau khi chạy xong:**
   - Giữ bảng `Native Default` (`block=16` tuyến tính) tách biệt với bảng **`Tree-Matched (GLANCE N=30 / N=63)`**.
   - Vẽ bảng & biểu đồ đối chiếu `τ_eff`, `ESR ×`, `DSR ×`, `Δτ (Cut−Full)`, `Slot-1 Hazard` và `Draft KV` của `DFlash + GLANCE N=30` vs `Sparrow-Paper` (`max=30`) và `DFlash + GLANCE N=63` vs `MSD-d1` (`max=59`) trên **cùng GPU `NVIDIA L4` (`vdflash_fa`)**.

## 4. Trạng thái Thực thi & Nghiệm thu Kết quả (`11–12/12/2026`)

- **Trạng thái chiến dịch:** **COMPLETE (`4/4` bước hoàn tất, `0` mẫu lỗi)** trên Colab **`NVIDIA L4`** (`vdflash-glance1`, `2026-12-11 20:50:36 → 2026-12-12 06:15:49`, tổng thời gian thực đo **~9 giờ 25 phút**, tự động `colab stop` ngay sau Step 4).
- **Nghiệm thu dữ liệu tại [results/glance_tree_4dflash_20261211/](../../results/glance_tree_4dflash_20261211/):** Đủ `4` thư mục (`vdc50_25000_fa_glance`, `vdc50_13000_fa_glance`, `vdc50_3000_fa_glance`, `vdc50_400_fa_glance`), mỗi thư mục đủ `50/50` mẫu (`samples.jsonl`), `16` arms (`4 DFlash × 2 cây × Full/Cut`), `run_config.json`, `summary.json` = **`3,200` ca spec + `200` ca AR dùng chung (`64` ô kết quả)**. Peak VRAM `25K` đo thực tế trên `L4`: **`15.42 GiB`**.
- **Kết quả hợp nhất báo cáo:** Đã cập nhật trọn bộ bảng [seven_ckpt_tree_matched_glance.csv](tables/seven_ckpt_tree_matched_glance.csv), hình [F11](figures/F11_7ckpt_tree_matched_glance.png), **Mục 9** trong [Báo cáo siêu tổng hợp 7 checkpoints](README.md) và [Bao_cao_sieu_tong_hop_7_checkpoints.pdf](Bao_cao_sieu_tong_hop_7_checkpoints.pdf).
  - **Tổng kết nhanh `L4 vdflash_fa`:** Ở `13K`, `DFlash + GLANCE N=63` đạt `ESR = 1.222×–1.237×` (`DSR = 1.70×–1.78×`), vượt cả `Sparrow-Paper Cut` (`1.168×`) và `MSD-d1 Cut` (`1.109×`). Ở `25K`, `DFlash Smatched Cut + G63` dẫn đầu với `τ_eff = 3.386`, `ESR = 1.143×`, `DSR = 1.781×`, `Draft = 0.37s`; `DFlash V10 Full + G63` & `Bal Full + G63` vẫn giữ `τ_eff = 3.334 / 3.303` và `ESR = 1.135×` mà không cần cắt visual context.
