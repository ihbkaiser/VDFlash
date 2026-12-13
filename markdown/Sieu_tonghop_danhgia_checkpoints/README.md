# Siêu tổng hợp đầy đủ đánh giá 7 candidate checkpoint (Block-Diffusion vs Tree-Draft & Tree-Matched GLANCE)

Tài liệu bàn giao nghiên cứu tổng hợp toàn bộ **hồ sơ kiến trúc/huấn luyện (§2)**, **5 nhóm thực nghiệm chẩn đoán mặc định (`Native Default`: `1A`, `1A-FA`, `1B`, `2`, `3`)**, **3 chiều insight bổ sung (`S1`, `S2`, `S3`)** và **nhánh đối chiếu công bằng `TM · Tree-Matched (GLANCE N=30 / N=63)` (§10)** trên cùng target model **`Qwen/Qwen2.5-VL-3B-Instruct` (`bf16`)** cho **7 candidate checkpoint**:
- **5 checkpoint Block-Diffusion · `Native Default` (`block=16` / `block=7` tuyến tính, 05–07/12/2026):** Đã audit đủ **58/58 job chạy bù** (mỗi checkpoint **5.200 ca/cặp**, tổng **26.000 ca/cặp**). Trạng thái ghi **INCOMPLETE theo §8 template** do một số chuỗi từng mẫu/timer chi tiết và điểm `Ret10` Held-out đã bị lược khi compact `summary_only`.
- **2 checkpoint Tree-Draft mới (`08–10/12/2026`):** `MSD-Qwen2.5VL-3B-d1` (`depth=5, top_k=10, max_nodes=59, rope=1d`) và `Sparrow-Qwen2.5-VL-3B` (`depth=3, top_k=8, max_nodes=30, IVSB layer 18`). Mỗi checkpoint có **5.400 ca/cặp** (tổng **10.800 ca/cặp**), chạy trọn bộ 5 nhóm + S1/S2/S3, đạt **COMPLETE (`0` ô thiếu)**.
- **4 checkpoint DFlash · `TM · Tree-Matched (GLANCE N=30 / N=63)` (`11–12/12/2026`, §10):** Chạy bổ sung **4 × 800 ca spec + 200 ca AR dùng chung = 3.400 lượt đo** trên Colab **`NVIDIA L4` (`vdflash_fa`)** qua đủ 4 mức `VDC-50` (`400 → 25K`) với `Full` & `Cut` (`DSpark Balanced` ghi `N/A` do dùng `markov_head`). Đạt **COMPLETE (`0` ô thiếu)**; tổng toàn kho siêu tổng hợp là **`40,200`** ca/cặp.

> **Quy ước phần cứng & đối chiếu:** `400` & `3K SDPA` và Held-out của 5 model cũ đo trên `NVIDIA RTX A4000`; `13K` & `25K` (`SDPA` & `vdflash_fa`) của 5 model cũ đo trên `NVIDIA GeForce RTX 3090` (riêng `DSpark 13K` trên `A4000`); `13K`, `25K` (`SDPA` & `vdflash_fa`) và Held-out của `MSD-d1` & `Sparrow-Paper` đo trên Colab `NVIDIA L4`; toàn bộ chiến dịch **`TM · GLANCE`** của 4 `DFlash` (`400`, `3K`, `13K`, `25K`, `vdflash_fa`) cũng đo trên **`NVIDIA L4`**. Hai nhãn **`Native Default`** (`block=16` tuyến tính) và **`Tree-Matched (GLANCE N=30 / N=63)`** luôn được tách riêng tường minh.

## Mục lục (Điều hướng nhanh cho Researcher bàn giao)

<div class="toc-wrap">

| Phần | Mục | Nội dung chính | Hình / Bảng trọng tâm |
|---|---|---|---|
| **Phần I · Nền tảng & Hồ sơ** | [1. Thiết lập Thực nghiệm, Độ phủ & Nền Target AR Baseline](#1-thiết-lập-thực-nghiệm-độ-phủ--nền-target-ar-baseline) | Hợp đồng dữ liệu `VDC-50` (`400→25K`), 3 bộ Held-out, Selector & VRAM | Bảng 1 |
| | [2. Hồ sơ Kiến trúc & Quy trình Huấn luyện 7 Checkpoints](#2-hồ-sơ-kiến-trúc--quy-trình-huấn-luyện-7-candidate-checkpoints) | Cấu trúc drafter, layer taps, IVSB/Markov/Self-Distill, nguồn HF/local & lưu ý nạp | **`F0`** · Bảng 2.1 |
| | [3. Scorecard Tổng hợp C1–C5 (7 Checkpoints)](#3-scorecard-tổng-hợp-c1c5-7-checkpoints) | Bảng chấm điểm tổng quát 5 tiêu chí trên `Native Default` vs `Tree-Draft` | Bảng 3 |
| **Phần II · 5 Nhóm Chẩn đoán Chuẩn** | [4. Nhóm 1A · Visual Retention (SDPA, 400 → 25K)](#4-nhóm-1a--visual-retention-sdpa-400--25k--độ-sụp-đổ-context-dài) | Đường cong `Full → Cut`, `Ret75..Zero` và độ sụp đổ theo chiều dài context | `F1`, `F2` · Bảng 4.1 |
| | [5. Nhóm 1A-FA · Triển khai Thực tế (vdflash_fa vs sdpa)](#5-nhóm-1a-fa--triển-khai-thực-tế-vdflash_fa-vs-sdpa-13k--25k-latency--draft-kv) | `ESR ×`, `DSR ×`, phân rã `Prefill + Draft + Verify` và Draft KV Cache | `F3`, `F4` · Bảng 5.1, 5.2 |
| | [6. Nhóm 1B · VisualCut & Cơ chế Attention Sink](#6-nhóm-1b--visualcut--cơ-chế-attention-sink-400--25k) | `Full vs Zero vs Cut`, `Visual Mass %` và dịch chuyển attention về text | `F5` · Bảng 6.1 |
| | [7. Nhóm 2 · Fixed-Trajectory Replay (Full vs Cut)](#7-nhóm-2--fixed-trajectory-replay-full-vs-cut-400--25k) | `JSD (bit)`, `Top-1 đổi %`, `Hit@1` trên đúng quỹ đạo AR cố định | `F6` · Bảng 7 |
| | [8. Nhóm 3 · Khái quát hóa Held-out](#8-nhóm-3--khái-quát-hóa-held-out-videochair-vidhalluc-mvbench) | `VideoChair (100)`, `VidHalluc (100)`, `MVBench (500)`, parity & chất lượng | `F7`, `F8` · Bảng 8.1 |
| | [9. Insight Bổ sung (S1 · S2 · S3)](#9-insight-bổ-sung-s1--s2--s3--cơ-chế-theo-slot-tiến-trình-câu--vị-trí-rope) | Slot-1 Hazard, Survival @Slot-3, tiến trình 3 đoạn câu & tách Feature vs RoPE | `F9`, `F10` · Bảng 9 |
| **Phần III · Công bằng & Bàn giao** | [10. Nhánh Đối chiếu Công bằng · Tree-Matched (GLANCE N=30 / N=63)](#10-nhánh-đối-chiếu-công-bằng--tree-matched-glance-n30--n63-trên-cùng-nvidia-l4-vdflash_fa) | Chạy 4 `DFlash + GLANCE` trên cùng GPU `NVIDIA L4` (`vdflash_fa`) với `Sparrow/MSD` | **`F11`** · Bảng 10.1, 10.2 |
| | [11. Diễn giải Tổng hợp, Giới hạn & Khuyến nghị](#11-diễn-giải-tổng-hợp-giới-hạn--khuyến-nghị-lựa-chọn-checkpoint) | Ma trận chọn model theo kịch bản triển khai & các giới hạn nghiệm thu | Bảng 11 |
| | [12. Phụ lục Bảng CSV, Hình Vẽ & Nguồn Tái Lập](#12-phụ-lục-bảng-csv-hình-vẽ--nguồn-tái-lập) | Trọn bộ `11` CSV, `12` bộ hình 300 dpi, báo cáo lẻ & tài liệu nguồn | Links tái lập |

</div>

<div style="page-break-after: always;"></div>

## 1. Thiết lập Thực nghiệm, Độ phủ & Nền Target AR Baseline

Tất cả thực nghiệm tuân thủ hợp đồng trong [Template chẩn đoán](../TEMPLATE_CHAN_DOAN_CHECKPOINT.md) trên tập `VDC-50` (`50` video × `4` visual budget `400 / 3,000 / 13,000 / 25,000`, `12` frames, `max_new_tokens=128`, bootstrap cụm `2,000` lần, seed `20261204`) và 3 bộ Held-out (`VideoChair N=100`, `VidHalluc N=100`, `MVBench N=500`).

| Hạng mục / Chế độ | Block-Diffusion (5 checkpoint) | Tree-Draft (2 checkpoint mới) | Ghi chú phương pháp |
|---|---|---|---|
| Cơ chế draft (`1A / 1A-FA / 3`) | Sinh song song **block 16 token** (`DSpark: block 7`) | **EAGLE-2 Tree Draft** (`_build_eagle2_tree`) + parallel tree verify | `MSD-d1`: `5×10 (max 59)`; `Sparrow-Paper`: `3×8 (max 30, IVSB L18)` |
| Tổng số lượt/cặp đã audit | `5 × 5,200 = 26,000` (`58/58` job) + **`3,400` lượt `TM · GLANCE`** (`4 DFlash`) | `2 × 5,400 = 10,800` (`13` run thư mục mới) | Tổng cộng **`40,200`** ca/cặp trên 7 checkpoint |
| Giữ visual tokens (`Selector`) | `temporal_spatial`: `Full`, `Ret75`, `Ret50`, `Ret25`, `Ret10`, `Cut (0)`, `Zero (v=0)` | Cùng selector `temporal_spatial` trên 7 chế độ chuẩn | `Zero` giữ nguyên vị trí/RoPE nhưng triệt feature visual = `0`; `Cut` xóa hẳn visual KV ở draft |
| `1B · Attention` & `2 · Replay` | `1,200` ca attention + `200` cặp replay/model (cáp `128`/`256` token) | `1,200` ca attention (`layer 0`, `normalized_output_third`) + `200` cặp replay (`128` token) | Rollout tuyến tính dọc đúng quỹ đạo AR để giữ chung anchor & vị trí so sánh `Full` vs `Cut` |
| Peak VRAM ghi nhận (`13K → 25K`) | `RTX 3090 FA`: `12.32 GiB` (`13K`) → `13.99–14.94 GiB` (`25K`); `L4 GLANCE 25K`: **`15.42 GiB`** | `NVIDIA L4 (SDPA & FA)`: `12.50 GiB` (`13K`) → `15.16 GiB` (`25K`) | `400 / 3K` trên `A4000`: `8.81 GiB` (`400`) → `9.52 GiB` (`3K`) ở Tree-Draft |

## 2. Hồ sơ Kiến trúc & Quy trình Huấn luyện 7 Candidate Checkpoints

Mọi checkpoint cùng ghép với một **Target Model cố định** là **`Qwen/Qwen2.5-VL-3B-Instruct`** (`36` tầng decoder, `hidden_size = 2,048`, `vocab_size = 151,936`, `tie_word_embeddings = True`, video `12` frames @ `200,704` pixels, `decord`). Điểm khác biệt cốt lõi quyết định hành vi ở ngữ cảnh dài nằm ở **(i) cách trích xuất & chiếu feature từ các tầng Target**, **(ii) số KV heads và chiều dài block/cây của Drafter**, và **(iii) chiến lược huấn luyện visual retention / IVSB / Self-Distillation**.

![F0 · Sơ đồ Kiến trúc, Chọn tầng & Huấn luyện 7 Candidate Checkpoints](figures/F0_7ckpt_architecture_and_training.png)

### 2.1. Bảng Thông số Kiến trúc, Dữ liệu Huấn luyện & Nguồn Lưu trữ

| Checkpoint (`Key`) | Họ & Class | Cấu hình Drafter (`Layers · Heads · Params · Topo`) | Target Taps & Cơ chế Conditioning | Công thức & Quy mô Huấn luyện | Nguồn HF / Trọng số Local |
|---|---|---|---|---|---|
| [DFlash Balanced](DFlash_Balanced/bao_cao.md) | Block-Diffusion · `DFlashDraftModel` | `3L · 16Q / 2KV (GQA) · 252.20M` · `Block 16 (+ GLANCE N=30/63)` | `[1, 9, 17, 25, 33] (chung)` — Shared FC (10,240->2,048) + RMSNorm, 3D M-RoPE | P1: ShareGPT-68K (5 ep, 6129) -> P2: LLaVA-68K (6 ep) · Full 100% visual; batch 1x32x2=64; 512 anchors; dflash loss gamma=7.0 (`P2 step 6375 (6 ep)`) | `Tphuc15/qwen25vl-3b-depth1-depth3` (`dataset/qwen25vl-3b-depth1-depth3/qwen25vl-3b-dflash-llava68k-h32-depth3-latest/training_state.pt`) |
| [DFlash Sparrow-E2](DFlash_Sparrow_E2/bao_cao.md) | Block-Diffusion · `DFlashDraftModel (modality_specific)` | `3L · 16Q / 2KV (GQA) · 252.20M` · `Block 16 (+ GLANCE N=30/63)` | `Text [26..34] | Vis [13..21]` — modality_specific: Text FC (10,240->2,048) + Visual fixed_mean (0 param thêm) | P2: LLaVA-68K legacy prompt profile · Full 100% visual; batch 16x1x4=64; 512 anchors; gamma=7.0; tách tầng theo modality (`P2 step 6372 (6 ep)`) | `ihbkaiser/qwen25vl-3b-msd-checkpoints (sparrow-version2-checkpoints.zip)` (`artifacts/sparrow-version2/checkpoints/phase2/qwen25vl-3b-dflash-llava68k-sparrow-version2-sparrow-e2-d3/qwen25vl-3b-dflash-llava68k-sparrow-version2-sparrow-e2-d3-step6372/training_state.pt`) |
| [DFlash Visual-10% Self-Distill](DFlash_Visual10_Self_Distill/bao_cao.md) | Block-Diffusion · `DFlashDraftModel` | `3L · 16Q / 2KV (GQA) · 252.20M` · `Block 16 (+ GLANCE N=30/63)` | `[1, 9, 17, 25, 33] (chung)` — Shared FC + RMSNorm; post-train giữ 10% visual (temporal_spatial) | Post-train 1,593 mẫu từ DFlash Bal step 6375 · Self-distill dual loss (Target CE + 0.5*KL teacher Full, T=1.0); batch 4x2x4=32; 128 anchors (`148 steps (3 ep, 4xB200)`) | `ihbkaiser/qwen25vl-3b-msd-checkpoints (visual10-1593-b200-batch4-accumfix-latest.zip)` (`artifacts/ihbkaiser_qwen25vl-3b-msd-checkpoints/extracted/visual10-1593-b200-batch4-accumfix-latest/training_state.pt`) |
| [DFlash Sparrow-Smatched](DFlash_Sparrow_Smatched/bao_cao.md) | Block-Diffusion · `DFlashDraftModel (+ IVSB & Rec-1)` | `3L · 16Q / 2KV (GQA) · 252.20M` · `Block 16 (+ GLANCE N=30/63)` | `[1..33] | IVSB L17` — dflash_sparrow=True: IVSB thay visual bằng layer 17 + recursive_steps=1 (weight 1.0) | P2: LLaVA-68K (68K nguồn / 17K shard) · Train Full với IVSB L17 + 1 bước hồi quy; batch 16x1x4=64; 512 anchors; gamma=7.0 (`P2 step 6372 (6 ep)`) | `ihbkaiser/qwen25vl-3b-msd-checkpoints (outputs-sparrow-dflash-3b.tar.gz)` (`artifacts/outputs-sparrow-dflash-3b/outputs/phase2/qwen25vl-3b-dflash-llava68k-sparrow-smatched-depth3/qwen25vl-3b-dflash-llava68k-sparrow-smatched-depth3-step6372/training_state.pt`) |
| [DSpark Balanced](DSpark_Balanced/bao_cao.md) | Block-Diffusion + Markov · `DSparkDraftModel` | `3L · 16Q / 2KV (GQA) · 329.99M` · `Block 7 (N/A GLANCE)` | `[1, 9, 17, 25, 33] (dspark)` — DSpark Projector + Markov Head (rank=256) + Confidence Head (alpha=1.0) | P1: ShareGPT-68K -> P2: LLaVA-68K (cache riêng có target_last_hidden_states) · CE + L1 + Confidence/Markov loss; block=7; tạo phụ thuộc token kề trước trong block (`P2 step 6372`) | `ihbkaiser/qwen25vl-3b-msd-checkpoints (dspark_3layer.zst)` (`results/dspark_visualcut_attention/dspark_vdc15_20261103/ (checkpoint_manifest / balanced step 6372)`) |
| [MSD-Qwen2.5VL-3B-d1](../Baocao_MSD_d1_3B_20261208/bao_cao.md) | EAGLE-2 Tree-Draft · `MSDDraftModel (eagle_msd)` | `1L · 16Q / 2KV (GQA) · 85.47M` · `AR Tree 5x10 (max=59)` | `last hidden (tầng 35)` — fc([e_{t+1}; h_last[t]]) + shifted alignment (t+2); rope_mode=1d | ShareGPT-68K + LLaVA-Pretrain (DATA_CONTRACT msd_sparrow3b_cache_v1) · Curriculum 40 epochs: ep 1-20 text-only (p_vis=0), ep 21-40 tăng dần visual; batch 16 (4xB200) (`40 epochs (4,250 steps/ep)`) | `Local retrain branch msd-3b-retrain` (`checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d1/pytorch_model.bin`) |
| [Sparrow-Qwen2.5-VL-3B](../Baocao_Sparrow_Paper_3B_20261208/bao_cao.md) | EAGLE-2 Tree-Draft · `cnets_sparrow.Model (MHA)` | `1L · 16Q / 16KV (MHA, 8x KV) · 92.81M` · `AR Tree 3x8 (max=30)` | `Text last (35) | IVSB L18` — Eq.3 IVSB (z_vis = hidden_states[18], bỏ FC ở visual) + FC([norm(e); h]); VATA Cut khi infer | P1: ShareGPT-68K text (20 ep) -> P2: LLaVA-68K (20 ep) · P1 lr=3e-5 (SmoothL1+softCE); P2 lr=3e-6 với IVSB L18 + MTP=1 step + noise std=0.2 (10*L1+rank) (`P1 20 ep + P2 20 ep (4xB200)`) | `Local retrain branch sparrow-3b-train` (`checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/sparrow/export/Sparrow-Qwen2.5-VL-3B-Instruct/pytorch_model.bin`) |

### 2.2. Ghi chú Chuyển giao Từng Checkpoint cho Researcher Tiếp nhận

1. **`DFlash Balanced` (`qwen25vl-3b-dflash-llava68k-h32-depth3-latest`, step `6375`):** Mô hình nền 3-layer GQA (`16Q/2KV`, `252.20M` params non-embedding, chia sẻ `embed_tokens` và `lm_head` đóng băng từ Target). Trích xuất đều 5 tầng `[1, 9, 17, 25, 33]` qua `fc` chung (`10,240 → 2,048`) và `RMSNorm`. Dùng làm **mốc đối chứng Gốc (`F0`)** cho toàn bộ nhánh Block-Diffusion.
2. **`DFlash Sparrow-E2` (`sparrow-e2-d3-step6372`):** Áp dụng thiết kế `conditioning_type = modality_specific` theo hướng Sparrow: nhánh text đọc 5 tầng sâu **`[26, 28, 30, 32, 34]`** qua `fc`, còn nhánh visual đọc 5 tầng giữa **`[13, 15, 17, 19, 21]`** qua **`fixed_mean`** (lấy trung bình cộng 5 tầng, `0` tham số thêm). **Lưu ý bàn giao:** khi eval phải trỏ đúng config `artifacts/sparrow-version2/configs/qwen2.5-vl-3b-sparrow-e2.json` và dùng model path/symlink đồng bộ revision `_commit_hash = None` với `checkpoint_io.py`.
3. **`DFlash Visual-10% Self-Distill` (`visual10-1593-b200-batch4-accumfix-latest`):** Khởi tạo trực tiếp từ `DFlash Balanced` (`step 6375`), rồi **post-train ngắn `148` steps** (`3` epochs trên `1,593` mẫu, `4×B200`) khi **ép giữ đúng `10%` visual tokens (`temporal_spatial`)** bằng mục tiêu **`dual` (`Target CE + 0.5 × KL` đối chiếu teacher Full-visual, `T=1.0`)**. Dù chỉ cập nhật `22/36` linear tensors, checkpoint này vượt `Full` gốc ở cả `Native Ret10` lẫn hầu hết cấu hình `GLANCE`.
4. **`DFlash Sparrow-Smatched` (`sparrow-smatched-depth3-step6372`):** Cùng kiến trúc 3-layer `[1, 9, 17, 25, 33]` (`252.20M` params, nạp `strict=True` dưới `configs/dflash_configs/balanced.json`), nhưng khi train bật **`dflash_sparrow=True`**, **`IVSB` tại layer `17`** (thay token thị giác bằng biểu diễn tầng giữa) và **`recursive_steps=1` (`weight=1.0`)**. Hệ quả cơ chế: nhánh `Full` trở nên nhạy nhiễu ở 25K (`1.752` Native / `2.660` G63), nhưng ngay khi `Cut` loại bỏ visual KV thì bứt phá lên **`τ = 3.386` (`ESR = 1.143×` ở `25K L4 G63`)**.
5. **`DSpark Balanced` (`dspark step 6372`):** Nâng cấp kiến trúc projector (`dspark`, `329.99M` params) với **`block_size = 7`**, **`Markov Head` (`rank = 256`, `vanilla`)** tạo phụ thuộc chuyển tiếp giữa các token liền kề trong block và **`Confidence Head` (`alpha = 1.0`)**. Train bằng schema cache riêng (`target_last_hidden_states`) gồm CE + L1 + Confidence loss. Do `Markov Head` phá giả định độc lập từng vị trí trong block, không gắn trực tiếp bộ dựng cây `GLANCE` (`TM = N/A`).
6. **`MSD-Qwen2.5VL-3B-d1` (`msd_d1`, 40 epochs):** Kiến trúc **`EAGLE-2` / `MSD` 1 tầng (`16Q / 2KV` GQA, `85.47M` params non-embedding / `396.63M` gồm `embed_tokens`)**, `rope_mode = 1d`, nối embedding token kế và `hidden_states[-1]` qua `fc([e_{t+1}; h_t])` (căn dịch `t+2`). Train theo **curriculum 40 epochs (`4,250` steps/epoch)**: `20` epoch đầu thuần text (`p_visual = 0`), `20` epoch sau tăng dần tỷ lệ visual. Suy luận dựng cây AR **`depth=5, top_k=10, max=59`** (`5` forward nối tiếp/vòng); Draft KV siêu nhỏ (`24.27 MiB Full → 0.17 MiB Cut`).
7. **`Sparrow-Qwen2.5-VL-3B` (`sparrow_3b`, P1 20 ep + P2 20 ep):** Dùng module upstream `cnets_sparrow.Model` **1 tầng MHA (`16Q / 16KV`, `92.81M` non-emb / `403.98M` total)** — số KV heads gấp **`8×` `MSD-d1`**, giải thích vì sao Draft KV ở `25K Full` phình tới **`194.13 MiB`** (`vs 24.27 MiB` của `MSD-d1`). Train **Phase 1** (`20` ep ShareGPT text, `lr=3e-5`, SmoothL1+softCE) → **Phase 2** (`20` ep LLaVA-68K, `lr=3e-6`, bật **IVSB layer 18** + **MTP 1 bước** + ViSpec noise `std=0.2`). Suy luận dựng cây **`depth=3, top_k=8, max=30`** + `VATA` (`Cut`).

## 3. Scorecard Tổng hợp C1–C5 (7 Checkpoints)

| Checkpoint | Nhánh | Kiến trúc | Trạng thái | C1 · Δτ_eff (Cut−Full) ở 25K | C2 · Replay 25K (JSD / Top-1 đổi / ΔHit@1) | C3 · Bền vững Full (13K/400 · 25K/400) | C4 · ESR FA cao nhất (GPU) | C5 · Held-out (ô điểm · Parity) |
|---|---|---|---|---|---|---|---|---|
| [DFlash Balanced](DFlash_Balanced/bao_cao.md) | Block-Diffusion | `DFlash (block=16)` | INCOMPLETE (§8) | -0.019 [-0.071, +0.033] | 0.1532 bit / 50.2% / +0.46 pp | 0.889× · 0.884× | 1.058× (DSR 1.22× · 13K Ret10, 3090) | 6/12 · 22.0%–100.0% |
| [DFlash Sparrow-E2](DFlash_Sparrow_E2/bao_cao.md) | Block-Diffusion | `DFlash + IVSB (E2)` | INCOMPLETE (§8) | +0.153 [+0.120, +0.189] | 0.1169 bit / 45.9% / +1.73 pp | 0.873× · 0.838× | 1.048× (DSR 1.18× · 13K Cut, 3090) | 9/12 · 22.0%–100.0% |
| [DFlash Visual-10% Self-Distill](DFlash_Visual10_Self_Distill/bao_cao.md) | Block-Diffusion | `DFlash + Self-Distill 10%` | INCOMPLETE (§8) | +0.056 | 0.1816 bit / 55.6% / +1.16 pp | 0.878× · 0.859× | 1.053× (DSR 1.20× · 13K Ret10, 3090) | 3/12 · 22.0%–100.0% |
| [DFlash Sparrow-Smatched](DFlash_Sparrow_Smatched/bao_cao.md) | Block-Diffusion | `DFlash + IVSB (Smatched)` | INCOMPLETE (§8) | +0.493 [+0.417, +0.573] | 0.3603 bit / 69.5% / +5.91 pp | 0.794× · 0.735× | 1.051× (DSR 1.19× · 13K Cut, 3090) | 9/12 · 22.0%–100.0% |
| [DSpark Balanced](DSpark_Balanced/bao_cao.md) | Block-Diffusion | `DSpark (block=16)` | INCOMPLETE (§8) | -0.122 | 0.3724 bit / 51.0% / -1.77 pp | 0.925× · 0.929× | 1.017× (DSR 1.15× · 13K Full, A4000) | 0/12 · 18.0%–100.0% |
| [MSD-Qwen2.5VL-3B-d1](../Baocao_MSD_d1_3B_20261208/bao_cao.md) | Tree-Draft | `Tree depth=5, top_k=10, max=59, rope=1d` | COMPLETE | +1.803 [+1.730, +1.873] | 0.8516 bit / 93.1% / +40.21 pp | 0.507× · 0.474× | 1.109× (DSR 1.30× · 13K Cut, L4) | 9/9 · 27.0%–100.0% |
| [Sparrow-Qwen2.5-VL-3B](../Baocao_Sparrow_Paper_3B_20261208/bao_cao.md) | Tree-Draft | `Tree depth=3, top_k=8, max=30, IVSB L18` | COMPLETE | +1.119 [+1.065, +1.173] | 0.6062 bit / 67.7% / +31.68 pp | 0.688× · 0.616× | 1.168× (DSR 1.51× · 13K Cut, L4) | 9/9 · 20.0%–100.0% |

## 4. Nhóm 1A · Visual Retention (`SDPA`, `400 → 25K`) & Độ sụp đổ Context Dài

![F1 · Phản ứng Visual Cut & Đường cong Retention 25K](figures/F1_7ckpt_visual_cut_sweep.png)

![F2 · Độ bền vững context dài Full & Ma trận 25K](figures/F2_7ckpt_long_context_collapse.png)

### 4.1. Bảng đối chiếu `Full → Cut` và `Ret75..Zero` qua 4 budget (`τ_effective`)

| Checkpoint | 400 Full → Cut (Δτ) | 3K Full → Cut (Δτ) | 13K Full → Cut (Δτ) | 25K Full → Cut (Δτ) | 25K Ret75 / Ret50 / Ret25 | 25K Ret10 / Zero |
|---|---|---|---|---|---|---|
| [DFlash Bal](DFlash_Balanced/bao_cao.md) | 2.545 → 2.439 (-0.106) | 2.402 → 2.310 (-0.092) | 2.264 → 2.185 (-0.078) | 2.250 → 2.232 (-0.019) | 2.279 / 2.285 / 2.313 | 2.320 / 2.125 |
| [DFlash E2](DFlash_Sparrow_E2/bao_cao.md) | 2.495 → 2.491 (-0.004) | 2.392 → 2.417 (+0.025) | 2.178 → 2.249 (+0.071) | 2.091 → 2.245 (+0.153) | 2.134 / 2.175 / 2.223 | 2.253 / 2.201 |
| [DFlash V10](DFlash_Visual10_Self_Distill/bao_cao.md) | 2.553 → 2.469 (-0.084) | 2.400 → 2.352 (-0.048) | 2.242 → 2.219 (-0.023) | 2.192 → 2.248 (+0.056) | 2.232 / 2.279 / 2.318 | 2.344 / 2.151 |
| [DFlash Smatched](DFlash_Sparrow_Smatched/bao_cao.md) | 2.383 → 2.490 (+0.107) | 2.219 → 2.377 (+0.158) | 1.891 → 2.241 (+0.350) | 1.752 → 2.245 (+0.493) | 1.873 / 1.989 / 2.111 | 2.215 / 2.083 |
| [DSpark Bal](DSpark_Balanced/bao_cao.md) | 2.095 → 2.018 (-0.078) | 2.066 → 1.950 (-0.116) | 1.938 → 1.818 (-0.120) | 1.946 → 1.824 (-0.122) | 1.949 / 1.935 / 1.940 | 1.924 / 1.848 |
| [MSD-d1](../Baocao_MSD_d1_3B_20261208/bao_cao.md) | 3.273 → 3.746 (+0.473) | 2.281 → 3.533 (+1.253) | 1.659 → 3.349 (+1.690) | 1.550 → 3.353 (+1.803) | 1.590 / 1.701 / 2.009 | 2.289 / 2.734 |
| [Sparrow-Paper](../Baocao_Sparrow_Paper_3B_20261208/bao_cao.md) | 3.424 → 3.421 (-0.003) | 3.320 → 3.351 (+0.032) | 2.358 → 3.250 (+0.892) | 2.109 → 3.228 (+1.119) | 2.199 / 2.358 / 2.659 | 3.164 / 2.454 |

**Phân tích nhóm 1A (hai chế độ phân tách rõ theo kiến trúc):**
- **`MSD-d1` (`Tree depth=5, top_k=10`) sụp đổ nặng nhất ở `Full`, nhưng đạt đỉnh `τ_eff` cao nhất toàn cục khi `Cut`:** Từ `3.273` (`400 Full`) tụt xuống `2.281` (`3K`) → `1.659` (`13K`) → **`1.550`** (`25K Full`, hệ số bền vững chỉ **`0.474×`**). Khi `Cut` bỏ visual KV ở drafter, `τ_eff` hồi phục thẳng lên **`3.746` (`400`), `3.533` (`3K`), `3.349` (`13K`), `3.353` (`25K`)** (`Δτ = +1.803` ở `25K`).
- **`Sparrow-Paper` (`Tree depth=3, IVSB L18`) giữ miễn nhiễm ở `400–3K`, rồi sụp mạnh ngoài vùng train (`13K–25K`):** Ở `400` (`3.424 → 3.421`, `Δ = -0.003`) và `3K` (`3.320 → 3.351`, `Δ = +0.032`), `IVSB` gần như cách ly hoàn toàn visual flood. Sang `13K` & `25K`, `Full` rơi xuống **`2.358`** và **`2.109`** (`0.616×`), nhưng chỉ cần **`Ret10` (`2,468` visual tokens)** đã khôi phục **`98%`** hiệu năng của `Cut` (`3.223` ở `13K`, **`3.164` vs `3.228`** ở `25K`).
- **Nhóm Block-Diffusion (`DFlash` / `DSpark`) bền vững hơn ở `Full`:** `DFlash Balanced` (`25K/400 = 0.884×`) và `DFlash Visual-10%` (`0.859×`) giữ `τ_eff Full = 2.250` và `2.192` tại `25K`, đạt đỉnh nhẹ ở **`Ret10`** (`2.320` và `2.344`). `DFlash Sparrow-E2` rất cân bằng (`2.091 Full → 2.253 Ret10 / 2.245 Cut`). Ngược lại, `DFlash Sparrow-Smatched` phản ứng trung gian (`1.752 Full → 2.245 Cut`, `Δ = +0.493`), còn **`DSpark Balanced`** là checkpoint duy nhất mà `Cut` làm **giảm `τ_eff` ở cả 4 budget** (`Δ = -0.078` đến `-0.122`).

## 5. Nhóm 1A-FA · Triển khai Thực tế (`vdflash_fa` vs `sdpa`, `13K` & `25K`), Latency & Draft KV

![F3 · Speedup ESR 7 checkpoints qua SDPA và vdflash_fa](figures/F3_7ckpt_speedup_all_budgets.png)

![F4 · Decode Speedup DSR, Draft KV Cache và Latency 25K FA](figures/F4_7ckpt_dsr_and_kv.png)

### 5.1. Bảng so sánh triển khai `vdflash_fa` (`13K` & `25K`) và Draft KV Cache

| Checkpoint (GPU) | 13K Full (τ / ESR / DSR) | 13K Ret10 (τ / ESR / DSR) | 13K Cut (τ / ESR / DSR) | 25K Full (τ / ESR / DSR) | 25K Ret10 (τ / ESR / DSR) | 25K Cut (τ / ESR / DSR) | Draft KV 25K (`Full → Ret10 → Cut` MiB) |
|---|---|---|---|---|---|---|---|
| [DFlash Bal](DFlash_Balanced/bao_cao.md) (`3090`) | 2.225 / **1.039×** / 1.15× | 2.282 / **1.058×** / 1.22× | 2.176 / **1.047×** / 1.17× | 2.248 / **1.009×** / 1.07× | 2.350 / **1.031×** / 1.18× | 2.223 / **1.024×** / 1.13× | 72.84 → 7.77 → 0.54 |
| [DFlash E2](DFlash_Sparrow_E2/bao_cao.md) (`3090`) | 2.143 / **1.027×** / 1.10× | 2.231 / **1.046×** / 1.17× | 2.252 / **1.048×** / 1.18× | 2.089 / **0.998×** / 1.01× | 2.271 / **1.018×** / 1.12× | 2.285 / **1.019×** / 1.13× | 72.84 → 7.77 → 0.54 |
| [DFlash V10](DFlash_Visual10_Self_Distill/bao_cao.md) (`3090`) | 2.234 / **1.045×** / 1.16× | 2.312 / **1.053×** / 1.20× | 2.200 / **1.050×** / 1.18× | 2.191 / **1.011×** / 1.07× | 2.364 / **1.026×** / 1.16× | 2.242 / **1.026×** / 1.14× | 72.84 → 7.77 → 0.54 |
| [DFlash Smatched](DFlash_Sparrow_Smatched/bao_cao.md) (`3090`) | 1.907 / **0.996×** / 1.00× | 2.231 / **1.050×** / 1.18× | 2.247 / **1.051×** / 1.19× | 1.773 / **0.964×** / 0.87× | 2.247 / **1.020×** / 1.12× | 2.262 / **1.024×** / 1.14× | 72.84 → 7.77 → 0.54 |
| [DSpark Bal](DSpark_Balanced/bao_cao.md) (`A4000/3090`) | 1.958 / **1.017×** / 1.15× | 1.912 / **1.014×** / 1.15× | 1.846 / **1.006×** / 1.12× | 1.950 / **0.992×** / 0.98× | 1.937 / **0.999×** / 1.01× | 1.832 / **0.990×** / 0.96× | 72.81 → 7.74 → 0.51 |
| [MSD-d1](../Baocao_MSD_d1_3B_20261208/bao_cao.md) (`L4`) | 1.664 / **0.788×** / 0.62× | 2.384 / **0.960×** / 0.92× | 3.366 / **1.109×** / 1.30× | 1.555 / **0.809×** / 0.54× | 2.310 / **0.965×** / 0.88× | 3.384 / **1.069×** / 1.31× | 24.27 → 2.58 → 0.17 |
| [Sparrow-Paper](../Baocao_Sparrow_Paper_3B_20261208/bao_cao.md) (`L4`) | 2.350 / **1.016×** / 1.04× | 3.213 / **1.168×** / 1.50× | 3.216 / **1.168×** / 1.51× | 2.123 / **0.962×** / 0.88× | 3.215 / **1.101×** / 1.50× | 3.232 / **1.104×** / 1.52× | 194.13 → 20.60 → 1.32 |

### 5.2. Phân rã Latency `AR vs Spec` (`vdflash_fa` vs `sdpa` tại `25K`) & Áp lực VRAM

| Checkpoint (GPU 25K) | `25K SDPA` Cut (`ESR / DSR`) | `25K FA` Full: `AR / Spec` (s) [`Prefill + Draft + Verify`] | `25K FA` Cut: `AR / Spec` (s) [`Prefill + Draft + Verify`] | Peak VRAM 25K FA (GiB) |
|---|---|---|---|---|
| [DFlash Bal](DFlash_Balanced/bao_cao.md) (`3090`) | 0.720× / 0.37× | 10.24 / 10.15 (`8.06 + 0.23 + 1.85`) | 10.01 / 9.78 (`timers compacted`) | 14.94 |
| [DFlash E2](DFlash_Sparrow_E2/bao_cao.md) (`3090`) | 0.722× / 0.37× | 10.24 / 10.26 (`8.05 + 0.23 + 1.96`) | 10.24 / 10.05 (`8.06 + 0.15 + 1.82`) | 14.94 |
| [DFlash V10](DFlash_Visual10_Self_Distill/bao_cao.md) (`3090`) | 0.734× / 0.38× | 10.01 / 9.90 (`timers compacted`) | 10.01 / 9.77 (`timers compacted`) | 14.46 |
| [DFlash Smatched](DFlash_Sparrow_Smatched/bao_cao.md) (`3090`) | 0.731× / 0.38× | 10.04 / 10.43 (`7.86 + 0.27 + 2.27`) | 10.04 / 9.81 (`7.86 + 0.14 + 1.79`) | 13.99 |
| [DSpark Bal](DSpark_Balanced/bao_cao.md) (`3090`) | 0.666× / 0.31× | 10.03 / 10.11 (`timers compacted`) | 10.03 / 10.13 (`timers compacted`) | 14.13 |
| [MSD-d1](../Baocao_MSD_d1_3B_20261208/bao_cao.md) (`L4`) | 0.930× / 0.79× | 20.34 / 25.15 (`14.75 + 4.24 + 5.92`) | 20.34 / 19.03 (`14.69 + 1.50 + 2.73`) | 15.16 |
| [Sparrow-Paper](../Baocao_Sparrow_Paper_3B_20261208/bao_cao.md) (`L4`) | 0.963× / 0.88× | 20.34 / 21.15 (`14.69 + 1.93 + 4.36`) | 20.34 / 18.43 (`14.70 + 0.77 + 2.84`) | 15.16 |

**Phân tích triển khai 1A-FA:**
- **`vdflash_fa` đảo chiều từ chậm sang tăng tốc ở context dài cho cả Tree-Draft lẫn DFlash:** Trên `NVIDIA L4`, `MSD-d1 Cut` từ `0.930×` (`SDPA`) tăng lên **`1.069×`** (`FA`, `DSR = 1.306×`) ở `25K` nhờ `Verify` giảm gần một nửa (`5.11s → 2.73s`) và `Draft` chỉ còn `1.50s` (so với `4.24s` ở `Full FA`). `Sparrow-Paper Cut/Ret10` đạt **`1.168×`** (`13K`, `DSR = 1.507×`) và **`1.104× / 1.101×`** (`25K`, `DSR = 1.522×`), dù `Full 25K` vẫn chậm hơn AR (`0.962×`).
- **Chi phí Draft KV Cache của `Sparrow-Paper` cao gấp `8× MSD-d1` và `2.7× DFlash` ở `Full`:** Tại `25K Full`, `Sparrow-Paper` tốn **`194.13 MiB`** (`105.73 MiB` ở `13K`), so với `72.84 MiB` (`DFlash`) và **`24.27 MiB`** (`MSD-d1`). Dùng **`Ret10`** giảm Draft KV của `Sparrow-Paper` **9.4×** (`→ 20.61 MiB`) mà gần như giữ nguyên speedup (`1.101×` vs `1.104×`); dùng **`Cut`** giảm **146×** (`→ 1.33 MiB`).

## 6. Nhóm 1B · VisualCut & Cơ chế Attention Sink (`400 → 25K`)

![F5 · Attention Sink & Phân rã vùng Attention tại 25K](figures/F5_7ckpt_attention_sinks.png)

### 6.1. Sinh tự do `Full vs Zero vs Cut` trên VDC (`τ_effective`) & Chuyển dịch Attention tại `400 → 25K`

| Checkpoint | `400` `τ_eff` (`Full / Zero / Cut`) | `25K` `τ_eff` (`Full / Zero / Cut`) | `Visual Mass` `400 → 3K → 13K → 25K Full` (%) | `25K` `Visual Mass` (`Full vs Zero`) | `25K` `Gen Target` (`Full → Cut`) | `25K` `Curr Draft` (`Full → Cut`) |
|---|---|---|---|---|---|---|
| [DFlash Bal](DFlash_Balanced/bao_cao.md) | 2.545 / 2.459 / 2.439 | 2.250 / 2.125 / 2.232 | 15.0 → 28.0 → 39.7 → 45.0 | 45.0% / 29.9% | 32.9% → 56.2% | 12.2% → 24.2% |
| [DFlash E2](DFlash_Sparrow_E2/bao_cao.md) | 2.495 / 2.473 / 2.491 | 2.091 / 2.201 / 2.245 | 7.1 → 18.5 → 31.3 → 39.0 | 39.0% / 23.7% | 39.1% → 54.3% | 15.1% → 28.6% |
| [DFlash V10](DFlash_Visual10_Self_Distill/bao_cao.md) | 2.553 / 2.477 / 2.469 | 2.192 / 2.151 / 2.248 | 18.8 → 33.9 → 46.8 → 52.4 | 52.4% / 31.7% | 30.2% → 58.0% | 10.3% → 23.6% |
| [DFlash Smatched](DFlash_Sparrow_Smatched/bao_cao.md) | 2.383 / 2.480 / 2.490 | 1.752 / 2.083 / 2.245 | 14.9 → 30.2 → 45.5 → 53.7 | 53.7% / 36.8% | 23.5% → 53.6% | 10.4% → 24.5% |
| [DSpark Bal](DSpark_Balanced/bao_cao.md) | 2.095 / 2.025 / 2.018 | 1.946 / 1.848 / 1.824 | 11.0 → 21.1 → 31.2 → 36.8 | 36.8% / 29.2% | 37.8% → 56.2% | 15.0% → 22.4% |
| [MSD-d1](../Baocao_MSD_d1_3B_20261208/bao_cao.md) | 3.273 / 3.764 / 3.746 | 1.550 / 2.734 / 3.353 | 17.1 → 41.4 → 66.8 → 75.3 | 75.3% / 54.3% | 10.6% → 17.4% | 7.5% → 17.8% |
| [Sparrow-Paper](../Baocao_Sparrow_Paper_3B_20261208/bao_cao.md) | 3.424 / 3.380 / 3.421 | 2.109 / 2.454 / 3.228 | 0.5 → 9.8 → 57.1 → 71.8 | 71.8% / 73.0% | 12.2% → 32.9% | 12.8% → 38.3% |

**Bằng chứng cơ chế Group 1B (vì sao `Full` sụp và vì sao `Zero` khác `Cut`):**
1. **Cơ chế sụp của `MSD-d1` là ngộp visual flood trực tiếp:** `Visual Mass Full` phình từ **`17.1%` (`400`) → `41.4%` (`3K`) → `66.8%` (`13K`) → `75.3%` (`25K`)**, bóp nghẹt `generated_target` (`10.6%`) và `current_draft` (`7.5%`). Ngay cả ở `25K Zero`, `MSD-d1` vẫn đổ `54.3%` mass vào các visual keys giá trị 0.
2. **`Sparrow-Paper` (`IVSB L18`) phân pha theo ngưỡng độ dài & lộ hiệu ứng vị trí ở `Zero`:** Tại `400` (`0.5%`) và `3K` (`9.8%`), `IVSB` nén `Visual Mass` gần như bằng 0. Nhưng ở `13K` (`57.1%`) và `25K` (`71.8%`), `Visual Mass` vượt ngưỡng, và đáng chú ý nhất là ở **`25K Zero`** (giá trị visual = `0`), `Sparrow-Paper` vẫn rót tới **`73.0%`** attention mass vào các vị trí visual rỗng đó! Hệ quả: `25K Zero` chỉ đạt `τ_eff = 2.454`, kém xa `Cut = 3.228` (nơi mass được giải phóng về `generated_target = 32.9%` và `current_draft = 38.3%`).
3. **Nhóm `DFlash` kháng ngập tốt hơn:** `DFlash Sparrow-E2` giữ `Visual Mass 25K Full` thấp nhất nhóm DFlash (**`39.0%`**, `Zero = 23.7%`), tiếp theo là `DFlash Balanced` (`45.0%`), trong khi `DFlash Sparrow-Smatched` để lọt tới `53.7%` (giải thích đúng `Δτ = +0.493`).

## 7. Nhóm 2 · Fixed-Trajectory Replay (`Full vs Cut`, `400 → 25K`)

![F6 · Replay Fixed-Trajectory Full vs Cut](figures/F6_7ckpt_replay_mechanics.png)

> **Lưu ý protocol Replay:** Các model `DFlash` dùng `cap = 128` tại `400`/`13K` và `cap = 256` (`archived_256`) tại `3K`/`25K`; `DSpark` và 2 model `Tree-Draft` chạy `cap = 128` ở cả 4 budget (`25K`: `50` cặp video mỗi model).

| Checkpoint | 400 (`JSD / Top-1 đổi / Full→Cut Hit@1 / Δ`) | 3K (`JSD / Top-1 đổi / Full→Cut Hit@1 / Δ`) | 13K (`JSD / Top-1 đổi / Full→Cut Hit@1 / Δ`) | 25K (`JSD / Top-1 đổi / Full→Cut Hit@1 / Δ [CI]`) |
|---|---|---|---|---|
| [DFlash Bal](DFlash_Balanced/bao_cao.md) | 0.0622 / 27.1% / 21.3%→20.7% (-0.61 pp) | 0.0774 / 34.4% / 20.2%→19.8% (-0.39 pp) | 0.1499 / 48.0% / 18.5%→18.3% (-0.24 pp) | 0.1532 / 50.2% / 18.2%→18.7% (**+0.46** [+0.08, +0.85]) |
| [DFlash E2](DFlash_Sparrow_E2/bao_cao.md) | 0.0061 / 10.2% / 21.2%→21.1% (-0.07 pp) | 0.0241 / 22.2% / 19.9%→20.3% (+0.35 pp) | 0.0729 / 36.7% / 17.7%→18.7% (+0.94 pp) | 0.1169 / 45.9% / 16.7%→18.4% (**+1.73** [+1.42, +2.04]) |
| [DFlash V10](DFlash_Visual10_Self_Distill/bao_cao.md) | 0.0643 / 28.7% / 22.0%→21.4% (-0.55 pp) | 0.1029 / 40.2% / 20.2%→20.0% (-0.15 pp) | 0.1531 / 50.4% / 18.5%→19.0% (+0.53 pp) | 0.1816 / 55.6% / 17.8%→19.0% (**+1.16** [+0.63, +1.73]) |
| [DFlash Smatched](DFlash_Sparrow_Smatched/bao_cao.md) | 0.0556 / 26.7% / 20.5%→21.0% (+0.45 pp) | 0.1126 / 42.1% / 18.3%→19.7% (+1.45 pp) | 0.2386 / 58.6% / 15.0%→18.8% (+3.74 pp) | 0.3603 / 69.5% / 12.7%→18.6% (**+5.91** [+5.18, +6.68]) |
| [DSpark Bal](DSpark_Balanced/bao_cao.md) | 0.1692 / 25.6% / 24.8%→23.6% (-1.11 pp) | 0.2698 / 39.0% / 25.1%→22.9% (-2.14 pp) | 0.3361 / 46.5% / 23.1%→20.7% (-2.33 pp) | 0.3724 / 51.0% / 23.4%→21.6% (**-1.77** [-2.56, -0.97]) |
| [MSD-d1](../Baocao_MSD_d1_3B_20261208/bao_cao.md) | 0.1616 / 37.5% / 43.6%→52.6% (+9.01 pp) | 0.5564 / 72.4% / 20.6%→48.8% (+28.25 pp) | 0.7963 / 88.8% / 9.0%→46.2% (+37.17 pp) | 0.8516 / 93.1% / 6.1%→46.3% (**+40.21** [+38.69, +41.63]) |
| [Sparrow-Paper](../Baocao_Sparrow_Paper_3B_20261208/bao_cao.md) | 0.0026 / 3.5% / 64.8%→64.6% (-0.24 pp) | 0.0282 / 13.7% / 60.5%→62.3% (+1.81 pp) | 0.4688 / 60.1% / 33.9%→58.2% (+24.27 pp) | 0.6062 / 67.7% / 27.4%→59.1% (**+31.68** [+30.25, +33.09]) |

**Phân tích nhóm 2 (trên đúng quỹ đạo AR cố định, tách rời hiệu ứng lan truyền sai số):**
- **`MSD-d1` chịu lệch phân phối cực đại ở `13K–25K`:** Tại `25K`, **`93.1%`** số bước thay đổi token dự đoán `Top-1` khi `Cut`, `JSD` đạt **`0.8516 bit`**, làm `Hit@1` nhảy từ **`6.1%` (`Full`) → `46.3%` (`Cut`)** (`ΔHit@1 = +40.21 [+38.70, +41.60] pp`).
- **`Sparrow-Paper` chứng minh hiện tượng chuyển pha (`400/3K` vs `13K/25K`) ở cấp độ logit:** Ở `400` (`JSD = 0.0026 bit`, `Top-1 đổi 3.5%`) và `3K` (`0.0282 bit`, `13.7%`), phân phối `Full` và `Cut` gần như đồng nhất (`Hit@1 Full = 64.8%` / `60.5%`). Đến `13K–25K`, `JSD` vọt lên `0.4688` → **`0.6062 bit`** (`67.7% Top-1 đổi`) và `Hit@1 Full` rơi về `27.4%` (`ΔHit@1 = +31.68 pp`).
- **Trường hợp `DSpark Balanced`:** Tuy `JSD = 0.3724 bit` (`54.0% Top-1 đổi`) ở `25K`, **`Cut` lại làm giảm `Hit@1` (`23.4% → 21.6%`, `-1.77 pp`)** xuyên suốt cả 4 budget (`-1.11` đến `-2.33 pp`), khớp nhất quán với `1A` và `3`.

## 8. Nhóm 3 · Khái quát hóa Held-out (`VideoChair`, `VidHalluc`, `MVBench`)

![F7 · Held-out τ_effective và Speedup ESR trên 7 checkpoints](figures/F7_7ckpt_heldout_tau_speed.png)

![F8 · Held-out DSR, Parity và Sai khác Chất lượng](figures/F8_7ckpt_heldout_quality_parity.png)

### 8.1. Tổng hợp `τ_effective`, `ESR ×`, `DSR ×`, `Parity %` & Điểm chất lượng theo Benchmark

| Checkpoint (GPU) | VideoChair `τ_eff` (F / R10 / C) | VideoChair `ESR · DSR · Parity · ΔRecall / ΔROUGE-L` | VidHalluc `τ_eff` (F / R10 / C) | VidHalluc `ESR · DSR · Parity · ΔAcc` | MVBench `τ_eff` (F / R10 / C) | MVBench `ESR · DSR · Parity · ΔAcc` |
|---|---|---|---|---|---|---|
| [DFlash Bal](DFlash_Balanced/bao_cao.md) (`A4000`) | 2.493 / 2.477 / 2.389 | 1.29–1.34× · 1.44–1.54× · 22–22% · +0.001..+0.001 (2/3) · RL -0.002..-0.002 | 1.985 / 2.011 / 2.018 | 1.03–1.04× · 1.27–1.32× · 92–92% · 0.000 (2/3) | 1.625 / 1.804 / 1.849 | 0.99–1.00× · 0.80–0.92× · 100–100% · 0.000 (2/3) |
| [DFlash E2](DFlash_Sparrow_E2/bao_cao.md) (`A4000`) | 2.436 / 2.457 / 2.445 | 1.30–1.31× · 1.46–1.47× · 22–22% · +0.001..+0.001 (3/3) · RL -0.002..-0.002 | 2.338 / 2.406 / 2.364 | 1.05–1.05× · 1.37–1.42× · 92–92% · 0.000 (3/3) | 1.979 / 2.167 / 2.237 | 1.00–1.01× · 0.93–0.99× · 100–100% · 0.000 (3/3) |
| [DFlash V10](DFlash_Visual10_Self_Distill/bao_cao.md) (`A4000`) | 2.521 / 2.544 / 2.464 | 1.34–1.36× · 1.53–1.56× · 22–22% · +0.001..+0.001 (1/3) · RL -0.002..-0.002 | 1.996 / 2.047 / 2.094 | 1.03–1.05× · 1.27–1.33× · 92–92% · 0.000 (1/3) | 1.576 / 1.723 / 1.820 | 0.99–1.01× · 0.84–0.93× · 100–100% · 0.000 (1/3) |
| [DFlash Smatched](DFlash_Sparrow_Smatched/bao_cao.md) (`A4000`) | 2.276 / 2.477 / 2.459 | 1.28–1.36× · 1.43–1.55× · 22–22% · +0.001..+0.001 (3/3) · RL -0.002..-0.002 | 1.867 / 2.095 / 2.114 | 1.00–1.02× · 1.01–1.17× · 94–94% · 0.000 (3/3) | 1.712 / 1.726 / 1.815 | 1.00–1.01× · 0.84–0.94× · 100–100% · 0.000 (3/3) |
| [DSpark Bal](DSpark_Balanced/bao_cao.md) (`A4000`) | 2.115 / 2.077 / 1.975 | 1.15–1.19× · 1.21–1.29× · 18–18% · N/D · RL N/D | 1.328 / 1.320 / 1.320 | 0.92–0.93× · 0.79–0.79× · 91–91% · N/D | 1.374 / 1.385 / 1.393 | 0.97–0.97× · 0.65–0.70× · 100–100% · N/D |
| [MSD-d1](../Baocao_MSD_d1_3B_20261208/bao_cao.md) (`L4`) | 2.465 / 3.590 / 3.654 | 1.12–1.54× · 1.15–1.68× · 27–30% · -0.004..-0.003 (3/3) · RL +0.001..+0.002 | 2.757 / 4.211 / 4.228 | 1.00–1.11× · 1.03–1.37× · 91–94% · 0.000 (3/3) | 1.715 / 2.497 / 2.616 | 0.94–0.99× · 0.63–0.86× · 100–100% · 0.000 (3/3) |
| [Sparrow-Paper](../Baocao_Sparrow_Paper_3B_20261208/bao_cao.md) (`L4`) | 3.377 / 3.382 / 3.368 | 1.79–1.79× · 2.03–2.04× · 20–31% · -0.004..-0.004 (3/3) · RL +0.002..+0.003 | 3.116 / 3.204 / 3.230 | 1.18–1.18× · 1.57–1.63× · 91–92% · 0.000 (3/3) | 2.037 / 2.032 / 2.032 | 1.01–1.02× · 0.93–0.98× · 100–100% · 0.000 (3/3) |

**Phân tích nhóm 3 (Output Contract & Speedup thực tế trên Video ngắn/trung bình, ~1.5K visual tokens):**
- **Bảo toàn chất lượng (Output Contract):** Trên `MVBench` (`500` mẫu trắc nghiệm ngắn), cả **7/7 checkpoint** đạt **100% greedy token parity** (`ΔAccuracy = 0.000` ở mọi mô hình có điểm). Trên `VidHalluc` (`100` mẫu yes/no), tất cả đạt **91–94% parity** với **`ΔAccuracy = 0.000`** tuyệt đối (`AR = 80.0–81.0%`). Trên `VideoChair` (`128` token), khác biệt tie-break BF16 khiến token parity `18–31%`, nhưng chất lượng giữ nguyên (`Δgt_object_recall` trong khoảng `-0.004` đến `+0.0015`; `ΔROUGE-L` trong khoảng `-0.002` đến `+0.003`).
- **Tree-Draft bứt tốc mạnh trên tác vụ sinh tự do VideoChair (`1.54×–1.79×`) & VidHalluc (`1.11×–1.18×`):** Tại ~`1,596` visual tokens của VideoChair, `Sparrow-Paper` chưa bị quá tải ngữ cảnh nên đạt **`τ_eff = 3.37–3.38`**, `ESR = 1.79×` (`DSR = 2.03–2.04×`) đều cả `Full / Ret10 / Cut`. `MSD-d1` khi bật `Ret10 / Cut` nâng `τ_eff` từ `2.465` lên **`3.590 / 3.654`** (`ESR` từ `1.12×` lên **`1.54×–1.55×`** trên `L4`), và trên `VidHalluc Cut` đạt đỉnh **`τ_eff = 4.228`** (`ESR = 1.11×`). Trên `MVBench` (`~4` token trả lời), overhead draft khiến mọi model đều quanh **`0.97×–1.02×`**.

## 9. Insight Bổ sung (`S1 · S2 · S3`) — Cơ chế Theo Slot, Tiến trình Câu & Vị trí RoPE

![F9 · Insight S1: Rủi ro trượt tại Slot 1 và Prefix Survival 25K](figures/F9_7ckpt_s1_slot_survival.png)

![F10 · Insight S2 & S3: Tiến trình câu 3 phần và Bóc tách Zero vs Cut 25K](figures/F10_7ckpt_s2_s3_dynamics.png)

| Checkpoint | **S1 · Replay 25K** Slot-1 Hazard (`Full → Cut`) | **S1 · Replay 25K** Survival @Slot-3 (`Full → Cut`) | **S1 · Free 25K** Slot-1 Hazard (`Full → Cut`) | **S2 · 25K Output 3 phần** `τ_eff Full` (`Đầu / Giữa / Cuối`) | **S2 · 25K** `0-accept Full → Cut` (%) | **S3 · 25K** `Δ(Zero−Full)` / `Δ(Cut−Zero)` |
|---|---|---|---|---|---|---|
| [DFlash Bal](DFlash_Balanced/bao_cao.md) | 34.9% → 35.1% | 14.9% → 16.7% | 33.8% → 36.7% | 2.29 / 2.20 / 2.19 | 34.0% → 36.8% | -0.125 / +0.107 |
| [DFlash E2](DFlash_Sparrow_E2/bao_cao.md) | 39.6% → 35.0% | 11.8% → 15.2% | 39.9% → 34.9% | 2.05 / 2.08 / 2.10 | 39.9% → 35.3% | +0.109 / +0.044 |
| [DFlash V10](DFlash_Visual10_Self_Distill/bao_cao.md) | 33.8% → 33.7% | 13.2% → 16.2% | N/D | N/D | N/D | -0.041 / +0.097 |
| [DFlash Smatched](DFlash_Sparrow_Smatched/bao_cao.md) | 47.5% → 33.6% | 5.3% → 16.4% | 49.2% → 35.3% | 1.71 / 1.74 / 1.76 | 48.9% → 35.3% | +0.331 / +0.162 |
| [DSpark Bal](DSpark_Balanced/bao_cao.md) | 53.6% → 56.7% | 12.8% → 11.0% | N/D | N/D | N/D | -0.097 / -0.025 |
| [MSD-d1](../Baocao_MSD_d1_3B_20261208/bao_cao.md) | 81.8% → 40.2% | 0.1% → 11.1% | 54.1% → 8.2% | 1.56 / 1.55 / 1.53 | 54.1% → 8.2% | +1.184 / +0.619 |
| [Sparrow-Paper](../Baocao_Sparrow_Paper_3B_20261208/bao_cao.md) | 61.1% → 32.9% | 1.5% → 20.5% | 24.4% → 7.5% | 2.09 / 2.10 / 2.11 | 24.4% → 7.5% | +0.345 / +0.774 |

**Tổng hợp 3 phát hiện sâu từ `S1`, `S2`, `S3`:**
1. **`S1 · First Rejection & Prefix Survival (giải phẫu lợi thế và điểm gãy của Tree-Draft vs Block-Diffusion)`:** Ở chế độ **Free Decode `25K`**, cây rẽ nhiều nhánh giúp `MSD-d1 Cut` (`8.2%`) và `Sparrow-Paper Cut/Ret10` (`7.5% / 7.7%`) có tỷ lệ trượt ở depth 1 thấp hơn gấp **~4.5×** so với Block-Diffusion (`33.8%–36.7%`); thậm chí **`54.7%` vòng của `Sparrow-Paper Cut` vượt trọn cả depth 3** (`50.9%` ở `Ret10`, `5.0%` ở `Full`). Nhưng tại `25K Full`, nhiễu context dài phá hủy ngay cả cấu trúc cây `top_k=10` của `MSD-d1`: **`54.1%` vòng Free Decode (và `81.8%` block Replay) trượt ngay từ slot 1** (`survival @Slot-3` rơi về **`0.1%`** Replay / `0.3%` Free).
2. **`S2 · Tiến trình đầu ra 3 phần (Đầu / Giữa / Cuối)`:** Nhóm `DFlash Balanced` giữ độ dài chấp nhận giảm nhẹ dần về cuối câu (`2.29 → 2.20 → 2.19`, `0-accept` tăng từ `31.0% → 35.8%`). Ngược lại, `MSD-d1 Full 25K` bị đánh sập **đồng đều suốt toàn bộ câu trả lời** (`1.56 / 1.55 / 1.53`, `54.5% / 53.7% / 54.2%` vòng không nhận nổi token nào), chứng minh lỗi đến từ context visual nền dài chứ không chỉ tích tụ cuối chuỗi. Khi `Cut`, `0-accept` ở `MSD-d1` giảm xuống `7.5%–9.1%` và ở `Sparrow-Paper` xuống `5.8%–9.1%` (trọn nhánh depth 3 đạt `51.7%–57.7%`).
3. **`S3 · Bóc tách Visual Feature vs Visual Position (`Full → Zero → Cut`)`:** Trên `MSD-d1 25K`, **`Δ(Zero − Full) = +1.184`** chiếm `65.7%` tổng cứu vãn (`+1.803`), phần **`+0.619` còn lại** đến từ `Cut − Zero` (xóa bỏ 24,679 key rỗng). Trái lại, trên **`Sparrow-Paper 25K`**, **`Δ(Cut − Zero) = +0.774`** lại áp đảo **`Δ(Zero − Full) = +0.345`** (`69%` mức hồi phục đến từ việc xóa visual key/RoPE khỏi KV cache!), khớp tuyệt đối với kết quả `Group 1B` rằng `Sparrow-Paper Zero` vẫn giữ `73.0%` mass trên visual keys rỗng. Đối chiếu theo chuẩn §8 của chiến dịch cũ: bản báo cáo `S3 Text-State` trước đây bị tắt/chưa kích hoạt đầy đủ ở 5 checkpoint cũ, và bảng trên bổ sung phép tách `Zero vs Cut` thống nhất cho cả 7 checkpoint.

## 10. Nhánh Đối chiếu Công bằng · `Tree-Matched (GLANCE N=30 / N=63)` trên cùng `NVIDIA L4` (`vdflash_fa`)

Để loại bỏ sai lệch do `Block-Diffusion` mặc định chỉ verify tuyến tính 16 token (`Native Default`), nhánh **`TM · Tree-Matched`** gắn trực tiếp bộ dựng cây `GLANCE` (`N=30` khớp `Sparrow-Paper max=30`, `N=63` đối chiếu `MSD-d1 max=59`) lên **cùng phân phối nháp 1-lượt (`1-pass`) của 4 checkpoint `DFlash`** và đo trên **chính GPU Colab `NVIDIA L4` (`vdflash_fa`)** (`3,200 ca spec + 200 AR`, Peak VRAM `15.42 GiB`; `DSpark` ghi `N/A`).

![F11 · Đối chiếu công bằng Tree-Matched GLANCE N=30 và N=63 trên NVIDIA L4](figures/F11_7ckpt_tree_matched_glance.png)

### 10.1. Độ dài chấp nhận hiệu dụng `τ_effective` qua 4 budget: `GLANCE N=30` vs `Sparrow` & `GLANCE N=63` vs `MSD-d1`

| Checkpoint & Cấu hình | Nhãn / Cây | `400` Full → Cut (`Δτ`) | `3K` Full → Cut (`Δτ`) | `13K` Full → Cut (`Δτ`) | `25K` Full → Cut (`Δτ [CI 95%]`) | `25K/400` Full |
|---|---|---|---|---|---|---|
| [DFlash Bal](DFlash_Balanced/bao_cao.md) | GLANCE N=30 *(Native 25K: 2.250 → 2.232 (-0.019))* | 3.518 → 3.347 (-0.165) | 3.379 → 3.202 (-0.175) | 3.143 → 2.987 (-0.157) | 3.143 → 3.021 (**-0.105** [-0.184, -0.027]) | 0.893× |
| [DFlash Bal](DFlash_Balanced/bao_cao.md) | GLANCE N=63 | 3.820 → 3.658 (-0.157) | 3.573 → 3.355 (-0.206) | 3.380 → 3.198 (-0.173) | 3.303 → 3.234 (**-0.054** [-0.137, +0.024]) | 0.865× |
| [DFlash E2](DFlash_Sparrow_E2/bao_cao.md) | GLANCE N=30 *(Native 25K: 2.091 → 2.245 (+0.153))* | 3.504 → 3.474 (-0.032) | 3.289 → 3.324 (+0.044) | 3.023 → 3.103 (+0.083) | 2.968 → 3.111 (**+0.147** [+0.093, +0.199]) | 0.847× |
| [DFlash E2](DFlash_Sparrow_E2/bao_cao.md) | GLANCE N=63 | 3.721 → 3.738 (+0.007) | 3.505 → 3.530 (+0.014) | 3.236 → 3.282 (+0.050) | 3.169 → 3.364 (**+0.202** [+0.148, +0.259]) | 0.852× |
| [DFlash V10](DFlash_Visual10_Self_Distill/bao_cao.md) | GLANCE N=30 *(Native 25K: 2.192 → 2.248 (+0.056))* | 3.566 → 3.500 (-0.073) | 3.400 → 3.238 (-0.163) | 3.188 → 3.089 (-0.100) | 3.124 → 3.123 (**+0.011** [-0.054, +0.076]) | 0.876× |
| [DFlash V10](DFlash_Visual10_Self_Distill/bao_cao.md) | GLANCE N=63 | 3.876 → 3.710 (-0.142) | 3.694 → 3.471 (-0.220) | 3.431 → 3.305 (-0.118) | 3.334 → 3.306 (**-0.008** [-0.102, +0.084]) | 0.860× |
| [DFlash Smatched](DFlash_Sparrow_Smatched/bao_cao.md) | GLANCE N=30 *(Native 25K: 1.752 → 2.245 (+0.493))* | 3.439 → 3.461 (+0.074) | 3.100 → 3.301 (+0.215) | 2.712 → 3.127 (+0.415) | 2.531 → 3.170 (**+0.634** [+0.536, +0.739]) | 0.736× |
| [DFlash Smatched](DFlash_Sparrow_Smatched/bao_cao.md) | GLANCE N=63 | 3.676 → 3.725 (+0.060) | 3.329 → 3.586 (+0.258) | 2.899 → 3.309 (+0.400) | 2.660 → 3.386 (**+0.715** [+0.613, +0.823]) | 0.724× |
| [DSpark Bal](DSpark_Balanced/bao_cao.md) | `N/A (markov_head)` | N/A | N/A | N/A | N/A *(Native 25K: 1.946 → 1.824)* | N/A |
| [Sparrow-Paper](../Baocao_Sparrow_Paper_3B_20261208/bao_cao.md) | Tree `max=30` (FA 13K/25K) | 3.424 → 3.421 (-0.003) | 3.320 → 3.351 (+0.032) | 2.350 → 3.216 (+0.892) | 2.123 → 3.232 (**+1.119** [+1.065, +1.173]) | 0.620× |
| [MSD-d1](../Baocao_MSD_d1_3B_20261208/bao_cao.md) | Tree `max=59` (FA 13K/25K) | 3.273 → 3.746 (+0.473) | 2.281 → 3.533 (+1.253) | 1.664 → 3.366 (+1.690) | 1.555 → 3.384 (**+1.803** [+1.730, +1.873]) | 0.475× |

### 10.2. Đối chiếu tốc độ & độ trễ thực tế trên **cùng GPU `NVIDIA L4` (`vdflash_fa`, `13K` & `25K`)**

| Checkpoint & Cây (`L4 vdflash_fa`) | `13K` Full (`τ / ESR / DSR`) | `13K` Cut (`τ / ESR / DSR`) | `25K` Full (`τ / ESR / DSR`) | `25K` Cut (`τ / ESR / DSR`) | `25K` Decode `Draft + Verify` (`Full` / `Cut`) | `25K` Slot-1 Hazard (`F → C`) | Draft KV 25K (`F → C` MiB) |
|---|---|---|---|---|---|---|---|
| [DFlash Bal](DFlash_Balanced/bao_cao.md) (`G30`) | 3.143 / **1.202×** / 1.64× | 2.987 / **1.186×** / 1.57× | 3.143 / **1.122×** / 1.64× | 3.021 / **1.117×** / 1.61× | `0.42+3.08s` / `0.40+3.18s` | 8.2% → 11.9% | 72.84 → 0.53 |
| [DFlash Bal](DFlash_Balanced/bao_cao.md) (`G63`) | 3.380 / **1.229×** / 1.77× | 3.198 / **1.216×** / 1.70× | 3.303 / **1.135×** / 1.72× | 3.234 / **1.134×** / 1.71× | `0.41+2.92s` / `0.38+2.98s` | 7.9% → 9.5% | 72.84 → 0.54 |
| [DFlash E2](DFlash_Sparrow_E2/bao_cao.md) (`G30`) | 3.023 / **1.186×** / 1.58× | 3.103 / **1.200×** / 1.63× | 2.968 / **1.110×** / 1.55× | 3.111 / **1.122×** / 1.63× | `0.45+3.24s` / `0.40+3.12s` | 9.6% → 9.7% | 72.83 → 0.54 |
| [DFlash E2](DFlash_Sparrow_E2/bao_cao.md) (`G63`) | 3.236 / **1.216×** / 1.69× | 3.282 / **1.222×** / 1.72× | 3.169 / **1.124×** / 1.65× | 3.364 / **1.139×** / 1.77× | `0.43+3.03s` / `0.38+2.86s` | 8.4% → 7.4% | 72.84 → 0.53 |
| [DFlash V10](DFlash_Visual10_Self_Distill/bao_cao.md) (`G30`) | 3.188 / **1.209×** / 1.66× | 3.089 / **1.198×** / 1.64× | 3.124 / **1.123×** / 1.62× | 3.123 / **1.124×** / 1.64× | `0.42+3.11s` / `0.39+3.11s` | 7.6% → 10.7% | 72.84 → 0.54 |
| [DFlash V10](DFlash_Visual10_Self_Distill/bao_cao.md) (`G63`) | 3.431 / **1.237×** / 1.78× | 3.305 / **1.229×** / 1.75× | 3.334 / **1.135×** / 1.73× | 3.306 / **1.137×** / 1.75× | `0.41+2.90s` / `0.37+2.90s` | 6.4% → 9.6% | 72.84 → 0.54 |
| [DFlash Smatched](DFlash_Sparrow_Smatched/bao_cao.md) (`G30`) | 2.712 / **1.149×** / 1.43× | 3.127 / **1.203×** / 1.64× | 2.531 / **1.076×** / 1.34× | 3.170 / **1.126×** / 1.67× | `0.51+3.79s` / `0.38+3.06s` | 16.1% → 9.6% | 72.84 → 0.54 |
| [DFlash Smatched](DFlash_Sparrow_Smatched/bao_cao.md) (`G63`) | 2.899 / **1.176×** / 1.53× | 3.309 / **1.227×** / 1.74× | 2.660 / **1.089×** / 1.41× | 3.386 / **1.143×** / 1.78× | `0.50+3.60s` / `0.37+2.85s` | 15.3% → 7.8% | 72.84 → 0.54 |
| [Sparrow-Paper](../Baocao_Sparrow_Paper_3B_20261208/bao_cao.md) (`max=30`) | 2.350 / **1.016×** / 1.04× | 3.216 / **1.168×** / 1.51× | 2.123 / **0.962×** / 0.88× | 3.232 / **1.104×** / 1.52× | `1.93+4.36s` / `0.77+2.84s` | 24.4% → 7.5% | 194.13 → 1.32 |
| [MSD-d1](../Baocao_MSD_d1_3B_20261208/bao_cao.md) (`max=59`) | 1.664 / **0.788×** / 0.62× | 3.366 / **1.109×** / 1.30× | 1.555 / **0.809×** / 0.54× | 3.384 / **1.069×** / 1.31× | `4.24+5.92s` / `1.50+2.73s` | 54.1% → 8.2% | 24.27 → 0.17 |

**4 phát hiện quyết định khi chuẩn hóa về cùng Tree Topology & GPU `NVIDIA L4` (`vdflash_fa`):**
1. **Cả 4 checkpoint `DFlash + GLANCE` vượt cả `Sparrow-Paper` lẫn `MSD-d1` về tốc độ `ESR` & `DSR` tại `13K` và `25K`:** Tại `13K` trên `L4`, `DFlash + G63` đạt **`1.222×–1.237×`** (`DSR 1.70×–1.78×`) và `G30` đạt **`1.200×–1.209×`** (`DSR 1.63×–1.66×`), đều cao hơn **`Sparrow-Paper Cut` (`1.168×`, `DSR 1.51×`)** và **`MSD-d1 Cut` (`1.109×`, `DSR 1.30×`)**. Tại `25K`, **`DFlash Smatched Cut + G63`** dẫn đầu tuyệt đối với **`τ_eff = 3.386`**, **`ESR = 1.143×`**, **`DSR = 1.781×`** (so với `MSD-d1 Cut` `τ=3.384`, `1.069×`, `DSR 1.306×` và `Sparrow Cut` `τ=3.232`, `1.104×`, `DSR 1.522×`).
2. **Đòn bẩy thắng nằm ở `Draft 1-pass (~0.37–0.43s)` vs `Tree AR Draft 3–5 bước (0.77–4.24s)`:** Dù verify bằng chính cấu trúc cây `30` hay `63` nút, `DFlash` chỉ cần **1 forward duy nhất** rồi trích cây từ ma trận logit `[16, V]`. Vì vậy tại `25K L4`, pha `Draft` của `DFlash G63 Cut` chỉ tốn **`0.37–0.38s`** (`Full: 0.41–0.50s`), nhanh gấp **`2.0×–5.2×`** so với `Sparrow-Paper` (`0.77s Cut / 1.93s Full`) và **`4.0×–11.5×`** so với `MSD-d1` (`1.50s Cut / 4.24s Full`).
3. **`GLANCE` cắt giảm rủi ro trượt Slot-1 của `DFlash` xuống ~4–5× và bắt kịp độ dài chấp nhận Tree-Draft:** Ở bản tuyến tính `block=16`, `DFlash` trượt ngay ở slot đầu tới `33.8%–49.2%` số vòng (`τ_eff ~1.75–2.25`). Khi đổi verify thành `GLANCE N=63`, `Slot-1 Hazard` rơi xuống còn **`6.4%–9.6%`** (ngang `Sparrow-Paper Cut 7.5%` và `MSD-d1 Cut 8.2%`), đẩy `τ_eff` ở `400` lên tới **`3.876`** (`V10 Full G63`, `DSR = 2.006×`, `ESR = 1.933×`).
4. **Bảo toàn ưu thế `Full`-context cho `DFlash Balanced` & `Visual-10% Self-Distill`:** Khác với `MSD-d1 Full` (`25K = 1.555`, `0.809×`) và `Sparrow Full` (`2.123`, `0.962×`), **`DFlash V10 Full G63`** và **`DFlash Bal Full G63`** vẫn giữ **`τ_eff = 3.334`** và **`3.303`** tại `25K` (**`ESR = 1.135×`**, `DSR = 1.729× / 1.722×`, độ bền `25K/400 = 0.860× / 0.865×`). Ngược lại, `Smatched` & `E2` giữ đúng quy luật tái sinh mạnh khi `Cut` (`Smatched G63`: `2.660 → 3.386`, **`Δτ = +0.715`**; `E2 G63`: `3.169 → 3.364`, **`Δτ = +0.202`**).

## 11. Diễn giải Tổng hợp, Giới hạn & Khuyến nghị Lựa chọn Checkpoint

| Kịch bản triển khai thực tế | Checkpoint & Chế độ khuyên dùng | Hiệu năng kỳ vọng (từ số thực đo) | Rủi ro cần tránh |
|---|---|---|---|
| **Tối đa tốc độ dài hạn (`13K–25K`) với `GLANCE Tree + vdflash_fa`** | **`DFlash Sparrow-Smatched Cut` (`G63`)** hoặc **`DFlash V10/Bal Full` (`G63`)** | **`1.227×–1.237×`** (`13K`), **`1.135×–1.143×`** (`25K`) trên `L4`; `DSR 1.72–1.78×`; `τ=3.30–3.43` | Không dùng `Smatched Full` (`2.660`); nếu giữ `Full`, chọn `V10`/`Bal` |
| **Context dài (`13K–25K`) ở cấu hình `Native Tree` + `Ret10/Cut`** | **`Sparrow-Qwen2.5-VL-3B` (`Ret10` / `Cut`)** | **`1.168×`** (`13K`), **`1.101×–1.104×`** (`25K`) trên `L4`; `τ_eff ~3.22`; KV `194 → 20.6 / 1.3 MiB` | Tránh dùng `Full` ở `25K` (`0.962×`, `KV = 194 MiB`) |
| **Sinh tự do video ngắn/trung bình (`1.5K–3K` tokens)** | **`DFlash V10 Full` (`G63`)** hoặc **`Sparrow-Paper` (`Full/Ret10/Cut`)** | `V10 G63` (`400–3K`): `τ=3.69–3.88`, `ESR=1.63–1.93×`; `Sparrow` VideoChair: **`1.79×`** | `MSD Full` đã tụt ngay từ `1.5K–3K` (`2.47` vs `3.65`) |
| **Bắt buộc giữ `Full` visual context ở `13K–25K` (`vdflash_fa`)** | **`DFlash V10` / `DFlash Balanced` (`G63` hoặc `Native`)** | Bền vững cao (`0.86×–0.88×`), đạt **`1.135×` (`L4 G63`)** / `1.01×–1.05×` (`3090 Native`) | Tránh `MSD-d1 Full` (`0.474×`, `0.809×`), `Sparrow Full 25K` (`0.962×`) & `Smatched Full` |
| **Giảm VRAM Draft KV tối đa mà vẫn đạt speedup** | **`MSD-d1 Cut`** (`0.17 MiB`) hoặc **`DFlash Smatched/E2 Cut + G63`** (`0.54 MiB`) | `DFlash Smatched Cut G63` đạt **`1.227× / 1.143×`** (`L4`, `0.54 MiB`); `MSD Cut` đạt `1.109× / 1.069×` (`0.17 MiB`) | Cẩn trọng nếu tác vụ đòi hỏi nhận diện chi tiết visual fine-grained trong `Cut` |

**Giới hạn thực nghiệm & trạng thái nghiệm thu:**
1. **Khác biệt GPU giữa các cohort (`A4000` vs `RTX 3090` vs `Colab L4`):** Không so sánh trực tiếp `ESR`/`DSR` tuyệt đối giữa `3090` (`Native DFlash`) và `L4` (`MSD-d1`/`Sparrow-Paper`). Phép so sánh tốc độ công bằng nhất hiện nằm tại **§10 (`NVIDIA L4`, `vdflash_fa`)**, nơi cả 4 `DFlash + GLANCE` và 2 model `Tree-Draft` chạy trên cùng dòng GPU & backend.
2. **Trạng thái `INCOMPLETE §8` của 5 bộ `Native Default` cũ vs `COMPLETE` của `Tree-Draft` & `TM · GLANCE`:** 5 checkpoint cũ ở cấu hình `Native Default` đã chạy đủ `58/58` job (`26,000` ca/cặp), nhưng bị compact `summary_only` khiến 1 phần CI bổ sung, breakdown timer ở 1 số ô `FA`, `normalized_output_third` của `DSpark` và điểm chất lượng `Ret10` Held-out vẫn để `N/D`. Ngược lại, bộ `MSD-d1` + `Sparrow-Paper` (`10,800`) và nhánh bổ sung `TM · GLANCE` 4 `DFlash` (`3,400`) giữ nguyên toàn bộ trace từng mẫu và đạt **COMPLETE**. Nhánh `TM · GLANCE` mới mở cho `VDC-50` (`Full` & `Cut`), chưa mở rộng sang `Held-out` hoặc `Ret10` với `GLANCE`.

## 12. Phụ lục Bảng CSV, Hình Vẽ & Nguồn Tái Lập

- **11 bảng CSV tổng hợp (`tables/`):**
  - [Hồ sơ Kiến trúc & Huấn luyện 7 Checkpoints](tables/seven_ckpt_profiles.csv) · [Scorecard C1–C5](tables/seven_ckpt_scorecard.csv) · [Sweep SDPA 1A](tables/seven_ckpt_sweep_sdpa.csv) · [Deployment FA 1A-FA](tables/seven_ckpt_deployment_fa.csv)
  - [Attention 1B](tables/seven_ckpt_attention_summary.csv) · [Replay 2](tables/seven_ckpt_replay_summary.csv) · [Held-out 3](tables/seven_ckpt_heldout_summary.csv)
  - [S1 Slot Survival 25K](tables/seven_ckpt_s1_slots_25k.csv) · [S2 Output Thirds 25K](tables/seven_ckpt_s2_thirds_25k.csv) · [S3 Zero vs Cut](tables/seven_ckpt_s3_zero_cut_25k.csv) · [Tree-Matched GLANCE (4 DFlash vs Sparrow/MSD)](tables/seven_ckpt_tree_matched_glance.csv)
- **12 bộ hình 300 dpi (PNG + PDF, `figures/`):** **`F0` (Hồ sơ Kiến trúc & Huấn luyện 7 Checkpoints)** · `F1` (Cut & Sweep) · `F2` (Long-context & Matrix) · `F3` (ESR Speedup) · `F4` (DSR, KV & Latency) · `F5` (1B Attention Sinks) · `F6` (2 Replay JSD/Top-1/Hit@1) · `F7` (3 Held-out τ & ESR) · `F8` (3 Held-out DSR/Parity/Quality) · `F9` (S1 Slot Hazard & Survival) · `F10` (S2 Output Thirds & S3 Zero/Cut) · **`F11` (`Tree-Matched GLANCE N=30/N=63` trên `L4`)**.
- **Báo cáo chi tiết từng checkpoint:**
  - Block-Diffusion (`58/58` job audited, `INCOMPLETE §8`): [DFlash Balanced](DFlash_Balanced/bao_cao.md) · [DFlash Sparrow-E2](DFlash_Sparrow_E2/bao_cao.md) · [DFlash Visual-10% Self-Distill](DFlash_Visual10_Self_Distill/bao_cao.md) · [DFlash Sparrow-Smatched](DFlash_Sparrow_Smatched/bao_cao.md) · [DSpark Balanced](DSpark_Balanced/bao_cao.md)
  - Tree-Draft (`COMPLETE`): [MSD-Qwen2.5VL-3B-d1](../Baocao_MSD_d1_3B_20261208/bao_cao.md) · [Sparrow-Qwen2.5-VL-3B](../Baocao_Sparrow_Paper_3B_20261208/bao_cao.md)
- **Tài liệu chiến dịch & template:** [Audit 58/58 job và nguồn](../../results/checkpoint_followup_campaign_20261205/coverage_report.md) · [Kế hoạch chạy bù 5 checkpoint](KE_HOACH_THUC_NGHIEM_BO_SUNG_5_CHECKPOINT.md) · [Kế hoạch & Nghiệm thu Tree-Matched GLANCE](KE_HOACH_TREE_MATCHED_4_DFLASH_GLANCE.md) · [Template chẩn đoán](../TEMPLATE_CHAN_DOAN_CHECKPOINT.md)
