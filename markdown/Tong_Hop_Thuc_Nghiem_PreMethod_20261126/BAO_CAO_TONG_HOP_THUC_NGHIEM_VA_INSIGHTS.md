# Báo Cáo Tổng Hợp Toàn Diện Thực Nghiệm & Insights (08/2026 – 11/2026)
## Tài Liệu Tổng Quan Chuẩn Bị Bước Vào Phase Method — Video-DFlash / Multimodal Speculative Decoding

> **Ngày tổng hợp:** 26/11/2026  
> **Phạm vi khảo sát:** Toàn bộ chuỗi thực nghiệm và báo cáo trong repository từ tháng 08/2026 đến ngày 23/11/2026 trên các nền tảng `Qwen2.5-VL-3B-Instruct`, `Qwen2-VL-7B-Instruct`, và `Qwen2.5-VL-7B-Instruct`.  
> **Thư mục xuất bản & tái lập hình:** [`markdown/Tong_Hop_Thuc_Nghiem_PreMethod_20261126/`](./) · Script tạo hình: [`gen_overview_figures.py`](gen_overview_figures.py) · Hình vẽ: [`figures/`](figures/) (14 hình chuẩn paper `Hình 1`–`Hình 14`, PNG 300 DPI + PDF vector, phủ 100% bảng kết quả).  
> **Nguyên tắc học thuật:** Tách biệt rạch ròi giữa **bằng chứng đã audit/kiểm soát chuẩn (Tier 1)**, **bằng chứng lưu trữ/thăm dò (Tier 2)** và **kết quả legacy/âm tính/có lỗi huấn luyện (Tier 3)**. Toàn bộ số liệu trong bảng và hình vẽ được trích trực tiếp từ các JSON/CSV/báo cáo nguồn trong repo.

---

## MỤC LỤC NHANH

- [CHƯƠNG 0 — Tóm Tắt Điều Hành, Bản Đồ Thực Nghiệm & Kiểm Kê Checkpoints](#chương-0--tóm-tắt-điều-hành-bản-đồ-thực-nghiệm--kiểm-kê-checkpoints)
- [CHƯƠNG 1 — Nhóm 1: Kiểm Chứng Sparrow/MSD & Phân Hóa Kiến Trúc AR 1-Layer vs Multi-Layer Diffusion](#chương-1--nhóm-1-kiểm-chứng-sparrowmsd--phân-hóa-kiến-trúc-ar-1-layer-vs-multi-layer-diffusion)
- [CHƯƠNG 2 — Nhóm 2: Ma Trận Visual Budget, Layer Selection & Attention Dilution trên DFlash và DSpark](#chương-2--nhóm-2-ma-trận-visual-budget-layer-selection--attention-dilution-trên-dflash-và-dspark)
- [CHƯƠNG 3 — Nhóm 3: Giải Mã Cơ Chế Nội Tại — Replay, First-Rejection Hazard, Token Grounding & Text-State Causal Intervention](#chương-3--nhóm-3-giải-mã-cơ-chế-nội-tại--replay-first-rejection-hazard-token-grounding--text-state-causal-intervention)
- [CHƯƠNG 4 — Nhóm 4: Chọn Ngữ Cảnh Động (Verify-Attention M0–M5, Block Router) & Giải Phẫu Nút Thắt SDPA](#chương-4--nhóm-4-chọn-ngữ-cảnh-động-verify-attention-m0m5-block-router--giải-phẫu-nút-thắt-sdpa)
- [CHƯƠNG 5 — Nhóm 5: Tiền-Method — Visual-10% Self-Distillation, Tree Verification & Đột Phá `vdflash_fa`](#chương-5--nhóm-5-tiền-method--visual-10-self-distillation-tree-verification--đột-phá-vdflash_fa)
- [CHƯƠNG 6 — Nhóm 6: Đối Chuẩn SOTA Baselines Đa Phương Thức (Track 1: 3B & Track 2: 7B)](#chương-6--nhóm-6-đối-chuẩn-sota-baselines-đa-phương-thức-track-1-3b--track-2-7b)
- [CHƯƠNG 7 — Tổng Kết Insights & Bản Thiết Kế Chuyển Giao Sang Phase Method](#chương-7--tổng-kết-insights--bản-thiết-kế-chuyển-giao-sang-phase-method)

---

## CHƯƠNG 0 — Tóm Tắt Điều Hành, Bản Đồ Thực Nghiệm & Kiểm Kê Checkpoints

### 0.1. Bức tranh tổng thể & 5 kết luận then chốt trước Phase Method

Qua gần 4 tháng thực nghiệm liên tục (hơn **30.000 lượt chạy/đánh giá** trên `VDC50`, `MVBench`, `VideoChair`, `VidHalluc`, và các bộ replay hàng trăm nghìn vị trí draft), câu hỏi cốt lõi của dự án đã chuyển dịch hoàn toàn:

> **Dịch chuyển trọng tâm nghiên cứu:**  
> **Từ:** *"Bỏ visual có làm DFlash bật tăng $\tau$ như MSD/Sparrow không?"* $\Longrightarrow$ **Sang:** *"Làm sao nén 90% chi phí visual conditioning tại Drafter, mở khóa Slot 1–2, và phá nút thắt Verify ở video dài?"*

1. **DFlash không lặp lại sụp đổ của MSD-1-layer ở chuỗi dài:** Hiện tượng *Negative Visual Gain* cực đoan trong Sparrow/MSD ($\tau$ nhảy $1.28 \to 3.87$ khi xóa visual) thực chất là sự hồi phục từ một baseline `Full` 1-layer AR bị quá tải. DFlash đa tầng (và thậm chí DFlash 1-layer nhờ nhận `hidden_states` đã qua Target) không bị sụp đổ ở `Full`, nên `Cut` chỉ tạo hiệu ứng 2 pha theo budget (giảm nhẹ ở `400–3K`, bão hòa hoặc nhỉnh hơn ở `13K–25K`).
2. **Target Text States $H[T]$ là kênh truyền tải thị giác chủ đạo; không cần nhồi 100% $H[V]$ vào Draft:** Can thiệp nhân quả $G/A/N$ (đã audit matched-path ngày 09/11, sai số pre-visual $= 0.000$) chứng minh triệt tiêu video ở Target làm prefix agreement của DFlash sụt **$\sim 32\%$** dù vẫn giữ nguyên $H_G[V]$. Ngược lại, **DSpark Phase 1 (thuần text ShareGPT)** giữ được **$98.77\%$** hiệu năng khi Cut visual, và phân tích L18 cho thấy ngay trên nhóm từ nội dung thị giác cốt lõi (*Content Words*), `Cut` đạt Pass Rate **$58.3\%$ vs `Full` $40.6\%$** ($+17.7\%$).
3. **Các phương án chọn ngữ cảnh động theo attention/block (`M0–M5`, MLP Block Router) và Two-Pass Refine đều kém hiệu quả hơn cấu hình tĩnh đơn giản:** Attention L18 của Target có tính **phân tán (diffuse)** (Top 10% visual tokens chỉ chiếm $18.66\%$ mass), khiến pruning động tốn overhead tính QK ($\sim 8\text{ ms}$) hoặc MLP router tụt dưới static (`1.246 < 1.276`). Chọn giữ **10% visual đều theo không gian–thời gian (`temporal_spatial`)** chỉ tốn **$0.64\text{–}2.73\text{ ms}$** mà giảm **$9.4\times$ Draft KV cache** ($72.83 \to 7.77\text{ MB}$ ở 25K).
4. **Dual Self-Distillation (`Target CE + Full-DFlash KL`) + Tree Drafting (`DDTree` / `GLANCE`) giải quyết trực tiếp hai nút thắt học thuật:** Self-Distillation 10% khôi phục sụt giảm $\tau$ ở vùng `400–3K`, vượt cả `F0` (100% visual) từ `3K` đến `25K` và trên `VideoChair`; trong khi Tree Verification khai thác **Slot-1 Recall@5 $= 90.1\%$** để phá vỡ **First-Rejection Hazard** ($>75\%$ block bị từ chối ở Slot 1–2).
5. **Backend `vdflash_fa` (FlashAttention-2 + Split-KV GQA LSE) là điều kiện cần về mặt hệ thống:** Dưới `SDPA`, bước Verify 16 tokens tại 25K tốn **$96\text{–}101\text{ ms/vòng}$**, kéo toàn bộ các nhánh xuống $< 1.0\times$ AR (`0.74×–0.82×`). Khi chuyển sang `vdflash_fa`, Verify giảm **$3.1\text{–}3.5\times$** ($\sim 29\text{ ms/vòng}$), đưa **100% nhánh ở 25K vượt $1.0\times$ AR**, nổi bật là **`GLANCE_N63_V10`** (Decode **`1.595×`**, E2E **`1.087×`** @25K, `-90%` Draft KV) và **`TF3_ddtree_n12`** (Decode **`1.450×–1.48×`**, E2E **`1.077×`** @25K; **`1.99×`** Decode / **`1.538×`** E2E @3K).

![Figure 1 — Research Roadmap and Evidence Map](figures/fig1_research_roadmap_evidence.png)

> **Hình 1.** *Bản đồ tiến hóa 6 nhóm thực nghiệm từ tháng 08/2026 đến 23/11/2026, phân tầng độ tin cậy bằng chứng và sự hội tụ thành 3 trụ cột cho Phase Method.* ([PDF Vector](figures/fig1_research_roadmap_evidence.pdf))

---

### 0.2. Phễu bằng chứng (Evidence Audit Tiers)

| Phân tầng | Tiêu chí kiểm định | Các thực nghiệm thuộc phân tầng này | Quy tắc sử dụng cho Phase Method & Paper |
| :--- | :--- | :--- | :--- |
| **Tier 1 — Audited / Controlled** | Đủ coverage, ghép cặp trên cùng GPU/AR trajectory, có bootstrap CI cấp sample, đã qua audit parity/matched-path hoặc SHA256. | • DFlash 5-Config Matrix H200 (`6.000` cases, lưu ý riêng phạm vi output contract ở §2.1)<br>• Distribution Replay (`200` pairs) & First-Rejection Hazard (`17.089` blocks)<br>• Text-State Intervention $G/A/N$ + Audit 09/11 (`pre-visual=0.0`)<br>• DSpark Phase 2 `balanced` A100 (`360` cases) & Phase 1 (`60` cases)<br>• DFlash Depth-1 25K (`15` videos) & L18 Attribution (`1.200` tokens)<br>• Visual-10% Self-Distill (`900` runs + `100` replay)<br>• `vdflash_fa` Nhóm A & B (`25` videos $\times$ 2 budgets)<br>• Paper Baselines Track 1 (3B) & Track 2 (7B) | **Dùng trực tiếp** làm luận cứ chính cho Motivation, Mechanism Analysis, Method Design và Baselines. |
| **Tier 2 — Archived / Exploratory** | Bảng số trích từ báo cáo lưu trữ (raw không nằm trong checkout hiện tại), hoặc nghiên cứu thăm dò còn hạn chế judge/sample/estimand. | • H3.2 Depth 1/3/5 (`18.900` runs), H3.1 (`n=50`), E7-DFlash H2.1 (`300` rows), H1b/E5 (`n=33`), H1.1 OOD PCA<br>• Token-ID $\times$ Slot Matched Control (`24` videos, `20` strata)<br>• Free-running Text Consistency `H-C` (judge floor `1/5`)<br>• Verify-Attention `M0–M5` (`360` runs @ ~2.5K; `13K` OOM)<br>• Block-level MLP Router (offline utility) & H3.3 COCO S-V-O (`n=50`) | **Dùng làm bằng chứng định hướng / đối chứng phụ**; luôn kèm giới hạn phạm vi (ví dụ: không suy diễn từ `H-C` judge floor). |
| **Tier 3 — Legacy / Excluded** | Lệch GPU giữa các điều kiện, `allow_out_of_tolerance`, lỗi code huấn luyện hoặc sai lệch contract. | • DFlash validation tháng 8 (`INCOMPLETE DIAGNOSTIC`, `413` mismatches)<br>• `6e vs 20e` trên VDC50 (cross-GPU `cuda:0` vs `cuda:1`, target hash đổi 48/50)<br>• Text Suffix Pruning 23/10 (dữ liệu rounded, không CI, DFlash lossless 22%)<br>• `MSD-3B` Depth 3 & 5 local (**lỗi căn chỉnh nhãn 0-shift** khi train) | **Loại khỏi các tuyên bố causal/SOTA**, chỉ giữ lại để ghi nhận bài học phương pháp luận và tránh lặp lại lỗi. |

---

### 0.3. Kiểm kê toàn bộ Checkpoints đã Train & Đối chứng (`HUGGING_FACE.md` + `HF_checkpoint.md`)

Bảng dưới đây đối soát **100% các checkpoint** được liệt kê trong [HUGGING_FACE.md](file:///home/hust/Phuc/VDFlash/HUGGING_FACE.md) và bản cập nhật [HF_checkpoint.md](file:///home/hust/Phuc/VDFlash/HF_checkpoint.md) (cùng các baseline Track 1/2), chỉ rõ biến thể nào đã có thực nghiệm và biến thể nào còn trống:

| Họ Checkpoint / Repo HF | Biến thể cụ thể | Cấu trúc / Training | Đã có thực nghiệm & phân tích? | Tài liệu tham chiếu chính | Ghi chú & Khoảng trống |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **DFlash Depth 1 & 3**<br>([Tphuc15/qwen25vl-3b-depth1-depth3](https://huggingface.co/datasets/Tphuc15/qwen25vl-3b-depth1-depth3)) | `llava68k-h32-depth1` (step 6375) | 1 layer, LLaVA-68K, ep 6 | **Đã có đầy đủ** | [bao_cao_h32_depth](file:///home/hust/Phuc/VDFlash/markdown/bao_cao_h32_depth_20260915.md), [Báo cáo 15 (25K)](file:///home/hust/Phuc/VDFlash/markdown/Visualcut_retention_report/raw_reports/15_DFlash_Depth1_LongVideo_25K_Evaluation.md) | H3.2 Depth Study + kiểm chứng miễn nhiễm sụp đổ ở 25K (`p=0.0275`). |
| | `llava68k-h32-depth3` (step 6375) | 3 layers `[1,9,17,25,33]`, LLaVA-68K | **Đã có rất đầy đủ** | Nhóm 1, 2, 3, 4, 5, 6 (hầu hết các báo cáo) | Là baseline trung tâm `balanced` / `F0` xuyên suốt. |
| | `sharegpt68k-h32-depth1` (step 6129) | 1 layer, ShareGPT-68K, ep 5 | **Đã có (H3.2)** | [bao_cao_h32_depth](file:///home/hust/Phuc/VDFlash/markdown/bao_cao_h32_depth_20260915.md), [06_depth_progress_hint](file:///home/hust/Phuc/VDFlash/markdown/6_11_26/06_depth_progress_hint.md) | Chưa đưa vào ma trận 4-budget `400..25K` / `vdflash_fa`. |
| | `sharegpt68k-h32-depth3` (step 6129) | 3 layers, ShareGPT-68K, ep 5 | **Đã có (H3.2, H2.1)** | [bao_cao_h32_depth](file:///home/hust/Phuc/VDFlash/markdown/bao_cao_h32_depth_20260915.md), `results/phase1_raw_20260922/h21/` | Cho tương tác depth âm (`-0.054`) ngược chiều với LLaVA-68K (`+0.126`). |
| **DFlash 5-Layer (Depth 5)**<br>([Tphuc15/vdflash-qwen25vl-3b-checkpoints](https://huggingface.co/datasets/Tphuc15/vdflash-qwen25vl-3b-checkpoints)) | `6e-llava68k` & `6e-sharegpt68k` | 5 layers, 6 epochs | **Đã có** | [dflash20e_vs_6e](file:///home/hust/Phuc/VDFlash/markdown/Baocao_26_8_26/dflash20e_vs_6e_report_2026-08-26/REPORT.md), [bao_cao_h32_depth](file:///home/hust/Phuc/VDFlash/markdown/bao_cao_h32_depth_20260915.md) | Đã đối đầu `6e vs 20e` (MVBench/VDC50) & H3.2 Depth 1/3/5. |
| | `20e-llava68k` & `20e-sharegpt68k` | 5 layers, 20 epochs | **Đã có (08–10/2026)** | [dflash20e_vs_6e](file:///home/hust/Phuc/VDFlash/markdown/Baocao_26_8_26/dflash20e_vs_6e_report_2026-08-26/REPORT.md), [E7-DFlash](file:///home/hust/Phuc/VDFlash/markdown/Baocao_17_9_26/bao_cao_tong_hop_thuc_nghiem_hypothesis_20260910.md) | Trên MVBench cùng GPU, 20e giảm $\tau$ so với 6e; chưa test trên `vdflash_fa`. |
| **DFlash 3-Layer Layer Selection**<br>(`outputs.tar.zst` trong [ihbkaiser/qwen25vl-3b-msd-checkpoints](https://huggingface.co/datasets/ihbkaiser/qwen25vl-3b-msd-checkpoints)) | **Phase 2 (step 6375, LLaVA-68K):**<br>`high_only` `[26..34]`, `middle_high` `[17..34]`, `middle_high_2` `[17,28..34]`, `shallow_high` `[1,28..34]` | 3 layers, Phase 2 | **Đã có đầy đủ (H200)** | [tong_hop_so_sanh_4_config_dflash](file:///home/hust/Phuc/VDFlash/markdown/Baocao_DFlash_4Config_20261029/tong_hop_so_sanh_4_config_dflash.md) (gộp với `balanced`, `6.000` cases) | Khảo sát toàn diện Visual Cut, Retention, Attention Density & Quality. |
| | **Phase 1 (step 6129, ShareGPT-68K):**<br>4 cấu hình Layer Selection trên | 3 layers, Phase 1 | **CHƯA CÓ** | — | Chỉ giữ làm checkpoint trung gian trước Phase 2 ([WORKFLOW_NOTES.md](file:///home/hust/Phuc/VDFlash/WORKFLOW_NOTES.md#L86-L88)). |
| **DFlash Visual-10% Self-Distill**<br>(`HF_checkpoint.md`) | `visual10-1593-b200-batch4-accumfix-latest` | 3 layers `[1,9,17,25,33]`, `dual=CE+KL`, `148` steps | **Đã có rất đầy đủ** | [bao_cao_danh_gia_visual10_selfdistillation](file:///home/hust/Phuc/VDFlash/markdown/DFlash_Visual10_SelfDistillation_20261103/bao_cao_danh_gia_visual10_selfdistillation.md), [Training-Free/Light-Training](file:///home/hust/Phuc/VDFlash/markdown/DFlash_Visual10_TrainingFree_LightTraining_20261122/bao_cao_thu_nghiem_cai_tien_training_free_va_light_training.md) | Chưa có các checkpoint ablation riêng lẻ cho từng thành phần `target_ce`, `teacher_kl`, `gated` (Nhóm 3). |
| **DSpark 3-Layer**<br>(`dspark_3layer.zst`, `HF_checkpoint.md`) | `balanced` Phase 2 (step 6372) & Phase 1 (ShareGPT-68K, step 6000) | DSpark 3 layers `[1,9,17,25,33]` | **Đã có** | [bao_cao_dspark_visualcut](file:///home/hust/Phuc/VDFlash/markdown/Baocao_DSpark_20261103/bao_cao_dspark_visualcut.md), [Báo cáo 16](file:///home/hust/Phuc/VDFlash/markdown/Visualcut_retention_report/raw_reports/16_DSpark_Phase1_ShareGPT68K_Matrix_Evaluation.md) | Phase 1 chứng minh kênh $H[T]$; Phase 2 phơi bày nút thắt SDPA ở 25K. |
| | `high-only` Phase 2 `[26,28,30,32,34]` | DSpark 3 layers | **CHƯA CÓ** | — | Ghi rõ trong `bao_cao_dspark_visualcut.md` là chưa chạy campaign. |
| **MSD Checkpoints (3B)**<br>(`ihbkaiser/qwen25vl-3b-msd-checkpoints`) | `msd-depth3` (step 80k) & `msd-depth5` (step 48k) | EAGLE-style 3B | **Đã có (lỗi train)** | [BAO_CAO_SO_SANH_DEPTH_3_VS_DEPTH_5](file:///home/hust/Phuc/VDFlash/markdown/6_10_26/BAO_CAO_SO_SANH_DEPTH_3_VS_DEPTH_5.md), [Baselines 3B/7B](file:///home/hust/Phuc/VDFlash/markdown/Paper_Baselines_Comparison_20261123/bao_cao_so_sanh_baselines_3b_va_7b.md#L17) | Bị loại khỏi Track 1 vì **lỗi căn chỉnh nhãn 0-shift** ($\tau \approx 0.00\text{–}0.38$). |
| **Author / SOTA Baselines** | `MSD-7B`, `Sparrow-7B`, `ViSpec-3B`, `ViSpec-7B` | Official HF checkpoints | **Đã có đầy đủ** | [report_MSD](file:///home/hust/Phuc/VDFlash/markdown/Baocao_26_8_26/report_MSD/BAO_CAO_VIET.md), [Baselines 3B/7B](file:///home/hust/Phuc/VDFlash/markdown/Paper_Baselines_Comparison_20261123/bao_cao_so_sanh_baselines_3b_va_7b.md) | Đối chứng hoàn chỉnh cả `Qwen2-VL-7B` lẫn Track 1/2 (`Qwen2.5-VL-3B/7B`). |

---

## CHƯƠNG 1 — Nhóm 1: Kiểm Chứng Sparrow/MSD & Phân Hóa Kiến Trúc AR 1-Layer vs Multi-Layer Diffusion

*(Phạm vi thời gian: Tháng 08/2026 – giữa Tháng 10/2026)*

### 1.1. Tái lập và mở rộng Sparrow trên `MSD-7B` (`Qwen2-VL-7B-Instruct`)

Chuỗi thực nghiệm đầu tiên kiểm tra trực tiếp các luận điểm của bài báo Sparrow (*Negative Visual Gain*, *Attention Dilution*) trên mô hình autoregressive drafter 1-layer `lucylyn/MSD-Qwen2VL-7B-Instruct` qua 4 benchmark/giao thức khác nhau:

| Thực nghiệm / Benchmark | Quy mô & Thiết lập | Điều kiện 100% Visual (`Full`) | Điều kiện 0% Visual (`Cut`) | Hiệu ứng nổi bật & Ghi chú kiểm định |
| :--- | :--- | :---: | :---: | :--- |
| **VDC-50 Length Sweep**<br>([BAO_CAO_VIET.md](file:///home/hust/Phuc/VDFlash/markdown/Baocao_26_8_26/report_MSD/BAO_CAO_VIET.md)) | `Qwen2-VL-7B`, 400 / 3K / 13K / 25K, `N=24..28/nhóm` | Prefix: `2.45 → 1.61 → 1.41 → 1.28`<br>E2E: `7.32s → 56.18s` (`0.73×–1.05×`) | Prefix: `2.65 → 3.16 → 3.73 → 3.87`<br>E2E: `6.66s → 32.18s` (`0.77×–1.77×`) | **Inverted Scaling rõ rệt** ở 3K–25K (Lossless 100%). |
| **VDC-50 Suffix Cut (22/10)**<br>([REPORT_SUFFIX_VISUAL_CUT](file:///home/hust/Phuc/VDFlash/markdown/22_10_26/REPORT_SUFFIX_VISUAL_CUT_VDC.md)) | `Qwen2-VL-7B`, `N=50`, `max_new=128`, RTX 3090 | $\tau_{\text{eff}} = 2.37$, Decode `0.62×`, E2E `0.79×` (`3,951` vis tok) | $\tau_{\text{eff}} = 3.74$, Decode `1.03×`, E2E `1.17×` | Strict Lossless đạt `82%–88%` qua mọi mức suffix (`100%→0%`). |
| **VidHalluc** ($N=100$, Short QA)<br>([BAO_CAO_VIDHALLUC_VIDEOCHAIR](file:///home/hust/Phuc/VDFlash/markdown/6_10_26/BAO_CAO_VIDHALLUC_VIDEOCHAIR.md)) | `Qwen2-VL-7B`, RTX 3090, `100/50/25/0%` | Mean accept `1.04`, Decode `0.63×`, Zero-Acc `34.80%` | Mean accept `2.63`, Decode `1.14×`, Zero-Acc **`6.17%`** | Zero-Acc giảm **$5.6\times$**; số vòng Verify giảm $42.8\%$. |
| **VideoChair** ($N=100$, Captions)<br>([BAO_CAO_VIDHALLUC_VIDEOCHAIR](file:///home/hust/Phuc/VDFlash/markdown/6_10_26/BAO_CAO_VIDHALLUC_VIDEOCHAIR.md)) | `Qwen2-VL-7B`, RTX 3090, `100/50/25/0%` | Mean accept `1.52`, Decode `0.67×`, E2E `0.77×`, Zero-Acc `17.54%` | Mean accept `3.46`, Decode `1.22×`, E2E `1.29×`, Zero-Acc **`3.50%`** | Zero-Acc giảm **$5.0\times$**; số vòng Verify giảm $42.3\%$. |
| **Colab L4 Parity-Corrected**<br>([REPORT_MSD_VISUAL_VERIFICATION](file:///home/hust/Phuc/VDFlash/markdown/22_10_26/REPORT_MSD_VISUAL_VERIFICATION.md)) | `Qwen2-VL-7B` NF4/FP16, `N=25`, `896–960` vis tok (`~1K`), `48` out tok | $\tau_{\text{eff}} = 3.683$, E2E `1.677×` `[1.628, 1.727]`<br>Top-25% vis-attn pass: `66.0%` | $\tau_{\text{eff}} = 3.707$, E2E `1.695×` `[1.637, 1.753]`<br>Top-25% vis-attn pass: `67.0%` | Ở mức ~1K vis tok đã sửa parity (`25/25` lossless), `Cut−Full` chỉ `+0.023` `[-0.031, +0.082]` (CI chứa 0). |

### 1.2. Phân tách Iteration & Token-Level trên `MSD-7B` (`27.340` rounds / `18.991` positions)

Khi bóc tách từng iteration và từng nhóm từ vựng trên `MSD-7B` VDC-50 (`25K`, `27.340` rounds / `18.991` positions, [BAO_CAO_PHAN_TICH_TOKEN_ACCEPTANCE.md](file:///home/hust/Phuc/VDFlash/markdown/6_10_26/BAO_CAO_PHAN_TICH_TOKEN_ACCEPTANCE.md), [BAO_CAO_EASY_HARD_ITERATIONS.md](file:///home/hust/Phuc/VDFlash/markdown/6_10_26/BAO_CAO_EASY_HARD_ITERATIONS.md)):

#### Bảng 1.2a — Phân hóa tỷ lệ chấp nhận theo nhóm từ vựng (18.991 positions)
| Phân nhóm Token | Từ đại diện | **100% Visual** | **0% Visual (Cut)** | Chênh lệch (`0% − 100%`) & Cơ chế rút ra |
| :--- | :--- | :---: | :---: | :--- |
| **Cụm từ cố định** | `' variety'`, `' objects'`, `' followed'` | `92.9% – 99.7%` | `94.8% – 98.5%` | Entropy ngữ pháp cực thấp; cả hai đều đoán đúng gần tuyệt đối. |
| **Liên từ & Điểm rẽ nhánh** | `' and'`, `' of'`, `','`, `' then'` | `6.8% – 27.2%` | **`72.3% – 80.8%`** | **Phân hóa mạnh nhất (`+50` đến `+74 pp`)**: nhiễu 25K visual làm draft trượt nhịp nối câu. |
| **Mở đầu câu mới** | `' The'` sau dấu chấm `.` | `4.1%` (`0.26` tok/r sau `.`) | **`42.2%`** (`2.93` tok/r sau `.`) | Sau `.` có entropy cao nhất; visual noise làm sụp đổ hoàn toàn việc dự đoán đầu câu. |
| **Chi tiết thị giác cụ thể** | `' standing'`, `' clock'`, `' person'` | **`87.3% – 98.1%`** | `69.3% – 82.0%` (`-6` đến `-25.5 pp`) | Nhóm duy nhất `100%` visual thắng rõ trên token đơn lẻ, nhưng chỉ chiếm ~15–20% tổng chuỗi. |

#### Bảng 1.2b — Đối chiếu 4 hạng mục Iteration (`Easy / Hard / General Content / Visual-Heavy`) qua 4 mức Retention
| Mức Visual Retention | Phân loại Iteration | Số Round ($N$) | Tỷ trọng (%) | Qua $t_0$ (%) | Zero-Acc (%) | Mean Accept (tok) | $\ge 2$ tok (%) | $\ge 5$ tok (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **100% Visual** *(Full)* | **Dễ (Easy)** *(mạo từ, giới từ, quán ngữ)* | `3,232` | `39.1%` | `87.41%` | `12.59%` | `1.33 ± 0.01` | `36.85%` | `0.46%` |
| | **Khó (Hard)** *(đầu câu, liên từ rẽ nhánh)* | `661` | `8.0%` | **`36.31%`** | **`63.69%`** | **`0.45 ± 0.03`** | `7.11%` | `0.00%` |
| | **Nội dung chung** *(general captioning)* | `2,460` | `29.8%` | `82.56%` | `17.44%` | `1.28 ± 0.01` | `39.02%` | `0.04%` |
| | **Visual-Heavy** *(vật thể, hành động, màu)* | `1,909` | `23.1%` | `82.92%` | `17.08%` | `1.56 ± 0.02` | `54.32%` | `0.00%` |
| **50% Visual** | **Dễ / Khó / Nội dung chung** | `3,140 / 518 / 2,341` | `40.4 / 6.7 / 30.1` | `87.8 / 54.3 / 85.5` | `12.2 / 45.8 / 14.5` | `1.45 / 0.70 / 1.35` | `43.4 / 12.7 / 41.9` | `0.51 / 0.39 / 0.09` |
| | **Visual-Heavy** | `1,770` | `22.8%` | `88.64%` | `11.36%` | `1.79 ± 0.02` | `63.84%` | `0.51%` |
| **25% Visual** *(Sweet Spot)* | **Dễ / Khó / Nội dung chung** | `2,881 / 519 / 2,279` | `38.8 / 7.0 / 30.7` | `88.7 / 62.8 / 85.8` | `11.3 / 37.2 / 14.2` | `1.54 / 0.84 / 1.45` | `45.2 / 19.7 / 47.1` | `1.46 / 0.00 / 0.09` |
| | **Visual-Heavy** *(điểm ngọt)* | `1,748` | `23.5%` | **`91.76%`** | **`8.24%`** | **`1.95 ± 0.02`** | **`69.74%`** | `2.69%` |
| **0% Visual** *(Text-Only)* | **Dễ / Khó / Nội dung chung** | `1,383 / 375 / 1,303` | `35.6 / 9.7 / 33.6` | `97.7 / 96.5 / 96.6` | `2.3 / 3.5 / 3.5` | `4.25 / 3.69 / 3.49` | `95.3 / 82.7 / 86.3` | `68.7 / 54.1 / 44.0` |
| | **Visual-Heavy** | `821` | `21.1%` | `98.42%` | `1.58%` | `4.11 ± 0.04` | `93.06%` | `63.34%` |

*(Theo tiến trình câu trả lời 100% Visual, nhóm **Khó** tập trung cao nhất ở `0–10%` mở đầu (`21.5%`) rồi giảm còn `6.5%–8.1%`, trong khi **Visual-Heavy** ổn định `20.5%–23.8%` xuyên suốt thân bài. Ở 0% Visual, số round khởi phát tại từ Visual-Heavy giảm từ `1,909 → 821` vì các từ thị giác được "nuốt" vào giữa chuỗi dài.)*

*Ghi chú pilot S–V–O (`H3.3`, COCO 50 ảnh, [bao_cao_h33_msd_image_captioning_svo](file:///home/hust/Phuc/VDFlash/markdown/6_10_26/bao_cao_h33_msd_image_captioning_svo_20261012.md)):* Trên ảnh tĩnh 1 câu, `0% − 100%` chỉ tăng nhẹ `+0.173` `[+0.085, +0.262]`, và spot-check thủ công cho thấy chấp nhận cao không đồng nghĩa đúng nội dung ảnh khi caption có thể sai hoàn toàn so với ground truth.

![Figure 10 — MSD-7B Multi-Benchmark, Token Categories & 4-Category Iterations](figures/fig10_msd_benchmarks_and_iterations.png)

> **Hình 10.** *Trực quan hóa Bảng 1.1 & Bảng 1.2a/1.2b trên `MSD-7B`: (a) Khi cắt dần visual `100% → 0%`, cả `VideoChair` và `VidHalluc` (`N=100` mỗi bộ) tăng mạnh Mean Accept và giảm sâu Zero-Acc; (b) Bóc tách `18.991` vị trí cho thấy nhóm từ chức năng/liên kết (`'and'`, `'of'`, `','`, `'The'`) bật tăng chấp nhận khi bỏ visual, còn danh/động từ thị giác (`'standing'`, `'clock'`) giảm khi thiếu ảnh; (c) Phân rã 4 nhóm vòng lặp chỉ ra nhóm `Hard` nhảy vọt Pass Rate `36% → 97%` (`0.45 → 3.69` mean $\tau$) ở `0%`.* ([PDF Vector](figures/fig10_msd_benchmarks_and_iterations.pdf))

![Figure 2 — MSD vs DFlash Structural Divergence](figures/fig2_msd_vs_dflash_divergence.png)

> **Hình 2.** *Sự phân hóa bản chất giữa `MSD-7B` (AR 1-layer) và `DFlash` (Multi-layer Diffusion): (a) Hiện tượng Inverted Scaling trên MSD-7B VDC-50; (b) Sweet Spot 25% Retention giảm mạnh Zero-Acc trên MSD-7B; (c) Tương tác Depth Scaling `H3.2 (Full − Zero)` trên DFlash đổi dấu giữa `LLaVA-68K` và `ShareGPT-68K`.* ([PDF Vector](figures/fig2_msd_vs_dflash_divergence.pdf))

---

### 1.3. Đối chứng trên `DFlash` (`Qwen2.5-VL-3B`) — Các kiểm định Hypothesis (09/2026 – 10/2026)

Khi chuyển sang `DFlash`, toàn bộ hệ thống giả thuyết Sparrow được kiểm chứng độc lập trên `Qwen2.5-VL-3B-Instruct`:

| Hypothesis / Study | Thiết kế & Quy mô | Kết quả định lượng chính | Phán quyết khoa học |
| :--- | :--- | :--- | :--- |
| **H1b / E5 — Attention Density & Real vs Zero Value**<br>([bao_cao_tong_hop_hypothesis](file:///home/hust/Phuc/VDFlash/markdown/Baocao_17_9_26/bao_cao_tong_hop_thuc_nghiem_hypothesis_20260910.md)) | `MSD/Qwen2-VL-7B`, VDC@3K `n=33` paired (`396` attn rows, `99` acc rows/mode) | • Visual density tăng $2.1\times$ khi giảm từ Full $\to$ Reduced-25% (`2.89e-4 → 5.97e-4`).<br>• **Real vs Zero:** Attention mass/density bằng nhau tuyệt đối (`Δ = 0.000` ở 33/33 cặp), nhưng **acceptance khác biệt rõ**: Full `1.229 vs 1.579` (`Δ = -0.350 [-0.426, -0.282]`). | **Xác nhận tách rời 2 cơ chế:** Vị trí/mẫu số softmax quyết định bản đồ attention, còn giá trị feature quyết định logits và acceptance. |
| **H1.1 — OOD Representation Shift**<br>([BAO_CAO_TONG_HOP_DFLASH_SPARROW_EXP](file:///home/hust/Phuc/VDFlash/markdown/Baocao_15_10_26/Dflash_Sparrow_exp/BAO_CAO_TONG_HOP_DFLASH_SPARROW_EXP.md)) | `DFlash 5-layer` (`20e-llava68k`), đo PCA (32 PCs) & Residual distance | Khi Cut visual, hidden state của DFlash trôi khỏi phân phối training LLaVA trên mọi tầng ($p < 0.05$); xóa 8 visual keys ảnh hưởng khác biệt so với xóa 8 text keys (matched-budget). | Hỗ trợ dấu hiệu representation shift khi Cut trên checkpoint đa phương thức (còn thiếu training hidden reference gốc để đo Mahalanobis chuẩn hóa, H1a). |
| **H2.1 — Task Format & Answer Hint**<br>([06_depth_progress_hint](file:///home/hust/Phuc/VDFlash/markdown/6_11_26/06_depth_progress_hint.md), [BAO_CAO_TONG_HOP](file:///home/hust/Phuc/VDFlash/markdown/Baocao_15_10_26/Dflash_Sparrow_exp/BAO_CAO_TONG_HOP_DFLASH_SPARROW_EXP.md)) | • `E7-DFlash`: Natural vs Answer-Hint (`300` rows)<br>• `VDC Natural vs MCQ/MCQ2` (`900` rows) | • Natural `Deleted − Full = -0.0724 [-0.1215, -0.0240]`; Answer-Hint `= +0.0233 [-0.0331, +0.0793]` (Interaction `+0.0957 [+0.0302, +0.1542]`).<br>• Chuyển sang MCQ/MCQ2: $\tau_{\text{eff}}$ vọt từ `2.1–2.3` lên **`4.9–5.1`** (`100%` lossless, `94–96%` Acc). | **Định dạng đóng / có ngữ nghĩa đáp án trong prompt** cho phép drafter sinh chuỗi dài không cần dựa vào visual context; đồng thời density-ratio chứng minh `hint` mass cao là do nhiều token chứ không phải ưu tiên từng token. |
| **H3.1 — Early vs Late Output Gain**<br>([06_depth_progress_hint](file:///home/hust/Phuc/VDFlash/markdown/6_11_26/06_depth_progress_hint.md)) | `DFlash` full VDC50 (`n=50`, `150` rows, `64` out tok) | `Cut`: `late − early = +0.0053 [-0.0058, +0.0165]`<br>`Zero`: `late − early = +0.0045 [-0.0063, +0.0160]` | **Bác bỏ giả thuyết** lợi ích Cut chỉ tập trung ở nửa sau câu trả lời trên DFlash. |
| **H3.2 — Drafter Depth Scaling (1 vs 3 vs 5)**<br>([06_depth_progress_hint](file:///home/hust/Phuc/VDFlash/markdown/6_11_26/06_depth_progress_hint.md), [BAO_CAO_TONG_HOP](file:///home/hust/Phuc/VDFlash/markdown/Baocao_15_10_26/Dflash_Sparrow_exp/BAO_CAO_TONG_HOP_DFLASH_SPARROW_EXP.md)) | `DFlash` Depth 1/3/5 $\times$ LLaVA68K/ShareGPT68K (`18.900` runs: VDC50 + MVBench 1.000) | • **LLaVA68K (VDC) `Full−Zero`:** D1 `+0.0275` $\to$ D3 `+0.1536` $\to$ D5 `+0.1075` (`D3−D1 = +0.1261`).<br>• **ShareGPT68K (VDC) `Full−Zero`:** D1 `-0.0173` $\to$ D3 `-0.0713` $\to$ D5 `-0.0540` (`D3−D1 = -0.0540`). | **Độ nhạy visual phụ thuộc corpus huấn luyện:** LLaVA khai thác visual value khi tăng tầng; ShareGPT thuần text lại giảm $\tau$ khi có visual values. |
| **Epoch 6e vs 20e (Depth 5)**<br>([dflash20e_vs_6e/REPORT.md](file:///home/hust/Phuc/VDFlash/markdown/Baocao_26_8_26/dflash20e_vs_6e_report_2026-08-26/REPORT.md)) | MVBench (`N=500`, cùng GPU `cuda:0`) & VDC50 (`N=50`, khác GPU) | Trên MVBench: Lossless `99.8%`, Acc `58.2%` không đổi, nhưng $\tau$ giảm ở 20e: LLaVA `2.248 → 1.951` (ESR `1.093 → 1.041`), ShareGPT `2.495 → 2.292`. | Train kéo dài 20 epoch trên 5-layer không cải thiện tốc độ suy luận trên MVBench (có dấu hiệu overfit nhẹ vào token distribution cũ). |

![Figure 11 — Hypothesis Tests E5, H2.1/H3.1 and Epoch 6e vs 20e](figures/fig11_hypotheses_e5_h21_epoch.png)

> **Hình 11.** *Trực quan hóa Bảng 1.3 (các kiểm chứng giả thuyết cốt lõi Nhóm 1): (a) Thí nghiệm `E5` (`n=33`): visual rows thực và zeroed tạo Attention Mass giống hệt nhau (`0.869`), nhưng Acceptance vẫn khác biệt có ý nghĩa (`Δ = -0.350*`), chứng minh cơ chế không nằm thuần ở trọng số attention; (b) `E7-DFlash H2.1`: framing câu trả lời (`Answer-Hint`) nâng acceptance lên hẳn và khử sụt giảm `Del−Full` (`Interaction = +0.096*`), trong khi `H3.1` (cắt muộn vs sớm) không có ý nghĩa; (c) Trên MVBench (`N=500`, cùng GPU `cuda:0`), train `20e` tụt cả $\tau$ và `DSR` so với `6e` dù độ chính xác `58.2%` bất biến.* ([PDF Vector](figures/fig11_hypotheses_e5_h21_epoch.pdf))

> [!WARNING]
> **Các artifact Tier 3 được loại khỏi bằng chứng chính:** (1) Lần chạy DFlash tháng 8 (`REPORT_FINAL.md`) dùng `allow_out_of_tolerance` và ghi nhận `413` decode mismatches (`INCOMPLETE DIAGNOSTIC`); (2) VDC50 trong báo cáo `6e vs 20e` chạy khác GPU (`cuda:0` vs `cuda:1`), target hash đổi 48/50 mẫu; (3) Checkpoint local `MSD-3B` Depth 3 & 5 ([BAO_CAO_SO_SANH_DEPTH_3_VS_DEPTH_5.md](file:///home/hust/Phuc/VDFlash/markdown/6_10_26/BAO_CAO_SO_SANH_DEPTH_3_VS_DEPTH_5.md)) cho $\tau \approx 0.00\text{–}0.38$ do **lỗi căn chỉnh nhãn 0-shift** khi huấn luyện.

---

## CHƯƠNG 2 — Nhóm 2: Ma Trận Visual Budget, Layer Selection & Attention Dilution trên DFlash và DSpark

*(Phạm vi thời gian: Cuối Tháng 10/2026 – Đầu Tháng 11/2026)*

### 2.1. Chiến dịch 5 Cấu hình DFlash 3-Layer trên H200 (`6.000` cases, VDC50)

Để giải đáp liệu vị trí tầng Target trích xuất (`feature fusion layers`) có quyết định mức độ phụ thuộc vào visual hay không, chiến dịch H200 đã quét toàn bộ **5 cấu hình DFlash 3-layer** (Phase 2 LLaVA-68K, step 6375) $\times$ **4 visual budgets** (`400, 3K, 13K, 25K`) $\times$ **6 điều kiện** (`full, zero, cut, retained_75, retained_50, retained_25`) trên `VDC50` ([tong_hop_so_sanh_4_config_dflash.md](file:///home/hust/Phuc/VDFlash/markdown/Baocao_DFlash_4Config_20261029/tong_hop_so_sanh_4_config_dflash.md), [01_visual_budget_retention.md](file:///home/hust/Phuc/VDFlash/markdown/6_11_26/01_visual_budget_retention.md)).

| Cấu hình (`layers`) | Budget | $\tau_{\text{eff}}$ (`full`) | $\tau_{\text{eff}}$ (`cut`) | $\tau_{\text{eff}}$ (`zero`) | $\tau_{\text{eff}}$ (`ret25`) | $\Delta\tau$ (`cut − full`) [95% CI] | $\Delta\tau$ (`zero − full`) [95% CI] | Kết luận theo vùng budget |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`high_only`**<br>`[26, 28, 30, 32, 34]` | 400<br>3K<br>13K<br>25K | 2.538<br>2.426<br>2.250<br>2.262 | 2.480<br>2.333<br>2.209<br>2.256 | 2.485<br>2.337<br>2.181<br>2.154 | 2.566<br>2.382<br>2.287<br>**2.318** | -0.057 `[-0.174, +0.052]`<br>**-0.092** `[-0.164, -0.021]`<br>-0.040 `[-0.098, +0.017]`<br>-0.006 `[-0.070, +0.058]` | -0.053 `[-0.160, +0.054]`<br>**-0.088** `[-0.158, -0.019]`<br>**-0.069** `[-0.126, -0.012]`<br>**-0.108** `[-0.170, -0.046]` | 3K cần visual;<br>25K `cut ≈ full`, `zero` tệ nhất. |
| **`middle_high`**<br>`[17, 19, 25, 33, 34]` | 400<br>3K<br>13K<br>25K | 2.508<br>2.407<br>2.242<br>2.209 | 2.413<br>2.342<br>2.240<br>2.229 | 2.457<br>2.315<br>2.181<br>2.183 | 2.469<br>2.391<br>2.231<br>**2.271** | **-0.096** `[-0.174, -0.016]`<br>**-0.065** `[-0.126, -0.003]`<br>-0.002 `[-0.062, +0.057]`<br>+0.020 `[-0.046, +0.088]` | -0.051 `[-0.141, +0.038]`<br>**-0.092** `[-0.155, -0.029]`<br>**-0.061** `[-0.117, -0.006]`<br>-0.027 `[-0.086, +0.032]` | 400–3K cần visual;<br>13K–25K bão hòa, `ret25` tăng. |
| **`middle_high_2`**<br>`[17, 28, 30, 32, 34]` | 400<br>3K<br>13K<br>25K | 2.532<br>2.382<br>2.222<br>2.180 | 2.470<br>2.372<br>2.212<br>**2.295** | 2.484<br>2.340<br>2.183<br>2.182 | 2.493<br>**2.421**<br>**2.277**<br>**2.275** | -0.062 `[-0.144, +0.021]`<br>-0.010 `[-0.071, +0.052]`<br>-0.010 `[-0.062, +0.042]`<br>**+0.115** `[+0.037, +0.194]` | -0.048 `[-0.133, +0.038]`<br>-0.042 `[-0.106, +0.021]`<br>-0.039 `[-0.098, +0.019]`<br>+0.002 `[-0.061, +0.063]` | **Nhạy quá tải 25K nhất:**<br>`cut` vượt `full` `+0.115` có ý nghĩa! |
| **`shallow_high`**<br>`[1, 28, 30, 32, 34]` | 400<br>3K<br>13K<br>25K | 2.491<br>2.430<br>2.213<br>2.211 | 2.449<br>2.309<br>2.245<br>2.229 | 2.418<br>2.300<br>2.167<br>2.121 | 2.482<br>2.402<br>2.240<br>**2.294** | -0.042 `[-0.134, +0.052]`<br>**-0.121** `[-0.187, -0.054]`<br>+0.033 `[-0.034, +0.103]`<br>+0.018 `[-0.046, +0.081]` | -0.073 `[-0.160, +0.012]`<br>**-0.130** `[-0.198, -0.065]`<br>-0.046 `[-0.096, +0.007]`<br>**-0.090** `[-0.147, -0.033]` | **Phụ thuộc visual ở 3K mạnh nhất** (`-0.121`); `zero` ở 25K thấp kỷ lục (`2.121`). |
| **`balanced`**<br>`[1, 9, 17, 25, 33]` | 400<br>3K<br>13K<br>25K | 2.464<br>2.412<br>2.245<br>2.259 | 2.457<br>2.311<br>2.232<br>2.279 | 2.406<br>2.321<br>2.180<br>2.164 | 2.447<br>2.371<br>2.273<br>**2.287** | -0.007 `[-0.058, +0.052]`<br>**-0.101** `[-0.146, -0.055]`<br>-0.013 `[-0.058, +0.034]`<br>+0.020 `[-0.027, +0.065]` | **-0.058** `[-0.102, -0.012]`<br>**-0.091** `[-0.151, -0.023]`<br>**-0.065** `[-0.107, -0.021]`<br>**-0.095** `[-0.133, -0.057]` | Cân bằng & ổn định nhất ở `full` (`2.259` @25K); `ret50/75` đạt `2.298–2.299`. |

> [!NOTE]
> **Lưu ý kiểm định output contract (theo [09_attention_output_contract.md](file:///home/hust/Phuc/VDFlash/markdown/6_11_26/09_attention_output_contract.md)):** Trong báo cáo gốc của chiến dịch 5 cấu hình, các chỉ số `BLEU / ROUGE-L` trung bình gần với Target, nhưng tỷ lệ **exact output match** chỉ đạt `0%–22%` (`0%–2%` tại 25K), do đó chiến dịch này chứng minh **acceptance sensitivity**, chưa phải bằng chứng về tốc độ hay tính lossless tuyệt đối (vấn đề 1-ULP `bf16` parity được giải mã ở Nhóm 5).

![Figure 3 — DFlash 5-Config Phase Shift and Attention Density Dilution](figures/fig3_dflash_5config_density.png)

> **Hình 3.** *(a) Ma trận hiệu ứng $\Delta\tau_{\text{eff}}(\text{Cut}-\text{Full})$ qua 5 cấu hình $\times$ 4 budgets trên H200 (`6.000` cases); (b) Đường cong Retention ở 25K cho thấy 100% `Full` trũng xuống và đỉnh trượt sang `25%–75%`; (c) Hệ phân cấp mật độ 3 bậc ($\text{GenText} \gg \text{Question} \gg \text{Visual}$) và sự pha loãng $18.8\times$ ở 25K.* ([PDF Vector](figures/fig3_dflash_5config_density.pdf))

---

### 2.2. Hệ phân cấp Mật độ Chú ý 3 bậc & Hiện tượng Attention Dilution

Đo lường ma trận Softmax bên trong 3 tầng Draft của DFlash (`balanced` tại `400 → 25K`) cho thấy một quy luật cấu trúc nhất quán:

$$\text{Density}_{\text{GenText}} \ (10^{-2}) \quad \gg \quad \text{Density}_{\text{Question}} \ (10^{-3}) \quad \gg \quad \text{Density}_{\text{Visual}} \ (10^{-4} \to 10^{-5})$$

| Nhóm Key trong Draft Context | Mật độ ở `400` (`balanced`) | Mật độ ở `25K` (`balanced`) | Mass % ở `25K` | Biến thiên từ `400 → 25K` |
| :--- | :---: | :---: | :---: | :--- |
| **Generated Text** (các token vừa sinh) | $1.27 \times 10^{-2}$ | **$3.53 \times 10^{-2}$** | $23.4\%$ | Cao gấp **$1.835,7\times$** mỗi token visual tại 25K! |
| **Question Text** (câu hỏi prompt) | $8.08 \times 10^{-4}$ | $1.44 \times 10^{-3}$ | $16.1\%$ | Cao gấp **$74.7\times$** mỗi token visual tại 25K. |
| **Visual Tokens** | $3.60 \times 10^{-4}$ | **$1.92 \times 10^{-5}$** | $47.9\%$ | Số token tăng **$62.5\times$**, mật độ/token giảm **$18.8\times$**; Entropy chuẩn hóa $H_{\text{norm}}$ tăng từ `0.449 → 0.543` (`0.602` ở `middle_high_2` 13K). |

---

### 2.3. Các bằng chứng cực hạn về vai trò $H[T]$ vs $H[V]$

1. **DFlash 1-Layer (Depth 1, 98M params) trên Long Video 25K (`VDC-15`, A100)** ([Báo cáo 15](file:///home/hust/Phuc/VDFlash/markdown/Visualcut_retention_report/raw_reports/15_DFlash_Depth1_LongVideo_25K_Evaluation.md)):
   * Hoàn toàn **không bị sụp đổ baseline** như MSD 1-layer: $\tau_{\text{Full}} = 1.9180 \pm 0.1287$.
   * **Visual Cut vượt trội có ý nghĩa thống kê:** $\tau_{\text{Cut}} = 1.9617 \pm 0.1206$ ($\Delta\tau = +0.0437$, $+2.28\%$, paired $t=2.460$, **$p = 0.0275 < 0.05$**, $11/15$ video tăng hoặc giữ nguyên), tốc độ tăng $0.92\times \to 0.97\times$.
2. **DSpark Phase 1 (ShareGPT-68K Text-Only) trên Ma trận VDC-15 (`60` pairs, A100)** ([Báo cáo 16](file:///home/hust/Phuc/VDFlash/markdown/Visualcut_retention_report/raw_reports/16_DSpark_Phase1_ShareGPT68K_Matrix_Evaluation.md)):
   * Một drafter **chưa từng học dữ liệu ảnh/video** đạt $\tau_{\text{Full}} = 1.5037$ và $\tau_{\text{Cut}} = 1.4852$ (giữ **$98.77\%$** hiệu năng); tại các mốc `400` ($p=0.993$), `3K` ($p=0.458$), `13K` ($p=0.611$) khác biệt hoàn toàn không có ý nghĩa thống kê, chứng minh thông tin thị giác đi vào Drafter chủ yếu qua **Target Text States $H[T]$**.
3. **Text Suffix Pruning sau Visual Cut (`23/10`, 500 runs — Tier 3 lưu ý rounded)** ([REPORT_TEXT_CUT_ZERO_VISUAL_VDC.md](file:///home/hust/Phuc/VDFlash/markdown/23_10_26/REPORT_TEXT_CUT_ZERO_VISUAL_VDC.md)):
   * Khi Visual = 0% và cắt dần Text từ trái qua phải (`100% → 75% → 50% → 25% → 1 token`), `MSD-7B` tụt đơn điệu mạnh (`3.63 → 2.17`, mất $40.2\%$), còn `DFlash` chỉ giảm $2.7\%$ (`2.17 → 2.11`) nhờ neo điều kiện vào vector hidden cuối $h_0$ của Target.

### 2.4. DFlash Depth-3 Prefix Retention trên VideoChair & VidHalluc (`13/10/2026`, `800` runs)

Trước chiến dịch H200 và `vdflash_fa`, một đợt đo trung gian trên `VideoChair` (`N=100`, trung bình `911.4` visual tokens) và `VidHalluc` (`N=100`, trung bình `1,619.6` visual tokens) với DFlash Depth-3 ([`results/dflash_eval_20261013/`](file:///home/hust/Phuc/VDFlash/results/dflash_eval_20261013)) ghi nhận hành vi phản hồi theo retention trên hai kiểu tác vụ khác nhau:

| Dataset (100 mẫu $\times$ 4 mức) | Mức Retention | Visual Tokens TB | $\tau_{\text{eff}}$ | Decode Speedup | E2E Speedup | Exact Lossless (%) | Nhận xét |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **VideoChair** *(Long Caption)* | `100% / 50% / 25% / 0%` | `911.4 / 455.7 / 227.8 / 0.0` | `2.415 → 2.412 → 2.378 → 2.266` | `1.779× → 1.756× → 1.752× → 1.686×` | `1.491× → 1.478× → 1.475× → 1.441×` | `46.0%` *(cả 4 mức)* | Trên caption dài ở ~1K vis tok, `100%–50%` giữ đỉnh; cắt sạch `0%` giảm `-0.149` $\tau$. |
| **VidHalluc** *(Short QA)* | `100% / 50% / 25% / 0%` | `1,619.6 / 809.8 / 404.9 / 0.0` | `1.945 → 1.957 → 1.960 → 1.965` | `1.555× → 1.575× → 1.602× → 1.601×` | `1.086× → 1.084× → 1.089× → 1.088×` | `93.0%` *(cả 4 mức)* | Trên câu hỏi ngắn QA, `25%` và `0%` nhỉnh nhẹ về $\tau$ và Decode Speedup. |

![Figure 12 — HT Sufficiency & Multi-Task 13/10 Retention](figures/fig12_ht_evidence_and_oct13.png)

> **Hình 12.** *Trực quan hóa §2.3 & Bảng 2.4: (a) Chứng cứ cực hạn về sự đủ của $H[T]$ — `DFlash Depth-1` ở 25K thậm chí tăng $\tau$ nhẹ khi `Cut-0%` (`1.918 → 1.962, p=0.028*`), còn `DSpark Phase 1` (thuần text ShareGPT-68K) giữ trung bình `98.77%` hiệu năng qua cả 4 budgets; (b) Tỉa dần hậu tố văn bản sau khi đã cắt sạch `0%` visual (`23/10, VDC-50`): `DFlash-3B` giữ ổn định `2.17 → 2.11` ngay cả khi chỉ giữ `1` token cuối trong khi `MSD-7B` tụt mạnh `3.63 → 2.17`; (c) Thí nghiệm `13/10` (`N=100` mỗi bộ) cho thấy tách biệt theo tác vụ: Long Caption (`VideoChair`) sụt `-0.149` $\tau$ ở `0%` trong khi Short QA (`VidHalluc`) bất biến.* ([PDF Vector](figures/fig12_ht_evidence_and_oct13.pdf))

---

## CHƯƠNG 3 — Nhóm 3: Giải Mã Cơ Chế Nội Tại — Replay, First-Rejection Hazard, Token Grounding & Text-State Causal Intervention

*(Phạm vi thời gian: Đầu Tháng 11/2026 – 12/11/2026)*

Nhóm thực nghiệm này chuyển từ quan sát vĩ mô sang **mổ xẻ cơ chế nhân quả** bằng fixed-trajectory replay, đối chứng matched-stratum, phân tích attention L18 và can thiệp trực tiếp trên tensor hidden states.

### 3.1. Distribution Replay (`200` pairs) & First-Rejection Hazard (`17.089` blocks)

Trên đúng cùng target greedy trajectory, anchors và mask layout (`DFlash 3-layer balanced`, `50` video $\times$ `4` budgets, **`264.773` vị trí**, [02_distribution_replay.md](file:///home/hust/Phuc/VDFlash/markdown/6_11_26/02_distribution_replay.md), [03_prefix_first_rejection.md](file:///home/hust/Phuc/VDFlash/markdown/6_11_26/03_prefix_first_rejection.md), [Báo cáo 14](file:///home/hust/Phuc/VDFlash/markdown/Visualcut_retention_report/raw_reports/14_Visual_Recall_Analysis.md)):

| Budget | Full-Vocab JSD (bits) | Top-1 Đổi (%) | Full vs Cut Hit@1 (%) | $\Delta$ Hit@1 (pp) | Prefix Full vs Cut | $\Delta$ Prefix `[95% CI]` |
|---:|---:|---:|---:|---:|---:|---:|
| **400** | `0.0526` `[0.045, 0.062]` | `24.0%` | `21.97` vs `21.23` | `-0.74` `[-1.05, -0.45]` | `1.574` vs `1.506` | **`-0.068`** `[-0.095, -0.039]` |
| **3K** | `0.0766` `[0.071, 0.082]` | `33.7%` | `19.73` vs `19.24` | `-0.49` `[-0.71, -0.27]` | `1.376` vs `1.315` | **`-0.061`** `[-0.085, -0.037]` |
| **13K** | `0.1187` `[0.112, 0.125]` | `43.0%` | `18.81` vs `18.87` | `+0.06` `[-0.30, +0.44]` | `1.273` vs `1.260` | `-0.012` `[-0.058, +0.048]` |
| **25K** | **`0.1522`** `[0.145, 0.159]` | **`49.6%`** | `18.31` vs `19.02` | **`+0.71`** `[+0.36, +1.06]` | `1.218` vs `1.263` | **`+0.045`** `[+0.011, +0.081]` |

* **Phát hiện 1 — Nút thắt Slot 1–2 & Draft Recall@K:** Trong **`17.998` vòng Full không kết thúc**, có **`0` vòng** ăn trọn `15/15` token; $>75\%$ các block bị từ chối ngay tại **Slot 1 hoặc Slot 2**. Tuy nhiên, phân tích **Draft Proposal Recall@K** cho thấy ở **Slot 1**, target token nằm trong **Top-1 là `66.2%`, Top-2 là `79.8%`, và Top-5 tới `90.1%`** (Cut giữ gần nguyên: R@1 `65.0%`, R@2 `78.7%`, R@5 `89.2%`). Đây chính là cơ sở lý thuyết giải thích vì sao **Tree Verification** tăng $\tau$ vọt lên!
* **Phát hiện 2 — Target L18 Attention không có "1–5% Hotspot" (Pareto Diffuse):** Đo trên 1.200 mẫu Target Layer 18, Top 1% visual tokens chỉ gom **`2.48%`** mass, Top 10% chỉ gom **`18.66%`** mass, Top 50% gom `66.52%`. Do không có nhóm nhỏ hotspot chi phối, các thuật toán tỉa 1–5% attention mất phần lớn thông tin trong khi tốn chi phí chọn.
* **Phát hiện 3 — Đảo chiều Recall@K ở 25K:** Tại `25.000` tokens, `Cut` vượt `Full` cả ở R@1 (`19.25% vs 18.58%`, `+0.67 pp`), R@2 (`28.47% vs 27.63%`, `+0.84 pp`) và R@5 (`42.48% vs 42.03%`, `+0.45 pp`).

![Figure 4 — Mechanism Decomposition: Recall@K, L18 Grounding, and Text-State Causal Intervention](figures/fig4_mechanism_decomposition.png)

> **Hình 4.** *Giải mã cơ chế nội tại: (a) Tỷ lệ Target Token nằm trong Top-K ứng viên của Drafter theo từng Slot (`Slot 1 R@5 = 90.1%`); (b) Phân tích định lượng Target L18 Attention (`1.200` tokens) cho thấy `Cut` thắng `Full` cả ở Heavy Visual (`+7.2%`) lẫn Content Words (`+17.7%`); (c) Can thiệp nhân quả Text-State `G/A/N` xác nhận $H[T]$ là kênh truyền tải thị giác chủ đạo.* ([PDF Vector](figures/fig4_mechanism_decomposition.pdf))

---

### 3.2. Token-Level Grounding Audit: Bác bỏ ngộ nhận Lexical Proxy & Định lượng qua Target L18 Attention

1. **Token-ID $\times$ Slot Matched Control (`24` videos, `2.127` blocks, [04_token_matched_control.md](file:///home/hust/Phuc/VDFlash/markdown/6_11_26/04_token_matched_control.md)):**
   * Phân tích lexical risk-set ban đầu ở 3K cho tương tác `Cut−Full` trên từ trùng reference caption là `+3.56 pp` `[+0.92, +6.08]`. Tuy nhiên, khi khống chế chặt theo **`Token ID × Slot`** (`20` strata common support, `188` positions), điểm ước lượng đổi sang `-9.46 pp` với CI **`[-18.73, +0.70]` chứa `0`**, bác bỏ kết luận vội rằng lexical overlap chứng minh grounding failure.
2. **Định lượng Khách quan qua Target Attention Layer 18 & Semantic Audit (`1.200` tokens, [Báo cáo 17](file:///home/hust/Phuc/VDFlash/markdown/Visualcut_retention_report/raw_reports/17_Comprehensive_Token_Level_Visual_Grounding_Analysis.md)):**
   * Xác lập phân vị Attention L18 ($m^* = 18$): $p_{50}=1.1124$, $p_{75}=1.5054$ (Heavy), $p_{90}=1.9700$ (Ultra).
   * Trên **Top 25% Heavy Visual (`> p75`, $N=300$)**, nhánh **`Cut` đạt Pass Rate `67.00%` vs `Full` `60.67%` (`+6.33%`, 95% CI `[+1.33%, +11.00%]`)**.
   * Bóc tách ngữ nghĩa thực từ (**Content Words**, chiếm `53%`, toàn bộ là từ thị giác cụ thể như `'dirt bike'`, `'butterfly stroke'`, `'hammer'`, `'swimmer'`): **`Cut` đạt `58.3%` vs `Full` `40.6%` (`+17.7%`)**.
   * `47%` còn lại trong nhóm Heavy L18 là hư từ (`'a'`, `'In'`, `'with'`) do cơ chế **Pre-nominal Visual Anchoring** (Target nhìn trước video ở vị trí tiền danh từ để chuẩn bị cho danh từ sắp sinh).

![Figure 13 — 200-Pair Replay JSD and Token-ID x Slot Matched Control](figures/fig13_replay_and_matched_control.png)

> **Hình 13.** *Trực quan hóa Bảng 3.1 & §3.2: (a) Trên `200` cặp replay ghép cặp theo từng budget, phân kỳ `JSD(Full || Cut-0%)` tăng đơn điệu theo độ dài video (`0.0526 → 0.1522`), nhưng `Δ Accepted Prefix (Cut − Full)` đảo dấu từ âm nhẹ ở `400–3K` (`-0.068 / -0.061`) sang dương có ý nghĩa ở `25K` (`+0.045*`); (b) Phân biệt ngộ nhận từ vựng: `Lexical Risk-Set` chưa kiểm soát cho hiệu ứng `+3.11 → +5.52 pp`, nhưng khi khống chế chặt theo `Token-ID × Slot` (`N=24`, 20 strata), tương tác đảo về `-9.46 [-18.73, +0.70] pp` — chứng minh **vị trí slot mới là yếu tố chi phối**, không phải lớp từ vựng.* ([PDF Vector](figures/fig13_replay_and_matched_control.pdf))

---

### 3.3. Can thiệp Nhân quả Text-State ($G / A / N \times \text{Full / Cut}$) + Matched-Path Audit (`09/11/2026`)

Thiết kế 6 nhánh đối chứng trên **cohort 12 video 3K** (`1.053` eligible blocks/source, [05_textstate_intervention.md](file:///home/hust/Phuc/VDFlash/markdown/6_11_26/05_textstate_intervention.md)):
- **`G` (Gold Target):** Target xem video thật $\to$ cấp $H_G[T]$ và $H_G[V]$.
- **`A` (Ablated Target):** Teacher-forced forward phụ với **zero video embeddings** sau merger $\to$ cấp $H_A[T]$, nhưng nhánh `Full` vẫn được ghép đầy đủ $H_G[V]$ chuẩn!
- **`N` (Noise Control):** $H_G[T]$ cộng nhiễu Gaussian khớp chuẩn L2 của $H_A - H_G$.

| Nguồn Text States | $\tau$ (`Full` có $H_G[V]$) | $\tau$ (`Cut` bỏ $H_G[V]$) | $B_S = \text{Full} - \text{Cut}$ | Kết quả Matched-Path Audit (09/11/2026) & Contrasts |
| :--- | :---: | :---: | :---: | :--- |
| **`G`** *(Target bình thường)* | **`1.390`** | **`1.317`** | `+0.073` | • **Audit chuẩn hóa 4/4 mẫu:** Sai số `pre-visual = 0.000000`, `no-op = 0.000000`, `suffix leak = 0.000000` (sửa triệt để sai lệch codepath cũ `cached vs full forward`). |
| **`A`** *(Target mất video)* | **`0.939`** (`-32.4%`) | **`0.899`** (`-31.7%`) | `+0.040` | • **Primary Interaction:** $I = B_A - B_G = -0.0331$ `[-0.0799, +0.0215]` (không đạt ngưỡng $+0.05$; sự có mặt của $H_G[V]$ không cứu được khi $H[T]$ mất video!). |
| **`N`** *(L2 Noise Control)* | `1.310` | `1.181` | `+0.129` | • **Noise Contrast:** $J = B_A - B_N = -0.0889$ `[-0.1435, -0.0313]` (mất video khác nhiễu L2 thông thường). |

*Lưu ý kiểm chứng phụ Text Consistency (`H-C`, free-running rollout `14/10`, [detailed_report](file:///home/hust/Phuc/VDFlash/markdown/Baocao_15_10_26/hypothesis_text_consistency_visual_context/report.md)):* Trên 10 prefix cố định, Cut làm đổi `39.7%` proposal, nhưng automated coherence judge bị **floor effect (tất cả 1/5)**, nên kết luận `H-C` giữ trạng thái inconclusive.

---

## CHƯƠNG 4 — Nhóm 4: Chọn Ngữ Cảnh Động (Verify-Attention M0–M5, Block Router) & Giải Phẫu Nút Thắt SDPA

*(Phạm vi thời gian: 19/10/2026 – 21/11/2026)*

### 4.1. Target Verify-Attention Context Selection (`M0–M5`) trên Video-DFlash

*Nền lý thuyết (tóm tắt ngắn từ [PHASE_A_MASTER.md](file:///home/hust/Phuc/VDFlash/markdown/PHASE_A_MASTER.md)):* Trong bối cảnh tối ưu attention cho DFlash, bộ khung lý thuyết đề xuất tận dụng các ma trận Q/K đã tính ở bước Target Verify để chọn Top-$B$ KV context cho vòng draft tiếp theo tại **Retrieval Core Layer 18**, đối chiếu 5 bộ chọn: `M0` (FastKV single-Q), `M1` (DFlash-MQ max-pool qua accepted prefix), `M2` (SnapKV 1D-AvgPool $k=7$), `M3` (RocketKV 1D-MaxPool $k=7$), và `M5` (Deep Sink Layer 35).

Khi đưa vào thực nghiệm trực tiếp trên **Video-DFlash (`VDC`, `Qwen2.5-VL-3B` Depth 3, [bao_cao_context_selection_visual_dflash.md](file:///home/hust/Phuc/VDFlash/markdown/19_10_26/bao_cao_context_selection_visual_dflash.md))**:

| Lượt thử nghiệm | Cấu hình & Budget | Kết quả $\Delta\tau_{\text{eff}}$ vs Dense `[95% CI]` | E2E Speedup ghép cặp `[95% CI]` | Kết luận thực nghiệm |
| :--- | :--- | :--- | :--- | :--- |
| **Screen 1 (`N=50`)** | 8 frames (`~270` tok), `B=128` (`42.8%` kept) | M0: `+0.027 [-0.015, +0.072]`<br>M1: `+0.012 [-0.031, +0.058]`<br>M2/M3/M5: `-0.018` đến `-0.025` | M0: `1.002× [0.986, 1.018]`<br>M1: `0.994× [0.978, 1.011]`<br>M2/M3/M5: `0.982×–0.986×` | Scoring + top-k tốn **`7.62–8.33 ms/decode`**; không nhánh nào vượt dense rõ rệt. |
| **Sweep 2 (`N=20`)** | 88 frames (`2,243–2,683` tok, `~2.5K`), `B=512` (`20.1%` KV) | M2: **`-0.046`** `[-0.086, -0.006]`<br>M0/M1/M3: `-0.051` đến `-0.068` | M2: `1.0115× [1.0036, 1.0199]`<br>M5: `1.0143× [0.9998, 1.0288]` | Trade-off: M2 tăng tốc rất nhẹ ở `B=512` nhưng phải đánh đổi giảm $\tau$ có ý nghĩa. |
| **Sweep 2 (`N=20`)** | `~2.5K`, `B=1024` (`40.2%`) & `B=2048` (`80.4%`) | Từ `-0.024` đến `+0.016` (mọi CI chứa 0) | `0.9867×` đến `1.0063×` (mọi CI chứa/dưới 1) | Không có phương pháp nào thắng đồng thời acceptance và E2E speedup. |
| **High-context Preflight** | `13K` calibration (`96` frames, `12,096` vis tok) | — | — | **OOM tại Target Vision SDPA** trước khi decode (cần thêm 4.36 GiB); `25K` chưa chạy. |

### 4.2. Adaptive Block-Level Retention Router (`0 / 10 / 25 / 50 / 100%`)

Thử nghiệm kiểm chứng giả thuyết liệu một MLP classifier nhẹ chạy trước mỗi block có thể chọn tỷ lệ giữ visual tối ưu ($r^* = \arg\max_r [L_r - \lambda \Delta C_r]$) vượt qua retention tĩnh không ([adaptive_visual_retention.md](file:///home/hust/Phuc/VDFlash/markdown/DFlash_Visual10_SelfDistillation_20261103/adaptive_visual_retention.md), [router_200epochs.report.json](file:///home/hust/Phuc/VDFlash/results/adaptive_retention_collection_20261120/router_200epochs.report.json)):

* **Dư địa Oracle lý thuyết (offline `200` pairs, `17.089` blocks, `0% vs 100%`):** Khi biết trước kết quả cả hai nhánh, Oracle đạt lợi ích `+0.081` (`400`), `+0.119` (`3K`), `+0.183` (`13K`), `+0.193` (`25K`) so với mức tĩnh tốt nhất.
* **Thực nghiệm MLP Router (50 videos chia `30/10/10`, `8.942` blocks đủ 15 slots ở `3K` & `25K`, `λ = 0.02006`):**
  * **Utility tổng hợp (test, video-balanced):** Static Validation-Selected = **`1.276`** vs Adaptive MLP Router = **`1.246`** (tại 3K: `1.312 vs 1.250`; tại 25K: `1.234 vs 1.235`) — chỉ ngang random cùng tỷ lệ chọn (`1.245`) vì router gần như chỉ dự đoán `0%`.

### 4.3. Giải phẫu Nút thắt Hệ thống dưới `SDPA` (DSpark A100 & DFlash RTX 3090)

Tại sao dù giữ $\tau_{\text{eff}} \approx 1.83\text{–}2.30$ ở **25K tokens**, cả DSpark lẫn DFlash dưới `SDPA` đều **chậm hơn Autoregressive (`0.725×–0.902×` E2E)**?

| Hệ thống / GPU | Budget | Điều kiện | $\tau_{\text{eff}}$ | Decode Speedup | E2E Speedup | Nguyên nhân nút thắt thực tế |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **DSpark `balanced` (A100, `N=15`)** | 3K<br>25K | `Ret25%`<br>`Full / Cut / Ret25` | `2.066`<br>`1.883 / 1.829 / 1.902` | **`1.478×`**<br>**`0.787× / 0.821× / 0.853×`** | **`1.424×`**<br>**`0.857× / 0.883× / 0.902×`** | Chi phí nạp & verify trên KV cache 25K đè bẹp lợi ích $\tau \approx 1.9$. |
| **DFlash `Base_16` / `F0` (3090, `N=25`)** | 25K (SDPA) | `F0_Normal (100%)`<br>`Base_16 (10%)` | `2.201`<br>`2.317` | `~0.38×–0.40×`<br>(Verify `5.48s` / `5.42s`) | **`0.736×`** (`13.26s`)<br>**`0.747×`** (`13.27s`) | **Target Verifier (`Q=16`) dưới `SDPA`** phải materialize 4D causal mask + `repeat_kv` $8\times$ (`2 → 16` heads) trên 25K KV $\Rightarrow$ **`95.9–100.7 ms/vòng`** (gấp **$5.3\times$** bước AR `18.2 ms`), trong khi Draft Forward chỉ mất `0.14s`! |

![Figure 5 — Negative Results and SDPA System Bottleneck](figures/fig5_negative_results_and_bottleneck.png)

> **Hình 5.** *Các hướng âm tính và nút thắt hệ thống: (a) Verify-Attention `M0–M5` quanh ngưỡng 1.0x với chi phí scoring; (b) Block-level MLP Router thua Retention tĩnh (`1.246 vs 1.276`); (c) Giải phẫu độ trễ 25K cho thấy `SDPA Verify` (`5.42–5.48s`) kéo E2E xuống `0.75×` trước khi được `vdflash_fa` giải phóng lên `1.08×`.* ([PDF Vector](figures/fig5_negative_results_and_bottleneck.pdf))

---

## CHƯƠNG 5 — Nhóm 5: Tiền-Method — Visual-10% Self-Distillation, Tree Verification & Đột Phá `vdflash_fa`

*(Phạm vi thời gian: 03/11/2026 – 22/11/2026)*

### 5.1. Visual-10% Self-Distillation (`S-Distill`, `900` mẫu tự do + `100` replay pairs)

Từ các insight Nhóm 2–3, đề xuất [`S-Distill`](file:///home/hust/Phuc/VDFlash/markdown/DFlash_Visual10_SelfDistillation_20261103/bao_cao_danh_gia_visual10_selfdistillation.md) (`visual10-1593-b200-batch4-accumfix-latest`) khởi tạo từ `F0` (3-layer `[1,9,17,25,33]`), chỉ giữ **10% visual tokens** bằng `temporal_spatial` và fine-tune nhẹ **148 optimizer steps** (`1,593` mẫu trên 4$\times$B200) với hàm loss hai nguồn **`dual = Target CE + 0.5 × KL(Full-DFlash)`**:

#### Bảng 5.1a — Kết quả VDC50 (`N=50`, 4 Budgets, cùng Target AR)
| Budget | `F0` (100%) | `S0` (10% chưa train) | `C0` (0% Cut) | **`S-Distill` (10% trained)** | $\Delta\tau$ (`S-Distill − S0`) | $\Delta\tau$ (`S-Distill − F0`) | Draft KV (`F0 → S-Distill`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **400** *(A4000)* | `2.534` | `2.483` (`-0.051*`) | `2.439` (`-0.095*`) | **`2.526`** | **`+0.043`** `[+0.001, +0.083]` | `-0.008` `[-0.048, +0.033]` *(non-inf)* | `1.68 → 0.63 MB` (`2.7×↓`) |
| **3K** *(A4000)* | `2.364` | `2.335` (`-0.029*`) | `2.283` (`-0.081*`) | **`2.402`** | **`+0.068`** `[+0.040, +0.095]` | **`+0.038`** `[+0.011, +0.067]` | `9.57 → 1.44 MB` (`6.6×↓`) |
| **13K** *(3090)* | `2.245` | `2.275` (`+0.030*`) | `2.172` (`-0.073*`) | **`2.290`** | `+0.015` `[-0.007, +0.037]` | **`+0.044`** `[+0.016, +0.072]` | `39.69 → 4.45 MB` (`8.9×↓`) |
| **25K** *(3090)* | `2.236` | `2.290` (`+0.055*`) | `2.213` (`-0.022`) | **`2.325`** | **`+0.035`** `[+0.006, +0.063]` | **`+0.090`** `[+0.051, +0.128]` | `72.83 → 7.77 MB` (**`9.4×↓`**) |

*(Ký hiệu `*` chỉ paired contrast với `F0` có 95% CI không chứa 0. Chi phí bộ chọn `temporal_spatial` sau đồng bộ CUDA chỉ mất **`0.64–2.73 ms`**.)*

#### Bảng 5.1b — Tổng quát hóa Held-Out & Bảo toàn Chất lượng (RTX A4000)
| Benchmark | $\tau_{\text{eff}}$ (`F0 / S0 / C0 / S-Distill`) | E2E Speedup (`S-Distill`) | Draft KV (`F0 → S-Distill`) | Chất lượng (AR vs cả 4 nhánh) |
| :--- | :---: | :---: | :---: | :--- |
| **VideoChair (`N=100`, 128 tok)** | `2.498 / 2.478 / 2.391 /` **`2.539`** | **`1.352×`** (nhanh nhất; Decode `1.566×`) | `5.19 → 0.98 MB` (`5.3×↓`) | ROUGE-L `0.1447` vs `0.1424`; GT-Obj Recall `0.1602` vs `0.1617` |
| **VidHalluc (`N=100`, 128 tok)** | `2.229 / 2.244 / 2.191 /` **`2.284`** | `1.038×` (Decode `1.187×`) | `4.73 → 0.69 MB` (`6.9×↓`) | Accuracy: **81.0%** (`AR = 81.0%`, y hệt 4 nhánh) |
| **MVBench (`N=500`, 64 tok)** | `1.583 / 1.686 / 1.706 / 1.677` | `0.993×` (vượt `F0` `+0.094` $\tau$) | `5.02 → 0.72 MB` (`7.0×↓`) | Accuracy: **64.2%** (`AR = 64.2%`, 100% parity) |

* **Kiểm định E4 (`N=50`):** Cấp lại 100% visual cho student (`S_distill_full`) giữ nguyên hiệu năng bằng `F0` (`-0.001` @400, `+0.010` @3K — không quên năng lực full-visual); tại 3K, `temporal_spatial` vượt `prefix` (`+0.0313 [+0.0022, +0.0588]`).
* **Giải mã cơ chế qua Replay (`3K` & `25K`, `138.571` vị trí):**
  * Giảm trực tiếp **First-Rejection Hazard tại Slot 1**: `33.4% → 30.8%` (`3K`) và `34.8% → 32.2%` (`25K`).
  * **Tại 25K:** `S-Distill` kéo JSD về gần `F0` giảm **`15.4%`** (`0.0755 → 0.0639` bits), thu hồi `+207` vị trí `F0` đúng mà `S0` mất, và thêm `+225` vị trí đúng mới (`Arm-Only`).
  * **Tại 3K:** `S-Distill` đẩy `target-hit@1` từ `0.2021 → 0.2114` (`+0.0093`) nhờ bổ sung **`+668` vị trí đúng mới** nơi `F0` sai.
* **Giải thích hiện tượng Greedy Parity (`14%–28%` trên caption dài):** Cả 4 nhánh (`F0/S0/C0/S-Distill`) đều cho cùng một tỷ lệ parity và cùng điểm phân kỳ (`token ~39–47`), bắt nguồn từ sai khác **1-ULP `bf16`** (`top-1` vs `top-2` chênh `0.0625`) của **Target Verifier khi cộng song song 16 tokens** so với AR 1 token — không phải do cắt visual hay distillation.

![Figure 6 — Visual-10% Self-Distillation Recovery and Replay Mechanism](figures/fig6_visual10_selfdistill_replay.png)

> **Hình 6.** *Visual-10% Self-Distillation: (a) Khôi phục vùng 400–3K và vượt `F0` có ý nghĩa tại 3K–25K trên VDC50; (b) Khái quát hóa tốt sang `VideoChair`, `VidHalluc`, `MVBench` cùng mức giảm $9.4\times$ Draft KV; (c) Replay chứng minh giảm Slot-1 hazard và kéo giảm 15.4% JSD ở 25K.* ([PDF Vector](figures/fig6_visual10_selfdistill_replay.pdf))

---

### 5.2. Training-Free (Nhóm A) & Light-Training (Nhóm B) trên FlashAttention (`vdflash_fa`)

Để phá vỡ cả hai nút thắt (**Slot 1–2** của Drafter và **4D-mask Verify** của Target), nghiên cứu [Training-Free & Light-Training trên `vdflash_fa`](file:///home/hust/Phuc/VDFlash/markdown/DFlash_Visual10_TrainingFree_LightTraining_20261122/bao_cao_thu_nghiem_cai_tien_training_free_va_light_training.md) tích hợp **PyTorch FlashAttention-2 + Split-KV GQA LSE merge** và đối đầu trực tiếp 2 nhóm giải pháp trên `N=25` video VDC50 (`3K` A4000 & `25K` RTX 3090):

| Nhánh / Chiến lược | Loại | $\tau_{\text{eff}}$ @3K | E2E (Decode) @3K | $\tau_{\text{eff}}$ @25K | E2E (Decode) @25K | Verify 25K (`SDPA → FA`) | Đánh giá kết luận |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `F0_Normal` (100% Vis, Linear-16) | Baseline | `2.360` | `1.356×` (`1.59×`) | `2.201` | `1.014×` (`1.07×`) | `5.48s → 1.77s` (`3.10×↓`) | Phá mốc `1.0×` nhờ `vdflash_fa`. |
| `Base_16` (V10%, Linear-16) | Baseline V10% | `2.424` | `1.384×` (`1.64×`) | `2.317` | `1.033×–1.037×` (`1.17–1.19×`) | `5.42s → 1.67s` (`3.24×↓`) | Vượt `F0` ở cả 3K & 25K. |
| `F0_DDTree_N12` (100% Vis, Tree-12) | Ablation Tree | `3.024` | `1.522×` (`1.95×`) | `2.747` | `1.056×` (`1.32×`) | `4.39s → 1.35s` (`3.25×↓`) | Tree giúp mạnh, nhưng vẫn kém V10% ở 25K. |
| **`TF3_ddtree_n12` (V10% + Tree-12)** | **Train-Free** | **`3.080`** | **`1.538×` (`1.99×`)** | **`2.916`** | **`1.077×` (`1.48×`)** | `4.20s → 1.28s` (`3.29×↓`) | **Dẫn đầu toàn diện (thắng 25/25 video vs `F0_Normal`)**, hiệp đồng V10%+Tree `+0.169` $\tau$ @25K! |
| `LT2_ddtree_n8` (`target_ce γ=3` + Tree-8) | Light-Train | `2.906` | `1.425×` (`1.88×`) | `2.816` | `1.073×` (`1.45×`) | `4.51s → 1.29s` (`3.48×↓`) | Hiệu quả cao, nhưng chưa vượt `TF3_ddtree_n12`. |
| `TF1_trunc6` / `TF1_conf` | Train-Free | `2.413 / 2.425` | `1.338×` (`1.63×`) | `2.289 / 2.250` | `1.043× / 1.041×` | Giảm `ver/r` ~1.5 ms | Rút ngắn verify xuống `4.6–5.9` tok giúp nhích nhẹ tốc độ. |
| `TF4_query_guided` | Train-Free | `2.382` | `1.306×` (`1.56×`) | `2.298` | `1.034×` (`1.17×`) | Không đổi | Không cải thiện $\tau$ so với `Base_16`. |
| **`TF2_refine` / `LT1_refine`** | **Train-Free / LT** | `2.233 / 2.327` | `1.223× / 1.241×` | `2.187 / 2.226` | `1.019× / 1.020×` | Tốn $1.7\times$ draft time | **Thất bại:** Pass 2 làm $\tau$ tụt `-0.09` đến `-0.19` và tăng trễ. |

* **Định luật Amdahl ở 25K (`max_new_tokens=128`):** Dù phần Decode của `TF3_ddtree_n12` đạt **`1.44×–1.48×`**, riêng **Target Prefill** (`~7.77s` trên `9.95s` AR, chiếm `78%`) khống chế trần E2E ở `~1.08–1.18×` cho câu trả lời 128 tokens (càng sinh dài hơn, E2E càng tiệm cận `1.48×`).

![Figure 7 — FlashAttention Breakthrough and Group A/B Pareto Frontier](figures/fig7_fa_breakthrough_and_ideas_pareto.png)

> **Hình 7.** *(a) Chuyển từ `SDPA` sang `vdflash_fa` cắt giảm `3.1–3.5×` thời gian Verify và đưa 100% nhánh 25K vượt `1.0× AR`; (b) Biên Pareto `τ_effective` vs Decode Speedup ở 25K khẳng định ưu thế tuyệt đối của Tree (`TF3_ddtree_n12`, `LT2_ddtree_n8`) và sự thất bại của Two-pass Refine; (c) Đối chứng trực tiếp 3K và 25K so với `F0_Normal`.* ([PDF Vector](figures/fig7_fa_breakthrough_and_ideas_pareto.pdf))

### 5.3. Tiền đề thực nghiệm DDTree Video Visual-Cut Sweep (`19/10/2026`, Eager Attention, `1.999/2.000` runs)

Trước khi tích hợp `DDTree` vào `Visual-10%` và `vdflash_fa` ngày 22/11, đợt sweep độc lập ngày 19/10 ([`markdown/19_10_26/report.md`](file:///home/hust/Phuc/VDFlash/markdown/19_10_26/report.md), [`results/ddtree_eval_20261019/`](file:///home/hust/Phuc/VDFlash/results/ddtree_eval_20261019)) đã đối chiếu trực tiếp `AR Target` vs `DFlash` (15 proposals) vs `DDTree` (node budget 16, legacy prefix retention `100/50/25/0%`, **eager attention**, 16 frames @ 1 fps, `max_new_tokens=256`, thiếu đúng 1/2.000 điều kiện ở `video9691` `ddtree` `0%`):

| Dataset (`N`) | Method | Retain | Exact % | $\tau_{\text{eff}}$ | Decode Speedup | E2E Speedup `[95% CI]` | Max Tree Depth / Accept Rate | Task Quality (vs Paired AR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **VDC (`N=50`)** | `DFlash` | `100% → 0%` | `16% / 4% / 6% / 4%` | `2.365 → 2.294` | `1.882× → 1.764×` | `1.488× → 1.445×` | `— / 8.8%–9.3%` | `ROUGE-L`: `0.197–0.199` (AR `0.193`) |
| | **`DDTree-16`** | `100% / 50% / 25% / 0%` | `8% / 4% / 8% / 4%` | `3.020 / 3.024 /` **`3.083`** `/ 2.954` | `2.198 / 2.186 /` **`2.261×`** `/ 2.172` | `1.642 / 1.652 /` **`1.657×`** `/ 1.639` | `7.62–8.16 / 12.4–13.2%` | `ROUGE-L`: `0.197–0.201` ($\Delta$ CI quanh `0`) |
| **VidHalluc (`N=100`)** | `DFlash` | `100% → 0%` | `91%–92%` | `2.023 → 2.016` | `1.564× → 1.627×` | `1.053× → 1.055×` | `— / 7.8%–8.4%` | `Acc`: `77.0%` ở cả 4 mức (AR `78.0%`) |
| | **`DDTree-16`** | `100% / 50% / 25% / 0%` | `90%–93%` | `2.445 /` **`2.505`** `/ 2.484 / 2.439` | `1.729× → 1.817×` | **`1.074×–1.076×`** | `6.50–6.67 / 11.0–11.3%` | **`Acc`: `78.0%`** ở cả 4 mức (**bằng AR `78.0%`**) |
| **VideoChair (`N=100`)** | `DFlash` | `100% → 0%` | `27%–30%` | `2.926 → 2.801` | `2.291× → 2.198×` | `1.865× → 1.823×` | `— / 12.3%–13.2%` | `chair_i_ref`: `0.730–0.737` (AR `0.734`) |
| | **`DDTree-16`** | `100% / 50% / 25% / 0%` | `30% / 27% / 25% / 19.2%` | **`3.716`** `/ 3.689 / 3.625 / 3.547` | `2.570 / 2.573 /` **`2.635×`** `/ 2.477` | `2.016 / 2.014 /` **`2.044×`** `/ 1.968` | `8.81–8.96 / 16.3–17.4%` | `chair_i_ref`: `0.726–0.742` (AR `0.734`) |

Đợt sweep này xác nhận hai tiền đề quan trọng dẫn tới Nhóm 5b: (1) cấu trúc cây `DDTree` nâng tỷ lệ chấp nhận proposal từ `8–13%` lên `11–17%` (độ sâu cây tới `6.5–9.0`) và giữ nguyên chất lượng tác vụ; (2) với `prefix` retention thô (chưa dùng `temporal_spatial` + Self-Distill), cắt sạch về `0%` vẫn làm giảm nhẹ $\tau$ ở VDC/VideoChair, từ đó thúc đẩy thiết kế **Visual-10% Self-Distillation + DDTree** ở §5.1–§5.2.

![Figure 14 — DDTree Sweep 19/10 Across VDC, VidHalluc and VideoChair](figures/fig14_ddtree_oct19.png)

> **Hình 14.** *Trực quan hóa Bảng 5.3 (Sweep `19/10`, eager 16 frames): `DDTree-16` nâng vượt bậc cả $\tau_{\text{eff}}$ và E2E Speedup so với `DFlash` trên cả 3 benchmarks (`VDC`, `VidHalluc`, `VideoChair`). Tuy nhiên khi tỉa visual theo `prefix` thô xuống `0%`, $\tau_{\text{eff}}$ vẫn sụt nhẹ trên caption dài (`3.72 → 3.55` ở VideoChair, `3.02 → 2.95` ở VDC), lý giải tại sao cần kết hợp với `temporal_spatial` Visual-10% Self-Distillation.* ([PDF Vector](figures/fig14_ddtree_oct19.pdf))

---

## CHƯƠNG 6 — Nhóm 6: Đối Chuẩn SOTA Baselines Đa Phương Thức (Track 1: 3B & Track 2: 7B)

*(Ngày thực hiện: 23/11/2026 — [bao_cao_so_sanh_baselines_3b_va_7b.md](file:///home/hust/Phuc/VDFlash/markdown/Paper_Baselines_Comparison_20261123/bao_cao_so_sanh_baselines_3b_va_7b.md), [unified_summary.json](file:///home/hust/Phuc/VDFlash/markdown/Paper_Baselines_Comparison_20261123/unified_summary.json))*

Toàn bộ các baseline được đánh giá công bằng trên cùng tập `VDC50` (`N=25` mỗi mốc budget, `max_new_tokens=128`, bootstrap 95% CI), tách riêng **Track 1 (3B)** và **Track 2 (7B)** theo đúng checkpoint official được công bố.

### 6.1. Track 1 — `Qwen2.5-VL-3B-Instruct` (`400 → 3K → 13K → 25K`, 13 biến thể)

| Nhóm / Phương pháp | $\tau_{\text{eff}}$ (`400 → 3K → 13K → 25K`) | Decode Speedup (`400 → 25K`) | E2E Speedup @25K `[95% CI]` | Draft KV Length @25K | Nhận xét đối chuẩn |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`GLANCE_N63_V10` (Ours V10% + GLANCE $N=63$)** | **`3.712 → 3.655 → 3.564 → 3.513`** | **`2.185× → 2.077× → 1.616× → 1.595×`** | **`1.087×`** `[1.080, 1.095]` | **`2,513`** (`-90%`) | **Dẫn đầu toàn diện ở 13K–25K**, vượt cả `GLANCE_N63_Full` lẫn giảm $10\times$ KV! |
| `GLANCE_N63_Full` (Full + GLANCE $N=63$) | `3.785 → 3.636 → 3.414 → 3.328` | `2.273× → 2.060× → 1.514× → 1.443×` | `1.071×` `[1.064, 1.078]` | `24,737` | Nhỉnh hơn ở `400`, nhưng suy giảm nhanh hơn V10% từ `3K → 25K`. |
| **`TF3_ddtree_n12` (Ours V10% + DDTree $N=12$)** | `3.097 → 3.080 → 2.918 → 2.916` | `2.054× → 2.001× → 1.545× → 1.450×` | `1.070×` `[1.063, 1.077]` | **`2,513`** (`-90%`) | Dẫn đầu nhóm cây gọn $N=12$ (vượt `GLANCE_N12_Full` từ 3K trở lên). |
| `F0_Normal` (DFlash Full Linear-16) | `2.423 → 2.360 → 2.184 → 2.201` | `1.709× → 1.608× → 1.158× → 1.074×` | `1.014×` `[1.006, 1.022]` | `24,737` | Baseline chuẩn nhưng KV lớn và $\tau$ giới hạn bởi Slot 1–2. |
| **`ViSpec_3B`** (Official HF) | `3.121 → 2.956 → 2.175 → 2.038` | `1.782× → 1.625× → 0.895× → 0.793×` | **`0.931×`** `[0.924, 0.938]` | — | **Sụp đổ ở 13K–25K** (chậm hơn AR cả Decode lẫn E2E). |

### 6.2. Track 2 — `Qwen2.5-VL-7B-Instruct` (`400 → 3K → 13K`)

| Baseline Official / Ablation (7B) | $\tau_{\text{eff}}$ (`400 → 3K → 13K`) | Decode Speedup (`400 → 3K → 13K`) | E2E Speedup @13K `[95% CI]` | Thiết bị (`13K`) | Quy luật đối xứng với Track 1 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`Sparrow_7B`** (Official) | `4.113 → 3.877 → 3.819` | **`2.384× → 2.199× → 2.223×`** | **`1.351×`** `[1.338, 1.365]` | `auto` (2-GPU) | Đứng đầu 7B nhờ bỏ visual KV dài ở draft + tree verification. |
| **`MSD_cut_0_7B`** (`MSD_7B` cắt 0% vis) | `4.216 → 4.045 → 3.718` | `1.759× → 1.688× → 1.491×` | `1.138×` `[1.129, 1.148]` | `cuda:0` (3090) | Chỉ cần bỏ visual ở draft mà không train lại, Decode 13K bật từ `0.946× → 1.491×`. |
| `SpecVLM_prune_MSD_7B` (Stage-I+II 10%) | `4.242 → 3.940 → 3.288` | `1.748× → 1.606× → 1.293×` | `1.089×` `[1.076, 1.101]` | `cuda:0` (3090) | Khôi phục ổn định trên AR, tương đương `MSD_cut_10_7B` (`1.301×`). |
| `ViSpec_7B` (Official) | `3.224 → 2.807 → 2.417` | `1.862× → 1.596× → 1.399×` | `1.154×` `[1.142, 1.167]` | `auto` (2-GPU) | Giảm dần $\tau$ khi context dài (`3.22 → 2.42`). |
| **`MSD_7B`** (Official, 100% visual) | `4.237 → 3.472 → 2.687` | `1.757× → 1.397× →` **`0.946×`** | **`0.979×`** `[0.970, 0.987]` | `cuda:0` (3090) | **Visual Overcrowding:** Từ đỉnh `4.237` (400) rớt xuống **chậm hơn AR** tại 13K! |

![Figure 8 — Multimodal Speculative Decoding Baselines (Track 1: 3B & Track 2: 7B)](figures/fig8_paper_baselines_3b_7b.png)

> **Hình 8.** *(a) Track 1 (3B): `GLANCE_N63_V10` và `TF3_ddtree_n12` duy trì gia tốc cao từ `400 → 25K`, trong khi `ViSpec-3B` rơi xuống dưới `1.0×` từ `13K`; (b) Track 2 (7B): Hiện tượng Visual Overcrowding trên `MSD-7B` (`0.946×` @13K) được khắc phục khi cắt/tỉa visual ở draft, đồng nhất với nguyên lý của `Sparrow-7B`; (c) Biên Pareto Draft KV vs Decode Speedup tại 25K (3B).* ([PDF Vector](figures/fig8_paper_baselines_3b_7b.pdf))

---

## CHƯƠNG 7 — Tổng Kết Insights & Bản Thiết Kế Chuyển Giao Sang Phase Method

### 7.1. Ma trận Insight $\rightarrow$ Thiết kế Method

| # | Trụ cột Insight đã kiểm chứng | Bằng chứng định lượng cốt lõi | Quyết định kiến trúc cho **Phase Method** |
| :---: | :--- | :--- | :--- |
| **1** | **Target Text States $H[T]$ là kênh mang thông tin thị giác chủ đạo** | • Triệt tiêu video ở Target (`A`) làm DFlash sụt **~32%** prefix (audit 09/11 = `0.000`).<br>• Giữ nguyên $H_G[V]$ trong `Full` không cứu được ($I=-0.033$).<br>• `DSpark Phase 1` (thuần text) giữ **98.77%** hiệu năng; `Cut` thắng `Full` **+17.7%** trên Content Words (L18). | Giữ **100% $H[T]$**, loại bỏ gánh nặng lưu trữ toàn bộ $H[V]$ trong Draft KV cache. |
| **2** | **Nén đều 10% (`temporal_spatial`) vượt trội cả `0% Cut` (vùng ngắn) lẫn `100% Full` (vùng dài)** | • Attention L18 phân tán (Top 10% chỉ chiếm `18.66%` mass) $\to$ không tồn tại 1–5% hotspot.<br>• Cắt 0% gây tụt $\tau$ ở `400–3K` (`-0.073..-0.095`) và `VideoChair` (`-0.147`).<br>• Giữ **10% `temporal_spatial`** giảm **$9.4\times$ Draft KV**, chi phí chọn chỉ **`0.64–2.73 ms`**, vượt `prefix` ở 3K (`+0.031`). | Dùng bộ chọn **`temporal_spatial` 10%** cố định theo không gian–thời gian kèm M-RoPE gốc (không dùng dynamic attention scoring). |
| **3** | **Dual Self-Distillation (`Target CE + Full-DFlash KL`) lấp đầy khoảng trống phân phối của Student 10%** | • Chỉ cần `148` steps trên `1,593` mẫu: khôi phục hoàn toàn vùng `400` (`-0.008`, non-inf), vượt `F0` ở `3K` (`+0.038`), `13K` (`+0.044`), `25K` (`+0.090`) và `VideoChair` (`+0.040`).<br>• Replay: giảm Slot-1 hazard (`33.4%→30.8%`), giảm `15.4%` JSD tại 25K, tăng `+668` hit mới ở 3K. | Huấn luyện Student nén ngữ cảnh bằng **Self-Distillation 2 nguồn** (cân bằng khả năng bám teacher ở chuỗi dài và bám target ở chuỗi ngắn). |
| **4** | **Slot 1–2 là điểm nghẽn chí tử của Linear Diffusion, nhưng Recall@K của Drafter rất cao** | • $>75\%$ thất bại rơi vào Slot 1–2; `0/17,998` block ăn trọn `15/15`.<br>• Tuy nhiên ở Slot 1, `R@1=66.2%`, **`R@2=79.8%`**, **`R@5=90.1%`**. | Kết hợp **Non-linear Tree Drafting (`DDTree-N12` / `GLANCE-N63`)** để chuyển Recall@2–5 thành $\tau_{\text{eff}} = 2.9\text{–}3.5+$ (hiệp đồng cùng V10%: `+0.169` $\tau$ so với `F0+DDTree` ở 25K). |
| **5** | **FlashAttention Split-KV GQA LSE là bắt buộc để biến $\tau$ thành E2E Speedup ở ngữ cảnh $\ge 13K$** | • `SDPA` Verify 25K tốn `96–101 ms/vòng` (kéo E2E xuống `0.74×–0.82×`).<br>• `vdflash_fa` giảm Verify **$3.1\text{–}3.5\times$** (`29–31 ms/vòng`), đưa 100% nhánh vượt `1.0×` AR (`1.595×` Decode / `1.087×` E2E @25K với `GLANCE_N63_V10`). | Chuẩn hóa **`vdflash_fa`** làm inference/verification kernel mặc định cho toàn bộ Phase Method và đánh giá paper. |

![Figure 9 — Phase Method Blueprint: Insight-to-Architecture Synthesis](figures/fig9_method_design_blueprint.png)

> **Hình 9.** *Sơ đồ kiến trúc tổng hợp cho Phase Method: ánh xạ trực tiếp 3 nhóm insight đã chứng minh thành 3 module cốt lõi, kèm danh sách các nhánh đã loại bỏ và các khoảng trống cần giải quyết.* ([PDF Vector](figures/fig9_method_design_blueprint.pdf))

---

### 7.2. Danh sách các hướng đã bác bỏ (Không lặp lại trong Phase Method)

| Hướng đã khảo sát | Kết quả thực nghiệm | Lý do loại bỏ |
| :--- | :--- | :--- |
| **Verify-Attention Dynamic Pruning (`M0–M5`)** | Tốn `7.6–8.3 ms/decode` ở `N=50` (~`0.5 ms` ở `2.5K`); không thắng đồng thời $\tau$ & E2E ở `~2.5K`; `13K` OOM. | Attention L18 quá phân tán; chi phí thu Q/K & top-k động không bù được lợi ích khi `temporal_spatial` 10% chỉ tốn `0.6–2.7 ms`. |
| **Block-Level Adaptive MLP Retention Router** | Offline Test Utility `1.246 < Static 1.276` (router chỉ chọn `0%`). | Không vượt được static retention tối ưu; giữ dense KV bank để gather từng block vẫn tốn bộ nhớ. |
| **Two-Pass Iterative Refinement (`TF2_refine`, `LT1_refine`)** | Tụt $\tau_{\text{eff}}$ (`-0.09` đến `-0.19`) và tốn $1.7\times$ thời gian draft. | Truyền lại draft pass 1 không sửa được lỗi phân phối ở Slot 1–2 mà tăng thẳng độ trễ. |
| **Query-Guided Selection (`TF4_query_guided`)** | Ngang hoặc hơi kém `Base_16` (`-0.042` @3K, `-0.019` @25K). | Không mang lại giá trị gia tăng so với `temporal_spatial` đơn giản. |
| **Zeroing Visual Features (`Zero`)** | Luôn cho $\tau$ **tệ nhất** trong 6 điều kiện trên cả 5 cấu hình 3-layer. | Giữ hàng vạn key rỗng gây nhiễu cấu trúc vị trí và pha loãng softmax mà không mang thông tin. |
| **Đo chất lượng bằng Automated LLM-Judge không hiệu chỉnh (`H-C`)** | Chạm sàn `1/5` ở 100% mẫu. | Không đủ độ nhạy phân biệt điều kiện; phải dùng metric tác vụ chuẩn (Accuracy, CHAIR/Obj-Recall, ROUGE-L) và human/temporal benchmark có ground truth. |

---

### 7.3. Các khoảng trống thực nghiệm (Open Gaps) cần khóa khi bước vào Phase Method

1. **Ablation Loss Components cho Self-Distillation (Nhóm 3):** Hiện mới có 1 checkpoint `recipe='dual'` (`CE + KL`). Cần train và đánh giá đủ các checkpoint đối chứng **`target_ce` only**, **`teacher_kl` only**, và **`gated_kd`** trên cùng `1,593` mẫu / `148` steps để chứng minh đóng góp từng thành phần loss trong bài báo.
2. **Đánh giá trên Benchmark Temporal / Counting / Short-Event có độ nhạy thị giác cao:** `VDC50` và `VideoChair` thiên về mô tả tổng thể (dễ được language priors hỗ trợ), còn `MVBench` trắc nghiệm quá ngắn (1–4 tokens). Cần bổ sung benchmark dài có annotation hành động/thứ tự/đếm số lượng (ví dụ `LongVideoBench`, `VideoMME`, hoặc subset temporal có câu trả lời trung bình–dài) để kiểm chứng **V10% Self-Distill** không đánh mất grounding thị giác tinh vi.
3. **Giải bài toán Prefill Bottleneck ở ngữ cảnh siêu dài ($\ge 25K$):** Tại 25K (`max_new_tokens=128`), riêng ViT + LLM Prefill chiếm **`~7.77s / 9.95s` (`78%`)**, khiến Decode Speedup `1.60×` chỉ chuyển thành E2E `1.09×`. Trong Phase Method cần xác định rõ phạm vi: (a) đánh giá kịch bản sinh dài hơn (`256–512` tokens, nơi E2E tiệm cận `1.60×`), hoặc (b) kết hợp phương pháp nén token trước/trong prefill nếu muốn đẩy E2E vượt trần Amdahl.
4. **Quyết định phạm vi Checkpoint mở rộng:** Xác nhận có cần bổ sung thực nghiệm cho 2 nhánh còn trống trong `HUGGING_FACE.md`/`HF_checkpoint.md` không: (a) `DFlash` Self-Distill mở rộng lên **7B (`Qwen2.5-VL-7B`)** để ghép đối xứng với Track 2; và (b) `4 cấu hình Layer Selection Phase 1 (step 6129)` hoặc `DSpark high-only` (nếu cần cho phần ablation).
5. **Multi-seed & Equivalence Testing:** Bổ sung kiểm định trên nhiều seed và định nghĩa trước biên non-inferiority / equivalence margin ($\Delta = -0.05$) ngay từ đầu cho toàn bộ bảng ablation chính thức của paper.
