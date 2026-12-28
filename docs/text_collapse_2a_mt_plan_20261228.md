# Kế hoạch & Runbook Thực nghiệm `2a_mt_pure` (Coherent Multi-Turn Long Self-Generation)

**Ngày tạo:** 28/12/2026  
**Track mới:** `2a_mt_pure` (thuần text, `0` video, **on-policy greedy** nhiều lượt theo dàn ý 14 phần)  
**Manifest đã chuẩn bị:** `dataset/text_collapse_20261224/2a_mt_pure_manifest.jsonl` (`20` chủ đề × `14` lượt)  
**Launcher:** `scripts/run_text_collapse_2a_mt_tmux.sh`  
**Thư mục kết quả mặc định:** `results/text_collapse_2a_mt_20261228/` (không ghi đè `results/text_collapse_threshold_20261224/` hay báo cáo cũ)

---

## 1. Động lực khoa học

Trong báo cáo [Bao_cao_Text_vs_Visual_Collapse_Threshold.pdf](../markdown/28_12_26/Bao_cao_Text_vs_Visual_Collapse_Threshold.pdf) (Hình 2, `2a_pure` single-turn ≤ `4K` token):
- `Qwen2.5-VL-3B` tự dừng EOS ở `18/20` mẫu trước `3.5K` token; cả `2/2` mẫu chạm `4096` đều lặp nặng (`rep_8 = 0.43, 0.50`).
- Ở bin cuối `3K–4K`, các mô hình 3B chỉ còn **`n = 3` mẫu sạch** (`rep_8 ≤ 0.15`), và `MSD-d3` / `MSD-d5` mới bị hút `~32%–35%` attention nên chưa bước vào vùng sụp đổ rõ (`6K–12K`).
- `2a_mt_pure` mở rộng tự sinh **on-policy** tới **`12,288` token** với **`n = 20` mẫu** cho cả `3B` và `7B` trong khi **giữ nguyên metric greedy match `τ`** (khớp 100% với `1_pure`/`2b_pure`).

---

## 2. Thiết kế đảm bảo mạch nội dung liên quan chặt

1. **Dàn ý 14 phần khóa từ Lượt 1:** 20 chủ đề kỹ thuật khớp trực tiếp với `2a_pure` (`2a_mt_pure_01..20`), mỗi chủ đề gồm 14 mục tuần tự (12 mục gốc + mục 13 case study tích hợp end-to-end + mục 14 failure postmortems & hướng mở).
2. **Ràng buộc kế thừa ở từng lượt:** Lượt `k` (`2..14`) yêu cầu viết **duy nhất Section `k`**, kế thừa thuật ngữ, ký hiệu và chi tiết của `Sections 1..k-1` (đặc biệt `Section k-1`), không tóm tắt/lặp lại phần cũ, không nhảy trước sang `Section k+1`.
3. **Cầu nối chat-template chính xác:** `encode_mt_user_bridge` dùng đúng format `<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n` (không nhân đôi `<|im_end|>` nếu lượt trước tự dừng EOS). KV-cache và `position_ids` liên tục tuyệt đối trên toàn bộ `14` lượt.
4. **Đánh giá chỉ bên trong lượt assistant:** `assistant_spans` ghi lại `[span_start, span_end)` loại trừ `<|im_end|>` và toàn bộ bridge tokens; `sample_eval_anchors` đảm bảo mọi anchor và cửa sổ nháp `rem` nằm trọn bên trong nội dung assistant tự sinh.
5. **Sửa lỗi `CutOld` ở chế độ free-running của MSD:** Hàm `_build_msd_free_cut_inputs` cắt đúng phạm vi `[0, prompt_len + a - 1)` (loại lỗi off-by-one và lỗi nhân đôi token query), đồng thời chỉ fuse cửa sổ cục bộ `W_LOCAL` (`O(prompt_len + W_LOCAL)` thay vì `O(a)`).
6. **Lưới bin & lọc lặp:**
   - `FREE_GEN_BINS_MT`: `0-200`, `200-400`, `400-800`, `800-1500`, `1500-3000`, `3000-6000`, `6000-9000`, `9000-12288`.
   - `max_total_tokens = 12288`, `max_new_tokens_per_turn = 1536`, `anchor_stride = 64`.
   - Giữ lọc cửa sổ sạch `rep_8 ≤ 0.15` (đồng thời lưu cả `free_tracks_all` và `asst_rep_8` trong trajectory để kiểm tra độ sạch riêng của phần assistant).

---

## 3. Ước lượng tài nguyên & thời gian

| Thành phần | VRAM ước tính (theo `hardware_limits.json`) | Thiết bị khuyến nghị | Ghi chú |
|---|---:|---|---|
| `3B` trajectory (`12K` tok) | `~8.6 GiB` | RTX A4000 (`16 GB`) hoặc RTX 3090 | `20` mẫu × `~10K–12K` tok |
| `7B` trajectory (`12K` tok) | `~18.1 GiB` | RTX 3090 (`24 GB`) | Đánh dấu `gpu0_only` |
| `dflash_3b` / `msd_3b` eval | `~9.3–9.5 GiB` | RTX A4000 (`16 GB`) hoặc RTX 3090 | `anchor_stride = 64` |
| `msd_7b` eval | `~18.3 GiB` | RTX 3090 (`24 GB`) | Đánh dấu `gpu0_only` |

- **Smoke test (`2` mẫu 3B + `2` mẫu 7B):** khoảng `10–20` phút (2 GPU).
- **Full run (`20` mẫu 3B + `20` mẫu 7B, `anchor_stride=64`):** khoảng `2–4` giờ trên cấu hình 2 GPU (`cuda:0` RTX 3090 + `cuda:1` RTX A4000). Nếu chạy 1 GPU (`>= 24 GB`), ước lượng `4–7` giờ.
- Lưu trữ kết quả (`trajs/` + `raw/` + `figures/`): `< 500 MB`.

---

## 4. Lệnh chạy khi có GPU

### Kiểm tra trước (không cần GPU)
```bash
bash scripts/run_text_collapse_2a_mt_tmux.sh --dry-run
```

### Bước 1: Smoke test (2 mẫu, kiểm tra thực tế trên GPU & `rep_8` theo từng lượt)
```bash
bash scripts/run_text_collapse_2a_mt_tmux.sh --smoke
tmux attach -t text_collapse_2a_mt_smoke
```
Kiểm tra nhanh sau smoke:
- `results/text_collapse_2a_mt_smoke/trajs/3b_2a_mt_pure.jsonl.gz`: xác nhận `gen_len` đạt `~9K–12K`, `asst_rep_8 <= 0.15`, `n_turns_run` hợp lý.
- `results/text_collapse_2a_mt_smoke/summary.md` và `results/text_collapse_2a_mt_smoke/figures/figE_2a_multiturn_collapse.png`.

### Bước 2: Full run trên 2 GPU (`cuda:0` ≥ 24 GB, `cuda:1` ≥ 16 GB)
```bash
bash scripts/run_text_collapse_2a_mt_tmux.sh
tmux attach -t text_collapse_2a_mt_20261228
```
Các cửa sổ tmux: `orchestrator`, `gpu0`, `gpu1`, `monitor`.

### Bước 3 (dự phòng): Full run trên 1 GPU (≥ 24 GB)
```bash
bash scripts/run_text_collapse_2a_mt_tmux.sh --single-gpu cuda:0
tmux attach -t text_collapse_2a_mt_20261228
```

---

## 5. Đầu ra kỳ vọng sau khi hoàn tất

- `results/text_collapse_2a_mt_20261228/trajs/{3b,7b}_2a_mt_pure.jsonl.gz`
- `results/text_collapse_2a_mt_20261228/raw/2a_mt_pure_{model}_core.parquet` (6 file cho 6 model)
- `results/text_collapse_2a_mt_20261228/summary.json` & `summary.md`
- `results/text_collapse_2a_mt_20261228/figures/figE_2a_multiturn_collapse.png` (có đường đối chiếu `2b_pure` và `2a_pure` từ `--reference-summary`)

---

## 6. Ghi chú minh bạch khi đưa vào paper

Gọi đúng tên kịch bản là **coherent multi-turn on-policy generation** (không gộp/giả làm single-turn), nêu rõ mỗi `~1K–1.5K` token có 1 ranh giới lượt ngắn nối tiếp dàn ý, và báo cáo cả `asst_rep_8` (độ lặp riêng của phần assistant) lẫn `n_samples` tại mỗi bin `3K–6K`, `6K–9K`, `9K–12K`.
