# Tài liệu thiết kế, triển khai và tái lập thực nghiệm Nhóm A (Training-Free) & Nhóm B (Light-Training)

Tài liệu này đi kèm với [báo cáo kết quả thực nghiệm](bao_cao_thu_nghiem_cai_tien_training_free_va_light_training.md), mô tả chi tiết thiết kế **FlashAttention (`vdflash_fa`)**, cấu trúc mã nguồn, dữ liệu huấn luyện/đánh giá và các lệnh chạy song song trên 2 GPU cho chiến dịch Visual-10% DFlash (`Qwen/Qwen2.5-VL-3B-Instruct`).

---

## 1. Kiến trúc Backend FlashAttention (`vdflash_fa`)

Vì môi trường PyTorch `2.5.1+cu121` không cài wheel `flash-attn` rời và `flash_attention_2` chuẩn cũng không hỗ trợ trực tiếp tree mask phi nhân quả của `DDTree`, [`fa_backend.py`](../../src/train_VLM/fa_backend.py) đăng ký `ALL_ATTENTION_FUNCTIONS["vdflash_fa"]` chạy hoàn toàn trên nhân FlashAttention-2 tích hợp của PyTorch (`torch.ops.aten._flash_attention_forward` và `SDPBackend.FLASH_ATTENTION`):

1. **Target ViT & Target Prefill (`Q == K`, `attention_mask=None`):** Chạy thẳng `SDPBackend.FLASH_ATTENTION` với GQA gốc (`enable_gqa=True`).
2. **Target AR Decode (`Q == 1`):** Chạy `SDPBackend.FLASH_ATTENTION` với `enable_gqa=True` (`2` KV heads, không `repeat_kv`, không tạo mask 4D).
3. **Target Linear Verify (`Q > 1, K_past > 0`, nhân quả):** Tách `K_past` (dài 3K–25K) cho `_flash_attention_forward` chạy ở GQA gốc (`2` KV heads, trả về `out_p, lse_p`), tính riêng khối `Q × Q` với mặt nạ tam giác dưới, rồi gộp bằng exact FP32 log-sum-exp (`_split_kv_flash_attention`) — tránh hoàn toàn fallback SDPA vì 4D mask và tránh nhân bản KV cache `8×`.
4. **Target DDTree Verify (`Q = 9` hoặc `13`, `K_past > 0`, 4D `tree_mask`):** Dùng chính hàm `_split_kv_flash_attention` — cắt phần 4D `tree_mask` chỉ lấy `sub_mask = tree_mask[..., K_past:]` kích thước `Q × Q` để gộp LSE với kết quả FlashAttention trên `K_past`.
5. **Draft Forward (`DFlashDraftModel`, `is_causal=False`):** Chạy `SDPBackend.FLASH_ATTENTION` với `is_causal=False` và `enable_gqa=True`.

Mọi script benchmark (`run_visual10_training_free_ideas.py`, `run_visual10_light_training.py`, `run_visual10_paired_eval.py`) đều hỗ trợ `--attn-implementation {sdpa, vdflash_fa, flash_attention_2}` (tự map `flash_attention_2 → vdflash_fa` khi không có wheel `flash_attn` rời).

---

## 2. Kiến trúc & Thuật toán đã triển khai

### 2.1. Nhóm A — Training-Free ([`run_visual10_training_free_ideas.py`](../../src/analyze/Validate_Sparrow_hypothesises/run_visual10_training_free_ideas.py))

Dùng trực tiếp checkpoint `visual10-1593-b200-batch4-accumfix-latest` (`3` layers balanced `[1, 9, 17, 25, 33]`, `visual_retention=0.1`) trên `bfloat16`:

- **`Base_16`:** Chọn 10% visual tokens bằng `temporal_spatial`, dự thảo 1 block 16 tokens và verify tuyến tính đủ 16 tokens.
- **`TF1_trunc6` / `TF1_conf` (Truncated Verify):** Giữ nguyên forward của drafter nhưng chỉ gửi `anchor + K` tokens tới Target Verifier (`K=5` với `TF1_trunc6`; hoặc dừng theo tích lũy xác suất nháp `cum_prob < 0.03`, `K ∈ [3, 8]` với `TF1_conf`).
- **`TF2_refine` (Self-Conditioned 2-Step Refinement):** Pass 1 nháp 15 slots; nếu có tiền tố liên tiếp $1 \dots m$ ($m \le 3$) đạt confidence $p \ge 0.70$, cắt `d_cache` về `draft_cache_length` ban đầu, nhúng sạch $m$ tokens đó vào `noise_embedding`, và chạy Pass 2 với `ctx_len=0` (tái sử dụng visual KV cache đã tính ở Pass 1).
- **`TF3_ddtree_n8` / `TF3_ddtree_n12` (Compact Best-First DDTree):** Tái sử dụng `build_ddtree_tree` và `follow_verified_tree` từ `src/infer/qwen25vl_ddtree.py` trên phân phối nháp 1-lượt của block Visual-10%, xây cây best-first `N ∈ {8, 12}` nhánh (`max_depth=6`) và verify bằng tree mask trong 1 lượt Target Verify.
- **`TF4_query_guided`:** Dành 5% budget cho `temporal_spatial` và 5% budget cho các visual tokens có cosine similarity cao nhất với hidden state của token cuối prompt tại prefill.

### 2.2. Nhóm B — Light-Training trên 250 video tách biệt ([`run_visual10_light_training.py`](../../src/analyze/Validate_Sparrow_hypothesises/run_visual10_light_training.py))

- **Tập train (`build_disjoint_train_manifest`):** `250` video cục bộ hoàn toàn tách biệt với VDC50 (`100` từ VideoChair + `150` từ MVBench), luân phiên `nframes=16` và `nframes=32` (`min_pixels=max_pixels=200704`), prompt captioning chi tiết (`max_new_tokens=160`).
- **Cache offline 2 GPU:** Lưu `{input_ids, position_ids, hidden_states[1,9,17,25,33], loss_mask}` xuống `results/visual10_ideas_20261122/train_cache/*.pt`.
- **`lt2_target_ce_early` (`LT2`):** Khởi tạo từ Phase 2 gốc (`qwen25vl-3b-dflash-llava68k-h32-depth3-latest`), train thuần `recipe="target_ce"` (không KL về teacher `F0`), `visual_retention=0.1`, `temporal_spatial`, `loss_decay_gamma=3.0`, `epochs=4`, `accum_steps=4`, `lr=3e-5`.
- **`lt1_2step_denoise` (`LT1`):** Kế thừa `OnlineDFlashSelfDistillModel` (`PrefixConditionedSelfDistillModel`), lấy mẫu random prefix reveal $m \in \{0, 1, 2, 3\}$ theo phân phối `[0.45, 0.25, 0.15, 0.15]` ngay trong `noise_embedding`, dùng `create_dflash_sdpa_mask` chuẩn (`<` causal boundary + hỗ trợ M-RoPE 3D) để huấn luyện cho Pass 2 của `TF2_refine`.

---

## 3. Sơ đồ Artifact & Mã nguồn

| Thành phần | Đường dẫn | Vai trò |
|---|---|---|
| Báo cáo kết quả | [`bao_cao_thu_nghiem_cai_tien_training_free_va_light_training.md`](bao_cao_thu_nghiem_cai_tien_training_free_va_light_training.md) | Phân tích toàn bộ chỉ số FA, CI 95%, đối chứng `F0_Normal`, so sánh `SDPA → FA` |
| Biểu đồ (`fig5`–`fig9`) | [`figures/`](figures/) | Nhóm A, Nhóm B, phân rã 25K, đối chứng `F0_Normal`, so sánh `SDPA vs FA` |
| Backend FlashAttention | [`fa_backend.py`](../../src/train_VLM/fa_backend.py) · [`test_fa_backend.py`](../../tests/test_fa_backend.py) | Split-KV GQA FlashAttention cho Target + Draft + DDTree |
| Runner Nhóm A & `F0` | [`run_visual10_training_free_ideas.py`](../../src/analyze/Validate_Sparrow_hypothesises/run_visual10_training_free_ideas.py) | Benchmark 7 biến thể Training-Free + cờ `--f0-checkpoint --only-f0-compare --attn-implementation` |
| Runner Nhóm B | [`run_visual10_light_training.py`](../../src/analyze/Validate_Sparrow_hypothesises/run_visual10_light_training.py) | Subcommands `cache`, `train`, `eval` cho `LT2` & `LT1` |
| Phân tích & vẽ hình | [`analyze_visual10_ideas_report.py`](../../src/analyze/Validate_Sparrow_hypothesises/analyze_visual10_ideas_report.py) | Bootstrap 2.000 resamples và xuất bảng/biểu đồ (`--sdpa-root`) |
| Launcher 2 GPU (FA) | [`run_gpu0_fa.sh`](../../results/visual10_ideas_fa_20261122/run_gpu0_fa.sh) · [`run_gpu1_fa.sh`](../../results/visual10_ideas_fa_20261122/run_gpu1_fa.sh) | Chạy toàn bộ `f0_compare`, `groupA`, `groupB` song song ở `25K` (`cuda:0`) & `3K` (`cuda:1`) trên `vdflash_fa` |
| Kết quả FA & SDPA | [`results/visual10_ideas_fa_20261122/`](../../results/visual10_ideas_fa_20261122/) · [`results/visual10_ideas_20261122/`](../../results/visual10_ideas_20261122/) | `f0_compare_{3k,25k}`, `groupA_{3k,25k}`, `groupB_{3k,25k}`, `lt1_ckpt`, `lt2_ckpt`, `summary_report.json` |

---

## 4. Lệnh tái lập nhanh

Khởi chạy đầy đủ cả 2 GPU trên FlashAttention (`vdflash_fa` — GPU 0: RTX 3090 @ `25K`, GPU 1: RTX A4000 @ `3K`):

```bash
bash results/visual10_ideas_fa_20261122/run_gpu0_fa.sh &
bash results/visual10_ideas_fa_20261122/run_gpu1_fa.sh &
```

Tổng hợp lại toàn bộ số liệu FA, so sánh với SDPA và xuất lại biểu đồ `fig5`–`fig9`:

```bash
.venv/bin/python -m src.analyze.Validate_Sparrow_hypothesises.analyze_visual10_ideas_report \
  --root results/visual10_ideas_fa_20261122 \
  --sdpa-root results/visual10_ideas_20261122 \
  --backend-label "FA: vdflash_fa" \
  --figures-dir markdown/DFlash_Visual10_TrainingFree_LightTraining_20261122/figures
```
