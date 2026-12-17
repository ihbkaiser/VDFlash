# Báo cáo kỹ thuật & Bàn giao sửa lỗi: Sai lệch Alignment của hai checkpoint MSD Depth 3 & Depth 5 (`ihbkaiser/qwen25vl-3b-msd-checkpoints`)

**Ngày lập:** 2026-12-16  
**Phạm vi:** Kiểm toán kỹ thuật hai checkpoint tự train [`ihbkaiser/qwen25vl-3b-msd-checkpoints`](https://huggingface.co/datasets/ihbkaiser/qwen25vl-3b-msd-checkpoints) (`qwen25vl-3b-msd-depth3-latest.zip`, `qwen25vl-3b-msd-depth5-latest.zip`), đối chiếu với [`MSD-Qwen2.5VL-3B-Instruct-d1`](file:///home/hust/Phuc/VDFlash/markdown/Baocao_MSD_d1_3B_20261208/bao_cao.md) (`msd_d1`, 1 layer) và báo cáo cũ [`BAO_CAO_SO_SANH_DEPTH_3_VS_DEPTH_5.pdf`](file:///home/hust/Phuc/VDFlash/markdown/6_10_26/BAO_CAO_SO_SANH_DEPTH_3_VS_DEPTH_5.pdf).

---

## 1. Tóm tắt kết luận (Executive Summary)

1. **Cả hai checkpoint `d3` (3 layers, step 80k) và `d5` (5 layers, step 48k) trên Hugging Face đều bị hỏng trọng số do lỗi alignment khi huấn luyện, cần phải kiểm tra lại pipeline dữ liệu/capture và train lại.**
2. **Bản chất lỗi:** Thay vì học hàm chuyển bước chuẩn của EAGLE / MSD:
   $$f(h_t, e_{t+1}) \longrightarrow h_{t+1} \quad (\text{dự đoán token } x_{t+2}),$$
   cả `d3` và `d5` đều học **hàm đồng nhất (identity mapping)**:
   $$f(h_t, e_{t+1}) \approx h_t \quad (\text{chỉ lặp lại hidden state hiện tại } h_t \text{ ứng với token } x_{t+1})$$
   và **bỏ qua hoàn toàn `next_token_embeddings` ($e_{t+1}$)**.
3. **Hệ quả thực đo khi đánh giá đúng bằng KV-cached EAGLE-2 tree (`depth=5, top_k=10, max_nodes=59`):**
   - Trong khi `msd_d1` (1 layer, retrain đúng chuẩn) đạt **`τ_effective = 3.273`** (VDC-400 Full), `d3` và `d5` chỉ đạt **`τ_effective = 1.09–1.22`** (`τ_proposal = 0.09–0.22`) và **`ESR = 0.34–0.74×`** (chậm hơn Autoregressive) ở tất cả các budget (`400 / 3K / 13K / 25K`) và mọi mức visual cut.
4. **Phủ định giả thuyết đảo cột `(h, e) ↔ (e, h)`:** Thử nghiệm đảo hai nửa cột `fusion_projection.weight` (theo giả thuyết từng nêu trong [`ROOT_CAUSE_0SHIFT.md`](file:///home/hust/Phuc/VDFlash/checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/ROOT_CAUSE_0SHIFT.md#L55-L68)) đã làm `cos` sụp về `0.00–0.22` và `top1 = 0.000` ở mọi offset (`-1, 0, +1, +2`), chứng minh lỗi không thể sửa ở bước inference mà nằm trong trọng số đã train.
5. **Nguyên nhân vì sao báo cáo & script kiểm tra trước đây bỏ sót lỗi này:**
   - Script đánh giá cũ ([`run_msd_qwen25vl3b_eval.py`](file:///home/hust/Phuc/VDFlash/scripts/run_msd_qwen25vl3b_eval.py#L229-L326)) mắc lỗi không prefill prompt vào draft KV cache (làm `d3` ra `τ = 0.000`, `d5` ra `0.237–0.384`), che lấp lỗi trọng số.
   - Hai script kiểm tra accuracy teacher-forced ([`test_msd_checkpoints_inference.py`](file:///home/hust/Phuc/VDFlash/scripts/test_msd_checkpoints_inference.py#L207-L216) và [`run_msd_attention_experiment_fixed.py`](file:///home/hust/Phuc/VDFlash/scripts/run_msd_attention_experiment_fixed.py#L246-L248)) so sánh `pred_h[t]` với **`token[t+1]`** thay vì **`token[t+2]`**, khiến một checkpoint copy `h_t -> h_t` vẫn đạt giả tạo `50–72%` Top-1.

---

## 2. Định danh chính xác các checkpoint đã kiểm định

| Nhãn | Đường dẫn / Nguồn | SHA-256 | Metadata từ checkpoint |
|---|---|---|---|
| **`msd_d3`** | `ihbkaiser/qwen25vl-3b-msd-checkpoints` (`qwen25vl-3b-msd-depth3-latest.zip` → `training_state.pt`) | Zip: `f14da72e8e650732f4d1bb42b412612bcae637b593539a503a1a6ac9bf96b8ac`<br>State: `0c0624a7e9994dff0ef6bdfbe29b25cd727a63e5682c8917187b109dea410aca` | `num_hidden_layers=3`, `global_step=80000`, `epoch=37`, `dataset_size=67569`, `run_id=qwen25vl-3b-msd-depth3`, `msd_curriculum_version=msd-linear-40-v1`, provenance `/workspace/storage-shared/nlp/tungdd11/tungdecoder/artifacts/qwen25vl_msd_68k/generated_b200_mb32_depth3` |
| **`msd_d5`** | `ihbkaiser/qwen25vl-3b-msd-checkpoints` (`qwen25vl-3b-msd-depth5-latest.zip` → `training_state.pt`) | Zip: `24ac7b4de1d0330007e4a4d662aebc026a546d384de4f811a151c208eb2a02fc`<br>State: `a2c53fdf4645c5ecdb56a88d19be358429c2d2641cc7b280a279da15d9cbf30d` | `num_hidden_layers=5`, `global_step=48000`, `epoch=22`, `dataset_size=67569`, `run_id=qwen25vl-3b-msd-depth5`, `msd_curriculum_version=msd-linear-40-v1`, provenance `/workspace/storage-shared/nlp/tungdd11/tungdecoder/artifacts/qwen25vl_msd_68k/generated_b200_mb32_depth5` |
| **`msd_d1`** (Đối chứng chuẩn) | [`checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d1/pytorch_model.bin`](file:///home/hust/Phuc/VDFlash/checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/export/MSD-Qwen2.5VL-3B-Instruct-d1/config.json) | — | `num_hidden_layers=1`, `epoch=40`, `rope_mode=1d`, qua đủ data gates G1 / G-A / G-B (`98.69%` alignment `lm_head(target[t]) == ids[t+2]`) |

---

## 3. Bằng chứng thực nghiệm chi tiết

### 3.1. Bằng chứng 1 — Phân tích chuẩn trọng số `fusion_projection.weight` (`[2048, 4096]`)

Trong `decouple_msd_inputs` ([`specforge/algorithms/msd/model.py`](file:///home/hust/Phuc/VDFlash/src/train_Dflash_SpecForge/specforge/algorithms/msd/model.py#L51-L53)), lớp `fusion_projection` nhận `cat([next_token_embeddings, conditioning_hidden_state], dim=-1)`. Nửa trái `W[:, :2048]` xử lý embedding token kế $e_{t+1}$, nửa phải `W[:, 2048:]` xử lý hidden state $h_t$:

| Checkpoint | `‖W[:, :2048]‖` (`next_token_embeddings`) | `‖W[:, 2048:]‖` (`conditioning_hidden_state`) | Tỷ số `‖W_emb‖ / ‖W_cond‖` | Nhận xét |
|---|---:|---:|---:|---|
| **`msd_d1`** | **331.85** | 18.84 | **17.61×** | Bám rất mạnh vào $e_{t+1}$ để bước sang $h_{t+1}$ |
| **`msd_d3`** | 11.32 | **40.47** | 0.28× | Gần như bỏ qua $e_{t+1}$, chỉ đọc $h_t$ |
| **`msd_d5`** | 14.16 | **42.58** | 0.33× | Gần như bỏ qua $e_{t+1}$, chỉ đọc $h_t$ |

### 3.2. Bằng chứng 2 — Quét độ lệch bước thời gian (Offset Sweep) trên cùng sample thật

Đo trực tiếp output `h_pred[t]` (tại các vị trí assistant sinh ra sau `prompt_len`, trên video `v_AwgGYaV1lT0` ở budget `400` và trên câu hỏi pure-text) đối chiếu với `target_hidden[t + offset]` và `token[t + 1 + offset]`:

#### A. Trên mẫu Video (`v_AwgGYaV1lT0`, VDC-400, 3D M-RoPE)

| Model | `offset = -1` ($h_{t-1}$ / $x_t$) | **`offset = 0` ($h_t$ / $x_{t+1}$ — copy hiện tại)** | **`offset = +1` ($h_{t+1}$ / $x_{t+2}$ — chuẩn EAGLE/MSD)** | `offset = +2` ($h_{t+2}$ / $x_{t+3}$) |
|---|---|---|---|---|
| **`msd_d1`** (`1d`) | — | `cos=0.676`, `top1=0.000`, `top5=0.000` | **`cos=0.922`, `top1=0.500`, `top5=0.900`** | — |
| **`msd_d3`** (`mrope`) | `cos=0.581`, `top1=0.000` | **`cos=0.902`, `top1=0.517`, `top5=0.828`** | `cos=0.588`, **`top1=0.000`, `top5=0.069`** | `cos=0.572`, `top1=0.034` |
| **`msd_d5`** (`mrope`) | `cos=0.611`, `top1=0.000` | **`cos=0.926`, `top1=0.483`, `top5=0.931`** | `cos=0.624`, **`top1=0.069`, `top5=0.069`** | `cos=0.609`, `top1=0.000` |

#### B. Trên mẫu Pure-Text (không có visual tokens)

| Model | `offset = 0` ($h_t$ / $x_{t+1}$) | `offset = +1` ($h_{t+1}$ / $x_{t+2}$) |
|---|---|---|
| **`msd_d3`** | **`cos=0.912`, `top1=0.625`, `top5=0.938`** | `cos=0.578`, **`top1=0.000`, `top5=0.031`** |
| **`msd_d5`** | **`cos=0.893`, `top1=0.719`, `top5=0.969`** | `cos=0.529`, **`top1=0.000`, `top5=0.094`** |

→ Lỗi xảy ra **cả trên text thuần lẫn multimodal**, loại trừ khả năng lỗi chỉ do visual token mask hay video M-RoPE.

### 3.3. Bằng chứng 3 — Ablation tách nhân quả hai đầu vào (`conditioning_hidden_state` vs `next_token_embeddings`)

Thử lần lượt triệt tiêu một trong hai đầu vào của `MSDDraftModel` trên cùng sample `v_AwgGYaV1lT0`:

| Điều kiện | Model | `cos(h_t)` | `cos(h_{t+1})` | `top1(t+1)` | `top1(t+2)` |
|---|---|---:|---:|---:|---:|
| Đủ cả 2 đầu vào | `msd_d3` | 0.902 | 0.588 | 0.517 | 0.000 |
| **Zero `next_token_embeddings` (`zemb=True`)** | `msd_d3` | **0.901** | 0.588 | **0.552** | 0.000 |
| Zero `conditioning_hidden_state` (`zcond=True`) | `msd_d3` | -0.364 | -0.354 | 0.000 | 0.000 |
| Đủ cả 2 đầu vào | `msd_d5` | 0.926 | 0.624 | 0.483 | 0.069 |
| **Zero `next_token_embeddings` (`zemb=True`)** | `msd_d5` | **0.928** | 0.608 | **0.655** | 0.069 |
| Zero `conditioning_hidden_state` (`zcond=True`) | `msd_d5` | -0.009 | -0.011 | 0.000 | 0.000 |

**Kết luận từ ablation:** Khi xóa bỏ hoàn toàn `next_token_embeddings`, `cos(h_t)` không giảm mà `top1(t+1)` còn tăng (`0.517 → 0.552` ở `d3`, `0.483 → 0.655` ở `d5`). Trọng số `d3`/`d5` đã triệt tiêu nhánh embedding để giữ nguyên $h_t$.

### 3.4. Bằng chứng 4 — Thử nghiệm bác bỏ giả thuyết đảo cột `(h, e) ↔ (e, h)`

Theo giả thuyết ở [`ROOT_CAUSE_0SHIFT.md`](file:///home/hust/Phuc/VDFlash/checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/ROOT_CAUSE_0SHIFT.md#L55-L68), nếu `d3`/`d5` được train bằng thứ tự `cat(h, e)` trước commit `0dcf7af` (2026-10-20), khi đảo hai nửa cột `W[:, :2048] <-> W[:, 2048:]` rồi suy luận thì `τ_effective` phải bật lên rõ rệt (`>> 1.4`). Kết quả kiểm thử thực tế khi đảo cột trên 2 video VDC-400:

| Model (đã đảo cột `(h,e)→(e,h)`) | `cos` (mọi offset `-1..+2`) | `top1` (mọi offset) | `top5` (mọi offset) | `τ_effective` (Full / Cut) |
|---|---:|---:|---:|---:|
| **`d3_swapped`** | `-0.003 .. +0.008` | **0.000** | **0.000** | **1.000 / 1.000** |
| **`d5_swapped`** | `0.141 .. 0.225` | **0.000** | **0.000** | **1.000 / 1.000** |

→ Giả thuyết đảo cột **bị bác bỏ**: cả trọng số trước và sau khi đảo cột đều không dự đoán được $h_{t+1}$; bản thân trọng số gốc của `d3`/`d5` đã học `cols 2048:4096` (vị trí của $h_t$ trong thứ tự `(e, h)`) → $h_t$.

### 3.5. Bằng chứng 5 — Kết quả Smoke Benchmark Speculative Decoding thật (`LIMIT=2`, đúng chuẩn KV-cached EAGLE-2 Tree)

Sử dụng [`MSDSpecAdapter`](file:///home/hust/Phuc/VDFlash/src/analyze/Validate_Sparrow_hypothesises/msd_sparrow_diagnostic_adapters.py#L1151) (đã kiểm chứng tương đương số học `atol=1e-5` với `MSDDraftModel.forward` trong [`tests/test_msd_sparrow_diagnostics.py`](file:///home/hust/Phuc/VDFlash/tests/test_msd_sparrow_diagnostics.py)) trên 2 card (`RTX 3090` + `RTX A4000`, `tree_depth=5, top_k=10, max_nodes=59, rope_mode=mrope`):

| Benchmark (`LIMIT=2`) | `D3_Full` (`τ_eff` / `ESR`) | `D3_Cut` (`τ_eff` / `ESR`) | `D5_Full` (`τ_eff` / `ESR`) | `D5_Cut` (`τ_eff` / `ESR`) |
|---|---|---|---|---|
| VDC 400 (`sdpa`, A4000) | `1.09` / `0.44×` | `1.17` / `0.48×` | `1.14` / `0.41×` | `1.17` / `0.43×` |
| VDC 3K (`sdpa`, A4000) | `1.11` / `0.44×` | `1.11` / `0.46×` | `1.18` / `0.40×` | `1.17` / `0.43×` |
| VDC 13K (`sdpa`, 3090) | `1.10` / `0.36×` | `1.14` / `0.43×` | `1.16` / `0.34×` | `1.16` / `0.42×` |
| VDC 13K (`vdflash_fa`, A4000) | `1.10` / `0.58×` | `1.13` / `0.70×` | `1.15` / `0.51×` | `1.20` / `0.67×` |
| VDC 25K (`sdpa`, 3090) | `1.10` / `0.37×` | `1.15` / `0.46×` | `1.16` / `0.34×` | `1.14` / `0.44×` |
| VDC 25K (`vdflash_fa`, 3090) | `1.12` / `0.55×` | `1.19` / `0.74×` | `1.22` / `0.49×` | `1.20` / `0.72×` |
| VideoChair (`sdpa`, A4000) | `1.12` / `0.42×` | `1.11` / `0.48×` | `1.19` / `0.43×` | `1.13` / `0.45×` |

> [!NOTE]
> Với `τ_effective ≈ 1.1–1.2`, mỗi mẫu 128 token phải chạy ~110 vòng draft+verify (gấp ~3× `msd_d1`), giải thích đầy đủ vì sao ngay cả khi sửa sạch toàn bộ lỗi của harness cũ, `d3` và `d5` vẫn không thể tăng tốc.

---

## 4. Phân tích nguyên nhân gốc rễ để đồng tác giả kiểm tra & sửa trước khi train lại

### 4.1. Tại sao `d3` và `d5` học thành $f(h_t, e_{t+1}) \approx h_t$?

Trong nhánh hiện tại của repo, [`specforge/algorithms/msd/data.py`](file:///home/hust/Phuc/VDFlash/src/train_Dflash_SpecForge/specforge/algorithms/msd/data.py#L158-L170) có hàm `normalize_offline_sample` thực hiện dịch trái 1 bước cho `target_hidden_state` và `next_token_embeddings`. Tuy nhiên, hai checkpoint `d3` và `d5` (train từ offline cache `/workspace/storage-shared/nlp/tungdd11/tungdecoder/artifacts/qwen25vl_msd_68k/`) lại hội tụ về đúng $h_t$ với `cos > 0.90` ở cả text và multimodal.

Đồng tác giả cần kiểm tra trực tiếp **trên các file `.ckpt` thực tế trong `/workspace/storage-shared/nlp/tungdd11/tungdecoder/artifacts/qwen25vl_msd_68k/` và script/branch đã chạy lệnh train tạo ra `d3`/`d5`** các khả năng sau:

1. **Lệch chỉ số trong dữ liệu cache SGLang (`qwen25vl_msd_68k`) hoặc lệch giữa bản code lúc train và HEAD hiện tại:**
   - Kiểm tra xem `target_hidden_state` lưu trong cache `qwen25vl_msd_68k` có thực sự thỏa `argmax(lm_head(target_hidden_state[t])) == input_ids[t+1]` (chưa shift) hay đã bị dịch trước hoặc bị chuẩn hóa 0-shift lúc chạy trainer.
   - Chú ý dữ liệu `msd_d3` có `global_step=80000`, `epoch=37` và `msd_d5` có `global_step=48000`, `epoch=22`, đều train với `norm(W[:, 2048:]) > norm(W[:, :2048])` và học $h_t \to h_t$. Nếu loss `SmoothL1(pred, target) + 0.1 * softCE(pred, target)` có `target[t] == conditioning_hidden_state[t]` (tức $h_t$ chưa dịch sang $h_{t+1}$), mạng transformer causal sẽ lập tức tối ưu về identity mapping trên `conditioning_hidden_state` và triệt tiêu trọng số `next_token_embeddings`.
2. **Xung đột giữa thứ tự nối `(h, e)` vs `(e, h)` nếu tiếp tục dùng code cũ:**
   - Cần khóa thống nhất một thứ tự duy nhất `cat([next_token_embeddings, conditioning_hidden_state], dim=-1)` theo [`decouple_msd_inputs`](file:///home/hust/Phuc/VDFlash/src/train_Dflash_SpecForge/specforge/algorithms/msd/model.py#L51-L53) hiện tại.
3. **Lỗi ở script đánh giá cũ (đã xác định rõ, cần bỏ không dùng lại):**
   - [`scripts/run_msd_qwen25vl3b_eval.py`](file:///home/hust/Phuc/VDFlash/scripts/run_msd_qwen25vl3b_eval.py): không prefill prompt vào draft KV cache, làm hỏng target KV cache khi cut, và dùng linear `K=2`.
   - [`scripts/test_msd_checkpoints_inference.py`](file:///home/hust/Phuc/VDFlash/scripts/test_msd_checkpoints_inference.py#L207-L216) & [`scripts/run_msd_attention_experiment_fixed.py`](file:///home/hust/Phuc/VDFlash/scripts/run_msd_attention_experiment_fixed.py#L246-L248): so `pred_h[t]` với `full_ids[t+1]` thay vì `full_ids[t+2]`, gây ảo giác checkpoint hoạt động bình thường.

---

## 5. Quy trình kiểm tra bắt buộc (Gates) cho lần train lại `d3` & `d5`

Áp dụng đúng bài học thành công từ [`msd_d1/PROGRESS.md`](file:///home/hust/Phuc/VDFlash/checkpoints/MSD-Sparrow-Qwen2.5-VL-3B-Instruct/msd/PROGRESS.md) để đảm bảo **không lãng phí GPU** khi retrain `depth=3` và `depth=5`:

1. **Gate Dữ liệu (Pre-train, chạy trên DataLoader batch thật trước step 1):**
   - Kiểm tra trên ≥ 500 mẫu của **cả** ShareGPT-68K cache lẫn LLaVA-68K cache sau khi qua `normalize_offline_sample` + `collator`:
     - `argmax(lm_head(conditioning_hidden_state[t])) == input_ids_raw[t+1]` đạt **≥ 97%** ở các vị trí `loss_mask == 1`.
     - **`argmax(lm_head(target_hidden_state[t])) == input_ids_raw[t+2]`** đạt **≥ 97%** ở các vị trí `loss_mask == 1` (nếu ra 0–10% hoặc khớp `t+1` là dữ liệu bị lệch shift, **dừng ngay lập tức**).
     - `next_token_embeddings[t]` ở vị trí text (`visual_token_mask[t] == False`) khớp `target.embed_tokens(input_ids_raw[t+1])` với `max_diff == 0`.
2. **Gate Kiến trúc & M-RoPE:**
   - Nếu giữ 3D M-RoPE (`mrope`), khóa `position_ids` ở step `t` là `position_ids[:, :, t]` (khớp `msd/data.py`), và đánh giá inference với `"rope_mode": "mrope"` trong config. Nếu đổi sang 1D RoPE như `msd_d1`, đặt `"rope_mode": "1d"` đồng bộ cả train và eval.
3. **Gate Sau Epoch 1 (~10–15 phút train, quyết định chạy tiếp hay dừng):**
   - Chạy [`scripts/run_msd_d3_d5_diag_preflight.py`](file:///home/hust/Phuc/VDFlash/scripts/run_msd_d3_d5_diag_preflight.py) (hoặc tương đương kiểm tra offset `t+1` vs `t+2`) trên checkpoint **Epoch 1**:
     - **Bắt buộc `top1(t+2) ≥ 0.25`** và **`cos(h_{t+1}) > cos(h_t)`** (tuyệt đối không được để `top1(t+2) ≈ 0` hoặc `cos(h_t) > cos(h_{t+1})`).
     - **Bắt buộc `‖W_emb‖ > ‖W_cond‖`** trong `fusion_projection.weight`.
     - **Bắt buộc `τ_effective ≥ 1.8`** trên VDC-400 Full qua `MSDSpecAdapter` (đối chiếu: `msd_d1` đạt `τ_eff = 2.08` ngay sau Epoch 1 và `3.273` sau Epoch 40).
4. **Sửa / Ngừng dùng các script eval legacy:**
   - Khi checkpoint retrain pass Epoch-1 Gate và train xong, chỉ sử dụng bộ runner chuẩn template (`MSDSpecAdapter` + `run_visual10_paired_eval.py` + `run_msd_sparrow_mechanisms.py` + `report_msd_sparrow_diagnostics.py`) để đánh giá và tổng hợp chung với `msd_d1`.

---

## 6. Phụ lục artifact kiểm chứng hiện có

- File cấu hình và adapter đã nâng cấp hỗ trợ `training_state.pt`, `rope_mode="mrope"`, và thu attention đủ 3/5 tầng:
  - [`src/analyze/Validate_Sparrow_hypothesises/msd_sparrow_diagnostic_adapters.py`](file:///home/hust/Phuc/VDFlash/src/analyze/Validate_Sparrow_hypothesises/msd_sparrow_diagnostic_adapters.py)
  - [`configs/msd_depth3_depth5_eval/qwen2.5-vl-3b-msd-depth3.json`](file:///home/hust/Phuc/VDFlash/configs/msd_depth3_depth5_eval/qwen2.5-vl-3b-msd-depth3.json)
  - [`configs/msd_depth3_depth5_eval/qwen2.5-vl-3b-msd-depth5.json`](file:///home/hust/Phuc/VDFlash/configs/msd_depth3_depth5_eval/qwen2.5-vl-3b-msd-depth5.json)
- Bộ test CPU (23/23 tests pass, gồm kiểm tra tương đương số học `atol=1e-5` cho 3L M-RoPE): [`tests/test_msd_sparrow_diagnostics.py`](file:///home/hust/Phuc/VDFlash/tests/test_msd_sparrow_diagnostics.py)
- Kết quả preflight & smoke benchmark 2 GPU (`LIMIT=2`):
  - [`results/checkpoint_diagnostics_msd_d3_d5_preflight/preflight.json`](file:///home/hust/Phuc/VDFlash/results/checkpoint_diagnostics_msd_d3_d5_preflight/preflight.json)
  - [`results/checkpoint_diagnostics_msd_d3_d5_smoke/`](file:///home/hust/Phuc/VDFlash/results/checkpoint_diagnostics_msd_d3_d5_smoke)
