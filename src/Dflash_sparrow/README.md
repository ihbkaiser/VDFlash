# Sparrow-style DFlash trên Qwen2.5-VL-7B

Các biến thể Sparrow huấn luyện DFlash với toàn bộ visual tokens, rồi bỏ visual K/V khỏi drafter khi suy luận. Target **Qwen/Qwen2.5-VL-7B-Instruct** vẫn xử lý đầy đủ ảnh/video và xác minh các token draft. Thí nghiệm trên B200 ưu tiên E2 (trung bình năm tầng visual) và E1 (dùng trực tiếp một tầng visual), với B1, V1 và V2 làm đối chứng. [Hướng dẫn triển khai code](IMPLEMENTATION.md) ghi các interface đã nối, test đã chạy và gate còn lại. [Runbook B200](B200_TRAINING.md) chứa lệnh chạy và quy trình từ dữ liệu đến checkpoint.

Sparrow dùng đường DFlash offline trong `src/train_Dflash_SpecForge`. Trainer, DFlash objective, optimizer, capture và launcher LLaVA hiện có được dùng lại. E1/E2/V1/V2 dùng chung raw10 feature cache và đường truyền modality mask; reader của mỗi run chọn/repack năm layer theo config trước khi train. Mỗi biến thể có run ID riêng. [Bản rà soát code và thư viện](REUSE.md) ghi rõ các phần dùng lại từ DFlash, Video-DFlash, DSpark, EAGLE3 và MSD, cùng điều kiện để dùng lại artifact cũ.

Tài liệu giữ V1/V2 làm đối chứng và ưu tiên E2, với E1 là đối chứng trực tiếp một tầng visual. Kết quả VDC50 ghép cặp mới quyết định recipe nào tốt hơn.

| Thành phần      | Thiết lập                                                                                                     |
| ----------------- | --------------------------------------------------------------------------------------------------------------- |
| Target            | Frozen Qwen2.5-VL-7B-Instruct, 28 decoder layers, `hidden_size=3584`, `vocab_size=152064`                   |
| Drafter           | DFlash 3 layers, 28 query heads, 4 KV heads, head dim 128, intermediate size 18944                              |
| Token / block     | Mask token ID `151669`, block 16 gồm 1 anchor và 15 mask slots                                              |
| Visual positions  | Nối output tầng `[9, 11, 13, 15, 17]` thành vector `17920`                                               |
| Text positions    | Nối output tầng `[18, 20, 22, 24, 26]` thành vector `17920`                                              |
| V2 conditioning   | `visual_proj` và `text_proj`, mỗi nhánh `Linear(17920, 3584, bias=False)`, dùng chung `hidden_norm` |
| Position encoding | Qwen2.5-VL M-RoPE ba trục, `mrope_section=[16, 24, 24]` và `rope_theta=1000000`                           |

Hai nhóm tầng trên là **lựa chọn đề xuất cho target 7B**. Nhóm visual phủ vùng quanh giữa backbone. Nhóm text lấy các tầng sâu, dừng ở ID 26 để còn boundary kế tiếp cho fallback SGLang của repo. Dùng zero-based decoder layer IDs. HF lấy `hidden_states[layer_id + 1]`, còn SGLang cần đối chiếu hook boundary trên cùng token và cùng layer trước khi capture toàn bộ dữ liệu. Bản draft 7B trong repo có mặc định 5 tầng draft. Chủ động đặt depth 3 cho Phase 1 và mọi đối chứng Phase 2. [Cấu hình Qwen chính thức](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/main/config.json) · [Preset DFlash 7B](../train_Dflash_SpecForge/configs/qwen2.5-vl-7b-dflash.json) · [Kiểm tra layer ID](../train_Dflash_SpecForge/specforge/hidden_state.py)

Trong V2, đưa từng hàng qua projection tương ứng, ghép kết quả theo đúng thứ tự token, rồi áp RMSNorm. Mỗi draft layer lấy query từ block anchor/mask. K/V gồm target conditioning đã chiếu và K/V của chính block, với attention hai chiều nội bộ và target context hợp lệ trước anchor. LM head của target cho logits ở các slot cần dự đoán. V2 thêm **64.225.280 tham số** so với shared projection của V1. Phép so V2 − V1 đo tác động của thiết kế projection riêng cùng phần tăng dung lượng. Muốn kết luận riêng về modality specialization cần đối chứng cùng số tham số. [DFlash attention và inference](../train_Dflash_SpecForge/specforge/modeling/draft/dflash.py) · [Block mask và objective](../train_Dflash_SpecForge/specforge/algorithms/common/dflash_family_model.py)

### E1 và E2

E1 dùng trực tiếp hidden state của tầng ở giữa danh sách visual đã sắp xếp, tức layer **13** trong preset 7B. E2 lấy trung bình đều của năm tầng `[9, 11, 13, 15, 17]` theo chiều layer. Hai cách đều tạo vector visual rộng 3.584 và dùng chung `hidden_norm` với nhánh text sau khi khôi phục thứ tự token. Text vẫn dùng `fc.weight` từ Phase 1 và được fine-tune trong Phase 2. Cả hai cách thêm **0 tham số** cho visual fusion.

Cache Sparrow giữ cả mười layer, `[S, 35840]` BF16. Reader chọn lại các nhóm năm layer theo config và đưa `[S, 17920]` vào draft model; E1/E2/V1/V2 vì vậy có thể dùng chung một cache. Phase 2 giữ 100% visual K/V ở drafter. Trong Cut, các vị trí visual bị loại trước khi đưa vào draft attention.

### Config đã triển khai

| Preset | `projector_type` | Visual fusion |
| --- | --- | --- |
| [E1](configs/qwen2.5-vl-7b-sparrow-e1.json) | `direct_middle` | Dùng trực tiếp layer 13 |
| [E2](configs/qwen2.5-vl-7b-sparrow-e2.json) | `fixed_mean` | Trung bình năm tầng |
| [V1](configs/qwen2.5-vl-7b-sparrow-v1.json) | `shared_linear` | FC chung cho visual và text |
| [V2](configs/qwen2.5-vl-7b-sparrow-v2.json) | `separate_linear` | FC riêng cho visual và text |

Cả bốn preset Sparrow dùng `num_hidden_layers=3` và ba phần tử `full_attention` trong `layer_types`. V1 đặt `projector_type=shared_linear`, V2 đặt `separate_linear`, E1 đặt `direct_middle`, E2 đặt `fixed_mean`. B1 và Phase 1 dùng schema legacy với cùng `target_layer_ids` và shared `fc`.

```json
{
  "conditioning_type": "modality_specific",
  "projector_type": "separate_linear",
  "target_layer_ids": [18, 20, 22, 24, 26],
  "visual_target_layer_ids": [9, 11, 13, 15, 17],
  "text_target_layer_ids": [18, 20, 22, 24, 26],
  "mask_token_id": 151669,
  "position_encoding": "qwen2_5_vl_mrope",
  "mrope_section": [16, 24, 24]
}
```

Trong schema model, `target_layer_ids` là danh sách text dùng để giữ tương thích với Phase 1. Capture đọc hợp các layer visual/text theo ID và ghi thứ tự đó trong raw10 metadata; metadata cache không gắn với lựa chọn phân nhóm của một variant. Mỗi run xác nhận 10 layer cần dùng có trong cache rồi repack theo hai danh sách trong config. E1/E2 áp phép giảm visual trong drafter sau khi reader khôi phục vector 5-layer.

## 2. Triển khai từ capture đến suy luận

| Điểm nối                     | Hành vi đã triển khai                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Validate config                 | Config E1, E2, V1 và V2 đã resolve trong `configs/`. Launcher kiểm tra model size, depth, layer IDs và projection mode trước capture/train/infer; B1/legacy tiếp tục đọc schema một danh sách. [Validator](validate_config.py) · [Resolver legacy](../train_Dflash_SpecForge/scripts/resolve_dflash_config.py)                                                                                                                                                                   |
| Capture                         | Từ một forward đầy đủ của target đóng băng, capture và lưu cả 10 decoder layers theo thứ tự raw10, ở BF16. Lấy image/video token IDs từ target config để tạo mask. Giữ token đánh dấu ranh giới vision trong nhánh text như baseline. [Script LLaVA capture](../train_Dflash_SpecForge/scripts/prepare_llava_caption_hidden_states.py) · [Backend SGLang](../train_Dflash_SpecForge/specforge/offline_capture/sglang_backend/capture.py)                            |
| Offline reader và collator     | Áp cùng truncation lên IDs, features, visual mask, loss mask và M-RoPE. Pad visual mask bằng `False`, giữ attention/loss mask chặn các vị trí padding. Sau batching, chuyển `visual_token_mask[B,S]` cùng features tới draft forward. [Offline reader](../train_Dflash_SpecForge/specforge/algorithms/common/dflash_family_data.py) · [DFlash providers](../train_Dflash_SpecForge/specforge/algorithms/dflash/providers.py)                                                                                   |
| Projection và training forward | E1/E2 giữ `fc` cho text và giảm visual xuống 3.584 chiều theo preset. V1 dùng `fc` cho mọi token. E1 dùng trực tiếp tầng visual giữa, E2 lấy fixed mean, V1 dùng FC chung, V2 dùng hai FC theo modality. Cả bốn scatter rows về đúng thứ tự và dùng `hidden_norm`. Nhánh text E1/E2 giữ `fc.weight` từ Phase 1. Giữ weighted token CE và causal boundary với target prefix. [Draft model](../train_Dflash_SpecForge/specforge/modeling/draft/dflash.py) · [Training objective](../train_Dflash_SpecForge/specforge/algorithms/common/dflash_family_model.py) |
| Warm-start                      | Từ Phase 1 7B high-only, nạp các trọng số backbone và norm. B1/E1/E2/V1 giữ `fc.weight`. V2 copy tensor đó vào cả `text_proj.weight` và `visual_proj.weight` với storage độc lập. E1/E2 giữ nguyên `fc.weight`, kiểm tra keys và shape. Tạo optimizer/scheduler Phase 2 mới. [Warm-start loader](../train_Dflash_SpecForge/specforge/training/model_loading.py)                                                                                                                                                                           |
| Save và resume                 | Ghi projection mode, layer lists, cache fingerprint và target revision cạnh checkpoint. Resume trong cùng variant nạp trọng số, optimizer/scheduler và trạng thái bước từ checkpoint Phase 2 tương ứng. Giữ cố định cache, world size và batch settings khi resume.                                                                                                                                                                                                                                        |
| Inference Full/Cut              | Full xử lý cả hai nhóm trong prefill. Cut gather features và `position_ids` bằng cùng keep indices trước khi đưa vào drafter, E1/E2 áp phép giảm visual đã chọn và dùng `fc` cho text. Decode lấy text features mới từ target đã xác minh và cập nhật draft KV theo số vị trí được giữ. Target KV, verification và vị trí logic tiếp tục theo chuỗi đầy đủ. Kiểm tra output token IDs với target-only greedy. [Draft `spec_generate`](../train_Dflash_SpecForge/specforge/modeling/draft/dflash.py)           |

Giữ nguyên ba tọa độ của các text positions sau Cut, kể cả khoảng nhảy do các vị trí visual đã bị bỏ. Lấy position IDs và continuation offsets theo processor/target M-RoPE, dùng riêng độ dài K/V vật lý của drafter khi gather hoặc crop. Position remapping là ablation riêng.

### Hợp đồng cache mixed cho Phase 2

| Trường mỗi mẫu    | Shape          | Dtype          |
| --------------------- | -------------- | -------------- |
| `input_ids`         | `[S]`        | int32 khi lưu |
| `hidden_states`     | `[S, 35840]` | BF16, 10 layer capture order |
| `position_ids`      | `[3, S]`     | int32 khi lưu |
| `loss_mask`         | `[S]`        | float32        |
| `visual_token_mask` | `[S]`        | bool           |

`S` là độ dài sau preprocessing/truncation. Metadata raw10 ghi schema v4, thứ tự capture layer IDs, revision target/tokenizer/processor, manifest hash, preprocessing, max length, dtype và fingerprint; fingerprint không đổi khi hoán đổi cách chia 10 layer thành nhóm visual/text. Preprocessing fingerprint gồm hash nội dung các ảnh trong manifest, nên thay ảnh dưới cùng relative path sẽ buộc capture cache mới. Reader kiểm tra schema, layer IDs, dtype/shape rồi tạo tensor train `[S, 17920]` trên CPU. B1 vẫn dùng cache high-only riêng. Validator đầy đủ đọc mọi feature record để kiểm tra archive/gzip integrity; với raw10, validator cũng kiểm tra schema, dtype, shape rồi ghi `payload_integrity.json` bằng atomic replace. Các lượt train tiếp theo chỉ tái sử dụng kết quả này nếu manifest, metadata fingerprint, listing, kích thước, mtime, ctime, device và inode của mọi record vẫn khớp; nếu không, validator quét lại toàn bộ payload trước train. Capture resume cũng kiểm tra từng hàng và dựng lại hàng hỏng. Trước khi train, các rank vẫn kiểm tra coverage và đồng bộ thứ tự cache roots, số file cùng SHA-256 danh sách relative paths để phát hiện khác biệt giữa các mount. Đường dẫn `~` được resolve một lần và cùng đường dẫn canonical được truyền cho train/eval reader. Cache mixed schema v3 cũ tiếp tục đọc được với đúng layer lists đã lưu, nhưng không thể khôi phục các layer đã bỏ; cần capture lại để có raw10. [Metadata](../train_Dflash_SpecForge/specforge/hidden_state.py) · [Validator](../train_Dflash_SpecForge/scripts/validate_hidden_state_cache.py)

## 3. Training và đối chứng

**Phase 1 — Text Alignment** train draft 7B depth 3 trên 68K hội thoại đa lượt ShareGPT với năm tầng text và shared projection. Giữ prompt/conversation nguồn, không nối instruction 1.000 từ. Dùng một checkpoint Phase 1 chung cho B1/E1/E2/V1/V2 sau khi kiểm tra provenance, tokenizer, target revision, layer IDs, depth và block size.

**Phase 2 — Multimodal Fine-tuning** dùng 68K LLaVA Visual Instruct Pretrain LCS. Trước manifest/cache, nối chính xác `Please answer with at least 1000 words` vào prompt gốc và dùng cùng Qwen2.5-VL-7B-Instruct target sinh response; bỏ qua response có sẵn trong JSONL gốc. Generator và cache pipeline ghi/kiểm provenance target, yêu cầu ≥1.000 từ, và preflight từ chối truncation. B1/E1/E2/V1/V2 phải dùng cùng JSONL đã sinh để đối chiếu công bằng. Capture tiếp tục dùng frozen target 7B; B1/E1/E2/V1/V2 có 100% visual K/V ở drafter khi train. Huấn luyện draft backbone, RMSNorm và projection bằng DFlash token CE, chuẩn hóa theo tổng trọng số trên slot hợp lệ. Trọng số slot `k=1..15` là `exp(-(k-1)/7)`. Target, token embedding và LM head đóng băng. Giữ KL, visual dropout và recursive MTP ngoài recipe chính. [Prompt/response generator](generate_phase2_responses.py) · [LLaVA Phase 2 hiện có](../train_Dflash_SpecForge/README_LOCAL.md#qwen25-vl-llava-caption-phase-2) · [Objective](../train_Dflash_SpecForge/specforge/algorithms/common/dflash_family_model.py) · [Sparrow paper](../../externals/Sparrow/2026.acl-long.450.pdf)

| Nhánh          | Visual layers                       | Text layers              | Projection                   | Vai trò                                                               |
| --------------- | ----------------------------------- | ------------------------ | ---------------------------- | ---------------------------------------------------------------------- |
| B1 7B high-only | `[18, 20, 22, 24, 26]`            | Cùng visual             | Shared                       | Baseline 7B mới                                                       |
| V1              | `[9, 11, 13, 15, 17]`             | `[18, 20, 22, 24, 26]` | Shared                       | V1 − B1 đo ảnh hưởng của việc đổi tầng visual                |
| **V2**    | `[9, 11, 13, 15, 17]`             | `[18, 20, 22, 24, 26]` | Separate                     | V2 − V1 đo ảnh hưởng của projection riêng trong cấu hình này |
| E1 | Layer 13 | Như V1 | Direct visual, FC cho text | Đối chứng một tầng giữa |
| **E2** | `[9, 11, 13, 15, 17]` | Như V1 | Fixed mean visual, FC cho text | Ứng viên chính |
| V2-NoVis        | Bỏ visual K/V ở drafter khi train | Như V2                  | Text branch                  | Ablation về lợi ích của visual conditioning khi train              |
| V3              | Như V2                             | Như V2                  | Separate + residual text MLP | Ablation tùy chọn                                                    |

## 4. Đánh giá trên B200

- Ghép cặp **cùng 50 video VDC50** tại **400 / 3K / 13K / 25K** visual tokens. Chạy Full và Cut cho B1/E1/E2/V1/V2 trên cùng target 7B, GPU/backend, preprocessing và prompt. Dùng greedy, block size 16 và tối đa 128 token mới. Ghi visual token count thực tế, draft KV count và target-output hash. [Calibration](../analyze/Validate_Sparrow_hypothesises/calibrate_visualcut_vdc50.py)
- **So sánh chính E1/E2.** Báo cáo chênh lệch paired tau-effective giữa E2 Cut và E1 Cut tại 25K cùng cả bốn visual budgets. So sánh E2 với B1/V1/V2 ở cùng điều kiện để đặt recipe trong ma trận đối chứng.
- **Đối chứng V2 với V1** dùng $\tau_{\mathrm{effective}}(\mathrm{V2,Cut},25K)-\tau_{\mathrm{effective}}(\mathrm{V1,Cut},25K)$ từ free-running. Tính trung bình mỗi video trước, bootstrap ghép cặp 2.000 lần ở cấp video và báo cáo CI 95%. $\tau_{\mathrm{effective}}=\tau_{\mathrm{proposal}}+1$ trên valid rounds. Đối chiếu token IDs với target-only và báo cáo coverage/mismatch trước khi diễn giải. Replay cùng target trajectory, anchors và block boundaries để phân tích theo slot. [Metric của repo](../../WORKFLOW_NOTES.md) · [Fixed-trajectory replay](../analyze/Validate_Sparrow_hypothesises/run_dflash_distribution_replay.py)
- **Báo cáo đánh giá** gồm paired 95% CI, độ suy giảm acceptance từ 400 đến 25K, proposal acceptance, Cut trừ Full, DSR, ESR, peak VRAM, coverage và greedy parity. Ma trận giữ E1/E2 là so sánh ưu tiên, chưa giả định nhánh nào tốt hơn.

Sparrow Table 6 báo cáo $\tau=1.21$ với VATA tắt và $4.37$ khi bật trên Qwen2.5-VL-7B ở VDC 25K cho cấu hình MTP + IVSB. Dùng kết quả đó làm động lực. Các số đo `high_only` 3B trong repo là tham chiếu lịch sử. Đối chứng train trực tiếp trên target 7B gồm **B1, E1, E2, V1 và V2**. [Sparrow Table 6](../../externals/Sparrow/2026.acl-long.450.pdf) · [Báo cáo `high_only` 3B](../../markdown/Baocao_DFlash_4Config_20261029/bao_cao_dflash_3layer_high_only_26_28_30_32_34.md)
