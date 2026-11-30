# Triển khai Sparrow-style DFlash và kiểm chứng

Tài liệu này ghi lại E1/E2 và các đối chứng V1/V2 trên Qwen2.5-VL-7B-Instruct, cùng các bước nghiệm thu còn lại trên B200. Code đã được nối vào DFlash offline trong src/train_Dflash_SpecForge. Các preset chạy được nằm trong configs/. [README](README.md) mô tả kiến trúc, [runbook B200](B200_TRAINING.md) có lệnh từ data đến infer, còn [bản rà soát tái sử dụng](REUSE.md) nêu các phần kế thừa.

## E1 và E2

Hai preset 7B dùng chung layer lists, M-RoPE, block size và raw10 cache với V1/V2. Trong draft forward, `direct_middle` lấy ô layer ở giữa của từng hàng visual đã repack, còn `fixed_mean` lấy trung bình năm ô layer. Nhánh text giữ key checkpoint `fc.weight`, nên dùng trực tiếp đường warm-start Phase 1 hiện có. Hai biến thể dùng chung RMSNorm cho text và visual, giữ objective DFlash và train với Full visual context.

Launcher tách run ID theo `sparrow-e1-d3` và `sparrow-e2-d3`. Checkpoint ghi `projector_type` trong resume contract và hidden-state metadata để phân biệt cả khi state dict của hai biến thể có cùng tên và shape. Bộ test CPU kiểm tra routing, text-only conditioning, gradient của FC text, warm-start, materialize đúng mode, từ chối checkpoint khác mode và launcher nhận cả hai preset. Các bước GPU trên B200 vẫn chờ nghiệm thu.

## Trạng thái triển khai

| Giai đoạn | Trạng thái và kiểm tra CPU |
| --- | --- |
| Config/layout và mixed feature packing cho E1/E2/V1/V2 | Hoàn tất; `tests/test_feature_layout.py` |
| Capture, provenance, resume và complete marker | Hoàn tất; tests cho LLaVA capture và cache validator |
| Offline reader, collator, training mask, FC text và E1/E2/V1/V2 visual fusion | Hoàn tất; tests data/runtime/model |
| Warm-start Phase 1 cho FC text E1/E2, V1 và hai projection V2 | Hoàn tất; tests `test_hidden_state_layers.py` và `test_dflash_sliding.py` |
| Launcher `--draft-config`, preflight capacity và infer entry point | Hoàn tất; launcher/parser tests |
| Cached Full/Cut VDC evaluation cho nhiều config, budget, resume contract và paired contrasts | Hoàn tất ở mức code/CPU; `test_visual10_paired_eval.py`; B200 run chưa thực hiện |
| Video compare mask routing, replay layer contract và resolve checkpoint alias | Hoàn tất; tests `test_qwen25vl_dflash_compare.py` và `test_dflash_distribution_replay.py` |
| B200 SGLang capture, training, save/resume và GPU image/video parity | Chưa chạy trong lượt này. Chỉ chạy khi B200 được cấp riêng; không dùng GPU đang có tiến trình của người dùng. |

Unit tests ở máy phát triển được chạy với `CUDA_VISIBLE_DEVICES=` để không cấp CUDA cho pytest. PyTorch trong môi trường hiện tại không có `FlexAttention BlockMask`; bốn test cho API đó được skip có điều kiện, còn dense-mask/loss tests chạy CPU.

## 1. Cấu hình 7B và checkpoint Phase 1

**Điểm vào.** Dùng [preset DFlash 7B](../train_Dflash_SpecForge/configs/qwen2.5-vl-7b-dflash.json), [config resolver](../train_Dflash_SpecForge/scripts/resolve_dflash_config.py) và [launcher ShareGPT](../train_Dflash_SpecForge/train_qwen25vl_dflash_sharegpt_68k.sh).

1. Materialize config depth 3, block size 16, target depth 28, hidden size 3584 và M-RoPE `[16, 24, 24]`. Phase 1 và B1 dùng shared `fc` và `target_layer_ids=[18, 20, 22, 24, 26]`.
2. Phase 2 E1/E2/V1/V2 dùng `conditioning_type="modality_specific"`, `visual_target_layer_ids=[9, 11, 13, 15, 17]` và `text_target_layer_ids=[18, 20, 22, 24, 26]`. E1 chọn `direct_middle`, E2 chọn `fixed_mean`, V1 chọn `shared_linear`, V2 chọn `separate_linear`. `target_layer_ids` trùng nhóm text để giữ hợp đồng warm-start Phase 1.
3. Dùng [`parse_target_layer_ids`](../train_Dflash_SpecForge/specforge/hidden_state.py) cho từng nhóm. Yêu cầu năm ID phân biệt, tăng dần và có decoder boundary tiếp theo. Lấy hợp có thứ tự cho capture. Width lưu trên đĩa và width đầu vào projection đều là `5 * 3584`. Kiểm tra conditioning/projection mode, quan hệ giữa các layer lists và khả năng đọc config legacy trong resolver.
4. Chuẩn bị ShareGPT, capture text và train Phase 1 bằng lệnh hiện có trong [runbook](B200_TRAINING.md#2-phase-1-và-b1-qua-launcher-hiện-có). Chốt checkpoint Phase 1 cùng target revision, draft depth, block size và text layer IDs cho B1/E1/E2/V1/V2. B1 Phase 2 tiếp tục qua launcher shared projection trên LLaVA.

**Kiểm chứng.** `tests/test_hidden_state_layers.py` và `Dflash_sparrow/tests/test_feature_layout.py` kiểm tra config V2, layer lists, alias text, depth boundary và các lỗi schema. Warm-start test xác nhận source `fc.weight` được clone vào hai projection đích; kiểm tra shape Phase 1 được giữ ở `[3584, 17920]`.

## 2. Chuẩn bị dữ liệu và ghi raw10 feature cache

**Điểm vào.** Dùng [manifest builder](../train_Dflash_SpecForge/scripts/prepare_llava_caption_manifest.py), [preflight](../train_Dflash_SpecForge/scripts/preflight_llava_caption.py), [LLaVA capture](../train_Dflash_SpecForge/scripts/prepare_llava_caption_hidden_states.py) và [SGLang capture hooks](../train_Dflash_SpecForge/specforge/offline_capture/sglang_backend/capture_hooks.py).

1. Phase 1 giữ nguyên hội thoại ShareGPT nhiều lượt và không thêm instruction dài. Với Phase 2, chạy [Qwen target response generator](generate_phase2_responses.py) trên LLaVA LCS trước: nối đúng `Please answer with at least 1000 words`, bỏ response gốc, sinh response bằng cùng target snapshot, yêu cầu ≥1.000 từ và ghi sidecar provenance. Manifest profile `sparrow_phase2` xác thực sidecar/hash, prompt và response rồi mới cho phép capture. Dùng cùng JSONL đã sinh cho B1/E1/E2/V1/V2; trong B1 đặt `SPECFORGE_LLAVA_PROMPT_PROFILE=sparrow_phase2`. Trong preflight, dùng đúng preprocessing và truncation của capture; mọi response Phase 2 bị truncate đều làm preflight fail. B1 high-only chiếm `total_tokens * 17920 * 2` byte BF16; Sparrow raw10 chiếm `total_tokens * 35840 * 2` byte. Tính số tầng capture riêng để dự báo peak memory.
2. Trong `prepare_llava_caption_hidden_states.py`, resolve mode và chọn layer list trước khi gọi `capture.set_capture_layers`. B1 truyền nhóm text. Sparrow mixed truyền hợp `[9, 11, 13, 15, 17, 18, 20, 22, 24, 26]`. Backend trả aux hidden đã nối theo capture order; giữ nguyên width `10 * 3584` trong record raw10. Metadata lưu thứ tự layer IDs. Fallback SGLang dùng boundary `l + 1`, tương ứng HF `hidden_states[l + 1]`. Dùng cùng một mẫu và cùng tokenization để đối chiếu output từng tầng của backend trước khi capture toàn bộ.
3. Tạo `visual_token_mask` từ image/video token IDs của target trên `input_ids` gốc do processor chuẩn bị, trước các thay đổi input nội bộ của SGLang. Lưu mask cùng chiều `S` với raw features, `input_ids` và `position_ids`; giữ quy tắc padding, vision boundary và response supervision hiện có. Reader dùng mask cùng hai nhóm layer IDs đã chọn để repack `[S,17920]` trên CPU. [MSD mask validation](../train_Dflash_SpecForge/specforge/algorithms/msd/data.py)
4. Dùng `_output_path` và `_save_record` hiện có để chia thư mục theo global manifest index và publish record bằng atomic rename. Capture hiện yêu cầu TP=1; B200 scale bằng các data-parallel ranks như launcher. Rank 0 ghi metadata layout trước khi writer bắt đầu. Resume raw10 nạp và kiểm tra tensors/CRC mỗi row; row hỏng hoặc gzip bị cắt được capture lại. Nếu provenance đổi với `--overwrite`, xóa row cũ trước khi ghi metadata mới để không trộn cache. Validator đầy đủ kiểm tra schema, dtype, shape, CRC, đủ unique record IDs và marker trước train. Preflight resume dự trù row thiếu/hỏng và writer temporaries, không tính lại toàn corpus.

Logic đóng gói tham chiếu, trong đó `hidden_by_layer[l]` là tensor `[S, 3584]` của một mẫu. Hàm thực tế có thể nhận thêm chiều batch và dùng chung quy tắc chọn hàng.

```python
def pack_sample(hidden_by_layer, visual_mask, visual_layers, text_layers):
    import torch

    first = hidden_by_layer[text_layers[0]]
    width = first.shape[-1] * len(text_layers)
    packed = first.new_empty((first.shape[0], width))
    for select, layers in ((visual_mask, visual_layers), (~visual_mask, text_layers)):
        packed[select] = torch.cat(
            [hidden_by_layer[layer][select] for layer in layers], dim=-1
        )
    return packed
```

**Metadata raw10.** [`hidden_state.py`](../train_Dflash_SpecForge/specforge/hidden_state.py) và [cache validator](../train_Dflash_SpecForge/scripts/validate_hidden_state_cache.py) dùng raw10 schema v4. Fingerprint gồm layer universe có thứ tự và provenance của target, processor, manifest, ảnh nguồn, preprocessing, max length, dtype, không gồm phân hoạch visual/text của từng run. Hash từng ảnh theo relative path để nội dung đổi tại cùng đường dẫn sẽ làm cache mất hiệu lực. Do đó E1/E2/V1/V2 có thể đọc cùng cache nếu các layer config nằm trong raw10 layer universe. Mỗi record được kiểm tra keys, shape và dtype (`hidden_states` BF16); resume capture dựng lại row sai cấu trúc, validator đầy đủ đọc từng row trước train. Các cache mixed schema v3 cũ tiếp tục đọc theo đúng layer lists metadata đã ghi; chúng không thể khôi phục giá trị raw10 đã bị loại. Các trường raw10 trong một record cùng độ dài sau truncation.

**Kiểm chứng.** `tests/test_scripts/test_prepare_llava_caption_hidden_states.py`, `test_validate_hidden_state_cache.py` và tests layout dùng tensors tổng hợp theo layer ID để bắt hoán vị/off-by-one, sai width, metadata mismatch, resume dở dang và coverage. B200 gate còn lại là so raw10 HF/SGLang theo từng layer trên cùng ảnh/tokenization, rồi xác nhận reader repack ra đúng 17.920 feature/token.

## 3. Đọc cache, projection và training step

**Đọc dữ liệu.** [`launch.py`](../train_Dflash_SpecForge/specforge/launch.py), [DFlash provider](../train_Dflash_SpecForge/specforge/algorithms/dflash/providers.py) và [offline data helpers](../train_Dflash_SpecForge/specforge/algorithms/common/dflash_family_data.py) validate metadata, chọn keys cần thiết và truyền mask qua offline loader/collator.

- Từ draft config và metadata cache đã resolve, chọn tập required keys khi dựng `OfflineManifestReader` và normalizer cho cả train và eval loader. Raw10 cần thêm `visual_token_mask`; normalizer chọn layer IDs và repack về 5-layer tensor. Cache mixed v3 dùng tập keys/layout cũ. Điều này bảo đảm mask được đọc từ file thật, vì `LocalFeatureStore` materialize tensors theo danh sách trên `SampleRef`. [Offline reader](../train_Dflash_SpecForge/specforge/runtime/data_plane/offline_reader.py) · [Feature store](../train_Dflash_SpecForge/specforge/runtime/data_plane/feature_store.py)
- Launcher kiểm tra đầy đủ hidden-state cache trước khi train lần đầu hoặc khi cache thay đổi. Validator kiểm tra schema, dtype, shape và CRC cho mọi record rồi ghi `payload_integrity.json` atomically. Lượt sau chỉ tái sử dụng marker khi manifest, metadata fingerprint và stat fingerprint của mọi record khớp; marker cũ hoặc thiếu buộc quét toàn bộ lại. Runtime kiểm tra metadata và coverage, giữ listing cache ổn định, rồi so root order, file count, relative-path digest và cache fingerprint giữa các rank trước khi tính số lô. Nếu mount hoặc listing khác nhau, mọi rank dừng cùng lỗi thay vì vào các số collective khác nhau. Reader vẫn kiểm tra dtype/shape lúc nạp record. Train và eval reader nhận đúng root canonical đã resolve, kể cả khi config dùng `~`.
- `normalize_qwen25vl_offline_sample` kiểm tra mask dtype bool và sequence length, slice theo cùng max length. Collator right-pad mask bằng `False` và loss mask bằng zero. Output gồm `hidden_states[B,S,17920]`, `visual_token_mask[B,S]`, `input_ids[B,S]`, `loss_mask[B,S]` và `position_ids[3,B,S]`. Kiểm tra batch gồm mẫu dài ngắn khác nhau và không lẫn row schema.

**Drafter.** Trong [`DFlashDraftModel`](../train_Dflash_SpecForge/specforge/modeling/draft/dflash.py), tách vị trí projection hiện tại ra một đường dùng chung. V1/legacy dùng `fc`, V2 dựng hai `nn.Linear(17920, 3584, bias=False)` rồi dùng `hidden_norm`. Cho `forward` nhận `visual_token_mask` dưới dạng keyword argument. Với V2, flatten `B*S`, gather text/visual rows theo mask, chạy projection tương ứng và index-copy về thứ tự gốc. Training phải xử lý nhánh rỗng trên một rank trong graph, chẳng hạn đưa tensor 0 hàng qua projection, để tham số đó nhận zero gradient và rank còn lại vẫn đồng bộ được. Cut inference gọi fast path text-only và kiểm tra visual mask toàn `False` hoặc chọn đường text-only rõ ràng.

**Training step.** Luồn mask từ [`DFlashTrainStrategy.forward_loss`](../train_Dflash_SpecForge/specforge/training/strategies/base.py) qua `OnlineDFlashModel.forward` và `_forward_draft_blocks` đến `DFlashDraftModel.forward`. Giữ modality mask tách khỏi `context_keep_mask`. Khi train V2, visual rows vẫn vào attention. Dùng position IDs ba trục, original anchor mask và weighted token CE của DFlash. Chỉ truyền keyword mới cho nhánh V2/V1 phù hợp để đường train legacy và self-distill dùng hợp đồng hiện có. [Block forward và objective](../train_Dflash_SpecForge/specforge/algorithms/common/dflash_family_model.py)

**Kiểm chứng.** CPU tests trong `test_qwen25vl_features.py`, `test_dflash_offline_launch.py`, `test_seam_fixes.py` và `test_dflash_sliding.py` kiểm tra cache schema, mask padding/pass-through, projection routing, layer packing và legacy path. B200 gate còn lại là forward/backward trên batch multimodal thật, kiểm tra gradient hai projection và một rank không có visual rows.

## 4. Warm-start, save và resume

**Warm-start đã triển khai.** [`warm_start_draft_model`](../train_Dflash_SpecForge/specforge/training/model_loading.py) chỉ nhận checkpoint SpecForge Phase 1 có đúng target model identity/revision, block size và text target layers. Từ shared projection Phase 1, V1 giữ projection chung; V2 copy weights sang hai projection độc lập. Warm-start từ Phase 2 hoặc checkpoint không chứng minh được provenance bị từ chối.

1. Xác nhận layer lists và mode của nguồn, target revision, depth, block size và hidden width. Lấy `fc.weight`, kiểm tra shape `[3584, 17920]`.
2. Tạo `text_proj.weight` và `visual_proj.weight` từ hai bản sao độc lập của tensor nguồn. Dùng chung checkpoint cho backbone và norms. Load với kiểm tra required keys theo kiến trúc đích, chỉ chuyển key `fc.weight` ở nhánh warm-start này. Báo lỗi nếu nguồn thiếu weight hoặc metadata không khớp.
3. Tạo optimizer và scheduler Phase 2 mới. Với B1/V1, shared `fc` được dùng trực tiếp. Train giữ embedding và LM head từ target 7B ở chế độ frozen.

**Checkpoint đã triển khai.** [`resume_contract`](../train_Dflash_SpecForge/specforge/algorithms/dflash/providers.py) ghi projection mode, hai layer lists, cache fingerprint, target revision và target source fingerprint. Trainer hiện có nạp optimizer/scheduler, step và state khi resume; checkpoint giữ cả hai projection keys và config V2 cho `materialize_draft`. Unit tests xác nhận contract/fingerprint; save/resume Phase 2 thật trên B200 còn là nghiệm thu phần cứng. [Checkpoint loader](../train_Dflash_SpecForge/specforge/export/checkpoint_io.py)

**Kiểm chứng.** CPU tests xác nhận mapping weights, độc lập storage và resume contract/fingerprint. B200 gate còn lại là save/resume một optimizer run thật và so global step/LR/next-step với run liên tục; resume chéo variant hoặc đổi cache fingerprint phải báo lỗi.

## 5. Tích hợp launcher B200

**Đã triển khai.** [Launcher LLaVA](../train_Dflash_SpecForge/train_qwen25vl_dflash_llava_68k.sh) nhận `--draft-config FILE` và dùng config đó cho các phase `data`, `capture`, `train` và `infer`. Với config explicit, launcher validate model size/variant và từ chối override layer/depth bị conflict. E1/E2/V1/V2 dùng chung cache; reader cache và output run tách riêng. Train từ đầu bị chặn nếu output đã có checkpoint mà không dùng `--resume`.

| Phase | Việc launcher thực hiện | Điều kiện qua |
| --- | --- | --- |
| `data` | Chuẩn hóa manifest, kiểm tra ảnh và chuẩn bị storage | Đủ record count và manifest hash |
| `capture` | Chạy preflight và SGLang capture TP 1 theo số B200 visible | Metadata khớp và đủ records |
| `train` lần đầu | Validate mixed cache, dùng `model.input_modality=qwen2_5_vl` và warm-start Phase 1 | Log variant/cache fingerprint và save checkpoint |
| `train --resume` | Dùng Phase 2 `-latest` của cùng variant | Log đường dẫn checkpoint và optimizer step khôi phục |
| `infer` | Dùng config và checkpoint cùng variant để smoke ảnh. Với mixed config, gọi inference hai lượt, Full theo mặc định và Cut với `--visual-retention 0.0`. | Greedy token IDs khớp target-only ở hai chế độ |

Xem [lệnh và biến môi trường](B200_TRAINING.md#3-phase-2-cho-sparrow-e1e2v1v2). `tests/test_scripts/test_llava_launcher.py` kiểm tra explicit config, conflict, preflight arguments, capture/train launch và profile legacy. Trên B200, chạy một subset thật trước batch/corpus đầy đủ.

## 6. Full/Cut inference, replay và VDC50

1. Trong [`DFlashDraftModel.spec_generate`](../train_Dflash_SpecForge/specforge/modeling/draft/dflash.py), Full lấy hai nhóm features trong cùng target prefill rồi chuyển mask cho draft. Cut chọn text indices trước khi đóng gói và áp cùng indices cho M-RoPE. Target vẫn prefill và verify với chuỗi đầy đủ. Mỗi vòng decode lấy text features ở verified prefix của vòng trước, loại phần draft bị reject và crop target/draft KV theo độ dài riêng. Draft cache dùng số text positions giữ lại cộng continuation đã xác minh. Position IDs giữ tọa độ logic của target, kể cả khi K/V của drafter đã ngắn đi. Kiểm tra multimodal position IDs có ba trục ở điểm vào.
2. [Inference script](../train_Dflash_SpecForge/scripts/infer_qwen25vl_dflash.py) nạp config/checkpoint qua `resolve_training_state` và `materialize_draft`; `spec_generate` chọn feature và mask visual/text đúng nhánh ở Full/Cut. Cần kiểm tra greedy parity nhiều vòng và visual K/V còn lại trên ảnh/video ở B200.
3. [Video compare runner](../infer/qwen25vl_dflash_compare.py) dùng hooks capture layer IDs theo config, pack đúng nhánh visual/text và giữ `visual_token_mask` xuyên prefill, verify, Cut và retention replay. Các direct draft calls nhận mask cho mixed config; legacy runner giữ lời gọi cũ. Free-running và replay dùng cùng helper capture.
4. [Replay runner](../analyze/Validate_Sparrow_hypothesises/run_dflash_distribution_replay.py) đối chiếu config với cả model đã materialize lẫn mixed hidden-state metadata trong checkpoint. E1/E2/V1/V2 kiểm tra layer lists, projector mode, block size, target revision nếu được ghim và target source fingerprint ngay cả khi revision để trống. Checkpoint dạng step directory hoặc `*-latest` được hash qua đúng `training_state.pt` mà loader dùng.
5. Dùng [`run_visual10_paired_eval.py`](../analyze/Validate_Sparrow_hypothesises/run_visual10_paired_eval.py) cho free-running cached inference. Runner nhận nhiều cặp `NAME:CONFIG:CHECKPOINT`, tự tạo Full/Cut arms, đánh giá nhiều VDC budgets trong cùng một lượt và chỉ tính target-only greedy một lần cho mỗi video/budget. Mỗi record lưu token parity, tau, prefill/decode timings, ESR/DSR và KV peaks. `summary.json` có coverage theo budget, bootstrap paired Cut−Full và cùng-condition contrasts giữa B1/E1/E2/V1/V2 (bao gồm E2-Cut − E1-Cut và V2-Cut − V1-Cut ở từng budget). `run_config.json` ghim manifest, calibration, model configs/checkpoint state paths, arms và budgets; resume từ chối thay đổi hợp đồng. Dùng [`run_dflash_distribution_replay.py`](../analyze/Validate_Sparrow_hypothesises/run_dflash_distribution_replay.py) riêng để truy first-rejection theo slot. Replay hash và loader resolve cùng một checkpoint state path trước khi mở model. [Lệnh B200](B200_TRAINING.md#4-từ-smoke-đến-full-train-và-đánh-giá)

## 7. Lệnh kiểm chứng

Chạy unit/regression suite trên máy phát triển với CUDA vô hình để các tests không chiếm GPU. Từ repository root, dùng venv tương thích với `requirements.txt`:

```bash
export SPEC="$PWD/src/train_Dflash_SpecForge"
export PYTHONPATH="$SPEC:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

.venv/bin/python -m pytest -q \
  src/Dflash_sparrow/tests \
  "$SPEC/tests/test_hidden_state_layers.py" \
  "$SPEC/tests/test_offline_capture/test_qwen25vl_text_capture.py" \
  "$SPEC/tests/test_data/test_qwen25vl_features.py" \
  "$SPEC/tests/test_modeling/test_dflash_sliding.py" \
  "$SPEC/tests/test_runtime/test_seam_fixes.py" \
  "$SPEC/tests/test_runtime/test_dflash_offline_launch.py" \
  "$SPEC/tests/test_utils/test_dflash_losses.py" \
  "$SPEC/tests/test_utils/test_dflash_mask.py" \
  "$SPEC/tests/test_scripts/test_prepare_llava_caption_hidden_states.py" \
  "$SPEC/tests/test_scripts/test_validate_hidden_state_cache.py" \
  "$SPEC/tests/test_scripts/test_preflight_llava_caption.py" \
  "$SPEC/tests/test_scripts/test_llava_launcher.py" \
  "$SPEC/tests/test_scripts/test_dflash_3layer_launcher.py" \
  tests/test_qwen25vl_dflash_compare.py \
  src/analyze/Validate_Sparrow_hypothesises/tests/test_dflash_distribution_replay.py \
  src/analyze/Validate_Sparrow_hypothesises/tests/test_visual10_paired_eval.py
```

GPU nghiệm thu trên B200 theo thứ tự **HF/SGLang cache parity một ảnh → forward/backward và tiny overfit → launcher smoke có save/resume → pilot ghép cặp → full train → VDC50**. Lượt code này chưa chạy các bước GPU đó để bảo toàn các tiến trình đang chạy. Khi B200 được cấp riêng, lưu logs/config/fingerprints theo [runbook B200](B200_TRAINING.md#4-từ-smoke-đến-full-train-và-đánh-giá).

`test_runtime/test_model_loading.py` chưa thu thập được trong venv dev hiện tại do thiếu `pydantic` v2. Nhánh warm-start được kiểm tra trong `test_hidden_state_layers.py`; để chạy test runtime rộng hơn, cài requirements của SpecForge vào venv tương ứng.
