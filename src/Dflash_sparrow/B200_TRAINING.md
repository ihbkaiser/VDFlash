# Runbook B200 cho Sparrow-style DFlash 7B

Dùng một node B200 với `Qwen/Qwen2.5-VL-7B-Instruct` BF16 làm target đóng băng. Các lệnh Phase 1 và B1 dùng launcher có sẵn trong repo. Launcher LLaVA nhận config E1/E2/V1/V2 đã resolve; hướng dẫn chạy nằm dưới đây. Xem [stack và phần code dùng lại](REUSE.md) để kiểm tra dependency và điều kiện tái sử dụng cache/checkpoint.

## 1. Chuẩn bị server

Chạy từ repository root. Đặt các biến dưới đây trong môi trường của job theo đường dẫn thực trên server.

| Biến | Giá trị |
| --- | --- |
| `B200_WORK_ROOT` | Thư mục ghi được trên storage của node, chứa venv, feature caches, checkpoints và logs |
| `TARGET_MODEL_PATH` | Thư mục snapshot local của `Qwen/Qwen2.5-VL-7B-Instruct`, dùng cùng một revision cho train và eval |
| `SOURCE_DATA` | File ShareGPT gốc đọc được bởi launcher Phase 1 |
| `SOURCE_LCS_JSONL` | LLaVA Visual Instruct Pretrain LCS JSONL gốc, chuẩn hóa tối thiểu thành `id`, `image`, `prompt`; response nguồn có sẵn sẽ bị bỏ qua khi sinh dữ liệu Sparrow |
| `SOURCE_JSONL` | Output Phase 2 do Qwen2.5-VL-7B-Instruct sinh, gồm prompt đã thêm instruction, response ≥1.000 từ và sidecar `.meta.json` |
| `IMAGE_ROOT` hoặc `IMAGE_ARCHIVE` | Ảnh đã giải nén hoặc archive; bước sinh response cần `IMAGE_ROOT` |
| `VDC_SOURCE_MANIFEST` / `VDC_VIDEO_ROOT` | Manifest VDC và thư mục chứa video để tạo cohort/calibration VDC50 |
| `B200_GPUS` | Số GPU B200 được cấp và đang visible, đặt theo job |

Dùng môi trường SpecForge Linux x86-64/Python 3.12 riêng. File requirements của repo chọn PyTorch 2.11.0 CUDA 13.0, Transformers 5.8.1 và SGLang 0.5.14. Cần driver hỗ trợ CUDA 13.0 và glibc từ 2.34 cho wheel SGLang. Giữ nguyên revision model, tokenizer và processor ở mọi bước. [Requirements SpecForge CU130](../train_Dflash_SpecForge/requirements-visual10-selfdistill-py312-cu130.txt) · [Hướng dẫn môi trường local](../train_Dflash_SpecForge/README_LOCAL.md#set-up-the-training-server-environment) · [Snapshot Qwen 7B](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)

```bash
export SPEC="$PWD/src/train_Dflash_SpecForge"
export PYTHONPATH="$SPEC:$PWD${PYTHONPATH:+:$PYTHONPATH}"
: "${B200_WORK_ROOT:?set B200_WORK_ROOT to a writable server path}"
: "${B200_GPUS:?set B200_GPUS to the number of allocated visible B200s}"
: "${TARGET_MODEL_PATH:?set TARGET_MODEL_PATH to the local Qwen 7B snapshot}"
export B200_GPUS TARGET_MODEL_PATH

export B200_ENV="$B200_WORK_ROOT/venv-specforge-cu130"
mkdir -p "$B200_WORK_ROOT"
nvidia-smi
getconf GNU_LIBC_VERSION
python3.12 -m venv "$B200_ENV"
export PYTHON_BIN="$B200_ENV/bin/python"
"$PYTHON_BIN" -m pip install -r "$SPEC/requirements-visual10-selfdistill-py312-cu130.txt"
"$PYTHON_BIN" -m pip check

"$PYTHON_BIN" - <<'PY'
import json
import os
from pathlib import Path

import sglang
import specforge
import torch
import transformers
from specforge.offline_capture.sglang_backend.capture import OfflineSGLangCaptureBackend
from transformers import AutoConfig

package = Path(specforge.__file__).resolve()
assert package.is_relative_to(Path(os.environ["SPEC"]).resolve()), package
print("specforge", package, "capture backend", OfflineSGLangCaptureBackend.__name__)
snapshot = Path(os.environ["TARGET_MODEL_PATH"]).resolve()
assert snapshot.is_dir(), snapshot
config = AutoConfig.from_pretrained(str(snapshot), local_files_only=True)
text_config = getattr(config, "text_config", config)
assert config.model_type == "qwen2_5_vl", config.model_type
assert (text_config.num_hidden_layers, text_config.hidden_size, text_config.vocab_size) == (28, 3584, 152064)
index_path = snapshot / "model.safetensors.index.json"
if index_path.is_file():
    weight_map = json.loads(index_path.read_text())["weight_map"]
    for key in ("model.embed_tokens.weight", "lm_head.weight"):
        assert key in weight_map, f"check model.embedding_key or model.lm_head_key: {key}"
        assert (snapshot / weight_map[key]).is_file(), weight_map[key]
count = int(os.environ["B200_GPUS"])
assert torch.cuda.device_count() == count, torch.cuda.device_count()
assert torch.version.cuda == "13.0", torch.version.cuda
for rank in range(count):
    device = torch.device("cuda", rank)
    print(rank, torch.cuda.get_device_name(rank), torch.cuda.get_device_capability(rank))
    assert "B200" in torch.cuda.get_device_name(rank)
    x = torch.ones((128, 128), device=device, dtype=torch.bfloat16)
    assert (x @ x)[0, 0].item() == 128
print(torch.__version__, transformers.__version__, sglang.__version__)
PY
```

Khi chạy test triển khai, cài thêm `"$PYTHON_BIN" -m pip install 'pytest>=8,<10'`. Nếu key trong checkpoint index khác YAML 7B, resolve key đúng từ snapshot và dùng cùng `model.embedding_key` / `model.lm_head_key` cho các nhánh. Giữ `pip freeze`, output preflight và config đã resolve cùng run logs. [Điểm cần kiểm tra trước full train](REUSE.md#4-điểm-cần-kiểm-chứng-trước-full-train)

### Profile khởi đầu

| Tham số | Phase 1 | Phase 2 |
| --- | --- | --- |
| Dữ liệu và supervision | ShareGPT 68K, final assistant turn | LLaVA LCS 68K, response trong manifest |
| Max sequence length | 2048 | 3072 |
| Epochs, seed | 6, 42 | 6, 42 |
| Optimizer recipe | LR `6e-4`, warmup `0.04`, max grad norm `1.0` | Cùng Phase 1, optimizer/scheduler khởi tạo mới |
| Train batch | Global 64, micro 2/GPU để smoke | Global 64, micro 2/GPU để smoke |
| Kỹ thuật train | BF16, `NO_SHARD`, FlexAttention, objective chunks 256 | Cùng Phase 1 |
| Objective | Weighted token CE, 512 anchors tối đa, gamma 7 | Cùng Phase 1 |
| Capture | SGLang TP 1, một replica trên mỗi GPU, capture batch 4/GPU để smoke | Cùng topology, mixed capture đọc 10 tầng |
| Checkpoint | Mỗi 1.000 optimizer steps, giữ 3 checkpoint | Cùng Phase 1 |

Micro-batch 2 và capture batch 4 là **điểm khởi đầu cho smoke**, cần đo VRAM và throughput trên server. Với world size 1/2/4/8, global batch 64 và micro 2 tương ứng accumulation 32/16/8/4. Launcher yêu cầu `global_batch % (world_size * micro_batch) == 0`. Nếu OOM khi capture, giảm capture batch. Nếu OOM khi train, giảm micro-batch hoặc objective chunk và giữ global batch 64 cho mọi nhánh. Chốt cùng profile sau smoke, trước khi chạy B1/E1/E2/V1/V2. [YAML 7B B200](../train_Dflash_SpecForge/examples/configs/qwen2.5-vl-7b-dflash-offline-b200.yaml)

Mỗi token chiếm **35.840 byte** cho cache 5-layer BF16 và **71.680 byte** cho raw10. Với 68.000 mẫu, giới hạn theo max length là **4,54 TiB** cho Phase 1 high-only ở 2048, **6,81 TiB** cho cache B1 5-layer ở 3072 và **13,62 TiB** cho cache Sparrow raw10 ở 3072. E1/E2/V1/V2 dùng chung một raw10 cache; reader tạo tensor train 5-layer trong RAM. Ước lượng dung lượng thực bằng tổng token sau truncation, rồi cộng ảnh, metadata, checkpoint và log. Dùng smoke để đo kích thước trước khi capture cả corpus.

## 2. Phase 1 và B1 qua launcher hiện có

Cấu hình text high-only 7B dùng `[18, 20, 22, 24, 26]`. Bắt đầu bằng Phase 1 mới nếu chưa có checkpoint đúng 7B depth 3 và đúng danh sách layer. Tách artifact roots, output roots và cache theo target revision, corpus và experiment. Đặt `B200_WORK_ROOT` riêng cho run nếu một trong các thuộc tính đó đổi.

```bash
export TEXT_LAYER_IDS=18,20,22,24,26
export SPECFORGE_DFLASH_DEPTH=3
export SPECFORGE_NUM_SAMPLES=68000
export SPECFORGE_NUM_EPOCHS=6
export SPECFORGE_GLOBAL_BATCH_SIZE=64
export SPECFORGE_MICRO_BATCH_SIZE=2
export SPECFORGE_CAPTURE_BATCH_SIZE=4
export SPECFORGE_FSDP_SHARDING=NO_SHARD
export SPECFORGE_OBJECTIVE_CHUNK_BLOCKS=256
export SPECFORGE_SAVE_INTERVAL=1000
export SPECFORGE_USE_LIGER=0
export SPECFORGE_COMPRESS=0
export SPECFORGE_RUN_SUFFIX=-sparrow7b-high-only-d3
export OUTPUT_ROOT="$B200_WORK_ROOT/checkpoints"

SOURCE_DATA="${SOURCE_DATA:?set ShareGPT input}" \
MODEL_7B="$TARGET_MODEL_PATH" \
ARTIFACT_ROOT="$B200_WORK_ROOT/phase1-high-only" \
SPECFORGE_PHASE1_TARGET_LAYER_IDS="$TEXT_LAYER_IDS" \
SPECFORGE_MAX_LENGTH=2048 \
bash "$SPEC/train_qwen25vl_dflash_sharegpt_68k.sh" \
  --models 7b --gpus "$B200_GPUS" --phase all

PHASE1_RUN_ID="qwen25vl-7b-dflash-sharegpt68k$SPECFORGE_RUN_SUFFIX"
export PHASE1_CHECKPOINT="$OUTPUT_ROOT/$PHASE1_RUN_ID/$PHASE1_RUN_ID-latest"
test -e "$PHASE1_CHECKPOINT"
```

Launcher Phase 1 hỗ trợ từng phase `data`, `capture` và `train`. Dùng `--phase train --resume` với cùng run khi đã có checkpoint. `-latest` là symlink đến checkpoint đã lưu. Kiểm tra metadata 7B, depth 3 và text layer IDs trước khi dùng làm warm-start. Với capture dở dang, `--phase capture --resume` cần metadata hợp lệ. Nếu job cũ dừng trước khi ghi metadata, giữ cache đó cho kiểm tra provenance và dùng root mới khi cần recapture. [Launcher ShareGPT](../train_Dflash_SpecForge/train_qwen25vl_dflash_sharegpt_68k.sh) · [Lưu ý resume capture](REUSE.md#4-điểm-cần-kiểm-chứng-trước-full-train)

Phase 1 theo bài báo là Text Alignment trên hội thoại đa lượt ShareGPT; giữ nguyên các lượt user/assistant và supervision lượt assistant cuối. Không nối instruction 1.000 từ vào Phase 1.

Nếu cần baseline B1, chạy khối sau khi đã chọn mốc và sinh JSONL Phase 2 ở mục 3, để prompt, response và số mẫu trùng với Sparrow. Chạy trong subshell để các biến riêng của B1 không ảnh hưởng đến lệnh Sparrow.

```bash
(
  : "${SOURCE_JSONL:?set generated Sparrow Phase 2 JSONL}"
  export SPECFORGE_PHASE2_TARGET_LAYER_IDS=18,20,22,24,26
  export SPECFORGE_DFLASH_DEPTH=3
  export ARTIFACT_ROOT="${STAGE_ROOT:?configure the Phase 2 stage first}/b1-high-only"
  bash "$SPEC/train_qwen25vl_dflash_llava_68k.sh" \
    --gpus "$B200_GPUS" --phase all
)
```

Lần đầu train B1 nạp weights từ `PHASE1_CHECKPOINT`. Launcher đặt `model.input_modality=qwen2_5_vl` cho Phase 2 để đọc feature cache với M-RoPE. Offline train đọc hidden states từ đĩa và chỉ nạp token embedding cùng LM head của target vào training model. Khi Phase 2 có checkpoint, `--phase train --resume` dùng trạng thái của run Phase 2. Với cache B1 có metadata khớp, `--phase capture --resume` dùng lại các record đã có. Dùng `--phase infer` cùng cấu hình để smoke inference một ảnh từ checkpoint B1. [Launcher LLaVA](../train_Dflash_SpecForge/train_qwen25vl_dflash_llava_68k.sh) · [Model provider](../train_Dflash_SpecForge/specforge/algorithms/model_providers.py)

## 3. Phase 2 cho Sparrow E1/E2/V1/V2

### Thứ tự chạy

| Ưu tiên | Biến thể | Câu hỏi thực nghiệm |
| --- | --- | --- |
| 1 | **E2 · Fixed mean** | Ứng viên chính. Trung bình năm tầng visual, giữ projector text từ Phase 1. |
| 2 | **E1 · Direct reuse** | Đối chứng trực tiếp cho E2. Dùng tầng visual giữa, giữ cùng projector text và RMSNorm. |
| 3 | **V1 · Shared FC** | Đo tác động của việc đưa cùng nhóm tầng giữa qua projector dùng chung. |
| 4 | **V2 · Separate FC** | Đo tác động của projector visual riêng khi so với V1 trên cùng dữ liệu. |

Chạy E2 qua smoke trước, rồi chạy E1 trên đúng cache đó. Chạy V1 và V2 tiếp để hoàn tất đối chứng. Các lượt pilot và full giữ cùng checkpoint Phase 1, dữ liệu, target và cấu hình batch cho cả bốn biến thể.

Phase 2 kiểm tra số dòng của manifest với `SPECFORGE_NUM_SAMPLES` ngay cả khi chạy riêng `--phase train`. Dùng artifact root riêng và đặt số mẫu tương ứng cho smoke, pilot và full run. Cache B1 mới lưu fingerprint của target; cache B1 cũ chỉ kiểm được đường dẫn snapshot. Capture lại cache B1 cũ nếu snapshot có thể đã bị thay tại cùng đường dẫn.

Launcher `--draft-config FILE` dùng config xuyên suốt preflight, capture, cache validation, train và infer. E1/E2/V1/V2 dùng chung một raw10 feature cache. Capture ghi 10 tầng mỗi token; reader repack 5 tầng theo mask/config trước khi train. Capture yêu cầu TP=1 và scale bằng data-parallel GPUs. Khi dùng `--resume`, preflight tính dung lượng cho row thiếu/hỏng và các file tạm của writer để một row cần sửa không bị chặn bởi ước lượng toàn bộ corpus.

### Chọn quy mô của lượt chạy

Chạy từ repo root sau khi thiết lập môi trường ở mục 1 và có `PHASE1_CHECKPOINT` hợp lệ từ mục 2. Lần đầu giữ `RUN_STAGE=smoke`. Khi chọn `pilot` hoặc `full`, chạy lại khối cấu hình trong shell mới và đặt `SOURCE_LCS_JSONL` trỏ tới đúng tập đầu vào của mốc đó.

```bash
export RUN_STAGE=smoke   # smoke | pilot | full
case "$RUN_STAGE" in
  smoke) export SPECFORGE_NUM_SAMPLES=128 SPECFORGE_NUM_EPOCHS=1
         export SPECFORGE_SAVE_INTERVAL=1 SPECFORGE_LOG_INTERVAL=1 ;;
  pilot) export SPECFORGE_NUM_SAMPLES=3968 SPECFORGE_NUM_EPOCHS=1
         export SPECFORGE_SAVE_INTERVAL=25 SPECFORGE_LOG_INTERVAL=10 ;;
  full)  export SPECFORGE_NUM_SAMPLES=68000 SPECFORGE_NUM_EPOCHS=6
         export SPECFORGE_SAVE_INTERVAL=1000 SPECFORGE_LOG_INTERVAL=100 ;;
  *)     echo "RUN_STAGE must be smoke, pilot or full" >&2; return 2 2>/dev/null || exit 2 ;;
esac

export STAGE_ROOT="$B200_WORK_ROOT/phase2-sparrow-$RUN_STAGE"
export ARTIFACT_ROOT="$STAGE_ROOT/raw10"
export OUTPUT_ROOT="$STAGE_ROOT/checkpoints"
export SPECFORGE_RUN_SUFFIX="-$RUN_STAGE"
export SPECFORGE_MODEL_SIZE=7b
export SPECFORGE_LLAVA_PROMPT_PROFILE=sparrow_phase2
export SPECFORGE_MAX_LENGTH=3072
export SPECFORGE_GLOBAL_BATCH_SIZE=64 SPECFORGE_MICRO_BATCH_SIZE=2
export SPECFORGE_CAPTURE_BATCH_SIZE=4
export SPECFORGE_FSDP_SHARDING=NO_SHARD SPECFORGE_ATTENTION_BACKEND=flex_attention
export SPECFORGE_OBJECTIVE_CHUNK_BLOCKS=256
export SPECFORGE_USE_LIGER=0 SPECFORGE_COMPRESS=0 SKIP_PREFLIGHT=0
unset SPECFORGE_PHASE2_TARGET_LAYER_IDS SPECFORGE_DFLASH_DEPTH SPECFORGE_DATA_CACHE_ROOT
unset IMAGE_ARCHIVE   # Mục này dùng IMAGE_ROOT đã giải nén.
test -e "${PHASE1_CHECKPOINT:?set a compatible Phase 1 checkpoint}"
```

### Prompt và response theo bài báo

Phụ lục C.2 (trang ACL 9941) quy định Phase 2 dùng LLaVA Visual Instruct Pretrain LCS, nối nguyên văn `Please answer with at least 1000 words` vào prompt gốc và dùng target VLM sinh response dài. Bước sinh bên dưới dùng cùng snapshot `TARGET_MODEL_PATH` với capture; trường response có sẵn trong dữ liệu LLaVA bị bỏ qua. Manifest Sparrow chỉ nhận output có sidecar provenance hợp lệ và response đủ 1.000 từ.

```bash
export SOURCE_LCS_JSONL="${SOURCE_LCS_JSONL:?set original LLaVA LCS JSONL}"
: "${IMAGE_ROOT:?response generation requires an extracted image root}"
export SOURCE_JSONL="$STAGE_ROOT/llava_lcs_qwen_long.jsonl"
mkdir -p "$(dirname "$SOURCE_JSONL")"

"$PYTHON_BIN" "$PWD/src/Dflash_sparrow/generate_phase2_responses.py" \
  --input "$SOURCE_LCS_JSONL" --output "$SOURCE_JSONL" \
  --target-model-path "$TARGET_MODEL_PATH" --image-root "$IMAGE_ROOT" \
  --expected-records "$SPECFORGE_NUM_SAMPLES" --max-new-tokens 2048 --resume
```

Generator chạy greedy, ghi từng dòng để có thể tiếp tục bằng `--resume`, và dừng nếu câu trả lời ngắn hơn 1.000 từ hoặc chạm trần token. Paper quy định instruction và việc dùng target sinh câu trả lời dài; greedy và `--max-new-tokens 2048` là mặc định triển khai có thể điều chỉnh, không phải decoding parameters được paper chỉ định. Sidecar lưu lại các giá trị này để lần resume/manifest không trộn lẫn generation contracts. Preflight cũng dừng nếu `SPECFORGE_MAX_LENGTH` sẽ cắt bất kỳ response nào; khi đó tăng max length và tính lại dung lượng cache trước khi capture. Phase 1 ShareGPT không đi qua generator này.

### Capture một lần và train E2 → E1 → V1 → V2

Chạy `data` và `capture` một lần với preset E2. Cả bốn biến thể đọc cùng `ARTIFACT_ROOT/hidden_states`. Gọi từng khối dưới đây sau khi khối trước chạy thành công.

```bash
export SPARROW_CONFIG_DIR="$PWD/src/Dflash_sparrow/configs"
sparrow() {
  local variant=$1
  shift
  bash "$SPEC/train_qwen25vl_dflash_llava_68k.sh" \
    --gpus "$B200_GPUS" \
    --draft-config "$SPARROW_CONFIG_DIR/qwen2.5-vl-7b-sparrow-${variant}.json" "$@"
}

sparrow e2 --phase data &&
  sparrow e2 --phase capture &&
  sparrow e2 --phase train
```

Ở mốc smoke, chạy `sparrow e2 --phase infer` để xem kết quả Full/Cut trên ảnh trước khi tiếp tục. Dùng các kiểm tra HF/SGLang và tiêu chí smoke ở mục 4 trước khi tăng quy mô.

```bash
sparrow e1 --phase train &&
  sparrow v1 --phase train &&
  sparrow v2 --phase train
```

Nếu job dừng giữa chừng, giữ nguyên các biến môi trường của lượt chạy. Ví dụ, dùng `sparrow e2 --phase capture --resume` để tiếp tục capture, hoặc `sparrow e2 --phase train --resume` để nạp checkpoint Phase 2 của E2. Chạy resume từ một checkpoint còn bước train để xác minh optimizer tiếp tục. Resume từ checkpoint cuối chỉ xác minh việc nạp checkpoint.

`--phase train --resume` resumes the Phase 2 checkpoint and optimizer state for the same variant. The launcher requires a complete cache before train and after capture. Completion records include manifest/cache fingerprints and exact feature coverage. Full validation reads every feature record and checks its archive/gzip integrity; raw10 also checks each record's schema, dtype and shape, then atomically writes `payload_integrity.json`. Training reuses that validation only while manifest/metadata fingerprints and every feature file's size, mtime, ctime, device and inode remain unchanged. A missing or stale marker triggers a new full scan before training. The first full scan reads the whole cache, so budget for one sequential read of up to 6.81 TiB for B1 or 13.62 TiB for Sparrow raw10 at the 3072-token upper bound. The marker is local to the filesystem identity; copying the cache to another filesystem invalidates it and causes a safe rescan. New Sparrow captures use raw10 schema v4; the fingerprint covers the saved layer universe and provenance, not the selected visual/text partition. Preprocessing provenance includes a SHA-256 of every referenced image so replacing bytes at the same relative path requires recapture. Keep `ARTIFACT_ROOT` the same across E1/E2/V1/V2 to share `ARTIFACT_ROOT/hidden_states`; the separate SpecForge dataset cache may remain variant-specific. The source fingerprint hashes descriptor JSON and tracks weight shards by filename, size, and mtime. Existing packed mixed schema v3 caches remain readable with the exact layer lists they record; they cannot be expanded to raw10 because discarded layer values are absent. Do not change `SPECFORGE_COMPRESS` mid-capture; the validator rejects duplicate compressed/uncompressed record indices. `--phase infer` runs Full and Cut on an image for Sparrow; use the video replay runner below for video evaluation.

Lấy tên run ở dòng `[config] run_id=...` và checkpoint từ `$OUTPUT_ROOT/<run_id>/<run_id>-latest`. Launcher tách data cache và checkpoint theo biến thể. Dùng artifact root mới khi thay target snapshot, manifest, processor hoặc tập layer capture.

## 4. Từ smoke đến full train và đánh giá

| Mốc | Việc làm và bằng chứng |
| --- | --- |
| Kiểm tra capture | Chạy một mẫu ảnh theo cùng prompt/tokenization trên HF và SGLang, so raw10 tensors tại các decoder boundaries đã chọn. Đối chiếu mask và M-RoPE ở từng vị trí. Xác nhận BF16, 35.840 raw features/token, reader repack đúng 17.920 train features/token, metadata và record IDs. |
| Kiểm tra model | Text-only output của E1/E2/V1/V2 ngay sau warm-start phải khớp với Phase 1 trong tolerance của cùng backend/dtype. Trên miniset multimodal, loss hữu hạn, FC text của E1/E2 và hai projection của V2 nhận gradient và loss giảm khi train lặp. |
| Smoke launcher trên B200 | Dùng artifact roots riêng, manifest nhỏ và cùng warm-start. Chọn đủ record hợp lệ để có ít nhất hai optimizer steps theo global batch, ví dụ 128 record với global batch 64. Chạy capture → train → save/resume → image/video Full/Cut. Đặt `SPECFORGE_SAVE_INTERVAL=1` cho smoke. Xác nhận `visual_tokens_retained=0` dưới Cut và token IDs khớp target-only. |
| Pilot | Dùng cùng subset LLaVA đúng 3.968 mẫu và một epoch cho B1/E1/E2/V1/V2. Với global batch 64, số này tạo đủ cửa sổ gradient hoàn chỉnh ở world size 1/2/4/8. Ghi VRAM, throughput, thời gian I/O, kích thước cache và acceptance ở 400/25K trên cohort pilot. Đặt `SPECFORGE_NUM_SAMPLES=3968` và subset JSONL phải có đúng 3.968 record. |
| Full train | Dùng đủ 68K và recipe sáu epochs đã khóa. Kiểm tra coverage cache, recipe, checkpoint revision và fingerprints. Giữ B1/E1/E2/V1/V2 cùng optimizer steps và dữ liệu. |
| VDC50 | Chạy target-only và B1/E1/E2/V1/V2 Full/Cut ở bốn budget bằng paired cached evaluator. Kiểm tra matched token IDs, runtime errors và coverage trước khi diễn giải paired contrasts. Kiểm tra peak memory ở 25K. Dùng distribution replay để phân tích first-rejection. [Paired evaluator](../analyze/Validate_Sparrow_hypothesises/run_visual10_paired_eval.py) · [Replay runner](../analyze/Validate_Sparrow_hypothesises/run_dflash_distribution_replay.py) · [Tiêu chí đánh giá](README.md#4-đánh-giá-trên-b200) |

### Lệnh đánh giá VDC50 cho B1/E1/E2/V1/V2

Trước hết tạo calibration trên cùng target revision. Tệp output gồm `calibration.jsonl` và `cohort_manifest.jsonl`; yêu cầu đủ 50 video được calibrate ở cả bốn budget. Nếu đã có artifact với đúng target, manifest và video root, dùng lại artifact đó.

```bash
export VDC_CALIBRATION_DIR="$B200_WORK_ROOT/vdc50-calibration-qwen25vl-7b"
"$PYTHON_BIN" -m src.analyze.Validate_Sparrow_hypothesises.calibrate_visualcut_vdc50 \
  --manifest "$VDC_SOURCE_MANIFEST" \
  --video-root "$VDC_VIDEO_ROOT" \
  --target-model "$TARGET_MODEL_PATH" \
  --output-dir "$VDC_CALIBRATION_DIR" \
  --minimum-samples 50

export VDC_MANIFEST="$VDC_CALIBRATION_DIR/cohort_manifest.jsonl"
export VDC_CALIBRATION="$VDC_CALIBRATION_DIR/calibration.jsonl"
```

Materialize B1 depth 3 với đúng text layers đã dùng khi train. Dùng `training_state.pt` bên trong `*-latest` của từng run; evaluator resolve symlink thành state path cố định trước khi load. Lấy checkpoint của từng biến thể từ log `[config] run_id=...` và kiểm tra chúng đều thuộc target/revision, layer lists, depth 3, block size 16 tương ứng.

```bash
export EVAL_ROOT="$B200_WORK_ROOT/vdc50-eval-sparrow7b"
mkdir -p "$EVAL_ROOT"
export B1_EVAL_CONFIG="$EVAL_ROOT/qwen2.5-vl-7b-b1.json"
"$PYTHON_BIN" "$SPEC/scripts/resolve_dflash_config.py" \
  --input "$SPEC/configs/qwen2.5-vl-7b-dflash.json" \
  --output "$B1_EVAL_CONFIG" \
  --phase phase2 \
  --target-layer-ids "$TEXT_LAYER_IDS" \
  --draft-num-hidden-layers 3

export E1_CONFIG="$PWD/src/Dflash_sparrow/configs/qwen2.5-vl-7b-sparrow-e1.json"
export E2_CONFIG="$PWD/src/Dflash_sparrow/configs/qwen2.5-vl-7b-sparrow-e2.json"
export V1_CONFIG="$PWD/src/Dflash_sparrow/configs/qwen2.5-vl-7b-sparrow-v1.json"
export V2_CONFIG="$PWD/src/Dflash_sparrow/configs/qwen2.5-vl-7b-sparrow-v2.json"
: "${B1_CHECKPOINT:?set B1 training_state.pt path}"
: "${E1_CHECKPOINT:?set E1 training_state.pt path}"
: "${E2_CHECKPOINT:?set E2 training_state.pt path}"
: "${V1_CHECKPOINT:?set V1 training_state.pt path}"
: "${V2_CHECKPOINT:?set V2 training_state.pt path}"
```

Tạo target config đánh giá từ `config_qwen25vl_7b.json`, nhưng đặt `target_model` thành snapshot local đã dùng cho train/calibration. Dùng cùng video reader và revision. Ví dụ sau lưu bản riêng dưới `EVAL_ROOT`:

```bash
export TARGET_EVAL_CONFIG="$EVAL_ROOT/target_qwen25vl_7b.json"
"$PYTHON_BIN" - "$PWD/src/train_VLM/config_qwen25vl_7b.json" \
  "$TARGET_EVAL_CONFIG" "$TARGET_MODEL_PATH" <<'PY'
import json
import sys

source, destination, target_model = sys.argv[1:]
with open(source, encoding="utf-8") as handle:
    config = json.load(handle)
config["target_model"] = target_model
config["target_revision"] = None
config["mixed_precision"] = "bf16"
config["video_reader"] = "decord"
config["target_attn_implementation"] = "sdpa"
with open(destination, "w", encoding="utf-8") as handle:
    json.dump(config, handle, indent=2)
    handle.write("\n")
PY

"$PYTHON_BIN" src/analyze/Validate_Sparrow_hypothesises/run_visual10_paired_eval.py \
  --dataset vdc \
  --manifest "$VDC_MANIFEST" \
  --calibration "$VDC_CALIBRATION" \
  --budgets 400 3000 13000 25000 \
  --target-config "$TARGET_EVAL_CONFIG" \
  --model-variant "B1:$B1_EVAL_CONFIG:$B1_CHECKPOINT" \
  --model-variant "E1:$E1_CONFIG:$E1_CHECKPOINT" \
  --model-variant "E2:$E2_CONFIG:$E2_CHECKPOINT" \
  --model-variant "V1:$V1_CONFIG:$V1_CHECKPOINT" \
  --model-variant "V2:$V2_CONFIG:$V2_CHECKPOINT" \
  --device cuda:0 \
  --max-new-tokens 128 \
  --warmup-samples 1 \
  --attn-implementation sdpa \
  --output-dir "$EVAL_ROOT/results"
```

Không truyền `--arms` thì runner tự tạo mười nhánh B1/E1/E2/V1/V2 × Full/Cut. `samples.jsonl` lưu từng video × budget, target/spec output hashes và parity, effective/proposal acceptance, ESR/DSR, timings và peak KV. `summary.json` có coverage, paired bootstrap Cut−Full và cùng-condition contrasts giữa các variant (gồm E2-Cut − E1-Cut và V2-Cut − V1-Cut) riêng theo budget. `run_config.json` khóa target config, calibration, model configs, checkpoint state files, budgets và arms; thay đổi nào cũng cần output directory mới. Nếu parity hoặc coverage không đạt, sửa nguyên nhân trước khi diễn giải metric. B200 smoke chưa thay cho full cohort; kiểm tra output directory sau khi command hoàn tất.

Lưu resolved configs, commit, model revision, manifest/cache fingerprints, checkpoint path, seed, GPU model/count, VRAM, runtime versions và số steps bên cạnh mỗi run. Giữ model, dữ liệu, cache, checkpoint và log trong storage của server.
