# MSD visual-context cut trên Qwen2-VL-7B-Instruct

## Kết luận nhanh

Đã chạy lại cohort trên **Colab L4** với target `Qwen/Qwen2-VL-7B-Instruct` và checkpoint MSD do tác giả cung cấp `lucylyn/MSD-Qwen2VL-7B-Instruct`. Bản chạy đã sửa trace acceptance, bật author MSD mode, hỗ trợ video-pad của Qwen2-VL và giới hạn chính xác số token đầu ra.

- Toàn bộ **25/25 video** đạt prefill parity; cả Full và Cut khớp target greedy **25/25**, mỗi output đúng 48 token.
- Acceptance trên nhóm target token thuộc top quartile visual attention: **Full 66,0%, Cut 67,0%**; chênh lệch pooled **+1,00 điểm phần trăm**. Paired bootstrap theo video: **+1,70 pp, 95% CI [−0,24; +4,04]**. CI còn chứa 0, nên thực nghiệm **chưa xác nhận Cut tăng acceptance**.
- `τ_effective`: Full **3,683**, Cut **3,707**; Δ **+0,023** token/vòng, 95% CI **[−0,031; +0,082]**.
- Với ba lần đo mỗi chế độ và lấy median theo video, speedup so với target AR là **1,68× Full** và **1,70× Cut**; paired bootstrap CI lần lượt **[1,63; 1,73]×** và **[1,64; 1,75]×**. Cut so với Full là **1,010× [0,998; 1,023]**; chưa có bằng chứng Cut nhanh hơn Full.

Vì vậy, kết quả đã trả lời được hai phần: **MSD đạt speedup so với target AR trong cấu hình Colab L4 này; riêng visual-context cut chưa cho thấy cải thiện acceptance có ý nghĩa theo tiêu chí đã đăng ký.** Đây là kết quả về acceptance/tốc độ, không phải đánh giá độ đúng câu trả lời.

## 1. Câu hỏi và hai điều kiện

Thử nghiệm kiểm tra liệu bỏ các vị trí video thô khỏi chuỗi đầu vào của drafter MSD có làm thay đổi acceptance của các token target nhận visual attention cao hay không.

| Điều kiện | Drafter MSD | Target verifier |
|---|---|---|
| **Full** | Nhận đầy đủ các vị trí `<|video_pad|>` và đặc trưng video | Nhận toàn bộ video |
| **Cut** | Bỏ tất cả vị trí `<|video_pad|>` khỏi draft sequence | Vẫn nhận toàn bộ video |

**Cách hiểu quan trọng:** Cut là cắt raw video-pad slots khỏi draft sequence. Các target hidden states được giữ tại vị trí văn bản vẫn được tính từ target đã nhìn thấy video. Vì vậy đây không phải phép ablation “drafter không nhận bất kỳ thông tin video nào”.

## 2. Thiết lập thực nghiệm

| Thành phần | Thiết lập đã chạy |
|---|---|
| Target/verifier | `Qwen/Qwen2-VL-7B-Instruct`, 28 decoder layers; revision `eed13092ef92e448dd6875b2a00151bd3f7db0ac` |
| Draft | Author checkpoint `lucylyn/MSD-Qwen2VL-7B-Instruct`; revision `c764d2ebd9b45d86dbf7960bffc918806c015234`; EAGLE runtime depth 4, top-k 8 |
| Colab GPU | NVIDIA L4, 23,659,151,360 byte VRAM; CUDA 13.0; PyTorch 2.11.0; Transformers 4.49.0; Accelerate 1.3.0; bitsandbytes 0.50.2 |
| Compute units | Balance 192,65 trước run, 192,12 sau run; khoảng **0,53 CU** đã dùng; sau stop còn 0 active assignment |
| Precision | Target nạp NF4 4-bit, phép tính FP16; `device_map=auto` trên một L4 |
| Dataset | 25 video đầu của `VideoDetailCaption/subset_manifest.jsonl`, 3,0–96,4 giây; natural prompt |
| Video preprocessing | 8 FPS, tối đa 16 frame, `max_pixels=100352`; input dài **939–1.003 token** (text + visual), trong đó **896–960 visual token** |
| Output | Greedy decoding, giới hạn 48 token; final speculative round được cắt theo số token còn lại, không vượt cap |
| Author mode | `temp_cache.use_msd=True`; nhánh local xử lý các video-pad ID `151656`, bao gồm vị trí visual rải rác |
| Timing | Mỗi video chạy target AR 3 lần, Full 3 lần, Cut 3 lần; dùng median theo video; thứ tự Full/Cut luân phiên theo repeat và cân bằng theo sample ID |
| Attention | Visual-attention mass trên các head tại decoder block index 14 (0-based), tại query dự đoán output token |
| Bootstrap | 30.000 lần resample theo video, seed `20261023` |

Target attention được tính bằng một teacher-forced target forward riêng trên chuỗi output greedy. Output token `i` ghép với query `prompt_length − 1 + i`. Acceptance lại được lấy từ trace EAGLE thật trong lượt verify. Do đó attention là phép đo target-aligned trên output đã biết, không phải tensor attention được lưu trực tiếp từ từng lượt verify speculative.

## 3. Kết quả

![Phân bố target visual attention và acceptance theo nhóm](figures/figure11_msd7b_colab_corrected_attention_acceptance.png)

*Hình 11. Visual-attention mass của 1.200 target output token và acceptance MSD theo nhóm attention. Nhóm top quartile được chọn bằng ngưỡng P75.*

![Paired bootstrap cho acceptance, tau và E2E speedup](figures/figure12_msd7b_colab_corrected_paired_effects.png)

*Hình 12. Paired bootstrap trên 25 cặp khớp chính xác target. Với `T_AR/T_MSD`, tỷ số trên 1 nghĩa là MSD nhanh hơn target AR. Với `T_Full/T_Cut`, tỷ số trên 1 nghĩa là Cut nhanh hơn Full.*

### 3.1 Acceptance theo target visual attention

Ngưỡng attention được tính trên 1.200 target output token: P50 = **5,483**, P75 = **7,833**, P90 = **10,306**. Cohort có đúng 300 token ở nhóm `≥P75`.

| Nhóm attention | Token | Full | Cut | Cut − Full (pooled) |
|---|---:|---:|---:|---:|
| Low `<P50` | 600 | 72,0% | 72,2% | +0,2 pp |
| Medium `P50–P75` | 300 | 80,3% | 79,3% | −1,0 pp |
| Heavy `P75–P90` | 180 | 69,4% | 71,7% | +2,2 pp |
| Ultra-heavy `≥P90` | 120 | 60,8% | 60,0% | −0,8 pp |
| **Top quartile `≥P75`** | **300** | **66,0%** | **67,0%** | **+1,0 pp** |
| Tất cả output token | 1.200 | 72,58% | 72,67% | +0,08 pp |

Pooled acceptance gộp token qua video. Metric primary là trung bình của chênh lệch rate Cut−Full tính riêng theo từng video:

| Metric | Estimate | 95% paired-video bootstrap CI | Kết luận |
|---|---:|---:|---|
| Top-quartile Cut − Full | +1,70 pp | [−0,24; +4,04] pp | Chưa xác nhận acceptance tăng |
| All-output Cut − Full | +0,08 pp | [−0,33; +0,50] pp | Không thấy thay đổi rõ |

Điểm ước lượng top-quartile dương nhưng CI đi qua 0. Vì vậy không diễn giải mức +1 pp pooled như một hiệu quả đã được xác nhận.

### 3.2 Acceptance length và tốc độ

| Metric | Full | Cut | Paired difference / ratio | 95% bootstrap CI |
|---|---:|---:|---:|---:|
| `τ_effective` (token hiệu dụng/vòng) | 3,683 | 3,707 | Cut − Full: +0,023 | [−0,031; +0,082] |
| E2E speedup so với target AR | — | — | `T_AR/T_Full`: **1,677×** | [1,628; 1,727] |
| E2E speedup so với target AR | — | — | `T_AR/T_Cut`: **1,695×** | [1,637; 1,753] |
| Cut so với Full | — | — | `T_Full/T_Cut`: **1,010×** | [0,998; 1,023] |

Trên 25 video, median của các median E2E theo video là khoảng **3,02 giây cho target AR**, **1,79 giây cho Full**, **1,78 giây cho Cut**. Bootstrap interval của `T_AR/T_Full` và `T_AR/T_Cut` nằm trên 1 trong cấu hình đã đo; tỷ số Full/Cut thì không. Thời gian phụ thuộc phần cứng và quantization, nên không suy rộng speedup này sang GPU khác.

## 4. Kiểm tra tính hợp lệ của lần chạy

| Gate | Kết quả |
|---|---|
| Dùng đúng target và revision | Pass: Qwen2-VL-7B-Instruct, 28 layer |
| Dùng author checkpoint và revision | Pass: `lucylyn/MSD-Qwen2VL-7B-Instruct` |
| Chạy thật trên Colab GPU | Pass: NVIDIA L4, CUDA available |
| Author MSD path | Pass: `temp_cache.use_msd=True` trong decode; được khôi phục sau lượt chạy |
| Video-pad trong draft | Pass: xử lý `151656`, bảo toàn đặc trưng target tại video-pad positions; vị trí rải rác không bị giả định là một image span liền nhau |
| Dataset | Pass: đúng 25 sample đầu manifest, đủ 25 video files |
| Native target prefill parity | Pass: 25/25, mọi max logit error ≤ 0,005 |
| Target-output parity | Pass: Full 25/25 và Cut 25/25 bằng target greedy đủ 48 token |
| Output cap | Pass: không arm nào vượt 48 token; mọi trace bao phủ đúng toàn bộ output |
| Acceptance position map | Pass: root token mỗi round là target fallback; accepted draft proposals bắt đầu ở vị trí kế tiếp |
| Repeat determinism | Pass: ba lần lặp cho từng chế độ cho cùng output và acceptance trace |
| Row status | Pass: 25/25 `status=ok`; log có 6 preprocessing warnings, không có traceback, CUDA OOM hoặc row error |

### Những lỗi của lần chạy cũ đã được sửa

Raw artifacts của lần chạy trước được giữ nguyên nhưng các số trong báo cáo cũ không còn là kết luận của thực nghiệm này:

1. Acceptance mapping gán root token của mỗi round thành draft-accepted. Đúng ra root là token target chọn; các accepted proposal nằm sau root. Mapping mới có regression test và runtime kiểm tra tổng token trace bằng output length.
2. `temp_cache.use_msd` mặc định `False`; lần chạy mới bật author mode và khôi phục trạng thái sau decode.
3. Nhánh vendored MSD giả định `image_pad=151655`; video Qwen2-VL dùng `video_pad=151656`. Lần chạy mới thêm xử lý video-pad theo mask vị trí và test bảo toàn target visual features.
4. Điều kiện dừng cũ là `new_token > max_new_tokens`, nên có thể thêm cả một block vượt cap. Lần chạy mới giới hạn số proposal được commit trong round cuối và dừng trước tree rebuild tiếp theo.
5. Lần chạy cũ chỉ đo một lượt mỗi arm và không có cohort parity đầy đủ. Lần mới đo ba lượt AR/Full/Cut mỗi video; cả 25 cặp khớp target.

Các con số `66,42% → 77,37%` trong bản báo cáo trước bị lệch do acceptance mapping cũ và không được trộn với kết quả corrected bên trên.

## 5. Đánh giá kết quả

### CONFIRMED

- Corrected Colab study hoàn tất đúng protocol: 25 video, 25/25 prefill parity, 25/25 target-output parity cho mỗi arm, ba lần đo mỗi điều kiện. Evidence: raw JSONL, run log và environment manifest bên dưới.
- Trong phép đo đã đăng ký trên Colab L4, các tỷ số E2E `T_AR/T_Full=1,677× [1,628; 1,727]` và `T_AR/T_Cut=1,695× [1,637; 1,753]` đều có bootstrap CI trên 1. Đây là kết quả timing của cấu hình L4/NF4/FP16 này.

### EXPLORATORY

- Cut có điểm ước lượng acceptance top-quartile cao hơn Full **+1,70 pp**, nhưng 95% CI **[−0,24; +4,04]** chứa 0. Primary hypothesis “Cut làm tăng acceptance” chưa được xác nhận.
- `τ_effective` tăng khoảng **+0,023** token/vòng; CI chứa 0.
- Full/Cut E2E ratio **1,010× [0,998; 1,023]** không cho thấy Cut nhanh hơn Full một cách rõ ràng.

### FAILED / INCOMPLETE

- Không có sample thiếu hoặc job lỗi.
- Tiêu chí thành công primary không đạt vì CI của top-quartile acceptance chứa 0.
- Không đo answer accuracy. Attention được thu từ teacher-forced target pass thay vì lưu trực tiếp trong từng block verify.

### HIGHEST VERIFIED RUNG

**R7 — result review**, sau khi hoàn tất cohort R6 25 video, kiểm tra parity/trace độc lập, tính bootstrap và tạo figures. Kết quả: thực nghiệm hợp lệ; acceptance improvement chưa được xác nhận.

### EVIDENCE GAPS

- Target dùng NF4 4-bit trên một L4; cần cùng protocol trên target precision khác nếu muốn khẳng định tính bền vững giữa precision/hardware.
- Cut vẫn nhận hidden states từ target đã nhìn video tại các text positions còn giữ. Chưa thử biến thể “không có thông tin video trong bất kỳ draft feature nào”.
- Attention là teacher-forced target-aligned pass; chưa capture tensor attention ngay trong verify block.
- Acceptance không đo semantic answer quality.

### RECOMMENDED NEXT

Nếu mục tiêu là kiểm tra raw visual-slot removal theo Figure 1(b), bước tiếp theo hữu ích nhất là lặp cùng protocol ở precision/hardware khác. Nếu mục tiêu là “drafter không được biết video”, đó là ablation khác: cần tạo draft conditioning không giữ full-video-conditioned target hidden states và đánh giá riêng.

## 6. Artifacts và tái lập

- Corrected raw rows: [`msd_qwen2vl7b_author_visual_verification_colab_corrected.jsonl`](../../results/22_10_26/msd_qwen2vl7b_author_visual_verification_colab_corrected.jsonl)
- Bootstrap summary: [`msd_qwen2vl7b_author_visual_verification_colab_corrected_summary.json`](../../results/22_10_26/msd_qwen2vl7b_author_visual_verification_colab_corrected_summary.json)
- Colab execution log: [`msd_qwen2vl7b_author_visual_verification_colab_corrected.jsonl.log`](../../results/22_10_26/msd_qwen2vl7b_author_visual_verification_colab_corrected.jsonl.log)
- GPU/library/model environment: [`msd_visual_cut_colab_environment.json`](../../results/22_10_26/msd_visual_cut_colab_environment.json)
- Cohort, model revisions, archive and source hashes: [`msd_visual_cut_colab_run_manifest.json`](../../results/22_10_26/msd_visual_cut_colab_run_manifest.json)
- One-video R2 pilot: [`msd_qwen2vl7b_visual_cut_colab_pilot.jsonl`](../../results/22_10_26/msd_qwen2vl7b_visual_cut_colab_pilot.jsonl)
- Corrected runner: [`run_msd_visual_verification_7b.py`](../../scripts/run_msd_visual_verification_7b.py)
- Colab setup/run helpers: [`colab_msd_visual_cut_setup.py`](../../scripts/colab_msd_visual_cut_setup.py), [`colab_msd_visual_cut_run.py`](../../scripts/colab_msd_visual_cut_run.py)
- Video-pad patch: [`cnets.py`](../../externals/MSD/EAGLE/eagle/model/cnets.py); trace/runtime and cap logic: [`runtime.py`](../../src/analyze/Validate_Sparrow_hypothesises/runtime.py)
- Corrected figures: [`figure11_msd7b_colab_corrected_attention_acceptance.png`](figures/figure11_msd7b_colab_corrected_attention_acceptance.png), [`figure12_msd7b_colab_corrected_paired_effects.png`](figures/figure12_msd7b_colab_corrected_paired_effects.png)
- Figure generator: [`plot_msd_visual_verification_7b.py`](../../scripts/plot_msd_visual_verification_7b.py)
- Focused regression tests: [`test_msd_acceptance_positions.py`](../../tests/test_msd_acceptance_positions.py), [`test_msd_qwen2vl_video_fusion.py`](../../tests/test_msd_qwen2vl_video_fusion.py), [`test_msd_acceptance_trace.py`](../../tests/test_msd_acceptance_trace.py)
- Superseded raw run, preserved for audit: [`msd_qwen2vl7b_author_visual_verification.jsonl`](../../results/22_10_26/msd_qwen2vl7b_author_visual_verification.jsonl)
