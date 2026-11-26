# Kế hoạch đo coherence của DFlash khi sinh toàn bộ output không verification

**Trạng thái:** Đã chạy pilot hiệu chuẩn và các pha tự động của cohort chính trên 33 mẫu đủ calibration. Chưa đủ 50 mẫu như kế hoạch; judge coherence đang chạm sàn điểm và cần chấm mù bằng người trước khi kết luận.

## 1. Câu hỏi và các giả thuyết

Text consistency trong nghiên cứu này là tính liên kết và mạch lạc của chuỗi draft đề xuất: cấu trúc câu, chủ thể/đại từ, liên kết giữa mệnh đề và tính nhất quán nội bộ. Không dùng acceptance làm định nghĩa coherence.

- H-C: giảm explicit visual context của draft cải thiện coherence của toàn bộ output do draft tự sinh.
- H-A: cùng mức retention đó cải thiện acceptance khi chạy speculative decoding chuẩn.
- H-S: các vị trí thực sự phụ thuộc visual chiếm tỷ lệ nhỏ trong output; đây là tiền đề cần đo thêm, không coi là điều đã được xác nhận.

H-C và H-A là hai nghiên cứu liên quan nhưng có outcome khác nhau. Cả hai cùng đúng sẽ hỗ trợ cơ chế đề xuất; chưa tự chứng minh coherence là biến trung gian nhân quả.

## 2. Chế độ sinh chính: unverified rollout có cập nhật target features

DFlash hiện dùng target hidden states để conditioning. Bỏ verification không có nghĩa tự động bỏ mọi target forward.

Quy trình dự kiến:

1. Target nhận prompt và video đầy đủ để lấy các hidden states cần cho draft.
2. Draft dự đoán block, giữ toàn bộ token được chọn, kể cả khi khác dự đoán của target.
3. Nếu cần sinh tiếp, target xử lý chính prefix do draft vừa sinh để cập nhật hidden states. Target logits không chọn hoặc sửa output.
4. Token cuối của draft trở thành anchor cho block tiếp theo; tiếp tục đến EOS hoặc giới hạn token.

Không có rejection, rollback dựa trên so khớp, token thay thế hoặc target bonus token. Mỗi output là một rollout liên tục, không nối các proposal được sinh từ những prefix tham chiếu khác nhau.

Để toàn bộ token output đều do draft chọn, thiết kế chính dùng token cuối prompt làm anchor đầu tiên và target features chỉ đến trước anchor. Cách khởi đầu này khác inference chuẩn, nên phải kiểm tra ở pilot và ghi rõ giới hạn kết luận.

**Đối chứng khởi đầu:** trên tập pilot cố định, dùng một token đầu do target sinh, giống nhau giữa các retention; sau đó draft tự sinh toàn bộ phần tiếp diễn. Không tính token seed vào phần output được chấm. Nếu kết luận thay đổi theo cách khởi đầu, chưa kết luận ảnh hưởng retention là đặc tính ổn định của DFlash.

**Đối chứng frozen features, làm sau:** target chỉ prefill một lần, draft dùng features đó suốt rollout. Chế độ này đánh giá một cấu hình khác, dễ lệch phân phối huấn luyện; không gộp số liệu với chế độ cập nhật features.

## 3. Ma trận visual retention

Giữ cố định target Qwen2.5-VL-3B, một checkpoint DFlash LLaVA depth3, dataset, prompt, preprocessing, selected target layers, block size và greedy decoding.

| Điều kiện | Visual rows draft giữ lại | Text rows |
|---|---:|---|
| Full | 100% | Giữ tất cả |
| Retain-75 | 75% | Giữ tất cả |
| Retain-50 | 50% | Giữ tất cả |
| Retain-25 | 25% | Giữ tất cả |
| Cut | 0% | Giữ tất cả |

Target luôn giữ video đầy đủ. Can thiệp chỉ áp dụng vào explicit visual hidden rows đưa vào draft. Text hidden states vẫn có thể mang thông tin video, nên retention 0 không được gọi là loại bỏ toàn bộ visual information.

Chọn visual rows rải đều theo thứ tự frame/vị trí đã tokenize, không chỉ giữ đoạn đầu video. Lưu danh sách rows được chọn, actual retained count và original rotary positions. Chính sách chọn là cố định trước khi chạy. Nếu thêm chọn ngẫu nhiên hoặc theo attention, đó là study khác.

Zero có thể bổ sung như đối chứng: giữ mọi positions nhưng zero visual features. Zero và Cut không được gộp vì chúng thay đổi attention khác nhau; zero hidden features cũng không tương đương giữ K và chỉ zero V.

## 4. Dữ liệu, độ dài và ngân sách

- VDC50 trả lời mở; dùng natural question hiện có, không đưa reference answer vào prompt sinh hoặc prompt chấm coherence.
- Pilot: 2 video cố định × 5 retention = 10 rollout, tối đa 128 output tokens. Thêm đối chứng seed chung trên cùng 2 video ở Full/Cut.
- Study chính: 50 video × 5 retention = 250 rollout, tối đa 256 output tokens. Không pool pilot 128-token với study 256-token.
- Chọn trước 10 video để kiểm tra độ ổn định ở 512 tokens nếu pilot cho thấy nhiều output kết thúc giữa câu. Không chọn video dựa trên việc một condition trông tốt hơn.
- Ghi EOS, cap-hit, số token, số câu và câu cuối chưa hoàn chỉnh. Không tăng token limit theo từng retention.
- Một checkpoint cho study đầu tiên. Depth/corpus khác chỉ mở rộng sau khi protocol đã chạy đúng.
- Greedy decoding: seed cố định cho mọi thao tác ngẫu nhiên; không coi việc chạy lại greedy nhiều lần là các mẫu thống kê độc lập.
- Trước full study, dùng runtime pilot để công bố GPU-hours ước tính và đặt trần thời gian cho job; chưa suy đoán thời gian từ test giả lập.

## 5. Đo coherence trực tiếp

Chấm toàn bộ output raw, che retention/checkpoint và đảo thứ tự trình bày.

| Mục | Dấu hiệu cần chấm |
|---|---|
| Grammar/continuation | Cấu trúc câu và nối tiếp các mệnh đề |
| Referential consistency | Chủ thể, đại từ, đối tượng có nhất quán không |
| Discourse coherence | Các câu/mệnh đề nối nhau hợp lý, không tự mâu thuẫn |
| Repetition | Lặp câu, vòng lặp và lặp ý vô lý |
| Overall coherence | Đánh giá tổng thể, thang 1–5 |

Rubric overall: 1 = phần lớn khó hiểu/đứt gãy; 2 = nhiều lỗi lớn; 3 = hiểu được nhưng có một số lỗi; 4 = mạch lạc với lỗi nhỏ; 5 = mạch lạc, nhất quán. Yêu cầu người/mô hình chấm trích span làm bằng chứng cho lỗi lớn. Không phạt một đoạn chỉ vì giới hạn token cắt ngang câu.

LLM judge cố định, text-only, không thấy video/reference/retention; chấm đầy đủ 250 output như bước tự động. Đối chiếu với người chấm trên 10 video được chọn trước, đủ mọi retention, và ghi mức đồng thuận. Nếu chưa hiệu chỉnh với người chấm, điểm LLM chỉ là proxy exploratory. Chấm grounding/task relevance bằng quy trình riêng có video để phát hiện output trôi chảy nhưng chung chung hoặc sai nội dung.

Repetition n-grams và perplexity chỉ là metric phụ, không thay thế coherence. Report riêng độ dài/cap-hit; làm phân tích bổ sung trên phần đầu cùng độ dài khi đủ token, ghi coverage của tập này và tránh chỉ chọn output không bị cap.

### Assay phụ: vị trí proposal nhạy với visual retention

Để kiểm tra tiền đề “chỉ một ít token cần visual”, lấy một prefix cố định là target-greedy answer sinh với video đầy đủ. Teacher-force cùng prefix đó qua draft ở Full/75/50/25/Cut, rồi so sánh proposal greedy tại từng vị trí. Báo cáo agreement với Full, proposal match với target prefix, và danh sách token đổi proposal theo vị trí.

Đây đo độ nhạy của proposal policy với các visual hidden rows khi prefix được giữ cố định; nó không chứng minh một token có ý nghĩa ngữ nghĩa bắt buộc phải dựa vào video. Mặc định chạy trên 10 mẫu đầu của cohort để kiểm soát chi phí; có thể đổi bằng `--sensitivity-limit`.

## 6. Metric khóa trước và phân tích

**Contrast chính:** mean paired difference overall coherence(Cut) − overall coherence(Full), tính ở cấp video. Bootstrap 95% CI theo video, không theo token/câu. Ghi thêm tỷ lệ win/tie/loss.

**Contrast phụ:** Retain-75/50/25 so với Full; đường cong retention; xu hướng phi đơn điệu. Nếu dùng các contrast phụ để quyết định xác nhận giả thuyết, áp dụng điều chỉnh nhiều so sánh hoặc xác nhận lại trên cohort độc lập. Không chọn condition tốt nhất sau khi xem kết quả rồi gọi nó là contrast chính.

H-C được hỗ trợ trên cohort này nếu contrast chính dương với CI trên 0, đánh giá coherence đã được hiệu chỉnh và lợi ích không chỉ phản ánh output ngắn/chung chung. CI chứa 0 là chưa đủ bằng chứng; không chứng minh độc lập. Nếu một mức retention trung gian tốt hơn nhưng Cut kém, diễn giải là có trade-off, không phải càng cắt càng tốt.

Grounding phải được báo cáo riêng. Coherence tăng nhưng grounding giảm chỉ xác nhận cải thiện hình thức ngôn ngữ, chưa xác nhận sinh câu trả lời tốt hơn.

## 7. Study acceptance đi kèm

Chạy speculative decoding chuẩn ở cùng 5 retention, cùng video/checkpoint/preprocessing/limit; dùng cohort pairing và target-output parity theo WORKFLOW_NOTES.md.

- Metric chính của study acceptance: tau_effective; báo cáo cả tau_proposal để tránh nhầm target bonus token.
- Không gán acceptance length cho rollout không verification.
- Không dùng losslessness của speculative output để chấm coherence của raw draft.
- Đối chiếu các paired effects trên coherence và acceptance. Tương quan chỉ hỗ trợ liên hệ, không xác nhận mediation.

Nếu cần chấm target likelihood của raw output, thực hiện offline sau khi đã khóa output và gọi đó là likelihood/alignment, không gọi là acceptance của inference chuẩn.

## 8. Artifact và trạng thái triển khai

Artifact dự kiến trong results: protocol/model/preprocessing fingerprints, raw output IDs/text, per-block anchors/proposals/emitted IDs, selected visual rows, target-feature/verification call counts, EOS/cap flags, judge input/output và status, bảng review mù cùng key riêng, paired summary và report. Có thêm journal riêng cho verified acceptance và teacher-forced proposal sensitivity.

**Precision pilot:** runner mặc định dùng FP16. Pilot BF16 + SDPA đã tạo logit tie khác nhau giữa forward theo block và target-greedy từng token, làm parity sai; cùng mẫu chạy FP16 cho parity chính xác. Giữ điều kiện precision cố định trong toàn bộ một study và không gộp kết quả BF16 với FP16.

Trong markdown giữ protocol và report; không commit checkpoint, model path cá nhân hoặc output/cache lớn.

### CLI sau khi triển khai

Runner mặc định chỉ chạy preflight, không load model. Trỏ `D_FLASH_TARGET_MODEL` đến local snapshot để fingerprint config và weight files; nếu truyền model ID từ Hub thì revision hiện chưa được pin.

```bash
D_FLASH_TARGET_MODEL=/path/to/local/snapshot
.venv/bin/python -m src.analyze.Validate_Sparrow_hypothesises.run_dflash_free_running \
  --phase preflight --target-model "$D_FLASH_TARGET_MODEL" \
  --limit 2 --max-new-tokens 128 --output-dir results/dflash_free_running_pilot

.venv/bin/python -m src.analyze.Validate_Sparrow_hypothesises.run_dflash_free_running \
  --phase all --target-model "$D_FLASH_TARGET_MODEL" \
  --limit 2 --max-new-tokens 128 --sensitivity-limit 2 \
  --matched-prefix-tokens 64 --output-dir results/dflash_free_running_pilot

.venv/bin/python -m src.analyze.Validate_Sparrow_hypothesises.run_dflash_free_running \
  --phase generate --target-model "$D_FLASH_TARGET_MODEL" \
  --limit 2 --max-new-tokens 128 --initial-anchor-control target_greedy_seed \
  --output-dir results/dflash_free_running_seed_control
```

Pilot và seed-control dùng output directory khác nhau vì protocol lưu token limit và cách khởi tạo. Study chính dùng `--phase all --limit 50 --max-new-tokens 256` với output directory riêng. Tiếp tục job bị ngắt bằng `--resume`; chỉ dùng `--retry-errors` khi muốn chạy lại các dòng lỗi.

- [x] Đọc context/position/token-selection contract và inventory khả năng chạy.
- [x] Gỡ code/test khởi tạo sau khi người dùng yêu cầu chỉ lập kế hoạch.
- [x] Người dùng yêu cầu triển khai sau khi xem thiết kế.
- [x] Thêm decoder unverified, retention mask, runner rollout/judge, acceptance riêng, teacher-forced sensitivity assay và analyzer.
- [x] Kiểm tra cú pháp/import/CLI tĩnh; chưa chạy inference GPU.
- [x] Chạy smoke một video trên GPU cho generate, sensitivity, acceptance, full judge, matched-prefix judge và analyzer.
- [x] Chạy pilot 2 mẫu có calibration hợp lệ ở 128 token, kiểm tra output/trace và judge.
- [x] Chạy đối chứng khởi tạo bằng target-greedy seed chung trên cùng 2 mẫu; đánh giá full/cut.
- [ ] Chạy đủ cohort 50 mẫu ở 256 token: chỉ 33/50 điểm calibration 3,000 visual tokens đạt ngưỡng; cohort hiện tại dùng 33 mẫu đạt ngưỡng, không nới ngưỡng cho 17 mẫu còn lại.
- [x] Chạy đủ các pha tự động cho cohort 33 mẫu: rollout, sensitivity, acceptance, full-text/matched-prefix judge, coverage và phân tích.
- [ ] Hoàn thành chấm mù bằng người và hiệu chuẩn LLM judge trước khi kết luận về H-C.
- [x] Chạy acceptance kèm theo; chỉ 24/33 mẫu có target-output parity chính xác và được đưa vào paired tau analysis.

## 9. Kết quả chạy ngày 2026-10-14

- Artifact chính: `results/dflash_free_running_main_fp16_20261014/`; chi tiết tự động ở `report.md`, `summary.json`, các file summary theo metric và `protocol.json`.
- Model precision FP16, visual retention 100/75/50/25/0%, free-running tối đa 256 token. Cohort được khóa là 33 mẫu có calibration 3,000-token status `ok`; 17 mẫu còn lại trong VDC50 là `out_of_tolerance` và bị loại trước run.
- Generation: 165/165 hàng, không có runtime error; 124 có văn bản và 41 dừng ở EOS mà không tạo văn bản chấm được. Coverage bị thiếu cho một số paired contrasts; `rollout_study_ready=false`.
- Coherence tự động: 88 full-text và 84 matched-prefix pair được judge, không có lỗi parse/runtime. Tất cả 88 full-text pair và 84 matched-prefix pair đều nhận điểm 1/5 cho cả hai phía và winner `tie`; evidence trống. Vì vậy contrast 0 là floor effect của judge, chưa phải bằng chứng hai condition có coherence ngang nhau. Chấm mù bằng người còn chờ.
- Visual sensitivity: 10/10 mẫu, 50/50 probes không lỗi. Cut đổi 39.7% proposal greedy so với Full trên prefix target cố định (bootstrap 95% CI 34.9–44.7%). Đây là độ nhạy token-policy, không khẳng định token đó có ý nghĩa ngữ nghĩa bắt buộc cần visual.
- Acceptance: parity chính xác ở 24/33 mẫu (72.7%) trong mỗi condition; 9 mẫu mismatch bị loại. Paired `tau_effective(Cut − Full)` = −0.039 token/vòng (95% CI −0.079 đến 0.003, n=24), chưa cho thấy Cut tăng acceptance rõ ràng.
- Diễn giải hiện tại: các proposal rõ ràng nhạy với visual retention; dữ liệu chưa cho thấy giảm visual làm tăng acceptance. Coherence chưa thể kết luận từ LLM judge vì toàn bộ score chạm sàn. Seed-control pilot 2 mẫu cũng cho hai cặp hòa, nhưng quá nhỏ và cùng bị hạn chế bởi judge để xác nhận độ ổn định.
- Bảng chấm coherence mù: `results/dflash_free_running_main_fp16_20261014/human_review_blinded.csv`; không mở `human_review_private/unblind_key.json` trước khi hoàn thành ratings.

## 10. Rủi ro đã nhận diện

- Lỗi có thể tích lũy ở rollout tự do; đây là outcome cần quan sát, nhưng không tương đương phân phối prefix đã được verify trong inference chuẩn.
- Prompt-tail anchor có thể tạo lệch phân phối ở block đầu; dùng đối chứng seed chung để kiểm tra.
- Target features vẫn cung cấp visual semantics và năng lực target dù không sửa output.
- Coherence cao không bảo đảm khớp token target, grounding hoặc đáp ứng câu hỏi.
- Cohort chạy trên hai GPU của máy hiện tại qua tiến trình có quyền CUDA; model được nạp từ snapshot local, không cần truy cập mạng.
