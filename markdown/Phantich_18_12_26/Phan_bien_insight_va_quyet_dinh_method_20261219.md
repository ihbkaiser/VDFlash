# Phản biện hai báo cáo Long-Video Speculative Decoding · 19/12/2026

**Quyết định nghiên cứu.** Nên làm prototype nhánh A. Chưa nên train hệ A+B+C hay viết kết luận rằng method mới vượt baseline. Kết quả mạnh nhất là **giá trị của visual KV phụ thuộc checkpoint và lượng text còn lại**. Thách thức là dự đoán khi nào nên giữ visual và chứng minh quyết định đó tốt hơn Cut hoặc Ret1% với cùng chi phí.

Đối tượng phản biện gồm [PDF 17/12](../Phantich_17_12_26/Tong_hop_Hieu_ung_va_Huong_Propose_LongVideo_20261217/Bao_cao_Hieu_ung_va_Huong_Propose_LongVideo.pdf) và [pilot 18/12](Bao_cao_Visual_vs_Text_Retention_Cross_Pilot_N10.md). Phân tích dưới đây dùng thêm kết quả VDC50 đã có trên máy. Không chạy inference mới.

## CONFIRMED

Chưa có method A, B hoặc C nào đạt tiêu chí thắng đã định trước trên một đánh giá đầy đủ. Có thể xác nhận các phép đếm và đối chiếu dưới đây trong dữ liệu hiện có.

- [Cấu hình slim](../../configs/visual_text_cross_replay/slim_vdc50_3k_25k.json) và [kết quả](../../results/visual_text_cross_replay_full/analysis/analysis_summary.json) có 900 file replay trạng thái ok, gồm 9 checkpoint × 2 budget × 50 video. Có 150 bản ghi sinh tự do trạng thái ok, gồm 3 checkpoint × 2 budget × 25 video. V10 chỉ có ở pilot.
- Đã tính lại SHA-256 cho 100 trajectory nguồn. Cả 553.300 bản ghi có lưu target_slot_ids đều khớp đoạn token tương ứng. Có 5.533 cặp video–budget–anchor chung cho 9 checkpoint. Một số họ không lưu ID từng slot nên chỉ kiểm tra được khóa ghép ở các họ đó. Độ dài thực 123–256 token, 256 là giới hạn.
- Replay dùng τ = 1 + số token khớp liên tiếp trên quỹ đạo khóa. Đây là chỉ số mô phỏng acceptance. Số slot tối đa khác nhau giữa DFlash (15), DSpark (6), MSD (5), Sparrow và ViSpec (3). Chỉ so sánh các nhánh trong cùng checkpoint. Không đồng nhất τ với accuracy, grounding hoặc tốc độ.

## EXPLORATORY

### 1. Kết quả 18/12 nào lặp lại ngoài pilot?

Tôi tính chênh lệch trên cùng anchor, lấy trung bình từng video rồi bootstrap ghép cặp 10.000 lần ở cấp video. Khoảng 95% theo percentile, chưa hiệu chỉnh đa kiểm định. N40 loại 10 video pilot theo tên file trong cùng checkpoint và budget. Đây là kiểm tra độ bền trong VDC50, không phải bộ dữ liệu độc lập.

**25K, replay.** ΔV = Cut − Full khi giữ toàn bộ text. ΔT = P10 − P100 khi giữ Full visual. I = ΔT khi Cut visual trừ ΔT khi Full visual. Nguồn đối chiếu gồm [ma trận](../../results/visual_text_cross_replay_full/analysis/cross_matrix_summary.csv) và [tương tác](../../results/visual_text_cross_replay_full/analysis/interaction_ci.csv).

| Checkpoint | ΔV N50 [95%] | ΔV N40 | ΔT N50 | I N50 |
|---|---:|---:|---:|---:|
| DFlash-Bal | +0,016 [−0,017, +0,050] | +0,001 | −0,175 | −0,137 |
| DFlash-E2 | +0,151 [+0,115, +0,189] | +0,144 | −0,211 | −0,038 |
| DFlash-Smatched | +0,454 [+0,400, +0,507] | +0,429 | −0,127 | −0,222 |
| DSpark-Bal | −0,087 [−0,126, −0,050] | −0,074 | −0,073 | −0,070 |
| MSD-d1 | +0,570 [+0,531, +0,608] | +0,559 | −0,081 | −0,489 |
| MSD-d3 | +1,200 [+1,093, +1,301] | +1,187 | +0,001 | −0,108 |
| MSD-d5 | +1,361 [+1,248, +1,470] | +1,337 | −0,030 | −0,155 |
| Sparrow-3B | +0,553 [+0,514, +0,591] | +0,546 | −0,117 | −0,557 |
| ViSpec-3B | +0,294 [+0,261, +0,326] | +0,287 | −0,384 | −0,333 |

Các hàng MSD, Sparrow và ViSpec cần kiểm tra lại cách dựng cache bên dưới. ViSpec so IMGADPT với NO_IMG. Không suy diễn thành 9 lần xác nhận độc lập trên 9 target.

- **Tương tác âm không định danh cơ chế.** Nó cho biết mất text tốn nhiều τ hơn sau khi bỏ visual. DSpark có I âm dù chính việc bỏ visual làm giảm τ. Sàn τ = 1 có thể nén một vế. E2 trên N40 có I = −0,036 [−0,082, +0,008]. Đổi P10 thành R0 còn làm I của DSpark dương (+0,068). Cần xem thêm log-probability và xác suất khớp slot 1.
- **P10 và R0 là hai can thiệp khác nhau.** P10 lấy đuôi 10% của prompt text cộng lịch sử sinh. R0 giữ prompt và bỏ lịch sử sinh, vẫn có anchor. Ở 25K, R0 làm Bal mất 1,212 và Smatched mất 0,801. Bỏ lịch sử hoàn toàn gây hại lớn nhưng chưa chứng minh phải giữ mọi token.
- **Phép đối chứng sạch hơn cho vai trò vị trí.** Giữ nguyên toàn bộ visual và prompt, cùng 32 token lịch sử, chỉ xét anchor ≥ 32. Recent32 vượt Uniform32 trên Bal +0,123 [0,084, 0,164], E2 +0,131 [0,089, 0,173], Smatched +0,127 [0,094, 0,159], DSpark +0,108 [0,065, 0,151]. Vị trí text cũng quan trọng. Đây là lý do không thể quy toàn bộ chênh lệch cho mật độ thông tin theo modality.

### 2. Đối chứng quyết định cho phương pháp

[Iso-KV replay](../../results/visual_text_cross_replay_full/analysis/iso_kv_pareto.csv) tại 25K. Mỗi ô là τ(TextFirst 512) trừ τ(đối chứng). TextFirst giữ text rồi dùng chỗ dư cho visual. VisualHeavy giữ prompt và tối đa 8 token vừa sinh. Chỉ hai chính sách này trong bảng dưới được so cùng 512 vị trí. TextOnly dùng ít hơn, Ret1% và Ret10% dùng ngân sách khác và giữ nguyên text.

| Checkpoint | VisualHeavy N50 | VisualHeavy N40 | TextOnly N50 [95%] | Ret1% N50 [95%] | Ret10% N50 |
|---|---:|---:|---:|---:|---:|
| Bal | +0,213 | +0,210 | +0,049 [+0,034, +0,066] | +0,009 [−0,001, +0,018] | −0,030 |
| E2 | +0,221 | +0,224 | −0,005 [−0,018, +0,007] | −0,005 [−0,012, +0,003] | −0,008 |
| Smatched | +0,227 | +0,216 | +0,008 [−0,009, +0,025] | +0,005 [−0,004, +0,016] | +0,046 |
| DSpark | +0,121 | +0,110 | +0,046 [+0,025, +0,069] | +0,009 [−0,006, +0,024] | −0,022 |

**Điểm phản biện mạnh nhất.** Cả bốn khoảng so với Ret1% chứa 0. Chưa chứng minh ưu thế, cũng chưa kiểm định tương đương. Ở Bal, τ lần lượt là 2,297 / 2,338 / 2,377 / 2,379 / 2,282 khi giữ 0 / 1 / 10 / 25 / 100% visual. Hai đầu gần bằng nhau che khuất lợi ích ở giữa. Ở Smatched, 0% và 1% gần bằng nhau. Do đó, câu hỏi đáng nghiên cứu là khi nào thêm visual đáng chi phí.

### 3. Phản biện bảy hiệu ứng 17/12

**E1 · Số key là biến dự báo tốt, chưa có định luật phổ quát.** Tôi bỏ lần lượt từng budget khỏi [bảng sweep](../Phantich_17_12_26/Tong_hop_Hieu_ung_va_Huong_Propose_LongVideo_20261217/tables/data_collapse_k_law.csv). Dùng sáu mức chung 0, 10, 25, 50, 75, 100%. Với từng checkpoint, lấy trung bình khi trùng hoành độ trên ba budget còn lại, nội suy tuyến tính theo log(1+x), giữ giá trị biên ngoài miền. MAE trên 24 ô mỗi checkpoint như sau.

| Biến x | MSD-d1 | MSD-d3 | MSD-d5 | Sparrow |
|---|---:|---:|---:|---:|
| K | 0,124 | 0,211 | 0,191 | 0,101 |
| % giữ | 0,685 | 0,819 | 1,012 | 0,427 |

Đây là kiểm tra dự báo trên trung bình ô, không phải kiểm định nhân quả. Với K = 0, d5 đạt 4,451 / 4,192 / 3,198 / 3,924. K không thể giải thích hết. Ở 400, Ret20 đạt 4,138, thấp hơn Ret02 ở 4,477. Không thể gọi Ret20 là đỉnh. Hai điểm 12.339 và 13.362 key chỉ gần nhau. Cần khóa K thực, tách ảnh hưởng độ dài gốc, vị trí, độ khó quỹ đạo và đặc trưng visual. 50K–100K vẫn là ngoại suy. Số visual token cũng không đo trực tiếp thời lượng hay độ khó thời gian của video.

**E2 · Zero/Cut là bằng chứng mạnh cho chi phí giữ vị trí.** Trong [bảng 25K](../Phantich_17_12_26/Tong_hop_Hieu_ung_va_Huong_Propose_LongVideo_20261217/tables/zero_key_sink_decomposition.csv), d5 đạt 1,269 / 1,289 / 3,924 ở Full / Zero / Cut. Nhưng d1 đạt 1,550 / 2,734 / 3,353. Độ sâu và checkpoint cùng thay đổi. Zero đầu vào chưa bảo đảm K và V bằng 0 qua mọi tầng. Ngay cả key bằng 0 cũng đóng góp exp(0) = 1, không cần viện dẫn RoPE hay bias. Tổng mass cao trên hàng vạn key không tự chứng minh từng key là attention sink.

Với α = 1 và K > 0, trừ log(K/K₀) biến tổng visual thành K₀ × mean(exp(sᵢ)). Giá trị trung bình và tổng text vẫn thay đổi theo query, head và tầng. Chỉ số lượng vị trí visual sau nén có thể là O(1) theo chiều dài video. Tạo bộ nhớ, text tăng dần và target KV vẫn tốn chi phí.

**E3 · H[T] quan trọng, chưa chứng minh H[T] đủ.** [G/A/N](../Visualcut_retention_report/raw_reports/10_TextState_Intervention_Pilot12.md) đo prefix chưa cộng bonus. Mức giảm 32,4% là 1,390 xuống 0,939. Tương tác chính −0,0331 [−0,0799, +0,0215] chưa phân biệt rõ với 0. Audit matched-path sửa lỗi trên 4 mẫu chẩn đoán. Cần kết quả 12 mẫu chạy lại cùng đường forward trước khi gán mức giảm chính xác cho cơ chế. [Phân tích L18](../Visualcut_retention_report/raw_reports/17_Comprehensive_Token_Level_Visual_Grounding_Analysis.md) chưa kiểm tra bằng can thiệp rằng mạo từ đã mã hóa danh từ. Phải phân biệt query tại mạo từ với query dự đoán mạo từ, đồng thời ghi rõ cách gộp head vì chỉ số mass vượt 1.

**E4 · Phân tán không loại trừ chọn lọc.** [Top 10% chiếm 18,66% mass](../Visualcut_retention_report/raw_reports/14_Visual_Recall_Analysis.md) cao hơn 10% kỳ vọng khi lấy ngẫu nhiên. Mass trung bình không cho biết head nào hữu ích hay giá trị nào có thể thay thế. Thất bại về chi phí M0–M5 không chứng minh pooling thắng. Tỷ trọng 2,6% và 20,2% theo danh sách từ không phải tỷ lệ grounding. [Bộ phân loại](../../src/analyze/Validate_Sparrow_hypothesises/mine_existing_visual_text_evidence.py#L176) dùng từ điển token. Cần cùng vị trí, cùng mẫu và đánh giá nội dung thật.

**E5 · Cây giải quyết lỗi sớm, chưa có trần 3,39.** Recall@5 slot 1 gộp budget là 90,12% Full và 89,19% Cut. Không thể suy ra Cut cải thiện top-k mọi nơi. [GLANCE-63 trên L4](../Sieu_tonghop_danhgia_checkpoints/tables/seven_ckpt_tree_matched_glance.csv) có Smatched Cut 3,386 so với Full 2,660, nhưng Bal Cut 3,234 thấp hơn Full 3,303. Muốn gọi hiệp đồng cần kiểm định tương tác cây × Cut trên cùng backend, GPU và video. MSD-d5 3,924 thuộc [sweep SDPA](../Sieu_tonghop_MSD_1_3_5_layers/tables/msd_sweep_sdpa.csv), khác drafter và cây. Trên [FA, RTX 3090](../Sieu_tonghop_MSD_1_3_5_layers/tables/msd_deployment_fa.csv), d5 Cut đạt 3,878 nhưng ESR chỉ 1,019×.

**E6 · Verify chiếm nhiều thời gian, chưa xác nhận giới hạn băng thông.** Smatched Cut G63 mất 0,367 s draft và 2,854 s verify. Cần profile băng thông và đo trực tiếp 30/63/96 nút. Nếu chi phí mỗi vòng tăng 12% thì τ phải vượt 3,386 × 1,12 ≈ 3,79 mới hòa vốn decode ở cùng số token. Với prefill chiếm 78% tại 128 token, giả sử decode tuyến tính và prefill cố định, 512 token vẫn có tỷ trọng prefill khoảng 47%. Dự báo dưới 35% chưa có cơ sở từ ví dụ này.

**E7 · Margin dự báo độ khó, chưa dự báo cây tối ưu.** [VDC100](../12_12_26/DFlash_VDC100_Summary.md) đọc xấp xỉ từ hình của hai DFlash. 0,57 và 3,03 là acceptance chưa cộng bonus. [Script F7](../../scripts/build_research_story_longvideo_report.py) nhập tay dãy decile. Trên replay mới, Smatched Cut 25K ở các anchor đủ 15 slot có τ trung bình theo anchor 2,118 và 2,574 ở decile margin thấp nhất và cao nhất. Đây là phép đo khác, không tái lập hệ số 5,4×. Router phải dự báo chênh lệch giữa hai cây cùng chi phí bằng tín hiệu có sẵn trước draft.

## FAILED / INCOMPLETE

Các job đã ghi đủ dữ liệu theo cấu hình slim. Những điểm dưới đây liên quan đến tính hợp lệ của phép đo.

1. **MSD-d3/d5 không cắt prompt theo cùng chính sách.** [Runner](../../src/analyze/Validate_Sparrow_hypothesises/run_multimodel_visual_text_cross_replay.py#L834) dựng prompt_cache với toàn bộ prompt text, rồi chỉ áp dụng phần kept_gen. Tại 25K, T_NOPROMPT_FULLGEN và T_P100 trùng accepted prefix ở cả 38.962 cặp checkpoint–anchor–visual arm. P10 cũng giữ prompt ngoài phần text dự kiến. Phải sửa và chạy lại trước khi gộp tương tác khác họ.
2. **Kiểm tra vị trí root của AR.** [Replay mới](../../src/analyze/Validate_Sparrow_hypothesises/run_multimodel_visual_text_cross_replay.py#L700) tính lại root khi cache Full đã chứa hàng kết thúc bằng anchor. [Adapter trước](../../src/analyze/Validate_Sparrow_hypothesises/msd_sparrow_diagnostic_adapters.py#L1134) dùng root từ đầu ra đã có. Nhánh 1L còn dùng cùng keep_idx qua nhiều bước, có thể loại các slot vừa rollout khỏi attention. Cần test logits từng slot trên Full so với runner chuẩn. Kiểm tra tương tự [ViSpec](../../src/analyze/Validate_Sparrow_hypothesises/vispec_cross_adapter.py#L220), nhất là vị trí token sau nén. Chưa định lượng được sai lệch.
3. **Iso512 chỉ đúng theo số vị trí attention ở replay.** Đã kiểm tra 100.188 dòng chính sách lấp đầy 256/512/1024 đều đủ số vị trí. [DFlash giữ cache dense](../../src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py#L316). Không thể suy ra tiết kiệm VRAM tương ứng. [Sinh tự do](../../src/analyze/Validate_Sparrow_hypothesises/run_multimodel_vt_free_running.py#L252) dành trước 128 chỗ cho text sinh nhưng giữ toàn bộ lịch sử ở TextFirst. Số vị trí xấp xỉ 384 + số token đã sinh, có thể vượt 512. VisualHeavy chỉ giữ tối đa 8 token đã sinh.
4. **Timing và parity.** [Runner](../../src/analyze/Validate_Sparrow_hypothesises/run_multimodel_vt_free_running.py#L292) đọc speculative_decode_seconds trong khi [model](../../src/train_Dflash_SpecForge/specforge/modeling/draft/dflash.py#L1275) ghi speculative_decode_time_s. Giá trị 0 là mặc định. [Sinh tự do N25](../../results/visual_text_cross_replay_full/analysis/free_running_summary.csv) ở 25K cho TextFirst − Full trên Bal +0,034 [−0,033, +0,099], E2 +0,217 [+0,149, +0,284]. Exact parity của TextFirst lần lượt 12% và 8%. Hash target Bal và E2 khớp 49/50 cặp hai budget, Bal và ViSpec khớp 0/50. Phải kiểm tra đường sinh AR, prompt, EOS và token khác đầu tiên, chưa thể quy hết cho BF16. [G63 cũ](../Sieu_tonghop_danhgia_checkpoints/tables/seven_ckpt_tree_matched_glance.csv) cũng chỉ đạt parity 26% ở Smatched Cut 25K.
5. **Không chuyển bằng chứng giữa bài toán.** [Held-out trước đây](../Sieu_tonghop_danhgia_checkpoints/README.md#8-nhóm-3--khái-quát-hóa-held-out-videochair-vidhalluc-mvbench) cho parity 100% trên MVBench trả lời ngắn. Không xác nhận lossless trên caption dài 25K. So sánh T_R16 với Full cần ghép cùng anchor ≥ 16 ở cả hai vế vì [analyzer](../../src/analyze/Validate_Sparrow_hypothesises/analyze_multimodel_visual_text_cross.py#L131) lọc theo từng arm.

## HIGHEST VERIFIED RUNG

R6 về độ phủ replay theo cấu hình slim VDC50. Chỉ R5 về tín hiệu của chính sách TextFirst trong sinh tự do. Chưa có đánh giá đầy đủ và hợp lệ cho tốc độ method mới. Đây là thang đánh giá thực nghiệm, tách riêng với tên đợt thu dữ liệu Rung 1 trong PDF.

## EVIDENCE GAPS

- [HiViS](https://arxiv.org/abs/2509.23928) và [Sparrow](https://arxiv.org/abs/2602.15318) đã khai thác trạng thái text mang thông tin thị giác. Phải phân biệt Sparrow với VATA và nhánh ép Full trong chẩn đoán. [ViSpec](https://arxiv.org/abs/2509.15235) đã nén visual. [SpecVLM](https://aclanthology.org/2025.emnlp-main.366/) đã tỉa theo verifier. Giá trị mới cần đến từ quy tắc phân bổ và bằng chứng cơ chế vượt các đối chứng đơn giản.
- [VisHead-Spec](https://arxiv.org/abs/2611.21839) đã phân bổ visual theo head. [DForkTree](https://arxiv.org/abs/2611.12356) đã nghiên cứu lỗi sau phân nhánh và điều chỉnh điểm theo nhánh. Nếu theo B, cần chứng minh lượt forward có điều kiện mang lợi ích vượt hiệu chỉnh rẻ. Đây là rà soát chọn lọc.
- Mục tiêu cho paper phương pháp là giảm thời gian cho cùng lượng đầu ra hợp lệ. Việc khôi phục MSD-d5 Full từ 1,27 lên 2,5 vẫn kém Cut 3,924 về τ. Chưa đủ lý do duy trì 25K KV.

## RECOMMENDED NEXT

**Một thí nghiệm kiểm tra cơ chế và quyết định có nên train nhánh A, mục tiêu R5.** Giữ nguyên target, video, anchor, text, RoPE và checkpoint. Dùng Bal, Smatched, DSpark để bao phủ cả ba kiểu đáp ứng. Dùng MSD-d5 làm đối chứng sụp mạnh sau khi kiểm tra root.

1. Trên cùng quỹ đạo 3K và 25K, chọn tập visual lồng nhau K = 0, 64, 128, 256, 512, 1024 và Full. Tại K dương, so visual thật, visual tráo giữa video cùng K và chỉ triệt V sau projection khi giữ K thật. Thêm nhánh mask visual hoàn toàn. Đo mass, log-probability token đích và τ.
2. Kiểm tra riêng tác động số lượng bằng cách lặp cặp key/value sau RoPE hoặc cộng log hệ số lặp vào logit visual. Đây là hai cách tương đương về toán học. Việc trừ lại cùng bias là kiểm tra triển khai. Bằng chứng khoa học phải đến từ key thật chưa thấy khi hiệu chỉnh.
3. So Full, Cut, Ret1%, Ret10%, K cố định tốt nhất, TextFirst và log-count bias. Khóa tham số trên pilot. Dùng video mới ngoài VDC50 làm tập kiểm tra vì N40 đã được phân tích. Nếu một cấu hình tĩnh đơn giản đạt kết quả ngang phương pháp, dừng trước khi train pooler.
4. Sau khi sửa timing và kiểm tra output, dùng cùng G63, GPU và backend. Đề xuất khóa trước tiêu chí thực dụng là giảm ít nhất 5% thời gian decode trên mỗi token so với baseline mạnh nhất chọn trên tập phát triển, CI ghép cặp 95% loại 0 và không giảm chất lượng theo biên định trước. Báo thêm ESR, TTFT, KV thực, chi phí chọn/nén và trường hợp 3K. Chỉ dùng từ lossless khi kiểm chứng hợp đồng đầu ra tương ứng.

**Kết luận.** Đủ cơ sở làm prototype A. Chưa chứng minh lợi ích của module mới so với Cut hoặc Ret1%. Giữ B và C làm giả thuyết riêng đến khi có đối chứng cùng chi phí.
