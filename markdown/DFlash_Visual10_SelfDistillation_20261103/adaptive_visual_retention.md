# Chọn tỷ lệ giữ visual theo từng block cho Video-DFlash

**Kết luận đánh giá ban đầu.** Replay cho thấy có dư địa chọn retention theo block, nhưng MLP chỉ dùng metadata và lịch sử acceptance chưa cải thiện utility so với retention tĩnh. Kết quả đủ để ưu tiên thu replay có text state và timing ở các mức trung gian trước khi chạy một study đầy đủ.

## Câu hỏi nghiên cứu

Một classifier chạy trước mỗi lượt draft có thể chọn tỷ lệ giữ visual giúp DFlash giảm latency trên video dài, so với tỷ lệ cố định tốt nhất cho cùng visual budget hay không? Target Qwen2.5-VL vẫn xem đầy đủ video khi verify. Thay đổi nằm ở các visual rows mà **drafter** được phép dùng. Mỗi lượt chạy một draft forward.

Giả thuyết là trong cùng một video có block mà text context đã đủ để đề xuất prefix dài, và có block được lợi khi drafter nhận thêm visual rows. Bộ chọn phải nhận ra nhóm thứ hai **trước** khi draft. Đích tối ưu là thời gian sinh đáp án với cùng greedy output. Accepted prefix là tín hiệu để học và chẩn đoán. [First rejection](../6_11_26/03_prefix_first_rejection.md) · [Campaign visual retention](../6_11_26/01_visual_budget_retention.md)

## Classifier và luồng inference

| Thành phần | Thiết kế phiên bản đầu |
|---|---|
| State trước khi draft | Text hidden state ở vị trí gần nhất mà target đã tính, `log1p` số visual tokens sau preprocessing, vị trí hiện tại trong đáp án và accepted-prefix length của tối đa ba vòng trước. Dùng giá trị riêng khi chưa đủ lịch sử. |
| Mạng | Chuẩn hóa text state, chiếu xuống 64 chiều, ghép đặc trưng phụ, qua một lớp ẩn 64 chiều và một lớp tuyến tính ra 5 logits. |
| Đầu ra | Năm điểm tương ứng với **0%, 10%, 25%, 50%, 100%** visual retention. Chọn đúng một lớp bằng argmax. Baseline retention tĩnh được chọn riêng trên validation để đối chiếu. |
| Ngữ cảnh | Giữ toàn bộ text hợp lệ và vị trí gốc M-RoPE. Các tập visual lấy mẫu theo thời gian/không gian và lồng nhau, để mức cao hơn bổ sung thông tin vào cùng tập cơ sở. 0% bỏ toàn bộ visual rows khỏi draft. |
| Chi phí triển khai | Tách visual K/V cố định của prompt khỏi text K/V tăng theo đáp án để có thể đổi mức qua các vòng. Đo cả phần tạo K/V ban đầu, chi phí chọn, truy cập hoặc gather K/V và peak memory. Cho phép mức Full có thể làm tăng chi phí cố định của cả video dù số vòng dùng Full thấp. |

Ở vòng đầu, state lấy từ kết quả prefill. Từ vòng sau, lấy text state đã tính trong lần verify trước và chỉ dùng lịch sử các vòng đã kết thúc. Token anchor mới phát ra có thể chưa có hidden state ở chính vị trí đó. Target và drafter đóng băng trong thử nghiệm đầu để đo riêng classifier. Nếu sau đó dùng checkpoint Visual-10% đã distill, cần đo lại nhãn retention cho checkpoint đó. [Luồng inference hiện tại](../../src/infer/qwen25vl_dflash_compare.py#L1427) · [Thiết kế compact inference](research_proposal.md#9-khả-thi-trong-repository-và-giới-hạn-hiệu-quả)

## Tạo nhãn và huấn luyện

1. Trên mỗi anchor đã chọn, replay cả năm mức với cùng checkpoint, video preprocessing, target greedy trajectory, text prefix và block layout. Lưu số proposal đúng liên tiếp $L_r$ và state trước draft. Khi bắt đầu, dùng các block có đủ proposal positions để tránh nhãn bị cắt bởi EOS hoặc giới hạn sinh.
2. Đo chi phí từng mức trên GPU inference, với cùng chế độ cache và backend. Đặt nhãn là $r^*=\arg\max_r[L_r-\lambda\,\Delta C_r]$, trong đó $\Delta C_r$ là chi phí lượt draft/verify tăng thêm so với mức rẻ nhất khả dụng và $\lambda$ có đơn vị token/ms. Có thể chọn $\lambda$ bằng throughput của baseline làm điểm xuất phát rồi chốt trên validation. Khi hai mức hòa điểm, chọn mức có chi phí thấp hơn. Chi phí cố định theo video được tính ở phép đo end-to-end.
3. Train cross-entropy trên nhãn lớp. Cân bằng đóng góp theo video và báo cả tỷ lệ chọn từng mức lẫn chênh lệch utility so với baseline. Chia dữ liệu theo video **trước** khi sinh splits, giữ mọi budget và anchor của cùng video trong một split. Với checkpoint/router cố định, mới chạy decode tự do để kiểm tra hiệu ứng khi chính policy thay đổi lịch anchor.

Đối chứng chính là **một mức cố định tốt nhất cho từng dải visual budget**, chọn trên validation. Đối chứng bổ sung là chọn ngẫu nhiên có cùng tỷ lệ sử dụng từng mức với classifier trong mỗi dải. Static baseline đo phần lợi ích đến từ visual budget của video. Đối chứng ngẫu nhiên đo phần lợi ích đến từ việc chọn đúng block.

## Đánh giá offline trên dữ liệu đã có

Replay hiện có đủ điều kiện **0% và 100%** theo từng block cho cùng checkpoint DFlash depth-3 balanced. Nó lưu token agreement và lịch anchor của Full, nhưng thiếu các mức 10/25/50%, target hidden states và timing đối ứng cho từng mức của cùng block. Có thể dùng dữ liệu này để đo dư địa và kiểm tra một classifier rút gọn trên CPU. Các kết quả bên dưới là **thăm dò**, trên lịch anchor cố định của Full. [Báo cáo nguồn](../DFlash_VisualCut_Distribution_20261102/final_report.md) · [Cấu hình replay](../../results/dflash_distribution_replay/vdc50_balanced_distribution_replay_full_forced_trajectory_20261102/full_run/run_config.json)

### Dư địa khi biết trước kết quả của mỗi mức

Đã kiểm tra đủ **200 cặp video–budget**, gồm 50 video ở bốn dải và **17.089 block hoàn chỉnh** có anchor kế tiếp. Prefix Full dựng lại từ khoảng cách giữa các anchor và khớp số liệu ghi trong replay ở cả 200 cặp. Lấy trung bình trong từng video trước. CI 95% dùng percentile bootstrap với 2.000 lần lấy mẫu video, seed `20261105`.

| Visual budget | Block | Cut thắng | Full thắng | Prefix Cut / Full | Lợi ích oracle so với mức tĩnh tốt nhất, khi bỏ qua chi phí [CI 95%] |
|---:|---:|---:|---:|---:|---:|
| 400 | 3.320 | 4,9% | 8,7% | 1,506 / 1,574 | +0,081 [0,062; 0,101] |
| 3K | 4.408 | 7,4% | 10,3% | 1,315 / 1,376 | +0,119 [0,103; 0,136] |
| 13K | 4.698 | 10,4% | 12,1% | 1,260 / 1,273 | +0,183 [0,151; 0,236] |
| 25K | 4.663 | 13,9% | 12,8% | 1,263 / 1,218 | +0,193 [0,173; 0,217] |

Oracle chọn điều kiện tốt hơn **sau khi đã biết cả hai prefix**. Để kiểm tra độ nhạy với chi phí, gán Full một mức phạt giả định $p$ theo đơn vị proposal tương đương mỗi lần chọn. Tại 25K, so với mức tĩnh tốt nhất, oracle còn **+0,161** ở $p=0,25$, **+0,129** ở $p=0,50$ và **+0,065** ở $p=1,00$. Các mức phạt này chưa lấy từ timing GPU. Kết quả chỉ mô tả dư địa utility trên anchor cố định. [Phương pháp trích prefix](../../src/analyze/Validate_Sparrow_hypothesises/analyze_dflash_block_prefix_replay.py) · [Bảng replay nguồn](../../results/dflash_distribution_replay/vdc50_balanced_distribution_replay_full_forced_trajectory_20261102/block_prefix_analysis/summary.csv)

### Classifier rút gọn trên replay

Đã train MLP nhị phân **Cut/Full** trên CPU. Input gồm `log1p` số visual tokens thực tế, `log1p` vị trí anchor và accepted prefix của ba lượt Full trước đó (`-1` nếu thiếu). Nhãn là Full khi $L_{100}-0,25>L_0$. Lịch sử này có sẵn trước mỗi anchor trong replay. Khi decode tự do, lịch sử sẽ đến từ chính policy đang chạy. Artifact hiện tại thiếu text hidden state để kiểm tra tín hiệu đầu vào chính của thiết kế năm lớp.

Mỗi lần fit dùng 30 video để train, 10 để chọn ngưỡng riêng theo budget và 10 để đánh giá. Xoay năm fold để mỗi video được chấm đúng một lần. Static baseline chọn Cut hoặc Full cho từng budget trên 40 video ngoài fold test. Đối chứng ngẫu nhiên dùng xác suất Full bằng đúng tỷ lệ chọn của MLP **trong từng video** và được tính kỳ vọng trực tiếp. Metric là chênh lệch utility theo mức phạt giả định 0,25, lấy trung bình theo video. CI bootstrap có điều kiện trên các dự đoán đã fit và chưa phản ánh biến động khi đổi split hoặc train lại.

| Budget | AUC trung bình trong video | Tỷ lệ MLP chọn Full | Δ utility so với tĩnh [CI 95%] | Δ utility so với ngẫu nhiên cùng tỷ lệ [CI 95%] |
|---:|---:|---:|---:|---:|
| 400 | 0,601 | 1,24% | −0,00185 [−0,00395; +0,00003] | −0,00004 [−0,00128; +0,00131] |
| 3K | 0,615 | 4,17% | +0,00117 [−0,00626; +0,00932] | +0,00862 [+0,00051; +0,01828] |
| 13K | 0,586 | 0,67% | −0,00172 [−0,00411; +0,00032] | +0,00033 [−0,00222; +0,00283] |
| 25K | 0,584 | 0,59% | −0,00206 [−0,00443; −0,00011] | −0,00026 [−0,00258; +0,00172] |

Static chọn Cut ở cả bốn dải dưới mức phạt giả định này. Ở 25K, MLP nhận ra một phần tín hiệu xếp hạng nhưng gần như luôn chọn Cut và utility thấp hơn nhẹ so với static. Trong bốn dải, chưa có dải nào cho thấy MLP metadata vượt baseline tĩnh. Tín hiệu ở 3K so với ngẫu nhiên là thăm dò. Kết quả đưa ra một yêu cầu cụ thể cho phiên bản tiếp theo là **text hidden state phải cung cấp tín hiệu dự báo bổ sung** trên replay có đủ các mức độ giữ và chi phí được đo.

**Thiết lập tái lập.** Dùng scikit-learn 1.9.1 với `StandardScaler` fit trên train, MLP hidden width 32, ReLU/Adam mặc định, `alpha=0.1`, batch size 128 và tối đa 160 epochs. Trọng số mỗi block tỷ lệ nghịch với số block của cặp video–budget. Sắp video ID theo thứ tự từ điển rồi dùng NumPy `default_rng(20261119)` chia thành năm fold 10 video. Fold kế tiếp theo vòng tròn là validation và seed của MLP là `20261119 + fold_index`. Thử ngưỡng 0 đến 1 theo bước 0,05 trên validation, ưu tiên ngưỡng cao hơn khi hòa utility. Lần fit báo cáo không có cảnh báo hội tụ. AUC tính trên từng video có cả hai nhãn rồi lấy trung bình, gồm 47 video ở 400 và 50 video ở mỗi dải còn lại.

## Thử nghiệm xác nhận

| Thành phần | Thiết kế đề xuất |
|---|---|
| Câu hỏi | Routing theo block có giảm latency ở 25K trên video held-out so với retention tĩnh tốt nhất theo budget không? |
| Thay đổi duy nhất | Thay quyết định retention tĩnh bằng classifier. Dùng cùng drafter, target, sampler, block size, generation limit và runtime cho mọi nhánh. |
| Phép thử rẻ nhất | Replay 0/10/25/50/100% trên cùng anchor tại 3K và 25K, kèm profiling từng mức. So oracle tính cả chi phí với baseline tĩnh và kiểm tra support theo video trước khi train đủ năm lớp. |
| Metric chính | Paired end-to-end speedup ở 25K trên video held-out. Khoảng tin cậy 95% bootstrap theo video có cận dưới lớn hơn 1× so với static baseline đã chọn trên validation. Báo thêm AR để biết hệ thống đã nhanh hơn AR hay chưa. |
| Điều kiện đối chiếu | Greedy token IDs khớp AR, cùng quy tắc EOS/length. Tính cả target prefill, chuẩn bị K/V, classifier, draft và verify. Báo peak memory, tỷ lệ dùng từng mức, $\tau_{\mathrm{effective}}$ và first rejection ở slot 1–2. |
| Phạm vi | Bắt đầu trên tập phát triển ở 3K/25K. Khi lock policy, đánh giá trên video mới ở cả bốn budget, gồm câu hỏi về sự kiện, thứ tự và đếm nếu có nhãn. |

Nếu oracle có tính chi phí chỉ ngang static ở một dải budget, dùng mức tĩnh ở dải đó. Nếu oracle có dư địa nhưng classifier với metadata vẫn yếu, kiểm tra đóng góp của text hidden state trên đúng các split và cùng dải chi phí. Quyết định đưa classifier vào inference dựa trên phép đo decode tự do trên held-out.

## Triển khai trong repository

Code hiện thực hóa classifier năm lớp và tùy chọn `--adaptive-router-checkpoint` trong `qwen25vl_verify_attention_context.py`. Router nhận feature ở text token mới nhất target đã tính, số visual token sau preprocessing, answer position và ba accepted-prefix gần nhất. Nó chỉ thay đổi context K/V mà drafter được dùng. Target prefill vẫn nhận video đầy đủ; target verify tiếp tục dùng KV cache được tạo từ prefill đầy đủ. Báo cáo mỗi round ghi lớp, xác suất, số visual token giữ lại và thời gian router.

Chọn visual rows dùng một thứ tự temporal/spatial cố định, sau đó lấy tiền tố để các tập 10%, 25%, 50% lồng nhau. Mức quota là `ceil(retention * visual_token_count)`, giữ mọi row không phải visual và M-RoPE position gốc. Runtime hiện vẫn tạo và lưu dense draft KV; mỗi lượt gather subset K/V trước attention. Vì thế phần giảm latency còn phải xác nhận trên GPU; cơ chế này chưa giảm memory của dense KV bank hay chi phí prefill tạo KV ban đầu.

### 1. Thu fixed-trajectory replay

Tạo một bản config replay mới từ config hiện có, đổi `run_id` và `output_dir`, rồi thêm:

```json
"adaptive_retention": true
```

Chạy `python -m src.analyze.Validate_Sparrow_hypothesises.run_dflash_distribution_replay --config CONFIG.json`. Mỗi cặp video–budget tạo file `pairs/*.adaptive.pt` chứa target feature state, side features, số proposal đúng liên tiếp ở cả năm mức và provenance. Replay chạy các candidate mức thấp bằng forward không cache trên cùng anchor và cùng target-greedy trajectory; đây là bước tạo nhãn offline, có thể tốn thời gian và memory. Dùng output directory mới vì artifact full/cut cũ không có hidden state hoặc các mức trung gian.

Khi thu adaptive replay, target verify từng token theo cùng dạng forward như greedy target để giảm sai khác số học giữa forward một token và forward cả block. Thời gian verify trong replay vì vậy không đại diện cho speculative decoding thông thường. Cost profile và latency end-to-end cần được đo riêng bằng các chế độ inference ở dưới.

### 2. Đo cost profile qua đường runtime

Chạy static sweep trên video thuộc từng budget, cùng model, backend và cấu hình inference. Ví dụ cho một budget:

```bash
python -m src.infer.qwen25vl_verify_attention_context \
  --sample-indices 0 9 19 29 39 49 \
  --static-retention-sweep \
  --sequential-target-verify \
  --visual-token-bucket 25000 \
  --output results/infer/retention_sweep_25k.json
```

Lặp lại cho các budget cần huấn luyện với output file riêng. Mỗi round lưu thời gian chọn context và draft forward qua cache thật. Gộp median từng mức thành profile JSON:

```bash
python -m src.analyze.Validate_Sparrow_hypothesises.summarize_dflash_visual_retention_costs \
  --reports results/infer/retention_sweep_3k.json results/infer/retention_sweep_25k.json \
  --output results/infer/retention_cost_profile.json
```

Profile này dùng median chi phí `draft + selection` theo block cho từng visual-token bucket, gộp qua các vị trí trong đáp án; chi phí hiện chưa được điều kiện hóa theo `answer_position`, dù router nhận feature này. Vì vậy profile phù hợp để tạo nhãn khởi đầu, còn lựa chọn cuối cùng phải dựa trên latency end-to-end của decode tự do held-out. Chi phí router được tính riêng trong decode tự do cuối cùng, do nó không thuộc một lớp retention cụ thể.

Với `--sequential-target-verify`, mỗi proposal được target kiểm tra tuần tự tới lỗi đầu tiên để dùng cùng dạng phép tính như target greedy. Profile chỉ dùng thời gian draft và selection. Thời gian verify và throughput của chế độ này cần được ghi nhận riêng khi so với inference verify theo block. Tham số `--visual-token-bucket` chỉ là nhãn, nên đặt số frame và pixel theo calibration của từng video và kiểm tra số visual token thực tế trước khi tổng hợp.

### 3. Train và đánh giá router

```bash
python -m src.analyze.Validate_Sparrow_hypothesises.train_dflash_visual_retention_router \
  --replay results/dflash_distribution_replay/ADAPTIVE_RUN/pairs \
  --cost-profile-json results/infer/retention_cost_profile.json \
  --token-cost-per-ms 0.25 \
  --output results/models/dflash_visual_retention_router.pt
```

`--token-cost-per-ms` là $λ$ trong utility $L_r - \lambda C_r$; `0.25` chỉ minh họa cú pháp, cần chốt bằng validation cho mục tiêu latency. Script chia video theo tỷ lệ 60/20/20, train MLP có loss cân bằng theo video, chọn retention tĩnh riêng từng budget trên validation, rồi báo test utility so với static và random có cùng tỷ lệ chọn. Nó lưu checkpoint có version và file `router.report.json`. Dataset thực nghiệm cần đủ video; các block của cùng video không được phân tách qua các split.

### 4. Chạy router

```bash
python -m src.infer.qwen25vl_verify_attention_context \
  --sample-indices 0 9 19 29 39 49 \
  --adaptive-router-checkpoint results/models/dflash_visual_retention_router.pt \
  --output results/infer/adaptive_retention_heldout.json
```

`--static-retention-sweep` và `--adaptive-router-checkpoint` là hai chế độ riêng. Decode tự do held-out cần kiểm tra output token khớp greedy target, end-to-end latency paired so với mức tĩnh đã chọn trên validation, peak memory và tần suất dùng từng mức. Replay loss hoặc static sweep một mình không xác chứng lợi ích của policy.

### Trạng thái thực nghiệm

Đã thu replay năm mức cho 50 video ở 3K và 25K, đo cost trên RTX 3090 với sáu video train và train một router thăm dò. Lần train đầu dùng 8.942 block đủ 15 proposal, chia 30/10/10 video và hệ số chi phí khởi đầu 0,02006 token/ms. Trên test offline, utility router theo trung bình video là 1,246 so với 1,276 của static chọn trên validation. Router gần như luôn chọn 0% ở cả hai budget. Báo cáo và checkpoint nằm trong `results/adaptive_retention_collection_20261120/`.

Cost profile dùng verify tuần tự để giữ greedy output và chỉ đo `draft + selection`. Verify theo block của runtime trước đó cho output khác target trên cả 60 lượt static sweep đã thử. Cần kiểm tra greedy output và latency của decode tự do held-out trước khi kết luận về performance. Các số oracle và pilot ở trên vẫn là kết quả cũ trên fixed Full anchors.
