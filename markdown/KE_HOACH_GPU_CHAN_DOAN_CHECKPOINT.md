# Kế hoạch chạy GPU cho một checkpoint

Kế hoạch này dùng chung cho toàn bộ thực nghiệm trong [template chẩn đoán checkpoint](TEMPLATE_CHAN_DOAN_CHECKPOINT.md). Template quy định câu hỏi, dữ liệu, chỉ số và hình. File này quy định lượt chạy, cách ghép cặp, tài nguyên và điều kiện chuyển từ pilot sang full run. Áp dụng ma trận một lần cho mỗi checkpoint được giao.

## 1. Tài nguyên tối thiểu

- Dùng **một GPU chính** chạy tuần tự các nhóm. Chọn GPU đủ VRAM ở 25K và hỗ trợ dtype cùng các backend đã khóa. Nếu chạy Gadi, ưu tiên kiểm tra H200 dựa trên smoke đã ghi trong repo. Xác nhận lại với checkpoint được giao và ghi GPU thực tế, VRAM, driver, CUDA, PyTorch, attention backend của target và draft. [Ghi chú môi trường GPU](../WORKFLOW_NOTES.md#7-môi-trường-inference-chung-trên-gpu-gadi)
- Giữ target, checkpoint, batch size, dtype, backend và giới hạn sinh cố định trong mỗi ô đo. Mỗi GPU chỉ chạy một workload timing tại một thời điểm. Nếu cần chia song song, dùng GPU cùng loại và giữ các arm cùng AR của một video × budget trong một phiên đo trên cùng thiết bị.
- Dùng CPU cho kiểm tra manifest, calibration khi processor cho phép, kiểm tra coverage, bootstrap, vẽ và dựng báo cáo. Shard theo video để mỗi shard có đủ arm và AR, ghi kết quả sau mỗi ca hoặc block đo hoàn chỉnh.

## 2. Ma trận GPU cho full run

Một **ca sinh** là một mẫu dưới một điều kiện suy luận. Một **lượt timing** là một lần đo ca đó. Một **cặp replay** thực thi hai nhánh draft trên chung quỹ đạo. Một **job** có thể chứa nhiều ca, capture hoặc cặp replay. Bảng tính với **một lượt timing hợp lệ mỗi ca**, backend triển khai khác backend sweep, mỗi block timing có một AR dùng chung cho các arm tương thích.

| Khối thực thi | Ma trận | Ca speculative | Lượt speculative | Lượt AR timing | Đầu ra dùng chung |
|---|---|---:|---:|---:|---|
| VDC sweep và Zero | 50 × 4 budget × (6 retention + Zero) | 1.400 | 1.400 | 200 | 1A, timing 1B/replay, F1/F2/F4, S1/S2. Trong đó 1.200 ca sweep và 200 ca Zero. |
| Backend triển khai | 50 × 2 budget 13K/25K × Full/Ret10/Cut | 300 | 300 | 100 | 1A-FA, F4, latency theo thành phần và memory. |
| Held-out | (100 VideoChair + 100 VidHalluc + 500 MVBench) × Full/Ret10/Cut | 2.100 | 2.100 | 700 | Nhóm 3, F6 và scorecard chất lượng. |
| **Tổng sinh tự do** | | **3.800** | **3.800** | **1.000** | **4.800 lượt timing** |
| Attention capture | 50 × 4 × Full/Zero/Cut/Ret75/Ret50/Ret25 | | | | **1.200 lượt capture** cho F3 và attention theo tiến trình trong S2. |
| Distribution replay | 50 × 4, mỗi cặp Full/Cut | | | | **200 cặp, tương đương 400 nhánh draft** cho F5 và đối chiếu S1. |

**Mốc tối thiểu của full run là 6.400 lượt theo các đơn vị trong bảng.** Tổng gồm 4.800 lượt timing, 1.200 capture và 400 nhánh replay. Mốc này giả định loader của capture và replay dùng lại được output AR và Zero đo chung với sweep. Số này dùng để lập manifest. GPU-hours được tính theo thời lượng của từng khối.

### Các khoản cộng hoặc trừ khi chốt manifest

| Điều kiện thực thi | Cách tính |
|---|---|
| Attention hoặc replay thiếu đường đọc output AR đã lưu | Mỗi khối tự sinh AR thêm **200 lượt** nếu cả sáu điều kiện attention hoặc cả hai nhánh replay dùng chung một AR trên mỗi video × budget. Nếu cả hai khối tự sinh, dự toán tăng lên **6.800 lượt**. Kiểm tra phạm vi cache và shard để tính số lần sinh trùng nếu có. Target forward phục vụ feature, verify hoặc replay vẫn nằm trong chi phí của pass tương ứng. |
| Zero chạy trong phiên khác sweep | Cộng **200 lượt AR timing** nếu toàn bộ ca Zero cần AR trong phiên mới. |
| Backend triển khai khớp hoàn toàn với sweep | Trừ **300 lượt speculative và 100 lượt AR timing** của 1A-FA. Báo cáo vẫn có ô 1A-FA, dẫn về ca nguồn tại 13K/25K. |
| Timing và capture có output hoặc acceptance trace khác nhau | Thêm một lượt speculative cho mỗi ca phải đo timing sạch riêng, cộng AR cùng phiên theo số block mới. Pin backend theo kết quả pilot và ghi rõ số ca bị ảnh hưởng. |
| Trace iteration/slot hoặc profiling làm đổi timing | Thêm một pass instrumentation cho mỗi ca cần thu bổ sung. Trace sweep tối đa **1.200 lượt** nếu tách cả sweep. Dùng một pass cho nhiều loại log khi có thể. |
| S3 text-state được kích hoạt trong template | Thêm **120 lượt sinh speculative** trước khử trùng lặp. Dự toán thêm **12 lượt AR timing** nếu mỗi video dùng chung một AR giữa các điều kiện G/A/N trong cùng phiên. Dự toán replay gồm 12 video × 5 điều kiện G/A/N theo seed × 2 nhánh Full/Cut, tương đương **60 cặp**. Tính feature audit và pilot S3 theo thời lượng thực, kể cả chi phí tạo feature phụ theo protocol. |
| Warm-up, smoke, pilot, retry | Ghi riêng. Tính warm-up theo job/thời điểm process được khởi động và arm thực tế. Ca pilot đủ cấu hình và đo đúng protocol có thể đưa vào full manifest để khấu trừ. |

## 3. Chạy theo thứ tự và dùng lại dữ liệu

1. **Chuẩn bị cohort.** Khóa 50 ID VDC, bốn budget, ba held-out manifests, hashes, input fingerprint và selector `temporal_spatial`. Sinh `expected_cases.jsonl` với khóa gồm checkpoint, input, arm, selector/mask, chế độ, GPU/backend. Gắn dataset, phiên đo và các bảng/hình cần dùng ca đó.
2. **Chạy timing VDC theo block.** Với mỗi video × budget, chạy một Target AR và cả sáu arm retention, cùng Zero khi runner hỗ trợ chung phiên. Warm-up trước lúc lấy mẫu, đổi thứ tự AR/arm theo seed, đồng bộ GPU theo phạm vi đo của template. Lưu AR output IDs, output hash, timer prefill/decode/total và spec output. Thu một trace theo vòng và slot cho mỗi ca sweep bằng bộ đếm nhẹ đã qua pilot. Chạy pass instrumentation riêng cho các ca cần đo chi phí chi tiết. Từ một trace dựng cả S1 và S2.
3. **Chạy 1A-FA và held-out.** Đo sạch với AR ghép trên backend tương ứng. Thu breakdown khi runner hỗ trợ và audit phạm vi timer. Dùng output từ chính lượt timing để chấm chất lượng và parity. Giữ một đầu ra đã xác minh cho mỗi ca và ghi riêng lỗi parity theo output contract.
4. **Thu attention một lần cho mỗi ca.** Dùng cùng input và mask đã kiểm tra. Thu dữ liệu theo layer, vùng key, số key/query và chỉ số vòng để đủ cả F3 lẫn attention theo tiến trình S2. Lưu thống kê gọn theo khả năng dựng lại hình. Runner mẫu có thể dùng `--skip-timing-repeat` khi đã có timing sạch liên kết. So input, mask, output và acceptance trace trước khi ghép. Nếu dùng backend capture khác, ghi cả hai backend trong bảng và xử lý chênh lệch theo §2.
5. **Replay một cặp cho mỗi video × budget.** Dùng chung Target AR IDs đã xác minh, cùng anchor và block schedule cho Full/Cut. Tính JSD trên phân phối đầy đủ trong khi replay, lưu thống kê theo slot và ghi chi phí thực. Ghép τ và speedup từ lượt sinh tự do đúng điều kiện. Tính S1/S2 sinh tự do từ trace sweep và F5 từ replay.
6. **Audit trên CPU và chạy bù.** Kiểm tra coverage theo case ID, đối chiếu token commit và round counters, cặp AR, cơ số JSD, attention regions và risk set. Resume đúng ca thiếu/hỏng, giữ cả block timing nếu đổi phiên đo. Tổng hợp, bootstrap theo video và dựng đủ hình theo template từ artifacts đã kiểm tra.

Runner mẫu cần được kiểm tra tại preflight. Paired runner hiện nhận retention dạng số hoặc `full`, vì vậy Zero cần đường can thiệp tương ứng. Attention runner dùng cache AR nội bộ và có thể bỏ lượt timing lặp. Replay runner hiện gọi Target AR trước khi replay từng cặp. Chỉ trừ lượt sinh AR khi đường nhập output IDs đã qua pilot và input, target, backend, quy tắc sinh khớp. [Paired runner](../src/analyze/Validate_Sparrow_hypothesises/run_visual10_paired_eval.py) · [Attention runner](../src/analyze/Validate_Sparrow_hypothesises/run_dflash_visualcut_attention.py) · [Replay runner](../src/analyze/Validate_Sparrow_hypothesises/run_dflash_distribution_replay.py)

## 4. Smoke, pilot và dự toán GPU-hours

| Bước | Khối lượng và bằng chứng cần có |
|---|---|
| Preflight CPU | Khớp checkpoint/config/target, import runner, preflight manifest đủ ID, calibration, scorer, output schema và CLI. Lưu run config cùng manifest dự kiến. |
| Smoke trên GPU chính | Hai video ở 400 và 25K với Full/Zero/Ret10/Cut. Thử Full/Ret10/Cut trên backend triển khai ở 25K và trên một mẫu mỗi held-out. Chạy một ca attention và một cặp replay tại 25K trên ID đã có timing. Với một lượt timing hợp lệ mỗi ca và các giả định tái dùng ở §2, dự toán **43 lượt**. Kiểm tra đủ metric, mask, output contract, memory và resume. |
| Pilot trên GPU chính | 5 video VDC cố định qua toàn bộ ma trận và 5 mẫu mỗi held-out. Với các giả định tái dùng ở §2, dự toán **420 lượt** gồm 215 speculative, 45 AR timing, 120 capture và 40 nhánh replay. Kiểm tra điều kiện timing, peak VRAM, log vòng/slot, khả năng nối capture/replay tới timing và dựng hình. |
| Full run | Chạy khi pilot xác nhận correctness, schema, capacity và thời lượng. Kết quả τ/speedup thấp vẫn là kết quả cần ghi nhận. Nếu pilot chưa đạt kỹ thuật, sửa đường chạy bị ảnh hưởng và lặp lại đúng phạm vi kiểm tra. |
| Audit và bàn giao | Báo số ca dự kiến, hoàn thành, chạy bù, giờ GPU, peak VRAM thực tế, số job cùng các nguồn timing, trace, capture và replay của từng hình. Đối chiếu báo cáo với đủ bốn metric chung cho các arm speculative. |

Ước tính theo giờ bằng `Σ(số đơn vị từng khối × giây/đơn vị từ pilot) / 3.600`. Dùng số đo riêng theo nhóm, budget và backend. Đo thời gian replay **theo cặp** và capture **theo ca**. Nếu thời lượng đo của worker đã gồm AR nội bộ thì tính trong thời lượng worker một lần. Cộng model load, I/O, warm-up và số lượt bù dự kiến. Chọn số shard theo walltime và dung lượng log. Khóa dự toán trước full run. Đưa ca smoke/pilot vào manifest full nếu khớp toàn bộ protocol. Chỉ chạy bù ca thiếu hoặc invalid, giữ một lượt timing hợp lệ mỗi ca. Chờ queue được ghi riêng với GPU-hours thực dùng.

## 5. Khi cần đo ảnh hưởng của loại GPU

Một GPU đủ để thực hiện toàn bộ template. Nếu paper cần kết luận theo loại GPU, dùng ma trận bổ sung **13K/25K × 50 video × Full/Ret10/Cut** với cùng checkpoint và một backend/dtype chung đã xác minh. Mỗi loại GPU cần **300 lượt speculative + 100 lượt AR timing**. Dùng lại các ô từ GPU chính nếu khớp đầy đủ. Smoke/pilot từng loại GPU trước và kiểm tra output contract. Nếu dtype hoặc backend buộc phải đổi, bảng ghi cấu hình GPU/phần mềm cụ thể.

Xuất ESR, DSR, latency tuyệt đối, hai τ và peak VRAM cho từng GPU, với AR ghép trên chính GPU đó. Dữ liệu cung cấp một panel mở rộng cho F4. Nếu mục tiêu paper chỉ cần kết quả trên GPU chính, full run trong §2 đã đủ phạm vi.

## 6. Kiểm tra lượt chạy trùng trước khi submit

| Dữ liệu cần có | Kiểm tra tiết kiệm GPU |
|---|---|
| Timing, quality và parity | Một lượt sinh speculative hợp lệ cung cấp cả timing và output để chấm. Mỗi block tương thích dùng một AR. Đối chiếu khóa ca để dùng lại 1A-FA nếu cấu hình đã được chạy trong sweep. |
| Draft iteration, slot và breakdown | Dựng các bảng và hình từ cùng trace theo vòng/slot. Nếu cần pass instrumentation riêng, gộp các bộ đếm và breakdown trong cùng pass. Tính lượt bù theo các ca thiếu trường dữ liệu. |
| Attention và replay | Mỗi ca attention thu một lần, mỗi cặp replay chạy một lần để lấy phân phối trên chung quỹ đạo. Truyền lại output IDs của Target AR khi runner hỗ trợ và đã xác minh cùng fingerprint. Kiểm tra số AR nội bộ phát sinh từ pilot trước khi chốt tổng. |
| Smoke và pilot | Chọn ID đã có trong cohort, giữ lại ca đo hợp lệ khi config, instrumentation và phiên ghép AR thỏa full run. Lập danh sách ca full run còn thiếu dựa trên artifact audit. |

Với latency quan sát ở Sparrow-E2, dự toán các lượt chính là khoảng **11 giờ GPU**, tương đương **5–6 giờ chạy trên hai GPU** nếu chia tải gần cân bằng. Đây là ngoại suy từ artifact E2. Pilot quyết định dự toán trên phần cứng thực, kể cả I/O, lượt AR nội bộ, warm-up và các lượt phải thu riêng. [Báo cáo Sparrow-E2](Baocao_Sparrow_E2_3B_20261204/bao_cao_sparrow_e2_3b_20261204.md)
