## 8. Insight bổ sung · Slot và draft iteration

### S1 · First rejection theo slot

Trace sinh tự do SDPA ngày 04/12 có 50 video mỗi arm ở bốn budget cho Full và Cut. Còn thiếu Ret75, Ret50, Ret25, Ret10 và Zero. Replay Full/Cut có 50 video mỗi budget trên lịch anchor AR cố định từ job bổ sung p2-029, p2-032 và replay lịch sử ở 3,000, 25,000. Replay Balanced lịch sử ở 3K và 25K dùng tối đa 256 token sinh. Các replay bổ sung dùng tối đa 128 token, vì vậy độ phủ anchor khác giữa các budget. Hai quỹ đạo được trình bày riêng.

Ở slot k, survival là số block nhận ít nhất k proposal chia cho số block đủ slot k. Hazard là số từ chối lần đầu ở k chia cho số block đủ slot k và đã nhận k−1 proposal. Trace SDPA dùng cờ hợp lệ để loại vòng bị giới hạn độ dài hoặc EOS. Replay chỉ tính các vị trí có token đích ghi nhận, kể cả block cuối bị cắt.

| Budget | Quỹ đạo | Arm | Video tới slot | Block tới slot | First reject | Hazard |
|---:|---|---|---:|---:|---:|---:|
| 400 | Replay bổ sung | Cut | 50 | 2366 | 771 | 32.6% |
| 400 | Replay bổ sung | Full | 50 | 2366 | 737 | 31.1% |
| 400 | Sinh tự do | Cut | 50 | 2258 | 783 | 34.7% |
| 400 | Sinh tự do | Full | 50 | 2154 | 682 | 31.7% |
| 3,000 | Replay lịch sử | Cut | 50 | 4550 | 1552 | 34.1% |
| 3,000 | Replay lịch sử | Full | 50 | 4550 | 1488 | 32.7% |
| 3,000 | Sinh tự do | Cut | 50 | 2491 | 891 | 35.8% |
| 3,000 | Sinh tự do | Full | 50 | 2398 | 827 | 34.5% |
| 13,000 | Replay bổ sung | Cut | 50 | 2866 | 1050 | 36.6% |
| 13,000 | Replay bổ sung | Full | 50 | 2866 | 997 | 34.8% |
| 13,000 | Sinh tự do | Cut | 50 | 2633 | 988 | 37.5% |
| 13,000 | Sinh tự do | Full | 50 | 2535 | 860 | 33.9% |
| 25,000 | Replay lịch sử | Cut | 50 | 4981 | 1748 | 35.1% |
| 25,000 | Replay lịch sử | Full | 50 | 4981 | 1739 | 34.9% |
| 25,000 | Sinh tự do | Cut | 50 | 2567 | 941 | 36.7% |
| 25,000 | Sinh tự do | Full | 50 | 2535 | 856 | 33.8% |

![S1 · First rejection theo slot](figures/S1_campaign_slots.png)

[PDF](figures/S1_campaign_slots.pdf) · [Bảng mọi slot](tables/campaign_slots.csv). Bảng có số block đủ slot, số block trong risk set, số first rejection, survival và Hit@1 của replay. Giá trị hazard để trống khi risk set bằng 0.

Ví dụ sinh tự do 13K và 25K chọn theo thứ hạng Δτ effective Cut − Full trên các video ghép được. Dùng thứ tự ID để xử lý đồng hạng. Vị trí phân kỳ so với AR được giữ theo chỉ số trong trace.

| Budget | Hạng Δτ | Video | Δτ | Token Full / Cut | Phân kỳ Full / Cut |
|---:|---|---|---:|---:|---|
| 13,000 | Giảm nhiều nhất | [v_ZK4Y6nOton8](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) | -0.389 | 128 / 128 | 7 / 7 |
| 13,000 | Hạng giữa | [v_9k19UUJtldg](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) | -0.073 | 128 / 128 | 34 / 34 |
| 13,000 | Tăng nhiều nhất | [v_eS-VU_XV1K8](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) | +0.197 | 128 / 128 | 115 / 115 |
| 25,000 | Giảm nhiều nhất | [v_CTJej0rZMiI](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) | -0.578 | 128 / 128 | 23 / 23 |
| 25,000 | Hạng giữa | [v_-HpCLXdtcas](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) | -0.023 | 128 / 128 | 45 / 45 |
| 25,000 | Tăng nhiều nhất | [v_IfugNwywj-k](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) | +0.316 | 128 / 128 | 90 / 90 |

### S2 · Tiến trình sinh và attention theo tầng

Sweep SDPA lưu τ proposal và τ effective theo vòng tuyệt đối và theo ba phần đầu/giữa/cuối của output trên các arm đã xác định ở S1. τ effective đếm token commit trong các vòng hợp lệ, gồm một token của target. Bảng kèm số vòng và số video, số token, phân phối độ dài prefix và tỷ lệ chấp nhận hết block. Ở 25K, Full có τ effective 2.291, 2.203 và 2.193 lần lượt ở đầu, giữa và cuối output.

Capture bổ sung Full/Zero/Cut/Ret75/Ret50/Ret25 giữ attention mass/density theo tầng, vòng và vị trí bắt đầu block. Các dải 0–31, 32–63, 64–95 và 96–127 là vị trí token tuyệt đối. Mỗi forward có trọng số bằng nhau khi gộp trong dải. Bảng kèm số forward, số key/query trung bình và đủ các vùng attention. Chưa xác định được ba phần chuẩn hóa của capture bổ sung vì thiếu độ dài output theo ca. Ở 25K, trong capture Full, mass visual của tầng 3 là 58.5% ở dải đầu và 42.2% ở dải cuối.

![S2 · Draft iteration và attention](figures/S2_campaign_iterations.png)

[PDF](figures/S2_campaign_iterations.pdf) · [Bảng vòng và attention](tables/campaign_iterations.csv).

Lượt timing bổ sung chỉ còn summary cấp nhóm sau khi nén. Các tệp capture bổ sung lưu số forward theo tọa độ nhưng thiếu ID ca theo forward, token commit và cờ EOS/censor. Vì vậy các ô S1/S2 sinh tự do ngoài phạm vi trên, latency từng vòng và speedup theo đoạn chưa có số đo. Các ví dụ từ trace sạch dùng chỉ số phân kỳ và chiều dài sinh. Chưa có đề xuất token ID theo slot kèm nhãn visual và nguồn nhãn để phân tích lỗi theo từ hoặc ghép strata.
