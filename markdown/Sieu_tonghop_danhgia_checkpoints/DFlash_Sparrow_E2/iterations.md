## 8. Insight bổ sung · Slot và draft iteration

### S1 · First rejection theo slot

Trace sinh tự do SDPA ngày 04/12 có 50 video mỗi arm ở bốn budget cho Full, Ret75, Ret50, Ret25, Ret10 và Cut. Còn thiếu Zero. Replay Full/Cut có 50 video mỗi budget trên lịch anchor AR cố định từ replay lịch sử ở 400, 3,000, 13,000, 25,000. Hai quỹ đạo được trình bày riêng.

Ở slot k, survival là số block nhận ít nhất k proposal chia cho số block đủ slot k. Hazard là số từ chối lần đầu ở k chia cho số block đủ slot k và đã nhận k−1 proposal. Trace SDPA dùng cờ hợp lệ để loại vòng bị giới hạn độ dài hoặc EOS. Replay chỉ tính các vị trí có token đích ghi nhận, kể cả block cuối bị cắt.

| Budget | Quỹ đạo | Arm | Video tới slot | Block tới slot | First reject | Hazard |
|---:|---|---|---:|---:|---:|---:|
| 400 | Replay lịch sử | Cut | 50 | 2405 | 759 | 31.6% |
| 400 | Replay lịch sử | Full | 50 | 2405 | 763 | 31.7% |
| 400 | Sinh tự do | Cut | 50 | 2198 | 705 | 32.1% |
| 400 | Sinh tự do | Full | 50 | 2192 | 719 | 32.8% |
| 3,000 | Replay lịch sử | Cut | 50 | 2707 | 897 | 33.1% |
| 3,000 | Replay lịch sử | Full | 50 | 2707 | 918 | 33.9% |
| 3,000 | Sinh tự do | Cut | 50 | 2387 | 777 | 32.6% |
| 3,000 | Sinh tự do | Full | 50 | 2414 | 808 | 33.5% |
| 13,000 | Replay lịch sử | Cut | 50 | 2989 | 1069 | 35.8% |
| 13,000 | Replay lịch sử | Full | 50 | 2989 | 1158 | 38.7% |
| 13,000 | Sinh tự do | Cut | 50 | 2561 | 918 | 35.8% |
| 13,000 | Sinh tự do | Full | 50 | 2644 | 992 | 37.5% |
| 25,000 | Replay lịch sử | Cut | 50 | 3075 | 1077 | 35.0% |
| 25,000 | Replay lịch sử | Full | 50 | 3075 | 1218 | 39.6% |
| 25,000 | Sinh tự do | Cut | 50 | 2546 | 889 | 34.9% |
| 25,000 | Sinh tự do | Full | 50 | 2731 | 1090 | 39.9% |

![S1 · First rejection theo slot](figures/S1_campaign_slots.png)

[PDF](figures/S1_campaign_slots.pdf) · [Bảng mọi slot](tables/campaign_slots.csv). Bảng có số block đủ slot, số block trong risk set, số first rejection, survival và Hit@1 của replay. Giá trị hazard để trống khi risk set bằng 0.

Ví dụ sinh tự do 13K và 25K chọn theo thứ hạng Δτ effective Cut − Full trên các video ghép được. Dùng thứ tự ID để xử lý đồng hạng. Vị trí phân kỳ so với AR được giữ theo chỉ số trong trace.

| Budget | Hạng Δτ | Video | Δτ | Token Full / Cut | Phân kỳ Full / Cut |
|---:|---|---|---:|---:|---|
| 13,000 | Giảm nhiều nhất | [v_ZrSK-fisXGg](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) | -0.243 | 128 / 128 | 114 / 114 |
| 13,000 | Hạng giữa | [v_zxpQHLwZCug](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) | +0.072 | 128 / 128 | 16 / 16 |
| 13,000 | Tăng nhiều nhất | [v_Erje-PwY9hE](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) | +0.315 | 128 / 128 | 59 / 59 |
| 25,000 | Giảm nhiều nhất | [v_ZrSK-fisXGg](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) | -0.167 | 128 / 128 | 41 / 41 |
| 25,000 | Hạng giữa | [v_4VdS1eN3dv4](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) | +0.136 | 128 / 128 | 16 / 16 |
| 25,000 | Tăng nhiều nhất | [v_7gaC3b5nJqs](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) | +0.457 | 128 / 128 | 51 / 51 |

### S2 · Tiến trình sinh và attention theo tầng

Sweep SDPA lưu τ proposal và τ effective theo vòng tuyệt đối và theo ba phần đầu/giữa/cuối của output trên các arm đã xác định ở S1. τ effective đếm token commit trong các vòng hợp lệ, gồm một token của target. Bảng kèm số vòng và số video, số token, phân phối độ dài prefix và tỷ lệ chấp nhận hết block. Ở 25K, Full có τ effective 2.053, 2.077 và 2.097 lần lượt ở đầu, giữa và cuối output.

Capture bổ sung Ret75/Ret50/Ret25 giữ attention mass/density theo tầng, vòng và vị trí bắt đầu block. Các dải 0–31, 32–63, 64–95 và 96–127 là vị trí token tuyệt đối. Mỗi forward có trọng số bằng nhau khi gộp trong dải. Bảng kèm số forward, số key/query trung bình và đủ các vùng attention. Có thêm ba phần đầu/giữa/cuối theo vị trí bắt đầu block chia cho độ dài output sinh tự do của từng ca trong capture lịch sử Full/Zero/Cut của Sparrow. Bảng cung cấp số video và forward đóng góp. Ở 25K, trong capture Ret50, mass visual của tầng 3 là 26.6% ở dải đầu và 22.0% ở dải cuối.

![S2 · Draft iteration và attention](figures/S2_campaign_iterations.png)

[PDF](figures/S2_campaign_iterations.pdf) · [Bảng vòng và attention](tables/campaign_iterations.csv).

Lượt timing bổ sung chỉ còn summary cấp nhóm sau khi nén. Các tệp capture bổ sung lưu số forward theo tọa độ nhưng thiếu ID ca theo forward, token commit và cờ EOS/censor. Vì vậy các ô S1/S2 sinh tự do ngoài phạm vi trên, latency từng vòng và speedup theo đoạn chưa có số đo. Các ví dụ từ trace sạch dùng chỉ số phân kỳ và chiều dài sinh. Chưa có đề xuất token ID theo slot kèm nhãn visual và nguồn nhãn để phân tích lỗi theo từ hoặc ghép strata.
