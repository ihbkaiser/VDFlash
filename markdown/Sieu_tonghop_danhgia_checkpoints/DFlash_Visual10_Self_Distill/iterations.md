## 8. Insight bổ sung · Slot và draft iteration

### S1 · First rejection theo slot

Trace sinh tự do SDPA ngày 04/12 có 50 video mỗi arm ở bốn budget cho Ret10. Còn thiếu Full, Ret75, Ret50, Ret25, Cut và Zero. Replay Full/Cut có 50 video mỗi budget trên lịch anchor AR cố định từ job bổ sung p2-030, p2-031, p2-033, p2-034. Hai quỹ đạo được trình bày riêng.

Ở slot k, survival là số block nhận ít nhất k proposal chia cho số block đủ slot k. Hazard là số từ chối lần đầu ở k chia cho số block đủ slot k và đã nhận k−1 proposal. Trace SDPA dùng cờ hợp lệ để loại vòng bị giới hạn độ dài hoặc EOS. Replay chỉ tính các vị trí có token đích ghi nhận, kể cả block cuối bị cắt.

| Budget | Quỹ đạo | Arm | Video tới slot | Block tới slot | First reject | Hazard |
|---:|---|---|---:|---:|---:|---:|
| 400 | Replay bổ sung | Cut | 50 | 2352 | 753 | 32.0% |
| 400 | Replay bổ sung | Full | 50 | 2352 | 715 | 30.4% |
| 400 | Sinh tự do | Ret10 | 50 | 2151 | 696 | 32.4% |
| 3,000 | Replay bổ sung | Cut | 50 | 2707 | 937 | 34.6% |
| 3,000 | Replay bổ sung | Full | 50 | 2707 | 928 | 34.3% |
| 3,000 | Sinh tự do | Ret10 | 50 | 2371 | 760 | 32.1% |
| 13,000 | Replay bổ sung | Cut | 50 | 2895 | 1033 | 35.7% |
| 13,000 | Replay bổ sung | Full | 50 | 2895 | 1011 | 34.9% |
| 13,000 | Sinh tự do | Ret10 | 50 | 2479 | 809 | 32.6% |
| 25,000 | Replay bổ sung | Cut | 50 | 2912 | 981 | 33.7% |
| 25,000 | Replay bổ sung | Full | 50 | 2912 | 985 | 33.8% |
| 25,000 | Sinh tự do | Ret10 | 50 | 2438 | 783 | 32.1% |

![S1 · First rejection theo slot](figures/S1_campaign_slots.png)

[PDF](figures/S1_campaign_slots.pdf) · [Bảng mọi slot](tables/campaign_slots.csv). Bảng có số block đủ slot, số block trong risk set, số first rejection, survival và Hit@1 của replay. Giá trị hazard để trống khi risk set bằng 0.

### S2 · Tiến trình sinh và attention theo tầng

Sweep SDPA lưu τ proposal và τ effective theo vòng tuyệt đối và theo ba phần đầu/giữa/cuối của output trên các arm đã xác định ở S1. τ effective đếm token commit trong các vòng hợp lệ, gồm một token của target. Bảng kèm số vòng và số video, số token, phân phối độ dài prefix và tỷ lệ chấp nhận hết block. Ở 25K, Ret10 có τ effective 2.416, 2.268 và 2.271 lần lượt ở đầu, giữa và cuối output.

Capture bổ sung Full/Zero/Cut/Ret75/Ret50/Ret25 giữ attention mass/density theo tầng, vòng và vị trí bắt đầu block. Các dải 0–31, 32–63, 64–95 và 96–127 là vị trí token tuyệt đối. Mỗi forward có trọng số bằng nhau khi gộp trong dải. Bảng kèm số forward, số key/query trung bình và đủ các vùng attention. Chưa xác định được ba phần chuẩn hóa của capture bổ sung vì thiếu độ dài output theo ca. Ở 25K, trong capture Full, mass visual của tầng 3 là 68.5% ở dải đầu và 51.0% ở dải cuối.

![S2 · Draft iteration và attention](figures/S2_campaign_iterations.png)

[PDF](figures/S2_campaign_iterations.pdf) · [Bảng vòng và attention](tables/campaign_iterations.csv).

Lượt timing bổ sung chỉ còn summary cấp nhóm sau khi nén. Các tệp capture bổ sung lưu số forward theo tọa độ nhưng thiếu ID ca theo forward, token commit và cờ EOS/censor. Vì vậy các ô S1/S2 sinh tự do ngoài phạm vi trên, latency từng vòng và speedup theo đoạn chưa có số đo. Các ví dụ từ trace sạch dùng chỉ số phân kỳ và chiều dài sinh. Chưa có đề xuất token ID theo slot kèm nhãn visual và nguồn nhãn để phân tích lỗi theo từ hoặc ghép strata.
