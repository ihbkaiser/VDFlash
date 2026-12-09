## 8. Insight bổ sung · Slot và draft iteration

### S1 · First rejection theo slot

Chưa có trace sinh tự do DSpark cấp vòng/slot cho bốn budget. Replay Full/Cut có 50 video mỗi budget trên lịch anchor AR cố định từ job bổ sung p4-055, p4-056, p4-057, p4-058. Hai quỹ đạo được trình bày riêng.

Ở slot k, survival là số block nhận ít nhất k proposal chia cho số block đủ slot k. Hazard là số từ chối lần đầu ở k chia cho số block đủ slot k và đã nhận k−1 proposal. Trace SDPA dùng cờ hợp lệ để loại vòng bị giới hạn độ dài hoặc EOS. Replay chỉ tính các vị trí có token đích ghi nhận, kể cả block cuối bị cắt.

| Budget | Quỹ đạo | Arm | Video tới slot | Block tới slot | First reject | Hazard |
|---:|---|---|---:|---:|---:|---:|
| 400 | Replay bổ sung | Cut | 50 | 2868 | 1471 | 51.3% |
| 400 | Replay bổ sung | Full | 50 | 2868 | 1439 | 50.2% |
| 3,000 | Replay bổ sung | Cut | 50 | 3132 | 1680 | 53.6% |
| 3,000 | Replay bổ sung | Full | 50 | 3132 | 1592 | 50.8% |
| 13,000 | Replay bổ sung | Cut | 50 | 3281 | 1870 | 57.0% |
| 13,000 | Replay bổ sung | Full | 50 | 3281 | 1780 | 54.3% |
| 25,000 | Replay bổ sung | Cut | 50 | 3270 | 1855 | 56.7% |
| 25,000 | Replay bổ sung | Full | 50 | 3270 | 1753 | 53.6% |

![S1 · First rejection theo slot](figures/S1_campaign_slots.png)

[PDF](figures/S1_campaign_slots.pdf) · [Bảng mọi slot](tables/campaign_slots.csv). Bảng có số block đủ slot, số block trong risk set, số first rejection, survival và Hit@1 của replay. Giá trị hazard để trống khi risk set bằng 0.

### S2 · Tiến trình sinh và attention theo tầng

Summary sweep DSpark giữ τ toàn lượt. Thiếu bộ đếm commit và cờ hợp lệ theo vòng để xác định τ theo vòng hoặc ba phần output.

Capture bổ sung Full/Zero/Cut/Ret75/Ret50/Ret25 giữ attention mass/density theo tầng, vòng và vị trí bắt đầu block. Các dải 0–31, 32–63, 64–95 và 96–127 là vị trí token tuyệt đối. Mỗi forward có trọng số bằng nhau khi gộp trong dải. Bảng kèm số forward, số key/query trung bình và đủ các vùng attention. Chưa xác định được ba phần chuẩn hóa của capture bổ sung vì thiếu độ dài output theo ca. Ở 25K, trong capture Full, mass visual của tầng 3 là 64.0% ở dải đầu và 43.9% ở dải cuối.

![S2 · Draft iteration và attention](figures/S2_campaign_iterations.png)

[PDF](figures/S2_campaign_iterations.pdf) · [Bảng vòng và attention](tables/campaign_iterations.csv).

Lượt timing bổ sung chỉ còn summary cấp nhóm sau khi nén. Các tệp capture bổ sung lưu số forward theo tọa độ nhưng thiếu ID ca theo forward, token commit và cờ EOS/censor. Vì vậy các ô S1/S2 sinh tự do ngoài phạm vi trên, latency từng vòng và speedup theo đoạn chưa có số đo. Các ví dụ từ trace sạch dùng chỉ số phân kỳ và chiều dài sinh. Chưa có đề xuất token ID theo slot kèm nhãn visual và nguồn nhãn để phân tích lỗi theo từ hoặc ghép strata.
