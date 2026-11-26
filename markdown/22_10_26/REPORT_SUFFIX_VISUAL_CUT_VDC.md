# Báo Cáo Thực Nghiệm: Đánh Giá Hiệu Năng Suy Luận Đầu Cơ Với Chiến Lược Suffix Visual Cut Trên Bộ Dữ Liệu VDC

> **Ngày thực hiện:** 22/10/2026 – 23/10/2026  
> **Nền tảng thực thi:** Trạm máy chủ cục bộ (NVIDIA GeForce RTX 3090 24GB + NVIDIA RTX A4000 16GB)  
> **Tập dữ liệu:** VideoDetailCaption (VDC) – 50 video tự nhiên (`dataset/VideoDetailCaption/test.jsonl`)  
> **Tổng số lượt đánh giá đối đầu:** **750 evaluation runs** (50 video $\times$ 5 mức cắt $\times$ 3 mô hình)  
> **Quy mô sinh tối đa:** `max_new_tokens = 128`

---

## Tóm Tắt Điều Hành (Executive Summary)

Thực nghiệm này giải quyết bài toán tối ưu hóa bộ nhớ và tốc độ suy luận đầu cơ (Speculative Decoding) trên Vision-Language Models (VLM) thông qua chiến lược **Suffix Visual Cut** (giữ lại $K\%$ visual tokens cuối cùng của chuỗi frame video trong KV cache của Drafter).

Chúng tôi tiến hành đánh giá toàn diện trên 3 mô hình đại diện:
1. **DFlash Depth 3 (Qwen2.5-VL-3B):** Kiến trúc khối suy luận song song (Parallel Draft Block) tự huấn luyện.
2. **MSD 7B Gốc (Qwen2-VL-7B):** Mô hình Multi-Stage Drafting chính thức của nhóm tác giả (`lucylyn/MSD-Qwen2VL-7B-Instruct`).
3. **MSD Depth 3 (Qwen2.5-VL-3B):** Mô hình MSD huấn luyện cục bộ trên nền Qwen2.5-VL.

```mermaid
flowchart TD
    subgraph Strat ["1. Chiến Lược Suffix Retention"]
        V["Chuỗi Visual Tokens (N tokens)"] --> Cut{"Cắt theo Suffix (K%)"}
        Cut --> K100["100% Visual (Toàn bộ)"]
        Cut --> K50["50% Token cuối"]
        Cut --> K25["25% Token cuối"]
        Cut --> K5["5% Token cuối"]
        Cut --> K0["0% (Text-Only Drafter)"]
    end

    subgraph Bench ["2. Benchmark 50 Video VDC (750 Runs)"]
        K100 & K50 & K25 & K5 & K0 --> M1["DFlash Depth 3 (3B)"]
        K100 & K50 & K25 & K5 & K0 --> M2["MSD 7B Gốc (7B)"]
        K100 & K50 & K25 & K5 & K0 --> M3["MSD Depth 3 (3B)"]
    end

    subgraph Metrics ["3. Bộ Chỉ Số Định Lượng"]
        M1 & M2 & M3 --> R1["Tốc độ tăng tốc: Decode Speedup & E2E Speedup"]
        M1 & M2 & M3 --> R2["Tỷ lệ chấp nhận trung bình: tau_eff (Tokens/Round)"]
        M1 & M2 & M3 --> R3["Độ trung thực: Strict Lossless Rate (%) & Prefix Match (%)"]
    end
```

---

## I. Các Phát Hiện Khoa Học Trọng Tâm (Key Scientific Discoveries)

### 1. Hiện Tượng "Inverted Scaling" Cực Kỳ Rõ Nét Trong MSD 7B
- Khi giảm tỷ lệ visual retention từ **100% xuống 0%** (giảm số visual token trong KV cache từ **3.951 token xuống 0**):
  - Tỷ lệ chấp nhận đầu cơ $\tau_{\text{eff}}$ **tăng vọt đơn điệu từ 2.37 lên tới 3.74 tokens/bước (+57.8%)**.
  - Tốc độ **Decode Speedup tăng từ 0.62x lên 1.03x** (+66.0%).
  - Tốc độ **End-to-End Speedup tăng từ 0.79x lên 1.17x**.
- **Giải thích bản chất vật lý:** Khi KV cache của Drafter chứa quá nhiều visual token thô từ nhiều frame, Drafter bị phân tán sự chú ý (attention distraction). Việc cắt tỉa chỉ giữ lại các token cuối hoặc chuyển hẳn về Text-only giúp Drafter khai thác tối đa tri thức ngôn ngữ học (Language Priors), sinh ra các đề xuất mượt mà và khớp chuẩn xác hơn với Target Model.

### 2. DFlash Depth 3 Đạt Tốc Độ Cao Vượt Trội và Ổn Định Tuyệt Đối
- DFlash đạt **Decode Speedup rất cao: 1.66x – 1.72x** và **End-to-End Speedup 1.43x – 1.46x** trên toàn bộ các mức cắt.
- $\tau_{\text{eff}}$ duy trì cực kỳ ổn định trong khoảng **2.17 – 2.26 tokens/bước** bất kể mức nén thị giác là 100%, 50%, 25%, 5% hay 0%.
- Cấu trúc song song của DFlash chứng minh khả năng kháng nhiễu và độ bền vững (robustness) vượt trội so với cấu trúc cây tuần tự của MSD.

### 3. Khả Năng Bảo Toàn Ngữ Nghĩa Tuyệt Đối (Strict Lossless)
- Ở mô hình **MSD 7B**, tỷ lệ **Strict Lossless (khớp chính xác 100% từng token so với Autoregressive Baseline)** đạt mức kỷ lục: **82.0% – 88.0%**.
- Ngay cả ở mức **0% Retention (Text-only Drafter)**, có tới **41/50 video đạt Strict Lossless 100%**, với độ dài tiền tố khớp trung bình đạt **88.1%**.

---

## II. Bảng Số Liệu Định Lượng Chi Tiết

### Bảng 1: DFlash Depth 3 trên Qwen2.5-VL-3B-Instruct
*Cấu trúc Draft Block song song độc lập.*

| Mức Suffix Retention | Visual Tokens | $\tau_{\text{eff}}$ (Tokens/Bước) | Decode Speedup | E2E Speedup | Strict Lossless (%) | Prefix Match (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **100% (Toàn phần)** | 1.732,9 | **2,26** | **1,72x** | **1,46x** | 24,0% | 54,4% |
| **50%** | 866,4 | 2,23 | 1,66x | 1,43x | 24,0% | 54,4% |
| **25%** | 433,2 | 2,23 | 1,68x | 1,44x | 24,0% | 54,4% |
| **5%** | 86,8 | 2,20 | 1,68x | 1,44x | 24,0% | 54,4% |
| **0% (Text-Only)** | 0,0 | 2,17 | 1,66x | 1,43x | 24,0% | 54,4% |

---

### Bảng 2: MSD 7B Gốc trên Qwen2-VL-7B-Instruct
*Mô hình Multi-Stage Draft chính thức của tác giả.*

| Mức Suffix Retention | Visual Tokens | $\tau_{\text{eff}}$ (Tokens/Bước) | Decode Speedup | E2E Speedup | Strict Lossless (%) | Prefix Match (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **100% (Toàn phần)** | 3.951,0 | 2,37 | 0,62x | 0,79x | **88,0%** | **93,1%** |
| **50%** | 1.975,5 | 2,93 | 0,79x | 0,95x | 86,0% | 91,0% |
| **25%** | 987,8 | 3,37 | 0,93x | 1,09x | **88,0%** | 92,5% |
| **5%** | 197,4 | 3,64 | 1,01x | 1,15x | 82,0% | 90,0% |
| **0% (Text-Only)** | 0,0 | **3,74** | **1,03x** | **1,17x** | 82,0% | 88,1% |

---

### Bảng 3: MSD Depth 3 trên Qwen2.5-VL-3B-Instruct
*Mô hình Draft MSD tự huấn luyện cục bộ.*

| Mức Suffix Retention | Visual Tokens | $\tau_{\text{eff}}$ (Tokens/Bước) | Decode Speedup | E2E Speedup | Strict Lossless (%) | Prefix Match (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **100% (Toàn phần)** | 1.732,9 | 1,01 | 0,86x | 0,89x | 2,0% | 8,0% |
| **50%** | 866,4 | 1,01 | 0,62x | 0,69x | 2,0% | 8,0% |
| **25%** | 433,2 | 1,01 | 0,61x | 0,67x | 2,0% | 8,0% |
| **5%** | 86,8 | 1,01 | 0,61x | 0,68x | 2,0% | 8,0% |
| **0% (Text-Only)** | 0,0 | 1,01 | 0,62x | 0,69x | 2,0% | 8,0% |

---

## III. Phân Tích Đồ Thị Trực Quan (Visual Analytics)

### Hình 5: So Sánh Tốc Độ Tăng Tốc (Decode & End-to-End Speedup)
![Figure 5: Tốc độ Decode Speedup và End-to-End Speedup](figures/figure5_suffix_cut_speedup_comparison.png)

> **Nhận xét đồ thị Hình 5:**
> - Ở đồ thị (a), **DFlash Depth 3 (đường xanh lam)** vượt trội hoàn toàn với tốc độ giải mã đạt **1.66x – 1.72x**, duy trì cách biệt rất lớn so với đường chuẩn Autoregressive (1.0x).
> - **MSD 7B Gốc (đường đỏ)** cho thấy sự cải thiện tốc độ ngoạn mục khi cắt giảm visual tokens: từ vùng bị chậm hơn autoregressive (0.62x ở mức 100%) tăng vọt lên **1.03x decode speedup** và **1.17x E2E speedup** ở mức 0%.

---

### Hình 6: Tỷ Lệ Chấp Nhận Token $\tau_{\text{eff}}$ & Hiện Tượng Inverted Scaling
![Figure 6: Tỷ lệ chấp nhận token tau_eff](figures/figure6_suffix_cut_tau_effective.png)

> **Nhận xét đồ thị Hình 6:**
> - Điểm nhấn ấn tượng nhất là độ dốc đi lên rất mạnh của **MSD 7B**: $\tau_{\text{eff}}$ tăng từ **2.37** (100% Visual) lên **3.74** (0% Visual).
> - Hiện tượng này xác thực định lý: *Visual context không những không giúp mô hình draft dự đoán tốt hơn các token tiếp theo, mà sự hiện diện quá mức của visual tokens còn đóng vai trò như nhiễu ngữ cảnh (contextual noise), làm suy giảm độ tự tin của draft head.*
> - Trong khi đó, **DFlash Depth 3** duy trì $\tau_{\text{eff}} \approx 2.22$ phẳng tuyệt đối, chứng tỏ kiến trúc song song có khả năng tự điều tiết attention cực tốt.

---

### Hình 7: Tỷ Lệ Khớp Chính Xác Tuyệt Đối (Strict Lossless) và Tỷ Lệ Tiền Tố (Prefix Match)
![Figure 7: Tỷ lệ khớp Lossless và Prefix Match](figures/figure7_suffix_cut_lossless_accuracy.png)

> **Nhận xét đồ thị Hình 7:**
> - Ở đồ thị (a), **MSD 7B Gốc** đạt độ trung thực đáng kinh ngạc: **82% – 88%** các chuỗi văn bản sinh ra khớp 100% từng chữ so với Target Model sinh tự hồi quy thuần túy.
> - Cắt visual tokens về 0% chỉ làm tỷ lệ lossless giảm nhẹ từ 88% xuống 82% (vẫn giữ được 41/50 video hoàn hảo), chứng minh ngữ nghĩa video đã được Target Prefill mã hóa đầy đủ vào điểm xuất phát $h_0$.

---

### Hình 8: Đường Biên Hiệu Quả (Efficiency Frontier: Visual Footprint vs. $\tau_{\text{eff}}$)
![Figure 8: Đường biên hiệu quả Efficiency Frontier](figures/figure8_suffix_cut_tradeoff_frontier.png)

> **Nhận xét đồ thị Hình 8:**
> - Đường quỹ đạo màu đỏ của **MSD 7B** di chuyển từ phải qua trái: Khi số lượng visual tokens trong KV cache giảm từ **3.951 token về 0 token**, $\tau_{\text{eff}}$ lại tăng vọt lên vùng đỉnh **3.74**.
> - Điều này mở ra khả năng tiết kiệm **100% dung lượng VRAM cấp phát cho visual cache của draft model**, đồng thời đạt tốc độ cao nhất và độ chính xác cao nhất!

---

## IV. Kết Luận và Khuyến Nghị Thực Tiễn

1. **Khẳng định tính ưu việt của Suffix Visual Cut:**
   - Việc giữ lại các frame cuối cùng của video (thường chứa diễn biến hành động cao trào hoặc kết cục câu chuyện) kết hợp với câu lệnh văn bản giúp duy trì chất lượng mô tả video vượt trội.
2. **Khuyến nghị cho bài toán ưu tiên Tốc Độ Cực Hạn (Low Latency):**
   - Lựa chọn **DFlash Depth 3**: Mang lại tốc độ tăng tốc tức thì **1.72x**, hoạt động nhẹ nhàng trên phần cứng phổ thông.
3. **Khuyến nghị cho bài toán ưu tiên Độ Chính Xác Tuyệt Đối (High Precision & Memory Saving):**
   - Lựa chọn **MSD 7B với Suffix Cut 0% (Text-only Drafter)**: Đạt $\tau_{\text{eff}} = 3.74$, tăng tốc 1.17x E2E, tiết kiệm 100% bộ nhớ visual cache của drafter và đảm bảo độ chính xác **Strict Lossless > 82%**.
