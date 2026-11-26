# Phase A Master Document: Context Focusing cho DFlash
> **Bản tài liệu duy nhất (Single Source of Truth) phục vụ viết Paper và Kiểm soát Thực nghiệm**  
> *Cập nhật ngày: 21/10/2026* | *Trạng thái: Coverage, normalized-coverage, acceptance diagnostic, verified-prefix audit, E2E/budget sweeps và fixed-state selector replay GPU đã chạy. E2E budget sweep vẫn ủng hộ B=384/effective 304 làm operating point tạm. Selector E2E pilot 3 sample đang chạy trên Modal `ap-VDkg4QPGI6yss59fhgLcEm`; request đầu tiên báo `status=ok`, `exact=True`, chưa có summary. Fixed-state replay 73 state/10 GovReport không cho thấy M1 nhỉnh acceptance hơn M0 một cách rõ ràng; chỉ có 1 state thắng ở B=512, nơi A_before=2 và Jaccard mask M1/M0=0,543. M2/M3 không bền khi lọc source rollout khớp AR và scoring tốn hơn. AR parity của source rollout đạt 17/20; chưa có held-out hoặc xác nhận FA4/B200/full study.*

---

## Mạch dẫn truyện tổng quan (Paper Story Flow)

```mermaid
flowchart TD
    A["Motivation: DFlash và context focusing"]
    --> B["Chọn target attention layer"]
    --> C["Định nghĩa selectors và baseline vị trí"]
    --> D["Coverage matrix và layer sweep (đã chạy)"]
    --> E["Coverage Verify: valid prefix + runtime chunk (đã chạy)"]
    --> F["Acceptance closed-loop theo selector (đã chạy, diagnostic)"]
    --> G["Insight: chunk128 làm M1 gần M0; chưa có acceptance win"]
    --> H["Method Phase A"]
    --> I["Runtime, parity, quality và ablation"]
    --> J["Kiểm soát kỹ thuật và artifacts"]
```

> Coverage, normalized-coverage reanalysis, acceptance và audit verified-prefix đã hoàn tất trên cohort 10 tài liệu.
> Acceptance có sai khác với live AR ở một số request, nên chỉ dùng để định hướng phân tích tiếp;
> xem [kết quả, parity và giới hạn diễn giải](../experiments/phase_a_diagnostics/RESULTS.md)
> cùng [protocol đã đăng ký](PHASE_A_DIAGNOSTIC_EXPERIMENTS.md).

---

## 1. Động cơ nghiên cứu: Tại sao Non-autoregressive Drafter cần Context Focusing?

### 1.1. Thách thức của Non-autoregressive Drafter trong tóm tắt văn bản dài
Trong bài toán tóm tắt văn bản dài (**Long-Context Text Summarization**), mô hình suy luận thường phải xử lý ngữ cảnh hàng chục nghìn tokens ($N \ge 8\text{K}, 16\text{K}$). Để vượt qua giới hạn độ trễ của autoregressive decoding, **DFlash** đề xuất sử dụng mô hình khuếch tán/phi tự hồi quy (diffusion/non-autoregressive drafter) để sinh đồng thời cả một khối $\gamma=15$ candidate tokens song song trong một forward pass duy nhất.

Tuy nhiên, khi đối mặt với văn bản dài, DFlash vấp phải hai rào cản nghiêm trọng:
1. **Gánh nặng tính toán ma trận Attention**:
   - Drafter vẫn phải nạp và tính toán attention trên toàn bộ $N$ tokens KV cache của tài liệu.
   - Với block sinh cố định, phần attention của drafter phải đọc nhiều KV hơn khi $N$ tăng. Mức tăng latency thực tế phụ thuộc kernel và phần việc còn lại của forward, cần đo theo backend.
2. **Nhiễu ngữ cảnh (Context Distraction) & Tụt dốc chất lượng sinh**:
   - Khác với autoregressive drafter chỉ sinh 1 token tiếp theo dựa trên từ vừa tạo, diffusion drafter phải gánh vác việc dự đoán đồng thời 15 vị trí token tương lai.
   - Khi bắt drafter quan sát toàn bộ tài liệu $N$ tokens (trong đó phần lớn không liên quan đến ý tóm tắt của block hiện tại), drafter bị nhiễu và phân tán sự chú ý.
   - **Quan sát runtime lịch sử**: Tại context 16K, Dense DFlash có trung bình **0.709 candidate được chấp nhận/round**. Đây là số candidate được nhận, không phải tổng token commit; một round còn tiến thêm parent/current token. Số đo này không xác định riêng nguyên nhân do nhiễu ngữ cảnh.

### 1.2. Mục đích cốt lõi của việc chọn đúng Context cho mỗi lần Draft
Để giải quyết tận gốc hai nút thắt trên, mục tiêu nghiên cứu là xây dựng cơ chế **Context Focusing**: chọn lọc ra một vùng ngữ cảnh làm việc thu gọn ($B \ll N$, cụ thể $B=2048$ thay vì $16384$) cung cấp cho drafter ở mỗi round sinh. Cơ chế này hướng tới **hai mục đích song hành**:
1. **Giảm KV mà draft attention đọc**: Gather tập vị trí được chọn sau RoPE để attention của drafter đọc context nhỏ hơn. Native hiện vẫn giữ toàn bộ logical draft KV cache; phép chiếu, cập nhật cache và target verification vẫn có chi phí riêng. Giảm context attention chưa đồng nghĩa giảm tương ứng thời gian toàn forward hoặc dung lượng cache lưu trữ.
2. **Duy trì hoặc cải thiện acceptance**: Context phù hợp có thể giúp sinh candidate tương thích target hơn. Đây là giả thuyết cần đo cùng chi phí selector/gather và tổng E2E; giảm budget cũng có thể làm acceptance kém đi.

### 1.3. Cơ hội từ Target Verification: tái sử dụng Q và K

Target đã verify round $t$ trên toàn context. Native Phase A dùng Q của parent và accepted prefix tại L18 cùng K trong target cache để chọn context cho round $t+1$; không thêm một forward target riêng cho selector.

FA4/SDPA không cung cấp sẵn toàn bộ attention matrix cho bước chọn này. Hook thu Q, thực hiện thêm q_norm/RoPE trên Q cần dùng, rồi selector tái dựng scaled causal QK, softmax và pooling. Capture, reconstruction, ranking và KV gather đều có overhead, phải tính trong E2E. Tín hiệu attention là heuristic dẫn đường, không phải oracle về context tối ưu cho block kế tiếp.

---

## 2. Xác định Target Attention qua tầng nào? Hệ thống 5 Core Candidates & C4 Ablation

Target Model (Qwen3-4B với 36 tầng biến đổi) sở hữu ma trận attention ở mọi tầng. Để tránh thiên lệch chủ quan khi chọn một tầng đối chứng, nghiên cứu đã khảo sát và thiết lập hệ thống **5 Core Candidates** đại diện cho các trường phái lý thuyết hiện nay, cùng **1 Cột đối chứng cô lập (C4 Early Syntax Ablation)** như thể hiện trong ma trận chuẩn:

```
                      HỆ THỐNG TARGET ATTENTION CANDIDATES
   ┌────────────────────────────────────────────────────────┬───────────────────┐
   │                  5 CORE CANDIDATES                     │   ABLATION COL    │
   ├─────────────┬─────────────┬─────────────┬──────────────┼───────────────────┤
   │ C1 {L18}    │ E3 {14-20}  │ C3 {L27}    │ C2 {L35}     │ C4 {L12}          │
   │ Retr. Core  │ Retr. Band  │ Consolid.   │ Output Sink  │ Early-Mid Syntax  │
   │ (Giữa mạng) │ (Dải giữa)  │ (Tầng sâu)  │ (Tầng cuối)  │ (Cú pháp nông)    │
   └─────────────┴─────────────┴─────────────┴──────────────┴───────────────────┘
                                       │
                         E1: Duo-Ensemble {L18, L35}
                         (Hợp nhất Retrieval + Decision)
```

### 2.1. Nhóm 5 Core Candidates (Columns 1–5 trong Ma trận)
1. **`C1: Retr. Core Layer 18 (Core)`**: **Middle Retrieval Core** — Tầng giữa (Layer 18), nơi tập trung dày đặc các Retrieval Heads chuyên dụng (theo Wu et al., ICLR 2024; Ben-Artzy et al., 2024). Đây là ứng viên mạnh nhất đại diện cho câu hỏi: *"Target Model đang thực sự đọc thông tin gì từ tài liệu?"*.
2. **`E3: Retr. Band Layers 14-20`**: **Retrieval Band** — Lấy trung bình cộng ma trận chú ý trên dải 4 tầng giữa $\{14, 16, 18, 20\}$ (lấy cảm hứng từ DuoAttention, Xiao et al. 2024). Ứng viên này giúp triệt tiêu các biến động ngẫu nhiên hoặc nhiễu cục bộ của một tầng đơn lẻ.
3. **`C3: Consolid. Layer 27`**: **Late-Middle Consolidation** — Tầng sâu chuyển tiếp (Layer 27), đóng vai trò tích hợp ngữ cảnh mức cao sau khi thu thập thông tin và trước khi chốt phân phối từ vựng.
4. **`C2: Output Sink Layer 35`**: **Attention-Aligned Retrieval & Sink** — Tầng output cuối cùng (Layer 35) trước khi chiếu ra phân phối xác suất từ vựng (theo InfiniRetri 2025; PyramidKV 2024). Tầng này chịu sự chi phối mạnh của hiện tượng attention sink và quyết định sinh token kế tiếp.
5. **`E1: Duo-Ens. {L18, L35}`**: **Duo-Ensemble** — Cặp đôi liên kết giữa Tầng Retrieval giữa mạng (L18) và Tầng Quyết định cuối mạng (L35), đại diện cho cả hai pha: *Semantic Retrieval* và *Output Commitment*.

### 2.2. Cột đối chứng cô lập: Early Syntax Ablation (Column 6)
- **`C4: Early-Mid Layer 12 (Ablation)`**: **Early-Middle Core** — Tầng trung gian sớm (Layer 12). Cột này được phân tách bằng đường nét đứt đỏ trên ma trận nhằm mục đích bóc tách (ablation): chứng minh rằng ở các tầng sớm, sự chú ý còn bị phân tán bởi cấu trúc cú pháp nông và dấu câu mở đầu, chưa hội tụ thành tín hiệu ngữ nghĩa hoàn chỉnh (độ bao phủ rớt xuống dưới $50\%$).

---

## 3. Khảo sát 5 Attention Selectors và baseline vị trí Sink–Recent

Từ tín hiệu attention của target verifier, làm thế nào để chọn ra Top-$B$ tokens tối ưu nhất cung cấp cho non-autoregressive drafter? Nghiên cứu đối chiếu **5 Thuật toán Context Selection chuẩn nguyên tác (M0, M1, M2, M3, M5)**:

> [!IMPORTANT]
> **Loại bỏ M4 (Duo-Ensemble) khỏi Ma trận cạnh tranh chính thức**:
> Trong các phiên bản thử nghiệm ban đầu, biến thể M4 (kết hợp $L_{18} + L_{35}$) từng được khảo sát. Tuy nhiên, qua rà soát học thuật nghiêm ngặt, M4 đã được **loại bỏ hoàn toàn khỏi bảng so sánh chính thức** vì 3 lý do phương pháp luận:
> 1. **Vi phạm ngân sách thông tin công bằng (Unfair Budget)**: M4 trích xuất tín hiệu từ 2 tầng ($L_{18}$ và $L_{35}$), trong khi tất cả các baseline SOTA (SnapKV, RocketKV, FastKV) và đề xuất M1 chỉ được cấp ngân sách 1 tầng duy nhất.
> 2. **Pha lẫn kỹ thuật đề xuất**: M4 sử dụng cơ chế Multi-Query trên các accepted tokens (vốn là đóng góp cốt lõi của nghiên cứu này) chứ không phải là một phương pháp độc lập từ tài liệu gốc.
> 3. **Không có tiền lệ lý thuyết trực tiếp**: Nghiên cứu DuoAttention (Xiao et al., 2024) đề xuất phân loại attention heads (retrieval vs streaming) để tỉa bớt KV heads, không phải là cơ chế trích xuất và cộng gộp 2 tầng riêng biệt.
> Do đó, M4 chỉ được xếp vào phụ lục phân tích bóc tách (Ablation Study); ma trận chính hiển thị 5 attention selectors 1-tầng cùng P0 làm baseline vị trí.

### Định nghĩa 5 Context Selectors chuẩn:
1. **`M1: DFlash-MQ` [ứng viên đề xuất ban đầu]**:
   - *Toán tử*: Multi-Query Max-Pooling trên toàn bộ các token đã được chấp nhận (`accepted-prefix` $r \in \{0, \dots, L_t\}$) tại tầng retrieval L18:
     $$s_{\text{M1}}[i] = \max_{r \in \{0, \dots, L_t\}} a_{18}[r, i]$$
   - *Trực giác*: Non-autoregressive drafter sinh đồng thời cả khối 15 candidates; do đó context cần cung cấp phải là **hợp của các đỉnh chú ý (union of attention peaks)** từ tất cả các vị trí đã được verifier phê duyệt.
2. **`M0: FastKV (Single-Q)` [Rank 2]**:
   - *Triết lý*: Baseline kinh điển đại diện cho trường phái FastKV / SpecExtend: chỉ sử dụng attention của query cuối cùng ($L_t$) đã được chấp nhận tại tầng L18 để xếp hạng context.
3. **`M2: SnapKV (1D-AvgPool k=7)` [Rank 3]**:
   - *Triết lý*: Lấy cảm hứng từ **SnapKV** (Li et al., 2024) nhằm giảm phân mảnh bộ nhớ. Áp dụng bộ lọc trung bình trượt 1D (kernel $k=7$) dọc theo trục Key trên ma trận chú ý của query cuối cùng tại tầng L18 để nắm bắt các cụm thông tin liên tục.
4. **`M3: RocketKV (1D-MaxPool k=7)` [Rank 4]**:
   - *Triết lý*: Lấy cảm hứng từ **RocketKV** (2024), áp dụng bộ lọc 1D Max-Pooling (kernel $k=7$) dọc trục Key trên tầng L18 để làm mượt phân phối chú ý và thu giữ các token lân cận.
5. **`M5: Deep Sink (Pure L35)` [Rank 5 trong nhóm attention selectors; Rank 6 khi tính P0]**:
   - *Triết lý*: Đại diện cho trường phái chỉ dùng attention tầng output cuối cùng L35 để kiểm tra giả thuyết liệu tầng sinh token có đủ khả năng định hướng ngữ cảnh dài hay không.

### 3.1. Đối chứng vị trí cố định Sink–Recent (P0)

Để kiểm tra liệu attention-guided selection có hơn một heuristic vị trí đơn giản hay không, **`P0: Fixed Sink–Recent (Head–Tail)`** làm baseline đối chứng. Đây là quy tắc chọn vị trí cố định, không đọc điểm attention và không phải phương pháp đề xuất mới:

- Với ngân sách context $B$, chọn $\lfloor B/2 \rfloor$ token đầu và $\lceil B/2 \rceil$ token cuối trong cùng miền key khả dụng mà coverage được tính; các vị trí mask và lân cận nằm trong hai cửa sổ nếu rơi vào đó.
- Vì vậy, tại $B=128$, P0 chọn đúng **64 token đầu + 64 token cuối**; tại $B=2048$, chọn **1024 token đầu + 1024 token cuối**. Hai đoạn nằm ở hai biên của context hiện có.
- P0 được chấm cùng 5 attention selectors trên cùng 960 snapshot/920 cặp next-round, các candidate layer và sáu ngân sách $B \in [128,256,512,1024,2048,4096]$. Tại $B=2048$, Core Mean P0 là **74.19%**, thấp hơn M1 **13.07 điểm phần trăm**; paired document-bootstrap 95% CI cho chênh lệch M1−P0 là **[11.92, 14.29] điểm phần trăm**.
- Số liệu paired theo tài liệu: [document_metrics.csv](../../outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/document_metrics.csv); bootstrap tái lập: [paired_core_bootstrap.json](../../outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/paired_core_bootstrap.json).

**Trạng thái:** Đã đánh giá. P0 được đưa vào cả hình coverage, bảng xếp hạng và khảo sát đa ngân sách bên dưới.

---

## 4. Thực nghiệm Ma trận Cross-Candidate Attention Coverage

> **Phạm vi diễn giải:** Các bảng và hình trong mục 4.1–4.5 là kết quả khảo
> sát token-level lịch sử. Chúng hữu ích để chọn layer và mô tả tín hiệu, nhưng
> chưa mô phỏng chunk 128 của runtime và phần coverage cũ tính cả Verify query
> rows nằm sau draft token bị từ chối. Đánh giá sát runtime hơn là accepted-prefix
> + chunk-128 audit ở mục 4.6; dùng mục đó khi kết luận M1 có hơn selector khác
> trong cấu hình Phase A.

### 4.1. Ma trận Chuẩn tại Ngân sách $B = 2048$ tokens (12.5% Context 16K)
Số liệu đo đạc khách quan theo giao thức `next-round` coverage trên 10 tài liệu GovReport (context 16K) được hiển thị trực quan tại [**`figure_matrix_heatmap_16k.png`**](file:///home/tuantb/fast_infer_text_sum/outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/matrix_experiment_A/figure_matrix_heatmap_16k.png) và bản vector [**`figure_matrix_heatmap_16k.pdf`**](file:///home/tuantb/fast_infer_text_sum/outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/matrix_experiment_A/figure_matrix_heatmap_16k.pdf):

![Target Verification Coverage Matrix — Budget B = 2048](../../outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/matrix_experiment_A/figure_matrix_heatmap_16k.png)

> 📊 **Figure 1**: *Target Verification Coverage Matrix tại Budget $B=2048$ (12.5% của 16K KV Cache; 5 attention selectors và baseline vị trí P0).*
> 🔗 Tải bản vector: [[Xem PDF Vector](../../outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/matrix_experiment_A/figure_matrix_heatmap_16k.pdf)]  
> *Ghi chú: Cột 1–5 là 5 Core Candidates; Cột 6 là C4 Early Syntax Ablation ngăn cách bởi đường nét đứt đỏ. Dấu `[Top-1]` thể hiện phương pháp đạt độ bao phủ cao nhất trên từng candidate.*

#### Bảng chi tiết số liệu thực nghiệm ($B=2048$):

| Rank | Method Code | Phương pháp / Baseline | C1: Retr. Core {L18} | E3: Retr. Band {14-20} | C3: Consolid. {L27} | C2: Output Sink {L35} | E1: Duo-Ens. {18,35} | C4: Early-Mid {L12} (Ablation) | Core Mean (5 Cands) | Core Rank | Spatial Continuity |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **M1** | **DFlash-MQ (Proposed)** | **85.27%** `[Top-1]` | **86.00%** `[Top-1]` | **89.14%** `[Top-1]` | 88.84% | **87.06%** `[Top-1]` | 86.07% | **87.26%** | **Rank 1 / 6** | 45.81% |
| 🥈 | **M0** | **FastKV (Single-Q)** | 84.98% | 85.73% | 89.04% | 88.81% | 86.89% | 85.91% | **87.09%** | **Rank 2 / 6** | 45.93% |
| 🥉 | **M2** | **SnapKV (1D-AvgPool k=7)** | 80.78% | 83.53% | 88.31% | **88.88%** | 84.83% | 85.78% | **85.27%** | **Rank 3 / 6** | **89.17%** |
| 4 | **M3** | **RocketKV (1D-MaxPool k=7)** | 80.19% | 83.00% | 87.95% | 88.71% | 84.45% | 85.35% | **84.86%** | **Rank 4 / 6** | **90.13%** |
| 5 | **P0** | **Fixed Sink–Recent (Head–Tail)** | 62.47% | 74.59% | 66.12% | 91.02% | 76.74% | 86.25% | **74.19%** | **Rank 5 / 6** | **99.95%** |
| 6 | **M5** | **Deep Sink (Pure L35)** | 57.72% | 70.18% | 59.04% | **92.93%** `[Top-1]` | 75.32% | 84.32% | **71.04%** | **Rank 6 / 6** | 58.61% |

---

### 4.2. Khảo sát Ma trận Đa Ngân Sách ($B \in [128, 256, 512, 1024, 2048, 4096]$)
Đường coverage theo ngân sách bắt đầu từ $B=128$ để thể hiện trực tiếp cấu hình P0 gồm **64 token đầu + 64 token cuối**. Lưới 4 panel dưới đây minh họa các ngân sách $B=512$ đến $4096$:

![Cross-Candidate Verification Matrix across Multiple Cache Budgets](../../outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/matrix_experiment_A/figure_matrix_heatmap_multibudget_grid.png)

> 📊 **Figure 2**: *Cross-Candidate Verification Matrix của 5 attention selectors và P0 qua 4 mức Cache Budget: (A) B=512 (3.1%), (B) B=1024 (6.2%), (C) B=2048 (12.5%), (D) B=4096 (25.0%).*
> 🔗 Tải bản vector: [[Xem PDF Vector](../../outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/matrix_experiment_A/figure_matrix_heatmap_multibudget_grid.pdf)]

#### Bảng tổng hợp Core Mean Coverage (%) qua 6 mức ngân sách cache (5 attention selectors và P0):

| Rank tại B=2048 | Method Code | Phương pháp | B=128 (0.8%) | B=256 (1.6%) | B=512 (3.1%) | B=1024 (6.2%) | B=2048 (12.5%) | B=4096 (25.0%) | Vị thế tổng quan |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 🥇 | **M1** | **DFlash-MQ (Proposed)** | **74.54%** | **77.16%** | **80.06%** | **83.41%** | **87.26%** | **91.51%** | **Rank 1 ở mọi ngân sách** |
| 🥈 | **M0** | **FastKV (Single-Q)** | 74.42% | 76.98% | 79.88% | 83.22% | 87.09% | 91.38% | Rank 2 ở mọi ngân sách |
| 🥉 | **M2** | **SnapKV (1D-AvgPool k=7)** | 71.23% | 75.59% | 78.35% | 81.50% | 85.27% | 89.82% | Rank 3 tại B≥256; Rank 4 tại B=128 |
| 4 | **M3** | **RocketKV (1D-MaxPool k=7)** | 72.26% | 75.36% | 77.88% | 81.04% | 84.86% | 89.50% | Rank 3 tại B=128; Rank 4 tại B≥256 |
| 5 | **P0** | **Fixed Sink–Recent (Head–Tail)** | 62.59% | 64.81% | 66.72% | 69.98% | 74.19% | 79.04% | Rank 5 ở mọi ngân sách |
| 6 | **M5** | **Deep Sink (Pure L35)** | 61.49% | 62.70% | 64.50% | 67.13% | 71.04% | 76.67% | Rank 6 ở mọi ngân sách |

#### Bảng chi tiết Coverage trên Retrieval Core C1 (Layer 18) qua các ngân sách:

| Rank tại B=2048 | Method Code | Phương pháp | C1 (B=128) | C1 (B=256) | C1 (B=512) | C1 (B=1024) | C1 (B=2048) | C1 (B=4096) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **M1** | **DFlash-MQ (Proposed)** | **63.13%** `[Top-1]` | **67.98%** `[Top-1]` | **73.23%** `[Top-1]` | **79.06%** `[Top-1]` | **85.27%** `[Top-1]` | **91.40%** `[Top-1]` |
| 🥈 | **M0** | **FastKV (Single-Q)** | 62.88% | 67.64% | 72.92% | 78.71% | 84.98% | 91.16% |
| 🥉 | **M2** | **SnapKV (1D-AvgPool k=7)** | 57.59% | 64.15% | 68.94% | 74.45% | 80.78% | 87.83% |
| 4 | **M3** | **RocketKV (1D-MaxPool k=7)** | 58.71% | 63.77% | 68.22% | 73.73% | 80.19% | 87.39% |
| 5 | **P0** | **Fixed Sink–Recent (Head–Tail)** | 46.28% | 49.48% | 52.40% | 56.78% | 62.47% | 69.47% |
| 6 | **M5** | **Deep Sink (Pure L35)** | 44.47% | 46.05% | 48.49% | 52.14% | 57.72% | 65.94% |

#### Coverage theo ngân sách tại candidate E1 {L18, L35}

Đường này so sánh `next-round` target-attention coverage tại cùng candidate E1; điểm $B=128$ là cấu hình P0 **64 token đầu + 64 token cuối**.

![Coverage theo ngân sách, bao gồm baseline P0](../../outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/figure1_target_coverage_all_sota.png)

> Bản vector: [PNG](../../outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/figure1_target_coverage_all_sota.png) · [PDF](../../outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/figure1_target_coverage_all_sota.pdf)

---

### 4.3. Các khảo sát Mở rộng (Multimetric, Spatial Tradeoff & Layer Profiles)

Bên cạnh ma trận nhiệt tổng hợp, hệ thống biểu đồ phân tích 5 attention selectors và P0 được cung cấp tại:
- [**Figure 3: So sánh Đa chỉ số (Multi-metric Comparison at 16K)**](../../outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/figure3_multimetric_comparison_16k.png) ([[PDF Vector](../../outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/figure3_multimetric_comparison_16k.pdf)]): Phân tích toàn diện trên 5 khía cạnh: Target Verification Coverage, Drafter Self-Coverage, Spatial Continuity, Retrieval Focus, và Sink Ratio.
- [**Figure 4: Đánh đổi Không gian giữa Tính liên tục và Độ bao phủ (Tradeoff Continuity vs Coverage)**](../../outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/figure4_tradeoff_continuity_coverage.png) ([[PDF Vector](../../outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/figure4_tradeoff_continuity_coverage.pdf)]): Minh chứng ranh giới Pareto giữa phương pháp tập trung đỉnh sắc nét (M1, M0) và phương pháp làm mịn cụm (M2, M3).
- [**Profile Phân tầng Chiều sâu qua 5 Tầng (Layer Profile Curve)**](../../outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/matrix_experiment_A/figure_matrix_layer_profile_16k.png) ([[PDF Vector](../../outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/matrix_experiment_A/figure_matrix_layer_profile_16k.pdf)]): Khảo sát sự thay đổi hành vi của các selector khi di chuyển từ tầng nông $L_{12}$ tới tầng sâu $L_{35}$.

---

### 4.4. Những Phát hiện Khoa học then chốt từ Ma trận
1. **M1 vượt baseline vị trí trên Retrieval Core & Core Mean**:
   - Trên cả 4 ứng viên chủ đạo (**`C1 {L18}`**, **`E3 {14-20}`**, **`C3 {L27}`**, **`E1 {18,35}`**), **M1 đạt vị trí Top-1 tuyệt đối ở mọi mức ngân sách** ($85.27\%$ trên C1 tại $B=2048$, $91.40\%$ tại $B=4096$).
   - Tại $B=128$, M1 đạt **74.54% Core Mean** so với P0 **62.59%** (64+64). Tại cấu hình chính $B=2048$, M1 đạt **87.26%**, cao hơn P0 **74.19%** với chênh lệch paired document-bootstrap **13.07 điểm phần trăm** (95% CI **[11.92, 14.29]**).
2. **Sự sụp đổ của Attention Sink theo layer (M5 Deep Sink L35)**:
   - Mặc dù M5 đạt $92.93\%$ trên chính tầng L35 (do hiện tượng tập trung sink tokens), nhưng khi chiếu sang các tầng Retrieval Core (C1, E3, C3), độ bao phủ **rơi tự do xuống chỉ còn $57.72\%$ trên C1 và $59.04\%$ trên C3** (thua kém M1 tới hơn **$27.5\%$**).
   - P0 đạt Core Mean **74.19%**, cao hơn M5 **71.04%**, nhưng có continuity **99.95%** vì chọn hai vùng liền kề ở hai biên; đây là đối chứng vị trí, không phải một attention selector.
3. **Đánh đổi của cơ chế Smoothing (SnapKV M2 & RocketKV M3)**:
   - Các phép pooling không gian 1D ($k=7$) của SnapKV và RocketKV giúp tăng tính liên tục vùng nhớ lên $\sim 89.2\% - 90.1\%$, nhưng làm loãng các đỉnh chú ý sắc nét, khiến coverage trên Retrieval Core bị tụt $4.5\% - 5.1\%$ so với M1 ($80.78\%$ và $80.19\%$ so với $85.27\%$).
4. **Lợi thế token-level của Multi-Query Pooling (M1 vs M0)**:
   - Trong giao thức lịch sử, M1 vượt M0 một lượng nhỏ trên C1 ở các mức ngân sách đã khảo sát. Đây là tín hiệu để đặt giả thuyết multi-query, chưa khẳng định lợi ích trong runtime; accepted-prefix + chunk-128 audit ở mục 4.6 cho thấy chênh lệch M1−M0 chỉ +0,17 pp và CI chứa 0.

---

### 4.5. Khảo sát Toàn diện Chiều sâu Tầng Selector (Target Layer Sweep: $L_0 \to L_{35}$)

Để so sánh các vị trí target layer và giải đáp câu hỏi phản biện: *"Tại sao lại chọn Tầng 18 làm Context Selector mà không phải tầng khác?"*, một thực nghiệm **Layer Sweep** đã được tiến hành trên toàn bộ **960 snapshots GPU thật** (10 tài liệu GovReport, 4 context caps $3\text{K} \to 16\text{K}$, 5 ngân sách cache).

Thực nghiệm khảo sát 8 tầng đại diện bao phủ từ đầu vào đến đầu ra: $L_0, L_{12}, L_{14}, L_{16}, L_{18}, L_{20}, L_{27}, L_{35}$. Mỗi tầng được đánh giá độc lập theo 2 cơ chế toán tử: Multi-Query Max-Pooling (MQ) và Single-Query Baseline (SQ).

![Target Selector Layer Sensitivity Curve](../../outputs/_PAPER_EXP/dflash_layer_sweep_benchmark_20261019/figure_layer_sweep_sensitivity_16k.png)

> 📊 **Figure 3**: *Đường cong nhạy cảm tầng Target Selector (Layer Sensitivity Curve) tại Budget $B=2048$ (16K Context).*  
> 🔗 Tải bản vector: [[Xem PDF Vector](../../outputs/_PAPER_EXP/dflash_layer_sweep_benchmark_20261019/figure_layer_sweep_sensitivity_16k.pdf)]  
> *Mô tả: Minh chứng đường cong hình chữ U ngược đạt đỉnh cực đại tại Layer 18 (87.26%) và sụp đổ ở hai cực biên (L0/L12 và L35).*

#### Bảng Xếp hạng Hiệu năng Context Selection qua 8 Tầng Target ($B=2048$, 16K Context):

| Hạng | Tầng Target ($L$) | Toán tử | C1: L18 Core | E3: 14-20 Band | C3: L27 Consolid. | C2: L35 Sink | E1: {18,35} Duo | C4: L12 Ablation | Core Mean (5 Cands) | Chênh lệch so với L18 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 **1** | **Layer 18** | Multi-Query | **85.27%** | **86.00%** | 89.14% | 88.84% | **87.06%** | 86.07% | **87.26% [Peak]** | **0.00% (Rank 1)** |
| 🥈 **2** | **Layer 20** | Multi-Query | 83.28% | 85.79% | 89.99% | 89.30% | 86.29% | 86.38% | **86.93%** | **-0.33%** |
| 🥉 **3** | **Layer 27** | Multi-Query | 79.82% | 83.46% | **91.27%** | 89.94% | 84.88% | 85.88% | **85.87%** | **-1.39%** |
| 4 | **Layer 16** | Multi-Query | 80.99% | 84.78% | 83.15% | 89.51% | 85.25% | 87.18% | **84.74%** | **-2.52%** |
| 5 | **Layer 14** | Multi-Query | 72.28% | 79.77% | 71.90% | 89.86% | 81.07% | 87.04% | **78.98%** | **-8.28%** |
| 6 | **Layer 12** | Multi-Query | 67.04% | 76.76% | 65.98% | 89.68% | 78.36% | **88.39%** | **75.57%** | **-11.69%** |
| 7 | **Layer 35** | Multi-Query | 57.95% | 70.37% | 59.17% | **92.92%** | 75.44% | 84.40% | **71.17%** | **-16.09%** |
| 8 | **Layer 0** | Multi-Query | 47.94% | 61.47% | 54.45% | 90.09% | 69.01% | 79.54% | **64.59%** | **-22.67%** |

![Layer Sensitivity across Multiple Budgets](../../outputs/_PAPER_EXP/dflash_layer_sweep_benchmark_20261019/figure_layer_sweep_multibudget.png)

> 📊 **Figure 4**: *Core Mean Coverage qua 5 mức Ngân sách Cache ($B=256 \to 4096$) theo Chiều sâu Tầng Selector ($L$).*  
> 🔗 Tải bản vector: [[Xem PDF Vector](../../outputs/_PAPER_EXP/dflash_layer_sweep_benchmark_20261019/figure_layer_sweep_multibudget.pdf)]

#### Khảo sát Đa Ngân Sách ($B \in [256, 512, 1024, 2048, 4096]$):
Layer 18 khẳng định vị thế **Rank 1 Tuyệt đối trên mọi mức ngân sách**, với dải tầng $L_{16}-L_{27}$ đóng vai trò vùng đệm vững chắc:

| Tầng ($L$) | $B=256$ (1.6%) | $B=512$ (3.1%) | $B=1024$ (6.2%) | $B=2048$ (12.5%) | $B=4096$ (25.0%) | Vị thế tổng quan |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **L18** | **77.16%** | **80.06%** | **83.41%** | **87.26%** | **91.51%** | 🥇 **Rank 1 Peak trên mọi budget** |
| **L20** | 77.08% | 80.01% | 83.26% | 86.93% | 91.09% | 🥈 Rank 2 (sát nút L18) |
| **L27** | 76.11% | 78.79% | 82.02% | 85.87% | 90.39% | 🥉 Rank 3 (Consolidation) |
| **L16** | 66.72% | 71.33% | 77.65% | 84.74% | 90.70% | Hạng 4 |
| **L14** | 65.17% | 68.58% | 73.12% | 78.98% | 86.21% | Hạng 5 |
| **L12** | 64.62% | 67.06% | 70.55% | 75.57% | 82.24% | Hạng 6 (Syntax noise) |
| **L35** | 62.75% | 64.53% | 67.25% | 71.17% | 76.76% | Hạng 7 (Sink collapse) |
| **L0** | 61.38% | 62.03% | 62.92% | 64.59% | 67.78% | Đội sổ (Input embedding) |

![Multi-Query vs Single-Query Advantage across Layers](../../outputs/_PAPER_EXP/dflash_layer_sweep_benchmark_20261019/figure_layer_sweep_mq_vs_sq.png)

> 📊 **Figure 5**: *So sánh Lợi thế của Multi-Query Max-Pooling so với Single-Query trên từng Tầng.*  
> 🔗 Tải bản vector: [[Xem PDF Vector](../../outputs/_PAPER_EXP/dflash_layer_sweep_benchmark_20261019/figure_layer_sweep_mq_vs_sq.pdf)]  
> *Mô tả: Trên mọi tầng được khảo sát, Multi-Query đều vượt trội hơn Single-Query, khẳng định non-autoregressive drafter sinh đồng thời khối candidate luôn cần hợp tập các đỉnh chú ý.*

### 4.6. Thực nghiệm chẩn đoán: coverage, accepted-prefix audit và acceptance

Ma trận coverage ban đầu cho thấy selector nào phủ được attention Verify ở
round kế tiếp, nhưng chưa cho biết điều đó có giúp DFlash chấp nhận nhiều
candidate hơn hay không. Hai phép đo ghép cặp dưới đây đã chạy trên cùng cohort
cache để trả lời hai câu hỏi này:

1. **Acceptance closed-loop**: chạy lại DFlash thật với Dense, M0, M1, M2, M3,
   M5 và P0; mỗi nhánh tự tính selector ở từng round. Metric chính là số draft
   candidate được chấp nhận trên mỗi Verify round, tại cùng effective budget.
   Snapshot attention đơn lẻ không đủ để giả lập acceptance của selector khác.
2. **Coverage ngoài anchor/sink**: chọn indices ở snapshot round `t`, chấm trên
   Verify attention của `t+1`, nhưng loại first16, recent32 và 16 vị trí draft
   block khỏi cả tử số lẫn mẫu số. Báo conditional non-anchor mass coverage
   cùng Recall@Top-1/5%, và giữ raw coverage làm đối chứng.

**Kết quả coverage.** Trên 960 snapshot, 920 cặp round liên tiếp và 10 tài
liệu, tại $B=2048$, M1 đạt 86,28% non-anchor mass coverage so với 85,86% của
M0; paired document-bootstrap chênh lệch là +0,42 điểm phần trăm (95% CI
[+0,23; +0,67]). Đây là kết quả lịch sử ở token-level, dùng đủ 15 query rows
của Verify kế tiếp. Audit bổ sung chỉ giữ query thuộc accepted prefix và replay
selection chunk 128 như cấu hình Phase A:

**Normalized coverage trên toàn ma trận selector/budget.** Reanalysis v2 đo
`η=C(S)/C*_K`, trong đó `S` là tập context thực selector giữ chung cho 15
query rows; oracle chọn Top-K chung trên toàn prefix hiện tại, với K bằng tổng
số token thực được chọn (B ở token-level). Tử số và oracle vì vậy dùng cùng
cardinality, kể cả sink/recent slots trong B. Pooled, tham chiếu Verify L18,
η của M0/M1 lần lượt là 70,42%/71,14% tại B=128; 78,14%/79,31% tại B=256;
84,29%/85,29% tại B=512; 89,50%/90,35% tại B=1.024; 94,17%/94,65% tại
B=2.048; và 96,68%/96,94% tại B=4.096. Paired delta M1−M0 dương ở cả sáu
budget; tại B=2.048 là **+0,48 điểm phần trăm** (95% CI `[+0,26; +0,78]`,
bootstrap theo 10 tài liệu). Phân tích dùng 960 snapshots, 920 cặp, 4 context
cap; artifact có 3.811 cell selector/layer/reference/budget hợp lệ.

Lượt normalized coverage ban đầu có mismatch cardinality giữa numerator và
oracle; 200/1.840 giá trị pair-method M0/M1 cho η>1. Kết quả 95,41%/95,90% đã được thay bằng
v2. Coverage tuyệt đối cũ được tái tạo đến sai số máy. Lát cắt chunk-128 mới
dùng đủ 15 query rows, giữ trung bình 1.954 token tại nominal B=2.048; M1
normalized thấp hơn M0 0,44 pp `[−0,65; −0,24]` trên query block đầy đủ. Cả hai metric là proxy trên
attention; không chứng minh acceptance, summary quality hoặc speedup. Công
thức, theo-cap breakdown và artifacts nằm trong
[báo cáo thực nghiệm](../experiments/phase_a_diagnostics/RESULTS.md#coverage-chuan-hoa-theo-oracle-cung-ngan-sach).

| Metric tại B=2048 | Token-level, valid prefix | Chunk 128, valid prefix |
|---|---:|---:|
| M0 non-anchor coverage | 91,12% | 80,69% |
| M1 non-anchor coverage | 91,54% | 80,87% |
| M1 − M0 | +0,42 pp `[+0,20; +0,65]` | +0,17 pp `[−0,04; +0,38]` |
| M1 − M2 | +5,64 pp `[+4,99; +6,29]` | +3,18 pp `[+2,71; +3,72]` |
| M1 − M3 | +6,51 pp `[+5,81; +7,25]` | +4,25 pp `[+3,67; +4,92]` |

Chunk-level selection khác đáng kể token-level: Jaccard M1 là 0,429
`[0,413; 0,442]`; trong chunk-128 policy, Jaccard giữa M1 và M0 là 0,862
`[0,849; 0,874]`. Do đó kết quả token-level không đại diện trực tiếp cho
runtime chunk-128. Ở cấu hình chunk 128, M1 vẫn có coverage cao hơn M2/M3,
nhưng chưa cho thấy ưu thế rõ với M0.

Trong 920 cặp, 36,4% Verify có `A=0` và trung bình chỉ 2,46/15 query rows nằm
trên accepted prefix; ở context 16K tỷ lệ `A=0` là 54,3%. Phân tầng theo số
accepted candidates trong snapshot nguồn, lợi thế chunk-128 M1−M0 tập trung ở
`A=2–4` (+0,51 pp `[+0,11; +0,90]`); ở `A=0` hai method trùng nhau, ở `A=1`
chênh lệch nhỏ, còn nhóm `A≥5` chỉ có 57 cặp. Đây là phân tích khám phá hậu
nghiệm, chưa phải kết luận xác nhận.

Phân bố chính xác trên 920 state là `A={0:336, 1:242, 2:170, 3:74, 4:41,
≥5:57}`. Ứng viên hậu nghiệm **M1-RangeGate** (M1 khi `A=2–4`, M0 ngoài khoảng)
cần chấm 1.646 thay vì 2.263 query rows, tức ít hơn 27,3% theo đếm Q rows. Đây
chưa phải phép đo kernel/latency, và ngưỡng chưa được xác nhận trên held-out.
Fixed-state replay GPU mới không đánh giá riêng policy RangeGate; nó so các arm
đã khóa M0/M1/M1C/M2/M3/P0/RecentOnly/Random.

Reanalysis query-level theo cap trên cùng 10 tài liệu cho thấy M1-RangeGate
coverage delta so với M0 lần lượt là −0,045 pp tại 3K, +0,245 pp tại 5K,
+0,372 pp tại 8K và +0,088 pp tại 16K; chỉ 8K có CI chưa hiệu chỉnh không chứa
0. Đây là phân tích hậu nghiệm của cùng cohort khám phá, không xác nhận một gate
dùng chung. Nested leave-one-document-out trên 460 chunk-128 state ở 8K/16K
chọn A=1–4 trong 8/10 fold và A=1–5+ trong 2/10; held-out coverage delta
`+0,276 pp` so với `+0,287 pp` của luôn-M1 và `+0,230 pp` của gate A=2–4.
Vì thế gate không tăng coverage so với M1, ngưỡng A=2–4 cũng không ổn định;
không triển khai RangeGate khi chưa có utility/acceptance evidence. Đây vẫn là
screen khám phá trên attention coverage, không có CI hay runtime timing. Xem
[bảng, script và artifact](../experiments/phase_a_diagnostics/RESULTS.md).

Kết quả audit gợi ý kiểm tra một selector *boundary-first, novelty-gated*:
giữ query biên làm tín hiệu chính và chỉ cộng attention của query accepted
trước đó khi nó bổ sung vùng mới. Chưa có kết quả cho biến thể này; cần đánh
giá held-out cùng budget/chunk và acceptance sau khi parity được xử lý.

#### Screening M1C: max theo query sau khi gộp attention từng chunk

M1C đảo thứ tự pooling của M1: cộng attention trong mỗi chunk 128 cho từng
query accepted, rồi lấy max qua query; khi `A=0`, M1C dùng M0. Trên nguồn local
chỉ có 32 snapshot/28 cặp của 2 tài liệu, M1C khớp M1 ở chunk 1 nhưng coverage
non-anchor thấp hơn 1,42 pp ở chunk 32 và 5,62 pp ở chunk 128; Jaccard mask
chunk-128 là 0,918. Đây là screen attention nhỏ, không chứng minh utility; nó
chỉ làm M1C thành một đối chứng cơ chế cho fixed-state replay, chưa phải
candidate được chọn. Replay GPU sau đó có M1C arm: pooled A_verify của M1C
thấp hơn M0 −0,017 tại B=384 và −0,012 tại B=512, với CI chứa/đụng 0; chi phí
score map cao hơn M0 khoảng 4,2–4,6 ms. Đây vẫn là fixed-state utility, không
phải E2E. Chi tiết, script và artifact nằm trong
[báo cáo diagnostics](../experiments/phase_a_diagnostics/RESULTS.md).

#### Fixed-state replay: coverage chưa chuyển thành acceptance advantage

Discovery replay GPU hoàn tất trên 73 state thuộc 10 tài liệu, hai context cap
và hai budget. M1−M0 pooled A_verify là 0,000 tại B=384 và +0,017 tại B=512;
M2/M3 có +0,058/+0,071 tại B=384 nhưng CI chứa 0, còn tại B=512 chỉ +0,004.
M1 và M0 vẫn chọn mask rất giống nhau (Jaccard 0,900/0,874 ở B=384/512), nhưng
accepted prefix gần như không đổi. Chỉ 17/20 source rollouts trùng target AR;
trên exact-only slice, M1 vẫn bằng M0 tại B=384 và chỉ nhỉnh +0,033 tại B=512.
M1 tốn thêm khoảng 0,4 ms score time; M2/M3 tốn thêm khoảng 6,9–7,2 ms mà chưa
cho cải thiện acceptance ổn định. Đây là bằng chứng khám phá, chưa phải E2E và
không xác lập method thắng. Phân tích cùng artifact ở
[RESULTS.md](../experiments/phase_a_diagnostics/RESULTS.md#fixed-state-selector-replay-tren-gpu).

Reanalysis mask-level cho thấy M1 thắng `A_verify` đúng một lần trong 73 state
tại B=512; state đó là exact-source, `A_before=2`, Jaccard M1/M0=0,543 và
`A_AR` cũng tăng một. 15/16 state còn lại có Jaccard `<0,9` vẫn hòa. Đây là
event hậu nghiệm, chưa đủ để học hay khóa novelty gate; Jaccard selection là
label sau khi chạy cả hai selector, không phải feature runtime. Analyzer và
artifact nằm trong [diagnostics](../experiments/phase_a_diagnostics/RESULTS.md#mask-novelty-co-di-cung-utility-cua-m1-khong).

**Kết quả acceptance.** Cohort hoàn tất 140 request (10 tài liệu × 2 context
cap × 7 arm), với đúng 2.048 token ở mọi sparse round. Acceptance length M1
pooled đạt 2,285 token/round; chênh lệch với Dense là +0,316 (95% CI
[+0,223; +0,424]), nhưng M1 không hơn có ý nghĩa thống kê M0/M2/M3/M5/P0.
Ở 16K, M2 cao hơn M1 khoảng 0,060 token/round. Do đó số liệu hiện tại chưa
chứng minh M1 tối ưu hơn các selector sparse trước đó; nó chỉ gợi ý giảm context
ở cùng budget có thể tăng acceptance so với Dense.

**Giới hạn parity.** Chỉ 17/20 request của Dense và các arm attention khớp
live AR; P0 khớp 16/20. Dense và M0–M5 có output trùng nhau trong 20/20 cặp,
còn P0 trùng Dense 19/20. Vì vậy acceptance cohort phải được ghi là
*diagnostic*, chưa phải xác nhận correctness; cần xử lý sai khác live AR và
kiểm tra logit-margin trước khi dùng làm tuyên bố paper về acceptance.

Protocol, định nghĩa anchor, metric và bootstrap theo document được ghi tại
[PHASE_A_DIAGNOSTIC_EXPERIMENTS.md](PHASE_A_DIAGNOSTIC_EXPERIMENTS.md). Bảng
kết quả đầy đủ, audit chunk, parity, artifact và hình nằm trong
[RESULTS.md](../experiments/phase_a_diagnostics/RESULTS.md). Chúng tạo phần
insight trước method; E2E/throughput, parity đã xử lý, quality và ablation vẫn
thuộc phần đánh giá sau method.

---

## 5. Method Phase A hiện tại trên native FA4 và SDPA

Method gồm hai quyết định: **chọn budget context cho drafter** và **chọn vị trí token trong budget đó**. Mục tiêu cuối cùng là giảm thời gian generation trên cùng input/output. Coverage ở mục 4 hỗ trợ lựa chọn tín hiệu M1/L18; nó chưa chứng minh budget 2048 tối ưu về latency hoặc chất lượng tóm tắt.

Phạm vi triển khai hiện tại: Transformers native, batch 1, target Qwen3 và DFlash. FA4 và SDPA dùng chung selector, controller và vòng generation. Mặc định là `fixed`; policy đề xuất `profiled` phải được bật và có profile calibration phù hợp. Cấu hình mặc định giữ **L18, M1 max-pooling, chunk 128, sink 16, recent 32**.

### 5.1. Luồng thực hiện quanh DFlash

```mermaid
flowchart TD
    P["Prefill target toàn context; thu Q cuối prompt tại L18"] --> S["M1: tái dựng causal QK, pooling, chọn chunk và anchor"]
    S --> G["Gather KV context đã chọn cho draft attention"]
    G --> D["DFlash sinh song song 15 candidate"]
    D --> V["Target verify toàn context; commit parent và accepted prefix"]
    V --> E{"Đã EOS hoặc đủ output?"}
    E -->|Có| O["Kết thúc request"]
    E -->|Chưa| C["Controller nhận thời gian/commit của budget đã thực thi"]
    C --> B["Giữ hoặc đổi budget cho draft kế tiếp"]
    B --> S
```

1. **Khởi tạo request:** `profiled` chọn budget đầu từ E2E calibration theo bin độ dài prompt; bin chưa được hỗ trợ dùng `DFLASH_PHASE_A_BUDGET`. `fixed` và `adaptive` bắt đầu từ budget cấu hình.
2. **Prefill:** target xử lý đầy đủ prompt. Hook L18 chỉ thu query cuối prompt cho selector, giảm phần q_norm/RoPE lặp lại so với thu toàn bộ prompt.
3. **Draft:** draft vẫn cập nhật và giữ đầy đủ logical KV bank. Sau RoPE/cache update, mỗi lớp gather K/V context tại các index được chọn và nối K/V của block hiện tại để tính attention. Đây là giảm miền đọc attention; chưa loại bỏ chi phí chiếu/cập nhật context mới hoặc thu nhỏ toàn bộ KV bank lưu trữ.
4. **Verify:** target xử lý block trên toàn logical context. Native dùng `block_size=16`, gồm parent/current token và **15 candidate**; Phase A hiện không điều khiển độ dài draft hoặc tiền tố verify.
5. **Feedback:** sau verify, dùng Q của parent và các candidate thuộc accepted prefix cho lần chọn tiếp theo. Nếu có $\ell_t$ candidate được nhận, round tiến $1+\ell_t$ token trước khi chặn theo output cap/EOS. Query của token target dự đoán thêm chưa được forward sẽ chỉ xuất hiện trong vòng sau.
6. **Kết thúc:** bỏ bước chọn context kế tiếp khi đã hoàn tất. Bootstrap, round fallback và round cuối/tail không dùng để cập nhật cost model; toàn bộ chi phí của chúng vẫn nằm trong E2E.

Giữ full logical draft cache cho phép tăng budget trở lại. Khi thiếu Q/K hoặc selector lỗi, native fallback về full context và ghi lý do. Cần đo greedy parity với target AR trên runtime thực; giữ full target verifier tự nó chưa phải bằng chứng đã đạt parity GPU.

### 5.2. Tín hiệu M1 và scoring GQA

Với $\mathcal{Q}_t$ là tập query parent + accepted prefix, $H_q$ query heads và vị trí key $i$:

$$
 a_t[r,i] = \frac{1}{H_q}\sum_{h=1}^{H_q}
 \operatorname{softmax}_{j\le p_r}\!\left(Q_{h,r}K_{g(h),j}^{\top}/\sqrt{d}\right)_i,
 \qquad s_t[i]=\max_{r\in\mathcal{Q}_t}a_t[r,i].
$$

K đã qua RoPE được đọc từ target cache ở L18; $g(h)$ ánh xạ query head sang KV head theo GQA. Chỉ các key nằm trong causal prefix của từng query mới tham gia softmax. Prefill dùng một query cuối prompt; verify dùng prefix được chấp nhận.

Tối ưu hiện tại gom các query head dùng chung KV head vào một trục query rồi chạy batched GEMM, thay cho `repeat_interleave` toàn bộ K theo số query head. Q/K vẫn được đổi sang FP32 cho scoring; logits và softmax đầy đủ vẫn được tạo. Đây là giảm bản sao K trung gian, chưa phải kernel scoring hợp nhất hoặc tái sử dụng trực tiếp xác suất attention bên trong FA4/SDPA.

Mã nguồn: [scoring và selector](../../src/Benchmark/common/phase_a_selector.py).

### 5.3. Chọn chunk, giữ anchor và số token thực đọc

Với budget $B$, chunk size $c$, số sink $S$ và recent $R$:

$$
 k=\left\lfloor\frac{\max(0,B-S-R)}{c}\right\rfloor,
 \qquad u_t[j]=\sum_{i\in\text{chunk }j}s_t[i].
$$

Selector chọn top-$k$ chunk theo $u_t$, giữ hợp anchor đầu/cuối và tạo index tăng dần, không trùng nhau. Toàn bộ token khả dụng trong các chunk được chọn được ưu tiên; phần dung lượng bị trùng anchor hoặc thiếu do chunk cuối chưa đầy được bù bằng token có $s_t[i]$ cao nhất ngoài tập đã ưu tiên.

Số phần tử index được tính từ metadata context/config trước khi GPU thực thi. Với $N>B$, anchor không chồng lấn và cấu hình hợp lệ $S+R\le B$, dung lượng thực là:

$$B_{\mathrm{eff}}=S+R+kc.$$

Ví dụ $B=2048$, $S=16$, $R=32$, $c=128$ cho $k=15$ và **1968 context token**, không phải đúng 2048. Nếu $B\ge N$, dùng đủ $N$ token và bỏ bước reconstruction/ranking. Anchor chồng lấn được hợp nhất; nếu cấu hình anchor vượt budget thì code ưu tiên giữ anchor, vì vậy cấu hình thực nghiệm cần bảo đảm $S+R\le B$.

Cách tạo index hiện tại bỏ `nonzero(mask)` và boolean indexing có kích thước đầu ra phụ thuộc dữ liệu GPU. Nó dùng top-k chunk, mask ưu tiên, top-k token có số đầu ra xác định và sort index. **Top-k token chạy trên miền context mỗi lần chọn**, nên có thêm công việc GPU để đổi lấy việc bỏ đồng bộ compact-mask. Mức lợi E2E phải được đo; không xem thay đổi này là bảo đảm tăng tốc.

Việc bù token khác selector cũ, vốn chỉ lấy hợp chunk và anchor rồi có thể đọc ít hơn dung lượng danh nghĩa. Vì vậy các bảng coverage/continuity và số liệu runtime lịch sử chưa xác nhận trực tiếp tập index mới. Không gán mức continuity >98% hoặc coverage 87.26% trong khảo sát token-level cho selector chunk/refill hiện tại nếu chưa đo lại.

### 5.4. Ba chế độ điều khiển budget

| Mode | Cách chọn budget | Vai trò hiện tại |
|---|---|---|
| `fixed` | Giữ `DFLASH_PHASE_A_BUDGET` suốt request | Mặc định, đối chứng fixed-2048 và best-fixed |
| `adaptive` | Tìm lân cận theo bước chunk; đo ít nhất 3 round/budget, dwell và thử lại | Controller tìm kiếm online cũ để đối chứng |
| `profiled` | Prior fixed-rollout calibration + feedback riêng request; không tạo round draft thăm dò | Policy đề xuất để đánh giá trên native FA4/SDPA |

`profiled` tối ưu surrogate **thời gian trên một token commit**:

$$J(B\mid z)=\frac{\mathbb{E}[T_{\mathrm{round}}\mid B,z]}{\mathbb{E}[C_{\mathrm{commit}}\mid B,z]}.$$

Thời gian round được gán cho **budget đã thực thi**, từ boundary trước controller/selection của action đó đến khi acceptance của draft + verify tương ứng đã sẵn có. Nó gồm cả chi phí dựng context, gather, draft, verify và điều khiển liên quan. Không lấy trung bình các tỷ số riêng lẻ và không dùng riêng draft latency để quyết định.

State $z$ gồm bin độ dài **prompt ban đầu** (các ngưỡng 4K, 8K, 16K, 32K, 64K, 128K và nhóm lớn hơn) cùng phase output **0–63, 64–255, từ 256 token đã xử lý**. Trừ phần generated khỏi logical context trước khi xác định bin prompt, tránh chuyển bin chỉ vì output vừa vượt một ngưỡng.

Cơ chế `profiled` hiện tại:

- Chọn action đầu theo tổng E2E calibration của từng bin prompt; lưu best-fixed toàn cohort cho đối chứng held-out.
- Chỉ cập nhật cell của action thật sự chạy. Budget chưa chạy trong request giữ prior; không suy diễn timing/acceptance của action đó từ một round của budget khác.
- Kết hợp tổng thời gian và commit của prior (mặc định trọng số 4 round) với observation online giảm trọng số theo tuổi, decay 0.9. Observation quá 32 round hợp lệ hết ảnh hưởng.
- Mặc định cân nhắc đổi budget sau mỗi 8 observation hợp lệ. Chọn candidate có cost cộng biên bất định thấp nhất; chỉ đổi khi nó thấp hơn cost incumbent trừ biên ít nhất 3%. Biên này là heuristic dựa trên calibration theo document, không phải bảo đảm confidence hoặc optimum.
- State không có support giữ action hiện tại; ngừng đổi ở tail. Không giả định latency hoặc acceptance tăng đơn điệu theo budget.

Controller chạy CPU bằng scalar đã có và bảng nhỏ. Acceptance `.item()` cùng điều khiển cache/EOS trong vòng DFlash vẫn có thể đồng bộ; bỏ `nonzero` ở selector chưa làm cả vòng generation chạy hoàn toàn trên GPU. Detailed trace của `profiled` mặc định tắt; trajectory chỉ lưu action đầu và lần đổi budget.

Mã nguồn: [controller profiled](../../src/Benchmark/common/phase_a_policy.py), [controller adaptive cũ](../../src/Benchmark/common/phase_a_budget.py), [vòng DFlash](../../externals/dflash/dflash/model.py).

### 5.5. Cấu hình native và calibration

| Tham số / biến môi trường | Mặc định | Ý nghĩa |
|---|---:|---|
| `target_layer` / `DFLASH_PHASE_A_LAYER` | `18` | Tầng thu Q và đọc target K |
| `query_pooling` / `DFLASH_PHASE_A_POOLING` | `max` | Mean heads rồi max accepted queries |
| `chunk_size` / `DFLASH_PHASE_A_CHUNK_SIZE` | `128` | Đơn vị xếp hạng chunk |
| `sink_tokens` / `DFLASH_PHASE_A_SINK` | `16` | Anchor đầu logical context |
| `recent_tokens` / `DFLASH_PHASE_A_RECENT` | `32` | Anchor cuối logical context |
| `budget` / `DFLASH_PHASE_A_BUDGET` | `2048` | Fixed/initial budget; fallback của profiled |
| `budget_mode` / `DFLASH_PHASE_A_BUDGET_MODE` | `fixed` | `fixed`, `adaptive`, `profiled` |
| `DFLASH_PHASE_A_MIN_BUDGET`, `DFLASH_PHASE_A_MAX_BUDGET` | `512`, `8192` | Cận action budget |
| `DFLASH_PHASE_A_PROFILE` | rỗng | Bắt buộc khi bật profiled |
| `DFLASH_PHASE_A_DECISION_INTERVAL` | `8` | Số observation hợp lệ giữa các lần cân nhắc đổi |
| `DFLASH_PHASE_A_PRIOR_ROUNDS` | `4` | Trọng số prior |
| `DFLASH_PHASE_A_MIN_GAIN`, `DFLASH_PHASE_A_DECAY` | `0.03`, `0.9` | Biên cải thiện và decay |
| `DFLASH_PHASE_A_MAX_AGE_ROUNDS` | `32` | Tuổi observation online tối đa |
| `DFLASH_PHASE_A_TRACE_ROUNDS` | `0` | Bật trace fixed để calibration; profiled mặc định tắt |

Các field native nằm trong `PhaseAConfig`, không phải `AdaptiveConfig`/`selection.py` của thí nghiệm lịch sử. Selector refresh sau mỗi verify chưa kết thúc; chu kỳ quyết định budget độc lập với chu kỳ refresh index.

Calibration chạy fixed budgets trên cùng cohort với trace chi tiết, input/output, seed, gamma, stopping và backend giống nhau. [Công cụ offline](../../scripts/phase_a_budget_profile.py) `build` chỉ nhận JSONL đã finalize, runtime dispatch/quality đạt gate và greedy output khớp vanilla; phải có ít nhất hai budget, mặc định ít nhất ba document độc lập. Repetition không được tính như document mới.

Profile có runtime signature gồm backend/GPU, phiên bản thư viện, dtype/batch/gamma, selector/code identity và checkpoint identity. Checkpoint identity dùng path, hash JSON config/index và size/mtime weight; không phải hash toàn bộ nội dung weight. FA4 và SDPA có artifact riêng. Đổi selector hoặc runtime sẽ cần calibration lại; profile không khớp bị từ chối. Held-out bị từ chối nếu trùng sample ID hoặc hash input token với calibration.

Lệnh calibration, held-out và compare: [hướng dẫn native](../baselines/dflash_phase_a.md). Thiết kế policy và giới hạn: [spec ngày 20/10/2026](../superpowers/specs/2026-10-20-phase-a-native-profiled-budget-design.md).

### 5.6. Thước đo và trạng thái kiểm chứng

Thước đo chính là **speedup của toàn lượt generation ghép cặp**:

$$\mathrm{Speedup}_{\mathrm{run}}=\frac{\sum_i T^{\mathrm{reference}}_{\mathrm{E2E},i}}{\sum_i T^{\mathrm{policy}}_{\mathrm{E2E},i}}.$$

E2E tính prefill, capture/reconstruction, selection/gather, draft, verify, controller và bootstrap/tail. Chi phí xây profile được báo riêng và phải xét amortization theo số lượt dùng. Đối chứng gồm vanilla target, dense DFlash, fixed-2048, best-fixed chọn trên calibration và adaptive cũ; compare profiled chính dùng best-fixed trên held-out độc lập, tắt detailed trace ở cả hai phía.

Ngưỡng nhận policy đang được đặt trước thực nghiệm: speedup tổng ít nhất **1.03×** so best-fixed, cận dưới document-bootstrap 95% **>1**, greedy parity và quality gate đạt, thời gian CPU controller đo được **≤0.1% E2E**. Ngưỡng controller không giới hạn toàn bộ selector/gather overhead; phần GPU này phải được phản ánh trong E2E. Báo thêm p95 và variation giữa các lượt đo.

| Thành phần | Trạng thái hiện tại |
|---|---|
| Coverage M0/M1/M2/M3/M5/P0 và layer sweep | Kết quả khảo sát lịch sử, số liệu giữ ở mục 4 |
| Policy profiled và đường native integration | Đã triển khai; có kiểm tra CPU trước thay đổi selector mới nhất |
| Grouped GQA scoring và index không dùng `nonzero` | Đã sửa code; chưa chạy suite kiểm thử/benchmark GPU cho thay đổi mới nhất |
| Calibration và held-out B200 cho method mới | Chưa có kết quả xác nhận parity/speedup trên FA4 hoặc SDPA |
| vLLM cho cùng method L18/M1 + profiled | Chưa tích hợp; thực hiện sau native |

Giới hạn chính: prior fixed-rollout là xấp xỉ khi policy đổi budget làm đổi phân phối accepted queries; một budget có thể được giữ suốt request và best-fixed có thể tốt hơn. Coverage ở mục 4 chỉ nói về target-attention mass trên tập đã đo, chưa suy ra chất lượng hoặc tốc độ decode của method hiện tại.

---

## 6. Kết quả runtime L40S lịch sử và phạm vi sử dụng

Các bảng dưới đây lưu kết quả pipeline DFlash lịch sử trên GPU NVIDIA L40S (300 requests GovReport, cap 64 token, $\gamma=15$). Chúng chưa đo grouped GQA scoring, selector index/refill hoặc policy profiled hiện tại. Không dùng mức tăng acceptance/speedup ở đây làm kết quả của method mới trên FA4/SDPA B200. Đối chiếu phiên bản và các giới hạn nằm trong [báo cáo reconciliation](../reviews/2026-10-19_phase_a_old_new_reconciliation.md).

### 6.1. Acceptance candidate trong lượt đo lịch sử

Các biến thể giảm context có số candidate được nhận mỗi round cao hơn dense trong lượt đo này. Số liệu chưa cô lập nguyên nhân do giảm nhiễu và không phải ROUGE hoặc tổng token commit/round:

| Ngữ cảnh ($N$) | Cấu hình | Context Drafter đọc | $E[L]$ (cand/round) | Chênh lệch acceptance so với dense |
|---:|---|---|---:|---:|
| **8,192** | `dense` | Full context ($N=8192$) | **1.111** | Đối chứng |
| | `parent_L18` (M0) | Focused context ($B=2048$) | **1.324** | Tăng +19.2% |
| | **`max_L18_accepted` (M1)** | **Focused context ($B=2048$)** | **1.349** | **Tăng +21.4% so với Dense** |
| **16,384** | `dense` | Full context ($N=16384$) | **0.709** | Đối chứng; <1 candidate/round |
| | `parent_L18` (M0) | Focused context ($B=2048$) | **1.018** | Tăng +43.6% |
| | **`max_L18_accepted` (M1)** | **Focused context ($B=2048$)** | **1.016** | **Tăng +43.3% so với Dense** |

> [!IMPORTANT]
> **Phạm vi diễn giải**: Ở 16K, M1 ghi nhận 1.016 candidate được nhận/round so với dense 0.709 trong lượt đo lịch sử, chênh lệch tương đối +43.3%. Parent/current token tiến thêm mỗi round được tính riêng; không suy ra dense chỉ commit 0.709 token/round. M0 đạt 1.018 trong cùng bảng, nên bảng này cũng chưa chứng minh M1 vượt M0 về acceptance.

---

### 6.2. E2E trong lượt đo lịch sử

Bảng giữ nguyên throughput và latency ratio đã báo cáo so với dense. Nó chưa so sánh profiled với best-fixed trên held-out và chưa xác nhận mức đóng góp riêng của selector, gather hay acceptance:

| Ngữ cảnh | Phương pháp Selector | Throughput (tok/s) | Latency Ratio (Dense / Variant) | Tăng tốc E2E |
|---:|---|---:|---:|---:|
| **8,192** | `dense` (Full context) | 28.67 | 1.000× | Chuẩn cơ sở |
| | `parent_L18` (M0) | 29.93 | 1.045× | Nhanh hơn 4.5% |
| | **`max_L18_accepted` (M1)** | **30.08** | **1.051×** | **Nhanh hơn 5.1%** |
| | `ensemble_L18_L35` | 28.37 | 0.991× | Chậm hơn 0.9% |
| **16,384** | `dense` (Full context) | 13.72 | 1.000× | Chuẩn cơ sở |
| | `parent_L18` (M0) | 14.94 | 1.092× | Nhanh hơn 9.2% |
| | **`max_L18_accepted` (M1)** | **14.91** | **1.089×** | **Nhanh hơn 8.9%** |
| | `ensemble_L18_L35` | 14.15 | 1.034× | Nhanh hơn 3.4% |

![Figure 5: Context Scaling & Speedup](../../outputs/_PAPER_EXP/dflash_sota_selection_benchmark/matrix_experiment_A/figure_timing_context_scaling.png)

> 📊 **Figure 9**: *Throughput and Acceptance Scaling across Context Lengths (8K vs 16K).*  
> 🔗 Tải bản vector: [[Xem PDF Vector](../../outputs/_PAPER_EXP/dflash_sota_selection_benchmark/matrix_experiment_A/figure_timing_context_scaling.pdf)]  
> *Mô tả: Throughput và acceptance của các biến thể trong lượt đo L40S lịch sử khi đổi context 8K/16K.*

![Figure 6: Execution Time Breakdown](../../outputs/_PAPER_EXP/dflash_sota_selection_benchmark/matrix_experiment_A/figure_timing_breakdown.png)

> 📊 **Figure 9**: *Execution Time Breakdown (Signal Extraction vs. CUDA Events).*  
> 🔗 Tải bản vector: [[Xem PDF Vector](../../outputs/_PAPER_EXP/dflash_sota_selection_benchmark/matrix_experiment_A/figure_timing_breakdown.pdf)]  
> *Mô tả: Breakdown lịch sử. Thời gian CPU launch/trích xuất signal chưa đại diện toàn bộ thời gian GPU reconstruction, selection và gather của implementation mới.*

---

### 6.3. Tính Chính xác của Chuỗi Sinh (Output Parity)
Phân tích tính toán đúng đắn và đối chiếu chuỗi sinh được trình bày tại [**Figure 9**](file:///home/tuantb/fast_infer_text_sum/outputs/_PAPER_EXP/dflash_sota_selection_benchmark/figure_runtime_correctness.png) và [**Figure 9**](file:///home/tuantb/fast_infer_text_sum/outputs/_PAPER_EXP/dflash_sota_selection_benchmark/figure_runtime_matched_output_speedup.png):
* **Đối chiếu Dense Adapter**: Báo cáo ghi nhận **240/240 requests trong tập đối chiếu** khớp token với Dense Adapter. Đây không phải bằng chứng toàn bộ 300 request khớp target AR.
* **Đối chiếu Target Autoregressive (AR)**: Báo cáo ghi nhận 150/150 khớp ở 8K và 90/150 ở 16K. [`parity_diagnostic.json`](../../outputs/_PAPER_EXP/dflash_sota_selection_benchmark/evidence/runtime/parity_diagnostic.json) khảo sát giả thuyết nhạy cảm số học BF16 giữa query width 1 và 16; không dùng giả thuyết này để bỏ qua parity gate cho method mới. Tập 16K này chưa đạt exact greedy parity toàn cohort.

![Figure 7: Runtime Exact Parity & Token Match Correctness](../../outputs/_PAPER_EXP/dflash_sota_selection_benchmark/figure_runtime_correctness.png)

> 📊 **Figure 9**: *Runtime Exact Parity & Token Match Correctness across 300 Requests.*  
> 🔗 Tải bản vector: [[Xem PDF Vector](../../outputs/_PAPER_EXP/dflash_sota_selection_benchmark/figure_runtime_correctness.pdf)]  
> *Mô tả: Tỷ lệ khớp token tuyệt đối của M1 và các biến thể so với Dense adapter và Target AR trên toàn bộ 300 requests đo đạc.*

![Figure 8: End-to-End Speedup on Verified Matched-Output Subset](../../outputs/_PAPER_EXP/dflash_sota_selection_benchmark/figure_runtime_matched_output_speedup.png)

> 📊 **Figure 9**: *End-to-End Speedup on Verified Matched-Output Subset.*  
> 🔗 Tải bản vector: [[Xem PDF Vector](../../outputs/_PAPER_EXP/dflash_sota_selection_benchmark/figure_runtime_matched_output_speedup.pdf)]  
> *Mô tả: Speedup trên tập con khớp target AR của lượt đo lịch sử; không thay thế báo cáo parity và E2E trên toàn cohort đã định trước.*

### 6.4. Direct-target và verifier-batch audit trên pilot SDPA

Audit mới trên cùng 10 sample xác nhận direct target khớp Vanilla 10/10, còn
DFlash khớp 6/10. Bốn mismatch xảy ra khi prefix của query Verify vẫn trùng AR;
ở đúng query đó, target argmax theo block khác target greedy. Khoảng cách logit
đều rất nhỏ: direct margin 0–0.25 và gap giữa verifier winner với AR token
0–0.25. Kết quả phù hợp với độ nhạy số học giữa query width 1 và verify block,
nhưng chưa cô lập kernel/mask/cache. Vì lỗi đã xuất hiện ở DFlash dense, chưa
quy mismatch cho M1. Chi tiết sample, token IDs, protocol và artifact nằm trong
[audit greedy parity](PHASE_A_VERIFIER_PARITY_AUDIT.md).

### 6.5. M1 fixed-budget sweep trên L40S/SDPA

Sweep native đã hoàn tất với bốn budget cố định, cùng 10 tài liệu GovReport/QMSum,
2 repetitions và ba method Vanilla AR/DFlash dense/M1-DFlash. M1 output khớp
DFlash dense **20/20** ở mỗi budget. E2E speedup so với dense DFlash lần lượt
là **1.120×** (B=512), **1.131×** (B=1024), **1.118×** (B=2048) và **1.084×**
(B=4096); mọi document-bootstrap CI đều trên 1. Budget 1024 là point estimate
cao nhất, nhưng paired ratio với B=512 là **1.009× [0.993, 1.023]** và với
B=2048 là **1.013× [0.997, 1.028]**, nên chưa chọn được một budget tối ưu duy
nhất. B=4096 chậm hơn B=1024: `T(4096)/T(1024)=1.044× [1.020, 1.068]`.

DFlash dense và M1 đều chỉ khớp Vanilla AR **12/20**; E2E so với Vanilla vì
vậy không phải claim giữ nguyên output AR. Microbenchmark selector score+select
là 0.40–0.68 ms tùy context; gather K/V mô phỏng một layer là 0.06–0.11 ms.
Đây chưa phải attribution toàn draft stack. Chi tiết protocol, tau, throughput,
bootstrap, caveat và artifacts ở [budget sweep report](../experiments/2026-10-20_phase_a_budget_sweep_l40s_sdpa.md).

Phân rã 20 cặp request ở B=384 cho thấy E2E giảm trung bình 640 ms; trong đó
target Verify giảm 613 ms, draft giảm 73 ms, prefill gần như ngang, còn residual
không tách được tăng 45 ms. Số verify steps giảm 11,6/request và accepted draft
tokens tăng 11,7/request. Đây là evidence mô tả rằng speedup Phase A chủ yếu đi
qua giảm số target Verify round; residual chưa phải phép đo riêng selector và
kết quả không xếp hạng M1 với M0/M2/M3. Hệ quả cho vòng selector là phải ưu tiên
accepted-prefix utility cùng cost, không dùng attention coverage làm tiêu chí
thắng.

Reanalysis ghép coverage với acceptance trên cùng 10 document ở B=2048 cho
tương quan paired gần 0 (Pearson `r=+0,025`, document-bootstrap 95% CI
`[-0,150; +0,237]`; Spearman `ρ=−0,011`). M1 tăng coverage trung bình
`+0,457 pp` nhưng acceptance giảm `−0,0094 token/round`; M2 giảm coverage
`−6,212 pp` nhưng acceptance tăng `+0,0314 token/round`. Đây chỉ là phân tích
khám phá, còn parity mismatch và CI rộng; nó cho thấy coverage hiện chưa phải
proxy đủ để chọn method, không chứng minh attention không có utility. Chi tiết
và script tái lập trong [diagnostic results](../experiments/phase_a_diagnostics/RESULTS.md).

Follow-up sweep `B={256,384,512,640,768,896,1024}` hoàn tất 420/420 requests;
M1 khớp dense DFlash 140/140. Speedup theo từng budget nằm trong khoảng
1,079×–1,134×, mọi CI document-bootstrap trên 1. B=256 chậm hơn B=384
(`T(256)/T(384)=1,030× [1,012; 1,049]`), trong khi B=384–1024 chưa tách được
nhau; B=768 chỉ dẫn đầu theo point estimate. Vì vậy đề xuất B=384/effective
304 làm mức thấp nhất trong plateau cho selector screening, với B=512 làm
sensitivity check; held-out vẫn cần thiết. Offline fast-path replay trên 2
tài liệu cho thấy no-refill coverage 38,16%/31,84% và edge-swap 54,59%/41,20%
tại 8K/16K, thấp hơn refill 84,35%/81,06%; dừng hai candidate này trước E2E.

---

## 7. Danh mục Kiểm soát Kỹ thuật (Action Items) trước khi nộp Paper

Dựa trên audit ngày 19/10/2026 và method cập nhật ngày 20/10/2026, các đầu việc trước khi dùng kết quả cho bản thảo:

1. **Đánh giá coverage baseline P0 (Đã hoàn thành)**:
   - Đã chạy trên 960 snapshot, 920 cặp next-round, 10 tài liệu; gồm ngân sách $B=128$ (64+64) đến $B=4096$.
   - M1 vượt P0 **13.07 điểm phần trăm** Core Mean tại $B=2048$; paired document-bootstrap 95% CI **[11.92, 14.29]**.
   - Đã cập nhật heatmap, đường coverage theo B, bảng đa ngân sách và CSV document-level để truy vết: [document_metrics.csv](../../outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/document_metrics.csv), [paired_core_bootstrap.json](../../outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/paired_core_bootstrap.json).

2. **Đóng các vấn đề của pipeline thí nghiệm lịch sử**:
   - *Hiện trạng*: Trong [`scripts/run_phase_a_paper_evaluation.py`](file:///home/tuantb/fast_infer_text_sum/scripts/run_phase_a_paper_evaluation.py), hàng `mean_L18_accepted` chưa truyền biến `query_pooling="mean"`, dẫn đến runtime đang chạy mặc định `max`.
   - *Hành động*: Bổ sung tham số tường minh và chạy lại hàng Mean thật sự trên GPU.
3. **Chuẩn hóa warmup và phép đo native**:
   - Audit lịch sử ghi nhận warmup cap 8 token chưa đi qua shape sparse cần đo. Không suy ra nhánh tail của pipeline cũ giống controller profiled hiện tại.
   - Chạy warmup đủ dài để đi qua draft/verify/selection với budget và gamma tương ứng; khóa cùng seed, output cap/EOS, dispatch và thứ tự đo cho đối chứng.
4. **Thực nghiệm Full Summary tới Natural EOS**:
   - Mở rộng horizon sinh ra toàn bộ văn bản tóm tắt (không chỉ dừng ở 64 tokens) để đo ROUGE score và tính toàn vẹn ngữ nghĩa của bản tóm tắt.

5. **Kiểm chứng tối ưu selector và policy native trên FA4/SDPA**:
   - So grouped GQA scoring với reference mở rộng K; kiểm tra index duy nhất, anchor/top chunk, số token thực đọc và refill ở chunk cuối/chunk trùng anchor. Tối ưu mới nhất chưa chạy suite kiểm thử.
   - Đã chạy M1 fixed-budget sweeps `B={256,384,512,640,768,896,1024}` và
     `B={512,1024,2048,4096}` trên L40S/SDPA. B=384/effective 304 là mức thấp
     nhất trong plateau E2E 384–1024, dùng làm operating point tạm; B=512 là
     sensitivity check, không gọi đây là optimum đã xác nhận. Xem
     [budget sweep report](../experiments/2026-10-20_phase_a_budget_sweep_l40s_sdpa.md).
   - **Fixed-state selector replay**: GPU discovery hoàn tất với 73 state/10
     documents, nominal `B={384,512}` (effective 304/432), đủ M0/M1/M1C/M2/M3/P0/
     RecentOnly/Random arms và không thiếu state-budget group. M1 gần như ngang M0
     ở A_verify; M2/M3 có estimate nhỉnh ở vài cell nhưng không ổn định trên
     exact-source sensitivity, trong khi score time cao hơn. Chưa có winner và
     đây chưa phải E2E. Artifact, paired estimates, protocol deviation về 17/20
     source rollouts exact và test status nằm trong
     [diagnostic results](../experiments/phase_a_diagnostics/RESULTS.md).
   - **Diagnostic selector × budget screen**: E2E pilot 3 tài liệu hoàn tất,
     36/36 request khớp live AR. M1/M0 speedup ratio là 1,002 `[0,990; 1,021]`
     tại B=304 và 1,036 `[0,999; 1,095]` tại B=432; chưa có evidence xếp hạng.
     Full screen 480 request (10 tài liệu, cap 8K/16K, B=304/432,
     Dense/M0/M1/M2/M3/P0, 2 repetitions, 256 output token) đang chạy trên
     Modal `phuclk30`, app [`ap-VJkOMqMa6bBWFrRq3BCBZC`](https://modal.com/apps/phuclk30/main/ap-VJkOMqMa6bBWFrRq3BCBZC).
     Một số request mismatch AR ở cả Dense lẫn selector; khi artifact về cần
     so output selector trực tiếp với Dense và chỉ dùng kết quả này làm shortlist
     diagnostic, chưa phải native production claim.
   - **Native selector và refresh-cadence sweeps**: runner đã hỗ trợ
     M0/M1/M2/M3/P0 theo cùng effective token budget và M1 K={1,2,4,8}; cadence
     implementation có unit test nhưng chưa có GPU run. K>1 tái dùng cached M1
     score giữa các lần dựng QK; đây là hypothesis giảm overhead, chưa có kết quả
     chứng minh E2E tốt hơn.
   - **Next gate**: hoàn tất và audit diagnostic screen, gồm exact budget,
     pairwise output parity-to-Dense, acceptance và E2E paired theo document.
     Sau đó chạy native M1 refresh-cadence pilot K={1,2,4,8} tại effective
     budgets 304/432; giữ candidate chỉ khi giảm E2E mà acceptance/quality không
     suy giảm đáng kể. Nếu M0/M1 còn hòa, novelty-gated aggregation vẫn là giả
     thuyết sau utility evidence, không phải mặc định đưa vào method.
   - B200/FA4 replication, full summary tới natural EOS và policy profiled vẫn
     chưa hoàn tất. Mismatch AR của dense DFlash cần được phân tích riêng, không
     quy cho selector.

6. **Port cùng method sang vLLM sau native**:
   - Adapter hiện có trong [`vllm_pilot.py`](../../src/Benchmark/common/vllm_pilot.py) reorder block table và clamp sequence length. Nó chấm cosine similarity giữa hidden-state chunk representation và query hidden states, có sink/recent fallback; chưa phải tín hiệu target L18 causal-QK/M1 của native.
   - Adapter vẫn có `.item()`, `.tolist()` và vòng lặp Python; khi Phase A bật, code ép `CUDAGraphMode.NONE` cho speculator. Vì vậy chưa có cơ sở ghi tương thích CUDA Graph, GPU hoàn toàn hoặc parity 100% cho cùng method.
   - Cần adapter cho signal/controller và cache layout của vLLM, kiểm chứng dispatch, request lifecycle, parity và E2E riêng. Policy profiled hiện chưa được nối vào đường này.

---

## 8. Tài liệu tham chiếu chi tiết

1. [**`outputs/_PAPER_EXP/dflash_layer_sweep_benchmark_20261019/LAYER_SWEEP_SYNTHESIS.md`**](file:///home/tuantb/fast_infer_text_sum/outputs/_PAPER_EXP/dflash_layer_sweep_benchmark_20261019/LAYER_SWEEP_SYNTHESIS.md): Báo cáo tổng hợp chuyên sâu thực nghiệm Target Layer Sweep qua 8 tầng (L0 đến L35) trên 960 snapshots GPU thật.
2. [**`outputs/_PAPER_EXP/dflash_layer_sweep_benchmark_20261019/layer_sweep_cross_candidate_matrix_2048.csv`**](file:///home/tuantb/fast_infer_text_sum/outputs/_PAPER_EXP/dflash_layer_sweep_benchmark_20261019/layer_sweep_cross_candidate_matrix_2048.csv): Ma trận kiểm định 8 tầng trên 7 Candidates tại $B=2048$.
3. [**`outputs/_PAPER_EXP/dflash_layer_sweep_benchmark_20261019/layer_sweep_all_budgets_matrix.csv`**](file:///home/tuantb/fast_infer_text_sum/outputs/_PAPER_EXP/dflash_layer_sweep_benchmark_20261019/layer_sweep_all_budgets_matrix.csv): Dữ liệu Core Mean 8 tầng qua 5 mức ngân sách cache $B \in [256, 512, 1024, 2048, 4096]$.
4. [**`outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/matrix_experiment_A/EXPERIMENT_A_SYNTHESIS.md`**](file:///home/tuantb/fast_infer_text_sum/outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/matrix_experiment_A/EXPERIMENT_A_SYNTHESIS.md): Báo cáo tổng hợp 5 attention selectors và baseline vị trí P0.
5. [**`outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/matrix_experiment_A/experiment_A_cross_candidate_matrix.csv`**](file:///home/tuantb/fast_infer_text_sum/outputs/_PAPER_EXP/dflash_sota_matrix_faithful_20261019/matrix_experiment_A/experiment_A_cross_candidate_matrix.csv): Bảng dữ liệu gốc phân rã theo 6 candidates tại budget $B=2048$.
6. [**`docs/reviews/2026-10-19_phase_a_paper_readiness_review.md`**](file:///home/tuantb/fast_infer_text_sum/docs/reviews/2026-10-19_phase_a_paper_readiness_review.md): Báo cáo phản biện khắt khe theo tiêu chuẩn hội nghị top-tier.
7. [**`docs/reviews/2026-10-19_phase_a_old_new_reconciliation.md`**](file:///home/tuantb/fast_infer_text_sum/docs/reviews/2026-10-19_phase_a_old_new_reconciliation.md): Phân tích đối chiếu giữa số liệu pilot cũ (1.202×) và rerun mới (1.089×).
8. [**`docs/_INSIGHT/PHASE_B_MASTER.md`**](file:///home/tuantb/fast_infer_text_sum/docs/_INSIGHT/PHASE_B_MASTER.md): Báo cáo tổng quan toàn diện và khung bài báo cho Phase B (Điều khiển tiền tố xác thực thích ứng ngữ cảnh dài).
9. [Hướng dẫn Phase A native FA4/SDPA](../baselines/dflash_phase_a.md): Cấu hình, calibration, held-out và compare offline.
10. [Thiết kế policy budget profiled](../superpowers/specs/2026-10-20-phase-a-native-profiled-budget-design.md): Mục tiêu, attribution thời gian, profile và tiêu chí nhận.
11. [Selector hiện tại](../../src/Benchmark/common/phase_a_selector.py), [controller](../../src/Benchmark/common/phase_a_policy.py), [profile/compare](../../src/Benchmark/common/phase_a_profile.py), [native runner](../../src/Benchmark/native_fa4_benchmark.py): Mã nguồn để đối chiếu method.
12. [**Kết quả hai thực nghiệm chẩn đoán acceptance và non-anchor coverage**](../experiments/phase_a_diagnostics/RESULTS.md): số liệu, CI, parity, artifact và giới hạn diễn giải.
13. [Protocol hai thực nghiệm chẩn đoán](PHASE_A_DIAGNOSTIC_EXPERIMENTS.md): định nghĩa selector, anchor, metric và kế hoạch bootstrap đã đăng ký.
14. [Audit direct-target/verifier parity mới](PHASE_A_VERIFIER_PARITY_AUDIT.md): direct target khớp 10/10; bốn mismatch ở verifier batch tại logit margin nhỏ.
15. [M1 fixed-budget E2E sweeps L40S/SDPA](../experiments/2026-10-20_phase_a_budget_sweep_l40s_sdpa.md): B=384–1024 tạo plateau; B=384 là mức thấp nhất được đưa sang selector bake-off.
