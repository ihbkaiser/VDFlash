# Báo cáo chẩn đoán DFlash Visual-10% Self-Distill

**Trạng thái INCOMPLETE.** Bản tổng hợp ngày 05/12/2026. Ô kết quả trống dành cho phép đo còn thiếu. Bảng lịch sử giữ nguyên phiên nguồn và cỡ mẫu. CI trong các bảng chuẩn là 95%.

## 1. Checkpoint và scorecard

**Phiên bản** visual10-1593-b200-batch4-accumfix-latest · 148 bước post-training. **Cấu hình** DFlash depth 3 · layers [1, 9, 17, 25, 33] · block 16 · loss dual. **Target** Qwen2.5-VL-3B-Instruct. [Báo cáo gốc](../../DFlash_Visual10_SelfDistillation_20261103/bao_cao_danh_gia_visual10_selfdistillation.md) · [Danh mục checkpoint](../../../HF_checkpoint.md)

| Nhóm | Mục tiêu | Ca tái dùng | Ca cần bù |
| --- | --- | --- | --- |
| 1A · VDC50 | 1200 | 200 | 1000 |
| 1B · Zero timing | 200 | 0 | 200 |
| 1A-FA | 300 | 100 | 200 |
| 1B · attention | 1200 | 0 | 1200 |
| 2 · replay (cặp) | 200 | 0 | 200 |
| 3 · held-out | 2100 | 700 | 1400 |

| Tiêu chí | Kết quả | Bằng chứng |
| --- | --- | --- |
| C1 · Chịu Cut |  |  |
| C2 · Sử dụng visual |  |  |
| C3 · Context dài và vị trí | OBSERVED | Tỷ số τ dài/400 và hazard theo slot ở mục 8. |
| C4 · Tăng tốc thực tế | OBSERVED | Cận dưới ESR vượt 1× ở 2/2 ô đã đo (13K Ret10, 25K Ret10). |
| C5 · Chất lượng và output contract | OBSERVED | Điểm tác vụ và parity theo phiên ở mục 7. Biên chất lượng chưa xác lập. |

## 2. Thiết lập và chất lượng dữ liệu

Ma trận mục tiêu dùng VDC50 với 50 video ở mỗi mốc 400/3K/13K/25K và selector temporal_spatial. Ở các lượt DFlash tháng 12, held-out giữ SDPA, max token mặc định 128 cho VDC/VideoChair/VidHalluc và 64 cho MVBench. ESR dùng tổng thời gian sinh AR/spec, DSR dùng decode timer AR/spec. Tau chỉ tính trên vòng verify hợp lệ. Bảng tính lại dùng bootstrap theo video, 2.000 lần lấy mẫu, seed 20261204.

| GPU | Backend | Torch | CUDA | Max token | Lượt nguồn |
| --- | --- | --- | --- | --- | --- |
| NVIDIA RTX A4000 | sdpa | 2.5.1+cu121 | 12.1 | 64 | mvbench |
| NVIDIA GeForce RTX 3090 | vdflash_fa | 2.5.1+cu121 | 12.1 | 128 | vdc50_13000_fa, vdc50_25000_fa |
| NVIDIA GeForce RTX 3090 | sdpa | 2.5.1+cu121 | 12.1 | 128 | vdc50_13000_sdpa, vdc50_25000_sdpa |
| NVIDIA RTX A4000 | sdpa | 2.5.1+cu121 | 12.1 | 128 | vdc50_3000_sdpa, vdc50_400_sdpa, videochair, vidhalluc |

| Frames trong config | Min pixels | Max pixels |
| --- | --- | --- |
| 12 | 200704 | 200704 |

Pixel và frame ở bảng này là giá trị mặc định trong run config. Budget VDC dùng calibration theo từng mẫu. Mỗi arm tương thích có sẵn Target AR ghép trong phiên nguồn.

[Provenance, hash cấu hình và manifest](provenance.json) · [Đối chiếu điều kiện tái dùng](../../RA_SOAT_TAI_SU_DUNG_CHAN_DOAN_5_CHECKPOINT_20261205.md)

## 3. Nhóm 1A · Visual retention

**Câu hỏi.** Giảm context của drafter ảnh hưởng thế nào đến acceptance, tốc độ và KV khi target vẫn nhận full video?

| Budget | Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | Visual giữ, TB | Draft KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Full |  |  |  |  |  |  |  |  |
| 400 | Ret75 |  |  |  |  |  |  |  |  |
| 400 | Ret50 |  |  |  |  |  |  |  |  |
| 400 | Ret25 |  |  |  |  |  |  |  |  |
| 400 | Ret10 | 50 | 1.540 [1.453, 1.632] | 2.540 [2.453, 2.632] | 1.677 [1.627, 1.735] | 1.800 [1.732, 1.875] | 22.0% | 40.2 | 0.63 |
| 400 | Cut |  |  |  |  |  |  |  |  |
| 3000 | Full |  |  |  |  |  |  |  |  |
| 3000 | Ret75 |  |  |  |  |  |  |  |  |
| 3000 | Ret50 |  |  |  |  |  |  |  |  |
| 3000 | Ret25 |  |  |  |  |  |  |  |  |
| 3000 | Ret10 | 50 | 1.428 [1.356, 1.504] | 2.428 [2.356, 2.504] | 1.131 [1.113, 1.150] | 1.252 [1.215, 1.291] | 28.0% | 308.6 | 1.44 |
| 3000 | Cut |  |  |  |  |  |  |  |  |
| 13000 | Full |  |  |  |  |  |  |  |  |
| 13000 | Ret75 |  |  |  |  |  |  |  |  |
| 13000 | Ret50 |  |  |  |  |  |  |  |  |
| 13000 | Ret25 |  |  |  |  |  |  |  |  |
| 13000 | Ret10 | 50 | 1.315 [1.257, 1.371] | 2.315 [2.257, 2.371] | 0.774 [0.764, 0.783] | 0.543 [0.528, 0.556] | 14.0% | 1336.4 | 4.45 |
| 13000 | Cut |  |  |  |  |  |  |  |  |
| 25000 | Full |  |  |  |  |  |  |  |  |
| 25000 | Ret75 |  |  |  |  |  |  |  |  |
| 25000 | Ret50 |  |  |  |  |  |  |  |  |
| 25000 | Ret25 |  |  |  |  |  |  |  |  |
| 25000 | Ret10 | 50 | 1.344 [1.281, 1.409] | 2.344 [2.281, 2.409] | 0.735 [0.727, 0.743] | 0.385 [0.374, 0.396] | 20.0% | 2468.5 | 7.77 |
| 25000 | Cut |  |  |  |  |  |  |  |  |

### Paired contrasts trong cùng phiên

| Budget | Contrast | N | Δ τ proposal | Δ τ effective | Δ ESR × | Δ DSR × |
| --- | --- | --- | --- | --- | --- | --- |
| 400 | Cut − Full |  |  |  |  |  |
| 400 | Ret10 − Full |  |  |  |  |  |
| 400 | Ret10 − Cut |  |  |  |  |  |
| 3000 | Cut − Full |  |  |  |  |  |
| 3000 | Ret10 − Full |  |  |  |  |  |
| 3000 | Ret10 − Cut |  |  |  |  |  |
| 13000 | Cut − Full |  |  |  |  |  |
| 13000 | Ret10 − Full |  |  |  |  |  |
| 13000 | Ret10 − Cut |  |  |  |  |  |
| 25000 | Cut − Full |  |  |  |  |  |
| 25000 | Ret10 − Full |  |  |  |  |  |
| 25000 | Ret10 − Cut |  |  |  |  |  |

### Sweep lưu trữ tháng 11

DSR của các lượt dưới đây để trống vì thiếu decode timer của AR.

| Budget | Arm | N | τ proposal | τ effective | ESR × | DSR × |
| --- | --- | --- | --- | --- | --- | --- |
| 400 | Full | 50 | 1.543 [1.457, 1.631] | 2.533 [2.448, 2.621] | 1.729 [1.679, 1.785] |  |
| 400 | Ret10 | 50 | 1.535 [1.446, 1.628] | 2.526 [2.437, 2.618] | 1.729 [1.678, 1.787] |  |
| 3000 | Full | 50 | 1.384 [1.319, 1.451] | 2.375 [2.310, 2.441] | 1.155 [1.137, 1.172] |  |
| 3000 | Ret10 | 50 | 1.413 [1.343, 1.484] | 2.402 [2.334, 2.472] | 1.167 [1.148, 1.187] |  |
| 13000 | Ret10 | 50 | 1.298 [1.240, 1.356] | 2.290 [2.231, 2.347] | 0.782 [0.772, 0.791] |  |
| 25000 | Ret10 | 50 | 1.334 [1.275, 1.393] | 2.325 [2.267, 2.383] | 0.741 [0.732, 0.749] |  |

![F1 · Visual cut and position](figures/F1_visual_cut.png)

[PDF](figures/F1_visual_cut.pdf)

![F2 · Retention sweep](figures/F2_retention.png)

[PDF](figures/F2_retention.pdf)

## 4. Nhóm 1A-FA · Tốc độ triển khai

**Câu hỏi.** Tại 13K và 25K, arm nào tăng tốc trên backend triển khai? Các lượt DFlash hiện có trong bảng dùng FA trên RTX 3090. Latency theo thành phần được báo bằng giây.

| Budget | Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | AR s | Spec s | Prefill s | Select s | Draft s | Verify s | KV MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 13000 | Full |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 13000 | Ret10 | 50 | 1.312 [1.242, 1.382] | 2.312 [2.242, 2.382] | 1.053 [1.044, 1.062] | 1.204 [1.167, 1.239] | 20.0% | 5.884 | 5.593 | 3.941 | 0.003 | 0.146 | 1.487 | 4.45 |
| 13000 | Cut |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 25000 | Full |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 25000 | Ret10 | 50 | 1.364 [1.314, 1.413] | 2.364 [2.314, 2.413] | 1.026 [1.021, 1.030] | 1.164 [1.139, 1.189] | 22.0% | 10.238 | 9.985 | 8.065 | 0.003 | 0.143 | 1.760 | 7.77 |
| 25000 | Cut |  |  |  |  |  |  |  |  |  |  |  |  |  |

Cận dưới ESR vượt 1× ở 2/2 ô đã đo (13K Ret10, 25K Ret10). Đường 1× đánh dấu mức hòa vốn.

| Lượt FA | Peak allocated GiB của lượt |
| --- | --- |
| vdc50_13000_fa | 12.32 |
| vdc50_25000_fa | 14.94 |

Peak allocated lấy từ summary cấp lượt. Với campaign có nhiều checkpoint, giá trị áp dụng cho cả lượt.

![F4 · ESR, DSR, latency components and KV](figures/F4_timing.png)

[PDF](figures/F4_timing.pdf)

## 5. Nhóm 1B · VisualCut và attention

**Câu hỏi.** Giá trị feature visual và số vị trí visual ảnh hưởng riêng thế nào? Zero giữ vị trí và triệt giá trị. Cut bỏ các vị trí visual ở drafter. Các số Sparrow dưới đây lấy từ capture eager. ESR/DSR để dành cho timing sạch đủ điều kiện ghép.

| Budget | Arm | N capture | τ proposal | τ effective | ESR × | DSR × | Visual mass | Visual density | Generated mass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Full |  |  |  |  |  |  |  |  |
| 400 | Zero |  |  |  |  |  |  |  |  |
| 400 | Cut |  |  |  |  |  |  |  |  |
| 400 | Ret75 |  |  |  |  |  |  |  |  |
| 400 | Ret50 |  |  |  |  |  |  |  |  |
| 400 | Ret25 |  |  |  |  |  |  |  |  |
| 3000 | Full |  |  |  |  |  |  |  |  |
| 3000 | Zero |  |  |  |  |  |  |  |  |
| 3000 | Cut |  |  |  |  |  |  |  |  |
| 3000 | Ret75 |  |  |  |  |  |  |  |  |
| 3000 | Ret50 |  |  |  |  |  |  |  |  |
| 3000 | Ret25 |  |  |  |  |  |  |  |  |
| 13000 | Full |  |  |  |  |  |  |  |  |
| 13000 | Zero |  |  |  |  |  |  |  |  |
| 13000 | Cut |  |  |  |  |  |  |  |  |
| 13000 | Ret75 |  |  |  |  |  |  |  |  |
| 13000 | Ret50 |  |  |  |  |  |  |  |  |
| 13000 | Ret25 |  |  |  |  |  |  |  |  |
| 25000 | Full |  |  |  |  |  |  |  |  |
| 25000 | Zero |  |  |  |  |  |  |  |  |
| 25000 | Cut |  |  |  |  |  |  |  |  |
| 25000 | Ret75 |  |  |  |  |  |  |  |  |
| 25000 | Ret50 |  |  |  |  |  |  |  |  |
| 25000 | Ret25 |  |  |  |  |  |  |  |  |

| Budget | Zero − Full · Δτ effective | Cut − Full · Δτ effective | Zero − Cut · Δτ effective |
| --- | --- | --- | --- |
| 400 |  |  |  |
| 3000 |  |  |  |
| 13000 |  |  |  |
| 25000 |  |  |  |

## 6. Nhóm 2 · Fixed-trajectory replay

**Câu hỏi.** Full và Cut thay đổi proposal thế nào trên cùng greedy trajectory và lịch anchor? Bảng timing cung cấp bối cảnh sinh tự do tại cùng budget. Replay và timing giữ hai quỹ đạo nguồn.

| Budget | Arm | N tự do | τ proposal | τ effective | ESR × | DSR × | Parity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Full |  |  |  |  |  |  |
| 400 | Cut |  |  |  |  |  |  |
| 3000 | Full |  |  |  |  |  |  |
| 3000 | Cut |  |  |  |  |  |  |
| 13000 | Full |  |  |  |  |  |  |
| 13000 | Cut |  |  |  |  |  |  |
| 25000 | Full |  |  |  |  |  |  |
| 25000 | Cut |  |  |  |  |  |  |

| Budget | N cặp gốc | JSD bit | Top-1 changed | Hit@1 Full | Hit@1 Cut | Δ Hit@1 | Δ Hit@1 slot 1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 400 |  |  |  |  |  |  |  |
| 3000 |  |  |  |  |  |  |  |
| 13000 |  |  |  |  |  |  |  |
| 25000 |  |  |  |  |  |  |  |

Replay tháng 11 có 100 cặp tại 3K và 25K. Student dùng Ret10, đối chiếu với teacher Balanced F0/S0/C0. Ma trận Full/Cut của student để trống. [Audit replay](tables/selfdistill_legacy_replay_audit.csv)

#### Prefix survival và hazard lịch sử

| Budget | Nhánh | Mean Prefix $L$ [95% CI] | $\Delta L$ (`S-Distill − arm`) [95% CI] | Survival $k=1 / 2 / 3$ | Hazard Slot $1 / 2 / 3$ | Target-Hit@1 (Slot 1 / 2 / 3) |
|---:|---|---:|---:|---|---|---|
| **3K** | `F0` (100%) | 1.429 [1.361, 1.491] | **+0.056 [+0.033, +0.080]** | `67.3% / 39.0% / 19.5%` | `32.8% / 42.2% / 50.3%` | `67.3% / 49.2% / 36.4%` |
| | `S0` (10%) | 1.407 [1.342, 1.469] | **+0.078 [+0.056, +0.100]** | `66.6% / 38.0% / 19.2%` | `33.4% / 43.1% / 49.9%` | `66.6% / 48.6% / 36.5%` |
| | `C0` (0%) | 1.371 [1.307, 1.437] | **+0.113 [+0.085, +0.140]** | `65.9% / 36.9% / 18.1%` | `34.1% / 44.1% / 51.4%` | `65.9% / 47.1% / 35.1%` |
| | **`S-Distill`** | **1.485 [1.414, 1.554]** | — | **`69.3% / 40.1% / 21.1%`** | **`30.8% / 42.3% / 47.8%`** | **`69.3% / 50.6% / 38.0%`** |
| **25K** | `F0` (100%) | 1.246 [1.199, 1.292] | **+0.118 [+0.099, +0.137]** | `65.2% / 33.4% / 15.0%` | `34.8% / 49.0% / 55.2%` | `65.2% / 43.7% / 31.9%` |
| | `S0` (10%) | 1.346 [1.294, 1.398] | +0.017 [−0.002, +0.037] | `66.7% / 36.0% / 17.9%` | `33.3% / 46.2% / 50.6%` | `66.7% / 45.9% / 33.4%` |
| | `C0` (0%) | 1.280 [1.229, 1.333] | **+0.084 [+0.061, +0.108]** | `64.9% / 34.3% / 16.6%` | `35.1% / 47.3% / 51.7%` | `64.9% / 44.2% / 32.1%` |
| | **`S-Distill`** | **1.364 [1.316, 1.412]** | — | **`67.8% / 37.0% / 18.0%`** | **`32.2% / 45.6% / 51.8%`** | **`67.8% / 47.2% / 34.6%`** |

[Nguồn lịch sử](../../DFlash_Visual10_SelfDistillation_20261103/bao_cao_danh_gia_visual10_selfdistillation.md)

#### JSD và Hit@1 lịch sử

| Budget | Nhánh | Full-Vocab JSD vs `F0` (bits) | Target-Hit@1 toàn bộ | `Both Hit` (`F0=1, arm=1`) | `F0 Only` (`F0=1, arm=0`) | `Arm Only` (`F0=0, arm=1`) | `Both Miss` (`F0=0, arm=0`) |
|---:|---|---:|---:|---:|---:|---:|---:|
| **3K** *(66,161 pos)* | `S0` | **0.0327 [0.0303, 0.0352]** | 0.2021 [0.1951, 0.2090] | 11,603 (17.54%) | **1,597 (2.41%)** | 1,623 (2.45%) | 51,338 |
| | `C0` | 0.0775 [0.0720, 0.0836] | 0.1987 [0.1918, 0.2052] | — | — | — | — |
| | **`S-Distill`** | 0.0384 [0.0363, 0.0408] | **0.2114 [0.2049, 0.2177]** | 11,567 (17.48%) | 1,633 (2.47%) | **2,291 (3.46%, +668)** | 50,670 |
| **25K** *(72,410 pos)* | `S0` | 0.0755 [0.0718, 0.0796] | 0.1923 [0.1867, 0.1981] | 10,880 (15.03%) | 2,223 (3.07%) | 3,013 (4.16%) | 56,294 |
| | `C0` | 0.1532 [0.1454, 0.1613] | 0.1867 [0.1805, 0.1928] | — | — | — | — |
| | **`S-Distill`** | **0.0639 [0.0609, 0.0673]** | **0.1986 [0.1930, 0.2042]** | **11,087 (15.31%, +207)** | **2,016 (2.78%, −207)** | **3,238 (4.47%, +225)** | 56,069 |

[Nguồn lịch sử](../../DFlash_Visual10_SelfDistillation_20261103/bao_cao_danh_gia_visual10_selfdistillation.md)

![F5 · Fixed-trajectory replay · phiên lịch sử](figures/F5_lich_su.png)

[PDF](figures/F5_lich_su.pdf)

## 7. Nhóm 3 · Chất lượng và held-out

**Câu hỏi.** Full, Ret10 và Cut thay đổi điểm tác vụ, parity và tốc độ so với AR thế nào? Các ca quá ngắn có thể có timing và điểm chất lượng. N có τ đếm các ca có vòng verify hợp lệ.

### VideoChair

| Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR | Tokens spec | Lệch đầu tiên, TB | N có τ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full |  |  |  |  |  |  |  |  |  |  |
| Ret10 | 100 | 1.544 [1.485, 1.609] | 2.544 [2.485, 2.609] | 1.343 [1.314, 1.372] | 1.532 [1.480, 1.585] | 22.0% | 116.3 | 117.4 | 41.1 | 100 |
| Cut |  |  |  |  |  |  |  |  |  |  |

| Arm | Metric | N | Target AR | Spec | Spec − AR |
| --- | --- | --- | --- | --- | --- |
| Full | rouge_l_max |  |  |  |  |
| Full | gt_object_recall |  |  |  |  |
| Full | novel_content_word_ratio |  |  |  |  |
| Ret10 | rouge_l_max | 100 | 0.145 [0.135, 0.154] | 0.142 [0.134, 0.151] | -0.002 [-0.007, 0.001] |
| Ret10 | gt_object_recall | 100 | 0.160 [0.148, 0.173] | 0.162 [0.150, 0.175] | 0.001 [-0.003, 0.007] |
| Ret10 | novel_content_word_ratio | 100 | 0.830 [0.810, 0.848] | 0.834 [0.816, 0.851] | 0.004 [-0.003, 0.012] |
| Cut | rouge_l_max |  |  |  |  |
| Cut | gt_object_recall |  |  |  |  |
| Cut | novel_content_word_ratio |  |  |  |  |

### VidHalluc

| Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR | Tokens spec | Lệch đầu tiên, TB | N có τ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full |  |  |  |  |  |  |  |  |  |  |
| Ret10 | 100 | 1.047 [0.954, 1.144] | 2.047 [1.954, 2.144] | 1.034 [1.017, 1.051] | 1.334 [1.250, 1.421] | 92.0% | 13.9 | 14.3 | 12.6 | 97 |
| Cut |  |  |  |  |  |  |  |  |  |  |

| Arm | Metric | N | Target AR | Spec | Spec − AR |
| --- | --- | --- | --- | --- | --- |
| Full | accuracy |  |  |  |  |
| Ret10 | accuracy | 100 | 0.810 [0.730, 0.890] | 0.810 [0.730, 0.890] | 0.000 [0.000, 0.000] |
| Cut | accuracy |  |  |  |  |

### MVBench

| Arm | N | τ proposal | τ effective | ESR × | DSR × | Parity | Tokens AR | Tokens spec | Lệch đầu tiên, TB | N có τ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full |  |  |  |  |  |  |  |  |  |  |
| Ret10 | 500 | 0.723 [0.631, 0.816] | 1.723 [1.631, 1.816] | 0.996 [0.991, 1.001] | 0.890 [0.853, 0.931] | 100.0% | 4.1 | 4.1 |  | 218 |
| Cut |  |  |  |  |  |  |  |  |  |  |

| Arm | Metric | N | Target AR | Spec | Spec − AR |
| --- | --- | --- | --- | --- | --- |
| Full | accuracy |  |  |  |  |
| Ret10 | accuracy | 500 | 0.642 [0.600, 0.685] | 0.642 [0.600, 0.685] | 0.000 [0.000, 0.000] |
| Cut | accuracy |  |  |  |  |

[Kết quả scorer theo phiên](tables/heldout_quality_summary.csv) · [Điểm từng mẫu, lọc theo checkpoint](../../../results/checkpoint_diagnostics_reuse_20261205/heldout_quality_by_sample.csv)

![F6 · Paired held-out quality](figures/F6_heldout.png)

[PDF](figures/F6_heldout.pdf)

## 8. Insight bổ sung · Slot, draft iteration và text-state

### S1 · First rejection theo slot

Bảng minh họa slot 1 dùng Full và Cut, với risk set đếm số vòng đã tới slot. Bảng CSV giữ đủ các slot có trace.

| Budget | Arm | Video trong risk set | Block trong risk set | First reject | Hazard | Survival |
| --- | --- | --- | --- | --- | --- | --- |
| 400 | Full |  |  |  |  |  |
| 400 | Cut |  |  |  |  |  |
| 3000 | Full |  |  |  |  |  |
| 3000 | Cut |  |  |  |  |  |
| 13000 | Full |  |  |  |  |  |
| 13000 | Cut |  |  |  |  |  |
| 25000 | Full |  |  |  |  |  |
| 25000 | Cut |  |  |  |  |  |

![S1 · First-rejection hazard](figures/S1_slots.png)

[PDF](figures/S1_slots.pdf)

### S2 · Tiến trình sinh và attention theo tầng

| Budget dài | Arm | N ghép | τ effective dài / 400 |
| --- | --- | --- | --- |
| 13000 | Full |  |  |
| 13000 | Ret75 |  |  |
| 13000 | Ret50 |  |  |
| 13000 | Ret25 |  |  |
| 13000 | Ret10 | 50 | 0.925 [0.888, 0.962] |
| 13000 | Cut |  |  |
| 25000 | Full |  |  |
| 25000 | Ret75 |  |  |
| 25000 | Ret50 |  |  |
| 25000 | Ret25 |  |  |
| 25000 | Ret10 | 50 | 0.937 [0.897, 0.978] |
| 25000 | Cut |  |  |

![S2 · Acceptance by output progress](figures/S2_iterations.png)

[PDF](figures/S2_iterations.pdf)

[Bảng mọi slot](tables/draft_slot.csv) · [Bảng iteration tuyệt đối và theo đoạn](tables/draft_iteration.csv). Đếm số vòng hợp lệ và số video ở từng điểm. Các phần chưa có trace được để trống.

| Panel cần bổ sung | Kết quả |
| --- | --- |
| Latency từng vòng |  |
| Mass/density theo đoạn sinh |  |
| Ca minh họa và token ID theo slot |  |

### S3 · Can thiệp text-state

| Điều kiện | Feature audit | τ proposal | τ effective | ESR × | DSR × | Matched replay |
| --- | --- | --- | --- | --- | --- | --- |
| G × Full |  |  |  |  |  |  |
| G × Cut |  |  |  |  |  |  |
| A × Full |  |  |  |  |  |  |
| A × Cut |  |  |  |  |  |  |
| N × Full |  |  |  |  |  |  |
| N × Cut |  |  |  |  |  |  |

## 9. Diễn giải tổng hợp

Trong các ô FA đã đo, ESR trung bình cao nhất ở 13K Ret10, **1.053 [1.044, 1.062]×**, với DSR **1.204 [1.167, 1.239]×**.

Ret10 trên sweep 25K đạt τ effective **2.344 [2.281, 2.409]** và ESR **0.735 [0.727, 0.743]×**. Bằng chứng replay của student ở Ret10 lấy từ quỹ đạo teacher trong phiên tháng 11.

| Kết luận cần bổ sung | Kết quả |
| --- | --- |
| Policy được chọn theo tiêu chí tốc độ/chất lượng |  |
| Bottleneck đã xác nhận |  |
| Kiểm định cơ chế bổ sung |  |

## 10. Giới hạn và kết luận

Kết luận giới hạn ở checkpoint, cohort, backend và GPU từng phiên. ESR/DSR của mỗi ô dùng AR cùng phiên. Exact parity là khớp toàn chuỗi greedy. Kết quả điểm tác vụ dùng thước đo riêng. Trạng thái INCOMPLETE theo coverage ở mục 1.

## 11. Phụ lục tái lập

| Hình theo template | File | Phạm vi |
| --- | --- | --- |
| F1 · Visual cut | [PDF](figures/F1_visual_cut.pdf) · [PNG](figures/F1_visual_cut.png) | Dữ liệu hiện có |
| F2 · Retention | [PDF](figures/F2_retention.pdf) · [PNG](figures/F2_retention.png) | Dữ liệu hiện có |
| F3 · Attention |  |  |
| F4 · Runtime | [PDF](figures/F4_timing.pdf) · [PNG](figures/F4_timing.png) | Dữ liệu hiện có |
| F5 · Replay | [PDF](figures/F5_lich_su.pdf) · [PNG](figures/F5_lich_su.png) | Phiên lịch sử |
| F6 · Held-out | [PDF](figures/F6_heldout.pdf) · [PNG](figures/F6_heldout.png) | Dữ liệu hiện có |
| S1 · Slot | [PDF](figures/S1_slots.pdf) · [PNG](figures/S1_slots.png) | Dữ liệu hiện có |
| S2 · Iteration | [PDF](figures/S2_iterations.pdf) · [PNG](figures/S2_iterations.png) | Dữ liệu hiện có |
| S3 · Text-state |  |  |

- [Provenance và hash cấu hình](provenance.json)
- [Coverage](tables/coverage.csv) · [Manifest ca còn thiếu](../../../results/checkpoint_diagnostics_report_pack_20261205/DFlash_Visual10_Self_Distill_pending.jsonl)
- [Bảng bốn metric](tables/metrics_summary.csv) · [Paired contrasts](tables/paired_contrasts.csv)
- [Template](../../TEMPLATE_CHAN_DOAN_CHECKPOINT.md) · [Script dựng báo cáo và hình](../../../results/checkpoint_diagnostics_report_pack_20261205/build_reports.py)

- [Timing từng mẫu của checkpoint](../../../results/checkpoint_diagnostics_report_pack_20261205/DFlash_Visual10_Self_Distill_timing_by_sample.jsonl)

| Lượt | Config nguồn | Raw JSONL |
| --- | --- | --- |
| mvbench | [run_config](../../../results/sparrow_e2_3b_eval_20261204/mvbench/run_config.json) | [samples](../../../results/sparrow_e2_3b_eval_20261204/mvbench/samples.jsonl) |
| vdc50_13000_fa | [run_config](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_fa/run_config.json) | [samples](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_fa/samples.jsonl) |
| vdc50_13000_sdpa | [run_config](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/run_config.json) | [samples](../../../results/sparrow_e2_3b_eval_20261204/vdc50_13000_sdpa/samples.jsonl) |
| vdc50_25000_fa | [run_config](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_fa/run_config.json) | [samples](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_fa/samples.jsonl) |
| vdc50_25000_sdpa | [run_config](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/run_config.json) | [samples](../../../results/sparrow_e2_3b_eval_20261204/vdc50_25000_sdpa/samples.jsonl) |
| vdc50_3000_sdpa | [run_config](../../../results/sparrow_e2_3b_eval_20261204/vdc50_3000_sdpa/run_config.json) | [samples](../../../results/sparrow_e2_3b_eval_20261204/vdc50_3000_sdpa/samples.jsonl) |
| vdc50_400_sdpa | [run_config](../../../results/sparrow_e2_3b_eval_20261204/vdc50_400_sdpa/run_config.json) | [samples](../../../results/sparrow_e2_3b_eval_20261204/vdc50_400_sdpa/samples.jsonl) |
| videochair | [run_config](../../../results/sparrow_e2_3b_eval_20261204/videochair/run_config.json) | [samples](../../../results/sparrow_e2_3b_eval_20261204/videochair/samples.jsonl) |
| vidhalluc | [run_config](../../../results/sparrow_e2_3b_eval_20261204/vidhalluc/run_config.json) | [samples](../../../results/sparrow_e2_3b_eval_20261204/vidhalluc/samples.jsonl) |

Log campaign gốc · [gpu0.log](../../../results/sparrow_e2_3b_eval_20261204/logs/gpu0.log) · [gpu1.log](../../../results/sparrow_e2_3b_eval_20261204/logs/gpu1.log) · [gpu1_part1.log](../../../results/sparrow_e2_3b_eval_20261204/logs/gpu1_part1.log) · [gpu1_part2.log](../../../results/sparrow_e2_3b_eval_20261204/logs/gpu1_part2.log)

### Dựng lại từ repo root

```bash
MPLCONFIGDIR=/tmp/vdflash-report-pack python results/checkpoint_diagnostics_report_pack_20261205/build_reports.py
```

