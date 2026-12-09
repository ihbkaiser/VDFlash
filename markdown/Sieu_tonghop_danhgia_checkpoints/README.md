# Tổng hợp đánh giá năm checkpoint

Đã nghiệm thu **58/58 job chạy bổ sung**. Tính cả kết quả tái dùng, mỗi checkpoint có **5.200 ca/cặp** (tổng **26.000 ca/cặp**). Năm báo cáo đã cập nhật đủ 11 mục, bảng số liệu và 40 cặp hình PDF/PNG 300 dpi. Trạng thái template ghi INCOMPLETE do thiếu một phần bằng chứng từng mẫu sau cleanup.

| Checkpoint | Ca/cặp tái dùng | Ca/cặp chạy bù | Đã audit | ESR FA điểm cao nhất | Thiếu bằng chứng |
|---|---:|---:|---:|---|---|
| [DFlash Balanced](DFlash_Balanced/bao_cao.md) | 2000 | 3200 | 5200 | 1.058× ở 13K Ret10 | [Gaps](DFlash_Balanced/tables/campaign_evidence_gaps.csv) |
| [DFlash Sparrow-E2](DFlash_Sparrow_E2/bao_cao.md) | 4400 | 800 | 5200 | 1.048× [1.040, 1.056] ở 13K Cut | [Gaps](DFlash_Sparrow_E2/tables/campaign_evidence_gaps.csv) |
| [DFlash Visual-10% Self-Distill](DFlash_Visual10_Self_Distill/bao_cao.md) | 1000 | 4200 | 5200 | 1.053× [1.044, 1.062] ở 13K Ret10 | [Gaps](DFlash_Visual10_Self_Distill/tables/campaign_evidence_gaps.csv) |
| [DFlash Sparrow-Smatched](DFlash_Sparrow_Smatched/bao_cao.md) | 4400 | 800 | 5200 | 1.051× [1.042, 1.060] ở 13K Cut | [Gaps](DFlash_Sparrow_Smatched/tables/campaign_evidence_gaps.csv) |
| [DSpark Balanced](DSpark_Balanced/bao_cao.md) | 0 | 5200 | 5200 | 1.017× ở 13K Full | [Gaps](DSpark_Balanced/tables/campaign_evidence_gaps.csv) |

## 1. Đối chiếu Scorecard C1–C5 và Replay 25K

| Checkpoint | C1 · Chịu Cut | C2 · Replay 25K (JSD / ΔHit@1 Cut−Full) | C3 · τ 13K/25K vs 400 (Full) | C4 · ESR FA cao nhất | C5 · Held-out (quality / parity) |
|---|---|---|---|---|---|
| [DFlash Balanced](DFlash_Balanced/bao_cao.md) | CHƯA ĐẠT | 0.1532 bit / +0.46 [+0.08, +0.85] pp | 0.889× / 0.884× | 1.058× (13K Ret10) | 8/12 ô · 22.0%–100.0% |
| [DFlash Sparrow-E2](DFlash_Sparrow_E2/bao_cao.md) | PASS | 0.1169 bit / +1.73 [+1.42, +2.04] pp | 0.873× / 0.838× | 1.048× [1.040, 1.056] (13K Cut) | 12/12 ô · 22.0%–100.0% |
| [DFlash Visual-10% Self-Distill](DFlash_Visual10_Self_Distill/bao_cao.md) | CHƯA ĐỦ CI | 0.1816 bit / +1.16 [+0.63, +1.73] pp | 0.878× / 0.859× | 1.053× [1.044, 1.062] (13K Ret10) | 4/12 ô · 22.0%–100.0% |
| [DFlash Sparrow-Smatched](DFlash_Sparrow_Smatched/bao_cao.md) | PASS | 0.3603 bit / +5.91 [+5.18, +6.68] pp | 0.794× / 0.735× | 1.051× [1.042, 1.060] (13K Cut) | 12/12 ô · 22.0%–100.0% |
| [DSpark Balanced](DSpark_Balanced/bao_cao.md) | CHƯA ĐỦ CI | 0.3724 bit / -1.77 [-2.56, -0.97] pp | 0.925× / 0.929× | 1.017× (13K Full) | 0/12 ô · 18.0%–100.0% |

## 2. Bảng triển khai 13K và 25K (vdflash_fa · Full / Ret10 / Cut)

| Checkpoint | 13K Full (τ / ESR) | 13K Ret10 (τ / ESR) | 13K Cut (τ / ESR) | 25K Full (τ / ESR) | 25K Ret10 (τ / ESR) | 25K Cut (τ / ESR) |
|---|---|---|---|---|---|---|
| [DFlash Balanced](DFlash_Balanced/bao_cao.md) | 2.225 [2.163, 2.293] / 1.039× [1.029, 1.049] | 2.282 / 1.058× | 2.176 / 1.047× | 2.248 [2.198, 2.297] / 1.009× [1.004, 1.014] | 2.350 / 1.031× | 2.223 / 1.024× |
| [DFlash Sparrow-E2](DFlash_Sparrow_E2/bao_cao.md) | 2.143 [2.079, 2.207] / 1.027× [1.017, 1.036] | 2.231 [2.174, 2.285] / 1.046× [1.037, 1.054] | 2.252 [2.197, 2.307] / 1.048× [1.040, 1.056] | 2.089 [2.040, 2.139] / 0.998× [0.993, 1.003] | 2.271 [2.206, 2.336] / 1.018× [1.013, 1.023] | 2.285 [2.219, 2.349] / 1.019× [1.014, 1.025] |
| [DFlash Visual-10% Self-Distill](DFlash_Visual10_Self_Distill/bao_cao.md) | 2.234 / 1.045× | 2.312 [2.242, 2.382] / 1.053× [1.044, 1.062] | 2.200 / 1.050× | 2.191 / 1.011× | 2.364 [2.314, 2.413] / 1.026× [1.021, 1.030] | 2.242 / 1.026× |
| [DFlash Sparrow-Smatched](DFlash_Sparrow_Smatched/bao_cao.md) | 1.907 [1.852, 1.962] / 0.996× [0.986, 1.006] | 2.231 [2.176, 2.283] / 1.050× [1.042, 1.057] | 2.247 [2.184, 2.307] / 1.051× [1.042, 1.060] | 1.773 [1.713, 1.831] / 0.964× [0.955, 0.972] | 2.247 [2.186, 2.310] / 1.020× [1.015, 1.026] | 2.262 [2.206, 2.324] / 1.024× [1.019, 1.029] |
| [DSpark Balanced](DSpark_Balanced/bao_cao.md) | 1.958 / 1.017× | 1.912 / 1.014× | 1.846 / 1.006× | 1.950 / 0.992× | 1.937 / 0.999× | 1.832 / 0.990× |

## 3. Bảng Sweep SDPA 13K và 25K (Full / Ret10 / Cut)

| Checkpoint | 13K Full (τ / ESR) | 13K Ret10 (τ / ESR) | 13K Cut (τ / ESR) | 25K Full (τ / ESR) | 25K Ret10 (τ / ESR) | 25K Cut (τ / ESR) |
|---|---|---|---|---|---|---|
| [DFlash Balanced](DFlash_Balanced/bao_cao.md) | 2.264 [2.210, 2.316] / 0.762× [0.753, 0.771] | 2.301 / 0.779× | 2.185 [2.121, 2.249] / 0.754× [0.743, 0.764] | 2.250 [2.197, 2.302] / 0.719× [0.711, 0.728] | 2.320 / 0.741× | 2.232 [2.163, 2.298] / 0.720× [0.710, 0.730] |
| [DFlash Sparrow-E2](DFlash_Sparrow_E2/bao_cao.md) | 2.178 [2.117, 2.236] / 0.746× [0.736, 0.755] | 2.251 [2.193, 2.306] / 0.763× [0.754, 0.772] | 2.249 [2.190, 2.304] / 0.762× [0.752, 0.771] | 2.091 [2.041, 2.144] / 0.695× [0.686, 0.703] | 2.253 [2.191, 2.314] / 0.721× [0.713, 0.730] | 2.245 [2.186, 2.301] / 0.722× [0.713, 0.730] |
| [DFlash Visual-10% Self-Distill](DFlash_Visual10_Self_Distill/bao_cao.md) | 2.242 / 0.766× | 2.315 [2.257, 2.371] / 0.774× [0.764, 0.783] | 2.219 / 0.769× | 2.192 / 0.723× | 2.344 [2.281, 2.409] / 0.735× [0.727, 0.743] | 2.248 / 0.734× |
| [DFlash Sparrow-Smatched](DFlash_Sparrow_Smatched/bao_cao.md) | 1.891 [1.838, 1.938] / 0.707× [0.697, 0.716] | 2.218 [2.162, 2.272] / 0.766× [0.756, 0.776] | 2.241 [2.183, 2.296] / 0.770× [0.760, 0.779] | 1.752 [1.703, 1.799] / 0.653× [0.644, 0.662] | 2.215 [2.162, 2.274] / 0.727× [0.719, 0.736] | 2.245 [2.184, 2.304] / 0.731× [0.722, 0.740] |
| [DSpark Balanced](DSpark_Balanced/bao_cao.md) | 1.938 / 0.782× | 1.902 / 0.782× | 1.818 / 0.767× | 1.946 / 0.683× | 1.924 / 0.682× | 1.824 / 0.666× |

ESR điểm dùng AR cùng phiên trên GPU ghi trong từng bảng. Các giá trị trong ngoặc vuông là CI 95% khi có. Không so sánh trực tiếp speedup giữa các phiên khác GPU hoặc backend nếu không có AR ghép cùng phiên.

[Audit 58/58 job và nguồn](../../results/checkpoint_followup_campaign_20261205/coverage_report.md) · [Kế hoạch chạy bù](KE_HOACH_THUC_NGHIEM_BO_SUNG_5_CHECKPOINT.md) · [Template](../TEMPLATE_CHAN_DOAN_CHECKPOINT.md)
