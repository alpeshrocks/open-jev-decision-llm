# open-jev-decision-llm

Prefill-only, permutation-invariant System-1 Decision LLM with Reinforcement Learning for Calibrated Decisions (RLCD).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alpeshrocks/open-jev-decision-llm/blob/main/notebooks/open_jev_colab_gpu.ipynb)

## What I found

<!-- RESULTS_START -->

## Benchmark Results

### 1. Main ID / Ambiguous / OOD Comparison

| Split | Method | Seeds | N | Accuracy | Brier | ECE | NLL | Excess Brier vs Bayes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `test_id` | Bayes Oracle (Ceiling) | 1 | 720 | 93.06% | 0.1305 | 0.0042 | 0.2868 | 0.0000 |
| `test_id` | TF-IDF BoW + LogReg | 1 | 720 | 81.25% | 0.3227 | 0.1408 | 0.6045 | 0.1940 |
| `test_id` | Naive Concat (SFT) | 2 | 720 | 64.65% +/- 0.49% | 0.4637 +/- 0.0095 | 0.0598 +/- 0.0034 | 0.8357 +/- 0.0222 | 0.3384 +/- 0.0027 |
| `test_id` | Open-Jev (SFT) | 2 | 720 | 75.97% +/- 0.79% | 0.3434 +/- 0.0068 | 0.0315 +/- 0.0021 | 0.6400 +/- 0.0044 | 0.2083 +/- 0.0061 |
| `test_id` | Open-Jev (SFT + TempScale) | 2 | 720 | 75.97% +/- 0.79% | 0.3448 +/- 0.0080 | 0.0456 +/- 0.0079 | 0.6398 +/- 0.0106 | 0.2109 +/- 0.0083 |
| `test_id` | Open-Jev (Binary GRPO) | 2 | 720 | 75.76% +/- 0.29% | 0.4443 +/- 0.0119 | 0.2142 +/- 0.0081 | 1.8649 +/- 0.2180 | 0.3073 +/- 0.0192 |
| `test_id` | Open-Jev (RLCD-Brier) | 2 | 720 | 77.22% +/- 1.18% | 0.3310 +/- 0.0028 | 0.0520 +/- 0.0261 | 0.6408 +/- 0.0265 | 0.1955 +/- 0.0059 |
| `test_id` | Open-Jev (RLCD-Log) | 2 | 720 | 76.94% +/- 0.79% | 0.3347 +/- 0.0025 | 0.0486 +/- 0.0188 | 0.6423 +/- 0.0361 | 0.1967 +/- 0.0030 |
| `test_id` | Open-Jev (RLCD-Hybrid) | 2 | 720 | 76.88% +/- 1.67% | 0.3554 +/- 0.0132 | 0.1210 +/- 0.0023 | 0.8161 +/- 0.0398 | 0.2202 +/- 0.0150 |
| `test_ambiguous` | Bayes Oracle (Ceiling) | 1 | 720 | 56.11% | 0.5272 | 0.0360 | 0.8361 | 0.0000 |
| `test_ambiguous` | TF-IDF BoW + LogReg | 1 | 720 | 45.28% | 0.6475 | 0.0645 | 1.1248 | 0.1329 |
| `test_ambiguous` | Naive Concat (SFT) | 2 | 720 | 37.78% +/- 1.18% | 0.7366 +/- 0.0004 | 0.1601 +/- 0.0129 | 1.3408 +/- 0.0217 | 0.2171 +/- 0.0050 |
| `test_ambiguous` | Open-Jev (SFT) | 2 | 720 | 41.46% +/- 1.47% | 0.7139 +/- 0.0241 | 0.1664 +/- 0.0032 | 1.2682 +/- 0.0463 | 0.2048 +/- 0.0071 |
| `test_ambiguous` | Open-Jev (SFT + TempScale) | 2 | 720 | 41.46% +/- 1.47% | 0.6937 +/- 0.0276 | 0.1328 +/- 0.0187 | 1.2217 +/- 0.0502 | 0.1827 +/- 0.0131 |
| `test_ambiguous` | Open-Jev (Binary GRPO) | 2 | 720 | 42.08% +/- 4.12% | 1.0649 +/- 0.0820 | 0.5095 +/- 0.0432 | 4.2698 +/- 0.4334 | 0.5561 +/- 0.0508 |
| `test_ambiguous` | Open-Jev (RLCD-Brier) | 2 | 720 | 42.85% +/- 4.81% | 0.7377 +/- 0.0018 | 0.1970 +/- 0.0105 | 1.3329 +/- 0.0305 | 0.2279 +/- 0.0162 |
| `test_ambiguous` | Open-Jev (RLCD-Log) | 2 | 720 | 42.08% +/- 3.73% | 0.7314 +/- 0.0046 | 0.1936 +/- 0.0277 | 1.3204 +/- 0.0363 | 0.2215 +/- 0.0281 |
| `test_ambiguous` | Open-Jev (RLCD-Hybrid) | 2 | 720 | 42.22% +/- 4.71% | 0.8217 +/- 0.0200 | 0.3023 +/- 0.0032 | 1.6627 +/- 0.0313 | 0.3154 +/- 0.0125 |
| `test_ood` | Bayes Oracle (Ceiling) | 1 | 540 | 81.67% | 0.3115 | 0.0573 | 0.5744 | 0.0000 |
| `test_ood` | TF-IDF BoW + LogReg | 1 | 540 | 46.85% | 0.6294 | 0.0595 | 1.1511 | 0.3412 |
| `test_ood` | Naive Concat (SFT) | 2 | 540 | 31.85% +/- 1.31% | 0.7234 +/- 0.0234 | 0.1250 +/- 0.0254 | 1.3156 +/- 0.0457 | 0.4275 +/- 0.0253 |
| `test_ood` | Open-Jev (SFT) | 2 | 540 | 42.13% +/- 2.23% | 0.7136 +/- 0.0421 | 0.1709 +/- 0.0580 | 1.3231 +/- 0.0925 | 0.4166 +/- 0.0345 |
| `test_ood` | Open-Jev (SFT + TempScale) | 2 | 540 | 42.13% +/- 2.23% | 0.6905 +/- 0.0229 | 0.1375 +/- 0.0433 | 1.2631 +/- 0.0397 | 0.3946 +/- 0.0166 |
| `test_ood` | Open-Jev (Binary GRPO) | 2 | 540 | 42.04% +/- 0.00% | 1.0648 +/- 0.0103 | 0.5120 +/- 0.0170 | 4.5895 +/- 0.1192 | 0.7629 +/- 0.0408 |
| `test_ood` | Open-Jev (RLCD-Brier) | 2 | 540 | 41.30% +/- 0.26% | 0.7862 +/- 0.1180 | 0.2511 +/- 0.1444 | 1.5462 +/- 0.3582 | 0.4871 +/- 0.1024 |
| `test_ood` | Open-Jev (RLCD-Log) | 2 | 540 | 41.48% +/- 1.83% | 0.7895 +/- 0.1178 | 0.2484 +/- 0.1493 | 1.5645 +/- 0.3961 | 0.4902 +/- 0.1064 |
| `test_ood` | Open-Jev (RLCD-Hybrid) | 2 | 540 | 42.31% +/- 1.44% | 0.8696 +/- 0.1162 | 0.3319 +/- 0.1101 | 2.1054 +/- 0.7381 | 0.5756 +/- 0.1170 |

### 2. Calibration & Selective Escalation (Ambiguous + OOD Splits)

| Split | Method | ECE | Brier | AURC | Overconf. Gap | Excess Brier | Escalation Rate | Auto Accuracy | Error Capture |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `test_ambiguous` | Bayes Oracle (Ceiling) | 0.0360 | 0.5272 | 0.4111 | 0.0209 | 0.0000 | 100.00% | 100.00% | 100.00% |
| `test_ambiguous` | TF-IDF BoW + LogReg | 0.0645 | 0.6475 | 0.4847 | 0.0623 | 0.1329 | 86.11% | 57.00% | 89.09% |
| `test_ambiguous` | Naive Concat (SFT) | 0.1601 +/- 0.0129 | 0.7366 +/- 0.0004 | 0.5416 +/- 0.0000 | 0.1568 +/- 0.0082 | 0.2171 +/- 0.0050 | 80.35% +/- 2.85% | 51.70% +/- 1.50% | 84.73% +/- 2.39% |
| `test_ambiguous` | Open-Jev (SFT) | 0.1664 +/- 0.0032 | 0.7139 +/- 0.0241 | 0.5282 +/- 0.0574 | 0.1610 +/- 0.0024 | 0.2048 +/- 0.0071 | 75.07% +/- 6.78% | 50.91% +/- 6.65% | 79.44% +/- 3.37% |
| `test_ambiguous` | Open-Jev (SFT + TempScale) | 0.1328 +/- 0.0187 | 0.6937 +/- 0.0276 | 0.5239 +/- 0.0559 | 0.1255 +/- 0.0134 | 0.1827 +/- 0.0131 | 81.88% +/- 5.01% | 52.65% +/- 4.42% | 85.49% +/- 3.05% |
| `test_ambiguous` | Open-Jev (Binary GRPO) | 0.5095 +/- 0.0432 | 1.0649 +/- 0.0820 | 0.5548 +/- 0.0479 | 0.5029 +/- 0.0525 | 0.5561 +/- 0.0508 | 11.11% +/- 1.37% | 42.60% +/- 3.42% | 11.88% +/- 0.34% |
| `test_ambiguous` | Open-Jev (RLCD-Brier) | 0.1970 +/- 0.0105 | 0.7377 +/- 0.0018 | 0.5201 +/- 0.0404 | 0.1947 +/- 0.0072 | 0.2279 +/- 0.0162 | 63.40% +/- 13.65% | 48.49% +/- 1.50% | 66.60% +/- 14.15% |
| `test_ambiguous` | Open-Jev (RLCD-Log) | 0.1936 +/- 0.0277 | 0.7314 +/- 0.0046 | 0.5269 +/- 0.0356 | 0.1924 +/- 0.0260 | 0.2215 +/- 0.0281 | 67.15% +/- 15.42% | 48.50% +/- 1.45% | 70.51% +/- 14.79% |
| `test_ambiguous` | Open-Jev (RLCD-Hybrid) | 0.3023 +/- 0.0032 | 0.8217 +/- 0.0200 | 0.5266 +/- 0.0546 | 0.2977 +/- 0.0062 | 0.3154 +/- 0.0125 | 46.67% +/- 8.84% | 47.00% +/- 4.73% | 51.13% +/- 7.73% |
| `test_ood` | Bayes Oracle (Ceiling) | 0.0573 | 0.3115 | 0.1571 | 0.0130 | 0.0000 | 0.00% | 81.67% | 0.00% |
| `test_ood` | TF-IDF BoW + LogReg | 0.0595 | 0.6294 | 0.3485 | 0.0054 | 0.3412 | 83.89% | 86.21% | 95.82% |
| `test_ood` | Naive Concat (SFT) | 0.1250 +/- 0.0254 | 0.7234 +/- 0.0234 | 0.5782 +/- 0.0101 | 0.1105 +/- 0.0460 | 0.4275 +/- 0.0253 | 93.89% +/- 7.86% | 75.40% +/- 34.79% | 95.84% +/- 5.88% |
| `test_ood` | Open-Jev (SFT) | 0.1709 +/- 0.0580 | 0.7136 +/- 0.0421 | 0.4296 +/- 0.0058 | 0.1547 +/- 0.0724 | 0.4166 +/- 0.0345 | 72.50% +/- 20.56% | 65.62% +/- 6.20% | 82.26% +/- 15.84% |
| `test_ood` | Open-Jev (SFT + TempScale) | 0.1375 +/- 0.0433 | 0.6905 +/- 0.0229 | 0.4246 +/- 0.0030 | 0.1195 +/- 0.0578 | 0.3946 +/- 0.0166 | 77.87% +/- 18.99% | 65.51% +/- 2.37% | 86.99% +/- 10.91% |
| `test_ood` | Open-Jev (Binary GRPO) | 0.5120 +/- 0.0170 | 1.0648 +/- 0.0103 | 0.5624 +/- 0.0147 | 0.5101 +/- 0.0197 | 0.7629 +/- 0.0408 | 10.09% +/- 3.01% | 43.75% +/- 1.01% | 12.78% +/- 1.36% |
| `test_ood` | Open-Jev (RLCD-Brier) | 0.2511 +/- 0.1444 | 0.7862 +/- 0.1180 | 0.4507 +/- 0.0174 | 0.2511 +/- 0.1444 | 0.4871 +/- 0.1024 | 53.89% +/- 27.24% | 56.68% +/- 14.45% | 62.69% +/- 31.29% |
| `test_ood` | Open-Jev (RLCD-Log) | 0.2484 +/- 0.1493 | 0.7895 +/- 0.1178 | 0.4848 +/- 0.0430 | 0.2475 +/- 0.1479 | 0.4902 +/- 0.1064 | 54.91% +/- 34.18% | 56.41% +/- 12.84% | 62.09% +/- 36.54% |
| `test_ood` | Open-Jev (RLCD-Hybrid) | 0.3319 +/- 0.1101 | 0.8696 +/- 0.1162 | 0.4608 +/- 0.0129 | 0.3214 +/- 0.1057 | 0.5756 +/- 0.1170 | 39.44% +/- 19.12% | 49.61% +/- 7.23% | 45.59% +/- 25.65% |

### 3. Option-Order Permutation Stress Test

| Method | Seeds | Choice Examples | Shuffles / Ex | Order Flip Rate | Mean Prob Drift | Max Prob Drift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Concat (SFT) | 2 | 120 | 5 | 31.83% +/- 8.72% | 0.093501 +/- 0.005990 | 0.311621 |
| Open-Jev (SFT) | 2 | 120 | 5 | 0.00% +/- 0.00% | 0.000000 +/- 0.000000 | 0.000000 |
| Open-Jev (RLCD-Brier) | 2 | 120 | 5 | 0.00% +/- 0.00% | 0.000000 +/- 0.000000 | 0.000000 |

### 4. Parallel-K vs Sequential-K Prefill Inference Benchmark

| Queries (K) | Prefill Tokens (Par / Seq) | Total Token Ops (Par / Seq) | Decode Tokens | Parallel (ms) | Sequential (ms) | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 952 / 952 | 1160 / 1160 | 0 | 17.05 | 16.79 | 0.98x |
| 2 | 952 / 1904 | 1512 / 2464 | 0 | 21.31 | 33.71 | 1.58x |
| 4 | 952 / 3808 | 2364 / 5220 | 0 | 37.41 | 68.94 | 1.84x |
| 8 | 952 / 7616 | 3920 / 10584 | 0 | 61.42 | 135.89 | 2.21x |
| 16 | 952 / 15232 | 7180 / 21460 | 0 | 95.32 | 264.32 | 2.77x |

### 5. Per-Regime & Per-Primitive Breakdown (`test_id`)

**By Regime (`clean` vs `compositional`)**

| Method | Group | Seeds | N | Accuracy | Brier | ECE | NLL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bayes Oracle (Ceiling) | `clean` | 1 | 282 | 91.84% | 0.1525 | 0.0185 | 0.3231 |
| TF-IDF BoW + LogReg | `clean` | 1 | 282 | 84.40% | 0.2874 | 0.1249 | 0.5424 |
| Naive Concat (SFT) | `clean` | 2 | 282 | 68.44% +/- 0.00% | 0.4327 +/- 0.0228 | 0.0866 +/- 0.0052 | 0.7894 +/- 0.0528 |
| Open-Jev (SFT) | `clean` | 2 | 282 | 76.06% +/- 0.25% | 0.3358 +/- 0.0012 | 0.0716 +/- 0.0027 | 0.6149 +/- 0.0042 |
| Open-Jev (SFT + TempScale) | `clean` | 2 | 282 | 76.06% +/- 0.25% | 0.3326 +/- 0.0003 | 0.0657 +/- 0.0256 | 0.6074 +/- 0.0019 |
| Open-Jev (Binary GRPO) | `clean` | 2 | 282 | 77.48% +/- 0.25% | 0.4218 +/- 0.0181 | 0.2115 +/- 0.0121 | 1.7673 +/- 0.2528 |
| Open-Jev (RLCD-Brier) | `clean` | 2 | 282 | 77.48% +/- 1.25% | 0.3165 +/- 0.0083 | 0.0743 +/- 0.0186 | 0.5960 +/- 0.0112 |
| Open-Jev (RLCD-Log) | `clean` | 2 | 282 | 78.37% +/- 1.50% | 0.3218 +/- 0.0051 | 0.0704 +/- 0.0081 | 0.5972 +/- 0.0154 |
| Open-Jev (RLCD-Hybrid) | `clean` | 2 | 282 | 77.30% +/- 3.01% | 0.3545 +/- 0.0204 | 0.1440 +/- 0.0094 | 0.8134 +/- 0.0601 |
| Bayes Oracle (Ceiling) | `compositional` | 1 | 438 | 93.84% | 0.1164 | 0.0130 | 0.2634 |
| TF-IDF BoW + LogReg | `compositional` | 1 | 438 | 79.22% | 0.3454 | 0.1530 | 0.6444 |
| Naive Concat (SFT) | `compositional` | 2 | 438 | 62.21% +/- 0.81% | 0.4837 +/- 0.0009 | 0.0575 +/- 0.0012 | 0.8655 +/- 0.0025 |
| Open-Jev (SFT) | `compositional` | 2 | 438 | 75.91% +/- 1.13% | 0.3482 +/- 0.0119 | 0.0492 +/- 0.0108 | 0.6561 +/- 0.0099 |
| Open-Jev (SFT + TempScale) | `compositional` | 2 | 438 | 75.91% +/- 1.13% | 0.3526 +/- 0.0130 | 0.0739 +/- 0.0082 | 0.6606 +/- 0.0161 |
| Open-Jev (Binary GRPO) | `compositional` | 2 | 438 | 74.66% +/- 0.32% | 0.4588 +/- 0.0079 | 0.2204 +/- 0.0119 | 1.9278 +/- 0.1956 |
| Open-Jev (RLCD-Brier) | `compositional` | 2 | 438 | 77.05% +/- 1.13% | 0.3403 +/- 0.0008 | 0.0641 +/- 0.0349 | 0.6697 +/- 0.0364 |
| Open-Jev (RLCD-Log) | `compositional` | 2 | 438 | 76.03% +/- 0.32% | 0.3430 +/- 0.0073 | 0.0556 +/- 0.0113 | 0.6713 +/- 0.0494 |
| Open-Jev (RLCD-Hybrid) | `compositional` | 2 | 438 | 76.60% +/- 0.81% | 0.3560 +/- 0.0086 | 0.1075 +/- 0.0116 | 0.8178 +/- 0.0267 |

**By Decision Primitive (`noul` / `choice` / `score`)**

| Method | Group | Seeds | N | Accuracy | Brier | ECE | NLL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bayes Oracle (Ceiling) | `noul` | 1 | 240 | 92.50% | 0.1383 | 0.0177 | 0.2649 |
| TF-IDF BoW + LogReg | `noul` | 1 | 240 | 82.08% | 0.2827 | 0.1137 | 0.4525 |
| Naive Concat (SFT) | `noul` | 2 | 240 | 80.21% +/- 0.88% | 0.2960 +/- 0.0066 | 0.0722 +/- 0.0050 | 0.4768 +/- 0.0210 |
| Open-Jev (SFT) | `noul` | 2 | 240 | 81.88% +/- 0.29% | 0.2739 +/- 0.0125 | 0.0474 +/- 0.0104 | 0.4442 +/- 0.0096 |
| Open-Jev (SFT + TempScale) | `noul` | 2 | 240 | 81.88% +/- 0.29% | 0.2744 +/- 0.0102 | 0.0419 +/- 0.0124 | 0.4414 +/- 0.0088 |
| Open-Jev (Binary GRPO) | `noul` | 2 | 240 | 81.88% +/- 0.88% | 0.3455 +/- 0.0128 | 0.1732 +/- 0.0043 | 1.1979 +/- 0.0516 |
| Open-Jev (RLCD-Brier) | `noul` | 2 | 240 | 83.96% +/- 0.88% | 0.2626 +/- 0.0054 | 0.0538 +/- 0.0263 | 0.4326 +/- 0.0103 |
| Open-Jev (RLCD-Log) | `noul` | 2 | 240 | 81.88% +/- 1.47% | 0.2732 +/- 0.0064 | 0.0546 +/- 0.0116 | 0.4468 +/- 0.0021 |
| Open-Jev (RLCD-Hybrid) | `noul` | 2 | 240 | 82.92% +/- 0.00% | 0.2911 +/- 0.0065 | 0.1202 +/- 0.0028 | 0.6044 +/- 0.0279 |
| Bayes Oracle (Ceiling) | `choice` | 1 | 240 | 93.75% | 0.1201 | 0.0157 | 0.3019 |
| TF-IDF BoW + LogReg | `choice` | 1 | 240 | 85.42% | 0.2966 | 0.1549 | 0.5964 |
| Naive Concat (SFT) | `choice` | 2 | 240 | 48.33% +/- 1.77% | 0.6322 +/- 0.0356 | 0.0913 +/- 0.0073 | 1.1598 +/- 0.0736 |
| Open-Jev (SFT) | `choice` | 2 | 240 | 76.67% +/- 1.77% | 0.3347 +/- 0.0133 | 0.0647 +/- 0.0093 | 0.6880 +/- 0.0167 |
| Open-Jev (SFT + TempScale) | `choice` | 2 | 240 | 76.67% +/- 1.77% | 0.3396 +/- 0.0055 | 0.0950 +/- 0.0268 | 0.6849 +/- 0.0023 |
| Open-Jev (Binary GRPO) | `choice` | 2 | 240 | 75.83% +/- 0.59% | 0.4267 +/- 0.0230 | 0.2056 +/- 0.0113 | 1.9034 +/- 0.3311 |
| Open-Jev (RLCD-Brier) | `choice` | 2 | 240 | 77.50% +/- 2.36% | 0.3153 +/- 0.0201 | 0.0827 +/- 0.0141 | 0.6931 +/- 0.0358 |
| Open-Jev (RLCD-Log) | `choice` | 2 | 240 | 78.54% +/- 0.88% | 0.3199 +/- 0.0026 | 0.0654 +/- 0.0180 | 0.6873 +/- 0.0434 |
| Open-Jev (RLCD-Hybrid) | `choice` | 2 | 240 | 76.46% +/- 2.65% | 0.3455 +/- 0.0230 | 0.1326 +/- 0.0040 | 0.9195 +/- 0.0378 |
| Bayes Oracle (Ceiling) | `score` | 1 | 240 | 92.92% | 0.1332 | 0.0075 | 0.2936 |
| TF-IDF BoW + LogReg | `score` | 1 | 240 | 76.25% | 0.3887 | 0.1767 | 0.7645 |
| Naive Concat (SFT) | `score` | 2 | 240 | 65.42% +/- 1.18% | 0.4630 +/- 0.0138 | 0.0809 +/- 0.0137 | 0.8705 +/- 0.0280 |
| Open-Jev (SFT) | `score` | 2 | 240 | 69.38% +/- 0.88% | 0.4215 +/- 0.0212 | 0.0641 +/- 0.0008 | 0.7877 +/- 0.0203 |
| Open-Jev (SFT + TempScale) | `score` | 2 | 240 | 69.38% +/- 0.88% | 0.4204 +/- 0.0192 | 0.0634 +/- 0.0005 | 0.7930 +/- 0.0252 |
| Open-Jev (Binary GRPO) | `score` | 2 | 240 | 69.58% +/- 0.59% | 0.5608 +/- 0.0254 | 0.2753 +/- 0.0177 | 2.4935 +/- 0.2712 |
| Open-Jev (RLCD-Brier) | `score` | 2 | 240 | 70.21% +/- 0.29% | 0.4151 +/- 0.0063 | 0.0691 +/- 0.0396 | 0.7967 +/- 0.0334 |
| Open-Jev (RLCD-Log) | `score` | 2 | 240 | 70.42% +/- 0.00% | 0.4110 +/- 0.0164 | 0.0851 +/- 0.0213 | 0.7926 +/- 0.0670 |
| Open-Jev (RLCD-Hybrid) | `score` | 2 | 240 | 71.25% +/- 2.36% | 0.4296 +/- 0.0102 | 0.1338 +/- 0.0150 | 0.9244 +/- 0.0536 |

### 6. System-1 -> System-2 Hybrid Escalation Pareto Frontier

| Method | Threshold | Seeds | Coverage | Escalation Rate | S1 Auto Acc | Hybrid Acc (Oracle S2) | Hybrid Acc (Ollama S2) | Avg Decode Tokens | Est. Avg Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Open-Jev (SFT) | 0.50 | 2 | 72.25% +/- 2.32% | 27.75% +/- 2.32% | 62.81% +/- 0.09% | 73.13% +/- 0.93% | 57.17% +/- 0.41% | 4.44 +/- 0.37 | 628.50 +/- 51.14 |
| Open-Jev (SFT) | 0.60 | 2 | 54.92% +/- 6.32% | 45.08% +/- 6.32% | 68.37% +/- 1.69% | 82.58% +/- 2.93% | 56.66% +/- 0.71% | 7.21 +/- 1.01 | 1010.16 +/- 139.27 |
| Open-Jev (SFT) | 0.70 | 2 | 40.93% +/- 8.18% | 59.07% +/- 8.18% | 74.79% +/- 2.73% | 89.57% +/- 3.18% | 55.61% +/- 1.52% | 9.45 +/- 1.31 | 1318.39 +/- 180.18 |
| Open-Jev (SFT) | 0.75 | 2 | 34.57% +/- 8.82% | 65.43% +/- 8.82% | 77.63% +/- 3.90% | 92.10% +/- 3.32% | 54.47% +/- 1.75% | 10.47 +/- 1.41 | 1458.60 +/- 194.35 |
| Open-Jev (SFT) | 0.80 | 2 | 29.55% +/- 6.64% | 70.45% +/- 6.64% | 80.89% +/- 2.59% | 94.27% +/- 2.04% | 53.76% +/- 1.78% | 11.27 +/- 1.06 | 1569.32 +/- 146.35 |
| Open-Jev (SFT) | 0.85 | 2 | 23.96% +/- 5.32% | 76.04% +/- 5.32% | 82.73% +/- 1.08% | 95.83% +/- 1.18% | 52.11% +/- 1.88% | 12.17 +/- 0.85 | 1692.27 +/- 117.24 |
| Open-Jev (SFT) | 0.90 | 2 | 16.11% +/- 2.14% | 83.89% +/- 2.14% | 85.66% +/- 1.20% | 97.68% +/- 0.50% | 49.44% +/- 0.73% | 13.42 +/- 0.34 | 1865.30 +/- 47.21 |
| Open-Jev (SFT) | 0.95 | 2 | 5.25% +/- 1.64% | 94.75% +/- 1.64% | 93.82% +/- 3.51% | 99.65% +/- 0.29% | 45.17% +/- 0.66% | 15.16 +/- 0.26 | 2104.54 +/- 36.19 |
| Open-Jev (SFT + TempScale) | 0.50 | 2 | 66.26% +/- 1.50% | 33.74% +/- 1.50% | 64.94% +/- 0.07% | 76.77% +/- 0.57% | 57.37% +/- 0.29% | 5.40 +/- 0.24 | 760.35 +/- 33.05 |
| Open-Jev (SFT + TempScale) | 0.60 | 2 | 48.66% +/- 5.32% | 51.34% +/- 5.32% | 71.50% +/- 1.65% | 86.09% +/- 2.32% | 56.57% +/- 0.74% | 8.21 +/- 0.85 | 1148.14 +/- 117.24 |
| Open-Jev (SFT + TempScale) | 0.70 | 2 | 34.44% +/- 6.07% | 65.56% +/- 6.07% | 78.00% +/- 2.45% | 92.35% +/- 2.18% | 54.65% +/- 1.31% | 10.49 +/- 0.97 | 1461.38 +/- 133.76 |
| Open-Jev (SFT + TempScale) | 0.75 | 2 | 29.02% +/- 5.32% | 70.98% +/- 5.32% | 80.78% +/- 2.01% | 94.37% +/- 1.61% | 53.55% +/- 1.45% | 11.36 +/- 0.85 | 1581.00 +/- 117.24 |
| Open-Jev (SFT + TempScale) | 0.80 | 2 | 23.71% +/- 3.75% | 76.29% +/- 3.75% | 82.60% +/- 0.86% | 95.86% +/- 0.86% | 51.99% +/- 1.30% | 12.21 +/- 0.60 | 1697.84 +/- 82.62 |
| Open-Jev (SFT + TempScale) | 0.85 | 2 | 16.69% +/- 1.11% | 83.31% +/- 1.11% | 85.52% +/- 1.18% | 97.58% +/- 0.36% | 49.67% +/- 0.28% | 13.33 +/- 0.18 | 1852.51 +/- 24.39 |
| Open-Jev (SFT + TempScale) | 0.90 | 2 | 8.23% +/- 3.36% | 91.77% +/- 3.36% | 90.17% +/- 2.93% | 99.14% +/- 0.57% | 46.38% +/- 1.36% | 14.68 +/- 0.54 | 2038.89 +/- 73.96 |
| Open-Jev (SFT + TempScale) | 0.95 | 2 | 1.97% +/- 1.29% | 98.03% +/- 1.29% | 94.11% +/- 1.59% | 99.87% +/- 0.11% | 43.51% +/- 0.63% | 15.68 +/- 0.21 | 2176.87 +/- 28.33 |
| Open-Jev (Binary GRPO) | 0.50 | 2 | 98.64% +/- 0.43% | 1.36% +/- 0.43% | 54.71% +/- 1.50% | 55.33% +/- 1.68% | 54.54% +/- 1.43% | 0.22 +/- 0.07 | 47.09 +/- 9.44 |
| Open-Jev (Binary GRPO) | 0.60 | 2 | 95.63% +/- 1.18% | 4.37% +/- 1.18% | 55.36% +/- 1.28% | 57.30% +/- 1.75% | 54.79% +/- 1.07% | 0.70 +/- 0.19 | 113.30 +/- 25.97 |
| Open-Jev (Binary GRPO) | 0.70 | 2 | 91.97% +/- 1.64% | 8.03% +/- 1.64% | 56.21% +/- 1.04% | 59.72% +/- 1.68% | 55.10% +/- 0.73% | 1.28 +/- 0.26 | 193.97 +/- 36.19 |
| Open-Jev (Binary GRPO) | 0.75 | 2 | 90.58% +/- 1.96% | 9.42% +/- 1.96% | 56.44% +/- 1.07% | 60.53% +/- 1.82% | 55.11% +/- 0.69% | 1.51 +/- 0.31 | 224.57 +/- 43.28 |
| Open-Jev (Binary GRPO) | 0.80 | 2 | 89.07% +/- 2.32% | 10.93% +/- 2.32% | 56.98% +/- 1.28% | 61.67% +/- 2.14% | 55.38% +/- 0.81% | 1.75 +/- 0.37 | 257.95 +/- 51.14 |
| Open-Jev (Binary GRPO) | 0.85 | 2 | 86.14% +/- 3.04% | 13.86% +/- 3.04% | 57.52% +/- 1.41% | 63.38% +/- 2.50% | 55.41% +/- 0.75% | 2.22 +/- 0.49 | 322.49 +/- 66.88 |
| Open-Jev (Binary GRPO) | 0.90 | 2 | 82.98% +/- 4.21% | 17.02% +/- 4.21% | 57.98% +/- 1.57% | 65.10% +/- 3.07% | 55.31% +/- 0.65% | 2.72 +/- 0.67 | 392.04 +/- 92.85 |
| Open-Jev (Binary GRPO) | 0.95 | 2 | 78.46% +/- 4.75% | 21.54% +/- 4.75% | 59.11% +/- 1.71% | 67.88% +/- 3.29% | 55.49% +/- 0.55% | 3.45 +/- 0.76 | 491.63 +/- 104.65 |
| Open-Jev (RLCD-Brier) | 0.50 | 2 | 80.08% +/- 8.32% | 19.92% +/- 8.32% | 61.02% +/- 1.12% | 68.74% +/- 4.14% | 57.28% +/- 0.64% | 3.19 +/- 1.33 | 456.02 +/- 183.33 |
| Open-Jev (RLCD-Brier) | 0.60 | 2 | 64.52% +/- 12.39% | 35.48% +/- 12.39% | 64.97% +/- 4.07% | 77.15% +/- 6.96% | 56.75% +/- 0.16% | 5.68 +/- 1.98 | 798.74 +/- 273.03 |
| Open-Jev (RLCD-Brier) | 0.70 | 2 | 51.92% +/- 15.00% | 48.08% +/- 15.00% | 69.58% +/- 6.89% | 83.69% +/- 8.14% | 56.04% +/- 0.48% | 7.69 +/- 2.40 | 1076.37 +/- 330.47 |
| Open-Jev (RLCD-Brier) | 0.75 | 2 | 45.35% +/- 16.00% | 54.65% +/- 16.00% | 72.38% +/- 7.58% | 86.87% +/- 7.86% | 55.45% +/- 1.34% | 8.74 +/- 2.56 | 1221.03 +/- 352.50 |
| Open-Jev (RLCD-Brier) | 0.80 | 2 | 39.14% +/- 15.93% | 60.86% +/- 15.93% | 74.76% +/- 8.80% | 89.42% +/- 7.46% | 54.43% +/- 1.69% | 9.74 +/- 2.55 | 1357.89 +/- 350.92 |
| Open-Jev (RLCD-Brier) | 0.85 | 2 | 32.07% +/- 15.64% | 67.93% +/- 15.64% | 77.95% +/- 7.73% | 92.32% +/- 5.93% | 53.26% +/- 3.07% | 10.87 +/- 2.50 | 1513.68 +/- 344.63 |
| Open-Jev (RLCD-Brier) | 0.90 | 2 | 23.81% +/- 13.82% | 76.19% +/- 13.82% | 81.80% +/- 7.43% | 95.15% +/- 4.29% | 51.34% +/- 3.66% | 12.19 +/- 2.21 | 1695.61 +/- 304.50 |
| Open-Jev (RLCD-Brier) | 0.95 | 2 | 10.68% +/- 7.61% | 89.32% +/- 7.61% | 86.75% +/- 6.61% | 98.33% +/- 1.71% | 46.98% +/- 2.66% | 14.29 +/- 1.22 | 1984.92 +/- 167.59 |
| Open-Jev (RLCD-Log) | 0.50 | 2 | 80.23% +/- 10.61% | 19.77% +/- 10.61% | 60.41% +/- 1.58% | 68.16% +/- 5.46% | 56.79% +/- 0.63% | 3.16 +/- 1.70 | 452.68 +/- 233.69 |
| Open-Jev (RLCD-Log) | 0.60 | 2 | 64.02% +/- 13.89% | 35.98% +/- 13.89% | 65.26% +/- 3.40% | 77.53% +/- 7.00% | 56.83% +/- 0.99% | 5.76 +/- 2.22 | 809.87 +/- 306.07 |
| Open-Jev (RLCD-Log) | 0.70 | 2 | 50.63% +/- 17.53% | 49.37% +/- 17.53% | 69.99% +/- 7.88% | 84.12% +/- 9.25% | 55.73% +/- 0.83% | 7.90 +/- 2.81 | 1104.75 +/- 386.33 |
| Open-Jev (RLCD-Log) | 0.75 | 2 | 43.89% +/- 18.36% | 56.11% +/- 18.36% | 73.06% +/- 10.38% | 87.22% +/- 9.50% | 54.96% +/- 1.06% | 8.98 +/- 2.94 | 1253.30 +/- 404.43 |
| Open-Jev (RLCD-Log) | 0.80 | 2 | 37.63% +/- 17.57% | 62.37% +/- 17.57% | 75.64% +/- 10.93% | 89.87% +/- 8.39% | 54.01% +/- 1.71% | 9.98 +/- 2.81 | 1391.28 +/- 387.12 |
| Open-Jev (RLCD-Log) | 0.85 | 2 | 31.16% +/- 16.36% | 68.84% +/- 16.36% | 78.62% +/- 10.55% | 92.47% +/- 6.79% | 52.89% +/- 2.62% | 11.01 +/- 2.62 | 1533.71 +/- 360.37 |
| Open-Jev (RLCD-Log) | 0.90 | 2 | 23.26% +/- 13.96% | 76.74% +/- 13.96% | 82.63% +/- 11.22% | 95.18% +/- 5.04% | 51.05% +/- 2.99% | 12.28 +/- 2.23 | 1707.85 +/- 307.65 |
| Open-Jev (RLCD-Log) | 0.95 | 2 | 11.52% +/- 10.43% | 88.48% +/- 10.43% | 84.18% +/- 12.03% | 97.55% +/- 3.04% | 46.67% +/- 2.96% | 14.16 +/- 1.67 | 1966.56 +/- 229.75 |
| Open-Jev (RLCD-Hybrid) | 0.50 | 2 | 88.28% +/- 3.93% | 11.72% +/- 3.93% | 58.20% +/- 1.54% | 63.13% +/- 0.29% | 56.39% +/- 1.97% | 1.87 +/- 0.63 | 275.20 +/- 86.55 |
| Open-Jev (RLCD-Hybrid) | 0.60 | 2 | 77.65% +/- 6.82% | 22.35% +/- 6.82% | 60.80% +/- 0.27% | 69.57% +/- 2.46% | 56.72% +/- 1.46% | 3.58 +/- 1.09 | 509.43 +/- 150.28 |
| Open-Jev (RLCD-Hybrid) | 0.70 | 2 | 66.62% +/- 9.21% | 33.38% +/- 9.21% | 64.08% +/- 1.36% | 76.01% +/- 4.21% | 56.81% +/- 1.08% | 5.34 +/- 1.47 | 752.57 +/- 203.00 |
| Open-Jev (RLCD-Hybrid) | 0.75 | 2 | 61.69% +/- 10.75% | 38.31% +/- 10.75% | 65.41% +/- 1.90% | 78.56% +/- 4.89% | 56.53% +/- 1.29% | 6.13 +/- 1.72 | 861.06 +/- 236.83 |
| Open-Jev (RLCD-Hybrid) | 0.80 | 2 | 55.88% +/- 12.39% | 44.12% +/- 12.39% | 67.28% +/- 3.22% | 81.52% +/- 5.86% | 56.15% +/- 1.27% | 7.06 +/- 1.98 | 989.02 +/- 273.03 |
| Open-Jev (RLCD-Hybrid) | 0.85 | 2 | 50.30% +/- 13.71% | 49.70% +/- 13.71% | 69.88% +/- 4.78% | 84.52% +/- 6.54% | 55.94% +/- 1.35% | 7.95 +/- 2.19 | 1111.98 +/- 302.14 |
| Open-Jev (RLCD-Hybrid) | 0.90 | 2 | 43.48% +/- 13.79% | 56.52% +/- 13.79% | 72.97% +/- 6.05% | 87.83% +/- 6.36% | 55.33% +/- 1.57% | 9.04 +/- 2.21 | 1262.20 +/- 303.71 |
| Open-Jev (RLCD-Hybrid) | 0.95 | 2 | 35.30% +/- 12.43% | 64.70% +/- 12.43% | 75.99% +/- 6.21% | 91.14% +/- 5.18% | 53.94% +/- 1.97% | 10.35 +/- 1.99 | 1442.46 +/- 273.81 |

### 7. Local Ollama Autoregressive JSON Baseline

| Model | N | Accuracy | ECE | Brier | NLL | Parse Fail Rate | Mean / Total Decode Tokens | Latency P50 / P95 (ms) | Order Flip Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama3.2:latest` | 40 | 42.50% | 0.3375 | 0.8325 | 1.4385 | 0.00% | 16.0 / 640 | 2244.4 / 2781.1 | 50.00% (n=10) |

**Ollama Per-Split Breakdown**

| Split | N | Accuracy | ECE | Brier | NLL | Parse Fail Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `test_id` | 20 | 40.00% | 0.4050 | 0.8809 | 1.5189 | 0.00% |
| `test_ambiguous` | 20 | 45.00% | 0.2700 | 0.7840 | 1.3581 | 0.00% |

<!-- RESULTS_END -->

## Quick start

```bash
uv sync
make demo        # offline parallel decision pass, permutation check, and RLCD vs GRPO micro-demo
make check       # ruff lint, ruff format, mypy --strict, pytest
make results     # regenerate baselines, multi-seed training, parallel bench, hybrid frontier, and reports
make hybrid      # recompute System-1 -> System-2 hybrid escalation Pareto frontier
```

To run the local Ollama autoregressive JSON comparison (`llama3.2:latest`) and refresh the hybrid frontier with real measured System-2 latency and token counts:

```bash
make ollama && make hybrid && make report
```

To run the scaled 3-seed GPU benchmark on Google Colab (`d_model=192`, 2 state + 2 branch layers, 30 epochs), open [notebooks/open_jev_colab_gpu.ipynb](notebooks/open_jev_colab_gpu.ipynb) using the badge above or pass `--device auto` / `--device cuda` to `scripts/run_experiments.py`.

## How it works

Traditional LLMs treat structured decisions (routing, policy guards, rubric scoring) as autoregressive text generation. That introduces a sequential decode loop, JSON parsing failures, option-order position bias, and overconfident probabilities after accuracy-only RL.

`open-jev-decision-llm` implements an open-source System-1 decision architecture (`OpenJevTransformer`) and an RLCD post-training lab:

```mermaid
flowchart LR
    S["Shared State Tokens (pos 0..S-1)"] --> SE["StateEncoderBlock (Prefill Once)"]
    SE --> KV["Cached State KV"]
    Q["K Parallel Typed Queries (Noul / Choice / Score)"] --> BA["BranchCrossAttentionBlock (Star Mask, Shared Option RoPE)"]
    KV --> BA
    BA --> SC["SetComparisonBlock (Position-Free Cross-Option Attention)"]
    SC --> H["Typed Decision Heads (0 Decode Tokens)"]
    H --> G["Calibrated Probs + System-1 / System-2 Escalation Gate"]
```

- **Exact permutation equivariance:** Every option branch attends strictly to `[state, query, opt_j]` using identical RoPE offsets, followed by position-free `SetComparisonBlock` layers. Shuffling `Choice` options produces mathematically identical permuted probabilities (observed max drift at float32 machine epsilon, compared against a parameter-matched `NaiveConcatDecisionModel`).
- **Prefill-once parallel serving:** `OpenJevServingEngine` encodes a shared operational state once and evaluates `K` heterogeneous typed queries simultaneously with `decode_tokens = 0`.
- **RLCD vs. Binary GRPO:** Standard 0/1 reward GRPO maximizes argmax hit rate linearly, driving confidence toward `1.0` even on ambiguous inputs. RLCD replaces 0/1 rewards with strictly proper scoring rules (Brier score `2 q 1[a=y] - q^2` and clipped log-score) plus a reverse-KL anchor, whose unique optimum recovers true conditional probabilities `p_theta = p*`.

See [DESIGN.md](DESIGN.md) for the full architecture and [docs/math_notes.md](docs/math_notes.md) for formal proofs.

## How it was tested

- **Frozen synthetic multi-domain benchmark (`DatasetConfig(seed=42)`):** 1,740 bundled operational states (5,220 typed decision examples across `Noul`, variable 3-5 option `Choice`, and 5-level `Score` primitives).
  - `train` (2,700 examples) and `val` (540 examples): 3 in-distribution domains (`incident_triage`, `agent_policy_guard`, `support_routing`) mixing clean, compositional (negation + conjunctive override), and stochastic ambiguous states. Tokenizer vocabulary is fit strictly on `train`.
  - `test_id` (720 examples, frozen): held-out clean + compositional states.
  - `test_ambiguous` (720 examples, frozen): conflicting-evidence states with genuine aleatoric uncertainty (`true_probs` max prob ~0.58) to measure true calibration and System-2 escalation.
  - `test_ood` (540 examples, frozen): unseen domain (`cloud_finops_audit`) with shifted field names and unseen option phrasing.
- **Baselines and ceiling:** Includes a strong TF-IDF + L2 LogisticRegression baseline (`bow_tfidf`), a parameter-matched sequential Transformer (`naive_concat_sft`, `571,587` params vs. `571,875` params for `OpenJevTransformer` at `d_model=96`), post-hoc temperature scaling (`temp_scaled`), Binary 0/1 GRPO (`binary_grpo`), three RLCD variants (`rlcd_brier`, `rlcd_log`, `rlcd_hybrid`), a real local Ollama autoregressive JSON baseline (`llama3.2:latest`, balanced `N=40` across `test_id` and `test_ambiguous` plus `10` shuffled `ChoiceQuery` checks), and the exact generative `bayes_oracle` ceiling.
- **Training setup:** 2 seeds (`42`, `137`), `d_model=96`, 1 state layer / 2 branch layers / 1 set layer, dropout `0.05`, `24` SFT epochs (`warmup_epochs=2` linear warmup + cosine decay, `lr=3e-3`, `batch_size=48`), and `6` RL post-training epochs (`rl_lr=5e-4`, `kl_beta=0.04`).
- **Automated checks:** `ruff check`, `ruff format --check`, `mypy --strict`, and 32 `pytest` unit/integration tests covering permutation equivariance (`< 1e-5`), parallel-vs-sequential parity (`< 1e-5`), proper-scoring optimality on stochastic targets, warmup scheduler, per-primitive/per-regime/reliability-bin breakdowns, hybrid escalation frontier monotonicity, Ollama client parsing/permutation stress, end-to-end training, and CLI/report generation.

## Limits and failures seen

- **Synthetic benchmark authorship:** All synthetic state templates, compositional rules, rubric definitions, and Bayes-optimal latent probability models in `src/open_jev/data/generator.py` were authored by the coding assistant building this repository; no human annotator has audited the labels or domain realism.
- **From-scratch small-data Transformer vs. TF-IDF:** Even after warmup + cosine convergence (`Open-Jev RLCD-Brier` hits `77.22%` ID accuracy and beats `TF-IDF BoW` on `noul` at `83.96%` vs `82.08%`, and cuts `test_id` ECE from `0.1408` to `0.0520`), a randomly initialized 572K-parameter Transformer trained on 2,700 examples still trails `TF-IDF BoW + LogReg` (`81.25%`) on raw ID accuracy, particularly on `score` and `choice` surface keywords. In production, Star-Attention and RLCD heads should initialize from pretrained language weights.
- **OOD calibration under shift:** While `SFT + TempScale` lowers `test_ood` ECE to `0.1375`, RLCD post-training on ID data raises variance across seeds on the unseen `cloud_finops_audit` domain (`0.2511 +/- 0.1444` ECE for `RLCD-Brier`), showing that ID proper-scoring RL alone does not guarantee OOD calibration without domain-diverse post-training data.
- **Small Ollama sample size:** The local `llama3.2:latest` autoregressive comparison evaluated `N=40` balanced examples (`20` `test_id`, `20` `test_ambiguous`) and `10` shuffled `ChoiceQuery` pairs to fit inside the shared-machine budget; confidence intervals on that 3B baseline are correspondingly wide.
- **Shared-machine wall-clock timings:** All timing numbers were measured on a shared Apple M3 (16 GB RAM) running concurrent builds; load average is logged alongside every run, and token/operation counts are reported alongside milliseconds.
- **Prefill-only depth limit:** Because a System-1 decision model emits zero chain-of-thought tokens, it cannot perform arbitrary multi-step symbolic reasoning; ambiguous or deep multi-hop states must rely on calibrated confidence to escalate to a System-2 model.

## Credits

- **System One / Decision Models & RLCD:** Inspired by TypeSafe AI's Jev decision model architecture and Reinforcement Learning for Calibrated Decisions (2026).
- **Permutation-equivariant set layers:** Zaheer et al., *Deep Sets* (2017); Lee et al., *Set Transformer* (2019).
- **Rotary positional embeddings:** Su et al., *RoFormer* (2021).
- **Strictly proper scoring rules:** Brier (1950); Gneiting & Raftery, *Strictly Proper Scoring Rules, Prediction, and Estimation* (2007).
- **Group-relative RL & post-hoc calibration:** Shao et al., *DeepSeekMath / GRPO* (2024); Guo et al., *On Calibration of Modern Neural Networks* (2017); Geifman & El-Yaniv, *Selective Classification / AURC* (2017).
