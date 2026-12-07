### Eksperimen A — pipeline data saja (steady-state pass) — LIGHT

| Method | Workers | Time (s) | ± SD | Samples/s | CPU % | Busy cores | RAM Peak (MB) | Speedup | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 0 | 19.84 | 6.52 | 442.37 | 15.76 | 2.52 | 853.2 | 1.00 | 3 |
| Threading | 2 | 11.19 | 3.65 | 783.85 | 19.65 | 3.14 | 932.5 | 1.77 | 3 |
| Threading | 4 | 7.31 | 2.33 | 1,193.05 | 27.42 | 4.39 | 1,064.1 | 2.71 | 3 |
| Multiprocessing | 2 | 9.10 | 2.40 | 929.87 | 23.31 | 3.73 | 2,189.4 | 2.18 | 3 |
| Multiprocessing | 4 | 5.18 | 1.60 | 1,671.78 | 33.52 | 5.36 | 3,546.3 | 3.83 | 3 |

### Eksperimen A — pipeline data saja (steady-state pass) — HEAVY

| Method | Workers | Time (s) | ± SD | Samples/s | CPU % | Busy cores | RAM Peak (MB) | Speedup | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 0 | 45.90 | 16.26 | 194.38 | 16.53 | 2.65 | 859.1 | 1.00 | 3 |
| Threading | 2 | 27.01 | 9.46 | 320.89 | 21.08 | 3.37 | 944.0 | 1.70 | 3 |
| Threading | 4 | 27.17 | 7.78 | 313.44 | 21.75 | 3.48 | 1,093.1 | 1.69 | 3 |
| Multiprocessing | 2 | 23.63 | 3.09 | 342.77 | 24.58 | 3.93 | 2,209.4 | 1.94 | 3 |
| Multiprocessing | 4 | 9.79 | 4.01 | 898.22 | 32.61 | 5.22 | 3,580.9 | 4.69 | 3 |

### Eksperimen B — training end-to-end (total 2 epoch, termasuk cold start) — LIGHT

| Method | Workers | Time (s) | ± SD | Samples/s | CPU % | Busy cores | GPU % | Test Acc % | Speedup | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 0 | 54.40 | 5.83 | 296.39 | 16.42 | 2.63 | 29.61 | 68.40 | 1.00 | 3 |
| Threading | 2 | 18.30 | 2.72 | 888.22 | 24.49 | 3.92 | 62.24 | 68.33 | 2.97 | 3 |
| Threading | 4 | 16.80 | 3.20 | 973.71 | 33.68 | 5.39 | 69.31 | 65.23 | 3.24 | 3 |
| Multiprocessing | 2 | 22.27 | 2.92 | 727.45 | 25.24 | 4.04 | 52.05 | 62.52 | 2.44 | 3 |
| Multiprocessing | 4 | 27.57 | 0.90 | 580.69 | 26.32 | 4.21 | 43.74 | 61.60 | 1.97 | 3 |

### Eksperimen B — training end-to-end (total 2 epoch, termasuk cold start) — HEAVY

| Method | Workers | Time (s) | ± SD | Samples/s | CPU % | Busy cores | GPU % | Test Acc % | Speedup | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 0 | 80.04 | 11.91 | 202.68 | 15.24 | 2.44 | 22.58 | 59.90 | 1.00 | 3 |
| Threading | 2 | 44.73 | 3.56 | 359.32 | 22.82 | 3.65 | 27.28 | 60.02 | 1.79 | 3 |
| Threading | 4 | 50.66 | 11.35 | 326.42 | 23.32 | 3.73 | 24.54 | 59.57 | 1.58 | 3 |
| Multiprocessing | 2 | 45.80 | 9.84 | 360.98 | 25.31 | 4.05 | 28.09 | 63.32 | 1.75 | 3 |
| Multiprocessing | 4 | 44.50 | 7.54 | 367.35 | 32.81 | 5.25 | 30.22 | 61.18 | 1.80 | 3 |

### Eksperimen B — cold start vs steady state

| Workload | Config | Start-up (s) | Epoch 1 (s) | Steady epoch (s) | Steady speedup | Steady wait % | Steady GPU % | Lebih cepat dari sequential (total) | break_even_epochs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| LIGHT | Sequential (0) | 0.56 | 27.12 | 27.20 | 1.00 | 73.21 | 29.32 | — (baseline) | n/a |
| LIGHT | Threading (2) | 0.66 | 9.44 | 8.80 | 3.09 | 31.98 | 67.69 | selalu lebih cepat | 0.00 |
| LIGHT | Threading (4) | 1.12 | 8.86 | 7.85 | 3.46 | 19.85 | 77.76 | selalu lebih cepat | 0.00 |
| LIGHT | Multiprocessing (2) | 7.17 | 14.56 | 7.63 | 3.56 | 18.35 | 78.17 | selalu lebih cepat | 0.00 |
| LIGHT | Multiprocessing (4) | 13.75 | 20.72 | 6.78 | 4.01 | 3.07 | 85.85 | selalu lebih cepat | 0.00 |
| HEAVY | Sequential (0) | 0.72 | 40.36 | 39.61 | 1.00 | 80.35 | 22.44 | — (baseline) | n/a |
| HEAVY | Threading (2) | 0.78 | 23.12 | 21.53 | 1.84 | 73.22 | 29.05 | selalu lebih cepat | 0.00 |
| HEAVY | Threading (4) | 0.92 | 24.97 | 25.64 | 1.54 | 76.20 | 24.82 | selalu lebih cepat | 0.00 |
| HEAVY | Multiprocessing (2) | 7.00 | 25.30 | 20.42 | 1.94 | 68.20 | 32.19 | selalu lebih cepat | 0.00 |
| HEAVY | Multiprocessing (4) | 14.79 | 29.64 | 14.75 | 2.69 | 45.76 | 43.44 | selalu lebih cepat | 0.00 |
