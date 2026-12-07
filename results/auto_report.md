# Laporan Analisis Otomatis — Benchmark Paralelisme Pipeline Data Deep Learning

**Run ID:** `20261207-211315` · **Mode:** `QUICK` · **Dataset:** Microsoft Cats vs Dogs (JPEG Disk-Based)

## 1. Ringkasan Eksekutif

| Skenario | Workload | Konfigurasi Tercepat | Waktu (s) | Speedup |
| --- | --- | --- | ---: | ---: |
| A — pipeline steady state | LIGHT | Multiprocessing, 4 worker | 5.18 | 3.83× |
| A — pipeline steady state | HEAVY | Multiprocessing, 4 worker | 9.79 | 4.69× |
| B — total 2 epoch | LIGHT | Threading, 4 worker | 16.80 | 3.24× |
| B — per epoch steady state | LIGHT | Multiprocessing, 4 worker | 6.78 | 4.01× |
| B — total 2 epoch | HEAVY | Multiprocessing, 4 worker | 44.50 | 1.80× |
| B — per epoch steady state | HEAVY | Multiprocessing, 4 worker | 14.75 | 2.69× |

## 2. Lingkungan Perangkat & Validasi Dataset

- **OS:** Windows 11 (`multiprocessing` start method: `spawn`)
- **CPU:** Intel(R) Core(TM) i5-14400F (10 core fisik / 16 logical)
- **RAM:** 31.82 GB (tersedia saat mulai: 14.84 GB)
- **GPU:** NVIDIA GeForce GTX 1660 (6.0 GB VRAM, CUDA `12.6`)
- **Python / PyTorch:** Python 3.12.14 (GIL aktif: `True`) · PyTorch `2.14.1+cu126`
- **Power Plan:** `Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)` (plugged: `True`)
- **Validasi Dataset:** Ditemukan 24,998 file, **24,998 valid**, **0 korup dibuang** (resolusi lebar 4–500 px, median 448.0×375.0 px).
- **Subset Benchmark:** 8,000 gambar latih, 2,000 gambar uji, resolusi target `128×128`, batch size `64`, `2` epoch, `3` pengulangan.
- **Verifikasi Kesetaraan Batch:** `passed=True` (Threading max abs diff: `0.00e+00`, Multiprocessing max abs diff: `0.00e+00`).

## 3. Ringkasan Tabel Pengukuran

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

## 4. Analisis Bottleneck & Konsep Sistem Operasi

1. **Disk I/O, JPEG Decode, dan Augmentasi CPU:** Berbeda dari dataset kecil yang sepenuhnya berada di RAM, Microsoft Cats vs Dogs membaca file JPEG beresolusi variatif langsung dari storage, melakukan decode warna ke RGB, lalu melakukan transformasi (`LIGHT` vs `HEAVY`).
2. **Pengaruh Python GIL pada Multithreading:** Pada CPython dengan GIL aktif, thread berbagi ruang memori yang sama dan berbiaya pembuatan rendah, tetapi operasi Python/transformasi tertentu tertahan oleh perebutan GIL sehingga scaling multithreading sering tertinggal dibanding multiprocessing saat beban CPU tinggi.
3. **Overhead `spawn` pada Windows Multiprocessing:** Di Windows, setiap worker process dibuat melalui `spawn` (memulai ulang interpreter Python dan mengimpor modul PyTorch). Hal ini terlihat jelas dari lonjakan `cold_start_sec` dan `startup_mean_sec` pada Epoch 1. Karena itu, pada training singkat (sedikit epoch) dengan beban `LIGHT`, multiprocessing bisa lebih lambat secara total meski jauh lebih cepat pada epoch *steady state*.
4. **Trade-off Memori RAM:** Setiap worker process memiliki salinan ruang alamat sendiri, sehingga puncak RSS RAM process-tree meningkat signifikan seiring bertambahnya jumlah worker proses dibanding Sequential maupun Threading.
5. **Data Wait vs Komputasi Model (GPU Starvation):** Metrik `steady_wait_percent` menunjukkan berapa persen waktu epoch yang habis hanya untuk menunggu batch berikutnya dari CPU/disk. Menurunkan waktu tunggu data memungkinkan GPU bekerja lebih optimal.

## 5. Hasil Micro-Experiments

### 5.1 Profil Langkah Transformasi HEAVY

| Tahapan | Rata-rata (ms) | ± SD (ms) | Kontribusi (%) |
| --- | ---: | ---: | ---: |
| Disk Read + JPEG Decode | 1.433 | 0.472 | 22.3% |
| RandomResizedCrop | 1.064 | 0.336 | 16.6% |
| RandomHorizontalFlip | 0.082 | 0.031 | 1.3% |
| ColorJitter | 1.728 | 0.314 | 26.9% |
| GaussianBlur | 1.686 | 2.309 | 26.2% |
| ToTensor + Normalize | 0.431 | 0.113 | 6.7% |

### 5.2 Eksperimen Kontrol GIL

| Tipe Tugas | Metode | Workers | Waktu (s) | Speedup |
| --- | --- | ---: | ---: | ---: |
| pure_python_gil_bound | Sequential | 1 | 0.969 | 1.00× |
| pure_python_gil_bound | Threading | 2 | 0.883 | 1.10× |
| pure_python_gil_bound | Multiprocessing | 2 | 4.393 | 0.22× |
| pure_python_gil_bound | Threading | 4 | 0.476 | 2.04× |
| pure_python_gil_bound | Multiprocessing | 4 | 4.296 | 0.23× |
| numpy_gil_released | Sequential | 1 | 0.035 | 1.00× |
| numpy_gil_released | Threading | 2 | 0.020 | 1.72× |
| numpy_gil_released | Multiprocessing | 2 | 3.962 | 0.01× |
| numpy_gil_released | Threading | 4 | 0.012 | 2.90× |
| numpy_gil_released | Multiprocessing | 4 | 4.276 | 0.01× |

### 5.3 Ablasi `persistent_workers` pada Windows `spawn`

| Workers | `persistent_workers` | Epoch 1 First Batch (s) | Epoch 2 First Batch (s) | Total 2 Epoch (s) |
| ---: | --- | ---: | ---: | ---: |
| 4 | `False` | 12.529 | 11.549 | 26.101 |
| 4 | `True` | 13.775 | 0.186 | 15.015 |

## 6. Ringkasan Uji Statistik (Welch t-test vs Sequential)

| Skenario | Workload | Metode | Workers | Speedup | p-value | Signifikan (α=0.05) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| A_pipeline | LIGHT | Multiprocessing | 2 | 2.18× | 0.0902 | Tidak |
| A_pipeline | LIGHT | Multiprocessing | 4 | 3.83× | 0.05295 | Tidak |
| A_pipeline | LIGHT | Threading | 2 | 1.77× | 0.1344 | Tidak |
| A_pipeline | LIGHT | Threading | 4 | 2.71× | 0.06618 | Tidak |
| A_pipeline | HEAVY | Multiprocessing | 4 | 4.69× | 0.0542 | Tidak |
| A_pipeline | HEAVY | Threading | 4 | 1.69× | 0.174 | Tidak |
| A_pipeline | HEAVY | Threading | 2 | 1.70× | 0.1743 | Tidak |
| A_pipeline | HEAVY | Multiprocessing | 2 | 1.94× | 0.1366 | Tidak |
| B_training_total | LIGHT | Multiprocessing | 4 | 1.97× | 0.01372 | Ya |
| B_training_total | LIGHT | Multiprocessing | 2 | 2.44× | 0.003613 | Ya |
| B_training_total | LIGHT | Threading | 2 | 2.97× | 0.002922 | Ya |
| B_training_total | LIGHT | Threading | 4 | 3.24× | 0.001948 | Ya |
| B_training_total | HEAVY | Multiprocessing | 2 | 1.75× | 0.01972 | Ya |
| B_training_total | HEAVY | Threading | 4 | 1.58× | 0.0366 | Ya |
| B_training_total | HEAVY | Multiprocessing | 4 | 1.80× | 0.01728 | Ya |
| B_training_total | HEAVY | Threading | 2 | 1.79× | 0.02774 | Ya |
| B_training_steady | LIGHT | Multiprocessing | 4 | 4.01× | 0.01313 | Ya |
| B_training_steady | LIGHT | Multiprocessing | 2 | 3.56× | 0.01183 | Ya |
| B_training_steady | LIGHT | Threading | 2 | 3.09× | 0.01163 | Ya |
| B_training_steady | LIGHT | Threading | 4 | 3.46× | 0.01054 | Ya |
| B_training_steady | HEAVY | Multiprocessing | 2 | 1.94× | 0.01011 | Ya |
| B_training_steady | HEAVY | Threading | 4 | 1.54× | 0.05947 | Tidak |
| B_training_steady | HEAVY | Multiprocessing | 4 | 2.69× | 0.003535 | Ya |
| B_training_steady | HEAVY | Threading | 2 | 1.84× | 0.0121 | Ya |

## 7. Kesimpulan Praktis

- Penambahan worker (thread maupun process) **tidak selalu otomatis mempercepat waktu total**.
- Pada beban preprocessing berat (`HEAVY`) dan training multi-epoch, **Multiprocessing** dengan `persistent_workers=True` memberikan percepatan tertinggi karena mampu melewati batas GIL untuk decode & augmentasi CPU.
- Pada beban ringan (`LIGHT`) dengan durasi sangat singkat, overhead `spawn` Windows membuat `Sequential` atau jumlah worker kecil lebih efisien secara waktu total hingga melewati titik *break-even epoch*.
