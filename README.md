# Analisis Performa Pipeline Data Deep Learning: Sequential vs Multithreading vs Multiprocessing

Tugas Mata Kuliah **Sistem Operasi** — Studi performa pemrosesan data gambar (*disk I/O, JPEG decode, resize,* dan *augmentasi*) menggunakan **PyTorch** pada dataset **Microsoft Cats vs Dogs** di Windows 11.

## 1. Latar Belakang & Tujuan

Dalam pelatihan model *deep learning* berbasis gambar, proses menyiapkan data dari disk (membaca file, decode JPEG, resize, dan augmentasi di CPU) sering menjadi *bottleneck* sebelum data masuk ke GPU. Penelitian ini membandingkan tiga pendekatan *data loader*:

- **Sequential (0 worker):** pembacaan dan preprocessing berjalan satu per satu di *main thread*.
- **Multithreading (2 & 4 worker):** menggunakan `ThreadPoolExecutor` pada proses yang sama.
- **Multiprocessing (2 & 4 worker):** menggunakan PyTorch `DataLoader` dengan proses terpisah (`spawn` di Windows).

Seluruh eksperimen dijalankan secara lokal (*on-premise*) menggunakan skrip Python agar kontrol *thread*/*process* lebih stabil dibanding menjalankan *multiprocessing* langsung dari notebook.

## 2. Dataset & Lingkungan Pengujian

- **Dataset:** Microsoft Cats vs Dogs (Kaggle), total **24.998 gambar JPEG valid** setelah validasi berkas (resolusi asli bervariasi, klasifikasi biner `Cat` vs `Dog`).
- **Subset Pengujian:** 8.000 gambar latih dan 2.000 gambar uji, di-resize ke `128×128`, `batch_size = 64`, masing-masing konfigurasi diulang **3 kali** dengan urutan acak.
- **Model (Eksperimen B):** CNN sederhana 3 blok (`SmallBinaryCNN`, AdamW, `lr = 0.001`, 2 epoch).
- **Perangkat Uji:**
  - **OS:** Windows 11 (multiprocessing `spawn`)
  - **CPU:** Intel(R) Core(TM) i5-14400F (10 core fisik / 16 logical)
  - **RAM:** 31.82 GB
  - **GPU:** NVIDIA GeForce GTX 1660 (6.0 GB VRAM, CUDA 12.6)
  - **Software:** Python 3.12.14, PyTorch 2.14.1+cu126

**Profil Beban Preprocessing:**
- **LIGHT:** `Resize(128×128)` → `ToTensor` → `Normalize`
- **HEAVY:** `RandomResizedCrop(128)` → `RandomHorizontalFlip` → `ColorJitter` → `GaussianBlur` → `ToTensor` → `Normalize`

![Contoh Gambar Dataset Cats vs Dogs](results/figures/sample_dataset.png)

## 3. Hasil Eksperimen A (Data Pipeline Tanpa Training)

### Profil LIGHT
| Metode | Worker | Waktu Rata-rata (s) | ± SD | Throughput (img/s) | CPU (%) | RAM Peak (MB) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 0 | 19.84 | 6.52 | 442.4 | 15.8 | 853 | 1.00× |
| Threading | 2 | 11.19 | 3.65 | 783.9 | 19.6 | 933 | 1.77× |
| Threading | 4 | 7.31 | 2.33 | 1,193.0 | 27.4 | 1,064 | 2.71× |
| Multiprocessing | 2 | 9.10 | 2.40 | 929.9 | 23.3 | 2,189 | 2.18× |
| Multiprocessing | 4 | 5.18 | 1.60 | 1,671.8 | 33.5 | 3,546 | 3.83× |

### Profil HEAVY
| Metode | Worker | Waktu Rata-rata (s) | ± SD | Throughput (img/s) | CPU (%) | RAM Peak (MB) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 0 | 45.90 | 16.26 | 194.4 | 16.5 | 859 | 1.00× |
| Threading | 2 | 27.01 | 9.46 | 320.9 | 21.1 | 944 | 1.70× |
| Threading | 4 | 27.17 | 7.78 | 313.4 | 21.8 | 1,093 | 1.69× |
| Multiprocessing | 2 | 23.63 | 3.09 | 342.8 | 24.6 | 2,209 | 1.94× |
| Multiprocessing | 4 | 9.79 | 4.01 | 898.2 | 32.6 | 3,581 | 4.69× |

![Waktu Pipeline Eksperimen A](results/figures/exp_a_time.png)
![Speedup Pipeline Eksperimen A](results/figures/exp_a_speedup.png)
![Penggunaan Memori RAM](results/figures/exp_a_memory.png)

## 4. Hasil Eksperimen B (Training CNN End-to-End, 2 Epoch)

### Profil LIGHT
| Metode | Worker | Total 2 Epoch (s) | Startup Ep.1 (s) | Steady Epoch (s) | Data Wait (%) | GPU (%) | Test Acc (%) | Speedup Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 0 | 54.40 | 0.56 | 27.20 | 73.2 | 29.3 | 68.4 | 1.00× |
| Threading | 2 | 18.30 | 0.66 | 8.80 | 32.0 | 67.7 | 68.3 | 2.97× |
| Threading | 4 | 16.80 | 1.12 | 7.85 | 19.9 | 77.8 | 65.2 | 3.24× |
| Multiprocessing | 2 | 22.27 | 7.17 | 7.63 | 18.4 | 78.2 | 62.5 | 2.44× |
| Multiprocessing | 4 | 27.57 | 13.75 | 6.78 | 3.1 | 85.8 | 61.6 | 1.97× |

### Profil HEAVY
| Metode | Worker | Total 2 Epoch (s) | Startup Ep.1 (s) | Steady Epoch (s) | Data Wait (%) | GPU (%) | Test Acc (%) | Speedup Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 0 | 80.04 | 0.72 | 39.61 | 80.3 | 22.4 | 59.9 | 1.00× |
| Threading | 2 | 44.73 | 0.78 | 21.53 | 73.2 | 29.1 | 60.0 | 1.79× |
| Threading | 4 | 50.66 | 0.92 | 25.64 | 76.2 | 24.8 | 59.6 | 1.58× |
| Multiprocessing | 2 | 45.80 | 7.00 | 20.42 | 68.2 | 32.2 | 63.3 | 1.75× |
| Multiprocessing | 4 | 44.50 | 14.79 | 14.75 | 45.8 | 43.4 | 61.2 | 1.80× |

![Total Waktu Training](results/figures/exp_b_training_time.png)
![Waktu Steady Epoch](results/figures/exp_b_steady_epoch.png)
![Proporsi Data Wait](results/figures/exp_b_data_wait.png)

## 5. Analisis & Kesimpulan

1. **Multithreading efektif pada beban I/O (`LIGHT`), tetapi mentok di beban CPU berat (`HEAVY`):**
   Pada profil `LIGHT`, *Threading (4)* mencapai speedup **2,71×** karena operasi baca disk dan decode JPEG di C/Pillow melepas GIL. Namun pada `HEAVY`, *Threading (2)* dan *Threading (4)* sama-sama tertahan di **~1,70×** akibat perebutan **Python GIL** saat menjalankan augmentasi berat.
2. **Multiprocessing memberikan percepatan tertinggi pada *steady state*, tetapi punya *trade-off* RAM dan *cold start*:**
   Pada Eksperimen A `HEAVY`, *Multiprocessing (4)* mencapai **4,69×** speedup, namun puncak RAM meningkat dari **~859 MB** (Sequential) menjadi **~3.581 MB** karena setiap proses menyalin ruang memorinya sendiri.
3. **Pengaruh *spawn overhead* Windows pada training singkat:**
   Pada Eksperimen B `LIGHT` (2 epoch), **Threading (4) paling cepat secara total (16,80 s)** dibanding Multiprocessing (4) (27,57 s) karena Windows `spawn` membutuhkan waktu startup **~13,75 s** di awal Epoch 1. Meski begitu, setelah worker siap (*steady state*), Multiprocessing (4) tetap tercepat (**6,78 s/epoch**, menurunkan *data wait* dari **73,2%** menjadi **3,1%** dan menaikkan utilisasi GPU hingga **85,9%**).
4. **Rekomendasi praktis:** Gunakan **Multithreading** untuk training singkat dengan preprocessing ringan, dan gunakan **Multiprocessing** (dengan `persistent_workers=True`) untuk preprocessing berat (`HEAVY`) atau training multi-epoch agar biaya *spawn* terbayar.

## 6. Struktur Proyek & Cara Menjalankan

```text
cat-vs-dog/
├── README.md
├── .gitignore
├── benchmark_cats_dogs.ipynb   # Notebook ringkasan eksperimen, tabel, dan grafik
├── pipeline_utils.py           # Validasi dataset, loader, model CNN, & runner benchmark
└── results/
    ├── specs.json              # Spesifikasi perangkat uji
    ├── exp_a_pipeline.csv      # Data mentah Eksperimen A
    ├── exp_a_summary.csv       # Ringkasan Eksperimen A
    ├── exp_b_training.csv      # Data mentah Eksperimen B
    ├── exp_b_summary.csv       # Ringkasan Eksperimen B
    └── figures/                # Grafik hasil pengujian (PNG)
```

Menjalankan ulang pengujian dari terminal Windows (PowerShell):
```powershell
# 1. Validasi gambar JPEG & buat split train/test
python pipeline_utils.py prepare --raw-dir "path\ke\PetImages"

# 2. Jalankan benchmark Eksperimen A & B
python -u pipeline_utils.py benchmark --mode quick
```
