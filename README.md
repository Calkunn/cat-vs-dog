# Benchmark Paralelisme pada Pipeline Data Deep Learning

### Studi Kasus Dataset Microsoft Cats vs Dogs (JPEG Disk-Based)

**Sequential · Multithreading · Multiprocessing**

Microsoft Cats vs Dogs / PyTorch / Standalone `.py` + Jupyter Notebook / Studi Kasus Windows

[Buka notebook](deep_learning_parallelism_benchmark.ipynb) · [Laporan analisis](results/auto_report.md) · [Tabel hasil](results/summary_tables.md) · [Semua grafik](results/figures)

Apakah menambah thread atau proses selalu membuat training lebih cepat? Proyek tugas Sistem Operasi ini menguji pertanyaan tersebut melalui pengukuran pipeline data (disk I/O, JPEG decode, resize, augmentasi) dan pelatihan CNN pada dataset **Microsoft Cats vs Dogs**. Fokusnya adalah hubungan antara paralelisme, overhead proses (`spawn` Windows), GIL, pemakaian RAM, dan waktu tunggu GPU.

> **Temuan utama (Run `20261207-210611`, mode `QUICK`):** konfigurasi tercepat pada pipeline `HEAVY` adalah **Multiprocessing, 4 worker** dengan speedup **4.69×** terhadap Sequential. Jumlah worker terbaik sangat bergantung pada profil beban kerja (`LIGHT` vs `HEAVY`) serta durasi epoch training.

![Perbandingan waktu pipeline LIGHT dan HEAVY untuk sequential, threading, dan multiprocessing](results/figures/chart1a_time_vs_workers_pipeline.png)

## Navigasi

- [Desain eksperimen](#desain-eksperimen)
- [Dataset dan preprocessing](#dataset-dan-preprocessing)
- [Hasil utama](#hasil-utama)
- [Cara menjalankan](#cara-menjalankan)
- [Struktur repositori](#struktur-repositori)
- [Lingkungan dan batas interpretasi](#lingkungan-dan-batas-interpretasi)

## Desain eksperimen

| Komponen | Rancangan |
| --- | --- |
| Eksperimen A | Pipeline data tanpa model; mengukur *cold start* dan **steady state** setelah warm-up |
| Eksperimen B | Training `SmallBinaryCNN` end-to-end; melaporkan total training dan epoch steady state secara terpisah |
| Sequential | Baseline tanpa worker tambahan (`SequentialBatchLoader`) |
| Multithreading | `ThreadPoolExecutor` melalui `ThreadedBatchLoader` |
| Multiprocessing | PyTorch `DataLoader` dengan worker proses (`spawn` + `persistent_workers=True`) |
| Profil beban | **LIGHT** dan **HEAVY** |
| Metrik | Waktu, throughput, speedup, efisiensi, CPU %, busy cores, RAM RSS, GPU %, VRAM, dan waktu tunggu data |
| Kontrol | Manifest dataset tetap, batch size, model, optimizer, seed, `OPENBLAS_NUM_THREADS=1`, dan pengacakan urutan per blok |

## Dataset dan preprocessing

Dataset **Microsoft Cats vs Dogs** berisi gambar JPEG beresolusi variatif untuk klasifikasi biner (Cat vs Dog). Dari pemindaian awal ditemukan **24,998 gambar valid** (0 file korup dibuang). Run ini menggunakan **8,000 gambar latih** dan **2,000 gambar uji**, resolusi target **128 × 128**, batch size **64**.

![Contoh gambar dataset Microsoft Cats vs Dogs](results/figures/00_catsdogs_examples.png)

| Profil | Tahapan preprocessing |
| --- | --- |
| LIGHT | `Disk Read + JPEG Decode` → `Resize(128×128)` → `ToTensor` → `Normalize` |
| HEAVY | `Disk Read + JPEG Decode` → `RandomResizedCrop(128)` → `RandomHorizontalFlip` → `ColorJitter` → `GaussianBlur` → `ToTensor` → `Normalize` |

<details>
<summary>Lihat contoh augmentasi HEAVY</summary>

![Contoh gambar setelah augmentasi HEAVY](results/figures/01_heavy_augmentation_examples.png)

</details>

## Hasil utama

| Skenario | Profil | Konfigurasi tercepat | Waktu (s) | Speedup |
| --- | --- | --- | ---: | ---: |
| A — pipeline steady state | LIGHT | Multiprocessing, 4 worker | 5.18 | 3.83× |
| A — pipeline steady state | HEAVY | Multiprocessing, 4 worker | 9.79 | 4.69× |
| B — total 2 epoch | LIGHT | Threading, 4 worker | 16.80 | 3.24× |
| B — per epoch steady state | LIGHT | Multiprocessing, 4 worker | 6.78 | 4.01× |
| B — total 2 epoch | HEAVY | Multiprocessing, 4 worker | 44.50 | 1.80× |
| B — per epoch steady state | HEAVY | Multiprocessing, 4 worker | 14.75 | 2.69× |

### Waktu training total

![Waktu training total termasuk cold start](results/figures/chart1b_time_vs_workers_training.png)

### Performa setelah worker siap (steady state)

![Waktu per epoch training setelah cold start terlewati](results/figures/chart1c_steady_epoch_time_training.png)

## Cara menjalankan

```powershell
# 1. Siapkan environment & validasi dataset Microsoft Cats vs Dogs
.\.venv\Scripts\python.exe dl_parallel_utils.py prepare --raw-dir I:\model_os\data\PetImages

# 2. Jalankan seluruh benchmark (mode quick atau full)
.\.venv\Scripts\python.exe -u dl_parallel_utils.py benchmark --mode quick

# 3. Atau buka notebook untuk melihat seluruh hasil, tabel, dan grafik
.\.venv\Scripts\python.exe -m jupyterlab deep_learning_parallelism_benchmark.ipynb
```

## Struktur repositori

```text
cats-vs-dogs-parallel-benchmark/
├── README.md
├── .gitignore
├── deep_learning_parallelism_benchmark.ipynb # Eksperimen, visualisasi, dan analisis
├── dl_parallel_utils.py                      # Dataset, loader, model, monitoring, benchmark & report
├── data/                                     # Manifest lokal; tidak masuk Git
└── results/
    ├── auto_report.md                        # Analisis dan kesimpulan otomatis
    ├── summary_tables.md                     # Ringkasan tabel hasil
    ├── environment.json                      # Spesifikasi hardware & library
    ├── experiment_config.json                # Konfigurasi run tersimpan
    ├── data_pipeline_results.csv             # Data mentah Eksperimen A
    ├── training_results.csv                  # Data mentah per epoch Eksperimen B
    ├── training_runs.csv                     # Ringkasan per run Eksperimen B
    ├── *_resource_timeseries.csv             # Sampel monitoring CPU/RAM/GPU
    ├── summary_*.csv                         # Agregasi pengukuran
    ├── statistics_*.csv                      # Uji statistik (CI 95%, Welch, omnibus)
    └── figures/                              # 23 grafik PNG hasil eksperimen
```

## Lingkungan dan batas interpretasi

| Komponen | Lingkungan run tersimpan |
| --- | --- |
| OS | Windows 11; multiprocessing `spawn` |
| CPU | Intel(R) Core(TM) i5-14400F — 10 core fisik / 16 logical |
| RAM | 31.82 GB |
| GPU | NVIDIA GeForce GTX 1660 — 6.0 GB VRAM |
| Python | 3.12.14, CPython (GIL aktif: `True`) |
| PyTorch / torchvision | 2.14.1+cu126 / 0.29.1+cu126 |
| CUDA | 12.6 |
| Model / optimizer | `SmallBinaryCNN`, AdamW; learning rate 0.001 |
| Seed | 42 |
