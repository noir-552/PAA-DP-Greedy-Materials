# Tugas 1 PAA — Anomaly Detection (Hierarchical Divisive Clustering)

Solusi anomaly detection pada dataset **AgriFood** (`337.500 × 32` normal memory bank, `900.000 × 32` test features, `1000 × 900` labels) menggunakan paradigma **Divide and Conquer** + **Greedy** (*Hierarchical Divisive Clustering / Bisecting K-Means Tree*).

## Struktur Folder
- `main.py` — baseline asli dari soal (brute-force loop Python).
- `solution.py` — implementasi `HierarchicalBisectingDetector` (**Divide & Conquer** top-down binary tree + **Greedy** Bisecting 2-Means split) dengan mode skor `mahalanobis` (utama) dan `local_knn` (varian), beserta empirical scaling benchmark.
- `run_full_baseline_1nn.py` — baseline pembanding yang adil (*Fair Vectorized CPU Exact 1-NN*) pada seluruh 900.000 data test tanpa sampling.
- `outputs/` — visualisasi hasil pengujian di MacBook (Apple Silicon CPU).
- `outputs_t3code/` — hasil benchmark **penuh 900.000 data** pada mesin CPU yang sama (`VM t3code`, Intel Core i7-9700T, 4 vCPU, CPU-only): `main_result.json`, `baseline_1nn_full_result.json`, log, mask, dan grafik.

## Dataset (`PAA.zip`, 133 MB)
Karena ukuran `PAA.zip` dan `our_AgriFoodall_features.npy` melebihi batas 100 MB per file di Git, dataset lengkap disimpan di **GitHub Release [`dataset-v1`](https://github.com/noir-552/PAA-DP-Greedy-Materials/releases/tag/dataset-v1)**.

Unduh dan ekstrak ke root repo:
```bash
gh release download dataset-v1 -R noir-552/PAA-DP-Greedy-Materials -p PAA.zip
unzip -o PAA.zip -d .
```

## Cara Menjalankan
```bash
# Solusi lengkap + benchmark scaling + semua grafik
python3 PAA/solution.py

# Hanya jalankan solusi utama & simpan mask/kurva
python3 PAA/solution.py --skip-benchmark

# Baseline Fair Vectorized CPU Exact 1-NN (full 900.000 data)
python3 PAA/run_full_baseline_1nn.py
```

## Ringkasan Hasil (Full 900.000 Data Test, Mesin Sama: VM `t3code` CPU-only)

| Metode | Total Waktu | Speedup vs `main.py` | Speedup vs Fair 1-NN | ROC-AUC | PR-AUC | F1@TNR95 | Acc@TNR95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline `main.py` Asli | 23.613,56 dtk (6,56 jam) | 1,0x | — | 0,7186 | 0,2382 | 0,3242 | 0,9051 |
| Baseline Fair Vectorized Exact 1-NN | 1.195,04 dtk (19,92 mnt) | 19,8x | 1,0x | 0,8413 | 0,5426 | 0,5221 | 0,9239 |
| **Bisecting Tree + Local 1-NN** | **11,51 dtk** | **2.051,6x** | **103,8x** | 0,8412 | 0,5500 | 0,5238 | 0,9241 |
| **Bisecting Tree + Local Maha (Utama)** | **4,96 dtk** | **4.760,8x** | **240,9x** | **0,8423** | **0,6026** | **0,5556** | **0,9276** |
