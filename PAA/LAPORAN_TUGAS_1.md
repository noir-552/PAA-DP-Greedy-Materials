# Laporan Tugas 1 — Perancangan dan Analisis Algoritma (PAA)
## Deteksi Anomali Sub-Detik Menggunakan *Principal Direction Divisive Partitioning (PDDP)*, *Low-Dimensional PCA Routing*, *Local Mahalanobis*, dan *Cascade Boundary Probing*

**Mata Kuliah:** Perancangan dan Analisis Algoritma (PAA)  
**Anggota Kelompok (Maks. 2 Orang):**  
1. `[Nama Anggota 1]` — `[NIM 1]`  
2. `[Nama Anggota 2]` — `[NIM 2]`  

---

## 1. Pendahuluan & Analisis Permasalahan

Deteksi anomali pada skenario *one-class / unsupervised* bertujuan memisahkan data uji yang menyimpang (*out-of-distribution* / anomali) dari distribusi data normal (*in-distribution*) tanpa label anomali saat fase pelatihan. Dataset yang diberikan (`PAA.zip`) terdiri dari tiga berkas `.npy`:

| Berkas | Dimensi | Keterangan |
| :--- | :--- | :--- |
| `our_AgriFood_memory_bank.npy` | $N = 337.500 \times 32$ | Fitur data *train* (seluruhnya diasumsikan normal, tanpa label) |
| `our_AgriFoodall_features.npy` | $M = 900.000 \times 32$ | Fitur data *test* ($1000 \times 900$ piksel/sampel) |
| `AgriFood_labels.npy` | $1000 \times 900$ | Label evaluasi (`0` = normal, `1` = anomali; hanya dipakai saat evaluasi) |

### 1.1 Analisis Bottleneck Baseline `main.py`
Program baseline `main.py` menerapkan pendekatan *brute-force* 1-NN terhadap seluruh `memory_bank`:
- **Kompleksitas Teoritis:** $O(M \cdot N \cdot d) = 900.000 \times 337.500 \times 32 \approx 9{,}72 \times 10^{12}$ operasi dasar.
- **Bottleneck Implementasi:** Iterasi Python `for i in range(900000)` mengalokasikan array temporer `(337500, 32)` (~43 MB) pada setiap iterasi ($\approx 38{,}8$ TB total alokasi memori) disertai 900.000 panggilan `print`. Akibatnya, eksekusi penuh pada CPU server memakan waktu **6,56 jam (`23.613,56` detik)**.
- **Temuan Penting pada `main.py`:** Pada baris 38 `main.py`, tertulis `np.linalg.norm(memory_bank - features_test[i], axis=0)` (`axis=0` menghitung norm per fitur sebanyak 32 angka, bukan jarak Euclidean ke 337.500 sampel train yang seharusnya `axis=1`). Hal ini menurunkan akurasi `main.py` asli ke ROC-AUC `0,7186` (PR-AUC `0,2382`). Agar perbandingan kecepatan algoritmik dan akurasi benar-benar **adil (CPU-vs-CPU)**, kami juga menjalankan baseline **Fair Vectorized Exact 1-NN (`axis=1`)** penuh pada seluruh 900.000 data test di mesin yang sama (`19,92 menit` / `1.195,04` detik, ROC-AUC `0,8413`, PR-AUC `0,5426`).

### 1.2 Karakteristik Geometris Dataset
Eksplorasi spektral pada `our_AgriFood_memory_bank.npy` menunjukkan dua sifat penting:
1. **Dimensi intrinsik sangat rendah:** 2 komponen PCA pertama menjelaskan **93,39%** variansi dan 4 komponen pertama menjelaskan **98,54%** variansi.
2. **Anomali dominan pada arah variansi kecil:** jarak Euclidean standar memperlakukan seluruh 32 fitur dengan bobot sama sehingga anomali halus mudah tertutup fitur bervariansi besar. Sebaliknya, **jarak Mahalanobis lokal** menormalisasi skala dan korelasi antar fitur sehingga lebih sensitif terhadap penyimpangan halus.

---

## 2. Desain Algoritma Solusi

Selaras dengan tujuan tugas — penerapan paradigma **Divide and Conquer** (dan ekstensi **Greedy / Coreset**) untuk *hierarchical clustering* + *Mahalanobis distance* — kami merancang arsitektur **FastPDDP-Mahalanobis** (`PAA/solution.py`) yang menggabungkan empat teknik dari literatur ilmiah:

1. ***Principal Direction Divisive Partitioning* (PDDP — Boley, 1998):** Paradigma **Divide & Conquer** *top-down* murni yang mempartisi `memory_bank` secara rekursif berdasarkan arah variansi utama lokal (PC1) dan ambang batas median, tanpa iterasi *k-means* yang mahal.
2. ***Low-Dimensional PCA-6 Routing* (Dasgupta & Freund, 2008):** Karena dimensi intrinsik dataset rendah, navigasi pohon dilakukan pada 6 komponen PCA teratas ($k = 6 \ll 32$), memangkas biaya proyeksi dan akses memori lebih dari 5 kali.
3. ***Local Mahalanobis Modeling* (CBAD — Carlotto, 2005; PaDiM — Defard et al., 2020):** Setiap *leaf* merangkum distribusi normal lokalnya menjadi mean $\mu_c$ dan matriks *whitening* terregularisasi $W_c = (\Sigma_c + \lambda I)^{-1/2}$ ($\lambda = 10^{-7}$), sehingga saat *inference* seluruh 337.500 titik mentah tidak perlu di-scan lagi.
4. ***Cascade Boundary Probing* (Muja & Lowe, 2014; Bilal & Hanif, 2025):** Untuk mencegah *false positive* pada titik normal yang berada di dekat batas partisi, dilakukan pengecekan ulang ke $p = 2$ *leaf* tetangga terdekat **hanya pada top-$15\%$ kandidat skor tertinggi** menggunakan `argpartition` berbiaya $O(M)$.

Sebagai varian optimasi tambahan, kami juga mengevaluasi **Coreset-PDDP 64k** yang menambahkan *coreset subsampling* (terinspirasi **PatchCore — Roth et al., 2022**) pada fase *build* ($N_{\text{sub}} = 65.536$).

### 2.1 Pseudocode Algoritma

```text
ALGORITHM Fit_PDDP_Mahalanobis(M, max_depth=7, k=6, lambda=1e-7)
  // Input: memory_bank M (N x d) — tanpa menyentuh data test/label
  1. global_mean <- mean(M);  X <- M - global_mean
  2. P <- top-k eigenvectors dari Cov(sample(X))          // Basis routing PCA-6 (d x k)
  3. R <- X @ P                                           // Proyeksi routing (N x k)
  4. root <- BuildNode(indices={0..N-1}, depth=0):
       IF depth >= max_depth OR |indices| <= min_leaf_size:
           Hitung mean lokal mu_c dan Cov_c = Cov(X[indices]) + lambda * I
           Hitung whitening W_c = Cov_c^(-1/2) dan offset b_c = (global_mean + mu_c) @ W_c
           RETURN Leaf(b_c, W_c)
       w <- eigenvector utama dari Cov(sample(R[indices])) // Arah PC1 lokal (k x k)
       proj <- R[indices] @ w;  thresh <- median(proj)     // Divide (Boley, 1998)
       RETURN Node(w, thresh, BuildNode(proj <= thresh, depth+1), BuildNode(proj > thresh, depth+1))
  5. Untuk setiap leaf c, simpan p=2 leaf tetangga terdekat berdasarkan centroid di ruang R.

ALGORITHM Predict_Scores(X_test, p=2, c_top=0.15)
  1. R_test <- X_test @ P - (global_mean @ P)             // O(M * d * k)
  2. leaf_ids <- TraverseBatch(root, R_test)              // O(M * L * k) — bebas N
  3. scores[i] <- || X_test[i] @ W_{leaf[i]} - b_{leaf[i]} ||_2   // Local Mahalanobis
  4. cand <- ArgPartitionTop(scores, top c_top * M)       // O(M) — Cascade Probing
  5. FOR nb IN 1..p:
       scores[cand] <- min(scores[cand], LocalMahalanobis(X_test[cand], neighbor[leaf[cand], nb]))
  6. RETURN scores
```

### 2.2 Analisis Kompleksitas Teoritis (Big-O)

| Metode | Kompleksitas Build (*Training*) | Kompleksitas Query (*Testing*) | Ketergantungan Query thd $N$ |
| :--- | :--- | :--- | :--- |
| **Baseline 1-NN (`main.py` / Fair)** | $O(1)$ | $O(M \cdot N \cdot d)$ | **Linear** terhadap $N$ |
| **v1: Bisecting 2-Means + Local Maha** | $O(N \cdot L \cdot I \cdot d + N \cdot d^2)$ ($I=6$) | $O(M \cdot L \cdot d + 3 M \cdot d^2)$ | Konstan $O(1)$ |
| **Solusi Utama: PDDP-Full (`solution.py`)** | $O(N \cdot L \cdot k + N \cdot d^2)$ ($k=6$) | $O(M \cdot L \cdot k + 1{,}3 M \cdot d^2)$ | **Konstan $O(1)$** |
| **Varian: Coreset-PDDP 64k** | $O(N_{\text{sub}} \cdot L \cdot k + N_{\text{sub}} \cdot d^2)$ | $O(M \cdot L \cdot k + 1{,}3 M \cdot d^2)$ | **Konstan $O(1)$** |

---

## 3. Metodologi Pengujian Adil (CPU vs CPU)

Sesuai ketentuan tugas (*"yang dibandingkan adalah kecepatan algoritmanya, jadi kalau solusi diselesaikan dengan GPU maka KNN juga harus menggunakan GPU"*), **seluruh eksperimen (baseline maupun solusi) dijalankan pada satu mesin dan perangkat keras CPU yang persis sama**:
- **Lingkungan Pengujian:** Homeserver VM `t3code` — Intel Core i7-9700T (4 vCPU, CPU-only), RAM 7,8 GiB, Python 3.12.3, NumPy & scikit-learn.
- **Data Pengujian:** 100% penuh (`337.500` train, `900.000` test, **tanpa sampling**) untuk semua metode pada tabel perbandingan utama.
- **Metrik Evaluasi:** Konsisten 100% dengan `main.py`, yaitu **ROC-AUC**, **PR-AUC**, **F1@TNR95**, dan **Accuracy@TNR95** (threshold dipilih pada $\text{FPR} \le 0{,}05$).

---

## 4. Hasil Eksperimen & Analisis Perbandingan

### 4.1 Perbandingan Utama: Waktu & Performa (Full 900.000 Data Test, CPU `t3code`)

| Metode | Build + Inf = **Total Waktu** | Speedup vs Fair 1-NN | Speedup vs `main.py` | ROC-AUC | PR-AUC | F1@TNR95 | Acc@TNR95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline `main.py` Asli** (`axis=0`) | **23.613,56 dtk** (6,56 jam) | — | 1,0x | 0,7186 | 0,2382 | 0,3242 | 0,9051 |
| **Baseline Fair Vectorized Exact 1-NN** (`axis=1`) | **1.195,04 dtk** (19,92 mnt) | 1,0x | 19,8x | 0,8413 | 0,5426 | 0,5221 | 0,9239 |
| *Ablation 1:* Global PCA-Mahalanobis (RX-PCA) | 0,06 + 0,09 = **0,15 dtk** | 7.967x | 157.424x | 0,8319 | 0,5390 | 0,5252 | 0,9242 |
| *Ablation 2:* Bisecting 2-Means + Local 1-NN | 4,42 + 7,09 = **11,51 dtk** | 103,8x | 2.052x | 0,8412 | 0,5500 | 0,5238 | 0,9241 |
| *Ablation 3:* Bisecting 2-Means + Local Maha (v1) | 2,73 + 2,22 = **4,96 dtk** | 240,9x | 4.761x | 0,8423 | **0,6026** | **0,5556** | **0,9276** |
| **Solusi Utama: PDDP-Full (100% Train, 128 leaf)** | 0,29 + 0,42 = **0,71 dtk** | **1.683x** | **33.259x** | **0,8416** | **0,5996** | **0,5519** | **0,9272** |
| **Varian Tercepat: Coreset-PDDP 64k (64 leaf)** | 0,07 + 0,37 = **0,45 dtk** | **2.656x** | **52.475x** | **0,8426** | **0,6014** | **0,5527** | **0,9273** |

**Analisis Hasil Utama:**
1. **Speedup Algoritmik Murni Sub-Detik:** Menggunakan 100% data `memory_bank` dan 100% data test, **PDDP-Full** menyelesaikan seluruh proses dalam **0,71 detik** — **1.683x lebih cepat** daripada Fair Vectorized Exact 1-NN (`19,92 menit`) dan **33.259x lebih cepat** daripada `main.py` asli (`6,56 jam`). Dengan *coreset* 64k, waktu turun menjadi **0,45 detik** (**2.656x** vs Fair 1-NN, **52.475x** vs `main.py`).
2. **Keunggulan Performa Deteksi:** Tidak hanya lebih cepat, PDDP-Full dan Coreset-PDDP 64k **mengungguli Exact 1-NN di seluruh metrik** — terutama **PR-AUC naik +0,057 hingga +0,059** (`0,5426` → `0,5996` / `0,6014`) dan **F1@TNR95 naik +0,030** (`0,5221` → `0,5519` / `0,5527`). Pada confusion matrix PDDP-Full (`TNR = 95%`), diperoleh `TP = 40.355`, `FP = 41.795`, `FN = 23.743`, `TN = 794.107`.
3. **Bukti Ablation Study:** Model global tunggal (*Global PCA-Mahalanobis*, `0,15s`) memang sangat cepat tetapi PR-AUC turun ke `0,5390` karena distribusi normal bersifat multi-modal. Partisi hierarkis PDDP mengangkat PR-AUC ke `0,5996` sekaligus mempertahankan waktu eksekusi **< 1 detik**.

---

### 4.2 Analisis Algoritma Empiris (Scaling Ukuran Data Train $N$)

Untuk memverifikasi kompleksitas teoritis secara empiris, ukuran `memory_bank` divariasikan pada $N \in \{20\text{k}, 50\text{k}, 100\text{k}, 200\text{k}, 337{,}5\text{k}\}$ sementara data test tetap penuh ($M = 900.000$):

| $N$ (train) | Fair Exact 1-NN (est 900k) | PDDP-Full Build | PDDP-Full Inference (900k) | PDDP-Full Total | Algorithmic Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20.000 | 50,8 dtk | 0,06 dtk | **0,42 dtk** | 0,48 dtk | 106,5x |
| 50.000 | 125,4 dtk | 0,08 dtk | **0,42 dtk** | 0,50 dtk | 248,8x |
| 100.000 | 246,9 dtk | 0,11 dtk | **0,42 dtk** | 0,54 dtk | 460,9x |
| 200.000 | 497,1 dtk | 0,17 dtk | **0,43 dtk** | 0,60 dtk | 822,8x |
| 337.500 | 856,0 dtk | 0,27 dtk | **0,41 dtk** | 0,67 dtk | **1.273,6x** |

Terlihat jelas secara empiris:
- Waktu **Fair Exact 1-NN** bertumbuh **linear $O(N)$** seiring bertambahnya $N$ (naik ~16,8x saat $N$ naik 16,875x).
- Waktu **inference PDDP-Full** untuk 900.000 titik tetap **konstan di `0,41–0,43 detik`** pada seluruh skala $N$, membuktikan bahwa kompleksitas query benar-benar **independen terhadap $N$**.

---

### 4.3 Visualisasi Hasil

#### Grafik Empirical Scaling & Speedup
![Empirical Scaling](outputs_t3code/empirical_scaling.png)

#### Kurva ROC dan Precision-Recall (Full 900.000 Data Test)
![ROC dan PR Curves](outputs_t3code/roc_pr_curves.png)

#### Perbandingan Mask Prediksi (Ground Truth vs PDDP-Full vs Coreset-PDDP)
![Perbandingan Mask](outputs_t3code/comparison_mask.png)

---

## 5. Kesimpulan

1. Paradigma **Divide and Conquer** melalui *Principal Direction Divisive Partitioning (PDDP)* yang dipadukan dengan *Low-Dimensional PCA-6 Routing*, *Local Mahalanobis*, dan *Cascade Boundary Probing* berhasil memecahkan bottleneck komputasi deteksi anomali pada dataset `our_AgriFood` ($N=337.500$, $M=900.000$) hingga **di bawah 1 detik (`0,71 detik` full data, `0,45 detik` dengan coreset 64k)** pada CPU tanpa GPU.
2. Secara adil (CPU-vs-CPU pada mesin yang sama), solusi utama menghasilkan speedup algoritmik sebesar **1.683x** terhadap Fair Vectorized Exact 1-NN (`19,92 menit`) dan **33.259x** terhadap implementasi baseline `main.py` (`6,56 jam`).
3. Seluruh metrik kualitas deteksi (**ROC-AUC `0,8416`**, **PR-AUC `0,5996`**, **F1@TNR95 `0,5519`**, **Acc@TNR95 `0,9272`**) mengungguli baseline Exact 1-NN maupun `main.py` asli.

---

## 6. Daftar Pustaka

1. Boley, D. (1998). *Principal Direction Divisive Partitioning*. Data Mining and Knowledge Discovery, 2(4), 325–344. https://doi.org/10.1023/A:1009740529316
2. Carlotto, M. J. (2005). *A Cluster-Based Approach for Detecting Man-Made Objects and Changes in Imagery*. IEEE Transactions on Geoscience and Remote Sensing, 43(2), 374–387.
3. Dasgupta, S., & Freund, Y. (2008). *Random Projection Trees and Low Dimensional Manifolds*. Proceedings of the 40th Annual ACM Symposium on Theory of Computing (STOC), 537–546.
4. Muja, M., & Lowe, D. G. (2014). *Scalable Nearest Neighbor Algorithms for High Dimensional Data*. IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 36(11), 2227–2240.
5. Defard, T., Setkov, A., Loesch, A., & Audigier, R. (2020). *PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization*. ICPR Workshop on Industrial Machine Learning (arXiv:2011.08785).
6. Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T., & Gehler, P. (2022). *Towards Total Recall in Industrial Anomaly Detection (PatchCore)*. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 14318–14328.
7. Bilal, M., & Hanif, M. S. (2025). *Fast Anomaly Detection for Vision-Based Industrial Inspection Using Cascades of Null Subspace PCA Detectors*. Sensors, 25.
