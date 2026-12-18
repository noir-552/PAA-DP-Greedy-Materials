# Deteksi Anomali Sub-Detik Menggunakan *Principal Direction Divisive Partitioning*, *Low-Dimensional PCA Routing*, *Local Mahalanobis*, dan *Cascade Boundary Probing*

**`[Nama Anggota 1]`** (`[NIM 1]`) — Program Studi `[Nama Prodi]`, `[Nama Universitas]`  
**`[Nama Anggota 2]`** (`[NIM 2]`) — Program Studi `[Nama Prodi]`, `[Nama Universitas]`

---

***Abstrak*—Deteksi anomali *one-class* berbasis *memory bank* dengan algoritma *brute-force* 1-*Nearest Neighbor* (1-NN) memiliki kompleksitas komputasi $O(M \cdot N \cdot d)$ yang tidak skalabel untuk data berdimensi menengah dan berukuran besar. Pada dataset `our_AgriFood` ($N = 337.500$ data latih normal, $M = 900.000$ data uji, $d = 32$ fitur), implementasi baseline `main.py` membutuhkan waktu eksekusi 6,56 jam (23.613,56 detik), sedangkan implementasi *exact* 1-NN CPU yang telah divektorisasi secara adil masih memerlukan 19,92 menit (1.195,04 detik). Makalah ini mengusulkan kerangka deteksi anomali sub-detik berbasis paradigma *Divide and Conquer* yang menggabungkan *Principal Direction Divisive Partitioning* (PDDP), *low-dimensional* PCA-6 *routing*, pemodelan *Local Mahalanobis*, serta *Cascade Boundary Probing*. Selain itu, dievaluasi varian *Coreset-PDDP* (64k sampel latih) untuk menekan biaya konstruksi indeks. Pengujian adil CPU-vs-CPU pada mesin yang identik membuktikan bahwa solusi utama PDDP-Full (menggunakan 100% data latih dan 100% data uji) mengeksekusi seluruh proses hanya dalam 0,71 detik — menghasilkan *speedup* 1.683× terhadap Fair Exact 1-NN dan 33.259× terhadap `main.py` — sekaligus melampaui akurasi Exact 1-NN pada seluruh metrik evaluasi (ROC-AUC 0,8416 vs 0,8413; PR-AUC 0,5996 vs 0,5426; F1@TNR95 0,5519 vs 0,5221; Acc@TNR95 0,9272 vs 0,9239). Varian Coreset-PDDP 64k menekan total waktu lebih lanjut hingga 0,45 detik (*speedup* 2.656× vs Fair 1-NN) dengan ROC-AUC tertinggi sebesar 0,8426.**

***Kata Kunci*—Deteksi anomali, *Divide and Conquer*, *Principal Direction Divisive Partitioning* (PDDP), *Local Mahalanobis*, *Cascade Boundary Probing*, analisis algoritma empiris.**

---

## I. PENDAHULUAN

Deteksi anomali *unsupervised* (*one-class anomaly detection*) merupakan permasalahan fundamental dalam inspeksi visual industri, pertanian presisi, dan penginderaan jauh. Pada skenario ini, sistem hanya menerima representasi fitur dari data normal (*in-distribution*) tanpa label anomali pada tahap pelatihan, lalu dituntut mengidentifikasi pola menyimpang (*out-of-distribution*) pada tahap pengujian secara akurat dan cepat [1], [2].

Pendekatan non-parametrik berbasis *memory bank* dengan pencarian tetangga terdekat (*k-Nearest Neighbor*, $k$-NN) sangat populer karena sederhana dan tidak memerlukan pelatihan berbasis gradien. Namun, pencarian *exact* 1-NN secara *brute-force* memiliki kompleksitas waktu $O(M \cdot N \cdot d)$, di mana $N$ adalah jumlah vektor referensi pada `memory_bank`, $M$ adalah jumlah vektor uji, dan $d$ adalah dimensi fitur. Pada dataset `our_AgriFood` ($N = 337.500$, $M = 900.000$, $d = 32$), jumlah operasi dasar mencapai $\approx 9{,}72 \times 10^{12}$ operasi. Pada perangkat keras CPU, implementasi baseline `main.py` membutuhkan waktu 6,56 jam, sehingga tidak praktis untuk aplikasi dunia nyata.

Penelitian ini menerapkan paradigma **Divide and Conquer** (serta ekstensi *coreset*) dalam mata kuliah Perancangan dan Analisis Algoritma (PAA) untuk menurunkan kompleksitas pengujian dari linear terhadap $N$ menjadi konstan $O(1)$ terhadap $N$ tanpa menggunakan akselerasi GPU. Kontribusi utama laporan ini meliputi:
1. Analisis bottleneck komputasi, temuan bug `axis=0` pada baseline `main.py`, serta perumusan pembanding *Fair Vectorized Exact 1-NN* (CPU-vs-CPU) secara penuh pada 900.000 data uji.
2. Desain algoritma **FastPDDP-Mahalanobis** yang memadukan PDDP [3], *low-dimensional* PCA-6 *routing* [4], *Local Mahalanobis whitening* [2], [5], dan *Cascade Boundary Probing* [6], [7] hingga menembus waktu eksekusi **di bawah 1 detik (`0,71` detik full data; `0,45` detik dengan coreset 64k)**.
3. Validasi kompleksitas teoritis dan empiris (*scaling* terhadap $N$) serta *ablation study* lengkap pada mesin yang identik.

---

## II. TINJAUAN PUSTAKA

Metode deteksi anomali berbasis *memory bank* modern dipopulerkan oleh **PatchCore** (Roth dkk., 2022) [1], yang menyimpan fitur *patch* normal dan mereduksi redundansi *memory bank* melalui *greedy coreset subsampling*. Sementara itu, **PaDiM** (Defard dkk., 2020) [2] dan **CBAD** (*Cluster-Based Anomaly Detection*, Carlotto, 2005) [5] menunjukkan bahwa pemodelan distribusi normal menggunakan parameter Gaussian lokal $(\mu_c, \Sigma_c)$ dengan jarak Mahalanobis mampu menghilangkan kebutuhan memindai seluruh vektor latih mentah sekaligus lebih sensitif terhadap korelasi antar fitur.

Untuk mempercepat pengindeksan ruang fitur berdimensi menengah hingga tinggi, **Boley (1998)** [3] memperkenalkan *Principal Direction Divisive Partitioning* (PDDP) — algoritma *hierarchical divisive clustering* berparadigma *Divide and Conquer* yang membelah klaster secara rekursif berdasarkan proyeksi komponen utama pertama (PC1) tanpa iterasi *k-means*. **Dasgupta dan Freund (2008)** [4] membuktikan secara teoritis bahwa pohon proyeksi mampu beradaptasi pada *manifold* berdimensi intrinsik rendah. Pada sisi pencarian, **Muja dan Lowe (2014)** [6] merumuskan struktur pohon hierarkis dengan penelusuran batas klaster (*boundary-aware search*), sedangkan **Bilal dan Hanif (2025)** [7] menunjukkan efektivitas arsitektur *cascade* berbasis subruang PCA untuk deteksi anomali visual berkecepatan tinggi.

---

## III. FORMULASI MASALAH DAN ANALISIS BASELINE

### A. Karakteristik Dataset (`PAA.zip`)
Seluruh eksperimen hanya menggunakan tiga berkas `.npy` murni dari `PAA.zip` (Tabel I). Sesuai aturan tugas, `features_test` dan `AgriFood_labels.npy` tidak pernah digunakan pada tahap *training/build*.

**TABEL I. RINGKASAN STRUKTUR DATASET `our_AgriFood`**

| Berkas (`.npy`) | Ukuran | Peran |
| :--- | :--- | :--- |
| `our_AgriFood_memory_bank.npy` | $337.500 \times 32$ | Data latih normal (*in-distribution*, tanpa label) |
| `our_AgriFoodall_features.npy` | $900.000 \times 32$ | Data uji ($1000 \times 900$ piksel/sampel) |
| `AgriFood_labels.npy` | $1000 \times 900$ | Label evaluasi (`0`: normal, `1`: anomali) |

Analisis spektral pada `our_AgriFood_memory_bank.npy` mengungkap dua properti kunci: (1) **dimensi intrinsik sangat rendah**, di mana 2 komponen PCA pertama menjelaskan **93,39%** variansi dan 4 komponen pertama menjelaskan **98,54%** variansi; serta (2) **anomali kuat pada arah variansi kecil**, sehingga metrik Euclidean standar yang memboboti seluruh dimensi secara seragam menjadi kurang optimal dibanding metrik Mahalanobis.

### B. Analisis Bottleneck dan Temuan Bug pada `main.py`
Baseline `main.py` menjalankan loop Python 900.000 iterasi dengan alokasi array temporer `(337500, 32)` (~43 MB per iterasi; total $\approx 38{,}8$ TB alokasi memori) dan 900.000 operasi `print`, menghasilkan waktu eksekusi riil **23.613,56 detik (6,56 jam)** pada CPU server. Selain itu, ditemukan bug pada baris 38 `main.py`: `np.linalg.norm(memory_bank - features_test[i], axis=0)` menghitung norm per fitur (32 nilai) alih-alih jarak ke 337.500 sampel latih (`axis=1`), menyebabkan ROC-AUC `main.py` asli hanya `0,7186` (PR-AUC `0,2382`).

### C. Perumusan Fair Baseline (CPU-vs-CPU)
Agar perbandingan kecepatan mencerminkan **perbedaan algoritmik murni** dan bukan sekadar efek vektorisasi loop Python, kami juga mengimplementasikan **Fair Vectorized Exact 1-NN** (`axis=1`, *batched matrix multiplication* pada CPU yang sama, tanpa GPU) dan menjalankannya penuh pada 900.000 data uji. Baseline adil ini membutuhkan waktu **1.195,04 detik (19,92 menit)** dengan ROC-AUC `0,8413` dan PR-AUC `0,5426`.

---

## IV. METODE YANG DIUSULKAN: FAST PDDP-MAHALANOBIS

Kami merancang arsitektur **FastPDDP-Mahalanobis** (`PAA/solution.py`) yang memetakan *memory bank* non-parametrik menjadi model *piecewise-Gaussian* berbasis pohon biner hierarkis melalui empat komponen terintegrasi.

### A. Proyeksi Routing Berdimensi Rendah (PCA-6)
Pada tahap `fit()`, seluruh matriks `memory_bank` dipusatkan terhadap mean global $\bar{\mu}$. Dari sampel kovariansi global (16.384 titik), diambil $k = 6$ vektor eigen teratas $P \in \mathbb{R}^{32 \times 6}$ [4]. Data latih diproyeksikan menjadi $R = X P \in \mathbb{R}^{N \times 6}$ khusus untuk navigasi pohon, memangkas biaya proyeksi dan *memory bandwidth* lebih dari 5× tanpa membuang 32 fitur asli saat perhitungan skor anomali.

### B. Partisi Rekursif Top-Down PDDP (Divide & Conquer)
Pohon biner dibangun secara rekursif (*Divide*) mulai dari *root* hingga kedalaman `max_depth` ($L = 7$, menghasilkan 128 *leaf*) atau ukuran node $\le 128$ [3]:
1. Pada setiap node internal, dihitung arah variansi utama lokal $w \in \mathbb{R}^6$ (PC1) dari matriks kovariansi kecil $6 \times 6$ pada sampel hingga 1.024 titik.
2. Titik diproyeksikan ke skalar $z = R_{\text{node}} w$ dan dipotong tepat pada nilai median $\tau = \text{median}(z)$ menjadi partisi kiri ($z \le \tau$) dan kanan ($z > \tau$).

Berbeda dengan *Bisecting 2-Means* yang memerlukan iterasi berulang pada 32 fitur, PDDP hanya membutuhkan satu proyeksi linier pada 6 fitur, sehingga memangkas waktu *build* hampir 10×.

### C. Pemodelan Local Mahalanobis Whitening per Leaf
Pada setiap *leaf* $c$, distribusi data normal lokal diringkas menjadi mean $\mu_c \in \mathbb{R}^{32}$ dan kovariansi terregularisasi $\Sigma_c = \text{Cov}(X_c) + \lambda I$ ($\lambda = 10^{-7}$) [2], [5]. Melalui dekomposisi eigen $\Sigma_c = Q_c \Lambda_c Q_c^T$, disimpan matriks *whitening* $W_c = Q_c \Lambda_c^{-1/2}$ dan vektor offset terproyeksi $b_c = (\bar{\mu} + \mu_c) W_c$. Saat pengujian, jarak Mahalanobis lokal dihitung langsung sebagai:

$$s_c(x) = \sqrt{(x - \mu_c^{\text{raw}})^T \Sigma_c^{-1} (x - \mu_c^{\text{raw}})} = \| x W_c - b_c \|_2$$

Formulasi ini menghindari alokasi array temporer `x - mu` sebesar 115 MB untuk 900.000 data uji dan memanfaatkan operasi GEMM BLAS secara optimal.

### D. Cascade Boundary Probing dan Varian Coreset-PDDP
Titik normal di dekat hyperplane pemisah berisiko mendapat skor tinggi (*false positive*). Pengecekan ke $p = 2$ *leaf* tetangga terdekat menurunkan skornya melalui $s'(x) = \min(s_c(x), s_{\text{nb1}}(x), s_{\text{nb2}}(x))$ [6]. Namun, titik yang skor awalnya sudah rendah pasti normal dan tidak perlu diperiksa ulang. Oleh karena itu, diterapkan **Cascade Boundary Probing** [7]: menggunakan `np.argpartition` berbiaya $O(M)$, pengecekan 2 *leaf* tetangga hanya dijalankan pada **top-15% kandidat skor tertinggi**, menghemat **85%** komputasi probing tanpa menurunkan akurasi.

Sebagai varian optimasi tambahan, **Coreset-PDDP 64k** menerapkan *subsampling coreset* sebesar $N_{\text{sub}} = 65.536$ (~19,4% `memory_bank`, terinspirasi [1]) sebelum tahap *build* dengan kedalaman $L = 6$ (64 *leaf*).

### E. Pseudocode dan Analisis Kompleksitas Teoritis

```text
ALGORITHM Fit_PDDP_Mahalanobis(M, L=7, k=6, lambda=1e-7)
  1. global_mean <- mean(M);  X <- M - global_mean
  2. P <- top-k eigenvectors(Cov(sample(X, 16384)))      // PCA-6 basis (d x k)
  3. R <- X @ P                                          // Routing space (N x k)
  4. root <- BuildNode(idx={0..N-1}, depth=0):
       IF depth >= L OR |idx| <= 128:
           mu_c <- mean(X[idx]);  Cov_c <- Cov(X[idx]) + lambda * I
           W_c <- Cov_c^(-1/2);   b_c <- (global_mean + mu_c) @ W_c
           RETURN Leaf(b_c, W_c)
       w <- PC1(Cov(sample(R[idx], 1024)))               // PDDP 6x6 split [3]
       proj <- R[idx] @ w;  tau <- median(proj)
       RETURN Node(w, tau, BuildNode(proj<=tau, depth+1), BuildNode(proj>tau, depth+1))
  5. Precompute p=2 leaf tetangga terdekat per leaf pada ruang R.

ALGORITHM Predict_Scores(X_test, p=2, c_top=0.15)
  1. R_test <- X_test @ P - (global_mean @ P)            // O(M * d * k)
  2. leaf_ids <- TraverseBatch(root, R_test)             // O(M * L * k)
  3. scores[i] <- || X_test[i] @ W_{leaf[i]} - b_{leaf[i]} ||_2
  4. cand <- ArgPartitionTop(scores, top c_top * M)      // O(M) Cascade [7]
  5. FOR j = 1..p:
       scores[cand] <- min(scores[cand], LocalMaha(X_test[cand], nb[leaf[cand], j]))
  6. RETURN scores
```

**TABEL II. PERBANDINGAN KOMPLEKSITAS TEORITIS (BIG-O)**

| Metode | Kompleksitas Build | Kompleksitas Query ($M$ uji) | Skala Query thd $N$ |
| :--- | :--- | :--- | :--- |
| Baseline 1-NN (`main.py` / Fair) | $O(1)$ | $O(M \cdot N \cdot d)$ | Linear $O(N)$ |
| v1: Bisecting 2-Means + Maha | $O(N L I d + N d^2)$ | $O(M L d + 3 M d^2)$ | Konstan $O(1)$ |
| **PDDP-Full (Solusi Utama)** | $O(N L k + N d^2)$ | $O(M L k + 1{,}3 M d^2)$ | **Konstan $O(1)$** |
| **Coreset-PDDP 64k (Varian)** | $O(N_{\text{sub}} L k + N_{\text{sub}} d^2)$ | $O(M L k + 1{,}3 M d^2)$ | **Konstan $O(1)$** |

---

## V. HASIL DAN ANALISIS EKSPERIMEN

### A. Lingkungan dan Protokol Pengujian Adil
Seluruh metode (baseline dan solusi) dijalankan pada perangkat keras CPU yang sama tanpa GPU: **Homeserver VM `t3code`** (Intel Core i7-9700T, 4 vCPU, RAM 7,8 GiB, Python 3.12.3, NumPy & scikit-learn). Evaluasi pada Tabel III dilakukan penuh pada **100% data uji (`900.000` sampel, tanpa sampling)** dengan metrik identik `main.py`: ROC-AUC, PR-AUC, F1@TNR95, dan Acc@TNR95 ($\text{FPR} \le 0{,}05$).

### B. Perbandingan Utama dan Ablation Study

**TABEL III. PERBANDINGAN PERFORMA DAN WAKTU EKSEKUSI (FULL 900.000 DATA UJI, CPU `t3code`)**

| Metode | Build + Inf = **Total** | vs Fair 1-NN | vs `main.py` | ROC-AUC | PR-AUC | F1@95 | Acc@95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline `main.py` Asli (`axis=0`) | **23.613,56s** (6,56 jam) | — | 1,0× | 0,7186 | 0,2382 | 0,3242 | 0,9051 |
| Fair Vectorized Exact 1-NN (`axis=1`) | **1.195,04s** (19,92 mnt) | 1,0× | 19,8× | 0,8413 | 0,5426 | 0,5221 | 0,9239 |
| *Ablation 1:* Global PCA-Mahalanobis | 0,06 + 0,09 = **0,15s** | 7.967× | 157.424× | 0,8319 | 0,5390 | 0,5252 | 0,9242 |
| *Ablation 2:* Bisecting + Local 1-NN | 4,42 + 7,09 = **11,51s** | 103,8× | 2.052× | 0,8412 | 0,5500 | 0,5238 | 0,9241 |
| *Ablation 3:* Bisecting + Maha (v1) | 2,73 + 2,22 = **4,96s** | 240,9× | 4.761× | 0,8423 | **0,6026** | **0,5556** | **0,9276** |
| **PDDP-Full (Utama, 100% Train)** | 0,29 + 0,42 = **0,71s** | **1.683×** | **33.259×** | **0,8416** | **0,5996** | **0,5519** | **0,9272** |
| **Coreset-PDDP 64k (Varian)** | 0,07 + 0,37 = **0,45s** | **2.656×** | **52.475×** | **0,8426** | **0,6014** | **0,5527** | **0,9273** |

Berdasarkan Tabel III, **PDDP-Full** menyelesaikan pemodelan seluruh 337.500 data latih dan inferensi 900.000 data uji hanya dalam **0,71 detik** (*speedup* **1.683×** terhadap Fair Exact 1-NN dan **33.259×** terhadap `main.py`). Dibandingkan v1 (*Bisecting 2-Means*, 4,96 detik), gabungan PDDP + PCA-6 *routing* + *Cascade Probing* mempercepat eksekusi **7,0×** dengan akurasi yang tetap setara. Secara kualitas deteksi, PDDP-Full mengungguli Exact 1-NN pada seluruh metrik — terutama lonjakan **PR-AUC sebesar +0,057** (`0,5426` → `0,5996`) dan **F1@TNR95 sebesar +0,030** (`0,5221` → `0,5519`), dengan *confusion matrix* pada TNR=95%: `TP = 40.355`, `FP = 41.795`, `FN = 23.743`, `TN = 794.107`. Varian **Coreset-PDDP 64k** mencapai waktu tercepat **0,45 detik** (*speedup* **2.656×**) sekaligus **ROC-AUC tertinggi (`0,8426`)**.

### C. Analisis Algoritma Empiris (Scaling terhadap $N$)
Untuk memverifikasi kompleksitas secara empiris, ukuran `memory_bank` divariasikan pada $N \in \{20\text{k}, 50\text{k}, 100\text{k}, 200\text{k}, 337{,}5\text{k}\}$ dengan data uji penuh $M = 900.000$ (Tabel IV dan Gbr. 1).

**TABEL IV. EMPIRICAL SCALING UKURAN DATA LATIH $N$ VS WAKTU EKSEKUSI 900.000 DATA UJI**

| $N$ (Train) | Fair 1-NN (est) | PDDP Build | PDDP Inf (900k) | PDDP Total | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20.000 | 50,8 dtk | 0,06 dtk | **0,42 dtk** | 0,48 dtk | 106,5× |
| 50.000 | 125,4 dtk | 0,08 dtk | **0,42 dtk** | 0,50 dtk | 248,8× |
| 100.000 | 246,9 dtk | 0,11 dtk | **0,42 dtk** | 0,54 dtk | 460,9× |
| 200.000 | 497,1 dtk | 0,17 dtk | **0,43 dtk** | 0,60 dtk | 822,8× |
| 337.500 | 856,0 dtk | 0,27 dtk | **0,41 dtk** | 0,67 dtk | **1.273,6×** |

Hasil empiris mengonfirmasi analisis Big-O: waktu Fair Exact 1-NN meningkat secara linear terhadap $N$, sedangkan waktu inferensi PDDP-Full untuk 900.000 titik tetap **konstan pada `0,41–0,43` detik** di seluruh skala $N$.

### D. Evaluasi Visual (Kurva ROC/PR dan Mask Prediksi)

![Gbr. 1. Empirical Scaling](outputs_t3code/empirical_scaling.png)  
*Gbr. 1. Grafik empirical time complexity scaling (skala log) dan algorithmic speedup PDDP-Full terhadap Fair Exact 1-NN pada CPU `t3code`.*

![Gbr. 2. Kurva ROC dan PR](outputs_t3code/roc_pr_curves.png)  
*Gbr. 2. Perbandingan kurva ROC dan Precision-Recall pada seluruh 900.000 data uji (PDDP-Full vs Coreset-PDDP 64k vs Fair Exact 1-NN).*

![Gbr. 3. Perbandingan Mask](outputs_t3code/comparison_mask.png)  
*Gbr. 3. Perbandingan visual mask prediksi anomali ($1000 \times 900$, TNR=95%): Ground Truth, PDDP-Full, dan Coreset-PDDP 64k.*

---

## VI. KESIMPULAN

Penerapan paradigma **Divide and Conquer** melalui **FastPDDP-Mahalanobis** (PDDP + PCA-6 *routing* + *Local Mahalanobis whitening* + *Cascade Boundary Probing*) berhasil menyelesaikan permasalahan deteksi anomali pada dataset `our_AgriFood` ($N=337.500$, $M=900.000$) secara sub-detik pada CPU tanpa GPU. Solusi utama **PDDP-Full** (100% data latih dan uji) mencapai waktu **0,71 detik** (*speedup* **1.683×** terhadap Fair Exact 1-NN dan **33.259×** terhadap `main.py`) dengan peningkatan performa di seluruh metrik (ROC-AUC `0,8416`, PR-AUC `0,5996`, F1@TNR95 `0,5519`, Acc@TNR95 `0,9272`), sementara varian **Coreset-PDDP 64k** mencapai **0,45 detik** dengan ROC-AUC tertinggi `0,8426`. Analisis empiris memvalidasi bahwa kompleksitas inferensi bersifat konstan $O(1)$ terhadap ukuran *memory bank* $N$.

---

## DAFTAR PUSTAKA

[1] K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, and P. Gehler, "Towards Total Recall in Industrial Anomaly Detection," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2022, pp. 14318–14328.  
[2] T. Defard, A. Setkov, A. Loesch, and R. Audigier, "PaDiM: A Patch Distribution Modeling Framework for Anomaly Detection and Localization," in *Proc. ICPR Workshop Ind. Mach. Learn.*, 2020, arXiv:2011.08785.  
[3] D. Boley, "Principal Direction Divisive Partitioning," *Data Mining and Knowledge Discovery*, vol. 2, no. 4, pp. 325–344, 1998.  
[4] S. Dasgupta and Y. Freund, "Random Projection Trees and Low Dimensional Manifolds," in *Proc. 40th Annu. ACM Symp. Theory Comput. (STOC)*, 2008, pp. 537–546.  
[5] M. J. Carlotto, "A Cluster-Based Approach for Detecting Man-Made Objects and Changes in Imagery," *IEEE Trans. Geosci. Remote Sens.*, vol. 43, no. 2, pp. 374–387, Feb. 2005.  
[6] M. Muja and D. G. Lowe, "Scalable Nearest Neighbor Algorithms for High Dimensional Data," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 36, no. 11, pp. 2227–2240, Nov. 2014.  
[7] M. Bilal and M. S. Hanif, "Fast Anomaly Detection for Vision-Based Industrial Inspection Using Cascades of Null Subspace PCA Detectors," *Sensors*, vol. 25, 2025.
