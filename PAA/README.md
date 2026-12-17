# Tugas 1 PAA — Sub-Second Anomaly Detection (`our_AgriFood`)

Solusi **Divide & Conquer** berbasis **Principal Direction Divisive Partitioning (PDDP)** + **Low-Dimensional PCA-6 Routing** + **Local Mahalanobis** + **Cascade Boundary Probing** (100% pure menggunakan 3 berkas `.npy` dari `PAA.zip`).

## Hasil Lengkap (Full 900.000 Data Test, CPU-vs-CPU di Homeserver `t3code`)

| Metode | Total Waktu | Speedup vs Fair 1-NN | Speedup vs `main.py` | ROC-AUC | PR-AUC | F1@TNR95 | Acc@TNR95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline `main.py` Asli (`axis=0`) | 23.613,56s (6,56 jam) | — | 1,0x | 0,7186 | 0,2382 | 0,3242 | 0,9051 |
| Baseline Fair Vectorized Exact 1-NN | 1.195,04s (19,92 mnt) | 1,0x | 19,8x | 0,8413 | 0,5426 | 0,5221 | 0,9239 |
| v1: Bisecting 2-Means + Local Maha | 4,96s | 240,9x | 4.761x | 0,8423 | 0,6026 | 0,5556 | 0,9276 |
| **Solusi Utama: PDDP-Full (100% Train)** | **0,71s** (0,29s + 0,42s) | **1.683x** | **33.259x** | **0,8416** | **0,5996** | **0,5519** | **0,9272** |
| **Varian Tercepat: Coreset-PDDP 64k** | **0,45s** (0,07s + 0,37s) | **2.656x** | **52.475x** | **0,8426** | **0,6014** | **0,5527** | **0,9273** |

## Berkas Utama
- `solution.py` — kode solusi utama (`PDDP-Full` + `Coreset-PDDP 64k` + empirical scaling + visualisasi)
- `LAPORAN_TUGAS_1.md` & `Laporan_Tugas_1_PAA.docx` — laporan lengkap siap kumpul (tinggal isi Nama & NIM)
- `main.py` — baseline asli dari `PAA.zip` (utuh)
- `run_full_baseline_1nn.py` — baseline Fair Vectorized Exact 1-NN full 900.000 data
- `benchmark_subsecond.py` — skrip perbandingan ablation metode sub-detik
- `outputs_t3code/` — seluruh log, JSON, kurva ROC/PR, grafik scaling, dan mask hasil uji penuh di `t3code`

## Unduh Dataset (`PAA.zip`)
```bash
gh release download dataset-v1 -R noir-552/PAA-DP-Greedy-Materials -p PAA.zip
unzip PAA.zip
python3 PAA/solution.py
```
