#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tugas 1 PAA - Anomaly Detection Sub-Second menggunakan
Principal Direction Divisive Partitioning (PDDP) + PCA-6 Routing +
Local Mahalanobis + Cascade Boundary Probing.

Paradigma PAA:
  - Divide & Conquer (Top-Down Hierarchical Divisive Clustering):
    Mempartisi memory_bank (337.500 x 32) secara rekursif ke dalam pohon biner
    berdasarkan arah variansi utama lokal (PDDP, Boley 1998) pada ruang proyeksi
    berdimensi rendah PCA-6 (Dasgupta & Freund 2008).
  - Local Mahalanobis Modeling (CBAD / PaDiM):
    Setiap leaf merangkum distribusi normal lokal dengan mean dan matriks
    whitening W_c = (Cov_c + lambda I)^(-1/2).
  - Cascade Boundary Probing (Muja & Lowe 2014 / Bilal & Hanif 2025):
    Pengecekan leaf tetangga terdekat hanya dilakukan pada kandidat top-15%
    skor tertinggi menggunakan O(M) argpartition.

Cara menjalankan:
    python3 solution.py
    python3 solution.py --skip-benchmark   # hanya jalankan solusi & simpan grafik
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve

H, W = 1000, 900


# =============================================================================
# 1. Struktur Data & Algoritma: PDDP Tree + PCA-6 Routing + Local Mahalanobis
# =============================================================================

@dataclass(slots=True)
class PDDPNode:
    """Node pada pohon biner partisi ruang fitur (PDDP)."""
    w: np.ndarray | None = None     # Arah prinsipal lokal (PC1) di ruang routing
    thresh: float = 0.0             # Ambang batas median proyeksi
    left: PDDPNode | None = None
    right: PDDPNode | None = None
    leaf_id: int = -1               # >= 0 jika node merupakan leaf


class FastPDDPMahalanobis:
    """
    Deteksi Anomali berbasis Principal Direction Divisive Partitioning (PDDP)
    dengan Routing PCA-6, Local Mahalanobis, dan Cascade Boundary Probing.

    Kompleksitas:
      - Build (fit):   O(N * L * k + N * d^2)
      - Query (test):  O(M * L * k + (1 + c * p) * M * d^2)   [independen terhadap N]
        dengan L = max_depth, k = route_dim (6), c = cascade_top_frac (0.15),
        p = n_neighbor_probes (2).
    """

    def __init__(
        self,
        max_depth: int = 7,
        min_leaf_size: int = 128,
        min_split_child: int = 64,
        route_dim: int = 6,
        build_subsample: int | None = None,
        reg_lambda: float = 1e-7,
        n_neighbor_probes: int = 2,
        cascade_top_frac: float = 0.15,
        seed: int = 42,
    ) -> None:
        self.max_depth = max_depth
        self.min_leaf_size = min_leaf_size
        self.min_split_child = min_split_child
        self.route_dim = route_dim
        self.build_subsample = build_subsample
        self.reg_lambda = reg_lambda
        self.n_neighbor_probes = n_neighbor_probes
        self.cascade_top_frac = cascade_top_frac
        self.seed = seed

        self.global_mean_: np.ndarray | None = None
        self.route_proj_: np.ndarray | None = None
        self.route_offset_: np.ndarray | None = None
        self.root_: PDDPNode | None = None
        self.leaf_stats_: list[tuple[np.ndarray, np.ndarray]] = []
        self.neighbor_leaves_: np.ndarray | None = None

    def fit(self, memory_bank: np.ndarray) -> FastPDDPMahalanobis:
        """Membangun pohon PDDP dan statistik Local Mahalanobis hanya dari memory_bank."""
        rng = np.random.default_rng(self.seed)
        n_all, d = memory_bank.shape

        if self.build_subsample is not None and self.build_subsample < n_all:
            idx_sub = rng.choice(n_all, self.build_subsample, replace=False)
            X_raw = memory_bank[idx_sub]
        else:
            X_raw = memory_bank

        self.global_mean_ = X_raw.mean(axis=0, dtype=np.float64).astype(np.float32)
        X = (X_raw - self.global_mean_).astype(np.float32)

        # Basis proyeksi PCA top-k untuk routing cepat (Dasgupta & Freund, 2008)
        sample_cov_idx = rng.choice(len(X), min(len(X), 16384), replace=False)
        Xs = X[sample_cov_idx]
        cov_g = (Xs.T @ Xs).astype(np.float64) / max(len(Xs) - 1, 1)
        _, eigvecs = np.linalg.eigh(cov_g)
        self.route_proj_ = eigvecs[:, -self.route_dim :].astype(np.float32)  # (d, k)
        self.route_offset_ = (self.global_mean_ @ self.route_proj_).astype(np.float32)

        R = X @ self.route_proj_  # (N_build, k)

        self.leaf_stats_ = []
        centroids_r: list[np.ndarray] = []

        def make_leaf(indices: np.ndarray) -> PDDPNode:
            lid = len(self.leaf_stats_)
            xl = X[indices]
            lmu = xl.mean(axis=0, dtype=np.float64)
            xc = xl - lmu
            cov = (xc.T @ xc).astype(np.float64) / max(len(xl) - 1, 1)
            cov.flat[:: d + 1] += self.reg_lambda

            evals, evecs = np.linalg.eigh(cov)
            W_l = (evecs / np.sqrt(np.maximum(evals, self.reg_lambda))).astype(np.float32)
            lmu_raw = (self.global_mean_.astype(np.float64) + lmu).astype(np.float32)
            offset_l = (lmu_raw @ W_l).astype(np.float32)
            self.leaf_stats_.append((offset_l, W_l))
            centroids_r.append(R[indices].mean(axis=0))
            return PDDPNode(leaf_id=lid)

        def build_node(indices: np.ndarray, depth: int) -> PDDPNode:
            n = len(indices)
            if depth >= self.max_depth or n <= self.min_leaf_size:
                return make_leaf(indices)

            Rs = R[indices]
            # PDDP Split (Boley, 1998): arah variansi utama lokal pada ruang k x k
            sub_r = Rs if n <= 1024 else Rs[rng.choice(n, 1024, replace=False)]
            rc = sub_r - sub_r.mean(axis=0)
            cov_r = rc.T @ rc
            _, evecs_r = np.linalg.eigh(cov_r)
            w = evecs_r[:, -1].astype(np.float32)

            proj = Rs @ w
            thresh = float(np.median(proj))
            go_right = proj > thresh
            n_right = int(go_right.sum())
            n_left = n - n_right
            if n_left < self.min_split_child or n_right < self.min_split_child:
                return make_leaf(indices)

            return PDDPNode(
                w=w,
                thresh=thresh,
                left=build_node(indices[~go_right], depth + 1),
                right=build_node(indices[go_right], depth + 1),
            )

        self.root_ = build_node(np.arange(len(X), dtype=np.int32), 0)

        # Precompute leaf tetangga terdekat di ruang routing k-dimensi
        n_leaves = len(self.leaf_stats_)
        if self.n_neighbor_probes > 0 and n_leaves > 1:
            C = np.vstack(centroids_r)
            c_sq = np.sum(C * C, axis=1, keepdims=True)
            d2 = np.maximum(c_sq + c_sq.T - 2.0 * (C @ C.T), 0.0)
            np.fill_diagonal(d2, np.inf)
            k_nb = min(self.n_neighbor_probes, n_leaves - 1)
            self.neighbor_leaves_ = np.argsort(d2, axis=1)[:, :k_nb].astype(np.int32)
        else:
            self.neighbor_leaves_ = None

        return self

    def _route_lowdim(self, R: np.ndarray) -> np.ndarray:
        """Menelusuri seluruh batch data test dari root ke leaf pada ruang PCA-k."""
        assert self.root_ is not None
        n = len(R)
        leaf_ids = np.empty(n, dtype=np.int32)
        stack: list[tuple[PDDPNode, np.ndarray]] = [(self.root_, np.arange(n, dtype=np.int32))]
        while stack:
            node, idx = stack.pop()
            if node.leaf_id >= 0:
                leaf_ids[idx] = node.leaf_id
                continue
            go_right = (R[idx] @ node.w) > node.thresh
            if (~go_right).any():
                stack.append((node.left, idx[~go_right]))
            if go_right.any():
                stack.append((node.right, idx[go_right]))
        return leaf_ids

    def _score_subset_lids(
        self,
        X_raw: np.ndarray,
        indices: np.ndarray | None,
        leaf_ids: np.ndarray,
    ) -> np.ndarray:
        """Menghitung jarak Mahalanobis lokal ||x @ W_l - offset_l||_2 per leaf."""
        n_leaves = len(self.leaf_stats_)
        order = np.argsort(leaf_ids, kind="mergesort")
        splits = np.searchsorted(leaf_ids[order], np.arange(n_leaves + 1))

        out_len = len(X_raw) if indices is None else len(indices)
        scores = np.empty(out_len, dtype=np.float32)

        for lid, (offset_l, W_l) in enumerate(self.leaf_stats_):
            a, b = int(splits[lid]), int(splits[lid + 1])
            if a == b:
                continue
            loc = order[a:b]
            qi = loc if indices is None else indices[loc]
            Z = X_raw[qi] @ W_l
            Z -= offset_l
            scores[loc] = np.sqrt(np.sum(Z * Z, axis=1))
        return scores

    def predict_scores(self, features_test: np.ndarray) -> np.ndarray:
        """Menghitung skor anomali untuk seluruh data test."""
        assert self.route_proj_ is not None and self.route_offset_ is not None
        # 1. Proyeksi ke ruang routing PCA-k
        R = features_test @ self.route_proj_
        R -= self.route_offset_
        leaf_ids = self._route_lowdim(R)

        # 2. Skor Local Mahalanobis pada leaf tujuan
        scores = self._score_subset_lids(features_test, None, leaf_ids)

        # 3. Cascade Boundary Probing (cek leaf tetangga hanya untuk top-c kandidat)
        if self.neighbor_leaves_ is not None:
            if self.cascade_top_frac < 1.0:
                k_top = max(1, int(len(scores) * self.cascade_top_frac))
                cand_idx = np.argpartition(scores, -k_top)[-k_top:]
                cand_lids = leaf_ids[cand_idx]
                cand_scores = scores[cand_idx]
                for k_idx in range(self.neighbor_leaves_.shape[1]):
                    nb_lids = self.neighbor_leaves_[cand_lids, k_idx]
                    nb_scores = self._score_subset_lids(features_test, cand_idx, nb_lids)
                    cand_scores = np.minimum(cand_scores, nb_scores)
                scores[cand_idx] = cand_scores
            else:
                for k_idx in range(self.neighbor_leaves_.shape[1]):
                    nb_lids = self.neighbor_leaves_[leaf_ids, k_idx]
                    nb_scores = self._score_subset_lids(features_test, None, nb_lids)
                    scores = np.minimum(scores, nb_scores)
        return scores

    @property
    def num_leaves(self) -> int:
        return len(self.leaf_stats_)


# =============================================================================
# 2. Evaluasi (Konsisten 100% dengan metrik di main.py)
# =============================================================================

def evaluate_predictions(scores: np.ndarray, labels: np.ndarray, tnr: float = 0.95) -> dict:
    """Menghitung ROC-AUC, PR-AUC, F1@TNR95, Acc@TNR95, serta binary mask prediksi."""
    scores_1d = np.asarray(scores, dtype=np.float32).ravel()
    labels_1d = np.asarray(labels).ravel()[: len(scores_1d)]

    roc_auc = float(roc_auc_score(labels_1d, scores_1d))
    fpr, tpr, thresholds = roc_curve(labels_1d, scores_1d)
    precision, recall, _ = precision_recall_curve(labels_1d, scores_1d)
    pr_auc = float(auc(recall, precision))

    target_fpr = 1.0 - tnr
    ok = fpr <= target_fpr
    idx = int(np.where(ok)[0][-1]) if ok.any() else 0
    thresh = float(thresholds[idx])

    preds = (scores_1d >= thresh).astype(np.uint8)
    tp = int(np.sum((preds == 1) & (labels_1d == 1)))
    fp = int(np.sum((preds == 1) & (labels_1d == 0)))
    fn = int(np.sum((preds == 0) & (labels_1d == 1)))
    tn = int(np.sum((preds == 0) & (labels_1d == 0)))

    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "f1_tnr95": float(f1),
        "acc_tnr95": float(acc),
        "threshold": thresh,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "fpr": fpr,
        "tpr": tpr,
        "precision": precision,
        "recall": recall,
        "preds_2d": preds.reshape(H, W) if len(preds) == H * W else None,
    }


# =============================================================================
# 3. Fair Baseline & Empirical Scaling Benchmark (CPU vs CPU)
# =============================================================================

def brute_force_1nn_vectorized(
    X_test: np.ndarray,
    memory_bank: np.ndarray,
    query_batch: int = 512,
    ref_batch: int = 32768,
) -> tuple[np.ndarray, float]:
    """Baseline Exact 1-NN CPU yang sudah divektorisasi (perbandingan algoritmik adil)."""
    t0 = time.perf_counter()
    mu = memory_bank.mean(axis=0, dtype=np.float64)
    M = (memory_bank - mu).astype(np.float32)
    Q = (X_test - mu).astype(np.float32)
    M_sq = np.sum(M * M, axis=1)
    Q_sq = np.sum(Q * Q, axis=1)

    n_q = len(Q)
    n_m = len(M)
    min_d2 = np.full(n_q, np.inf, dtype=np.float32)

    for qs in range(0, n_q, query_batch):
        qe = min(qs + query_batch, n_q)
        qb = Q[qs:qe]
        qb_sq = Q_sq[qs:qe, None]
        cur = min_d2[qs:qe]
        for ms in range(0, n_m, ref_batch):
            me = min(ms + ref_batch, n_m)
            d2 = qb_sq + M_sq[None, ms:me] - 2.0 * (qb @ M[ms:me].T)
            cur = np.minimum(cur, d2.min(axis=1))
        min_d2[qs:qe] = cur

    scores = np.sqrt(np.maximum(min_d2, 0.0))
    return scores, time.perf_counter() - t0


def run_empirical_scaling(
    memory_bank: np.ndarray,
    features_test: np.ndarray,
    out_dir: Path,
) -> list[dict]:
    """Mengukur pertumbuhan waktu eksekusi vs ukuran data train N (analisis empiris)."""
    sizes = [20_000, 50_000, 100_000, 200_000, len(memory_bank)]
    rng = np.random.default_rng(42)
    q_sample = features_test[rng.choice(len(features_test), 2000, replace=False)]

    rows = []
    for n in sizes:
        mb_sub = memory_bank if n == len(memory_bank) else memory_bank[rng.choice(len(memory_bank), n, replace=False)]

        # 1. Fair Vectorized Exact 1-NN (diukur pada 2000 query, diskalakan linear ke 900k)
        _, t_knn_sub = brute_force_1nn_vectorized(q_sample, mb_sub)
        t_knn_est = t_knn_sub * (len(features_test) / len(q_sample))

        # 2. PDDP-Full (100% N train, full 900k query)
        t0 = time.perf_counter()
        det = FastPDDPMahalanobis(
            max_depth=7,
            route_dim=6,
            build_subsample=None,
            n_neighbor_probes=2,
            cascade_top_frac=0.15,
            seed=42,
        ).fit(mb_sub)
        t_build = time.perf_counter() - t0

        t1 = time.perf_counter()
        _ = det.predict_scores(features_test)
        t_inf = time.perf_counter() - t1

        t_tot = t_build + t_inf
        rows.append({
            "N": n,
            "knn_vec_est_900k": round(t_knn_est, 4),
            "pddp_build": round(t_build, 4),
            "pddp_inf_900k": round(t_inf, 4),
            "pddp_total": round(t_tot, 4),
            "speedup": round(t_knn_est / t_tot, 2),
        })

    # Plot grafik empirical scaling
    Ns = [r["N"] / 1000.0 for r in rows]
    knn_t = [r["knn_vec_est_900k"] for r in rows]
    pddp_t = [r["pddp_total"] for r in rows]
    pddp_inf = [r["pddp_inf_900k"] for r in rows]
    speedups = [r["speedup"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    axes[0].plot(Ns, knn_t, "o-", color="#d62728", linewidth=2.2, label="Fair Exact 1-NN CPU — O(M·N·d)")
    axes[0].plot(Ns, pddp_t, "s-", color="#1f77b4", linewidth=2.2, label="PDDP-Full Total (Build + Inf)")
    axes[0].plot(Ns, pddp_inf, "^--", color="#2ca02c", linewidth=1.8, label="PDDP-Full Inference — O(M·(L·k + d²))")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Ukuran Memory Bank N (ribu sampel)")
    axes[0].set_ylabel("Waktu Eksekusi 900k Test (detik, skala log)")
    axes[0].set_title("Empirical Time Complexity Scaling (CPU vs CPU)")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8.5)

    axes[1].plot(Ns, speedups, "D-", color="#9467bd", linewidth=2.2)
    for x, y in zip(Ns, speedups):
        axes[1].annotate(f"{y:.0f}x", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    axes[1].set_xlabel("Ukuran Memory Bank N (ribu sampel)")
    axes[1].set_ylabel("Algorithmic Speedup (x kali lebih cepat)")
    axes[1].set_title("Speedup PDDP-Full terhadap Fair Exact 1-NN")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "empirical_scaling.png", dpi=200)
    plt.close(fig)
    return rows


# =============================================================================
# 4. Visualisasi Mask & Kurva ROC/PR
# =============================================================================

def save_visualizations(
    labels_2d: np.ndarray,
    res_pddp_full: dict,
    res_coreset: dict,
    res_baseline: dict | None,
    baseline_label: str,
    out_dir: Path,
) -> None:
    cmap = ListedColormap(["#1f77b4", "#e31a1c"])

    # 1. Single mask solusi utama (format mirip mask.png di main.py)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(res_pddp_full["preds_2d"], cmap=cmap, vmin=0, vmax=1)
    ax.set_title(
        f"PDDP-Full + Local Mahalanobis (TNR=95%)\n"
        f"ROC-AUC={res_pddp_full['roc_auc']:.4f} | PR-AUC={res_pddp_full['pr_auc']:.4f} | "
        f"F1={res_pddp_full['f1_tnr95']:.4f}",
        fontsize=10,
    )
    ax.axis("off")
    ax.legend(
        handles=[
            mpatches.Patch(color="#1f77b4", label="Normal (0)"),
            mpatches.Patch(color="#e31a1c", label="Anomaly (1)"),
        ],
        loc="upper right",
        frameon=True,
    )
    fig.savefig(out_dir / "mask_solution.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    # 2. Perbandingan visual Ground Truth vs PDDP-Full vs Coreset-PDDP
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    panels = [
        ("Ground Truth Label", labels_2d[:H, :W]),
        (
            f"PDDP-Full (100% Train)\nROC={res_pddp_full['roc_auc']:.4f}, PR={res_pddp_full['pr_auc']:.4f}, F1={res_pddp_full['f1_tnr95']:.4f}",
            res_pddp_full["preds_2d"],
        ),
        (
            f"Coreset-PDDP (64k Train)\nROC={res_coreset['roc_auc']:.4f}, PR={res_coreset['pr_auc']:.4f}, F1={res_coreset['f1_tnr95']:.4f}",
            res_coreset["preds_2d"],
        ),
    ]
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img, cmap=cmap, vmin=0, vmax=1)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "comparison_mask.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 3. Kurva ROC & Precision-Recall
    def _thin(x: np.ndarray, y: np.ndarray, max_pts: int = 2000):
        if len(x) <= max_pts:
            return x, y
        idx = np.linspace(0, len(x) - 1, max_pts, dtype=np.int32)
        return x[idx], y[idx]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))

    fx, fy = _thin(res_pddp_full["fpr"], res_pddp_full["tpr"])
    axes[0].plot(fx, fy, linewidth=2.2, color="#1f77b4", label=f"PDDP-Full (AUC={res_pddp_full['roc_auc']:.4f})")
    cx, cy = _thin(res_coreset["fpr"], res_coreset["tpr"])
    axes[0].plot(cx, cy, "--", linewidth=2.0, color="#2ca02c", label=f"Coreset-PDDP 64k (AUC={res_coreset['roc_auc']:.4f})")
    if res_baseline is not None:
        bx, by = _thin(res_baseline["fpr"], res_baseline["tpr"])
        axes[0].plot(bx, by, ":", linewidth=2.2, color="#d62728", label=f"{baseline_label} (AUC={res_baseline['roc_auc']:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.3)
    axes[0].set_title("ROC Curve (Full 900.000 Data Test)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8.5)

    rx, px = _thin(res_pddp_full["recall"], res_pddp_full["precision"])
    axes[1].plot(rx, px, linewidth=2.2, color="#1f77b4", label=f"PDDP-Full (PR-AUC={res_pddp_full['pr_auc']:.4f})")
    rx, px = _thin(res_coreset["recall"], res_coreset["precision"])
    axes[1].plot(rx, px, "--", linewidth=2.0, color="#2ca02c", label=f"Coreset-PDDP 64k (PR-AUC={res_coreset['pr_auc']:.4f})")
    if res_baseline is not None:
        rx, px = _thin(res_baseline["recall"], res_baseline["precision"])
        axes[1].plot(rx, px, ":", linewidth=2.2, color="#d62728", label=f"{baseline_label} (PR-AUC={res_baseline['pr_auc']:.4f})")
    axes[1].set_title("Precision-Recall Curve (Full 900.000 Data Test)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "roc_pr_curves.png", dpi=200)
    plt.close(fig)


# =============================================================================
# 5. Main Entry Point
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="PDDP + Local Mahalanobis Anomaly Detection (PAA Tugas 1)")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent, help="Folder file .npy")
    parser.add_argument("--skip-benchmark", action="store_true", help="Lewati benchmark empirical scaling")
    args = parser.parse_args()

    data_dir = args.data_dir
    out_dir = data_dir / "outputs"
    out_dir.mkdir(exist_ok=True)

    print("=== Memuat Dataset (Pure dari PAA.zip) ===")
    t_load0 = time.perf_counter()
    labels_2d = np.load(data_dir / "AgriFood_labels.npy")
    memory_bank = np.load(data_dir / "our_AgriFood_memory_bank.npy")
    features_test = np.load(data_dir / "our_AgriFoodall_features.npy")[: H * W]
    labels_1d = labels_2d.ravel()[: H * W]
    print(
        f"Loaded in {time.perf_counter() - t_load0:.2f}s | "
        f"memory_bank={memory_bank.shape}, test={features_test.shape}, labels={labels_2d.shape}"
    )

    # Warmup BLAS agar pengukuran waktu konsisten
    _ = features_test[:1000] @ np.eye(memory_bank.shape[1], dtype=np.float32)

    # -------------------------------------------------------------------------
    # [1] Solusi Utama: PDDP-Full (100% 337.5k Train + 900k Test)
    # -------------------------------------------------------------------------
    print("\n=== [1] Solusi Utama: PDDP-Full + PCA-6 Routing + Local Mahalanobis + Cascade Probing ===")
    t0 = time.perf_counter()
    det_full = FastPDDPMahalanobis(
        max_depth=7,
        min_leaf_size=128,
        min_split_child=64,
        route_dim=6,
        build_subsample=None,
        reg_lambda=1e-7,
        n_neighbor_probes=2,
        cascade_top_frac=0.15,
        seed=42,
    ).fit(memory_bank)
    t_build_full = time.perf_counter() - t0

    t1 = time.perf_counter()
    scores_full = det_full.predict_scores(features_test)
    t_inf_full = time.perf_counter() - t1
    res_full = evaluate_predictions(scores_full, labels_1d)
    print(
        f"Leaves={det_full.num_leaves} | build={t_build_full:.2f}s, inf={t_inf_full:.2f}s, "
        f"total={t_build_full + t_inf_full:.2f}s\n"
        f"ROC-AUC={res_full['roc_auc']:.4f} | PR-AUC={res_full['pr_auc']:.4f} | "
        f"F1@TNR95={res_full['f1_tnr95']:.4f} | Acc@TNR95={res_full['acc_tnr95']:.4f}"
    )

    # -------------------------------------------------------------------------
    # [2] Varian Optimasi: Coreset-PDDP (64k Coreset Train + Full 900k Test)
    # -------------------------------------------------------------------------
    print("\n=== [2] Varian Optimasi: Coreset-PDDP (64k) + PCA-6 Routing + Local Mahalanobis ===")
    t0 = time.perf_counter()
    det_core = FastPDDPMahalanobis(
        max_depth=6,
        min_leaf_size=128,
        min_split_child=64,
        route_dim=6,
        build_subsample=65536,
        reg_lambda=1e-7,
        n_neighbor_probes=2,
        cascade_top_frac=0.15,
        seed=42,
    ).fit(memory_bank)
    t_build_core = time.perf_counter() - t0

    t1 = time.perf_counter()
    scores_core = det_core.predict_scores(features_test)
    t_inf_core = time.perf_counter() - t1
    res_core = evaluate_predictions(scores_core, labels_1d)
    print(
        f"Leaves={det_core.num_leaves} | build={t_build_core:.2f}s, inf={t_inf_core:.2f}s, "
        f"total={t_build_core + t_inf_core:.2f}s\n"
        f"ROC-AUC={res_core['roc_auc']:.4f} | PR-AUC={res_core['pr_auc']:.4f} | "
        f"F1@TNR95={res_core['f1_tnr95']:.4f} | Acc@TNR95={res_core['acc_tnr95']:.4f}"
    )

    # Gunakan skor penuh Fair Exact 1-NN jika sudah tersedia di disk; kalau belum, pakai sampel 10k
    res_baseline = None
    baseline_label = "Fair Exact 1-NN"
    full_base_scores_path = data_dir / "baseline_1nn_full_scores.npy"
    if full_base_scores_path.exists():
        print("\n=== Memuat Skor Full 900k Fair Exact 1-NN untuk Kurva ROC/PR ===")
        base_scores = np.load(full_base_scores_path)[: H * W]
        res_baseline = evaluate_predictions(base_scores, labels_1d)
        baseline_label = "Fair Exact 1-NN (Full 900k)"
    elif not args.skip_benchmark:
        print("\n=== Menghitung Sampel 10k Fair Exact 1-NN untuk Kurva ROC/PR ===")
        sub_idx = np.linspace(0, len(features_test) - 1, 10_000, dtype=np.int32)
        base_scores_sub, _ = brute_force_1nn_vectorized(features_test[sub_idx], memory_bank)
        res_baseline = evaluate_predictions(base_scores_sub, labels_1d[sub_idx])
        baseline_label = "Fair Exact 1-NN (10k sample)"

    scaling_rows = []
    if not args.skip_benchmark:
        print("\n=== [3] Empirical Complexity Scaling (N vs Waktu Eksekusi 900k Test) ===")
        scaling_rows = run_empirical_scaling(memory_bank, features_test, out_dir)
        print(
            f"{'N (train)':>10s} | {'Fair 1-NN (est)':>15s} | {'PDDP Build':>10s} | "
            f"{'PDDP Inf':>10s} | {'PDDP Total':>10s} | {'Speedup':>9s}"
        )
        print("-" * 78)
        for r in scaling_rows:
            print(
                f"{r['N']:10,d} | {r['knn_vec_est_900k']:14.1f}s | {r['pddp_build']:9.2f}s | "
                f"{r['pddp_inf_900k']:9.2f}s | {r['pddp_total']:9.2f}s | {r['speedup']:8.1f}x"
            )

    save_visualizations(labels_2d, res_full, res_core, res_baseline, baseline_label, out_dir)

    summary = {
        "pddp_full": {
            "leaves": det_full.num_leaves,
            "build_s": round(t_build_full, 4),
            "inf_s": round(t_inf_full, 4),
            "total_s": round(t_build_full + t_inf_full, 4),
            "roc_auc": round(res_full["roc_auc"], 4),
            "pr_auc": round(res_full["pr_auc"], 4),
            "f1_tnr95": round(res_full["f1_tnr95"], 4),
            "acc_tnr95": round(res_full["acc_tnr95"], 4),
            "tp": res_full["tp"],
            "fp": res_full["fp"],
            "fn": res_full["fn"],
            "tn": res_full["tn"],
        },
        "coreset_pddp_64k": {
            "leaves": det_core.num_leaves,
            "build_s": round(t_build_core, 4),
            "inf_s": round(t_inf_core, 4),
            "total_s": round(t_build_core + t_inf_core, 4),
            "roc_auc": round(res_core["roc_auc"], 4),
            "pr_auc": round(res_core["pr_auc"], 4),
            "f1_tnr95": round(res_core["f1_tnr95"], 4),
            "acc_tnr95": round(res_core["acc_tnr95"], 4),
            "tp": res_core["tp"],
            "fp": res_core["fp"],
            "fn": res_core["fn"],
            "tn": res_core["tn"],
        },
        "scaling": scaling_rows,
    }
    (out_dir / "solution_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nVisualisasi & ringkasan tersimpan di: {out_dir}")


if __name__ == "__main__":
    main()
