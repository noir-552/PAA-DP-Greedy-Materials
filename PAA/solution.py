#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tugas 1 PAA - Anomaly Detection menggunakan Hierarchical Divisive Clustering
(Bisecting K-Means Tree: Paradigma Divide and Conquer + Greedy).

Cara menjalankan:
    python3 solution.py
    python3 solution.py --skip-benchmark   # hanya jalankan solusi utama (lebih cepat)
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve

H, W = 1000, 900


# =============================================================================
# 1. Struktur Data & Algoritma: Hierarchical Divisive Clustering (Bisecting Tree)
# =============================================================================

@dataclass(slots=True)
class TreeNode:
    """Node pada pohon biner partisi ruang fitur."""
    w: np.ndarray | None = None          # Normal vektor hyperplane pemisah (c_right - c_left)
    thresh: float = 0.0                  # Ambang batas 0.5 * (||c_right||^2 - ||c_left||^2)
    left: TreeNode | None = None
    right: TreeNode | None = None
    leaf_id: int = -1                    # >= 0 jika node adalah leaf


class HierarchicalBisectingDetector:
    """
    Deteksi anomali berbasis Hierarchical Divisive Clustering (Bisecting K-Means Tree).

    Paradigma PAA:
    - Divide (Top-Down): Memecah memory_bank secara rekursif menjadi 2 sub-cluster
      pada setiap node menggunakan Bisecting 2-Means hingga mencapai max_depth atau
      ukuran <= min_leaf_size. Kompleksitas build: O(N * depth * d).
    - Greedy Split: Pada tiap node, 2-Means secara greedy menempatkan setiap titik
      ke centroid terdekat dan memperbarui centroid.
    - Conquer (Query): Data test ditelusuri dari root ke leaf dalam O(depth * d),
      sehingga tidak perlu dibandingkan ke seluruh N titik train.

    Mode skor anomali di leaf:
    - 'mahalanobis': Jarak Mahalanobis lokal terregularisasi terhadap distribusi normal
      di leaf tujuan (+ opsional pengecekan n_neighbor_probes leaf tetangga terdekat
      untuk mengurangi efek batas cluster).
    - 'local_knn': Jarak 1-NN Euclidean lokal terhadap titik-titik normal di dalam leaf.
    """

    def __init__(
        self,
        max_depth: int = 7,
        min_leaf_size: int = 128,
        min_split_child: int = 64,
        kmeans_iters: int = 6,
        scoring: str = "mahalanobis",
        reg_lambda: float = 1e-7,
        n_neighbor_probes: int = 2,
        seed: int = 42,
    ) -> None:
        if scoring not in ("mahalanobis", "local_knn"):
            raise ValueError("scoring harus 'mahalanobis' atau 'local_knn'")
        self.max_depth = max_depth
        self.min_leaf_size = min_leaf_size
        self.min_split_child = min_split_child
        self.kmeans_iters = kmeans_iters
        self.scoring = scoring
        self.reg_lambda = reg_lambda
        self.n_neighbor_probes = n_neighbor_probes
        self.seed = seed

        self.global_mean_: np.ndarray | None = None
        self.root_: TreeNode | None = None
        self.leaves_data_: list[np.ndarray] = []
        self.leaves_sq_: list[np.ndarray] = []
        self.leaf_stats_: list[tuple[np.ndarray, np.ndarray]] = []
        self.neighbor_leaves_: np.ndarray | None = None

    @staticmethod
    def _bisect_2means(
        X: np.ndarray,
        rng: np.random.Generator,
        n_iter: int,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Memecah subset X menjadi 2 cluster dengan inisialisasi arah variansi utama + Greedy 2-Means."""
        n, d = X.shape
        sub = X if n <= 2048 else X[rng.choice(n, 2048, replace=False)]
        mu = sub.mean(axis=0)
        sc = sub - mu

        # Power iteration singkat (3 langkah) untuk mencari arah variansi terbesar
        v = sc[0].copy()
        if np.linalg.norm(v) < 1e-12:
            v = rng.standard_normal(d).astype(np.float32)
        for _ in range(3):
            v = sc.T @ (sc @ v)
            norm_v = np.linalg.norm(v)
            if norm_v > 1e-12:
                v /= norm_v

        proj = (X - mu) @ v
        mask = proj >= np.median(proj)
        if mask.all() or (~mask).all():
            mask = np.arange(n) >= (n // 2)

        c0 = X[~mask].mean(axis=0)
        c1 = X[mask].mean(axis=0)

        # Iterasi Greedy Lloyd 2-Means
        for _ in range(n_iter):
            w = c1 - c0
            thresh = float(0.5 * (np.dot(c1, c1) - np.dot(c0, c0)))
            new_mask = (X @ w) > thresh
            if new_mask.all() or (~new_mask).all() or np.array_equal(new_mask, mask):
                break
            mask = new_mask
            c0 = X[~mask].mean(axis=0)
            c1 = X[mask].mean(axis=0)

        w = (c1 - c0).astype(np.float32)
        thresh = float(0.5 * (np.dot(c1, c1) - np.dot(c0, c0)))
        return mask, w, thresh

    def fit(self, memory_bank: np.ndarray) -> HierarchicalBisectingDetector:
        """Membangun pohon partisi hierarkis hanya dari data train normal (memory_bank)."""
        # Centering dengan float64 terlebih dahulu untuk mencegah catastrophic cancellation di float32
        self.global_mean_ = memory_bank.mean(axis=0, dtype=np.float64)
        X = (memory_bank - self.global_mean_).astype(np.float32)

        rng = np.random.default_rng(self.seed)
        leaf_indices: list[np.ndarray] = []

        def _build_recursive(idx: np.ndarray, depth: int) -> TreeNode:
            node = TreeNode()
            if depth >= self.max_depth or len(idx) <= self.min_leaf_size:
                node.leaf_id = len(leaf_indices)
                leaf_indices.append(idx)
                return node

            mask, w, thresh = self._bisect_2means(X[idx], rng, self.kmeans_iters)
            if int(mask.sum()) < self.min_split_child or int((~mask).sum()) < self.min_split_child:
                node.leaf_id = len(leaf_indices)
                leaf_indices.append(idx)
                return node

            node.w = w
            node.thresh = thresh
            node.left = _build_recursive(idx[~mask], depth + 1)
            node.right = _build_recursive(idx[mask], depth + 1)
            return node

        self.root_ = _build_recursive(np.arange(len(X), dtype=np.int32), 0)

        # Precompute representasi tiap leaf sesuai mode scoring
        d = X.shape[1]
        self.leaves_data_ = []
        self.leaves_sq_ = []
        self.leaf_stats_ = []

        if self.scoring == "local_knn":
            for mb_idx in leaf_indices:
                xl = np.ascontiguousarray(X[mb_idx])
                self.leaves_data_.append(xl)
                self.leaves_sq_.append(np.sum(xl * xl, axis=1))
        else:
            eye = self.reg_lambda * np.eye(d, dtype=np.float64)
            centroids = np.empty((len(leaf_indices), d), dtype=np.float32)
            for lid, mb_idx in enumerate(leaf_indices):
                xl64 = X[mb_idx].astype(np.float64)
                lmu = xl64.mean(axis=0)
                xc = xl64 - lmu
                cov = (xc.T @ xc) / max(len(xl64) - 1, 1)
                cov_inv = np.linalg.inv(cov + eye).astype(np.float32)
                lmu32 = lmu.astype(np.float32)
                self.leaf_stats_.append((lmu32, cov_inv))
                centroids[lid] = lmu32

            # Precompute k leaf tetangga terdekat berdasarkan jarak antar centroid (O(L^2 * d))
            if self.n_neighbor_probes > 0 and len(leaf_indices) > 1:
                k = min(self.n_neighbor_probes, len(leaf_indices) - 1)
                c_sq = np.sum(centroids * centroids, axis=1)
                c_d2 = np.maximum(c_sq[:, None] + c_sq[None, :] - 2.0 * (centroids @ centroids.T), 0.0)
                np.fill_diagonal(c_d2, np.inf)
                self.neighbor_leaves_ = np.argsort(c_d2, axis=1)[:, :k]
            else:
                self.neighbor_leaves_ = None

        return self

    def _route_batch(self, X: np.ndarray) -> np.ndarray:
        """Menelusuri pohon secara batch untuk seluruh data test dalam O(M * depth * d)."""
        assert self.root_ is not None
        n = len(X)
        leaf_ids = np.empty(n, dtype=np.int32)
        stack: list[tuple[TreeNode, np.ndarray]] = [(self.root_, np.arange(n, dtype=np.int32))]

        while stack:
            node, idx = stack.pop()
            if node.leaf_id >= 0:
                leaf_ids[idx] = node.leaf_id
                continue
            go_right = (X[idx] @ node.w) > node.thresh
            if (~go_right).any():
                stack.append((node.left, idx[~go_right]))
            if go_right.any():
                stack.append((node.right, idx[go_right]))

        return leaf_ids

    def _score_mahalanobis_for_lids(self, X: np.ndarray, leaf_ids: np.ndarray) -> np.ndarray:
        n_leaves = len(self.leaf_stats_)
        order = np.argsort(leaf_ids)
        splits = np.searchsorted(leaf_ids[order], np.arange(n_leaves + 1))

        scores = np.empty(len(X), dtype=np.float32)
        for lid, (lmu, cov_inv) in enumerate(self.leaf_stats_):
            a, b = int(splits[lid]), int(splits[lid + 1])
            if a == b:
                continue
            qi = order[a:b]
            q = X[qi] - lmu
            scores[qi] = np.sqrt(np.maximum(np.sum((q @ cov_inv) * q, axis=1), 0.0))
        return scores

    def predict_scores(self, features_test: np.ndarray, batch_size: int = 4096) -> np.ndarray:
        """Menghitung skor anomali untuk seluruh data test."""
        assert self.global_mean_ is not None and self.root_ is not None
        X = (features_test - self.global_mean_).astype(np.float32)
        leaf_ids = self._route_batch(X)

        if self.scoring == "mahalanobis":
            scores = self._score_mahalanobis_for_lids(X, leaf_ids)
            if self.neighbor_leaves_ is not None:
                for k_idx in range(self.neighbor_leaves_.shape[1]):
                    nb_lids = self.neighbor_leaves_[leaf_ids, k_idx]
                    nb_scores = self._score_mahalanobis_for_lids(X, nb_lids)
                    scores = np.minimum(scores, nb_scores)
            return scores

        # Mode: local_knn (1-NN Euclidean di dalam leaf tujuan)
        n_leaves = len(self.leaves_data_)
        order = np.argsort(leaf_ids)
        splits = np.searchsorted(leaf_ids[order], np.arange(n_leaves + 1))

        scores = np.empty(len(X), dtype=np.float32)
        for lid in range(n_leaves):
            a, b = int(splits[lid]), int(splits[lid + 1])
            if a == b:
                continue
            q_idx = order[a:b]
            xl = self.leaves_data_[lid]
            xl_sq = self.leaves_sq_[lid]
            for s in range(0, len(q_idx), batch_size):
                qi = q_idx[s : s + batch_size]
                q = X[qi]
                q_sq = np.sum(q * q, axis=1, keepdims=True)
                d2 = np.maximum(q_sq + xl_sq[None, :] - 2.0 * (q @ xl.T), 0.0)
                scores[qi] = np.sqrt(d2.min(axis=1))
        return scores

    @property
    def num_leaves(self) -> int:
        return len(self.leaf_stats_) if self.scoring == "mahalanobis" else len(self.leaves_data_)


# =============================================================================
# 2. Evaluasi (Konsisten 100% dengan metrik di main.py)
# =============================================================================

def evaluate_predictions(scores: np.ndarray, labels: np.ndarray, tnr: float = 0.95) -> dict:
    """Menghitung ROC-AUC, PR-AUC, F1@TNR95, Acc@TNR95, serta binary mask prediksi."""
    scores_1d = np.asarray(scores).ravel()
    labels_1d = np.asarray(labels).ravel()[: len(scores_1d)]

    roc_auc = float(roc_auc_score(labels_1d, scores_1d))
    fpr, tpr, thresholds = roc_curve(labels_1d, scores_1d)
    precision, recall, _ = precision_recall_curve(labels_1d, scores_1d)
    pr_auc = float(auc(recall, precision))

    target_fpr = 1.0 - tnr
    ok = fpr <= target_fpr
    idx = int(np.where(ok)[0][-1]) if ok.any() else 0
    thresh = thresholds[idx]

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
        "fpr": fpr,
        "tpr": tpr,
        "precision": precision,
        "recall": recall,
        "preds": preds,
    }


# =============================================================================
# 3. Fair Baseline Benchmarking & Analisis Empiris (CPU vs CPU)
# =============================================================================

def brute_force_1nn_vectorized(
    features_test: np.ndarray,
    memory_bank: np.ndarray,
    batch_size: int = 1000,
) -> tuple[np.ndarray, float]:
    """
    Fair CPU Vectorized Exact 1-NN (BLAS matmul, centered float32) sebagai pembanding
    algoritmik yang adil di hardware & bahasa yang sama.
    """
    t0 = time.perf_counter()
    mu = memory_bank.mean(axis=0, dtype=np.float64)
    mb_c = (memory_bank - mu).astype(np.float32)
    ft_c = (features_test - mu).astype(np.float32)
    mb_sq = np.sum(mb_c * mb_c, axis=1)

    out = np.empty(len(ft_c), dtype=np.float32)
    for s in range(0, len(ft_c), batch_size):
        q = ft_c[s : s + batch_size]
        q_sq = np.sum(q * q, axis=1, keepdims=True)
        d2 = np.maximum(q_sq + mb_sq[None, :] - 2.0 * (q @ mb_c.T), 0.0)
        out[s : s + batch_size] = np.sqrt(d2.min(axis=1))
    elapsed = time.perf_counter() - t0
    return out, elapsed


def benchmark_main_py_loop(
    features_test: np.ndarray,
    memory_bank: np.ndarray,
    n_samples: int = 200,
) -> float:
    """Mengukur waktu eksekusi loop brute-force Python ala main.py (ekstrapolasi ke 900.000)."""
    t0 = time.perf_counter()
    for i in range(n_samples):
        d = np.linalg.norm(memory_bank - features_test[i], axis=1)
        _ = np.min(d)
    elapsed_sub = time.perf_counter() - t0
    return elapsed_sub * (len(features_test) / n_samples)


def run_empirical_scaling(
    memory_bank: np.ndarray,
    features_test: np.ndarray,
    out_dir: Path,
) -> list[dict]:
    """
    Analisis empiris kompleksitas waktu terhadap ukuran memory_bank (N):
    O(N) pada Brute-Force 1-NN vs O(depth) pada Hierarchical Bisecting Tree.
    """
    rng = np.random.default_rng(123)
    n_values = [20_000, 50_000, 100_000, 200_000, len(memory_bank)]
    q_sub = features_test[np.linspace(0, len(features_test) - 1, 5_000, dtype=np.int32)]
    scale_to_full = len(features_test) / len(q_sub)

    rows = []
    for n in n_values:
        mb_sub = memory_bank if n == len(memory_bank) else memory_bank[rng.choice(len(memory_bank), n, replace=False)]

        # 1. Brute-force 1-NN vectorized (5k queries -> est 900k)
        _, t_knn_sub = brute_force_1nn_vectorized(q_sub, mb_sub, batch_size=1000)
        t_knn_full = t_knn_sub * scale_to_full

        # 2. Hierarchical Bisecting Tree + Local Mahalanobis (ukur langsung 900k!)
        t0 = time.perf_counter()
        det = HierarchicalBisectingDetector(
            max_depth=7, min_leaf_size=128, scoring="mahalanobis", reg_lambda=1e-7, n_neighbor_probes=2
        ).fit(mb_sub)
        t_build = time.perf_counter() - t0

        t1 = time.perf_counter()
        _ = det.predict_scores(features_test)
        t_inf = time.perf_counter() - t1

        rows.append({
            "N": n,
            "knn_vec_est_900k": t_knn_full,
            "tree_build": t_build,
            "tree_inf_900k": t_inf,
            "tree_total": t_build + t_inf,
            "speedup": t_knn_full / (t_build + t_inf),
        })

    # Plot grafik scaling empiris
    ns = [r["N"] / 1000 for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(ns, [r["knn_vec_est_900k"] for r in rows], "o-", linewidth=2, color="#d62728", label="Fair Vectorized 1-NN (O(M·N))")
    axes[0].plot(ns, [r["tree_total"] for r in rows], "s-", linewidth=2, color="#1f77b4", label="Bisecting Tree + Local Maha (Total)")
    axes[0].plot(ns, [r["tree_inf_900k"] for r in rows], "^--", linewidth=1.8, color="#2ca02c", label="Bisecting Tree (Inference saja)")
    axes[0].set_title("Scaling Waktu Eksekusi (900k Test) vs Ukuran Train N")
    axes[0].set_xlabel("Ukuran Memory Bank N (ribu sampel)")
    axes[0].set_ylabel("Waktu Eksekusi (detik)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(ns, [r["speedup"] for r in rows], "D-", linewidth=2, color="#9467bd")
    axes[1].set_title("Algorithmic Speedup (Fair 1-NN / Bisecting Tree)")
    axes[1].set_xlabel("Ukuran Memory Bank N (ribu sampel)")
    axes[1].set_ylabel("Speedup (x lebih cepat)")
    axes[1].grid(True, alpha=0.3)
    for x, y in zip(ns, [r["speedup"] for r in rows]):
        axes[1].annotate(f"{y:.0f}x", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_dir / "empirical_scaling.png", dpi=200)
    plt.close(fig)
    return rows


# =============================================================================
# 4. Visualisasi Hasil (Mask & Kurva ROC/PR)
# =============================================================================

def save_visualizations(
    labels_2d: np.ndarray,
    res_maha: dict,
    res_lknn: dict,
    res_baseline: dict | None,
    out_dir: Path,
) -> None:
    # 1. Mask tunggal seperti format main.py
    mask_pred = res_maha["preds"].reshape(H, W)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(mask_pred)
    ax.axis("off")
    fig.savefig(out_dir / "mask_solution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Perbandingan Ground Truth vs Prediksi Solusi
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(labels_2d)
    axes[0].set_title("Ground Truth Labels")
    axes[0].axis("off")

    axes[1].imshow(mask_pred)
    axes[1].set_title(f"Bisecting Tree + Local Maha\n(ROC={res_maha['roc_auc']:.4f}, PR={res_maha['pr_auc']:.4f}, F1={res_maha['f1_tnr95']:.4f})")
    axes[1].axis("off")

    axes[2].imshow(res_lknn["preds"].reshape(H, W))
    axes[2].set_title(f"Bisecting Tree + Local 1-NN\n(ROC={res_lknn['roc_auc']:.4f}, PR={res_lknn['pr_auc']:.4f}, F1={res_lknn['f1_tnr95']:.4f})")
    axes[2].axis("off")

    fig.tight_layout()
    fig.savefig(out_dir / "comparison_mask.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 3. Kurva ROC & Precision-Recall (subsample titik kurva agar ringan)
    def _thin(x, y, max_pts=2000):
        if len(x) <= max_pts:
            return x, y
        idx = np.linspace(0, len(x) - 1, max_pts, dtype=np.int32)
        return x[idx], y[idx]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for label, res, style in [
        (f"Bisecting Tree + Local Maha (AUC={res_maha['roc_auc']:.4f})", res_maha, "-"),
        (f"Bisecting Tree + Local 1-NN (AUC={res_lknn['roc_auc']:.4f})", res_lknn, "--"),
    ]:
        fx, tx = _thin(res["fpr"], res["tpr"])
        axes[0].plot(fx, tx, style, linewidth=2, label=label)
    if res_baseline is not None:
        fx, tx = _thin(res_baseline["fpr"], res_baseline["tpr"])
        axes[0].plot(fx, tx, ":", linewidth=2, label=f"Exact 1-NN 10k sample (AUC={res_baseline['roc_auc']:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.3)
    axes[0].set_title("ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8.5)

    for label, res, style in [
        (f"Bisecting Tree + Local Maha (PR={res_maha['pr_auc']:.4f})", res_maha, "-"),
        (f"Bisecting Tree + Local 1-NN (PR={res_lknn['pr_auc']:.4f})", res_lknn, "--"),
    ]:
        rx, px = _thin(res["recall"], res["precision"])
        axes[1].plot(rx, px, style, linewidth=2, label=label)
    if res_baseline is not None:
        rx, px = _thin(res_baseline["recall"], res_baseline["precision"])
        axes[1].plot(rx, px, ":", linewidth=2, label=f"Exact 1-NN 10k sample (PR={res_baseline['pr_auc']:.4f})")
    axes[1].set_title("Precision-Recall Curve")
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
    parser = argparse.ArgumentParser(description="Hierarchical Divisive Clustering Anomaly Detection (PAA Tugas 1)")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent, help="Folder file .npy")
    parser.add_argument("--skip-benchmark", action="store_true", help="Lewati benchmark baseline & empirical scaling")
    args = parser.parse_args()

    data_dir = args.data_dir
    out_dir = data_dir / "outputs"
    out_dir.mkdir(exist_ok=True)

    print("=== Memuat Dataset ===")
    t_load0 = time.perf_counter()
    labels_2d = np.load(data_dir / "AgriFood_labels.npy")
    memory_bank = np.load(data_dir / "our_AgriFood_memory_bank.npy")
    features_test = np.load(data_dir / "our_AgriFoodall_features.npy")[: H * W]
    labels_1d = labels_2d.ravel()[: H * W]
    print(f"Loaded in {time.perf_counter() - t_load0:.2f}s | memory_bank={memory_bank.shape}, test={features_test.shape}, labels={labels_2d.shape}")

    # -------------------------------------------------------------------------
    # Solusi Utama: Hierarchical Bisecting Tree + Local Mahalanobis (2-nb probe)
    # -------------------------------------------------------------------------
    print("\n=== [1] Hierarchical Bisecting Tree + Local Mahalanobis (Utama) ===")
    t0 = time.perf_counter()
    det_maha = HierarchicalBisectingDetector(
        max_depth=7,
        min_leaf_size=128,
        min_split_child=64,
        kmeans_iters=6,
        scoring="mahalanobis",
        reg_lambda=1e-7,
        n_neighbor_probes=2,
        seed=42,
    ).fit(memory_bank)
    t_build_maha = time.perf_counter() - t0

    t1 = time.perf_counter()
    scores_maha = det_maha.predict_scores(features_test)
    t_inf_maha = time.perf_counter() - t1
    res_maha = evaluate_predictions(scores_maha, labels_1d)
    print(
        f"Leaves={det_maha.num_leaves} | build={t_build_maha:.2f}s, inf={t_inf_maha:.2f}s, total={t_build_maha + t_inf_maha:.2f}s\n"
        f"ROC-AUC={res_maha['roc_auc']:.4f} | PR-AUC={res_maha['pr_auc']:.4f} | "
        f"F1@TNR95={res_maha['f1_tnr95']:.4f} | Acc@TNR95={res_maha['acc_tnr95']:.4f}"
    )

    # -------------------------------------------------------------------------
    # Varian Pembanding: Hierarchical Bisecting Tree + Local 1-NN
    # -------------------------------------------------------------------------
    print("\n=== [2] Hierarchical Bisecting Tree + Local 1-NN (Varian) ===")
    t0 = time.perf_counter()
    det_lknn = HierarchicalBisectingDetector(
        max_depth=10,
        min_leaf_size=64,
        min_split_child=32,
        kmeans_iters=6,
        scoring="local_knn",
        seed=42,
    ).fit(memory_bank)
    t_build_lknn = time.perf_counter() - t0

    t1 = time.perf_counter()
    scores_lknn = det_lknn.predict_scores(features_test)
    t_inf_lknn = time.perf_counter() - t1
    res_lknn = evaluate_predictions(scores_lknn, labels_1d)
    print(
        f"Leaves={det_lknn.num_leaves} | build={t_build_lknn:.2f}s, inf={t_inf_lknn:.2f}s, total={t_build_lknn + t_inf_lknn:.2f}s\n"
        f"ROC-AUC={res_lknn['roc_auc']:.4f} | PR-AUC={res_lknn['pr_auc']:.4f} | "
        f"F1@TNR95={res_lknn['f1_tnr95']:.4f} | Acc@TNR95={res_lknn['acc_tnr95']:.4f}"
    )

    # -------------------------------------------------------------------------
    # Fair Baseline & Empirical Scaling Benchmark (CPU vs CPU)
    # -------------------------------------------------------------------------
    res_baseline = None
    if not args.skip_benchmark:
        print("\n=== [3] Benchmark Baseline 1-NN (CPU vs CPU) ===")
        t_loop_est = benchmark_main_py_loop(features_test, memory_bank, n_samples=200)
        print(f"Baseline loop Python (ala main.py, est 900k): ~{t_loop_est:.1f}s (~{t_loop_est / 3600:.2f} jam)")

        sub_idx = np.linspace(0, len(features_test) - 1, 10_000, dtype=np.int32)
        scores_base_sub, t_base_sub = brute_force_1nn_vectorized(features_test[sub_idx], memory_bank)
        t_base_est = t_base_sub * (len(features_test) / len(sub_idx))
        res_baseline = evaluate_predictions(scores_base_sub, labels_1d[sub_idx])
        print(
            f"Fair Vectorized CPU 1-NN (10k sample -> est 900k): {t_base_sub:.2f}s -> ~{t_base_est:.1f}s (~{t_base_est / 60:.1f} menit)\n"
            f"ROC-AUC={res_baseline['roc_auc']:.4f} | PR-AUC={res_baseline['pr_auc']:.4f} | "
            f"F1@TNR95={res_baseline['f1_tnr95']:.4f} | Acc@TNR95={res_baseline['acc_tnr95']:.4f}"
        )

        print("\n=== [4] Empirical Complexity Scaling (N vs Waktu Eksekusi) ===")
        scaling_rows = run_empirical_scaling(memory_bank, features_test, out_dir)
        print(f"{'N (train)':>10s} | {'Fair 1-NN (est)':>15s} | {'Tree Build':>10s} | {'Tree Inf':>10s} | {'Tree Total':>10s} | {'Speedup':>9s}")
        print("-" * 78)
        for r in scaling_rows:
            print(
                f"{r['N']:10,d} | {r['knn_vec_est_900k']:14.1f}s | {r['tree_build']:9.2f}s | "
                f"{r['tree_inf_900k']:9.2f}s | {r['tree_total']:9.2f}s | {r['speedup']:8.1f}x"
            )

        # Ringkasan akhir
        tot_maha = t_build_maha + t_inf_maha
        tot_lknn = t_build_lknn + t_inf_lknn
        print("\n=== Ringkasan Perbandingan Utama (Full 900.000 Data Test, CPU) ===")
        print(f"{'Metode':<36s} | {'Total Waktu':>13s} | {'Speedup vs Fair':>15s} | {'ROC-AUC':>7s} | {'PR-AUC':>7s} | {'F1@95':>7s} | {'Acc@95':>7s}")
        print("-" * 108)
        print(f"{'Baseline Loop Python (ala main.py)':<36s} | {t_loop_est:12.1f}s | {'-':>15s} | {'-':>7s} | {'-':>7s} | {'-':>7s} | {'-':>7s}")
        print(
            f"{'Baseline Fair Vectorized 1-NN (est)':<36s} | {t_base_est:12.1f}s | {'1.0x':>15s} | "
            f"{res_baseline['roc_auc']:7.4f} | {res_baseline['pr_auc']:7.4f} | {res_baseline['f1_tnr95']:7.4f} | {res_baseline['acc_tnr95']:7.4f}"
        )
        print(
            f"{'Bisecting Tree + Local 1-NN':<36s} | {tot_lknn:12.2f}s | {t_base_est / tot_lknn:14.1f}x | "
            f"{res_lknn['roc_auc']:7.4f} | {res_lknn['pr_auc']:7.4f} | {res_lknn['f1_tnr95']:7.4f} | {res_lknn['acc_tnr95']:7.4f}"
        )
        print(
            f"{'Bisecting Tree + Local Maha (Utama)':<36s} | {tot_maha:12.2f}s | {t_base_est / tot_maha:14.1f}x | "
            f"{res_maha['roc_auc']:7.4f} | {res_maha['pr_auc']:7.4f} | {res_maha['f1_tnr95']:7.4f} | {res_maha['acc_tnr95']:7.4f}"
        )

    save_visualizations(labels_2d, res_maha, res_lknn, res_baseline, out_dir)
    print(f"\nVisualisasi tersimpan di: {out_dir}")


if __name__ == "__main__":
    main()
