#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tugas 1 - Perancangan dan Analisis Algoritma (PAA)
Nama : Muhammad Farid Wijdan
NRP  : 5054251042

Solusi Deteksi Anomali Sub-Detik menggunakan:
  - Principal Direction Divisive Partitioning (PDDP) [Divide & Conquer]
  - Low-Dimensional PCA-6 Routing
  - Local Mahalanobis Whitening per Leaf
  - Cascade Boundary Probing
"""

from dataclasses import dataclass
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve

H = 1000
W = 900


@dataclass(slots=True)
class PDDPNode:
    """Node pada pohon biner partisi ruang fitur (PDDP)."""
    w: np.ndarray | None = None
    thresh: float = 0.0
    left: "PDDPNode | None" = None
    right: "PDDPNode | None" = None
    leaf_id: int = -1


class FastPDDPMahalanobis:
    """Deteksi anomali berbasis PDDP + PCA-6 Routing + Local Mahalanobis + Cascade Probing."""

    def __init__(
        self,
        max_depth: int = 7,
        min_leaf_size: int = 128,
        min_split_child: int = 64,
        route_dim: int = 6,
        reg_lambda: float = 1e-7,
        n_neighbor_probes: int = 2,
        cascade_top_frac: float = 0.15,
        seed: int = 42,
    ):
        self.max_depth = max_depth
        self.min_leaf_size = min_leaf_size
        self.min_split_child = min_split_child
        self.route_dim = route_dim
        self.reg_lambda = reg_lambda
        self.n_neighbor_probes = n_neighbor_probes
        self.cascade_top_frac = cascade_top_frac
        self.seed = seed

        self.global_mean_ = None
        self.route_proj_ = None
        self.route_offset_ = None
        self.root_ = None
        self.leaf_stats_ = []
        self.neighbor_leaves_ = None

    def fit(self, memory_bank: np.ndarray) -> "FastPDDPMahalanobis":
        """Membangun pohon PDDP dan statistik Local Mahalanobis hanya dari memory_bank."""
        rng = np.random.default_rng(self.seed)
        n_all, d = memory_bank.shape

        self.global_mean_ = memory_bank.mean(axis=0, dtype=np.float64).astype(np.float32)
        X = (memory_bank - self.global_mean_).astype(np.float32)

        # Basis proyeksi PCA top-k untuk routing cepat (32 -> 6 dimensi)
        sample_idx = rng.choice(n_all, min(n_all, 16384), replace=False)
        Xs = X[sample_idx]
        cov_g = (Xs.T @ Xs).astype(np.float64) / max(len(Xs) - 1, 1)
        _, eigvecs = np.linalg.eigh(cov_g)
        self.route_proj_ = eigvecs[:, -self.route_dim :].astype(np.float32)
        self.route_offset_ = (self.global_mean_ @ self.route_proj_).astype(np.float32)

        R = X @ self.route_proj_

        self.leaf_stats_ = []
        centroids_r = []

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
            # PDDP Split (Divide & Conquer): arah variansi utama lokal (PC1) pada ruang k x k
            sub_r = Rs if n <= 1024 else Rs[rng.choice(n, 1024, replace=False)]
            rc = sub_r - sub_r.mean(axis=0)
            _, evecs_r = np.linalg.eigh(rc.T @ rc)
            w = evecs_r[:, -1].astype(np.float32)

            proj = Rs @ w
            thresh = float(np.median(proj))
            go_right = proj > thresh
            n_right = int(go_right.sum())
            if (n - n_right) < self.min_split_child or n_right < self.min_split_child:
                return make_leaf(indices)

            return PDDPNode(
                w=w,
                thresh=thresh,
                left=build_node(indices[~go_right], depth + 1),
                right=build_node(indices[go_right], depth + 1),
            )

        self.root_ = build_node(np.arange(n_all, dtype=np.int32), 0)

        # Precompute leaf tetangga terdekat di ruang routing
        n_leaves = len(self.leaf_stats_)
        if self.n_neighbor_probes > 0 and n_leaves > 1:
            C = np.vstack(centroids_r)
            c_sq = np.sum(C * C, axis=1, keepdims=True)
            d2 = np.maximum(c_sq + c_sq.T - 2.0 * (C @ C.T), 0.0)
            np.fill_diagonal(d2, np.inf)
            k_nb = min(self.n_neighbor_probes, n_leaves - 1)
            self.neighbor_leaves_ = np.argsort(d2, axis=1)[:, :k_nb].astype(np.int32)

        return self

    def _route_lowdim(self, R: np.ndarray) -> np.ndarray:
        leaf_ids = np.empty(len(R), dtype=np.int32)
        stack = [(self.root_, np.arange(len(R), dtype=np.int32))]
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

    def _score_subset(self, X_raw: np.ndarray, indices: np.ndarray | None, leaf_ids: np.ndarray) -> np.ndarray:
        n_leaves = len(self.leaf_stats_)
        order = np.argsort(leaf_ids, kind="mergesort")
        splits = np.searchsorted(leaf_ids[order], np.arange(n_leaves + 1))

        scores = np.empty(len(X_raw) if indices is None else len(indices), dtype=np.float32)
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
        R = features_test @ self.route_proj_
        R -= self.route_offset_
        leaf_ids = self._route_lowdim(R)

        scores = self._score_subset(features_test, None, leaf_ids)

        # Cascade Boundary Probing: cek leaf tetangga hanya pada top-15% kandidat skor tertinggi
        if self.neighbor_leaves_ is not None:
            k_top = max(1, int(len(scores) * self.cascade_top_frac))
            cand_idx = np.argpartition(scores, -k_top)[-k_top:]
            cand_lids = leaf_ids[cand_idx]
            cand_scores = scores[cand_idx]
            for k_idx in range(self.neighbor_leaves_.shape[1]):
                nb_lids = self.neighbor_leaves_[cand_lids, k_idx]
                nb_scores = self._score_subset(features_test, cand_idx, nb_lids)
                cand_scores = np.minimum(cand_scores, nb_scores)
            scores[cand_idx] = cand_scores

        return scores


def inference_pddp(features_test: np.ndarray, memory_bank: np.ndarray):
    """Run FastPDDP-Mahalanobis build & inference. Returns (score_map, elapsed_time)."""
    print("\n--- FastPDDP-Mahalanobis Inference ---")
    num_test = W * H
    print("num_test:", num_test)

    t_start = time.perf_counter()
    model = FastPDDPMahalanobis(
        max_depth=7,
        min_leaf_size=128,
        min_split_child=64,
        route_dim=6,
        reg_lambda=1e-7,
        n_neighbor_probes=2,
        cascade_top_frac=0.15,
        seed=42,
    )
    model.fit(memory_bank)
    score_map = model.predict_scores(features_test[:num_test])
    elapsed = time.perf_counter() - t_start

    return score_map, elapsed


def evaluate(scores, labels):
    """Compute ROC-AUC and PR-AUC with full curve data."""
    scores = np.asarray(scores).ravel()
    labels = np.asarray(labels).ravel()[0 : H * W]
    roc_auc = roc_auc_score(labels, scores)
    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    pr_auc = auc(recall, precision)
    return roc_auc, pr_auc, fpr.tolist(), tpr.tolist(), precision.tolist(), recall.tolist()


def f1_acc_at_tnr95(scores, labels, tnr=0.95, save_path="mask_solution.png"):
    """F1-score and accuracy at the operating point where TNR (specificity) = tnr."""
    scores = np.asarray(scores).ravel()
    labels = np.asarray(labels).ravel()[0 : H * W]
    target_fpr = 1.0 - tnr

    fpr, _, thresholds = roc_curve(labels, scores)
    ok = fpr <= target_fpr
    idx = int(np.where(ok)[0][-1]) if ok.any() else 0
    thresh = thresholds[idx]

    preds = (scores >= thresh).astype(int)
    tp = int(np.sum((preds == 1) & (labels == 1)))
    fp = int(np.sum((preds == 1) & (labels == 0)))
    fn = int(np.sum((preds == 0) & (labels == 1)))
    tn = int(np.sum((preds == 0) & (labels == 0)))

    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)

    print("preds size:", preds.shape)
    hasil_akhir = preds.reshape(H, W)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(hasil_akhir)
    ax.axis("off")
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

    return float(f1), float(acc)


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    labels = np.load(base_dir / "AgriFood_labels.npy")
    memory_bank = np.load(base_dir / "our_AgriFood_memory_bank.npy")
    features_test = np.load(base_dir / "our_AgriFoodall_features.npy")

    print("label size", labels[0].shape)
    print("memory bank size", memory_bank.shape)
    print("feature_test size", features_test.shape)

    score_map, elapsed_time = inference_pddp(features_test, memory_bank)

    print("score_map size:", score_map.size)
    roc_auc, pr_auc, fpr, tpr, precision, recall = evaluate(score_map, labels)
    f1_tnr95, acc_tnr95 = f1_acc_at_tnr95(
        score_map, labels, save_path=base_dir / "mask_solution.png"
    )

    print(f"elapsed_time: {elapsed_time:.4f} s")
    print(f"roc_auc     : {roc_auc:.4f}")
    print(f"pr_auc      : {pr_auc:.4f}")
    print(f"f1_tnr95    : {f1_tnr95:.4f}")
    print(f"acc_tnr95   : {acc_tnr95:.4f}")
