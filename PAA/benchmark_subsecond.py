#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Benchmark Sub-Second Anomaly Detection Methods (Paper-Inspired) on Full 900,000 Test Data.

Membandingkan:
  0. Baseline v1 (solution.py saat ini): Bisecting 2-Means Tree + Local Maha (2-nb full)
  1. Null-Subspace / Global PCA-Mahalanobis (Bilal & Hanif 2025 / RX-PCA)
  2. PDDP Tree (Boley 1998) + PCA-6 Routing (Dasgupta & Freund 2008) + Local Maha + Cascade Probing (Muja & Lowe 2014 / Bilal & Hanif 2025) [Full 337.5k]
  3. Coreset-PDDP (Roth et al. 2022 + Boley 1998) + PCA-6 Routing + Local Maha + Cascade Probing [64k build]
  4. Oblivious PCA-Grid + Local Maha + Cascade Probing [Full 337.5k]
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve

H, W = 1000, 900


def evaluate(scores: np.ndarray, labels_1d: np.ndarray, tnr: float = 0.95) -> dict:
    scores_1d = np.asarray(scores, dtype=np.float32).ravel()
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
        "f1_tnr95": f1,
        "acc_tnr95": acc,
    }


# =============================================================================
# Method 1: Global PCA-Whitened / Subspace Mahalanobis (RX-PCA / Null-Subspace)
# =============================================================================
def run_global_maha(memory_bank: np.ndarray, features_test: np.ndarray, reg_lambda: float = 1e-7):
    t0 = time.perf_counter()
    mu = memory_bank.mean(axis=0, dtype=np.float64)
    # Estimate covariance via subsampled or full matrix
    Xc = (memory_bank - mu).astype(np.float32)
    cov = (Xc.T @ Xc).astype(np.float64) / max(len(Xc) - 1, 1)
    cov.flat[:: cov.shape[0] + 1] += reg_lambda
    # Cholesky factor of precision matrix so score = ||(x - mu) @ L||_2
    eigvals, eigvecs = np.linalg.eigh(cov)
    W_mat = (eigvecs / np.sqrt(np.maximum(eigvals, reg_lambda))).astype(np.float32)
    mu32 = mu.astype(np.float32)
    t_build = time.perf_counter() - t0

    t1 = time.perf_counter()
    # (X - mu) @ W = X @ W - (mu @ W) -> avoids copying 115MB (X - mu)
    offset = mu32 @ W_mat
    Z = features_test @ W_mat
    Z -= offset
    scores = np.sqrt(np.sum(Z * Z, axis=1))
    t_inf = time.perf_counter() - t1
    return scores, t_build, t_inf, 1


# =============================================================================
# Method 2 & 3: Fast PDDP Tree (Boley 1998) + Low-Dim PCA Routing (Dasgupta 2008)
#               + Local Mahalanobis (CBAD/PaDiM) + Cascade Probing (Muja 2014 / Bilal 2025)
# =============================================================================
@dataclass(slots=True)
class PDDPNode:
    w: np.ndarray | None = None
    thresh: float = 0.0
    left: PDDPNode | None = None
    right: PDDPNode | None = None
    leaf_id: int = -1


class FastPDDPMahalanobis:
    def __init__(
        self,
        max_depth: int = 7,
        min_leaf_size: int = 128,
        min_split_child: int = 64,
        route_dim: int = 6,
        build_subsample: int | None = None,
        reg_lambda: float = 1e-7,
        n_neighbor_probes: int = 2,
        cascade_top_frac: float = 0.20,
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

    def fit(self, memory_bank: np.ndarray) -> FastPDDPMahalanobis:
        rng = np.random.default_rng(self.seed)
        n_all, d = memory_bank.shape

        if self.build_subsample is not None and self.build_subsample < n_all:
            idx_sub = rng.choice(n_all, self.build_subsample, replace=False)
            X_raw = memory_bank[idx_sub]
        else:
            X_raw = memory_bank

        self.global_mean_ = X_raw.mean(axis=0, dtype=np.float64).astype(np.float32)
        X = (X_raw - self.global_mean_).astype(np.float32)

        # Compute top-k PCA basis for fast low-dim routing (Dasgupta & Freund 2008)
        sample_cov_idx = rng.choice(len(X), min(len(X), 16384), replace=False)
        Xs = X[sample_cov_idx]
        cov_g = (Xs.T @ Xs).astype(np.float64) / max(len(Xs) - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov_g)
        self.route_proj_ = eigvecs[:, -self.route_dim :].astype(np.float32)  # (d, k)
        self.route_offset_ = (self.global_mean_ @ self.route_proj_).astype(np.float32)

        R = X @ self.route_proj_  # (N_build, k) — tiny!

        self.leaf_stats_: list[tuple[np.ndarray, np.ndarray]] = []
        centroids_r: list[np.ndarray] = []

        def build_node(indices: np.ndarray, depth: int) -> PDDPNode:
            n = len(indices)
            if depth >= self.max_depth or n <= self.min_leaf_size:
                return make_leaf(indices)

            Rs = R[indices]
            # Fast PDDP split (Boley 1998): 1st principal direction in k-dim space (k x k covariance!)
            sub_r = Rs if n <= 1024 else Rs[rng.choice(n, 1024, replace=False)]
            mu_r = sub_r.mean(axis=0)
            rc = sub_r - mu_r
            cov_r = rc.T @ rc  # tiny k x k (6x6) matrix!
            _, evecs_r = np.linalg.eigh(cov_r)
            w = evecs_r[:, -1].astype(np.float32)  # principal direction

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

        def make_leaf(indices: np.ndarray) -> PDDPNode:
            lid = len(self.leaf_stats_)
            xl = X[indices]
            lmu = xl.mean(axis=0, dtype=np.float64)
            xc = xl - lmu
            cov = (xc.T @ xc).astype(np.float64) / max(len(xl) - 1, 1)
            cov.flat[:: d + 1] += self.reg_lambda
            # Store Cholesky/whitening factor W_l (d x d) and pre-projected offset (lmu_raw @ W_l)
            # Wait: x_raw - (global_mean + lmu) -> offset = (global_mean + lmu) @ W_l
            evals, evecs = np.linalg.eigh(cov)
            W_l = (evecs / np.sqrt(np.maximum(evals, self.reg_lambda))).astype(np.float32)
            lmu_raw = (self.global_mean_.astype(np.float64) + lmu).astype(np.float32)
            offset_l = (lmu_raw @ W_l).astype(np.float32)
            self.leaf_stats_.append((offset_l, W_l))
            centroids_r.append(R[indices].mean(axis=0))
            return PDDPNode(leaf_id=lid)

        self.root_ = build_node(np.arange(len(X), dtype=np.int32), 0)

        # Neighbor leaves in k-dim routing space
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

    def _score_subset_lids(self, X_raw: np.ndarray, indices: np.ndarray | None, leaf_ids: np.ndarray) -> np.ndarray:
        n_leaves = len(self.leaf_stats_)
        if indices is None:
            # Score all points using a single radix/counting-style bucket sort
            order = np.argsort(leaf_ids, kind="mergesort")
            splits = np.searchsorted(leaf_ids[order], np.arange(n_leaves + 1))
            scores = np.empty(len(X_raw), dtype=np.float32)
            for lid, (offset_l, W_l) in enumerate(self.leaf_stats_):
                a, b = int(splits[lid]), int(splits[lid + 1])
                if a == b:
                    continue
                qi = order[a:b]
                Z = X_raw[qi] @ W_l
                Z -= offset_l
                scores[qi] = np.sqrt(np.sum(Z * Z, axis=1))
            return scores
        else:
            order = np.argsort(leaf_ids, kind="mergesort")
            splits = np.searchsorted(leaf_ids[order], np.arange(n_leaves + 1))
            scores = np.empty(len(indices), dtype=np.float32)
            for lid, (offset_l, W_l) in enumerate(self.leaf_stats_):
                a, b = int(splits[lid]), int(splits[lid + 1])
                if a == b:
                    continue
                loc = order[a:b]
                qi = indices[loc]
                Z = X_raw[qi] @ W_l
                Z -= offset_l
                scores[loc] = np.sqrt(np.sum(Z * Z, axis=1))
            return scores

    def predict_scores(self, features_test: np.ndarray) -> np.ndarray:
        # 1. Project directly to k-dim routing space without copying 115MB centered X
        R = features_test @ self.route_proj_
        R -= self.route_offset_
        leaf_ids = self._route_lowdim(R)

        # 2. Primary leaf Mahalanobis
        scores = self._score_subset_lids(features_test, None, leaf_ids)

        # 3. Cascade / Selective Neighbor Probing (Muja & Lowe 2014 + Bilal & Hanif 2025)
        if self.neighbor_leaves_ is not None:
            if self.cascade_top_frac < 1.0:
                k_top = max(1, int(len(scores) * self.cascade_top_frac))
                # O(M) np.argpartition instead of O(M log M) sort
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


# =============================================================================
# Method 4: Oblivious PCA-Tree (Bit-Vector Routing in O(M * k) — Zero Branching!)
# =============================================================================
class ObliviousPCAMahalanobis:
    """
    Oblivious Decision Tree di ruang PCA: semua node di depth l memakai hyperplane
    yang sama (median komponen PCA ke-l).
    Routing 900.000 titik cukup 1 matrix multiply (900k x d) @ (d x depth) + bit-pack!
    """
    def __init__(
        self,
        depth: int = 6,
        build_subsample: int | None = None,
        reg_lambda: float = 1e-7,
        n_neighbor_probes: int = 2,
        cascade_top_frac: float = 0.20,
        seed: int = 42,
    ) -> None:
        self.depth = depth
        self.build_subsample = build_subsample
        self.reg_lambda = reg_lambda
        self.n_neighbor_probes = n_neighbor_probes
        self.cascade_top_frac = cascade_top_frac
        self.seed = seed

    def fit(self, memory_bank: np.ndarray) -> ObliviousPCAMahalanobis:
        rng = np.random.default_rng(self.seed)
        n_all, d = memory_bank.shape
        if self.build_subsample is not None and self.build_subsample < n_all:
            X_raw = memory_bank[rng.choice(n_all, self.build_subsample, replace=False)]
        else:
            X_raw = memory_bank

        mu_g = X_raw.mean(axis=0, dtype=np.float64)
        Xs = (X_raw[rng.choice(len(X_raw), min(len(X_raw), 16384), replace=False)] - mu_g).astype(np.float32)
        cov_g = (Xs.T @ Xs).astype(np.float64) / max(len(Xs) - 1, 1)
        _, evecs = np.linalg.eigh(cov_g)
        self.proj_ = evecs[:, -self.depth :].astype(np.float32)  # (d, depth)

        P = X_raw @ self.proj_  # (N_build, depth)
        self.thresholds_ = np.median(P, axis=0).astype(np.float32)

        bits = (P > self.thresholds_).astype(np.int32)
        weights = (1 << np.arange(self.depth, dtype=np.int32))
        cell_ids = bits @ weights

        # Global fallback stats for sparse cells
        Xc_g = (X_raw - mu_g).astype(np.float32)
        cov_full = (Xc_g.T @ Xc_g).astype(np.float64) / max(len(Xc_g) - 1, 1)
        cov_full.flat[:: d + 1] += self.reg_lambda
        ev_g, evec_g = np.linalg.eigh(cov_full)
        W_glob = (evec_g / np.sqrt(np.maximum(ev_g, self.reg_lambda))).astype(np.float32)
        off_glob = (mu_g.astype(np.float32) @ W_glob).astype(np.float32)

        n_cells = 1 << self.depth
        order = np.argsort(cell_ids, kind="mergesort")
        splits = np.searchsorted(cell_ids[order], np.arange(n_cells + 1))

        self.leaf_stats_: list[tuple[np.ndarray, np.ndarray]] = []
        centroids = np.zeros((n_cells, self.depth), dtype=np.float32)
        valid_mask = np.zeros(n_cells, dtype=bool)

        for cid in range(n_cells):
            a, b = int(splits[cid]), int(splits[cid + 1])
            if b - a < 64:
                self.leaf_stats_.append((off_glob, W_glob))
                centroids[cid] = np.inf
            else:
                idx = order[a:b]
                xl = X_raw[idx]
                lmu = xl.mean(axis=0, dtype=np.float64)
                xc = (xl - lmu).astype(np.float32)
                cov = (xc.T @ xc).astype(np.float64) / max(len(xl) - 1, 1)
                cov.flat[:: d + 1] += self.reg_lambda
                evals, evecs_l = np.linalg.eigh(cov)
                W_l = (evecs_l / np.sqrt(np.maximum(evals, self.reg_lambda))).astype(np.float32)
                off_l = (lmu.astype(np.float32) @ W_l).astype(np.float32)
                self.leaf_stats_.append((off_l, W_l))
                centroids[cid] = P[idx].mean(axis=0)
                valid_mask[cid] = True

        self.num_valid_leaves_ = int(valid_mask.sum())
        # Nearest valid neighbor cells
        valid_ids = np.where(valid_mask)[0]
        if self.n_neighbor_probes > 0 and len(valid_ids) > 1:
            Cv = centroids[valid_ids]
            d2 = np.sum((Cv[:, None, :] - Cv[None, :, :]) ** 2, axis=2)
            np.fill_diagonal(d2, np.inf)
            k_nb = min(self.n_neighbor_probes, len(valid_ids) - 1)
            nb_local = np.argsort(d2, axis=1)[:, :k_nb]
            self.neighbor_leaves_ = np.zeros((n_cells, k_nb), dtype=np.int32)
            for i_v, cid in enumerate(valid_ids):
                self.neighbor_leaves_[cid] = valid_ids[nb_local[i_v]]
        else:
            self.neighbor_leaves_ = None
        return self

    def _score_subset(self, X_raw: np.ndarray, indices: np.ndarray | None, cell_ids: np.ndarray) -> np.ndarray:
        n_cells = len(self.leaf_stats_)
        order = np.argsort(cell_ids, kind="mergesort")
        splits = np.searchsorted(cell_ids[order], np.arange(n_cells + 1))
        scores = np.empty(len(X_raw) if indices is None else len(indices), dtype=np.float32)
        for cid, (off_l, W_l) in enumerate(self.leaf_stats_):
            a, b = int(splits[cid]), int(splits[cid + 1])
            if a == b:
                continue
            loc = order[a:b]
            qi = loc if indices is None else indices[loc]
            Z = X_raw[qi] @ W_l
            Z -= off_l
            scores[loc] = np.sqrt(np.sum(Z * Z, axis=1))
        return scores

    def predict_scores(self, features_test: np.ndarray) -> np.ndarray:
        P = features_test @ self.proj_
        bits = (P > self.thresholds_).astype(np.int32)
        weights = (1 << np.arange(self.depth, dtype=np.int32))
        cell_ids = bits @ weights

        scores = self._score_subset(features_test, None, cell_ids)
        if self.neighbor_leaves_ is not None:
            k_top = max(1, int(len(scores) * self.cascade_top_frac))
            cand_idx = np.argpartition(scores, -k_top)[-k_top:]
            cand_cids = cell_ids[cand_idx]
            cand_scores = scores[cand_idx]
            for k_idx in range(self.neighbor_leaves_.shape[1]):
                nb_cids = self.neighbor_leaves_[cand_cids, k_idx]
                nb_scores = self._score_subset(features_test, cand_idx, nb_cids)
                cand_scores = np.minimum(cand_scores, nb_scores)
            scores[cand_idx] = cand_scores
        return scores


def main() -> None:
    data_dir = Path(__file__).resolve().parent
    labels_2d = np.load(data_dir / "AgriFood_labels.npy")
    memory_bank = np.load(data_dir / "our_AgriFood_memory_bank.npy")
    features_test = np.load(data_dir / "our_AgriFoodall_features.npy")[: H * W]
    labels_1d = labels_2d.ravel()[: H * W]

    print(f"Dataset loaded: memory_bank={memory_bank.shape}, test={features_test.shape}")
    results = []

    def record(name: str, scores: np.ndarray, t_build: float, t_inf: float, leaves: int):
        ev = evaluate(scores, labels_1d)
        row = {
            "name": name,
            "leaves": leaves,
            "build_s": round(t_build, 4),
            "inf_s": round(t_inf, 4),
            "total_s": round(t_build + t_inf, 4),
            **{k: round(v, 4) for k, v in ev.items()},
        }
        results.append(row)
        print(
            f"{name:<52s} | {row['build_s']:5.2f}s + {row['inf_s']:5.2f}s = {row['total_s']:5.2f}s | "
            f"ROC={row['roc_auc']:.4f} PR={row['pr_auc']:.4f} F1={row['f1_tnr95']:.4f} Acc={row['acc_tnr95']:.4f}"
        )

    # Warmup BLAS
    _ = features_test[:1000] @ np.eye(32, dtype=np.float32)

    # 1. Global PCA-Mahalanobis
    s, tb, ti, lv = run_global_maha(memory_bank, features_test)
    record("1. Global PCA-Mahalanobis (RX-PCA)", s, tb, ti, lv)

    # 2. PDDP + PCA-6 Routing + Cascade Probing (Full 337.5k)
    for depth, casc, probes in [(7, 0.20, 2), (6, 0.20, 2), (7, 0.15, 2), (6, 0.15, 1)]:
        t0 = time.perf_counter()
        m = FastPDDPMahalanobis(
            max_depth=depth, route_dim=6, build_subsample=None,
            n_neighbor_probes=probes, cascade_top_frac=casc, seed=42
        ).fit(memory_bank)
        tb = time.perf_counter() - t0
        t1 = time.perf_counter()
        s = m.predict_scores(features_test)
        ti = time.perf_counter() - t1
        record(f"2. PDDP-Full (d={depth}, nb={probes}, casc={int(casc*100)}%)", s, tb, ti, len(m.leaf_stats_))

    # 3. Coreset-PDDP + PCA-6 Routing + Cascade Probing (Subsampled build)
    for nsub, depth, casc, probes in [
        (65536, 7, 0.20, 2),
        (65536, 6, 0.15, 2),
        (32768, 6, 0.15, 2),
        (32768, 6, 0.15, 1),
    ]:
        t0 = time.perf_counter()
        m = FastPDDPMahalanobis(
            max_depth=depth, route_dim=6, build_subsample=nsub,
            n_neighbor_probes=probes, cascade_top_frac=casc, seed=42
        ).fit(memory_bank)
        tb = time.perf_counter() - t0
        t1 = time.perf_counter()
        s = m.predict_scores(features_test)
        ti = time.perf_counter() - t1
        record(f"3. Coreset-PDDP ({nsub//1024}k, d={depth}, nb={probes}, casc={int(casc*100)}%)", s, tb, ti, len(m.leaf_stats_))

    # 4. Oblivious PCA-Tree + Cascade Probing
    for nsub, depth, casc in [(None, 6, 0.15), (65536, 6, 0.15), (65536, 7, 0.15)]:
        tag = "Full" if nsub is None else f"{nsub//1024}k"
        t0 = time.perf_counter()
        m = ObliviousPCAMahalanobis(
            depth=depth, build_subsample=nsub, n_neighbor_probes=2, cascade_top_frac=casc, seed=42
        ).fit(memory_bank)
        tb = time.perf_counter() - t0
        t1 = time.perf_counter()
        s = m.predict_scores(features_test)
        ti = time.perf_counter() - t1
        record(f"4. Oblivious-PCA ({tag}, d={depth}, casc={int(casc*100)}%)", s, tb, ti, m.num_valid_leaves_)

    out_path = data_dir / "benchmark_subsecond_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
