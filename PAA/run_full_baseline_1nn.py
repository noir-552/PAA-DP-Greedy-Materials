#!/usr/bin/env python3
"""Full 900,000-sample Fair Vectorized CPU Exact 1-NN Baseline (no sampling)."""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve

H, W = 1000, 900
DATA_DIR = Path(__file__).resolve().parent


def main() -> None:
    t_load0 = time.perf_counter()
    labels_2d = np.load(DATA_DIR / "AgriFood_labels.npy")
    memory_bank = np.load(DATA_DIR / "our_AgriFood_memory_bank.npy")
    features_test = np.load(DATA_DIR / "our_AgriFoodall_features.npy")[: H * W]
    labels_1d = labels_2d.ravel()[: H * W]
    print(f"Loaded in {time.perf_counter() - t_load0:.2f}s | mb={memory_bank.shape} test={features_test.shape}", flush=True)

    t0 = time.perf_counter()
    mu = memory_bank.mean(axis=0, dtype=np.float64)
    mb_c = np.ascontiguousarray((memory_bank - mu).astype(np.float32))
    ft_c = np.ascontiguousarray((features_test - mu).astype(np.float32))
    mb_sq = np.sum(mb_c * mb_c, axis=1)

    n_test = len(ft_c)
    batch_size = 500
    scores = np.empty(n_test, dtype=np.float32)

    for s in range(0, n_test, batch_size):
        e = min(s + batch_size, n_test)
        q = ft_c[s:e]
        q_sq = np.sum(q * q, axis=1, keepdims=True)
        d2 = np.maximum(q_sq + mb_sq[None, :] - 2.0 * (q @ mb_c.T), 0.0)
        scores[s:e] = np.sqrt(d2.min(axis=1))
        if e % 50000 == 0 or e == n_test:
            el = time.perf_counter() - t0
            eta = el * (n_test - e) / max(e, 1)
            print(f"Progress: {e:>7,d}/{n_test:,d} ({100*e/n_test:5.1f}%) | elapsed={el:7.1f}s | ETA={eta:6.1f}s", flush=True)

    elapsed = time.perf_counter() - t0

    roc_auc = float(roc_auc_score(labels_1d, scores))
    fpr, tpr, thresholds = roc_curve(labels_1d, scores)
    precision, recall, _ = precision_recall_curve(labels_1d, scores)
    pr_auc = float(auc(recall, precision))

    ok = fpr <= 0.05
    idx = int(np.where(ok)[0][-1]) if ok.any() else 0
    thresh = float(thresholds[idx])
    preds = (scores >= thresh).astype(np.uint8)

    tp = int(np.sum((preds == 1) & (labels_1d == 1)))
    fp = int(np.sum((preds == 1) & (labels_1d == 0)))
    fn = int(np.sum((preds == 0) & (labels_1d == 1)))
    tn = int(np.sum((preds == 0) & (labels_1d == 0)))
    acc = (tp + tn) / len(labels_1d)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)

    np.save(DATA_DIR / "baseline_1nn_full_scores.npy", scores)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(preds.reshape(H, W))
    ax.axis("off")
    fig.savefig(DATA_DIR / "mask_baseline_1nn_full.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "method": "Fair Vectorized CPU Exact 1-NN (Full 900,000 test)",
        "num_train": int(len(memory_bank)),
        "num_test": int(n_test),
        "elapsed_seconds": float(elapsed),
        "elapsed_minutes": float(elapsed) / 60.0,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "f1_tnr95": float(f1),
        "acc_tnr95": float(acc),
        "threshold_tnr95": thresh,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }
    with open(DATA_DIR / "baseline_1nn_full_result.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== FINAL FULL 900k BASELINE 1-NN RESULTS ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
