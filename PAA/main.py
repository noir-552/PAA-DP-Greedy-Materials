#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 15:40:48 2026

@author: wijayanti
"""

import numpy as np
from datetime import datetime
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve, auc
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches

H= 1000
W=900

#H= 100
#W=90


def inference_deep_knn(features_test, memory_bank):
    """Run deep k-NN inference on test set. Returns (scores, elapsed_time)."""

    print("\n--- Deep k-NN Inference ---")
    start = datetime.now()
    

    all_scores = []
    num_test =features_test.shape[0]
    num_test=W*H
    print ("num_test:", num_test)
    for i in range(0,num_test):
        print ("i",i)

        distances = np.linalg.norm(memory_bank-features_test[i],axis=0)
        min_distances = np.min(distances)
        
        #print ("min_distance: ", min_distances)
        all_scores.append(min_distances)
    

    # Spatial smoothing
    score_map = np.array(all_scores)
    
    #score_map = np.reshape(temp_scores, (H, W))

    
    end = datetime.now()
    elapsed = (end - start).total_seconds()
    
    
    return score_map, elapsed

def evaluate(scores, labels):
    """Compute ROC-AUC and PR-AUC with full curve data."""
    scores = np.asarray(scores).ravel()
    labels = np.asarray(labels).ravel()
    labels =labels[0:H*W]
    roc_auc = roc_auc_score(labels, scores)
    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    pr_auc = auc(recall, precision)
    
    return roc_auc, pr_auc, fpr.tolist(), tpr.tolist(), precision.tolist(), recall.tolist()

def f1_acc_at_tnr95(scores, labels, tnr=0.95):
    """F1-score and accuracy at the operating point where TNR (specificity) = tnr.

    Finds the largest threshold whose FPR <= (1 - tnr) via the ROC curve,
    then computes accuracy and F1 at that threshold.

    Returns (f1, acc).
    """
    from sklearn.metrics import roc_curve

    scores = np.asarray(scores).ravel()
    labels = np.asarray(labels).ravel()
    labels =labels[0:H*W]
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
    
    
    print ("preds size: ", preds.shape)
    hasil_akhir = preds.reshape (H,W)
    
    

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(hasil_akhir)
    ax.axis("off")
    

    
    fig.savefig("mask.png", dpi=300, bbox_inches="tight")
    plt.show()

        
    return float(f1), float(acc)

labels = np.load("AgriFood_labels.npy")
memory_bank=np.load("our_AgriFood_memory_bank.npy")
features_test = np.load("our_AgriFoodall_features.npy")


print ("label size", labels[0].shape)
print ("memory bank size", memory_bank.shape)
print ("feature_test size", features_test.shape)


#function to compute anomaly score

score_map, elapseptime = inference_deep_knn(features_test, memory_bank)

print ("score_map size:", score_map.size)
roc_auc, pr_auc, fpr, tpr, precision, recall = evaluate(score_map, labels)
f1_tnr95, acc_tnr95 = f1_acc_at_tnr95(score_map, labels)

