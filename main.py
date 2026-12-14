"""ML-based Network Intrusion Detection with alert triage and ATT&CK mapping."""
from __future__ import annotations

import time
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

from autoencoder import Autoencoder
from traffic import ATTACKS, generate

SEVERITY = {"ddos": "critical", "data_exfiltration": "critical",
            "c2_beacon": "critical", "lateral_movement": "high",
            "brute_force": "high", "port_scan": "medium", "benign": "info"}


def main() -> None:
    df = generate()
    feats = [c for c in df.columns if c != "label"]
    print(f"{len(df):,} flows, {len(feats)} features")
    print("  " + ", ".join(f"{k}={v:,}" for k, v in
                           df.label.value_counts().items()) + "\n")

    X = df[feats].values.astype(float)
    y = df.label.values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y,
                                          random_state=0)

    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000,
                             random_state=0).fit(Xtr)
    Xtr_s, Xte_s = qt.transform(Xtr), qt.transform(Xte)

    # ---------------- supervised multi-class detector ---------------- #
    clf = RandomForestClassifier(n_estimators=320, min_samples_leaf=2,
                                 class_weight="balanced_subsample",
                                 n_jobs=-1, random_state=0).fit(Xtr_s, ytr)
    pred = clf.predict(Xte_s)
    print("SUPERVISED DETECTOR (per attack class)")
    print(classification_report(yte, pred, digits=3, zero_division=0))

    labels = sorted(set(y))
    cm = confusion_matrix(yte, pred, labels=labels)
    print("confusion matrix (rows = truth)")
    print(f"{'':20s}" + "".join(f"{l[:9]:>10s}" for l in labels))
    for i, l in enumerate(labels):
        print(f"{l:20s}" + "".join(f"{v:10d}" for v in cm[i]))

    # ---------------- zero-day test: hold an attack class OUT ---------- #
    print("\nZERO-DAY TEST - exfiltration is removed from supervised training")
    mask = ytr != "data_exfiltration"
    clf_zd = RandomForestClassifier(n_estimators=250, min_samples_leaf=2,
                                    class_weight="balanced_subsample",
                                    n_jobs=-1, random_state=0)
    clf_zd.fit(Xtr_s[mask], ytr[mask])
    zd = yte == "data_exfiltration"
    missed = (clf_zd.predict(Xte_s[zd]) == "benign").mean()
    print(f"  supervised model calls {missed:.1%} of unseen exfiltration "
          f"flows benign - it cannot detect what it never saw")

    # ---------------- unsupervised autoencoder safety net -------------- #
    benign = Xtr_s[ytr == "benign"]
    ae = Autoencoder(Xtr_s.shape[1], hidden=(32, 12), seed=0)
    t0 = time.time()
    hist = ae.fit(benign, epochs=55, batch=256, lr=2e-3)
    print(f"\nAUTOENCODER trained on {len(benign):,} benign flows in "
          f"{time.time()-t0:.1f}s  (MSE {hist[0]:.4f} -> {hist[-1]:.4f})")

    err_tr = ae.reconstruction_error(benign)
    thr = float(np.quantile(err_tr, 0.99))      # 1% benign false-positive budget
    err_te = ae.reconstruction_error(Xte_s)
    flagged = err_te > thr

    is_attack = (yte != "benign").astype(int)
    print(f"  threshold = P99 of benign error = {thr:.4f}")
    print(f"  novelty ROC-AUC (attack vs benign): "
          f"{roc_auc_score(is_attack, err_te):.4f}")
    print(f"  benign false-positive rate: "
          f"{flagged[yte=='benign'].mean():.2%}")
    print("  detection rate by class (no labels used):")
    for cls in labels:
        if cls == "benign":
            continue
        print(f"    {cls:20s} {flagged[yte==cls].mean():6.1%}")

    zd_detect = flagged[zd].mean()
    print(f"\n  >> the autoencoder catches {zd_detect:.1%} of the zero-day "
          f"exfiltration flows the supervised model missed")

    # ---------------- fused decision + triage -------------- #
    proba = clf.predict_proba(Xte_s)
    conf = proba.max(1)
    final = np.where((pred == "benign") & flagged, "anomaly_unknown", pred)

    print("\nALERT TRIAGE QUEUE (top 12 by risk)")
    risk = np.where(final == "benign", 0.0,
                    conf * 60 + (err_te / max(thr, 1e-9)).clip(0, 4) * 10)
    sev_w = np.array([{"critical": 1.0, "high": 0.8, "medium": 0.5,
                       "info": 0.0}.get(SEVERITY.get(f, "high"), 0.6)
                      for f in final])
    risk = risk * (0.4 + 0.6 * sev_w)
    # Diversify the queue: an analyst needs the top of each campaign, not 12
    # copies of the loudest one.
    order, per_class = [], {}
    for i in np.argsort(-risk):
        c = final[i]
        if c == "benign" or per_class.get(c, 0) >= 2:
            continue
        per_class[c] = per_class.get(c, 0) + 1
        order.append(i)
        if len(order) == 12:
            break
    print(f"{'risk':>6} {'verdict':20s} {'truth':20s} {'sev':9s} "
          f"{'conf':>5} {'ATT&CK':10s} tactic")
    for i in order:
        cls = final[i]
        tid, tactic = ATTACKS.get(cls, ("T1000", "Unknown / needs analyst"))
        print(f"{risk[i]:6.1f} {cls:20s} {yte[i]:20s} "
              f"{SEVERITY.get(cls,'high'):9s} {conf[i]:5.2f} {tid:10s} {tactic}")

    # ---------------- analyst workload -------------- #
    n_alerts = int((final != "benign").sum())
    tp = int(((final != "benign") & (yte != "benign")).sum())
    print(f"\nSOC WORKLOAD on {len(yte):,} flows")
    print(f"  alerts raised      : {n_alerts:,} ({n_alerts/len(yte):.2%} of traffic)")
    print(f"  true positives     : {tp:,} ({tp/max(1,n_alerts):.1%} alert precision)")
    print(f"  attacks missed     : "
          f"{int(((final=='benign') & (yte!='benign')).sum()):,} "
          f"of {int((yte!='benign').sum()):,}")
    print(f"  per-flow inference : "
          f"{_latency(clf, Xte_s):.3f} ms")


def _latency(clf, X, n=300):
    t0 = time.perf_counter()
    for i in range(n):
        clf.predict(X[i:i + 1])
    return (time.perf_counter() - t0) / n * 1000


if __name__ == "__main__":
    main()
