# ML-Based Network Intrusion Detection System

Hybrid supervised + unsupervised NIDS over 66k network flows covering six
attack classes mapped to MITRE ATT&CK.

## Why the numbers are believable
A first version of the traffic generator produced **100% accuracy** — the attack
classes were trivially separable. The generator was rewritten so that:
- **38% of every attack class is "stealthy"** — low-and-slow port scans, password
  spraying, application-layer DDoS, paced exfiltration, jittered beacons on common JA3
- **900 benign flows legitimately look hostile** — nightly backups (resemble exfiltration),
  authorised vulnerability scans (resemble port scans), monitoring pollers (resemble beacons), CDN bursts
- **2% label noise**, because SOC ground truth is never perfect

## Results
Supervised (RandomForest, 24 flow features, quantile-normalised):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| benign | 0.982 | 0.997 | 0.989 |
| port_scan | 0.985 | 0.907 | 0.944 |
| ddos | 0.972 | 0.876 | 0.922 |
| brute_force | 0.970 | 0.860 | 0.912 |
| lateral_movement | 0.990 | 0.751 | 0.854 |
| data_exfiltration | 0.924 | 0.784 | 0.848 |
| c2_beacon | 0.875 | 0.808 | 0.840 |

**Accuracy 98.0%, macro-F1 0.901, benign false-positive rate 0.97%.**

## The zero-day argument
A supervised model cannot detect what it has never seen. Removing
`data_exfiltration` from training makes the classifier label **94.9%** of those
flows benign.

A **NumPy autoencoder** (hand-written Adam, leaky-ReLU, trained *only* on benign
traffic) is the safety net:
- novelty ROC-AUC **0.915**
- threshold set at the P99 of benign reconstruction error → **0.97% false-positive budget**
- recovers **41.6%** of the zero-day exfiltration the supervised model missed entirely

## Operational layer
Fused verdicts (`anomaly_unknown` when the classifier says benign but the
autoencoder disagrees), risk-ranked triage queue diversified across campaigns,
MITRE ATT&CK technique + tactic on every alert, and per-flow inference latency.

## Run
```
python main.py
```
