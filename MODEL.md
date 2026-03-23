# MODEL.md — Autoencoder Anomaly Detection Approach

## Overview

NetAnomalyDetector uses a **two-model pipeline** to detect and classify network intrusions in CICIDS2017 flow data:

1. **Autoencoder** (unsupervised) — learns what "normal" network traffic looks like.
2. **Classifier** (supervised) — identifies the specific attack category when an anomaly is detected.

This document explains why this architecture was chosen, how each component works, how the anomaly threshold is selected, what attack categories the system recognises, and the known limitations.

---

## Why an Autoencoder?

Network intrusion detection is fundamentally an **imbalanced problem**: the vast majority of traffic is benign, and attacks are rare, diverse, and constantly evolving. Traditional supervised classifiers struggle because:

- They require labelled examples of every attack type during training.
- They cannot detect novel ("zero-day") attacks absent from the training set.
- Class imbalance causes the model to be biased towards the majority class.

An autoencoder sidesteps these issues by reframing detection as **reconstruction error analysis**:

- The autoencoder is trained **exclusively on benign traffic** to learn a compressed representation of normal network flow patterns.
- At inference time, any flow record is passed through the model. If the reconstruction error (the difference between input and output) is low, the flow resembles the normal traffic the model learned — it is classified as benign.
- If the reconstruction error is high, the flow deviates from the learned normal distribution — it is flagged as anomalous.

This means the model can detect **any** traffic pattern that deviates from the baseline, including attack types it has never seen. The anomaly signal is a continuous score (the MSE), not a binary label, which gives operators flexibility in setting their sensitivity.

## Autoencoder Architecture

The autoencoder uses a symmetric encoder–decoder architecture:

```
Input (N features)
    │
    ├─ Dense(128) → BatchNorm → ReLU → Dropout(0.2)
    ├─ Dense(64)  → BatchNorm → ReLU → Dropout(0.2)
    ├─ Dense(32)  → BatchNorm → ReLU
    │
    ├─ Dense(16)  → BatchNorm → ReLU    ← Bottleneck
    │
    ├─ Dense(32)  → BatchNorm → ReLU
    ├─ Dense(64)  → BatchNorm → ReLU
    ├─ Dense(128) → BatchNorm → ReLU
    │
    └─ Dense(N, linear)                  ← Reconstruction
```

Key design choices:

- **Bottleneck dimension (16)**: forces the model to learn a compressed 16-dimensional representation of ~78 input features. This compression ratio (~5:1) is sufficient to capture the statistical fingerprint of benign traffic without being so tight that the model cannot reconstruct normal flows accurately.

- **Batch normalisation**: CICIDS2017 features span vastly different scales (flow durations in microseconds vs. boolean flags). Even after StandardScaler preprocessing, some features have heavier tails. Batch normalisation stabilises gradients and accelerates convergence.

- **Dropout (20%)**: prevents co-adaptation in the encoder so the model captures the general structure of benign traffic rather than memorising individual flows.

- **Linear output activation**: the scaled features are zero-centred real numbers (not bounded to [0, 1]), so a linear output is appropriate.

- **MSE loss**: reconstruction quality is measured as the mean squared error between input and output, providing a smooth, differentiable anomaly score.

## Threshold Selection Methodology

The anomaly threshold is the decision boundary between "normal" and "anomalous". We derive it empirically:

1. After training the autoencoder on benign traffic, compute the reconstruction error for every record in the **validation set** (also benign-only).
2. Take the **95th percentile** of this error distribution as the threshold.

This means:

- Approximately **5% of truly benign flows** will be flagged as anomalous (false positive rate ≈ 5%). For a security monitoring tool, this is an acceptable trade-off — missing a real attack (false negative) is far more costly than investigating a false alarm.
- The threshold adapts to the specific data distribution rather than relying on an arbitrary constant.
- The value is stored as a JSON file alongside the SavedModel, ensuring it is versioned together with the model artefacts.

**Alternative approaches considered:**

| Method | Pros | Cons |
|--------|------|------|
| Fixed Z-score (e.g. 3σ) | Simple, well-understood | Assumes Gaussian error distribution (often violated) |
| Median Absolute Deviation | Robust to outliers | Less intuitive for stakeholders |
| Learned threshold (validation AUC) | Optimal for known attacks | Requires labelled attack data at threshold-selection time |
| **Percentile (chosen)** | **Data-driven, transparent, no distributional assumption** | **FPR depends on chosen percentile** |

## The Two-Model Pipeline

```
Flow Record
    │
    ▼
┌─────────────────┐
│  StandardScaler  │  (fitted on training benign data only)
└────────┬────────┘
         │
         ▼
┌─────────────────┐     reconstruction
│   Autoencoder   │ ──── error (MSE) ──── > threshold? ── No ── → "Normal"
└────────┬────────┘                             │
         │                                     Yes
         │                                      │
         ▼                                      ▼
┌──────────────────────────────────────────────────┐
│  Classifier (original features + recon error)    │
│  → Softmax over attack categories                │
└──────────────────────┬───────────────────────────┘
                       │
                       ▼
              Attack Category + Confidence
```

**Why two models instead of one?**

1. **Zero-day detection**: The autoencoder flags anything that doesn't look normal, even attack types absent from training. A single supervised classifier can only predict classes it was trained on.

2. **Explainability**: Once a flow is flagged, the classifier tells the analyst *what kind* of attack it likely is — actionable intelligence, not just "something is wrong".

3. **Independent retraining**: New attack categories can be added to the classifier without retraining the autoencoder (and vice versa). The autoencoder's concept of "normal" is stable.

4. **Reconstruction error as a feature**: The classifier receives the original scaled features *plus* the reconstruction error as an additional input. This error is the single most discriminative feature — it encodes how anomalous the flow is from the autoencoder's perspective.

## CICIDS2017 Attack Categories

The dataset contains traffic captured over five days (July 3–7, 2017) at the Canadian Institute for Cybersecurity. Raw labels are mapped to coarse categories:

| Raw Label | Mapped Category | Description |
|-----------|----------------|-------------|
| BENIGN | Normal | Legitimate network traffic |
| FTP-Patator, SSH-Patator | Brute Force | Password guessing attacks |
| DoS slowloris, DoS Slowhttptest, DoS Hulk, DoS GoldenEye | DoS | Denial of service floods |
| Heartbleed | Heartbleed | OpenSSL vulnerability exploit |
| Web Attack – Brute Force, XSS, SQL Injection | Web Attack | Application-layer attacks |
| Infiltration | Infiltration | Lateral movement after initial compromise |
| Bot | Botnet | Command-and-control traffic |
| PortScan | Port Scan | Reconnaissance scanning |
| DDoS | DDoS | Distributed denial of service |

## Feature Preprocessing

CICIDS2017 provides 78 flow-level features extracted by CICFlowMeter. Our preprocessing pipeline:

1. **Concatenate** all eight daily CSV files.
2. **Strip whitespace** from column headers (the CSVs contain leading spaces).
3. **Remove infinities and NaN** rows (< 0.1% of records).
4. **Drop identifier columns** (IP addresses, ports, timestamps, protocol).
5. **Select only numeric columns** — drop any residual text columns.
6. **Clip outliers** at the 99.9th percentile to prevent extreme values from dominating the scaler.
7. **Fit StandardScaler** on the training split of benign traffic only — this prevents data leakage from attack traffic or the test set.

The fitted scaler is serialised with `joblib` and loaded at inference time to ensure the exact same transformation is applied.

## Scaler Consistency

A critical implementation detail: the scaler must be **identical** between training and inference. If the scaler were re-fitted on different data (or not applied at all), the reconstruction error would be meaningless because the input distribution would differ from what the autoencoder was trained on.

Our implementation guarantees this by:
- Fitting the scaler once during autoencoder training.
- Serialising it to `models_store/scaler.joblib`.
- Loading the same serialised scaler at API startup.
- Applying it to every incoming record before prediction.

## Known Limitations

1. **Dataset age**: CICIDS2017 is from 2017. Modern network traffic patterns (QUIC, HTTP/3, encrypted DNS) are not represented. The model may need retraining on contemporary datasets for production use.

2. **Feature dependence on CICFlowMeter**: The 78 features assume flows are extracted by CICFlowMeter or an equivalent tool. Raw packet captures must first be processed into flow records.

3. **Concept drift**: Network baselines evolve over time. The autoencoder's notion of "normal" will degrade unless periodically retrained on fresh benign traffic.

4. **Encrypted traffic**: Flow-level features (packet sizes, timing, flags) are available even for encrypted traffic, but payload-based features are absent. Some attacks that are distinguishable only by payload content may be missed.

5. **Threshold sensitivity**: The 95th-percentile threshold is a reasonable default but may not be optimal for all environments. Production deployments should calibrate the threshold against their own false-positive tolerance.

6. **Class imbalance in classifier**: Some attack categories (e.g., Heartbleed, Infiltration) have very few samples. The classifier's accuracy on these minority classes will be lower.
