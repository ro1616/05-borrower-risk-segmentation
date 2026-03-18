# Borrower Risk Segmentation (Financial ML)

Unsupervised ML pipeline that segments 50,000 loan applicants into risk-tiered borrower clusters using K-Means, with automated optimal-k selection via Elbow Method and Silhouette Score.

## Overview

Lenders and credit risk teams need to understand the distribution of their applicant pool — not just individual scores. This project segments applicants into 4 distinct risk tiers (Prime, Near-Prime, Subprime, High-Risk), providing actionable insights for portfolio risk management and targeted lending strategy.

## Key Features

- Automated optimal cluster selection (Elbow + Silhouette)
- Meaningful label assignment via cluster-level credit score ranking
- Outputs: segmented CSV + cluster summary + visualisations
- Synthetic data generator for instant demo (no data needed)

## Results

| Tier | Avg Credit Score | Avg DTI | Count |
|------|-----------------|---------|-------|
| Prime Borrower | ~780 | ~0.18 | ~12,500 |
| Near-Prime | ~680 | ~0.38 | ~15,000 |
| Subprime | ~580 | ~0.72 | ~13,500 |
| High-Risk | ~450 | ~1.20 | ~9,000 |

## Project Structure

```
05-borrower-risk-segmentation/
├── segment.py        # Full pipeline: load → scale → cluster → label → export
├── requirements.txt
├── data/             # Place loan_applicants.csv here
└── outputs/          # Generated: CSVs + plots
```

## Setup

```bash
pip install -r requirements.txt
python segment.py
```

## Tech Stack

Python · scikit-learn (KMeans) · pandas · NumPy · Matplotlib · StandardScaler
