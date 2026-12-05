# DISC-Net

This repository provides the core PyTorch implementation of **DISC-Net**, a Decoupled Interaction and Scale-Consistent Network for financial time series forecasting.

## Repository Structure

```text
DISC_Net/
├── model_utils/
│   ├── linear_model.py
│   ├── multigranularity_model.py
│   ├── losses.py
│   └── __init__.py
├── data/
├── README.md
└── .idea/
```

## Requirements

- Python
- PyTorch

Install PyTorch:

```bash
pip install torch
```

## Model Architecture

DISC-Net consists of three main components:

- **Cycle–Trend–Residual Structure (CTRS):** Decomposes input sequences into trend, cycle, and residual components to capture distinct temporal patterns.
- **Structural Interaction Fusion (Fusion):** Constructs first- and second-order polynomial features to model interactions among the decomposed temporal components.
- **Regime-Adaptive Multi-Granularity Correction (Correction):** Integrates fine- and coarse-grained predictions through an adaptive gating mechanism to improve prediction consistency across temporal scales.

The model also incorporates a multi-granularity consistency objective, which combines prediction loss, auxiliary branch supervision, and an adaptive consistency constraint.

## Core Implementation

| File | Description |
|---|---|
| `linear_model.py` | CTRS decomposition, polynomial feature fusion, and model construction. |
| `multigranularity_model.py` | Multi-granularity modeling and adaptive prediction correction. |
| `losses.py` | Multi-granularity consistency loss and objective construction. |

## Basic Usage

Initialize DISC-Net and perform a forward pass:

```python
import torch
from model_utils.linear_model import build_model

model = build_model(
    model_name="cycletrend_sscnn_mg",
    seq_len=30,
    pred_len=1,
    feature_dim=2
)

x = torch.randn(4, 30, 2)
outputs = model(x)

predictions = outputs["pred"]
print(predictions.shape)
```

To construct the multi-granularity consistency objective:

```python
from model_utils.losses import build_criterion

criterion = build_criterion("mg_consistency")
targets = torch.randn(4, 1)

loss, loss_info = criterion(outputs, targets)
```

## Notes

This repository focuses on the core model architecture and its associated learning objective. Data preprocessing, experiment management, and complete training and evaluation pipelines are not included in the released implementation.
Core implementation of DISC-Net.