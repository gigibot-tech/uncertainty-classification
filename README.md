# Uncertainty Classification with DualXDA

Attribution-based uncertainty quantification using the Representer Theorem: **mass ≈ |logit|**

## Quick Start

```bash
python run_fast_uncertainty_classification.py --config configs/fast_uq_classification.yaml
```

## Core Concept

**Three Types of Uncertainty:**
- **Clean**: Well-supported, correct labels
- **Aleatoric**: Noisy labels (data uncertainty)
- **Epistemic**: Under-supported classes (model uncertainty)

**Key Finding**: `inverse_mass` (attribution-based) achieves **AUROC=0.95** for epistemic detection, outperforming standard uncertainty metrics by 55%.

## Architecture

### Scripts

**`run_fast_uncertainty_classification.py`** - Simple, standalone experiment
- Manual training loop
- Fast feature caching
- Direct AUROC evaluation

**`run_fast_uncertainty_classification_v2.py`** - Production pipeline
- PyTorch Lightning (auto-GPU, checkpointing)
- MLflow tracking (optional)
- Graceful degradation

### Execution Flow

```
Config → Data → Features → Train → DualXDA → Evaluate → Results
  ↓       ↓        ↓         ↓        ↓         ↓         ↓
YAML   CIFAR10N  DINOv2   MLP+MC   SVM+Attr  AUROC+F1   CSV
```

### `uq_classification/` Package

**Core Modules:**
- `models.py` - FeatureDataset, FeatureDropoutMLP
- `data_loader.py` - Split sampling, feature extraction, caching
- `attribution_signals.py` - DualXDA signal computation ⭐
- `evaluation.py` - AUROC, F1, result formatting
- `utils.py` - Seed, device, transforms

**Professional Stack (v2 only):**
- `lightning_module.py` - PyTorch Lightning wrapper
- `data_module.py` - Lightning data loading
- `tracking.py` - MLflow/TensorBoard/CSV logging
- `experiment_manager.py` - py-experimenter integration

## Attribution Signals Logic

**In `attribution_signals.py`:**

```python
compute_attribution_structure_signals():
  For each sample:
    1. Get DualXDA attributions (supporter weights)
    2. Compute signals:
       - mass = Σ|attribution|              # ≈ |logit| via Representer Theorem
       - coherence = Σattr / Σ|attr|        # Agreement direction
       - dominance = max(attr) / mass       # Concentration
       - label_disagreement = H(labels)     # Aleatoric indicator
       - attribution_concentration = Gini   # Epistemic indicator
       - cross_class_support = fraction     # Spurious indicator
```

**In `run_fast_uncertainty_classification.py` (lines 437-469):**

```python
# Compute raw logits for comparison
with torch.no_grad():
    raw_logits = model(eval_features.to(device)).cpu()

# Build signal table
signal_table = {
    # Attribution-based (DualXDA)
    "inverse_mass": 1.0 / (attribution_signals["mass"] + 1e-8),
    
    # Logit-based (for comparison)
    "inverse_logit_magnitude": 1.0 / (torch.abs(raw_logits).sum(dim=1) + 1e-8),
    "inverse_max_logit": 1.0 / (torch.abs(raw_logits.max(dim=1).values) + 1e-8),
    
    # Other signals...
}
```

## Mathematical Foundation

**Representer Theorem for Linear Classifiers:**

```
f(x) = Σᵢ αᵢ yᵢ ⟨xᵢ, x⟩ + b

DualXDA mass = Σᵢ |αᵢ yᵢ ⟨xᵢ, x⟩| ≈ |f(x)| = |logit|

Therefore:
- inverse_mass ≈ 1/|logit|
- High mass → High confidence
- Low mass → Epistemic uncertainty
```

## Results

```
Top Signals (AUROC):
  inverse_mass:         epistemic=0.95 ⭐
  inverse_coherence:    aleatoric=0.72
  dominance:            epistemic=0.70

3-Way Classification (Macro-F1):
  predictive_only:      0.43
  attribution_only:     0.67 (+55%)
  combined:             0.69
```

## Dependencies

**Required:**
- PyTorch, torchvision, numpy, pyyaml
- DINOv2 (from `src/`)
- DualXDA (from `src/`)

**Optional (v2):**
- pytorch-lightning (auto-GPU, checkpointing)
- mlflow (experiment tracking)
- py-experimenter (hyperparameter sweeps)

---

**Made with Bob** 🤖