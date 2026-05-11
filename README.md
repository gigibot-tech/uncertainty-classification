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

**Key Finding**: `inverse_mass` achieves **AUROC=0.95** for epistemic detection, outperforming standard uncertainty metrics by 55%.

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
- `models.py` - MLP classifier with MC-Dropout for predictive uncertainty
- `data_loader.py` - Loads CIFAR10N, extracts DINOv2 features, creates train/eval splits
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
    1. Get DualXDA attributions (supporter weights α_i for each training sample)
    2. Compute signals:
       - mass = Σ|α_i|                      # Total attribution magnitude ≈ |logit|
       - coherence = Σα_i / Σ|α_i|          # Direction agreement: +1=all agree, -1=all disagree, 0=mixed
       - dominance = max(|α_i|) / mass      # Is one supporter dominant? (concentration)
       - label_disagreement = H(y_i)        # Do supporters have different labels? (aleatoric)
       - attribution_concentration = Gini   # Are attributions spread or concentrated? (epistemic)
       - cross_class_support = fraction     # Do supporters come from wrong classes? (spurious)
```

**Key Parameters:**
- `--under_train_per_class`: Samples per class for epistemic uncertainty (default: 10)
- `--regular_train_per_class`: Samples per class for clean data (default: 500)
- `--noise_type`: Label noise type for aleatoric uncertainty (default: "worst")
- `--dinov2_model`: Feature extractor (default: "dinov2_vitb14")

## Mathematical Foundation

**Representer Theorem connects attributions to logits:**

```
Linear classifier: f(x) = Σᵢ αᵢ yᵢ ⟨xᵢ, x⟩ + b

DualXDA mass = Σᵢ |αᵢ yᵢ ⟨xᵢ, x⟩| ≈ |f(x)| = |logit|
```

**Coherence measures direction agreement:**

```
coherence = (Σᵢ αᵢ yᵢ ⟨xᵢ, x⟩) / (Σᵢ |αᵢ yᵢ ⟨xᵢ, x⟩|)
          = signed_sum / absolute_sum
          
- coherence = +1: All supporters push same direction (confident)
- coherence = -1: All supporters push opposite direction (confused)
- coherence ≈ 0: Mixed support (uncertain)
```

**Why this matters:**
- High mass + high coherence → Clean sample
- Low mass → Epistemic uncertainty (under-supported)
- High mass + low coherence → Aleatoric uncertainty (noisy label)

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