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

**Key Findings**:
- `inverse_coherence` achieves **AUROC=0.72** for aleatoric (noisy label) detection
- `dominance` achieves **AUROC=0.70** for epistemic (under-supported) detection
- Attribution signals provide **interpretable, sample-level explanations** beyond logit-based confidence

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

**Core Modules (used by both v1 and v2):**

```
┌─────────────────────────────────────────────────────────────┐
│                   run_fast_*.py (main)                      │
└────────────┬────────────────────────────────────────────────┘
             │
             ├──> utils.py (seed, device, transforms)
             │
             ├──> data_loader.py
             │    ├─> Loads CIFAR10N dataset
             │    ├─> Extracts DINOv2 features (cached)
             │    └─> Creates splits: train/eval/test
             │
             ├──> models.py
             │    └─> FeatureDropoutMLP (MC-Dropout for predictive uncertainty)
             │
             ├──> attribution_signals.py ⭐
             │    ├─> DualXDATracer (from src/)
             │    └─> Computes: mass, coherence, dominance, etc.
             │
             └──> evaluation.py
                  └─> AUROC, F1, confusion matrix
```

**v2/ Subfolder (professional stack, v2 only):**

```
uq_classification/v2/
├── lightning_module.py    # PyTorch Lightning wrapper (auto-GPU, checkpointing)
├── data_module.py         # Lightning data loading
├── tracking.py            # MLflow/TensorBoard/CSV logging
└── experiment_manager.py  # py-experimenter integration (hyperparameter sweeps)
```

**Data Attributes:**

| Attribute | Source | Purpose |
|-----------|--------|---------|
| `images` | CIFAR10N | Raw 32x32 RGB images |
| `clean_labels` | CIFAR10N | Ground truth labels (0-9) |
| `noisy_labels` | CIFAR10N | Corrupted labels for aleatoric samples |
| `features` | DINOv2 | 768-dim embeddings (cached) |
| `is_clean` | Derived | True if clean_label == noisy_label |
| `uncertainty_type` | Derived | "clean" / "aleatoric" / "epistemic" |

## Attribution Signals Logic

**In `attribution_signals.py`:**

```python
compute_attribution_structure_signals():
  For each sample:
    1. Get DualXDA attributions (supporter weights α_i for each training sample)
    2. Compute interpretable signals:
       
       ALEATORIC INDICATORS (noisy labels):
       - coherence = Σα_i / Σ|α_i|          # Direction agreement: low=conflicting supporters
       - label_disagreement = H(y_i)        # Entropy of supporter labels
       - cross_class_support = fraction     # Supporters from wrong classes
       
       EPISTEMIC INDICATORS (under-supported):
       - dominance = max(|α_i|) / Σ|α_i|    # One supporter dominates? (few supporters)
       - attribution_concentration = Gini   # Attributions concentrated vs spread
       
       BASELINE (logit-equivalent):
       - mass = Σ|α_i| ≈ |logit|            # Total confidence (for comparison)
```

**Key Parameters:**
- `--under_train_per_class`: Samples per class for epistemic uncertainty (default: 10)
- `--regular_train_per_class`: Samples per class for clean data (default: 500)
- `--noise_type`: Label noise type for aleatoric uncertainty (default: "worst")
- `--dinov2_model`: Feature extractor (default: "dinov2_vitb14")

## Mathematical Foundation

**Coherence detects conflicting supporters (aleatoric):**

```
coherence = (Σᵢ αᵢ yᵢ ⟨xᵢ, x⟩) / (Σᵢ |αᵢ yᵢ ⟨xᵢ, x⟩|)
          = signed_sum / absolute_sum
          
- coherence = +1: All supporters agree → Clean
- coherence ≈ 0: Mixed/conflicting supporters → Noisy label (aleatoric)
- coherence = -1: All supporters disagree → Mislabeled
```

**Dominance detects few supporters (epistemic):**

```
dominance = max(|αᵢ|) / Σᵢ|αᵢ|

- dominance ≈ 1: One supporter dominates → Under-supported (epistemic)
- dominance ≈ 0: Many supporters contribute → Well-supported
```

**Mass is logit-equivalent (baseline):**

```
mass = Σᵢ |αᵢ yᵢ ⟨xᵢ, x⟩| ≈ |f(x)| = |logit|  (Representer Theorem)

- High mass ≈ High confidence (but doesn't distinguish aleatoric vs epistemic)
- Low mass ≈ Low confidence
```

**Why attribution signals matter:**
- **Coherence** and **dominance** provide interpretable, sample-level explanations
- They distinguish **why** a sample is uncertain (noisy label vs under-supported)
- Mass alone (like logits) only tells you **how much** uncertainty, not **what kind**

## Results

**Attribution signals distinguish uncertainty types:**

```
Signal Performance (AUROC):
  inverse_coherence:    aleatoric=0.72  ⭐ (detects noisy labels)
  dominance:            epistemic=0.70  ⭐ (detects under-supported)
  inverse_mass:         epistemic=0.95     (logit-equivalent baseline)

3-Way Classification (Macro-F1):
  predictive_only:      0.43
  attribution_only:     0.67 (+55%)  ⭐ (interpretable explanations)
  combined:             0.69
```

**Key insight**: While `mass` performs best (it's equivalent to logits), `coherence` and `dominance` provide **interpretable, sample-level explanations** of **why** samples are uncertain, not just **how much**.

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