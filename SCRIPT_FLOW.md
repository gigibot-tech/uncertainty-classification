# Script Flow Guide

## `run_fast_uncertainty_classification.py`

**Purpose:** Distinguish clean/aleatoric/epistemic samples using attribution signals

### 7-Step Pipeline

```
1. LOAD DATA (CIFAR-10N)
   ├─ Get clean_labels (ground truth)
   └─ Get noisy_labels (for aleatoric samples)

2. CREATE UNCERTAINTY GROUPS
   ├─ Clean: well-supported classes, clean labels
   ├─ Aleatoric: noisy_label ≠ clean_label
   └─ Epistemic: under-supported classes (few training samples)

3. EXTRACT FEATURES (DINOv2)
   ├─ Use frozen pretrained model
   └─ Cache features for speed

4. TRAIN MLP CLASSIFIER
   ├─ Small MLP on top of features
   └─ MC-Dropout for uncertainty

5. COMPUTE PREDICTIVE UNCERTAINTY
   ├─ MC-Dropout: entropy, mutual_info
   └─ Baseline: msp_uncertainty

6. COMPUTE ATTRIBUTION SIGNALS (DualXDA)
   ├─ Get supporter attributions
   ├─ Compute: mass, coherence, dominance
   └─ Compute: label_disagreement, concentration, etc.

7. EVALUATE SIGNALS (AUROC)
   ├─ Aleatoric detection (inverse_coherence best)
   ├─ Epistemic detection (dominance best)
   └─ 3-way classification (attribution > predictive)
```

### Key Data Attributes

| Attribute | Purpose |
|-----------|---------|
| `clean_labels` | Ground truth (0-9) |
| `noisy_labels` | Corrupted labels for aleatoric |
| `features` | DINOv2 embeddings (768-dim) |
| `is_clean` | clean_label == noisy_label |
| `group_label` | 0=clean, 1=aleatoric, 2=epistemic |

### Why Each Step?

1. **CIFAR-10N**: Provides both clean and noisy labels
2. **Under-support**: Creates epistemic uncertainty by limiting training samples
3. **DINOv2**: Pretrained features avoid training from scratch
4. **MLP**: Lightweight classifier for fast experiments
5. **MC-Dropout**: Standard predictive uncertainty baseline
6. **DualXDA**: Attribution signals provide interpretable explanations
7. **AUROC**: Measures how well signals detect each uncertainty type

### Configuration (YAML)

```yaml
data:
  noise_type: "worst"                    # Which CIFAR-10N noise
  under_supported_classes: "3,5"         # Classes with few samples
  under_train_per_class: 10              # Samples for epistemic
  regular_train_per_class: 500           # Samples for clean
  eval_per_group: 600                    # Eval samples per group

model:
  dinov2_model: "dinov2_vitb14"          # Feature extractor
  hidden_dim: 256                        # MLP size
  dropout: 0.2                           # MC-Dropout rate

training:
  epochs: 12                             # Training epochs
  learning_rate: 0.001                   # Adam LR
  train_batch_size: 256                  # Batch size
```

### Output

- `per_sample_results.csv` - All signals for each sample
- `auroc_results.csv` - Signal performance
- `classification_results.csv` - 3-way classification F1
- `summary.md` - Human-readable results

---

## `run_fast_uncertainty_classification_v2.py`

Same pipeline but with:
- PyTorch Lightning (auto-GPU, checkpointing)
- MLflow tracking (optional)
- py-experimenter integration (optional)
- Graceful degradation if dependencies missing

Use v2 for production, v1 for quick experiments.