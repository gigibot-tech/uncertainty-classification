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
   ├─ Use frozen pretrained model (no backprop)
   ├─ Cache features for speed
   └─ WHY? Avoid training CNN from scratch (slow, needs lots of data)

4. TRAIN MLP CLASSIFIER
   ├─ Small MLP on top of features
   ├─ MC-Dropout for uncertainty
   └─ WHY? Fast to train, good enough for feature-level classification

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

### Why DINOv2 + MLP Architecture?

**Problem:** Training a CNN from scratch on CIFAR-10 is:
- Slow (hours of GPU time)
- Data-hungry (needs augmentation, regularization)
- Overkill for uncertainty experiments

**Solution:** Two-stage architecture
```
Images → [DINOv2 frozen] → Features → [MLP trainable] → Predictions
         ^^^^^^^^^^^^^^^^              ^^^^^^^^^^^^^^^^
         Pretrained (free)             Fast to train (minutes)
```

**Benefits:**
1. **Speed**: Extract features once, cache them, train MLP in minutes
2. **Quality**: DINOv2 features are better than training from scratch
3. **Focus**: Experiment with uncertainty methods, not CNN training
4. **Reproducibility**: Frozen features = consistent experiments

**FeatureDataset Purpose:**
```python
# Instead of loading images every epoch:
for epoch in range(100):
    for images, labels in dataloader:  # Slow: load + transform images
        features = dinov2(images)       # Slow: forward pass through CNN
        logits = mlp(features)          # Fast: small MLP

# We do this:
features = dinov2(all_images)           # Once: extract all features
cache_features(features)                # Save to disk
for epoch in range(100):
    for features, labels in dataloader: # Fast: load cached features
        logits = mlp(features)          # Fast: small MLP
```

**Why MLP (not SVM or Linear)?**
- Need MC-Dropout for predictive uncertainty
- Need differentiable model for DualXDA attributions
- MLP with dropout is simplest model that satisfies both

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

---

## Object-Oriented Refactoring Considerations

The current scripts are **procedural** (step-by-step functions). This works well for research experiments where you need to:
- See exactly what happens at each step
- Easily modify/skip steps during development
- Debug intermediate outputs

**Potential OO Design:**

```python
class UncertaintyExperiment:
    """Encapsulates entire experiment pipeline."""
    
    def __init__(self, config: dict):
        self.config = config
        self.data_manager = DataManager(config)
        self.feature_extractor = FeatureExtractor(config)
        self.model_trainer = ModelTrainer(config)
        self.signal_computer = SignalComputer(config)
        self.evaluator = Evaluator(config)
    
    def run(self) -> ExperimentResults:
        """Run full pipeline."""
        data = self.data_manager.load_and_split()
        features = self.feature_extractor.extract(data)
        model = self.model_trainer.train(features)
        signals = self.signal_computer.compute(model, features)
        results = self.evaluator.evaluate(signals, data.labels)
        return results

# Usage
experiment = UncertaintyExperiment(config)
results = experiment.run()
```

**Trade-offs:**
- ✅ Cleaner for production pipelines
- ✅ Easier to swap components (e.g., different feature extractors)
- ✅ Better for unit testing
- ❌ Harder to debug intermediate steps
- ❌ More boilerplate for research experiments
- ❌ Less flexible for ad-hoc modifications

**Recommendation:** Keep v1 procedural for research, use OO for v2 production pipeline (which already uses Lightning's OO design).