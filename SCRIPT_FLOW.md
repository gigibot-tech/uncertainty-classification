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
---

## Key Function Reference

### `sample_indices_for_fast_pilot()`

**Purpose:** Creates uncertainty groups by manipulating training set composition

**How it works:**
```python
# Uses CIFAR-10N dataset columns:
dataset.clean_labels  # Ground truth (0-9)
dataset.noisy_labels  # Corrupted labels (human annotation errors)

# Creates 3 groups:
1. CLEAN: 
   - From well-supported classes (e.g., 0,1,2,4,6,7,8,9)
   - Where clean_label == noisy_label
   - Many training samples (e.g., 500 per class)

2. ALEATORIC:
   - From well-supported classes
   - Where clean_label != noisy_label (noisy annotation)
   - Simulates label noise / annotation errors

3. EPISTEMIC:
   - From under-supported classes (e.g., 3,5)
   - Where clean_label == noisy_label (correct label)
   - Few training samples (e.g., 10 per class)
   - Simulates out-of-distribution / rare classes
```

**Key insight:** We don't compute aleatoric/epistemic mathematically. We **create** them by:
- Aleatoric: Using samples with noisy labels (dataset provides this)
- Epistemic: Artificially limiting training data for some classes

### `maybe_load_or_compute_feature_cache()`

**Purpose:** Extract DINOv2 features once, cache them, reuse them

**How it works:**
```python
# Input: Raw images (32x32 RGB)
# Output: Features (768-dim vectors)

if cache_exists:
    features = load_from_disk()  # Fast
else:
    features = dinov2_model(images)  # Slow (once)
    save_to_disk(features)
```

**Why:** Avoid recomputing CNN forward pass every epoch

### `train_feature_model()`

**Purpose:** Train MLP classifier on cached features

**How it works:**
```python
# Input: Features (768-dim), Labels (0-9)
# Output: Trained MLP with MC-Dropout

model = MLP(input_dim=768, hidden_dim=256, output_dim=10, dropout=0.2)

for epoch in range(12):
    for batch in dataloader:
        logits = model(features)
        loss = cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
```

**Why MLP:** Need dropout for MC-Dropout uncertainty

### `calculate_mc_dropout_uncertainty()`

**Purpose:** Compute predictive uncertainty via Monte Carlo Dropout

**How it works:**
```python
# Run model multiple times with dropout enabled
predictions = []
for _ in range(20):  # mc_passes
    model.enable_dropout()  # Keep dropout on during inference
    pred = model(features)
    predictions.append(pred)

# Compute uncertainty metrics
mean_pred = mean(predictions)
entropy = -sum(p * log(p))  # Predictive entropy
mutual_info = entropy - mean(entropy_per_pass)  # Epistemic uncertainty
```

**Output:** Baseline uncertainty (doesn't distinguish aleatoric vs epistemic well)

### `compute_attribution_structure_signals()`

**Purpose:** Compute interpretable attribution signals via DualXDA

**How it works:**
```python
# For each eval sample:
1. Get DualXDA attributions (supporter weights α_i)
2. Compute signals:
   
   mass = Σ|α_i|  # Total attribution magnitude
   coherence = Σα_i / Σ|α_i|  # Direction agreement
   dominance = max(|α_i|) / Σ|α_i|  # Concentration
   
   # Check supporter labels
   label_disagreement = entropy(supporter_labels)
   noisy_support_ratio = fraction_with_noisy_labels
   cross_class_support = fraction_from_wrong_class
```

**Key insight:** These signals use **training set properties** (supporter labels, class distribution) to explain **why** a sample is uncertain.

### `binary_auroc()`

**Purpose:** Measure how well a signal detects a specific uncertainty type

**How it works:**
```python
# For each signal (e.g., inverse_coherence):
# Treat one group as positive, others as negative

# Example: Detecting aleatoric
positive = (group_label == ALEATORIC)  # True for aleatoric samples
negative = (group_label != ALEATORIC)  # True for clean + epistemic

# Higher signal value should correlate with positive class
auroc = roc_auc_score(positive, signal_values)

# AUROC = 0.72 means:
# 72% chance signal ranks random aleatoric sample 
# higher than random non-aleatoric sample
```

**Interpretation:**
- AUROC = 0.5: Random (no signal)
- AUROC = 0.7: Good detector
- AUROC = 0.9: Excellent detector
