# AULC (Area Under Learning Curve) Methodology Explained

## Your Question

> Can we sort training samples by "sparsity score" from DualXDA, then train incrementally (adding 100 samples at a time, starting with sparsest), evaluating on a validation set at each step?
> 
> Or does it always start from a base empty model architecture?

## Answer: Both Approaches Are Valid (But Different)

### Approach 1: **Incremental Training** (What You Described) ✅
**This is the STANDARD approach for data valuation experiments**

```python
# Pseudocode
model = initialize_model()  # Start fresh
sorted_indices = sort_by_sparsity_score(train_data, dualxda_attributions)

for i in range(0, len(sorted_indices), batch_size=100):
    # Add next 100 samples
    current_batch = sorted_indices[i:i+100]
    labeled_pool.extend(current_batch)
    
    # Train model on CUMULATIVE labeled pool
    model = train_from_scratch(model_architecture, labeled_pool, epochs=10)
    
    # Evaluate on FIXED validation set
    accuracy = evaluate(model, validation_set)
    learning_curve.append(accuracy)

# Calculate AULC
aulc = np.trapz(learning_curve, x=cumulative_sample_counts)
```

**Key Points:**
- ✅ **Start from scratch each round** (reinitialize model weights)
- ✅ **Cumulative training**: Each round trains on ALL previously selected samples
- ✅ **Fixed validation set**: Same 100-1000 images throughout
- ✅ **Measures data efficiency**: How quickly does accuracy improve with more data?

### Approach 2: **Continual/Online Learning** (Alternative)
**Less common for data valuation, but valid for other scenarios**

```python
model = initialize_model()
sorted_indices = sort_by_sparsity_score(train_data, dualxda_attributions)

for i in range(0, len(sorted_indices), batch_size=100):
    current_batch = sorted_indices[i:i+100]
    
    # Continue training existing model (no reset)
    model = continue_training(model, current_batch, epochs=5)
    
    accuracy = evaluate(model, validation_set)
    learning_curve.append(accuracy)
```

**Key Points:**
- Model weights carry over between rounds
- Only trains on NEW samples each round
- Can lead to catastrophic forgetting
- **NOT standard for AULC experiments**

---

## What Your Current Code Does

Looking at `run_active_learning.py` (lines 80-135):

```python
def train_model(self, labeled_indices, train_dataset, epochs=10):
    """Train model on labeled data."""
    # Create model
    model = create_mc_dropout_model(...)  # ← FRESH MODEL each time
    
    # Create labeled subset loader
    labeled_subset = torch.utils.data.Subset(train_dataset, labeled_indices.tolist())
    
    # Train from scratch
    for epoch in range(epochs):
        # ... training loop ...
    
    return model
```

**Your code ALREADY does Approach 1 correctly!** ✅

Each round:
1. Creates a **new model** (line 93-97)
2. Trains on **all labeled samples so far** (line 100)
3. Evaluates on **fixed test set** (line 137-161)

---

## How to Adapt for DualXDA Sparsity-Based Selection

### Current Flow (Active Learning)
```
Round 1: Train on random 100 → Query uncertain 100 → Add to pool
Round 2: Train on 200 → Query uncertain 100 → Add to pool
Round 3: Train on 300 → Query uncertain 100 → Add to pool
...
```

### DualXDA Sparsity Flow (Data Valuation)
```
Pre-compute: Train full model → Compute DualXDA attributions → Sort by sparsity

Round 1: Train on sparsest 100 samples
Round 2: Train on sparsest 200 samples (100 + next 100)
Round 3: Train on sparsest 300 samples (200 + next 100)
...
```

### Implementation

```python
def run_data_valuation_aulc(self, sparsity_scores):
    """
    AULC experiment using pre-computed sparsity scores.
    
    Args:
        sparsity_scores: [N_train] tensor of sparsity scores from DualXDA
                        Higher = sparser = more valuable
    
    Returns:
        accuracies: List of accuracies at each step
        sample_counts: List of cumulative sample counts
    """
    # Sort training indices by sparsity (descending)
    sorted_indices = torch.argsort(sparsity_scores, descending=True).numpy()
    
    accuracies = []
    sample_counts = []
    
    # Incremental training
    for i in range(0, len(sorted_indices), self.query_size):
        # Cumulative labeled pool
        current_labeled = sorted_indices[:i + self.query_size]
        sample_counts.append(len(current_labeled))
        
        print(f"\nTraining on {len(current_labeled)} samples...")
        
        # Train from scratch on cumulative pool
        model = self.train_model(
            current_labeled, 
            train_dataset, 
            epochs=self.epochs_per_round
        )
        
        # Evaluate on fixed validation set
        accuracy = self.evaluate_model(model, validation_loader)
        accuracies.append(accuracy)
        
        print(f"Accuracy: {accuracy:.2f}%")
    
    return accuracies, sample_counts
```

---

## Key Differences: Active Learning vs Data Valuation

| Aspect | Active Learning (Your Current Code) | Data Valuation (DualXDA Sparsity) |
|--------|-------------------------------------|-----------------------------------|
| **Selection** | Query uncertain samples each round | Pre-sort ALL samples once |
| **Model Dependency** | Needs model to query | Independent of training |
| **Ordering** | Changes each round | Fixed ordering |
| **Goal** | Minimize labeling cost | Measure data quality |
| **When to Use** | Unlabeled data available | All data labeled, want to rank |

---

## Sparsity Score from DualXDA

From `dualxda_axioms.py` (lines 76-94):

```python
def compute_axiom_signals(attr: torch.Tensor, th: AxiomThresholds):
    """
    attr: [B, N_train] signed DualDA attributions
    
    Returns:
        mass: sum_i |T_i|  ← Total influence
        signal: |sum_i T_i|  ← Net influence
        dominance: max_i|T_i| / mass  ← Sparsity!
    """
    abs_attr = attr.abs()
    mass = abs_attr.sum(dim=1)
    signal = attr.sum(dim=1).abs()
    dom_val, dom_idx = abs_attr.max(dim=1)
    dominance = dom_val / (mass + eps)  # ← This is sparsity!
```

**Sparsity Score Options:**

1. **Dominance** (recommended): `max|T_i| / sum|T_i|`
   - High = Few training points dominate
   - Sparse = Easier to explain
   - Range: [0, 1]

2. **Mass** (alternative): `sum|T_i|`
   - High = Strong total influence
   - Not necessarily sparse

3. **Signal/Mass ratio** (coherence): `|sum T_i| / sum|T_i|`
   - High = Consistent direction
   - Low = Conflicting influences (tug of war!)

---

## Complete Example: DualXDA → AULC

```python
# Step 1: Train full model and compute DualXDA attributions
model = train_full_model(all_training_data)
dualda_tracer = DualXDATracer(model, train_dataset)

# Step 2: Compute sparsity for each training sample
sparsity_scores = []
for x, y in train_dataset:
    attr = dualda_tracer.attribute(x)  # [N_train] attributions
    signals = compute_axiom_signals(attr.unsqueeze(0), thresholds)
    sparsity = signals['dominance'][0]  # Sparsity score
    sparsity_scores.append(sparsity)

sparsity_scores = torch.tensor(sparsity_scores)

# Step 3: Run AULC experiment
accuracies, counts = run_data_valuation_aulc(sparsity_scores)

# Step 4: Calculate AULC
aulc = np.trapz(accuracies, x=counts / counts[-1])
print(f"AULC with DualXDA sparsity ordering: {aulc:.2f}")
```

---

## Answer to Your Specific Questions

### Q1: "Do we sort by sparsity score?"
**Yes!** Use `dominance = max|T_i| / sum|T_i|` from DualXDA attributions.

### Q2: "Train on 100 samples, then add next 100?"
**Yes!** But train from scratch each time on the cumulative pool (100, then 200, then 300...).

### Q3: "Evaluate on independent validation set?"
**Yes!** Use a fixed validation set (100-1000 images) that never changes.

### Q4: "Or always from empty model?"
**Yes, always from scratch!** Each round:
- Reinitialize model weights
- Train on cumulative labeled pool
- Evaluate on same validation set

This measures **data efficiency**: how quickly accuracy improves with more (carefully selected) data.

---

## Expected Results

If DualXDA sparsity is a good data quality metric:

```
Random ordering:     AULC = 65.2
Uncertainty (MC):    AULC = 71.8
DualXDA sparsity:    AULC = 78.5  ← Should be highest!
```

Higher AULC = Faster convergence = Better sample selection = Sparsity correlates with data value!

---

## Summary

✅ **Your understanding is correct!**
✅ **Your current code structure is right** (trains from scratch each round)
✅ **Just need to replace active querying with pre-sorted sparsity ordering**
✅ **Validation set should be fixed and independent**

The key insight: AULC measures **how efficiently** you can reach high accuracy by selecting training samples in a smart order. DualXDA sparsity gives you that smart order!