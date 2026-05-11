y # AURC CSV Export Guide

## Overview

Both AURC analysis scripts now automatically export detailed per-sample data to CSV files for in-depth analysis. This allows you to:

1. **Inspect individual samples** - See which samples were classified correctly/incorrectly
2. **Analyze coverage decisions** - Understand which samples were included/excluded at each threshold
3. **Debug model behavior** - Identify patterns in misclassifications
4. **Compare methods** - Analyze differences between baseline and surgical approaches

---

## 📊 CSV Files Generated

### 1. **Sample Details CSV** (`{method}_sample_details.csv`)

**Purpose**: Complete per-sample breakdown with coverage inclusion flags

**Columns**:
- `sample_idx`: Sample index (0 to N-1)
- `ground_truth`: True label
- `predicted`: Model's predicted label
- `correct`: Boolean (1 = correct, 0 = incorrect)
- `confidence`: Maximum softmax probability (for baselines) or inverse uncertainty (for modern methods)
- `uncertainty_score`: Raw uncertainty/relevance score used for ranking
- `rank`: Rank by confidence (1 = most confident, N = least confident)
- `included_at_10pct`: Boolean (1 = included at 10% coverage, 0 = excluded)
- `included_at_20pct`: Boolean (1 = included at 20% coverage, 0 = excluded)
- ... (continues for 30%, 40%, 50%, 60%, 70%, 80%, 90%, 100%)

**Example**:
```csv
sample_idx,ground_truth,predicted,correct,confidence,uncertainty_score,rank,included_at_10pct,included_at_20pct,...
0,3,3,1,0.9876,0.0124,1,1,1,...
1,7,7,1,0.9823,0.0177,2,1,1,...
2,5,8,0,0.9801,0.0199,3,1,1,...
...
```

**Use Cases**:
- Find all misclassified samples: `df[df['correct'] == 0]`
- Analyze samples excluded at 80% coverage: `df[df['included_at_80pct'] == 0]`
- Compare confidence of correct vs incorrect predictions
- Identify "hard" samples (low confidence but correct)

---

### 2. **Coverage Summary CSV** (`{method}_coverage_summary.csv`)

**Purpose**: Aggregate statistics at each coverage threshold

**Columns**:
- `coverage_pct`: Coverage percentage (10, 20, ..., 100)
- `n_samples_included`: Number of samples included at this coverage
- `n_correct`: Number of correct predictions among included samples
- `n_incorrect`: Number of incorrect predictions among included samples
- `accuracy`: Accuracy of included samples
- `error_rate`: Error rate of included samples (1 - accuracy)
- `mean_uncertainty`: Average uncertainty score of included samples
- `max_uncertainty`: Maximum uncertainty among included samples
- `min_uncertainty`: Minimum uncertainty among included samples

**Example**:
```csv
coverage_pct,n_samples_included,n_correct,n_incorrect,accuracy,error_rate,mean_uncertainty,max_uncertainty,min_uncertainty
10,1000,980,20,0.9800,0.0200,0.0150,0.0250,0.0050
20,2000,1940,60,0.9700,0.0300,0.0180,0.0350,0.0050
30,3000,2880,120,0.9600,0.0400,0.0210,0.0450,0.0050
...
```

**Use Cases**:
- Plot accuracy vs coverage curves
- Identify optimal coverage threshold for target accuracy
- Compare uncertainty distributions across coverage levels
- Validate AURC calculations

---

## 🔍 Analysis Examples

### Example 1: Find Misclassified Samples with High Confidence

```python
import pandas as pd

# Load sample details
df = pd.read_csv('results/aurc_benchmark/dinov2_surgical_sample_details.csv')

# Find confident mistakes (high confidence but wrong)
confident_mistakes = df[(df['correct'] == 0) & (df['confidence'] > 0.9)]

print(f"Found {len(confident_mistakes)} confident mistakes")
print(confident_mistakes[['sample_idx', 'ground_truth', 'predicted', 'confidence']])
```

### Example 2: Compare Baseline vs Surgical Score

```python
import pandas as pd
import matplotlib.pyplot as plt

# Load both methods
baseline = pd.read_csv('results/aurc_benchmark/vgg16_msp_sample_details.csv')
surgical = pd.read_csv('results/aurc_benchmark/dinov2_surgical_sample_details.csv')

# Find samples where surgical score improved ranking
# (moved incorrect samples to lower confidence)
baseline_incorrect = baseline[baseline['correct'] == 0]['sample_idx'].values
surgical_incorrect = surgical[surgical['correct'] == 0]['sample_idx'].values

# Compare ranks for shared incorrect samples
shared_incorrect = set(baseline_incorrect) & set(surgical_incorrect)

for idx in list(shared_incorrect)[:10]:  # Show first 10
    baseline_rank = baseline[baseline['sample_idx'] == idx]['rank'].values[0]
    surgical_rank = surgical[surgical['sample_idx'] == idx]['rank'].values[0]
    
    if surgical_rank > baseline_rank:  # Surgical pushed it down (better)
        print(f"Sample {idx}: Baseline rank {baseline_rank} → Surgical rank {surgical_rank} ✅")
```

### Example 3: Analyze Coverage Decisions

```python
import pandas as pd

# Load sample details
df = pd.read_csv('results/aurc_benchmark/dinov2_surgical_sample_details.csv')

# Find samples excluded at 80% but included at 90%
excluded_80 = df[df['included_at_80pct'] == 0]
included_90 = df[df['included_at_90pct'] == 1]
marginal_samples = pd.merge(excluded_80, included_90, on='sample_idx')

print(f"Marginal samples (80-90% coverage): {len(marginal_samples)}")
print(f"Accuracy of marginal samples: {marginal_samples['correct'].mean():.2%}")
print(f"Mean uncertainty: {marginal_samples['uncertainty_score'].mean():.4f}")
```

### Example 4: Identify Spurious Patterns

```python
import pandas as pd

# Load sample details
df = pd.read_csv('results/aurc_benchmark/dinov2_surgical_sample_details.csv')

# Find samples that are:
# 1. Incorrect (spurious features likely)
# 2. High confidence (model is fooled)
# 3. Included at high coverage (not filtered out)
spurious_candidates = df[
    (df['correct'] == 0) & 
    (df['confidence'] > 0.85) & 
    (df['included_at_70pct'] == 1)
]

print(f"Potential spurious feature samples: {len(spurious_candidates)}")
print(spurious_candidates[['sample_idx', 'ground_truth', 'predicted', 'confidence', 'rank']])

# These samples should be investigated:
# - Visualize the images
# - Check for spurious correlations
# - Consider for surgical fine-tuning
```

---

## 📁 File Locations

### Desktop/GigiApps/dtag (Modern Codebase)

**Script**: `experiments/run_aurc_benchmark.py`

**Output Directory**: `results/aurc_benchmark/`

**Files Generated**:
```
results/aurc_benchmark/
├── vgg16_msp_sample_details.csv
├── vgg16_msp_coverage_summary.csv
├── resnet50_msp_sample_details.csv
├── resnet50_msp_coverage_summary.csv
├── dinov2_mcdropout_sample_details.csv
├── dinov2_mcdropout_coverage_summary.csv
├── dinov2_surgical_sample_details.csv
├── dinov2_surgical_coverage_summary.csv
├── vgg16_baseline.json
├── resnet50_baseline.json
├── dinov2_mcdropout.json
├── dinov2_surgical.json
└── aurc_comparison.png
```

### dtag_rotber_agent (Legacy Codebase)

**Script**: `experiments/4_axiom_alignment/in+postprocess_surgical/aurc_analysis.py`

**Function**: `save_sample_details_csv(predictions, labels, confidences, output_dir, filename_prefix)`

**Usage**:
```python
from aurc_analysis import calculate_aurc_detailed, save_sample_details_csv

# Calculate AURC
results = calculate_aurc_detailed(predictions, labels, confidences)

# Save CSV files
save_sample_details_csv(
    predictions=predictions,
    labels=labels,
    confidences=confidences,
    output_dir="results/surgical_validation/",
    filename_prefix="baseline_model"
)
```

---

## 🎯 Key Insights from CSV Analysis

### 1. **Selective Prediction Quality**

The CSV files reveal how well the model can identify its own errors:

- **Good selective prediction**: Incorrect samples have low confidence (high rank numbers)
- **Poor selective prediction**: Incorrect samples have high confidence (low rank numbers)

### 2. **Coverage vs Accuracy Trade-off**

Coverage summary shows the accuracy at each threshold:

```python
summary = pd.read_csv('coverage_summary.csv')
plt.plot(summary['coverage_pct'], summary['accuracy'])
plt.xlabel('Coverage (%)')
plt.ylabel('Accuracy')
plt.title('Accuracy vs Coverage Trade-off')
```

### 3. **Uncertainty Calibration**

Compare uncertainty scores between correct and incorrect predictions:

```python
df = pd.read_csv('sample_details.csv')
correct_uncertainty = df[df['correct'] == 1]['uncertainty_score']
incorrect_uncertainty = df[df['correct'] == 0]['uncertainty_score']

print(f"Mean uncertainty (correct): {correct_uncertainty.mean():.4f}")
print(f"Mean uncertainty (incorrect): {incorrect_uncertainty.mean():.4f}")
print(f"Separation: {incorrect_uncertainty.mean() - correct_uncertainty.mean():.4f}")
```

**Good calibration**: Incorrect predictions have significantly higher uncertainty

### 4. **Method Comparison**

Compare which samples each method gets wrong:

```python
baseline = pd.read_csv('vgg16_msp_sample_details.csv')
surgical = pd.read_csv('dinov2_surgical_sample_details.csv')

# Samples baseline gets wrong but surgical gets right
baseline_wrong = set(baseline[baseline['correct'] == 0]['sample_idx'])
surgical_wrong = set(surgical[surgical['correct'] == 0]['sample_idx'])

improved = baseline_wrong - surgical_wrong
degraded = surgical_wrong - baseline_wrong

print(f"Surgical improved: {len(improved)} samples")
print(f"Surgical degraded: {len(degraded)} samples")
print(f"Net improvement: {len(improved) - len(degraded)} samples")
```

---

## 🚀 Integration with Surgical Fine-Tuning

### Workflow

1. **Run AURC Benchmark**:
   ```bash
   python3 experiments/run_aurc_benchmark.py --compare-all
   ```

2. **Analyze CSV Files**:
   - Identify samples with high uncertainty but correct predictions (aleatoric noise)
   - Identify samples with low uncertainty but incorrect predictions (spurious features)

3. **Select Surgical Targets**:
   ```python
   df = pd.read_csv('dinov2_surgical_sample_details.csv')
   
   # High-priority surgical targets:
   # - Incorrect predictions with high confidence
   surgical_targets = df[
       (df['correct'] == 0) & 
       (df['confidence'] > 0.8)
   ]['sample_idx'].tolist()
   ```

4. **Run Surgical Fine-Tuning**:
   ```bash
   python3 experiments/run_surgical_finetuning.py \
       --target-samples surgical_targets.txt \
       --checkpoint checkpoints/best.pth
   ```

5. **Validate Improvement**:
   - Re-run AURC benchmark on post-surgery model
   - Compare CSV files to verify surgical targets were fixed
   - Check that overall AURC improved

---

## 📝 Notes

### CSV Format Details

- **Boolean columns**: Use 1/0 instead of True/False for easier filtering
- **Sorting**: Sample details CSV is sorted by rank (most confident first)
- **Coverage levels**: Standard thresholds (10%, 20%, ..., 100%) for consistency
- **Precision**: Floating-point values use 4 decimal places

### Performance Considerations

- CSV files are generated automatically during AURC calculation
- File size: ~100KB per 10,000 samples (sample details)
- Generation time: <1 second for typical datasets

### Compatibility

- **Pandas**: Required for CSV generation (`pip install pandas`)
- **NumPy**: Already required by AURC scripts
- **Python 3.7+**: Uses f-strings and type hints

---

## 🔗 Related Documentation

- **AURC Benchmark README**: `experiments/AURC_BENCHMARK_README.md`
- **Surgical Score Concepts**: `dtag_rotber_agent/experiments/4_axiom_alignment/SURGICAL_SCORE_CONCEPTS.md`
- **Validation Workflow**: `dtag_rotber_agent/experiments/4_axiom_alignment/in+postprocess_surgical/VALIDATION_WORKFLOW_README.md`

---

**Made with Bob** 🤖