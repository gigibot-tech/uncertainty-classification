# Comprehensive Uncertainty Comparison Experiment

## Overview

This experiment unifies **all uncertainty quantification methods** into a single comprehensive analysis:

### MC Dropout Methods (from `run_aurc_benchmark.py`)
1. **MC Variance**: Variance across MC dropout predictions
2. **Integrity Score**: Entropy-based uncertainty measure
3. **Surgical Score**: Weighted combination of variance and integrity

### DualXDA Methods (from `run_dualxda_axioms.py`)
4. **Signal Uncertainty**: Based on attribution signal strength
5. **Triage Uncertainty**: Based on axiom-driven triage classification
6. **Spurious Uncertainty**: Based on coherence (spurious correlation detection)

## Key Features

✅ **Unified Pipeline**: All methods computed on the same samples  
✅ **Single CSV Export**: All metrics in one file for easy comparison  
✅ **AURC Benchmarking**: Risk-coverage curves for all methods  
✅ **Comprehensive Table**: Side-by-side comparison of all metrics  
✅ **Visualization**: Risk-coverage curves plotted together  

## Usage

### Basic Usage

```bash
cd GigiApps/dtag/experiments
python run_comprehensive_uncertainty_comparison.py \
    --n_samples 1000 \
    --mc_iterations 20 \
    --checkpoint_path ../checkpoints/vgg16_cifar10n_best.pth
```

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--n_samples` | 1000 | Number of test samples to evaluate |
| `--mc_iterations` | 20 | Number of MC dropout forward passes |
| `--checkpoint_path` | (required) | Path to trained model checkpoint |
| `--output_dir` | `./comprehensive_results` | Output directory |
| `--batch_size` | 32 | Batch size for inference |
| `--device` | `cuda` if available | Device (cuda/cpu) |

### Example with Custom Settings

```bash
python run_comprehensive_uncertainty_comparison.py \
    --n_samples 5000 \
    --mc_iterations 50 \
    --checkpoint_path ../checkpoints/dinov2_cifar10n_best.pth \
    --output_dir ./results/dinov2_comprehensive \
    --batch_size 64
```

## Output Files

The script generates the following outputs in `--output_dir`:

### 1. `comprehensive_uncertainty_metrics.csv`

**Complete per-sample metrics** with columns:

| Column | Description |
|--------|-------------|
| `sample_idx` | Sample index |
| `true_label` | Ground truth label |
| `predicted_label` | Model prediction |
| `confidence` | Prediction confidence |
| `correct` | Whether prediction is correct |
| **MC Dropout Methods** | |
| `mc_variance` | MC Variance uncertainty |
| `integrity_score` | Integrity Score uncertainty |
| `surgical_score` | Surgical Score uncertainty |
| **DualXDA Methods** | |
| `signal_uncertainty` | Signal-based uncertainty |
| `triage_uncertainty` | Triage-based uncertainty |
| `spurious_uncertainty` | Spurious correlation uncertainty |
| **DualXDA Raw Axioms** | |
| `mass` | Total attribution mass |
| `signal` | Attribution signal strength |
| `coherence` | Attribution coherence |
| `dominance` | Dominant class attribution |
| `triage_class` | Triage classification (Void/Pile/Intruder) |

### 2. `aurc_comparison.json`

**AURC metrics for all methods**:

```json
{
  "mc_variance": {
    "aurc": 0.3789,
    "e_aurc": 0.0739,
    "random_aurc": 0.3050
  },
  "integrity_score": {
    "aurc": 0.3734,
    "e_aurc": 0.0684,
    "random_aurc": 0.3050
  },
  "surgical_score": {
    "aurc": 0.3904,
    "e_aurc": 0.0854,
    "random_aurc": 0.3050
  },
  "signal_uncertainty": {
    "aurc": 0.3821,
    "e_aurc": 0.0771,
    "random_aurc": 0.3050
  },
  "triage_uncertainty": {
    "aurc": 0.3756,
    "e_aurc": 0.0706,
    "random_aurc": 0.3050
  },
  "spurious_uncertainty": {
    "aurc": 0.3892,
    "e_aurc": 0.0842,
    "random_aurc": 0.3050
  }
}
```

### 3. `comparison_table.txt`

**Formatted comparison table**:

```
╔═══════════════════════════════════════════════════════════════════════════════╗
║                    COMPREHENSIVE UNCERTAINTY COMPARISON                        ║
╠═══════════════════════════════════════════════════════════════════════════════╣
║ Method                  │   AURC   │  E-AURC  │  Random  │  Rank  │  Type     ║
╠═════════════════════════╪══════════╪══════════╪══════════╪════════╪═══════════╣
║ Integrity Score         │  0.3734  │  0.0684  │  0.3050  │   1    │  MC Drop  ║
║ Triage Uncertainty      │  0.3756  │  0.0706  │  0.3050  │   2    │  DualXDA  ║
║ MC Variance             │  0.3789  │  0.0739  │  0.3050  │   3    │  MC Drop  ║
║ Signal Uncertainty      │  0.3821  │  0.0771  │  0.3050  │   4    │  DualXDA  ║
║ Spurious Uncertainty    │  0.3892  │  0.0842  │  0.3050  │   5    │  DualXDA  ║
║ Surgical Score          │  0.3904  │  0.0854  │  0.3050  │   6    │  MC Drop  ║
╚═════════════════════════╧══════════╧══════════╧══════════╧════════╧═══════════╝

Lower AURC/E-AURC is better (indicates better uncertainty calibration)
```

### 4. `risk_coverage_curves.pdf`

**Visualization** showing risk-coverage curves for all 6 methods on the same plot.

## Methodology

### MC Dropout Methods

1. **MC Variance**: 
   - Run model with dropout enabled `mc_iterations` times
   - Compute variance of softmax predictions across iterations
   - Higher variance = higher uncertainty

2. **Integrity Score**:
   - Compute entropy of mean prediction: `-∑ p_i log(p_i)`
   - Higher entropy = higher uncertainty

3. **Surgical Score**:
   - Weighted combination: `α * MC_Variance + β * Integrity`
   - Default weights: α=0.6, β=0.4

### DualXDA Methods

4. **Signal Uncertainty**:
   - Based on attribution signal strength
   - Conversion: `uncertainty = 1 / (1 + signal)`
   - Low signal → high uncertainty

5. **Triage Uncertainty**:
   - Based on axiom-driven triage classification:
     - **Void** (low mass): High uncertainty (0.9)
     - **Pile** (low coherence): Medium uncertainty (0.6)
     - **Intruder** (low dominance): Low uncertainty (0.3)

6. **Spurious Uncertainty**:
   - Based on coherence (spurious correlation detection)
   - Conversion: `uncertainty = 1 - coherence`
   - Low coherence → high uncertainty (spurious features)

### AURC Computation

For each method:
1. Sort samples by uncertainty (descending)
2. Compute cumulative error rate at each coverage level
3. Integrate area under risk-coverage curve
4. Compare to random baseline (E-AURC = AURC - Random AURC)

## Interpretation

### AURC Metrics

- **AURC**: Area Under Risk-Coverage Curve
  - Lower is better
  - Measures how well uncertainty correlates with errors
  
- **E-AURC**: Excess AURC (AURC - Random)
  - Lower is better
  - Measures improvement over random uncertainty
  - Negative E-AURC means worse than random

- **Random AURC**: Baseline (random uncertainty ordering)
  - Depends on model accuracy
  - Formula: `0.5 * (1 - accuracy)`

### Method Comparison

**Best for selective prediction**:
- Method with lowest E-AURC
- Indicates best uncertainty calibration
- Can safely reject high-uncertainty predictions

**Best for active learning**:
- Method with highest correlation to errors
- Prioritizes informative samples for labeling

**Best for debugging**:
- DualXDA methods provide interpretable axioms
- Can identify specific failure modes (Void/Pile/Intruder)

## Example Workflow

### 1. Run Comprehensive Comparison

```bash
python run_comprehensive_uncertainty_comparison.py \
    --n_samples 2000 \
    --checkpoint_path ../checkpoints/vgg16_cifar10n_best.pth \
    --output_dir ./results/vgg16_comprehensive
```

### 2. Analyze Results

```python
import pandas as pd
import json

# Load metrics
df = pd.read_csv('./results/vgg16_comprehensive/comprehensive_uncertainty_metrics.csv')

# Load AURC comparison
with open('./results/vgg16_comprehensive/aurc_comparison.json') as f:
    aurc = json.load(f)

# Find best method
best_method = min(aurc.items(), key=lambda x: x[1]['e_aurc'])
print(f"Best method: {best_method[0]} (E-AURC: {best_method[1]['e_aurc']:.4f})")

# Analyze high-uncertainty samples
high_unc = df[df['integrity_score'] > df['integrity_score'].quantile(0.9)]
print(f"High uncertainty samples: {len(high_unc)}")
print(f"Error rate: {1 - high_unc['correct'].mean():.2%}")
```

### 3. Compare Method Correlations

```python
import seaborn as sns
import matplotlib.pyplot as plt

# Correlation matrix of uncertainty methods
uncertainty_cols = [
    'mc_variance', 'integrity_score', 'surgical_score',
    'signal_uncertainty', 'triage_uncertainty', 'spurious_uncertainty'
]
corr = df[uncertainty_cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0)
plt.title('Uncertainty Method Correlations')
plt.tight_layout()
plt.savefig('uncertainty_correlations.pdf')
```

### 4. Identify Disagreement Cases

```python
# Find samples where methods disagree
df['mc_rank'] = df['mc_variance'].rank(ascending=False)
df['dualxda_rank'] = df['signal_uncertainty'].rank(ascending=False)
df['rank_diff'] = abs(df['mc_rank'] - df['dualxda_rank'])

# Top disagreement cases
disagreements = df.nlargest(20, 'rank_diff')
print("Samples where MC Dropout and DualXDA disagree most:")
print(disagreements[['sample_idx', 'mc_variance', 'signal_uncertainty', 
                     'triage_class', 'correct']])
```

## Comparison to Previous Scripts

### vs. `run_aurc_benchmark.py`

| Feature | `run_aurc_benchmark.py` | `run_comprehensive_uncertainty_comparison.py` |
|---------|-------------------------|-----------------------------------------------|
| MC Dropout methods | ✅ 3 methods | ✅ 3 methods |
| DualXDA methods | ❌ None | ✅ 3 methods |
| Unified CSV | ❌ Separate files | ✅ Single file |
| AURC comparison | ✅ Yes | ✅ Yes (all 6 methods) |
| Axiom metrics | ❌ No | ✅ Yes (mass, signal, coherence, etc.) |

### vs. `run_dualxda_axioms.py`

| Feature | `run_dualxda_axioms.py` | `run_comprehensive_uncertainty_comparison.py` |
|---------|-------------------------|-----------------------------------------------|
| DualXDA axioms | ✅ Yes | ✅ Yes |
| MC Dropout methods | ❌ None | ✅ 3 methods |
| AURC benchmarking | ❌ No | ✅ Yes |
| Triage classification | ✅ Yes | ✅ Yes |
| Uncertainty conversion | ❌ No | ✅ Yes (3 DualXDA uncertainties) |

## Advanced Usage

### Custom Uncertainty Weights

Modify the `_axiom_to_uncertainty` method to customize DualXDA uncertainty conversions:

```python
def _axiom_to_uncertainty(self, axiom: str) -> float:
    """Convert triage axiom to uncertainty score"""
    if axiom == 'Void':
        return 0.95  # Very high uncertainty
    elif axiom == 'Pile':
        return 0.70  # High uncertainty
    elif axiom == 'Intruder':
        return 0.20  # Low uncertainty
    else:
        return 0.50  # Default
```

### Batch Processing Multiple Models

```bash
#!/bin/bash
for model in vgg16 resnet18 dinov2; do
    python run_comprehensive_uncertainty_comparison.py \
        --checkpoint_path ../checkpoints/${model}_cifar10n_best.pth \
        --output_dir ./results/${model}_comprehensive \
        --n_samples 2000
done
```

## Troubleshooting

### Issue: CUDA Out of Memory

**Solution**: Reduce batch size or MC iterations:
```bash
python run_comprehensive_uncertainty_comparison.py \
    --batch_size 16 \
    --mc_iterations 10
```

### Issue: Slow DualXDA Attribution

**Solution**: Reduce number of samples:
```bash
python run_comprehensive_uncertainty_comparison.py \
    --n_samples 500
```

### Issue: Model Accuracy Too Low

**Check**: Verify checkpoint is correct and model is trained:
```python
# The script prints model accuracy at the start
# If accuracy < 20%, model is likely broken
```

## Citation

If you use this comprehensive comparison in your research, please cite:

```bibtex
@software{comprehensive_uncertainty_comparison,
  title={Comprehensive Uncertainty Comparison for Deep Learning},
  author={Your Name},
  year={2026},
  note={Unified benchmark for MC Dropout and DualXDA uncertainty methods}
}
```

## Related Documentation

- [AURC Benchmark README](./AURC_BENCHMARK_README.md)
- [DualXDA Axioms Guide](./dualxda_axioms/README.md)
- [AULC Methodology](./AULC_METHODOLOGY_EXPLAINED.md)
- [Tug of War Monitor](./dualxda_axioms/tug_of_war_monitor.ipynb)