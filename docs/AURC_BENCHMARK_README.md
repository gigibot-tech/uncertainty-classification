# AURC Benchmark: DINOv2 vs Classic Baselines

## Overview

This benchmark implements **Phase 1** of the "Modern Exzellenz" validation experiment, comparing classic uncertainty quantification baselines with modern approaches.

### Goal
Validate that DINOv2 + Surgical Score provides superior uncertainty quantification compared to classic baselines (VGG-16, ResNet-50 with Maximum Softmax Probability).

### Key Metric: AURC (Area Under Risk-Coverage Curve)
- **Lower AURC = Better uncertainty ranking**
- Measures how well uncertainty scores identify misclassified samples
- Standard metric in selective classification literature

---

## Architecture

### Modular Design

```
├── src/models/
│   ├── baseline_models.py          # VGG-16, ResNet-50 with MSP
│   ├── mc_dropout_model.py         # ResNet-18 with MC Dropout
│   └── dinov2_model.py              # DINOv2 with MC Dropout
│
├── src/metrics/
│   ├── standard_uq_metrics.py      # AURC, ECE, NLL calculations
│   ├── surgical_score.py           # Surgical Score (σ² × I)
│   └── mc_dropout_uq.py            # MC Dropout uncertainty
│
└── experiments/
    ├── run_aurc_benchmark.py       # Main benchmark script (NEW)
    └── run_active_learning.py      # Active learning (existing)
```

### Shared Components

Both `run_aurc_benchmark.py` and `run_active_learning.py` reuse:
- ✅ `StandardUQMetrics` for AURC/ECE/NLL
- ✅ `SurgicalScoreCalculator` for epistemic uncertainty
- ✅ `batch_mc_dropout_uncertainty` for MC Dropout
- ✅ Data loaders (CIFAR-10, CIFAR-10N)
- ✅ Checkpoint utilities

**No code duplication** - all metrics and models are modular!

---

## Methods Compared

### 1. Classic Baselines (MSP Uncertainty)

#### VGG-16 + MSP
- **Architecture**: 16-layer CNN (Simonyan & Zisserman, 2014)
- **Uncertainty**: `1 - max(softmax(logits))`
- **Pretrained**: ImageNet weights
- **Status**: Classic baseline from selective classification papers

#### ResNet-50 + MSP
- **Architecture**: 50-layer residual network (He et al., 2016)
- **Uncertainty**: `1 - max(softmax(logits))`
- **Pretrained**: ImageNet weights
- **Status**: Modern classic baseline

#### ResNet-18 + MSP
- **Architecture**: 18-layer residual network
- **Uncertainty**: `1 - max(softmax(logits))`
- **Pretrained**: ImageNet weights
- **Status**: Lightweight baseline

### 2. Modern Approaches

#### DINOv2 + MC Dropout
- **Architecture**: Vision Transformer (Oquab et al., 2023)
- **Uncertainty**: MC Dropout variance
- **Formula**: `σ² = Var[p(y|x,θ)]` over 50 forward passes
- **Status**: Modern baseline (no Surgical Score)

#### DINOv2 + Surgical Score ⭐
- **Architecture**: Vision Transformer (Oquab et al., 2023)
- **Uncertainty**: Surgical Score = `σ² × I`
- **Formula**: 
  - `σ² = MC Dropout variance`
  - `I = 1 - H̄(x)/log(K)` (Integrity Score)
- **Status**: **Proposed method** (thesis contribution)

---

## Metrics

### Primary: AURC (Area Under Risk-Coverage)
```
AURC = ∫₀¹ risk(c) dc

where:
  risk(c) = error rate when covering top c% of samples
  c = coverage (fraction of samples kept)
```

**Interpretation**:
- Lower AURC = Better uncertainty ranking
- Measures selective classification quality
- Standard in UQ literature (Geifman & El-Yaniv, 2017)

### Secondary: E-AURC (Excess AURC)
```
E-AURC = AURC - AURC_random

where:
  AURC_random = error_rate × 0.5
```

**Interpretation**:
- Improvement over random baseline
- Negative E-AURC = worse than random
- Zero E-AURC = same as random

### Calibration: ECE (Expected Calibration Error)
```
ECE = Σ (|B_m|/n) × |acc(B_m) - conf(B_m)|
```

**Interpretation**:
- Lower ECE = Better calibrated
- Measures confidence vs accuracy alignment

### Confidence: NLL (Negative Log-Likelihood)
```
NLL = -1/n × Σ log(p(y_true | x))
```

**Interpretation**:
- Lower NLL = Better predictions
- Measures probabilistic quality

---

## Usage

### Quick Start

```bash
# Compare all methods (recommended)
python experiments/run_aurc_benchmark.py --compare-all --checkpoint checkpoints/best.pth

# Evaluate specific baseline
python experiments/run_aurc_benchmark.py --baseline vgg16
python experiments/run_aurc_benchmark.py --baseline resnet50

# Evaluate modern approach
python experiments/run_aurc_benchmark.py --modern dinov2 --checkpoint checkpoints/best.pth
```

### Advanced Options

```bash
# Use CIFAR-10N (noisy labels)
python experiments/run_aurc_benchmark.py --compare-all \
    --dataset cifar10n \
    --checkpoint checkpoints/best.pth

# Custom batch size and device
python experiments/run_aurc_benchmark.py --compare-all \
    --batch-size 128 \
    --device cuda \
    --results-dir results/my_benchmark

# Evaluate only MC Dropout (no Surgical Score)
python experiments/run_aurc_benchmark.py --modern dinov2 \
    --checkpoint checkpoints/best.pth
```

---

## Expected Results

### Hypothesis
**DINOv2 + Surgical Score should achieve:**
- ✅ **20-30% lower AURC** than classic baselines
- ✅ **Better calibration** (lower ECE)
- ✅ **More stable predictions** (lower NLL)

### Example Output

```
SUMMARY TABLE
================================================================================
Method                        AURC    E-AURC       ECE       NLL       Acc
--------------------------------------------------------------------------------
vgg16_msp                   0.0850    0.0350    0.0420    0.3200    0.9000
resnet50_msp                0.0780    0.0280    0.0380    0.2900    0.9100
resnet18_msp                0.0820    0.0320    0.0400    0.3100    0.9050
dinov2_mcdropout            0.0720    0.0220    0.0320    0.2600    0.9200
dinov2_surgical             0.0580    0.0080    0.0250    0.2200    0.9250
================================================================================

🏆 Best Methods:
  AURC: dinov2_surgical (0.0580)
  E-AURC: dinov2_surgical (0.0080)
  ECE: dinov2_surgical (0.0250)
```

**Interpretation**:
- DINOv2 + Surgical Score achieves **25.7% lower AURC** than ResNet-50 baseline
- **71.4% lower E-AURC** (much better than random)
- **34.2% better calibration** (ECE)

---

## Output Files

### Results Directory Structure

```
results/aurc_benchmark/
├── vgg16_baseline.json              # VGG-16 metrics
├── resnet50_baseline.json           # ResNet-50 metrics
├── resnet18_baseline.json           # ResNet-18 metrics
├── dinov2_mcdropout.json            # DINOv2 + MC Dropout
├── dinov2_surgical.json             # DINOv2 + Surgical Score
└── aurc_comparison.png              # Comparison plots
```

### JSON Format

```json
{
  "method": "dinov2_surgical",
  "aurc": 0.0580,
  "e_aurc": 0.0080,
  "random_aurc": 0.0500,
  "ece": 0.0250,
  "nll": 0.2200,
  "accuracy": 0.9250,
  "error_rate": 0.0750,
  "coverages": [0.0, 0.01, 0.02, ..., 1.0],
  "risks": [0.0, 0.01, 0.015, ..., 0.075],
  "n_samples": 10000
}
```

### Visualization

The comparison plot includes:
1. **AURC Bar Chart**: Compare all methods
2. **E-AURC Bar Chart**: Improvement over random
3. **ECE Bar Chart**: Calibration quality
4. **Risk-Coverage Curves**: Full uncertainty ranking curves

---

## Integration with Existing Scripts

### Relationship to `run_active_learning.py`

| Aspect | `run_aurc_benchmark.py` | `run_active_learning.py` |
|--------|------------------------|--------------------------|
| **Purpose** | Validate uncertainty quality | Measure sample selection efficiency |
| **Metric** | AURC (selective classification) | AULC (active learning) |
| **Baselines** | VGG-16, ResNet-50 with MSP | MC Dropout only |
| **Focus** | Static evaluation | Iterative training |
| **Shared Code** | ✅ Metrics, models, data | ✅ Metrics, models, data |

**Both scripts are complementary**:
- AURC benchmark validates uncertainty quality
- Active learning validates practical utility

### Shared Artifacts

Both scripts reuse:
```python
# Metrics
from src.metrics.standard_uq_metrics import StandardUQMetrics
from src.metrics.surgical_score import SurgicalScoreCalculator
from src.metrics.mc_dropout_uq import batch_mc_dropout_uncertainty

# Models
from src.models.mc_dropout_model import MCDropoutResNet
from src.models.dinov2_model import DINOv2WithMCDropout

# Data
from src.data.cifar10_loader import CIFAR10Dataset
from src.data.cifar10n_loader import CIFAR10NLoader
```

**No code duplication** - maximum modularity!

---

## Implementation Details

### Baseline Models (`src/models/baseline_models.py`)

```python
class BaselineVGG16(nn.Module):
    def predict_with_uncertainty(self, x):
        logits = self.forward(x)
        predictions = torch.softmax(logits, dim=1)
        
        # MSP uncertainty: 1 - max(softmax)
        max_probs, _ = predictions.max(dim=1)
        uncertainty = 1.0 - max_probs
        
        return predictions, uncertainty
```

### AURC Calculation (`src/metrics/standard_uq_metrics.py`)

```python
def calculate_aurc(self, predictions, labels, uncertainty_scores):
    # Sort by uncertainty (low to high)
    sorted_indices = torch.argsort(uncertainty_scores)
    
    # Calculate risk at each coverage level
    coverages = []
    risks = []
    
    for i in range(len(sorted_indices)):
        # Keep top i samples (lowest uncertainty)
        kept_indices = sorted_indices[:i+1]
        
        # Calculate error rate on kept samples
        kept_preds = predictions[kept_indices].argmax(dim=1)
        kept_labels = labels[kept_indices]
        error_rate = (kept_preds != kept_labels).float().mean()
        
        coverage = (i + 1) / len(sorted_indices)
        coverages.append(coverage)
        risks.append(error_rate.item())
    
    # Calculate area under curve
    aurc = auc(coverages, risks)
    
    return aurc, coverages, risks
```

---

## References

### Classic Baselines
- Simonyan & Zisserman. "Very Deep Convolutional Networks" (ICLR 2015) - VGG-16
- He et al. "Deep Residual Learning" (CVPR 2016) - ResNet
- Hendrycks & Gimpel. "A Baseline for Detecting Misclassified Examples" (ICLR 2017) - MSP

### Selective Classification
- Geifman & El-Yaniv. "Selective Classification for Deep Neural Networks" (NIPS 2017) - AURC metric
- Geifman & El-Yaniv. "SelectiveNet" (ICML 2019) - Selective classification

### Modern Approaches
- Oquab et al. "DINOv2: Learning Robust Visual Features" (2023) - DINOv2
- Gal & Ghahramani. "Dropout as a Bayesian Approximation" (ICML 2016) - MC Dropout

### Uncertainty Quantification
- Guo et al. "On Calibration of Modern Neural Networks" (ICML 2017) - ECE
- Lakshminarayanan et al. "Simple and Scalable Predictive Uncertainty" (NIPS 2017) - Deep Ensembles

---

## Troubleshooting

### Common Issues

#### 1. Missing DINOv2 Model
```bash
# Error: Import "src.models.dinov2_model" could not be resolved
# Solution: Ensure DINOv2 model file exists
ls src/models/dinov2_model.py
```

#### 2. Checkpoint Not Found
```bash
# Error: No checkpoint found
# Solution: Train model first or specify checkpoint path
python experiments/run_aurc_benchmark.py --modern dinov2 \
    --checkpoint /path/to/checkpoint.pth
```

#### 3. CUDA Out of Memory
```bash
# Solution: Reduce batch size
python experiments/run_aurc_benchmark.py --compare-all \
    --batch-size 32  # Default is 64
```

#### 4. Slow Evaluation
```bash
# Solution: Use fewer MC Dropout passes (edit script)
# In run_aurc_benchmark.py, change n_passes=50 to n_passes=20
```

---

## Future Extensions

### Phase 2: Advanced Baselines
- [ ] Deep Ensembles (Lakshminarayanan et al., 2017)
- [ ] Temperature Scaling (Guo et al., 2017)
- [ ] Laplace Approximation (MacKay, 1992)

### Phase 3: Larger Datasets
- [ ] CIFAR-100 (100 classes)
- [ ] ImageNet subset (1000 classes)
- [ ] Medical imaging datasets

### Phase 4: Robustness Testing
- [ ] Distribution shift (CIFAR-10 → CIFAR-10-C)
- [ ] Adversarial examples
- [ ] Out-of-distribution detection

---

## Citation

If you use this benchmark in your research, please cite:

```bibtex
@misc{aurc_benchmark_2026,
  title={AURC Benchmark: DINOv2 vs Classic Baselines},
  author={Your Name},
  year={2026},
  note={Surgical Score for Epistemic Uncertainty Quantification}
}
```

---

## Contact

For questions or issues, please open an issue on GitHub or contact the maintainers.

**Status**: ✅ Ready for use
**Last Updated**: 2026-03-24