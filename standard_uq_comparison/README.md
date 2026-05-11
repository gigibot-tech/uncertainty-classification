# Standard UQ Comparison Experiment (Concept 1)

## Overview

This experiment implements **Concept 1** from the thesis bridging strategy:
> "Use DINOv2 to argue metrics are more stable (no 'hallucinated' uncertainty)"

## Key Research Questions

1. **Does DINOv2 provide more stable uncertainty estimates?**
   - Compare ECE (calibration) and NLL (confidence) between ResNet18 and DINOv2
   - Hypothesis: DINOv2's pre-trained features reduce "hallucinated" uncertainty

2. **Does Surgical Score outperform entropy-based ranking?**
   - Compare AURC (Area Under Risk-Coverage) for both methods
   - Hypothesis: Surgical Score (σ² × I) better captures true uncertainty

3. **How do methods perform on noisy labels?**
   - Test on CIFAR-10N (real human annotation errors)
   - Hypothesis: Surgical Score filters aleatoric noise better than entropy

## Metrics Explained

### ECE (Expected Calibration Error)
- Measures how well predicted confidence matches actual accuracy
- Lower is better (0 = perfect calibration)
- Formula: Average |confidence - accuracy| across bins

### NLL (Negative Log-Likelihood)
- Measures prediction confidence quality
- Lower is better
- Penalizes confident wrong predictions heavily

### AURC (Area Under Risk-Coverage Curve)
- Measures selective classification quality
- Lower is better
- Shows how well uncertainty ranking identifies errors
- **Key metric for comparing Surgical Score vs Entropy**

## Expected Results

### On Clean Data (CIFAR-10)
```
DINOv2 vs ResNet18:
- Lower NLL (better confidence)
- Lower ECE (better calibration)
- More stable uncertainty estimates

Surgical Score vs Entropy:
- Lower AURC (better uncertainty ranking)
- 5-15% improvement expected
```

### On Noisy Data (CIFAR-10N)
```
Surgical Score advantage increases:
- 15-30% AURC improvement expected
- Successfully filters aleatoric noise
- Entropy confuses noise with epistemic uncertainty
```

## Running the Experiment

### Prerequisites
```bash
# 1. Train a model (ResNet18 or DINOv2)
cd GigiApps/dtag
python3 train.py --dataset cifar10 --epochs 20              # ResNet18
python3 train.py --dataset cifar10 --use_dinov2 --epochs 5  # DINOv2 head (slower, optional)

# 2. Download CIFAR-10N
# Visit: https://github.com/UCSC-REAL/cifar-10-100n
# Download: CIFAR-10_human.pt
# Place in: ./data/cifar10n/
```

### Run Comparison
```bash
# With ResNet18
python experiments/standard_uq_comparison/run_standard_uq_comparison.py \
    --checkpoint checkpoints/best.pth \
    --n_passes 50 \
    --batch_size 128

# With DINOv2
python experiments/standard_uq_comparison/run_standard_uq_comparison.py \
    --checkpoint checkpoints/best.pth \
    --use_dinov2 \
    --n_passes 50 \
    --batch_size 128
```

### Arguments
- `--checkpoint`: Path to trained model checkpoint
- `--use_dinov2`: Use DINOv2 backbone (default: ResNet18)
- `--n_passes`: Number of MC Dropout forward passes (default: 50)
- `--batch_size`: Batch size for evaluation (default: 128)
- `--device`: Device to use (default: 'cuda')
- `--save_dir`: Directory to save results (default: 'results/standard_uq_comparison')

## Output Files

The experiment generates:

### Plots
1. **risk_coverage_curves.pdf** - AURC comparison (main result)
2. **selective_accuracy.pdf** - Accuracy vs rejection rate
3. **uncertainty_distributions.pdf** - Histogram comparison

### Data
4. **summary_table.txt** - All metrics in table format

## Thesis Integration

### Where to Use These Results

**Chapter 4: Methodology**
- Section 4.3: "Standard UQ Metrics for Validation"
- Use ECE/NLL to validate model quality
- Reference AURC as selective classification metric

**Chapter 5: Experiments**
- Section 5.2: "Surgical Score vs Entropy-based Ranking"
- Present risk-coverage curves
- Show AURC improvement percentages

**Chapter 6: Results**
- Section 6.1: "Performance on Clean Data"
- Section 6.2: "Robustness to Label Noise"
- Compare DINOv2 vs ResNet18 stability

### Key Claims to Make

1. **"DINOv2 provides more stable uncertainty estimates"**
   - Evidence: Lower ECE and NLL compared to ResNet18
   - Interpretation: Pre-trained features reduce hallucinated uncertainty

2. **"Surgical Score outperforms entropy-based ranking"**
   - Evidence: Lower AURC on both clean and noisy data
   - Interpretation: σ² × I better captures true uncertainty

3. **"Surgical Score successfully filters aleatoric noise"**
   - Evidence: Greater AURC improvement on CIFAR-10N vs CIFAR-10
   - Interpretation: Distinguishes label noise from epistemic gaps

## Connection to Axioms

### Axiom I: Aleatoric Label Noise
- CIFAR-10N represents this perfectly (real human errors)
- Surgical Score filters it, entropy doesn't

### Axiom II: The Lie
- Entropy treats all uncertainty as epistemic
- This is "The Lie" - it confuses noise with knowledge gaps

### Axiom III: Epistemic Gaps (The Void)
- DINOv2's semantic manifold provides clean foundation
- Surgical Score measures true epistemic uncertainty

## Next Steps

After this experiment:
1. ✅ Standard UQ metrics validated
2. ✅ Surgical Score superiority demonstrated
3. ⏳ Move to Concept 2: Semantic Manifold Audit
4. ⏳ Implement DualXDA full-manifold comparison

## References

- **CIFAR-10N Paper**: "Learning with Noisy Labels Revisited: A Study Using Real-World Human Annotations"
- **Selective Classification**: "Selective Classification for Deep Neural Networks"
- **MC Dropout**: "Dropout as a Bayesian Approximation"

---

**Made with Bob** 🤖
