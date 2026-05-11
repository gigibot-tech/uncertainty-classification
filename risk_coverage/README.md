# Risk–Coverage (AURC) Experiment

This folder contains a focused implementation artifact for **Selective Classification**:

- **AURC** (Area Under the Risk–Coverage Curve): a ranking KPI for uncertainty quantification.
- Outputs are written as **plots + CSV + JSON** so you can drop them into a thesis, a KPI dashboard, or a governance report.

## Run

From `dtag/`:

```bash
# ResNet (requires a trained checkpoint)
python3 experiments/risk_coverage/run_aurc.py \
  --checkpoint checkpoints/best.pth \
  --dataset cifar10

# CIFAR-10N "Pile" evaluation: evaluate on noisy training subset (risk computed vs clean labels)
python3 experiments/risk_coverage/run_aurc.py \
  --checkpoint checkpoints/best.pth \
  --dataset cifar10n \
  --noise_type worse_label

# Optional: write a lightweight triage overlay (not part of AURC itself)
python3 experiments/risk_coverage/run_aurc.py \
  --checkpoint checkpoints/best.pth \
  --dataset cifar10n \
  --noise_type worse_label \
  --write_triage_overlay
```

## Outputs

Default output directory: `results/risk_coverage/`

- `aurc_metrics.json`: machine-readable KPI report (AURC + operating points).
- `risk_coverage_<dataset>.csv`: coverage vs risk values for each method.
- `risk_coverage_<dataset>.(pdf|png)`: plots for the thesis.

## About “Triage Policy”

Risk–coverage does **not** require explicit Axiom I/II/III labeling. It only cares about the **ordering** of samples.

- `entropy`, `mcvar`: predictive-only ranking (no triage).
- `surgical`: *implicit* triage via integrity-weighted variance (still no explicit MECE assignment unless you enable the overlay).
