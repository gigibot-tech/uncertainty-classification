"""
Standard UQ Comparison Experiment (Concept 1)

This experiment implements the first bridging concept:
"Use DINOv2 to argue metrics are more stable (no 'hallucinated' uncertainty)"

Key Comparisons:
1. ECE (Expected Calibration Error) - Model calibration quality
2. NLL (Negative Log-Likelihood) - Prediction confidence
3. AURC (Area Under Risk-Coverage) - Selective classification quality
4. Show that Surgical Score outperforms Entropy-based ranking in AURC
5. Bridge to CIFAR-10N noisy label research

Expected Results:
- DINOv2 backbone: Lower NLL, better calibration (ECE)
- Surgical Score: Lower AURC than entropy (better uncertainty ranking)
- On CIFAR-10N: Surgical Score filters noise, entropy doesn't
"""

import sys
import os

# Add dtag root to path
dtag_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, dtag_root)

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse
import json
from tqdm import tqdm

# Import our modules
from src.models.mc_dropout_model import MCDropoutResNet
from src.models.dinov2_backbone import DINOv2WithMCDropout
from src.metrics.standard_uq_metrics import (
    StandardUQMetrics,
    compare_uncertainty_rankings
)
from src.metrics.surgical_score import SurgicalScoreCalculator
from src.metrics.mc_dropout_uq import calculate_mc_dropout_uncertainty
from src.data.cifar10_loader import get_cifar10_loaders
from src.data.cifar10n_loader import CIFAR10NDataset, CIFAR10NLabelView, CIFAR10NLoader
from src.data.dinov2_transforms import dinov2_eval_transform
from src.experiments.risk_coverage_report import build_risk_coverage_report
from src.utils.checkpoints import resolve_checkpoint_path, load_checkpoint_weights

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


def calculate_entropy(predictions: torch.Tensor) -> torch.Tensor:
    """
    Calculate entropy-based uncertainty.
    
    This is the BASELINE method used in most papers.
    
    Args:
        predictions: Predicted probabilities [batch_size, num_classes]
    
    Returns:
        Entropy scores [batch_size]
    """
    epsilon = 1e-10
    entropy = -torch.sum(predictions * torch.log(predictions + epsilon), dim=1)
    return entropy


def run_comparison_experiment(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    dataset_name: str,
    n_passes: int = 50,
    device: str = 'cuda'
) -> dict:
    """
    Run complete standard UQ comparison on a dataset.
    
    Args:
        model: MC Dropout model (ResNet18 or DINOv2)
        dataloader: Data loader
        dataset_name: Name for logging
        n_passes: Number of MC forward passes
        device: Device to run on
    
    Returns:
        Dictionary with all metrics and results
    """
    print(f"\n{'='*60}")
    print(f"Running Standard UQ Comparison on {dataset_name}")
    print(f"{'='*60}\n")
    
    model.eval()
    model.to(device)
    
    # Initialize calculators
    surgical_calculator = SurgicalScoreCalculator()
    standard_metrics = StandardUQMetrics(n_bins=15)
    
    # Collect all predictions and uncertainties
    all_predictions = []
    all_labels = []
    all_surgical_scores = []
    all_entropy_scores = []
    all_mc_variances = []
    
    print("Collecting predictions...")
    with torch.no_grad():
        for data, target in tqdm(dataloader):
            data = data.to(device)
            
            # MC Dropout forward passes
            mc_predictions = model.mc_forward(data, n_passes=n_passes)

            # Safety check: downstream metrics assume probabilities.
            # (This also protects against accidentally returning logits.)
            probs_sum = mc_predictions.sum(dim=2)
            if (
                mc_predictions.min().item() < -1e-3
                or mc_predictions.max().item() > 1.0 + 1e-3
                or (probs_sum - 1.0).abs().mean().item() > 1e-2
            ):
                mc_predictions = torch.softmax(mc_predictions, dim=2)
            
            # Mean prediction
            mean_pred = mc_predictions.mean(dim=0)
            
            # Calculate Surgical Score
            surgical_results = surgical_calculator.calculate_surgical_score(mc_predictions)
            surgical_score = surgical_results['surgical_score']
            
            # Calculate Entropy (baseline)
            entropy = calculate_entropy(mean_pred)
            
            # Calculate MC Dropout variance
            mc_uncertainty = calculate_mc_dropout_uncertainty(mc_predictions)
            mc_variance = mc_uncertainty['mean_variance']
            
            all_predictions.append(mean_pred.cpu())
            all_labels.append(target)
            all_surgical_scores.append(surgical_score.cpu())
            all_entropy_scores.append(entropy.cpu())
            all_mc_variances.append(mc_variance.cpu())
    
    # Concatenate all batches
    predictions = torch.cat(all_predictions)
    labels = torch.cat(all_labels)
    surgical_scores = torch.cat(all_surgical_scores)
    entropy_scores = torch.cat(all_entropy_scores)
    mc_variances = torch.cat(all_mc_variances)
    
    print("\nCalculating standard UQ metrics...")
    
    # 1. Calculate ECE
    ece = standard_metrics.calculate_ece(predictions, labels)
    print(f"  ECE (Expected Calibration Error): {ece:.4f}")
    
    # 2. Calculate NLL
    nll = standard_metrics.calculate_nll(predictions, labels)
    print(f"  NLL (Negative Log-Likelihood): {nll:.4f}")
    
    # 3. Calculate AURC for both methods
    print("\n  Calculating AURC (Area Under Risk-Coverage)...")
    aurc_surgical, cov_surgical, risk_surgical = standard_metrics.calculate_aurc(
        predictions, labels, surgical_scores
    )
    aurc_mcvar, cov_mcvar, risk_mcvar = standard_metrics.calculate_aurc(
        predictions, labels, mc_variances
    )
    aurc_entropy, cov_entropy, risk_entropy = standard_metrics.calculate_aurc(
        predictions, labels, entropy_scores
    )
    
    print(f"    Surgical Score AURC: {aurc_surgical:.4f}")
    print(f"    MC Variance AURC:    {aurc_mcvar:.4f}")
    print(f"    Entropy-based AURC:  {aurc_entropy:.4f}")
    
    def _impr(baseline: float, ours: float) -> float:
        if baseline <= 0:
            return 0.0
        return (baseline - ours) / baseline * 100.0

    impr_vs_mc = _impr(aurc_mcvar, aurc_surgical)
    impr_vs_ent = _impr(aurc_entropy, aurc_surgical)
    print(f"    Improvement vs MC Var: {impr_vs_mc:.1f}%")
    print(f"    Improvement vs Entropy: {impr_vs_ent:.1f}%")
    
    # 4. Calculate selective accuracy
    print("\n  Calculating selective classification accuracy...")
    selective_surgical = standard_metrics.calculate_selective_accuracy(
        predictions, labels, surgical_scores
    )
    selective_mcvar = standard_metrics.calculate_selective_accuracy(
        predictions, labels, mc_variances
    )
    selective_entropy = standard_metrics.calculate_selective_accuracy(
        predictions, labels, entropy_scores
    )
    
    return {
        'dataset_name': dataset_name,
        'predictions': predictions,
        'labels': labels,
        'surgical_scores': surgical_scores,
        'entropy_scores': entropy_scores,
        'mc_variances': mc_variances,
        'ece': ece,
        'nll': nll,
        'aurc_surgical': aurc_surgical,
        'aurc_mcvar': aurc_mcvar,
        'aurc_entropy': aurc_entropy,
        'aurc_improvement_vs_mcvar': impr_vs_mc,
        'aurc_improvement_vs_entropy': impr_vs_ent,
        'risk_coverage_surgical': (cov_surgical, risk_surgical),
        'risk_coverage_mcvar': (cov_mcvar, risk_mcvar),
        'risk_coverage_entropy': (cov_entropy, risk_entropy),
        'selective_surgical': selective_surgical,
        'selective_mcvar': selective_mcvar,
        'selective_entropy': selective_entropy
    }


def plot_comparison_results(results_clean, results_noisy, save_dir):
    """
    Generate all comparison plots for the thesis.
    
    Creates:
    1. Risk-Coverage curves (AURC comparison)
    2. Selective accuracy curves
    3. Uncertainty distribution histograms
    4. Summary table
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    results_list = [results_clean] + ([results_noisy] if results_noisy is not None else [])
    n_cols = len(results_list)
    
    # Plot 1: Risk-Coverage Curves
    fig, axes = plt.subplots(1, n_cols, figsize=(7 * n_cols, 5))
    if n_cols == 1:
        axes = [axes]
    
    for idx, results in enumerate(results_list):
        ax = axes[idx]
        cov_surgical, risk_surgical = results['risk_coverage_surgical']
        cov_mcvar, risk_mcvar = results['risk_coverage_mcvar']
        cov_entropy, risk_entropy = results['risk_coverage_entropy']
        
        ax.plot(cov_surgical, risk_surgical, 'b-', linewidth=2, 
                label=f"Surgical Score (AURC={results['aurc_surgical']:.3f})")
        ax.plot(cov_mcvar, risk_mcvar, color='gray', linestyle=':', linewidth=2,
                label=f"MC Var (AURC={results['aurc_mcvar']:.3f})")
        ax.plot(cov_entropy, risk_entropy, 'r--', linewidth=2,
                label=f"Entropy (AURC={results['aurc_entropy']:.3f})")
        
        ax.set_xlabel('Coverage (fraction of samples kept)', fontsize=12)
        ax.set_ylabel('Risk (error rate)', fontsize=12)
        ax.set_title(f"Risk-Coverage Curve: {results['dataset_name']}", fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'risk_coverage_curves.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(save_dir / 'risk_coverage_curves.png', dpi=300, bbox_inches='tight')
    print(f"  Saved: {save_dir / 'risk_coverage_curves.pdf'}")
    
    # Plot 2: Selective Accuracy Curves
    fig, axes = plt.subplots(1, n_cols, figsize=(7 * n_cols, 5))
    if n_cols == 1:
        axes = [axes]
    
    for idx, results in enumerate(results_list):
        ax = axes[idx]
        sel_surgical = results['selective_surgical']
        sel_mcvar = results['selective_mcvar']
        sel_entropy = results['selective_entropy']
        
        ax.plot(sel_surgical['rejection_rates'] * 100, 
                sel_surgical['accuracies'] * 100, 
                'b-', linewidth=2, marker='o', label='Surgical Score')
        ax.plot(sel_mcvar['rejection_rates'] * 100,
                sel_mcvar['accuracies'] * 100,
                color='gray', linestyle=':', linewidth=2, marker='^', label='MC Var')
        ax.plot(sel_entropy['rejection_rates'] * 100,
                sel_entropy['accuracies'] * 100,
                'r--', linewidth=2, marker='s', label='Entropy')
        
        ax.set_xlabel('Rejection Rate (%)', fontsize=12)
        ax.set_ylabel('Accuracy (%)', fontsize=12)
        ax.set_title(f"Selective Classification: {results['dataset_name']}", fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'selective_accuracy.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(save_dir / 'selective_accuracy.png', dpi=300, bbox_inches='tight')
    print(f"  Saved: {save_dir / 'selective_accuracy.pdf'}")
    
    # Plot 3: Uncertainty Distribution Comparison
    fig, axes = plt.subplots(n_cols, 2, figsize=(14, 5 * n_cols))
    if n_cols == 1:
        axes = np.expand_dims(axes, axis=0)
    
    for idx, results in enumerate(results_list):
        # Surgical Score distribution
        ax = axes[idx, 0]
        ax.hist(results['surgical_scores'].numpy(), bins=50, alpha=0.7, color='blue', edgecolor='black')
        ax.set_xlabel('Surgical Score', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title(f"Surgical Score Distribution: {results['dataset_name']}", fontsize=12)
        ax.grid(True, alpha=0.3)
        
        # Entropy distribution
        ax = axes[idx, 1]
        ax.hist(results['entropy_scores'].numpy(), bins=50, alpha=0.7, color='red', edgecolor='black')
        ax.set_xlabel('Entropy', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title(f"Entropy Distribution: {results['dataset_name']}", fontsize=12)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'uncertainty_distributions.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(save_dir / 'uncertainty_distributions.png', dpi=300, bbox_inches='tight')
    print(f"  Saved: {save_dir / 'uncertainty_distributions.pdf'}")
    
    # Create summary table
    summary_rows = []
    for r in results_list:
        summary_rows.append(
            {
                "Dataset": r["dataset_name"],
                "ECE": f"{r['ece']:.4f}",
                "NLL": f"{r['nll']:.4f}",
                "AURC (Surgical)": f"{r['aurc_surgical']:.4f}",
                "AURC (MC Var)": f"{r['aurc_mcvar']:.4f}",
                "AURC (Entropy)": f"{r['aurc_entropy']:.4f}",
                "Impr vs MC (%)": f"{r['aurc_improvement_vs_mcvar']:.1f}",
                "Impr vs Ent (%)": f"{r['aurc_improvement_vs_entropy']:.1f}",
            }
        )
    
    # Save as text table
    with open(save_dir / 'summary_table.txt', 'w') as f:
        f.write("Standard UQ Metrics Comparison\n")
        f.write("="*80 + "\n\n")
        headers = ["Dataset", "ECE", "NLL", "AURC (Surgical)", "AURC (MC Var)", "AURC (Entropy)", "Impr vs MC (%)", "Impr vs Ent (%)"]
        f.write(" | ".join([f"{h:18s}" for h in headers]) + "\n")
        f.write("-" * 80 + "\n")
        for row in summary_rows:
            f.write(" | ".join([f"{row[h]:18s}" for h in headers]) + "\n")
    
    print(f"  Saved: {save_dir / 'summary_table.txt'}")

    # Save machine-readable metrics for governance/reporting pipelines.
    def _slug(s: str) -> str:
        return "".join([c.lower() if c.isalnum() else "_" for c in s]).strip("_")

    def _risk_at_coverage(coverages: np.ndarray, risks: np.ndarray, c: float) -> float:
        c = float(np.clip(c, 0.0, 1.0))
        idx = int(np.clip(np.searchsorted(coverages, c, side="right") - 1, 0, len(coverages) - 1))
        return float(risks[idx])

    def _coverage_at_risk(coverages: np.ndarray, risks: np.ndarray, r: float) -> float:
        r = float(np.clip(r, 0.0, 1.0))
        ok = risks <= r
        if not np.any(ok):
            return 0.0
        return float(coverages[ok].max())

    report = {"runs": []}
    for r in results_list:
        # Reuse shared AURC artifacts (CSV + per-dataset plot) so all experiments
        # emit the same schema and don't drift.
        shared = build_risk_coverage_report(
            predictions=r["predictions"],
            labels=r["labels"],
            scores={
                "surgical": r["surgical_scores"],
                "mcvar": r["mc_variances"],
                "entropy": r["entropy_scores"],
            },
            dataset_name=r["dataset_name"],
            save_dir=save_dir,
            plot_order=["surgical", "mcvar", "entropy"],
            compute_eaurc=False,
        )

        cov = shared["curves"]["surgical"]["coverage"]
        risk_s = shared["curves"]["surgical"]["risk"]
        risk_m = shared["curves"]["mcvar"]["risk"]
        risk_e = shared["curves"]["entropy"]["risk"]

        ops = {
            "risk_at_coverage_0_90": {
                "surgical": _risk_at_coverage(cov, risk_s, 0.90),
                "mcvar": _risk_at_coverage(cov, risk_m, 0.90),
                "entropy": _risk_at_coverage(cov, risk_e, 0.90),
            },
            "risk_at_coverage_0_95": {
                "surgical": _risk_at_coverage(cov, risk_s, 0.95),
                "mcvar": _risk_at_coverage(cov, risk_m, 0.95),
                "entropy": _risk_at_coverage(cov, risk_e, 0.95),
            },
            "coverage_at_risk_0_01": {
                "surgical": _coverage_at_risk(cov, risk_s, 0.01),
                "mcvar": _coverage_at_risk(cov, risk_m, 0.01),
                "entropy": _coverage_at_risk(cov, risk_e, 0.01),
            },
            "coverage_at_risk_0_05": {
                "surgical": _coverage_at_risk(cov, risk_s, 0.05),
                "mcvar": _coverage_at_risk(cov, risk_m, 0.05),
                "entropy": _coverage_at_risk(cov, risk_e, 0.05),
            },
        }

        report["runs"].append(
            {
                "dataset": r["dataset_name"],
                "n_samples": int(len(r["labels"])),
                "ece": float(r["ece"]),
                "nll": float(r["nll"]),
                "aurc": {
                    "surgical": float(r["aurc_surgical"]),
                    "mcvar": float(r["aurc_mcvar"]),
                    "entropy": float(r["aurc_entropy"]),
                },
                "aurc_improvement_pct": {
                    "vs_mcvar": float(r["aurc_improvement_vs_mcvar"]),
                    "vs_entropy": float(r["aurc_improvement_vs_entropy"]),
                },
                "operating_points": ops,
                "curve_csv": shared["curve_csv"],
                "plots": shared["plots"],
            }
        )

    with open(save_dir / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Saved: {save_dir / 'metrics.json'}")
    
    plt.close('all')


def main():
    parser = argparse.ArgumentParser(description='Standard UQ Comparison Experiment')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint (optional for DINOv2 - uses pre-trained)')
    parser.add_argument('--use_dinov2', action='store_true',
                        help='Use DINOv2 backbone instead of ResNet18')
    parser.add_argument('--n_passes', type=int, default=50,
                        help='Number of MC forward passes')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Batch size')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use (auto-detects CUDA availability)')
    parser.add_argument('--save_dir', type=str, 
                        default='results/standard_uq_comparison',
                        help='Directory to save results')
    parser.add_argument('--noise_type', type=str, default='worse_label',
                        help='CIFAR-10N noise type (e.g., worse_label, aggre_label)')
    parser.add_argument('--max_noisy_samples', type=int, default=10000,
                        help='Max number of noisy CIFAR-10N training samples to evaluate')
    
    args = parser.parse_args()
    
    ckpt_path = resolve_checkpoint_path(args.checkpoint)

    # Load model
    if args.use_dinov2:
        print("\nUsing DINOv2 backbone")
        model = DINOv2WithMCDropout(num_classes=10, dropout_rate=0.3)
        
        if ckpt_path:
            print(f"Loading checkpoint from {ckpt_path}...")
            checkpoint = torch.load(str(ckpt_path), map_location=args.device)
            load_checkpoint_weights(model, checkpoint)
        else:
            print("⚠️  Using pre-trained DINOv2 with UNTRAINED classifier")
            print("⚠️  Results will be poor - train the model first or provide --checkpoint")
    else:
        print("\nUsing ResNet18 backbone")
        if not ckpt_path:
            raise ValueError("ResNet18 requires a checkpoint (or ./checkpoints/best.pth, or env DTAG_CHECKPOINT).")
        
        print(f"Loading checkpoint from {ckpt_path}...")
        model = MCDropoutResNet(num_classes=10, dropout_rate=0.3)
        checkpoint = torch.load(str(ckpt_path), map_location=args.device)
        load_checkpoint_weights(model, checkpoint)
    
    model.to(args.device)
    
    # Load datasets
    print("\nLoading datasets...")
    if args.use_dinov2:
        from torchvision import datasets

        ds = datasets.CIFAR10(
            root="./data/cifar10",
            train=False,
            download=True,
            transform=dinov2_eval_transform(),
        )
        test_loader_clean = torch.utils.data.DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
        )
    else:
        _, test_loader_clean = get_cifar10_loaders(batch_size=args.batch_size)

    # "Noisy" evaluation should be the *noisy training subset* (Axiom I),
    # but risk must be computed against the *clean* labels.
    test_loader_noisy = None
    try:
        if args.use_dinov2:
            eval_transform = dinov2_eval_transform()
        else:
            wrapper = CIFAR10NLoader(root="./data/cifar10n", noise_type=args.noise_type)
            eval_transform = wrapper.get_test_transform()  # no augmentation for evaluation

        base_train = CIFAR10NDataset(
            root="./data/cifar10n",
            noise_type=args.noise_type,
            train=True,
            transform=eval_transform,
        )
        noisy_idx = base_train.get_noisy_samples()
        if len(noisy_idx) == 0:
            raise RuntimeError("CIFAR-10N loaded but found 0 noisy samples (unexpected).")

        noisy_idx = noisy_idx[: args.max_noisy_samples]
        noisy_view = CIFAR10NLabelView(base_train, label_mode="clean")
        noisy_subset = torch.utils.data.Subset(noisy_view, noisy_idx.tolist())
        test_loader_noisy = torch.utils.data.DataLoader(
            noisy_subset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
        )
        print(f"✓ CIFAR-10N noisy subset: {len(noisy_subset)} samples (evaluated vs clean labels)")
    except Exception as e:
        print(f"⚠ CIFAR-10N not available for noisy subset evaluation: {e}")
        print("  → Running clean-only comparison.")
    
    # Run experiments
    results_clean = run_comparison_experiment(
        model, test_loader_clean, 
        "CIFAR-10 (Clean)",
        n_passes=args.n_passes,
        device=args.device
    )
    
    results_noisy = None
    if test_loader_noisy is not None:
        results_noisy = run_comparison_experiment(
            model, test_loader_noisy,
            "CIFAR-10N (Noisy Subset, eval vs clean)",
            n_passes=args.n_passes,
            device=args.device
        )
    
    # Generate plots
    print("\nGenerating comparison plots...")
    plot_comparison_results(results_clean, results_noisy, args.save_dir)
    
    # Print final summary
    print("\n" + "="*60)
    print("EXPERIMENT COMPLETE - KEY FINDINGS")
    print("="*60)
    print(f"\nClean Data (CIFAR-10):")
    print(f"  Impr vs MC Var:  {results_clean['aurc_improvement_vs_mcvar']:.1f}%")
    print(f"  Impr vs Entropy: {results_clean['aurc_improvement_vs_entropy']:.1f}%")
    if results_noisy is not None:
        print(f"\nNoisy Data (CIFAR-10N):")
        print(f"  Impr vs MC Var:  {results_noisy['aurc_improvement_vs_mcvar']:.1f}%")
        print(f"  Impr vs Entropy: {results_noisy['aurc_improvement_vs_entropy']:.1f}%")
    print(f"\nConclusion:")
    if results_noisy is not None and results_noisy['aurc_improvement_vs_mcvar'] > results_clean['aurc_improvement_vs_mcvar']:
        print("  ✓ Surgical Score shows GREATER improvement on noisy data!")
        print("  ✓ This supports the claim that it filters aleatoric noise.")
    print(f"\nAll results saved to: {args.save_dir}")


if __name__ == "__main__":
    main()

# Made with Bob
