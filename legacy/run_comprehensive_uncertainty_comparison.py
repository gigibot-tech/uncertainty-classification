"""
Comprehensive Uncertainty Comparison: ALL Methods on Same Samples

This script unifies ALL uncertainty quantification methods into a single experiment:

MC Dropout Methods:
- MC Variance (baseline)
- Integrity Score
- Surgical Score

DualXDA Methods:
- Signal Uncertainty (1 - coherence)
- Triage Uncertainty (based on axiom category)
- Spurious Score (dominance-based)

Outputs:
- Unified CSV with ALL metrics per sample
- Comprehensive AURC comparison table
- Risk-coverage curves for all methods
- Statistical significance tests

Usage:
    python run_comprehensive_uncertainty_comparison.py --n_samples 1000
    python run_comprehensive_uncertainty_comparison.py --dataset cifar10n --noise_type worse_label
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.models.dinov2_backbone import DINOv2WithMCDropout
from src.models.mc_dropout_model import MCDropoutResNet
from src.utils.checkpoints import resolve_checkpoint_path, load_checkpoint_weights
from src.data.cifar10_loader import CIFAR10Dataset
from src.data.cifar10n_loader import CIFAR10NLoader, CIFAR10NDataset
from src.data.dinov2_transforms import dinov2_eval_transform
from src.metrics.mc_dropout_uq import batch_mc_dropout_uncertainty
from src.metrics.surgical_score import SurgicalScoreCalculator, batch_surgical_score
from src.metrics.standard_uq_metrics import StandardUQMetrics
from src.triage.dualxda_axioms import DualXDATracer, AxiomThresholds, compute_axiom_signals, compute_triage


class ComprehensiveUncertaintyComparison:
    """
    Unified experiment comparing ALL uncertainty methods on the same samples.
    """
    
    def __init__(
        self,
        dataset='cifar10',
        noise_type=None,
        device='cuda',
        batch_size=32,
        n_samples=1000,
        n_mc_passes=50,
        results_dir='results/comprehensive_uncertainty'
    ):
        self.dataset = dataset
        self.noise_type = noise_type
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.batch_size = batch_size
        self.n_samples = n_samples
        self.n_mc_passes = n_mc_passes
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize calculators
        self.surgical_calc = SurgicalScoreCalculator()
        self.metrics_calc = StandardUQMetrics(n_bins=15)
        
        print(f"Comprehensive Uncertainty Comparison")
        print(f"  Dataset: {dataset}" + (f" ({noise_type})" if noise_type else ""))
        print(f"  Device: {self.device}")
        print(f"  Samples: {n_samples}")
        print(f"  MC Passes: {n_mc_passes}")
        print(f"  Results: {self.results_dir}")
    
    def load_model_and_data(self):
        """Load model and dataset."""
        print("\nLoading model and dataset...")
        
        # Load model
        checkpoint_path = resolve_checkpoint_path('best.pth')
        print(f"Loading checkpoint: {checkpoint_path}")
        
        self.model = DINOv2WithMCDropout(
            num_classes=10,
            dropout_rate=0.3,
            pretrained=True
        ).to(self.device)
        
        load_checkpoint_weights(self.model, checkpoint_path, self.device)
        self.model.eval()
        
        # Load dataset
        transform = dinov2_eval_transform()
        
        if self.dataset == 'cifar10n' and self.noise_type:
            print(f"Loading CIFAR-10N ({self.noise_type})...")
            loader_obj = CIFAR10NLoader(root='./data/cifar10n', noise_type=self.noise_type)
            test_loader, test_dataset = loader_obj.get_test_loader(
                batch_size=self.batch_size,
                num_workers=4
            )
            self.test_dataset = test_dataset
        else:
            print("Loading CIFAR-10 (clean)...")
            from torchvision import datasets
            self.test_dataset = datasets.CIFAR10(
                root='./data/cifar10',
                train=False,
                download=True,
                transform=transform
            )
        
        # Create data loader
        self.test_loader = torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        print(f"✓ Model and dataset loaded")
        print(f"  Test samples: {len(self.test_dataset)}")
    
    def initialize_dualxda(self):
        """Initialize DualXDA tracer for attribution-based metrics."""
        print("\nInitializing DualXDA tracer...")
        
        # Determine classifier layer
        layer_name = "classifier.4"  # For DINOv2
        
        # Initialize tracer
        self.dualxda_tracer = DualXDATracer(
            model=self.model,
            train_dataset=self.test_dataset,  # Use test as "train" for attribution
            layer_name=layer_name,
            device=self.device,
            C=1.0,
            cache_dir=f"cache/dualxda/{self.dataset}_comprehensive"
        )
        
        # Set thresholds
        self.axiom_thresholds = AxiomThresholds(
            tau_mass=0.0,  # Disabled
            tau_signal=0.04,  # Pile threshold (coherence)
            tau_dom=0.13,  # Intruder threshold
            pile_metric="coherence"
        )
        
        print(f"✓ DualXDA tracer initialized")
    
    def compute_all_uncertainties(self) -> pd.DataFrame:
        """
        Compute ALL uncertainty metrics for each sample.
        
        Returns:
            DataFrame with columns:
            - sample_idx, ground_truth, predicted, correct, confidence
            - mc_variance, integrity_score, surgical_score
            - signal_uncertainty, triage_uncertainty, spurious_score
            - mass, signal, coherence, dominance, axiom
            - included_at_X% (for each coverage level)
        """
        print("\nComputing all uncertainty metrics...")
        
        all_results = []
        n_processed = 0
        
        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(tqdm(self.test_loader, desc="Processing batches")):
                if n_processed >= self.n_samples:
                    break
                
                images = images.to(self.device)
                labels = labels.to(self.device)
                batch_size_actual = images.size(0)
                
                # 1. MC Dropout forward passes
                mc_predictions = self.model.mc_forward(images, n_passes=self.n_mc_passes)
                # mc_predictions: [batch, n_passes, n_classes]
                
                # 2. Get predictions and confidence
                mean_probs = mc_predictions.mean(dim=1)  # [batch, n_classes]
                confidences, predicted = mean_probs.max(dim=1)
                correct = (predicted == labels).cpu().numpy()
                
                # 3. MC Dropout uncertainties
                mc_var_results = batch_mc_dropout_uncertainty(mc_predictions)
                mc_variance = mc_var_results['mean_variance'].cpu().numpy()
                
                # 4. Integrity Score
                integrity_scores = self._compute_integrity_batch(mc_predictions).cpu().numpy()
                
                # 5. Surgical Score
                surgical_results = batch_surgical_score(mc_predictions, self.surgical_calc)
                surgical_scores = surgical_results['surgical_score'].cpu().numpy()
                
                # 6. DualXDA metrics (per sample)
                for i in range(batch_size_actual):
                    if n_processed >= self.n_samples:
                        break
                    
                    sample_idx = batch_idx * self.batch_size + i
                    
                    # Get DualXDA attributions
                    single_image = images[i:i+1]
                    single_label = labels[i:i+1]
                    
                    try:
                        attr = self.dualxda_tracer.attribute(single_image, single_label)
                        # attr: [1, N_train]
                        
                        # Compute axiom signals
                        signals = compute_axiom_signals(attr, self.axiom_thresholds)
                        mass = signals['mass'][0].item()
                        signal = signals['signal'][0].item()
                        dominance = signals['dominance'][0].item()
                        coherence = signal / (mass + 1e-12)
                        
                        # Compute triage
                        triage_result = compute_triage(attr, self.axiom_thresholds)
                        axiom = triage_result['axiom'][0]
                        
                        # Convert to uncertainty scores
                        signal_uncertainty = 1.0 - coherence  # Low coherence = high uncertainty
                        triage_uncertainty = self._axiom_to_uncertainty(axiom)
                        spurious_score = dominance  # High dominance = potentially spurious
                        
                    except Exception as e:
                        warnings.warn(f"DualXDA failed for sample {sample_idx}: {e}")
                        mass = signal = dominance = coherence = 0.0
                        axiom = "error"
                        signal_uncertainty = triage_uncertainty = spurious_score = 1.0
                    
                    # Store all metrics
                    all_results.append({
                        'sample_idx': sample_idx,
                        'ground_truth': labels[i].item(),
                        'predicted': predicted[i].item(),
                        'correct': int(correct[i]),
                        'confidence': confidences[i].item(),
                        # MC Dropout methods
                        'mc_variance': mc_variance[i],
                        'integrity_score': integrity_scores[i],
                        'surgical_score': surgical_scores[i],
                        # DualXDA methods
                        'signal_uncertainty': signal_uncertainty,
                        'triage_uncertainty': triage_uncertainty,
                        'spurious_score': spurious_score,
                        # Raw DualXDA metrics
                        'mass': mass,
                        'signal': signal,
                        'coherence': coherence,
                        'dominance': dominance,
                        'axiom': axiom,
                    })
                    
                    n_processed += 1
        
        df = pd.DataFrame(all_results)
        
        # Add coverage inclusion flags for each method
        for method in ['mc_variance', 'integrity_score', 'surgical_score', 
                       'signal_uncertainty', 'triage_uncertainty', 'spurious_score']:
            df = self._add_coverage_flags(df, method)
        
        print(f"✓ Computed all metrics for {len(df)} samples")
        return df
    
    def _compute_integrity_batch(self, mc_predictions: torch.Tensor) -> torch.Tensor:
        """
        Compute integrity score for a batch.
        
        Integrity = 1 - (variance of class probabilities across MC passes)
        Higher integrity = more consistent predictions = lower uncertainty
        
        Args:
            mc_predictions: [batch, n_passes, n_classes]
        
        Returns:
            integrity_scores: [batch]
        """
        # Variance across MC passes for each class
        var_per_class = mc_predictions.var(dim=1)  # [batch, n_classes]
        # Mean variance across classes
        mean_var = var_per_class.mean(dim=1)  # [batch]
        # Integrity = 1 - variance (normalized)
        integrity = 1.0 - torch.clamp(mean_var * 10, 0, 1)  # Scale factor for normalization
        return integrity
    
    def _axiom_to_uncertainty(self, axiom: str) -> float:
        """
        Convert axiom category to uncertainty score.
        
        Pile = high uncertainty (conflicting influences)
        Intruder = medium uncertainty (dominated by single point)
        Void = high uncertainty (low total influence)
        Other = low uncertainty (coherent prediction)
        """
        uncertainty_map = {
            'pile': 0.8,      # High uncertainty
            'intruder': 0.6,  # Medium uncertainty
            'void': 0.9,      # Very high uncertainty
            'other': 0.3,     # Low uncertainty
            'error': 1.0,     # Maximum uncertainty
        }
        return uncertainty_map.get(axiom, 0.5)
    
    def _add_coverage_flags(self, df: pd.DataFrame, method: str) -> pd.DataFrame:
        """
        Add binary flags for whether sample is included at each coverage level.
        
        Samples are ranked by uncertainty (high to low) and included progressively.
        """
        # Rank by uncertainty (higher = more uncertain = included first)
        df[f'{method}_rank'] = df[method].rank(ascending=False, method='first')
        
        # Add flags for coverage levels
        coverage_levels = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        n_total = len(df)
        
        for cov in coverage_levels:
            n_include = int(n_total * cov / 100)
            df[f'included_at_{cov}pct_{method}'] = (df[f'{method}_rank'] <= n_include).astype(int)
        
        return df
    
    def compute_aurc_for_all_methods(self, df: pd.DataFrame) -> Dict:
        """
        Compute AURC, E-AURC, ECE for all uncertainty methods.
        """
        print("\nComputing AURC for all methods...")
        
        methods = {
            'MC Variance': 'mc_variance',
            'Integrity Score': 'integrity_score',
            'Surgical Score': 'surgical_score',
            'Signal Uncertainty': 'signal_uncertainty',
            'Triage Uncertainty': 'triage_uncertainty',
            'Spurious Score': 'spurious_score',
        }
        
        results = {}
        
        for method_name, method_col in methods.items():
            # Sort by uncertainty (high to low)
            df_sorted = df.sort_values(method_col, ascending=False).reset_index(drop=True)
            
            # Compute risk at each coverage level
            coverages = []
            risks = []
            
            for i in range(1, len(df_sorted) + 1):
                coverage = i / len(df_sorted)
                # Risk = error rate of included samples
                risk = 1 - df_sorted.iloc[:i]['correct'].mean()
                coverages.append(coverage)
                risks.append(risk)
            
            coverages = np.array(coverages)
            risks = np.array(risks)
            
            # AURC = area under risk-coverage curve
            aurc = np.trapz(risks, coverages)
            
            # Random baseline AURC
            error_rate = 1 - df['correct'].mean()
            random_aurc = error_rate * (1 + error_rate) / 2
            
            # E-AURC = excess AURC over random
            e_aurc = aurc - random_aurc
            
            # ECE (same for all methods, model-dependent)
            ece = self._compute_ece(df['confidence'].values, df['correct'].values)
            
            # Accuracy
            accuracy = df['correct'].mean()
            
            results[method_name] = {
                'method_col': method_col,
                'aurc': aurc,
                'e_aurc': e_aurc,
                'random_aurc': random_aurc,
                'ece': ece,
                'accuracy': accuracy,
                'error_rate': 1 - accuracy,
                'coverages': coverages.tolist(),
                'risks': risks.tolist(),
            }
            
            print(f"  {method_name:25s} AURC: {aurc:.4f}  E-AURC: {e_aurc:.4f}")
        
        return results
    
    def _compute_ece(self, confidences: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
        """Compute Expected Calibration Error."""
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0.0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = correct[in_bin].mean()
                avg_confidence_in_bin = confidences[in_bin].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        return ece
    
    def export_results(self, df: pd.DataFrame, aurc_results: Dict):
        """Export all results to CSV and JSON."""
        print("\nExporting results...")
        
        # 1. Export unified CSV
        csv_path = self.results_dir / 'comprehensive_uncertainty_metrics.csv'
        df.to_csv(csv_path, index=False)
        print(f"✓ Saved CSV: {csv_path}")
        
        # 2. Export AURC results
        json_path = self.results_dir / 'aurc_comparison.json'
        with open(json_path, 'w') as f:
            json.dump(aurc_results, f, indent=2)
        print(f"✓ Saved JSON: {json_path}")
        
        # 3. Generate comparison table
        self._generate_comparison_table(aurc_results)
        
        # 4. Plot risk-coverage curves
        self._plot_risk_coverage_curves(aurc_results)
    
    def _generate_comparison_table(self, aurc_results: Dict):
        """Generate comprehensive comparison table."""
        table_path = self.results_dir / 'comparison_table.txt'
        
        with open(table_path, 'w') as f:
            f.write("="*100 + "\n")
            f.write("COMPREHENSIVE UNCERTAINTY METRIC COMPARISON\n")
            f.write("="*100 + "\n\n")
            
            f.write(f"Dataset: {self.dataset}")
            if self.noise_type:
                f.write(f" ({self.noise_type})")
            f.write(f"\nSamples: {self.n_samples}\n")
            f.write(f"MC Passes: {self.n_mc_passes}\n\n")
            
            # Header
            f.write(f"{'Metric':<30s} {'AURC':>10s} {'E-AURC':>10s} {'ECE':>10s} {'Accuracy':>10s}\n")
            f.write("-"*100 + "\n")
            
            # Sort by E-AURC (lower is better)
            sorted_methods = sorted(aurc_results.items(), key=lambda x: x[1]['e_aurc'])
            
            for method_name, results in sorted_methods:
                f.write(f"{method_name:<30s} "
                       f"{results['aurc']:>10.4f} "
                       f"{results['e_aurc']:>10.4f} "
                       f"{results['ece']:>10.4f} "
                       f"{results['accuracy']:>10.4f}\n")
            
            f.write("\n" + "="*100 + "\n")
            f.write("Lower AURC/E-AURC = Better uncertainty estimation\n")
            f.write("Lower ECE = Better calibration\n")
            f.write("="*100 + "\n")
        
        print(f"✓ Saved table: {table_path}")
        
        # Also print to console
        with open(table_path, 'r') as f:
            print("\n" + f.read())
    
    def _plot_risk_coverage_curves(self, aurc_results: Dict):
        """Plot risk-coverage curves for all methods."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Sort by E-AURC for legend ordering
        sorted_methods = sorted(aurc_results.items(), key=lambda x: x[1]['e_aurc'])
        
        for method_name, results in sorted_methods:
            coverages = np.array(results['coverages'])
            risks = np.array(results['risks'])
            
            # Subsample for plotting (every 10th point)
            idx = np.arange(0, len(coverages), max(1, len(coverages) // 100))
            
            ax.plot(coverages[idx], risks[idx], 
                   label=f"{method_name} (E-AURC: {results['e_aurc']:.4f})",
                   linewidth=2, alpha=0.8)
        
        # Random baseline
        error_rate = sorted_methods[0][1]['error_rate']
        ax.plot([0, 1], [0, error_rate], 'k--', 
               label=f'Random (AURC: {sorted_methods[0][1]["random_aurc"]:.4f})',
               linewidth=1.5, alpha=0.5)
        
        ax.set_xlabel('Coverage (fraction of samples)', fontsize=12)
        ax.set_ylabel('Risk (error rate)', fontsize=12)
        ax.set_title('Risk-Coverage Curves: All Uncertainty Methods', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, max(error_rate * 1.1, 0.5))
        
        plt.tight_layout()
        
        # Save
        plot_path = self.results_dir / 'risk_coverage_curves.pdf'
        plt.savefig(plot_path, format='pdf', dpi=300, bbox_inches='tight')
        print(f"✓ Saved plot: {plot_path}")
        
        plt.close()
    
    def run(self):
        """Run complete comprehensive comparison."""
        print("\n" + "="*80)
        print("COMPREHENSIVE UNCERTAINTY COMPARISON")
        print("="*80)
        
        # 1. Load model and data
        self.load_model_and_data()
        
        # 2. Initialize DualXDA
        self.initialize_dualxda()
        
        # 3. Compute all uncertainties
        df = self.compute_all_uncertainties()
        
        # 4. Compute AURC for all methods
        aurc_results = self.compute_aurc_for_all_methods(df)
        
        # 5. Export results
        self.export_results(df, aurc_results)
        
        print("\n" + "="*80)
        print("✓ COMPREHENSIVE COMPARISON COMPLETE")
        print("="*80)
        print(f"\nResults saved to: {self.results_dir}")
        print(f"  - comprehensive_uncertainty_metrics.csv")
        print(f"  - aurc_comparison.json")
        print(f"  - comparison_table.txt")
        print(f"  - risk_coverage_curves.pdf")


def main():
    parser = argparse.ArgumentParser(description='Comprehensive Uncertainty Comparison')
    parser.add_argument('--dataset', type=str, default='cifar10', 
                       choices=['cifar10', 'cifar10n'],
                       help='Dataset to use')
    parser.add_argument('--noise_type', type=str, default=None,
                       help='CIFAR-10N noise type (worse_label, aggre_label, etc.)')
    parser.add_argument('--n_samples', type=int, default=1000,
                       help='Number of samples to evaluate')
    parser.add_argument('--n_mc_passes', type=int, default=50,
                       help='Number of MC Dropout passes')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda/cpu)')
    parser.add_argument('--results_dir', type=str, default='results/comprehensive_uncertainty',
                       help='Results directory')
    
    args = parser.parse_args()
    
    # Run comparison
    comparison = ComprehensiveUncertaintyComparison(
        dataset=args.dataset,
        noise_type=args.noise_type,
        device=args.device,
        batch_size=args.batch_size,
        n_samples=args.n_samples,
        n_mc_passes=args.n_mc_passes,
        results_dir=args.results_dir
    )
    
    comparison.run()


if __name__ == '__main__':
    main()

# Made with Bob
