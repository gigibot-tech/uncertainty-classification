"""
Main Decoupling Experiment
This is THE critical experiment for your thesis.

Runs all three proofs:
1. OOD Detection (The Void) - SVHN
2. Noise Filtering (The Pile) - CIFAR-10N
3. Baseline Comparison - CIFAR-10 Clean

Generates the histograms that prove epistemic/aleatoric decoupling.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import yaml
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.models.mc_dropout_model import create_mc_dropout_model
from src.metrics.mc_dropout_uq import batch_mc_dropout_uncertainty
from src.metrics.surgical_score import batch_surgical_score, SurgicalScoreCalculator
from src.data.cifar10_loader import get_cifar10_loaders
from src.data.svhn_loader import SVHNDataset
from src.utils.checkpoints import resolve_checkpoint_path


class DecouplingExperiment:
    """
    The core experiment that proves epistemic/aleatoric decoupling.
    """
    
    def __init__(self, config_path='../config/experiment_config.yaml'):
        """Load configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device(
            self.config['device'] if torch.cuda.is_available() else 'cpu'
        )
        print(f"Using device: {self.device}")
        
        # Create results directory
        self.results_dir = Path('../results/decoupling')
        self.results_dir.mkdir(parents=True, exist_ok=True)
    
    def load_model(self, checkpoint_path):
        """Load trained model."""
        print(f"Loading model from {checkpoint_path}")
        
        model = create_mc_dropout_model(
            architecture=self.config['model']['architecture'],
            num_classes=self.config['model']['num_classes'],
            dropout_rate=self.config['model']['dropout_rate']
        )
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        model.eval()
        
        print(f"Model loaded successfully")
        return model
    
    def run_proof_1_ood_detection(self, model):
        """
        Proof 1: OOD Detection (The Void)
        
        Expected: Both MC Dropout and Surgical Score spike on SVHN.
        Proves: Surgical Score retains epistemic detection capability.
        """
        print("\n" + "="*60)
        print("PROOF 1: OOD DETECTION (THE VOID)")
        print("="*60)
        
        # Load SVHN (OOD)
        svhn_dataset = SVHNDataset(
            root=self.config['datasets']['svhn']['root'],
            download=self.config['datasets']['svhn']['download']
        )
        svhn_loader = svhn_dataset.get_subset_loader(
            n_samples=self.config['experiments']['ood_detection']['n_samples'],
            batch_size=self.config['training']['batch_size']
        )
        
        # Calculate uncertainties
        print("Calculating MC Dropout uncertainty on SVHN...")
        mc_results = batch_mc_dropout_uncertainty(
            model, svhn_loader,
            n_passes=self.config['mc_dropout']['n_forward_passes'],
            device=self.device
        )
        
        print("Calculating Surgical Score on SVHN...")
        surgical_results = batch_surgical_score(
            model, svhn_loader,
            n_passes=self.config['mc_dropout']['n_forward_passes'],
            device=self.device
        )
        
        # Statistics
        print(f"\nOOD (SVHN) Statistics:")
        print(f"MC Dropout Variance: {mc_results['mean_variance'].mean():.4f} ± {mc_results['mean_variance'].std():.4f}")
        print(f"Surgical Score: {surgical_results['surgical_score'].mean():.4f} ± {surgical_results['surgical_score'].std():.4f}")
        print(f"Integrity Score: {surgical_results['integrity_score'].mean():.4f} ± {surgical_results['integrity_score'].std():.4f}")
        
        return {
            'mc_variance': mc_results['mean_variance'],
            'surgical_score': surgical_results['surgical_score'],
            'integrity_score': surgical_results['integrity_score']
        }
    
    def run_proof_2_noise_filtering(self, model):
        """
        Proof 2: Noise Filtering (The Pile)
        
        Expected: MC Dropout spikes, Surgical Score drops to ~0.
        Proves: Surgical Score filters aleatoric noise.
        """
        print("\n" + "="*60)
        print("PROOF 2: NOISE FILTERING (THE PILE)")
        print("="*60)
        
        try:
            from src.data.cifar10n_loader import CIFAR10NLabelView, get_cifar10n_loaders
            
            # Load CIFAR-10N (Noisy)
            train_loader, train_dataset, _, _ = get_cifar10n_loaders(
                root=self.config['datasets']['cifar10n']['root'],
                noise_type=self.config['datasets']['cifar10n']['noise_type'],
                batch_size=self.config['training']['batch_size']
            )
            
            print(f"Dataset noise rate: {train_dataset.noise_rate*100:.2f}%")
            
            # Get only noisy samples
            noisy_indices = train_dataset.get_noisy_samples()
            print(f"Analyzing {len(noisy_indices)} noisy samples...")
            
            # Create subset loader for noisy samples
            # train_dataset returns (image, noisy_label, clean_label, is_noisy). Wrap to (image, label)
            # so downstream metric code doesn't break.
            noisy_view = CIFAR10NLabelView(train_dataset, label_mode="clean")
            noisy_subset = torch.utils.data.Subset(noisy_view, noisy_indices[:1000].tolist())
            noisy_loader = torch.utils.data.DataLoader(
                noisy_subset,
                batch_size=self.config['training']['batch_size'],
                shuffle=False,
                num_workers=self.config['num_workers']
            )
            
            # Calculate uncertainties
            print("Calculating MC Dropout uncertainty on noisy samples...")
            mc_results = batch_mc_dropout_uncertainty(
                model, noisy_loader,
                n_passes=self.config['mc_dropout']['n_forward_passes'],
                device=self.device
            )
            
            print("Calculating Surgical Score on noisy samples...")
            surgical_results = batch_surgical_score(
                model, noisy_loader,
                n_passes=self.config['mc_dropout']['n_forward_passes'],
                device=self.device
            )
            
            # Statistics
            print(f"\nNoisy Samples Statistics:")
            print(f"MC Dropout Variance: {mc_results['mean_variance'].mean():.4f} ± {mc_results['mean_variance'].std():.4f}")
            print(f"Surgical Score: {surgical_results['surgical_score'].mean():.4f} ± {surgical_results['surgical_score'].std():.4f}")
            print(f"Integrity Score: {surgical_results['integrity_score'].mean():.4f} ± {surgical_results['integrity_score'].std():.4f}")
            print(f"Samples flagged as aleatoric: {surgical_results['is_aleatoric'].sum()} / {len(surgical_results['is_aleatoric'])}")
            
            return {
                'mc_variance': mc_results['mean_variance'],
                'surgical_score': surgical_results['surgical_score'],
                'integrity_score': surgical_results['integrity_score']
            }
            
        except FileNotFoundError as e:
            print(f"\nWarning: CIFAR-10N not available: {e}")
            print("Skipping Proof 2. Please download CIFAR-10N to run this experiment.")
            return None
    
    def run_proof_3_clean_baseline(self, model):
        """
        Proof 3: Clean Baseline
        
        Expected: Both metrics show low uncertainty.
        Proves: Both metrics work correctly on clean data.
        """
        print("\n" + "="*60)
        print("PROOF 3: CLEAN BASELINE")
        print("="*60)
        
        # Load CIFAR-10 Clean
        _, test_loader = get_cifar10_loaders(
            root=self.config['datasets']['cifar10']['root'],
            batch_size=self.config['training']['batch_size'],
            download=self.config['datasets']['cifar10']['download']
        )
        
        # Calculate uncertainties
        print("Calculating MC Dropout uncertainty on clean data...")
        mc_results = batch_mc_dropout_uncertainty(
            model, test_loader,
            n_passes=self.config['mc_dropout']['n_forward_passes'],
            device=self.device
        )
        
        print("Calculating Surgical Score on clean data...")
        surgical_results = batch_surgical_score(
            model, test_loader,
            n_passes=self.config['mc_dropout']['n_forward_passes'],
            device=self.device
        )
        
        # Statistics
        print(f"\nClean Data Statistics:")
        print(f"MC Dropout Variance: {mc_results['mean_variance'].mean():.4f} ± {mc_results['mean_variance'].std():.4f}")
        print(f"Surgical Score: {surgical_results['surgical_score'].mean():.4f} ± {surgical_results['surgical_score'].std():.4f}")
        print(f"Integrity Score: {surgical_results['integrity_score'].mean():.4f} ± {surgical_results['integrity_score'].std():.4f}")
        
        return {
            'mc_variance': mc_results['mean_variance'],
            'surgical_score': surgical_results['surgical_score'],
            'integrity_score': surgical_results['integrity_score']
        }
    
    def plot_comparison_histograms(self, clean_results, ood_results, noisy_results=None):
        """
        Generate the critical comparison histograms for thesis.
        
        This is THE figure that proves your contribution.
        """
        print("\n" + "="*60)
        print("GENERATING COMPARISON HISTOGRAMS")
        print("="*60)
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.dpi'] = self.config['visualization']['dpi']
        
        # Create figure with subplots
        n_rows = 2 if noisy_results is None else 3
        fig, axes = plt.subplots(n_rows, 2, figsize=(14, 4*n_rows))
        
        # Row 1: Clean Data
        self._plot_histogram_pair(
            axes[0, 0], axes[0, 1],
            clean_results['mc_variance'],
            clean_results['surgical_score'],
            "Clean Data (CIFAR-10)",
            "Low Epistemic, Low Aleatoric"
        )
        
        # Row 2: OOD Data
        self._plot_histogram_pair(
            axes[1, 0], axes[1, 1],
            ood_results['mc_variance'],
            ood_results['surgical_score'],
            "OOD Data (SVHN)",
            "High Epistemic, Low Aleatoric"
        )
        
        # Row 3: Noisy Data (if available)
        if noisy_results is not None:
            self._plot_histogram_pair(
                axes[2, 0], axes[2, 1],
                noisy_results['mc_variance'],
                noisy_results['surgical_score'],
                "Noisy Data (CIFAR-10N)",
                "Low Epistemic, High Aleatoric"
            )
        
        plt.tight_layout()
        
        # Save figure
        save_path = self.results_dir / 'decoupling_comparison.pdf'
        plt.savefig(save_path, format='pdf', bbox_inches='tight')
        print(f"Saved comparison plot to: {save_path}")
        
        plt.show()
    
    def _plot_histogram_pair(self, ax1, ax2, mc_variance, surgical_score, title, subtitle):
        """Helper to plot histogram pair."""
        # MC Dropout
        ax1.hist(mc_variance.numpy(), bins=50, alpha=0.7, color='blue', edgecolor='black')
        ax1.set_xlabel('MC Dropout Variance', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title(f'{title}\nMC Dropout (Baseline)', fontsize=13, fontweight='bold')
        ax1.text(0.95, 0.95, subtitle, transform=ax1.transAxes,
                ha='right', va='top', fontsize=10, style='italic',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax1.grid(True, alpha=0.3)
        
        # Surgical Score
        ax2.hist(surgical_score.numpy(), bins=50, alpha=0.7, color='red', edgecolor='black')
        ax2.set_xlabel('Surgical Score', fontsize=12)
        ax2.set_ylabel('Frequency', fontsize=12)
        ax2.set_title(f'{title}\nSurgical Score (Proposed)', fontsize=13, fontweight='bold')
        ax2.text(0.95, 0.95, subtitle, transform=ax2.transAxes,
                ha='right', va='top', fontsize=10, style='italic',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax2.grid(True, alpha=0.3)
    
    def run_full_experiment(self, model_checkpoint):
        """Run all three proofs and generate plots."""
        print("\n" + "="*60)
        print("DUALXDA DECOUPLING EXPERIMENT")
        print("="*60)
        
        # Load model
        model = self.load_model(model_checkpoint)
        
        # Run all proofs
        clean_results = self.run_proof_3_clean_baseline(model)
        ood_results = self.run_proof_1_ood_detection(model)
        noisy_results = self.run_proof_2_noise_filtering(model)
        
        # Generate comparison plots
        self.plot_comparison_histograms(clean_results, ood_results, noisy_results)
        
        print("\n" + "="*60)
        print("EXPERIMENT COMPLETE")
        print("="*60)
        print(f"Results saved to: {self.results_dir}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run decoupling experiment')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to trained model checkpoint (defaults to ./checkpoints/best.pth or env DTAG_CHECKPOINT)')
    parser.add_argument('--config', type=str, 
                       default='../config/experiment_config.yaml',
                       help='Path to config file')
    
    args = parser.parse_args()
    
    ckpt_path = resolve_checkpoint_path(args.checkpoint)
    if not ckpt_path:
        raise ValueError("No checkpoint provided and ./checkpoints/best.pth not found (and env DTAG_CHECKPOINT not set).")

    # Run experiment
    experiment = DecouplingExperiment(config_path=args.config)
    experiment.run_full_experiment(str(ckpt_path))

# Made with Bob
