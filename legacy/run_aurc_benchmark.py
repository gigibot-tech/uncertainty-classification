"""
AURC Benchmark: DINOv2 vs Classic Baselines
Implements Phase 1 of the "Modern Exzellenz" validation experiment.

This script compares:
1. Classic Baselines: VGG-16, ResNet-50 with MSP (Maximum Softmax Probability)
2. Modern Approach: DINOv2 with MC Dropout + Surgical Score

Metrics:
- AURC (Area Under Risk-Coverage): Lower is better
- E-AURC (Excess AURC): Improvement over random baseline
- ECE (Expected Calibration Error): Calibration quality
- NLL (Negative Log-Likelihood): Prediction confidence

Usage:
    # Run classic baselines
    python run_aurc_benchmark.py --baseline vgg16
    python run_aurc_benchmark.py --baseline resnet50
    
    # Run modern approach (DINOv2 + Surgical Score)
    python run_aurc_benchmark.py --modern dinov2
    
    # Compare all methods
    python run_aurc_benchmark.py --compare-all
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse
import json
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional
import sys
import os
from datetime import datetime

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.models.baseline_models import create_baseline_model, batch_predict_with_msp
from src.models.mc_dropout_model import MCDropoutResNet
from src.models.dinov2_backbone import DINOv2WithMCDropout
from src.metrics.standard_uq_metrics import StandardUQMetrics
from src.metrics.surgical_score import SurgicalScoreCalculator, batch_surgical_score
from src.metrics.mc_dropout_uq import batch_mc_dropout_uncertainty
from src.metrics.integrity_score import IntegrityScoreCalculator
from src.data.cifar10_loader import CIFAR10Dataset
from src.data.cifar10n_loader import CIFAR10NLoader
from src.data.dinov2_transforms import dinov2_eval_transform
from src.utils.checkpoints import resolve_checkpoint_path, load_checkpoint_weights
from src.experiments.dualxda_stream import (
    compute_dualxda_scores_streaming,
    compute_dualxda_attributed_softmax_scores_streaming,
)
from src.triage.dualxda_axioms import DualXDATracer, AxiomThresholds, infer_classifier_layer_name


class AURCBenchmark:
    """
    AURC Benchmark comparing classic baselines with modern approaches.
    
    Phase 1: Establish baselines (VGG-16, ResNet-50 with MSP)
    Phase 2: Validate modern approach (DINOv2 + Surgical Score)
    Phase 3: Statistical comparison and visualization
    """
    
    def __init__(
        self,
        dataset='cifar10',
        device='cuda',
        batch_size=64,
        results_dir='results/aurc_benchmark'
    ):
        self.dataset = dataset
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.batch_size = batch_size
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Create timestamp for this run (prevents overwriting)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Initialize metrics calculator
        self.metrics = StandardUQMetrics(n_bins=15)
        
        print(f"AURC Benchmark initialized")
        print(f"  Dataset: {dataset}")
        print(f"  Device: {self.device}")
        print(f"  Results: {self.results_dir}")
        print(f"  Timestamp: {self.timestamp}")
    
    def load_dataset(self, split: str = 'test', input_preproc: str = "cifar"):
        """
        Load evaluation dataset.

        input_preproc:
          - "cifar": native 32x32 + CIFAR normalization (for ResNet18-style CIFAR models)
          - "imagenet": 224x224 + ImageNet normalization (for DINOv2 and ImageNet-pretrained classics)
        """
        if self.dataset == 'cifar10':
            if input_preproc == "imagenet":
                from torchvision import datasets
                transform = dinov2_eval_transform()
                ds = datasets.CIFAR10(root='./data/cifar10', train=(split != 'test'), download=True, transform=transform)
                dataloader = torch.utils.data.DataLoader(
                    ds,
                    batch_size=self.batch_size,
                    shuffle=False,
                    num_workers=0,
                )
            else:
                cifar_loader = CIFAR10Dataset(root='./data/cifar10', download=True)
                if split == 'test':
                    dataloader = cifar_loader.get_test_loader(
                        batch_size=self.batch_size,
                        num_workers=4
                    )
                else:
                    dataloader = cifar_loader.get_train_loader(
                        batch_size=self.batch_size,
                        augment=False,
                        num_workers=4,
                        shuffle=False
                    )
        elif self.dataset == 'cifar10n':
            loader = CIFAR10NLoader(noise_type='worse_label')
            dataset = loader.get_test_dataset()
            dataloader = torch.utils.data.DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=4
            )
        else:
            raise ValueError(f"Unknown dataset: {self.dataset}")
        
        print(f"Loaded dataset from {self.dataset} ({split})")
        return dataloader
    
    def evaluate_baseline(
        self,
        model_name: str,
        checkpoint_path: str = None
    ) -> Dict:
        """
        Evaluate classic baseline model (VGG-16, ResNet-50 with MSP).
        
        Args:
            model_name: One of ['vgg16', 'resnet50', 'resnet18']
            checkpoint_path: Optional path to trained checkpoint
            
        Returns:
            Dictionary with AURC, E-AURC, ECE, NLL metrics
        """
        print(f"\n{'='*60}")
        print(f"Evaluating Baseline: {model_name.upper()}")
        print(f"{'='*60}")
        
        # Create model
        num_classes = 10 if 'cifar' in self.dataset else 100
        model = create_baseline_model(
            model_name,
            num_classes=num_classes,
            pretrained=(checkpoint_path is None),
            device=self.device
        )
        
        # Load checkpoint if provided
        if checkpoint_path:
            print(f"Loading checkpoint: {checkpoint_path}")
            ckpt = torch.load(checkpoint_path, map_location=self.device)
            load_checkpoint_weights(model, ckpt)
        
        # Load data. ImageNet-pretrained baselines expect 224x224 + ImageNet normalization.
        dataloader = self.load_dataset(input_preproc="imagenet")
        
        # Get predictions and MSP uncertainty
        print("Computing predictions and MSP uncertainty...")
        predictions, uncertainties, labels = batch_predict_with_msp(
            model, dataloader, device=self.device
        )
        
        # Calculate metrics
        print("Calculating metrics...")
        results = self._calculate_metrics(
            predictions, labels, uncertainties, method_name=f"{model_name}_msp"
        )
        
        # Save results
        self._save_results(results, f"{model_name}_baseline")
        
        return results
    
    def evaluate_modern(
        self,
        model_type: str = 'dinov2',
        checkpoint_path: str = None,
        use_surgical_score: bool = True
    ) -> Dict:
        """
        Evaluate modern approach with multiple uncertainty metrics.
        
        Calculates AURC for probability-based and attribution-based uncertainty methods:
        1. MSP Uncertainty (1 - max softmax) - Direct softmax-magnitude baseline
        2. SIRC Score - Combined single-pass confidence/entropy baseline
        3. MC Dropout Variance (σ²) - Total uncertainty
        4. Predictive Entropy (H) - Total uncertainty (entropy-based)
        5. Mutual Information (MI) - Epistemic uncertainty proxy
        
        Plus DualXDA methods (if available):
        6. Signal Uncertainty - Conflicting training evidence
        7. Triage Uncertainty - Axiom-based data quality
        8. Spurious Score - Spurious feature reliance
        
        Args:
            model_type: 'dinov2' or 'resnet18_mcdropout'
            checkpoint_path: Path to trained checkpoint
            use_surgical_score: Deprecated (kept for compatibility)
            
        Returns:
            Dictionary with AURC metrics for all uncertainty methods
        """
        print(f"\n{'='*60}")
        print(f"Evaluating Modern: {model_type.upper()}")
        print(f"Computing Multiple Uncertainty Metrics")
        print(f"{'='*60}")
        
        # Create model
        num_classes = 10 if 'cifar' in self.dataset else 100
        
        if model_type == 'dinov2':
            model = DINOv2WithMCDropout(num_classes=num_classes, dropout_rate=0.3)
        else:
            model = MCDropoutResNet(num_classes=num_classes, dropout_rate=0.3, pretrained=False)
        
        # Load checkpoint
        if checkpoint_path is None:
            checkpoint_path = resolve_checkpoint_path(None)
        
        if checkpoint_path:
            print(f"Loading checkpoint: {checkpoint_path}")
            ckpt = torch.load(checkpoint_path, map_location=self.device)
            load_checkpoint_weights(model, ckpt)
        else:
            raise ValueError("Checkpoint required for modern models")
        
        model = model.to(self.device)
        model.eval()
        
        # Load data. DINOv2 expects 224x224 + ImageNet normalization; ResNet18 MC-dropout expects CIFAR preprocessing.
        preproc = "imagenet" if model_type == "dinov2" else "cifar"
        dataloader = self.load_dataset(input_preproc=preproc)
        
        if False:
            # Get predictions and MC Dropout uncertainty
            print("Computing MC Dropout predictions and uncertainty...")
            results_dict = batch_mc_dropout_uncertainty(
                model, dataloader, n_passes=50, device=self.device
            )
            
            predictions = results_dict['predictions']
            labels = results_dict['labels']
            
            # Extract MC Dropout uncertainty components
            mc_variance = results_dict['mean_variance']
            entropy = results_dict['entropy']
            mutual_info = results_dict['mutual_info']
            sirc_score = results_dict['sirc_score']
            
            # Compute Integrity Score using the proper IntegrityScoreCalculator
            print("Computing Integrity Score (data quality)...")
            integrity_calculator = IntegrityScoreCalculator()
            
            # Need to get MC predictions for integrity calculation
            # Re-run MC forward passes to get stacked predictions
            all_integrity_scores = []
            model.eval()
            with torch.no_grad():
                for data, _ in dataloader:
                    data = data.to(self.device)
                    mc_predictions = model.mc_forward(data, n_passes=50)
                    integrity = integrity_calculator.calculate_integrity_score(mc_predictions)
                    all_integrity_scores.append(integrity.cpu())
            
            integrity_score = torch.cat(all_integrity_scores)
            
            # Store components for CSV export
            surgical_components = {
                'mc_variance': mc_variance,
                'entropy': entropy,
                'mutual_info': mutual_info,
                'integrity_score': integrity_score,
                'sirc_score': sirc_score,
            }
        
        # Compute single-pass predictive probabilities once.
        print("\nComputing single-pass softmax probabilities...")
        from src.metrics.mc_dropout_uq import calculate_sirc_score

        all_single_pass_probs = []
        all_single_pass_labels = []
        model.eval()
        with torch.no_grad():
            for data, target in dataloader:
                data = data.to(self.device)
                logits = model(data)
                probs = torch.softmax(logits, dim=-1)
                all_single_pass_probs.append(probs.cpu())
                all_single_pass_labels.append(target)

        single_pass_predictions = torch.cat(all_single_pass_probs)
        single_pass_labels = torch.cat(all_single_pass_labels)
        msp_uncertainty = 1.0 - single_pass_predictions.max(dim=1).values

        # Compute SIRC Score (efficient single-pass baseline)
        # SIRC = -log(p_max) × H(p) - combines confidence and entropy
        print("Computing SIRC Score (fast single-pass baseline)...")
        sirc_score = calculate_sirc_score(single_pass_predictions)

        # Use single-pass softmax probabilities as the main predictions if not already set
        if 'predictions' not in locals():
            predictions = single_pass_predictions
            labels = single_pass_labels

        # Initialize surgical_components if not already set
        if 'surgical_components' not in locals():
            surgical_components = {}

        surgical_components['msp_uncertainty'] = msp_uncertainty
        surgical_components['sirc_score'] = sirc_score

        # Compute DualXDA-based uncertainty scores once (if available), then reuse in all AURC runs.
        dualxda_scores = None
        dualxda_softmax_scores = None
        print("\n" + "="*60)
        print("Computing DualXDA Uncertainty Scores")
        print("="*60)
        try:
            train_loader = self.load_dataset(split='train', input_preproc=preproc)
            train_dataset = train_loader.dataset

            layer_name = infer_classifier_layer_name(model)
            print(f"Initializing DualXDA tracer (layer: {layer_name})...")
            tracer = DualXDATracer(
                model=model,
                train_dataset=train_dataset,
                layer_name=layer_name,
                device=str(self.device),
                cache_dir='./cache/dualxda',
                thresholds=AxiomThresholds(
                    tau_mass=0.0,
                    tau_signal=0.04,
                    tau_dom=0.13,
                    pile_metric='coherence'
                )
            )

            print("Computing DualXDA attributions (streaming scalars)...")
            test_loader = self.load_dataset(split='test', input_preproc=preproc)
            dualxda_scores = compute_dualxda_scores_streaming(
                tracer=tracer,
                dataloader=test_loader,
                mean_predictions=predictions,
                device=self.device,
                drop_zero_columns=False,
                desc="DualXDA attributions",
            )

            dualxda_softmax_scores = compute_dualxda_attributed_softmax_scores_streaming(
                tracer=tracer,
                dataloader=test_loader,
                mean_predictions=predictions,
                device=self.device,
                drop_zero_columns=False,
                desc="DualXDA attributed softmax",
            )

            surgical_components.update({
                'signal_uncertainty': dualxda_scores["signal_uncertainty"],
                'triage_uncertainty': dualxda_scores["triage_uncertainty"],
                'spurious_score': dualxda_scores["spurious_score"],
                'mass': dualxda_scores["mass"],
                'signal': dualxda_scores["signal"],
                'coherence': dualxda_scores["coherence"],
                'dominance': dualxda_scores["dominance"],
                'attributed_softmax_confidence': dualxda_softmax_scores["attributed_softmax_confidence"],
                'attributed_softmax_uncertainty': dualxda_softmax_scores["attributed_softmax_uncertainty"],
                'attributed_coherence_confidence': dualxda_softmax_scores["attributed_coherence_confidence"],
                'attributed_coherence_uncertainty': dualxda_softmax_scores["attributed_coherence_uncertainty"],
                'attributed_softmax_coherence_confidence': dualxda_softmax_scores["attributed_softmax_coherence_confidence"],
                'attributed_softmax_coherence_uncertainty': dualxda_softmax_scores["attributed_softmax_coherence_uncertainty"],
            })

            tracer.remove_hook()
            print("✓ DualXDA scores computed successfully")
        except Exception as e:
            print(f"\n⚠️  DualXDA computation failed: {e}")
            print("Continuing with MC Dropout scores only...")
        
        # Calculate AURC for each uncertainty metric
        print("\n" + "="*60)
        print("AURC Comparison: Multiple Uncertainty Metrics")
        print("="*60)
        
        all_results = {}
        
        # 1. AURC by MSP Uncertainty (direct softmax-magnitude baseline)
        print("\n1️⃣  MSP Uncertainty - Direct Softmax Magnitude")
        results_msp = self._calculate_metrics(
            predictions, labels, msp_uncertainty,
            method_name=f"{model_type}_msp",
            surgical_components=surgical_components
        )
        all_results['msp'] = results_msp

        # 2. AURC by SIRC Score (Fast Single-Pass Baseline)
        print("\n2️⃣  SIRC Score - Fast Single-Pass Baseline ⚡")
        results_sirc = self._calculate_metrics(
            predictions, labels, sirc_score,
            method_name=f"{model_type}_sirc",
            surgical_components=surgical_components
        )
        all_results['sirc'] = results_sirc
        
        if dualxda_scores is not None:
            # 3. AURC by attributed softmax uncertainty
            print("\n3️⃣  Attributed Softmax Uncertainty - DualDA Classwise Softmax")
            results_attr_softmax = self._calculate_metrics(
                predictions, labels, dualxda_softmax_scores["attributed_softmax_uncertainty"],
                method_name=f"{model_type}_attributed_softmax_uncertainty",
                surgical_components=surgical_components
            )
            all_results['attributed_softmax_uncertainty'] = results_attr_softmax

            # 4. AURC by attributed coherence uncertainty
            print("\n4️⃣  Attributed Coherence Uncertainty - Winning-Class Evidence Coherence")
            results_attr_coherence = self._calculate_metrics(
                predictions, labels, dualxda_softmax_scores["attributed_coherence_uncertainty"],
                method_name=f"{model_type}_attributed_coherence_uncertainty",
                surgical_components=surgical_components
            )
            all_results['attributed_coherence_uncertainty'] = results_attr_coherence

            # 5. AURC by attributed softmax-coherence uncertainty
            print("\n5️⃣  Attributed Softmax-Coherence Uncertainty - Probability × Evidence Consistency")
            results_attr_combo = self._calculate_metrics(
                predictions, labels, dualxda_softmax_scores["attributed_softmax_coherence_uncertainty"],
                method_name=f"{model_type}_attributed_softmax_coherence_uncertainty",
                surgical_components=surgical_components
            )
            all_results['attributed_softmax_coherence_uncertainty'] = results_attr_combo

            # 6. AURC by Signal Uncertainty
            print("\n6️⃣  Signal Uncertainty - Conflicting Training Evidence")
            results_signal = self._calculate_metrics(
                predictions, labels, dualxda_scores["signal_uncertainty"],
                method_name=f"{model_type}_signal_uncertainty",
                surgical_components=surgical_components
            )
            all_results['signal_uncertainty'] = results_signal

            # 7. AURC by Triage Uncertainty
            print("\n7️⃣  Triage Uncertainty - Axiom-Based Data Quality")
            results_triage = self._calculate_metrics(
                predictions, labels, dualxda_scores["triage_uncertainty"],
                method_name=f"{model_type}_triage_uncertainty",
                surgical_components=surgical_components
            )
            all_results['triage_uncertainty'] = results_triage

            # 8. AURC by Spurious Score
            print("\n8️⃣  Spurious Score - Spurious Feature Reliance")
            results_spurious = self._calculate_metrics(
                predictions, labels, dualxda_scores["spurious_score"],
                method_name=f"{model_type}_spurious_score",
                surgical_components=surgical_components
            )
            all_results['spurious_score'] = results_spurious

        # Print comparison summary
        self._print_uncertainty_comparison(all_results)
        
        # Save combined results
        self._save_results(all_results, f"{model_type}_multi_uncertainty")
        
        return all_results
    
    def _calculate_metrics(
        self,
        predictions: torch.Tensor,
        labels: torch.Tensor,
        uncertainties: torch.Tensor,
        method_name: str,
        surgical_components: Optional[Dict] = None
    ) -> Dict:
        """Calculate all metrics for a method."""
        
        # AURC and E-AURC
        print(f"  Computing AURC...", end=" ")
        aurc, coverages, risks = self.metrics.calculate_aurc(predictions, labels, uncertainties)
        print(f"✓")
        
        # E-AURC in the standard selective-classification literature:
        # excess over the *optimal* risk–coverage area (perfect ranker on correctness).
        e_aurc, _aurc_check, aurc_opt = self.metrics.calculate_eaurc(predictions, labels, uncertainties)
        # Keep the "random baseline" around as an additional diagnostic, but do not
        # present it as E-AURC.
        error_rate = 1.0 - (predictions.argmax(dim=1) == labels).float().mean().item()
        random_aurc = error_rate * 0.5
        
        # ECE (with error handling)
        try:
            ece = self.metrics.calculate_ece(predictions, labels)
        except Exception as e:
            print(f"⚠️  Warning: ECE calculation failed: {e}")
            ece = float('nan')
        
        # NLL (with error handling)
        try:
            nll = self.metrics.calculate_nll(predictions, labels)
        except Exception as e:
            print(f"⚠️  Warning: NLL calculation failed: {e}")
            nll = float('nan')
        
        # Accuracy
        accuracy = (predictions.argmax(dim=1) == labels).float().mean().item()
        
        results = {
            'method': method_name,
            'aurc': aurc,
            'e_aurc': e_aurc,
            'aurc_opt': float(aurc_opt),
            'random_aurc': float(random_aurc),
            'ece': ece,
            'nll': nll,
            'accuracy': accuracy,
            'error_rate': error_rate,
            'coverages': coverages.tolist(),
            'risks': risks.tolist(),
            'n_samples': len(labels)
        }
        
        # Print summary
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  AURC: {aurc:.4f}")
        print(f"  E-AURC (vs optimal): {e_aurc:.4f}")
        print(f"  ECE: {ece:.4f}")
        
        # Save detailed per-sample CSV
        print(f"  Saving CSV...", end=" ")
        self._save_sample_details_csv(
            predictions, labels, uncertainties, method_name, surgical_components
        )
        print(f"✓")
        
        return results
    
    def _print_uncertainty_comparison(self, all_results: Dict):
        """Print comparison table of different uncertainty metrics."""
        print("\n" + "="*80)
        print("UNCERTAINTY METRIC COMPARISON")
        print("="*80)
        print(f"{'Metric':<40} {'AURC':>10} {'E-AURC':>10} {'ECE':>10} {'Acc':>10}")
        print("-"*80)
        
        for metric_name, results in all_results.items():
            display_name = {
                'msp': 'MSP Uncertainty (1 - max softmax)',
                'attributed_softmax_uncertainty': 'Attributed Softmax Unc. (DualXDA)',
                'attributed_coherence_uncertainty': 'Attributed Coherence Unc. (DualXDA)',
                'attributed_softmax_coherence_uncertainty': 'Attr. Softmax-Coherence Unc. (DualXDA)',
                'mc_variance': 'MC Dropout Variance (σ²)',
                'entropy': 'Predictive Entropy (H)',
                'mutual_info': 'Mutual Information (MI)',
                'integrity': 'Integrity Score (I⁻¹)',
                'sirc': 'SIRC Score ⭐',
                'signal_uncertainty': 'Signal Uncertainty (DualXDA)',
                'triage_uncertainty': 'Triage Uncertainty (DualXDA)',
                'spurious_score': 'Spurious Score (DualXDA)'
            }.get(metric_name, metric_name)
            
            print(f"{display_name:<40} "
                  f"{results['aurc']:>10.4f} "
                  f"{results['e_aurc']:>10.4f} "
                  f"{results['ece']:>10.4f} "
                  f"{results['accuracy']:>10.4f}")
        
        print("="*80)
        
        # Find best method
        best_metric = min(all_results.items(), key=lambda x: x[1]['aurc'])
        improvement = {}
        for name, res in all_results.items():
            if name != best_metric[0]:
                improvement[name] = ((res['aurc'] - best_metric[1]['aurc']) / res['aurc']) * 100
        
        print(f"\n🏆 Best AURC: {best_metric[0]} ({best_metric[1]['aurc']:.4f})")
        if improvement:
            print(f"   Improvements over other metrics:")
            for name, pct in improvement.items():
                print(f"     vs {name}: {pct:+.1f}%")
    
    def _save_sample_details_csv(
        self,
        predictions: torch.Tensor,
        labels: torch.Tensor,
        uncertainties: torch.Tensor,
        method_name: str,
        surgical_components: Optional[Dict] = None
    ):
        """
        Save detailed per-sample data to CSV for analysis.
        
        CSV includes:
        - sample_idx: Sample index
        - ground_truth: True label
        - predicted: Predicted label
        - correct: Boolean (1 if correct, 0 if incorrect)
        - confidence: Max softmax probability
        - uncertainty_score: Uncertainty/relevance score used for ranking
        - rank: Rank by uncertainty (1 = most confident)
        - included_at_X%: Boolean columns for each coverage threshold
        
        For modern methods with surgical_components:
        - msp_uncertainty: Direct softmax-magnitude uncertainty (1 - max softmax)
        - mc_variance: Raw MC Dropout variance (σ²)
        - integrity_score: Data quality score (I)
        - surgical_score: Epistemic uncertainty (σ² × I)
        - attributed_softmax_confidence / uncertainty: softmax over classwise attributed scores
        - attributed_coherence_confidence / uncertainty: coherence of attributed support for predicted class
        - attributed_softmax_coherence_confidence / uncertainty: combined attributed probability and coherence
        """
        # Convert to numpy
        predictions_np = predictions.cpu().numpy()
        labels_np = labels.cpu().numpy()
        uncertainties_np = uncertainties.cpu().numpy()
        
        # Get predicted labels and confidence
        predicted_labels = predictions_np.argmax(axis=1)
        confidences = predictions_np.max(axis=1)
        
        # Calculate correctness
        correct = (predicted_labels == labels_np).astype(int)
        
        # Rank by uncertainty (lower uncertainty = higher confidence = lower rank number)
        # Sort indices by uncertainty ascending (most confident first)
        sorted_indices = np.argsort(uncertainties_np)
        ranks = np.empty_like(sorted_indices)
        ranks[sorted_indices] = np.arange(len(sorted_indices)) + 1
        
        # Create base dataframe
        df = pd.DataFrame({
            'sample_idx': np.arange(len(labels_np)),
            'ground_truth': labels_np,
            'predicted': predicted_labels,
            'correct': correct,
            'confidence': confidences,
            'uncertainty_score': uncertainties_np,
            'rank': ranks
        })
        
        # Add MC Dropout and DualXDA components if available (modern methods only)
        if surgical_components is not None:
            if 'msp_uncertainty' in surgical_components:
                df['msp_uncertainty'] = surgical_components['msp_uncertainty'].cpu().numpy()

            if 'attributed_softmax_confidence' in surgical_components:
                df['attributed_softmax_confidence'] = surgical_components['attributed_softmax_confidence'].cpu().numpy()
            if 'attributed_softmax_uncertainty' in surgical_components:
                df['attributed_softmax_uncertainty'] = surgical_components['attributed_softmax_uncertainty'].cpu().numpy()
            if 'attributed_coherence_confidence' in surgical_components:
                df['attributed_coherence_confidence'] = surgical_components['attributed_coherence_confidence'].cpu().numpy()
            if 'attributed_coherence_uncertainty' in surgical_components:
                df['attributed_coherence_uncertainty'] = surgical_components['attributed_coherence_uncertainty'].cpu().numpy()
            if 'attributed_softmax_coherence_confidence' in surgical_components:
                df['attributed_softmax_coherence_confidence'] = surgical_components['attributed_softmax_coherence_confidence'].cpu().numpy()
            if 'attributed_softmax_coherence_uncertainty' in surgical_components:
                df['attributed_softmax_coherence_uncertainty'] = surgical_components['attributed_softmax_coherence_uncertainty'].cpu().numpy()

            # SIRC Score (fast single-pass baseline)
            if 'sirc_score' in surgical_components:
                df['sirc_score'] = surgical_components['sirc_score'].cpu().numpy()
            
            # MC Dropout components
            if 'mc_variance' in surgical_components:
                df['mc_variance'] = surgical_components['mc_variance'].cpu().numpy()
            if 'entropy' in surgical_components:
                df['entropy'] = surgical_components['entropy'].cpu().numpy()
            if 'mutual_info' in surgical_components:
                df['mutual_info'] = surgical_components['mutual_info'].cpu().numpy()
            
            # DualXDA uncertainty scores
            if 'signal_uncertainty' in surgical_components:
                df['signal_uncertainty'] = surgical_components['signal_uncertainty'].cpu().numpy()
            if 'triage_uncertainty' in surgical_components:
                df['triage_uncertainty'] = surgical_components['triage_uncertainty'].cpu().numpy()
            if 'spurious_score' in surgical_components:
                df['spurious_score'] = surgical_components['spurious_score'].cpu().numpy()
            
            # DualXDA diagnostic components
            if 'mass' in surgical_components:
                df['mass'] = surgical_components['mass'].cpu().numpy()
            if 'signal' in surgical_components:
                df['signal'] = surgical_components['signal'].cpu().numpy()
            if 'coherence' in surgical_components:
                df['coherence'] = surgical_components['coherence'].cpu().numpy()
            if 'dominance' in surgical_components:
                df['dominance'] = surgical_components['dominance'].cpu().numpy()
        
        # Add coverage threshold columns
        # For each coverage level (10%, 20%, ..., 100%), mark if sample was included
        coverage_levels = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        n_samples = len(labels_np)
        
        for coverage_pct in coverage_levels:
            # Number of samples to include at this coverage
            k = int(np.ceil(n_samples * coverage_pct / 100.0))
            k = min(k, n_samples)
            
            # Samples with rank <= k are included
            included = (ranks <= k).astype(int)
            df[f'included_at_{coverage_pct}pct'] = included
        
        # Sort by rank (most confident first)
        df = df.sort_values('rank')
        
        # Save to CSV with timestamp
        csv_path = self.results_dir / f"{method_name}_sample_details_{self.timestamp}.csv"
        df.to_csv(csv_path, index=False)
        print(f"Sample details saved to: {csv_path}")
        
        # Also save a summary CSV with coverage statistics
        summary_data = []
        for coverage_pct in coverage_levels:
            k = int(np.ceil(n_samples * coverage_pct / 100.0))
            k = min(k, n_samples)
            
            # Get samples included at this coverage
            included_mask = ranks <= k
            included_correct = correct[included_mask]
            included_uncertainties = uncertainties_np[included_mask]
            
            summary_data.append({
                'coverage_pct': coverage_pct,
                'n_samples_included': k,
                'n_correct': int(included_correct.sum()),
                'n_incorrect': int((1 - included_correct).sum()),
                'accuracy': float(included_correct.mean()),
                'error_rate': float(1 - included_correct.mean()),
                'mean_uncertainty': float(included_uncertainties.mean()),
                'max_uncertainty': float(included_uncertainties.max()),
                'min_uncertainty': float(included_uncertainties.min())
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_csv_path = self.results_dir / f"{method_name}_coverage_summary_{self.timestamp}.csv"
        summary_df.to_csv(summary_csv_path, index=False)
        print(f"Coverage summary saved to: {summary_csv_path}")
    
    def _save_results(self, results: Dict, filename: str):
        """Save results to JSON with timestamp."""
        output_path = self.results_dir / f"{filename}_{self.timestamp}.json"
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to: {output_path}")
    
    def compare_all(
        self,
        baseline_models: List[str] = ['vgg16', 'resnet50', 'resnet18'],
        modern_models: List[str] = ['dinov2'],
        checkpoint_path: str = None
    ):
        """
        Run complete benchmark comparing all methods.
        
        Args:
            baseline_models: List of baseline models to evaluate
            modern_models: List of modern models to evaluate
            checkpoint_path: Path to checkpoint for modern models
        """
        print(f"\n{'#'*60}")
        print("AURC BENCHMARK: Complete Comparison")
        print(f"{'#'*60}\n")
        
        all_results = []
        
        # Evaluate baselines
        print("\n" + "="*60)
        print("PHASE 1: Classic Baselines (MSP Uncertainty)")
        print("="*60)
        
        for model_name in baseline_models:
            try:
                results = self.evaluate_baseline(model_name)
                all_results.append(results)
            except Exception as e:
                print(f"Error evaluating {model_name}: {e}")
        
        # Evaluate modern approaches
        print("\n" + "="*60)
        print("PHASE 2: Modern Approaches (MC Dropout + Surgical Score)")
        print("="*60)
        
        for model_type in modern_models:
            # MC Dropout only
            try:
                results = self.evaluate_modern(
                    model_type, checkpoint_path, use_surgical_score=False
                )
                all_results.append(results)
            except Exception as e:
                print(f"Error evaluating {model_type} (MC Dropout): {e}")
            
            # Surgical Score
            try:
                results = self.evaluate_modern(
                    model_type, checkpoint_path, use_surgical_score=True
                )
                all_results.append(results)
            except Exception as e:
                print(f"Error evaluating {model_type} (Surgical): {e}")
        
        # Create comparison visualization
        self._visualize_comparison(all_results)
        
        # Print summary table
        self._print_summary_table(all_results)
        
        return all_results
    
    def _visualize_comparison(self, all_results: List[Dict]):
        """Create comparison plots."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Extract data
        methods = [r['method'] for r in all_results]
        aurcs = [r['aurc'] for r in all_results]
        e_aurcs = [r['e_aurc'] for r in all_results]
        eces = [r['ece'] for r in all_results]
        nlls = [r['nll'] for r in all_results]
        
        # Plot 1: AURC comparison
        ax = axes[0, 0]
        bars = ax.bar(range(len(methods)), aurcs, color='steelblue', alpha=0.7)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=45, ha='right')
        ax.set_ylabel('AURC (lower is better)')
        ax.set_title('Area Under Risk-Coverage Curve')
        ax.grid(axis='y', alpha=0.3)
        
        # Highlight best method
        best_idx = np.argmin(aurcs)
        bars[best_idx].set_color('green')
        bars[best_idx].set_alpha(0.9)
        
        # Plot 2: E-AURC comparison
        ax = axes[0, 1]
        bars = ax.bar(range(len(methods)), e_aurcs, color='coral', alpha=0.7)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=45, ha='right')
        ax.set_ylabel('E-AURC (lower is better)')
        ax.set_title('Excess AURC (vs Random Baseline)')
        ax.grid(axis='y', alpha=0.3)
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        
        # Highlight best method
        best_idx = np.argmin(e_aurcs)
        bars[best_idx].set_color('green')
        bars[best_idx].set_alpha(0.9)
        
        # Plot 3: ECE comparison
        ax = axes[1, 0]
        bars = ax.bar(range(len(methods)), eces, color='purple', alpha=0.7)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=45, ha='right')
        ax.set_ylabel('ECE (lower is better)')
        ax.set_title('Expected Calibration Error')
        ax.grid(axis='y', alpha=0.3)
        
        # Plot 4: Risk-Coverage curves
        ax = axes[1, 1]
        for result in all_results:
            coverages = np.array(result['coverages'])
            risks = np.array(result['risks'])
            ax.plot(coverages, risks, label=result['method'], linewidth=2, alpha=0.7)
        
        ax.set_xlabel('Coverage (fraction of samples kept)')
        ax.set_ylabel('Risk (error rate)')
        ax.set_title('Risk-Coverage Curves')
        ax.legend(loc='best', fontsize=8)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.results_dir / 'aurc_comparison.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"\nComparison plot saved to: {output_path}")
        plt.close()
    
    def _print_summary_table(self, all_results: List[Dict]):
        """Print summary table of all results."""
        print(f"\n{'='*80}")
        print("SUMMARY TABLE")
        print(f"{'='*80}")
        print(f"{'Method':<25} {'AURC':>10} {'E-AURC':>10} {'ECE':>10} {'NLL':>10} {'Acc':>10}")
        print(f"{'-'*80}")
        
        for result in all_results:
            print(f"{result['method']:<25} "
                  f"{result['aurc']:>10.4f} "
                  f"{result['e_aurc']:>10.4f} "
                  f"{result['ece']:>10.4f} "
                  f"{result['nll']:>10.4f} "
                  f"{result['accuracy']:>10.4f}")
        
        print(f"{'='*80}\n")
        
        # Find best methods
        best_aurc = min(all_results, key=lambda x: x['aurc'])
        best_e_aurc = min(all_results, key=lambda x: x['e_aurc'])
        best_ece = min(all_results, key=lambda x: x['ece'])
        
        print("🏆 Best Methods:")
        print(f"  AURC: {best_aurc['method']} ({best_aurc['aurc']:.4f})")
        print(f"  E-AURC: {best_e_aurc['method']} ({best_e_aurc['e_aurc']:.4f})")
        print(f"  ECE: {best_ece['method']} ({best_ece['ece']:.4f})")


def main():
    parser = argparse.ArgumentParser(description='AURC Benchmark: DINOv2 vs Classic Baselines')
    
    # Mode selection
    parser.add_argument('--baseline', type=str, choices=['vgg16', 'resnet50', 'resnet18'],
                        help='Evaluate specific baseline model')
    parser.add_argument('--modern', type=str, choices=['dinov2', 'resnet18_mcdropout'],
                        help='Evaluate modern model')
    parser.add_argument('--compare-all', action='store_true',
                        help='Compare all methods')
    
    # Configuration
    parser.add_argument('--dataset', type=str, default='cifar10',
                        choices=['cifar10', 'cifar10n'],
                        help='Dataset to use')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to checkpoint for modern models')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu', 'mps'],
                        help='Device to use')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--results-dir', type=str, default='results/aurc_benchmark',
                        help='Directory to save results')
    
    args = parser.parse_args()
    
    # Create benchmark
    benchmark = AURCBenchmark(
        dataset=args.dataset,
        device=args.device,
        batch_size=args.batch_size,
        results_dir=args.results_dir
    )
    
    # Run evaluation
    if args.compare_all:
        benchmark.compare_all(checkpoint_path=args.checkpoint)
    elif args.baseline:
        benchmark.evaluate_baseline(args.baseline)
    elif args.modern:
        # Evaluate both MC Dropout and Surgical Score
        benchmark.evaluate_modern(args.modern, args.checkpoint, use_surgical_score=False)
        benchmark.evaluate_modern(args.modern, args.checkpoint, use_surgical_score=True)
    else:
        print("Please specify --baseline, --modern, or --compare-all")
        parser.print_help()


if __name__ == "__main__":
    main()

# Made with Bob
