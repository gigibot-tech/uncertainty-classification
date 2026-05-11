"""
Clean, readable uncertainty classification experiment.

7-Step Pipeline:
1. Load CIFAR-10N data
2. Create uncertainty groups (clean/aleatoric/epistemic)
3. Extract DINOv2 features (cached)
4. Train MLP classifier
5. Compute MC-Dropout uncertainty
6. Compute DualXDA attribution signals
7. Evaluate signal performance
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import torch

# Add project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Core imports
from src.data.cifar10n_loader import CIFAR10NDataset
from src.metrics.mc_dropout_uq import calculate_mc_dropout_uncertainty
from src.triage.dualxda_axioms import DualXDATracer, infer_classifier_layer_name

# Package imports
from uq_classification import (
    GROUP_ALEATORIC, GROUP_CLEAN, GROUP_EPISTEMIC,
    FeatureDataset, auto_device, binary_auroc,
    build_feature_cache_path, build_results_markdown,
    compute_attribution_structure_signals, dino_transform,
    maybe_load_or_compute_feature_cache, sample_indices_for_fast_pilot,
    save_per_sample_csv, set_seed, split_group_balanced_targets,
    train_feature_model, train_signal_classifier,
)
from uq_classification.config import ExperimentConfig, parse_args


def main():
    """Run uncertainty classification experiment."""
    
    # =========================================================================
    # SETUP: Load config, set seed, create directories
    # =========================================================================
    args = parse_args()
    config = ExperimentConfig.from_yaml(Path(args.config))
    
    # CLI overrides
    if args.seed is not None:
        config.seed = args.seed
    if args.device is not None:
        config.device = args.device
    
    set_seed(config.seed)
    device = auto_device(config.device)
    
    # Setup directories
    if args.output_dir:
        results_dir = Path(args.output_dir)
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_dir = PROJECT_ROOT / config.paths.results_base_dir / f"uq_classification_{timestamp}"
    
    feature_cache_dir = PROJECT_ROOT / config.paths.feature_cache_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"Uncertainty Classification Experiment")
    print(f"{'='*70}")
    print(f"Seed: {config.seed}")
    print(f"Device: {device}")
    print(f"Results: {results_dir}")
    print(f"{'='*70}\n")
    
    # =========================================================================
    # STEP 1: LOAD DATA
    # =========================================================================
    print(f"\n{'='*70}")
    print("STEP 1: Loading CIFAR-10N Dataset")
    print(f"{'='*70}")
    
    train_dataset = CIFAR10NDataset(
        root=str(PROJECT_ROOT / "data"),
        train=True,
        transform=dino_transform(),
        noise_type=config.data.noise_type,
    )
    test_dataset = CIFAR10NDataset(
        root=str(PROJECT_ROOT / "data"),
        train=False,
        transform=dino_transform(),
        noise_type=config.data.noise_type,
    )
    
    print(f"✓ Train: {len(train_dataset)} samples")
    print(f"✓ Test: {len(test_dataset)} samples")
    
    # =========================================================================
    # STEP 2: CREATE UNCERTAINTY GROUPS
    # =========================================================================
    print(f"\n{'='*70}")
    print("STEP 2: Creating Uncertainty Groups")
    print(f"{'='*70}")
    
    (
        train_clean_indices, train_epistemic_indices,
        eval_clean_indices, eval_aleatoric_indices, eval_epistemic_indices
    ) = sample_indices_for_fast_pilot(
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        under_supported_classes=config.data.under_supported_classes,
        under_train_per_class=config.data.under_train_per_class,
        regular_train_per_class=config.data.regular_train_per_class,
        eval_per_group=config.data.eval_per_group,
    )
    
    train_indices = sorted(set(train_clean_indices + train_epistemic_indices))
    eval_indices = sorted(set(eval_clean_indices + eval_aleatoric_indices + eval_epistemic_indices))
    
    print(f"✓ Train: {len(train_indices)} samples")
    print(f"✓ Eval clean: {len(eval_clean_indices)}")
    print(f"✓ Eval aleatoric: {len(eval_aleatoric_indices)}")
    print(f"✓ Eval epistemic: {len(eval_epistemic_indices)}")
    
    # =========================================================================
    # STEP 3: EXTRACT FEATURES (cached)
    # =========================================================================
    print(f"\n{'='*70}")
    print("STEP 3: Extracting DINOv2 Features")
    print(f"{'='*70}")
    
    cache_path_train = build_feature_cache_path(
        feature_cache_dir, config.model.dinov2_model, config.data.noise_type, "train"
    )
    cache_path_test = build_feature_cache_path(
        feature_cache_dir, config.model.dinov2_model, config.data.noise_type, "test"
    )
    
    train_features, train_labels = maybe_load_or_compute_feature_cache(
        cache_path_train, train_dataset, config.model.dinov2_model,
        config.training.feature_batch_size, device
    )
    test_features, test_labels = maybe_load_or_compute_feature_cache(
        cache_path_test, test_dataset, config.model.dinov2_model,
        config.training.feature_batch_size, device
    )
    
    # Select subsets
    train_features = train_features[train_indices]
    train_labels = train_labels[train_indices]
    eval_features = test_features[eval_indices]
    eval_labels = test_labels[eval_indices]
    
    print(f"✓ Train features: {train_features.shape}")
    print(f"✓ Eval features: {eval_features.shape}")
    
    # =========================================================================
    # STEP 4: TRAIN MLP CLASSIFIER
    # =========================================================================
    print(f"\n{'='*70}")
    print("STEP 4: Training MLP Classifier")
    print(f"{'='*70}")
    
    model, train_acc, eval_acc = train_feature_model(
        train_features=train_features,
        train_labels=train_labels,
        eval_features=eval_features,
        eval_labels=eval_labels,
        hidden_dim=config.model.hidden_dim,
        dropout=config.model.dropout,
        epochs=config.training.epochs,
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        batch_size=config.training.train_batch_size,
        device=device,
    )
    
    print(f"✓ Train accuracy: {train_acc:.4f}")
    print(f"✓ Eval accuracy: {eval_acc:.4f}")
    
    # =========================================================================
    # STEP 5: COMPUTE MC-DROPOUT UNCERTAINTY
    # =========================================================================
    print(f"\n{'='*70}")
    print("STEP 5: Computing MC-Dropout Uncertainty")
    print(f"{'='*70}")
    
    uq = calculate_mc_dropout_uncertainty(
        model, eval_features, device, mc_passes=config.evaluation.mc_passes
    )
    
    mean_pred = uq["mean_pred"]
    mean_entropy = uq["entropy"]
    mean_mutual_info = uq["mutual_info"]
    msp_uncertainty = 1.0 - mean_pred.max(dim=1).values
    
    print(f"✓ Mean entropy: {mean_entropy.mean():.4f}")
    print(f"✓ Mean mutual info: {mean_mutual_info.mean():.4f}")
    
    # =========================================================================
    # STEP 6: COMPUTE DUALXDA ATTRIBUTION SIGNALS
    # =========================================================================
    print(f"\n{'='*70}")
    print("STEP 6: Computing DualXDA Attribution Signals")
    print(f"{'='*70}")
    
    tracer = DualXDATracer(
        model=model,
        train_dataset=FeatureDataset(train_features, train_labels),
        classifier_layer_name=infer_classifier_layer_name(model),
        device=device,
    )
    
    attribution_signals = compute_attribution_structure_signals(
        tracer=tracer,
        eval_features=eval_features,
        eval_labels=eval_labels,
        train_labels=train_labels,
        num_classes=10,
    )
    
    print(f"✓ Computed {len(attribution_signals)} signals")
    
    # Build signal table
    signal_table = {
        # Predictive (baseline)
        "msp_uncertainty": msp_uncertainty,
        "predictive_entropy": mean_entropy,
        "mutual_info": mean_mutual_info,
        
        # Attribution (interpretable)
        "inverse_mass": 1.0 / (attribution_signals["mass"] + 1e-8),
        "inverse_coherence": 1.0 - attribution_signals["coherence"],
        "dominance": attribution_signals["dominance"],
        "label_disagreement": attribution_signals["label_disagreement"],
        "attribution_concentration": attribution_signals["attribution_concentration"],
    }
    
    # =========================================================================
    # STEP 7: EVALUATE SIGNALS
    # =========================================================================
    print(f"\n{'='*70}")
    print("STEP 7: Evaluating Signal Performance")
    print(f"{'='*70}")
    
    # Create group labels
    eval_group_labels = torch.zeros(len(eval_indices), dtype=torch.long)
    for i, idx in enumerate(eval_indices):
        if idx in eval_clean_indices:
            eval_group_labels[i] = GROUP_CLEAN
        elif idx in eval_aleatoric_indices:
            eval_group_labels[i] = GROUP_ALEATORIC
        else:
            eval_group_labels[i] = GROUP_EPISTEMIC
    
    # Compute AUROC
    aleatoric_positive = eval_group_labels == GROUP_ALEATORIC
    epistemic_positive = eval_group_labels == GROUP_EPISTEMIC
    
    print(f"\n{'Signal':<30} {'Aleatoric':>10} {'Epistemic':>10}")
    print(f"{'-'*52}")
    
    for name, values in signal_table.items():
        auroc_aleatoric = binary_auroc(values, aleatoric_positive)
        auroc_epistemic = binary_auroc(values, epistemic_positive)
        print(f"{name:<30} {auroc_aleatoric:>10.3f} {auroc_epistemic:>10.3f}")
    
    # Save results
    save_per_sample_csv(
        results_dir / "per_sample_results.csv",
        eval_indices, eval_labels, eval_group_labels,
        signal_table, mean_pred
    )
    
    print(f"\n✓ Results saved to: {results_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()

# Made with Bob
