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

# ============================================================================
# MODULAR IMPORTS: Explicit, specific imports from each module
# ============================================================================

# Data loading
from src.data.cifar10n_loader import CIFAR10NDataset

# Uncertainty metrics
from src.metrics.mc_dropout_uq import calculate_mc_dropout_uncertainty

# Attribution methods
from src.triage.dualxda_axioms import DualXDATracer, infer_classifier_layer_name

# UQ Classification package - Constants
from uq_classification import (
    GROUP_ALEATORIC,
    GROUP_CLEAN,
    GROUP_EPISTEMIC,
    GROUP_NAMES,
)

# UQ Classification package - Models
from uq_classification.models import EmbeddingDataset

# UQ Classification package - Utils
from uq_classification.utils import auto_device, dino_transform, set_seed

# UQ Classification package - Config
from uq_classification.config import ExperimentConfig, parse_args

# UQ Classification package - Data loading
from uq_classification.data_loader import (
    EmbeddingOrganizer,
    SplitSpec,
    build_feature_cache_path,
    maybe_load_or_compute_feature_cache,
    sample_indices_for_fast_pilot,
    train_feature_model,
)

# UQ Classification package - Attribution signals
from uq_classification.attribution_signals import compute_attribution_structure_signals

# UQ Classification package - Evaluation
from uq_classification.evaluation import (
    binary_auroc,
    build_results_markdown,
    save_per_sample_csv,
    evaluate_three_way_classification,
)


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
    
    # Load ONLY train dataset (contains all samples we need)
    # This matches run_fast_uncertainty_classification.py approach
    cifar10n_root_str = str(config.paths.cifar10n_root).lstrip('./')
    cifar10n_root = PROJECT_ROOT / cifar10n_root_str
    dataset = CIFAR10NDataset(
        root=str(cifar10n_root),
        train=True,
        transform=dino_transform(),
        noise_type=config.data.noise_type,
    )
    
    print(f"✓ Dataset: {len(dataset)} samples")
    
    # Check if noise labels are available
    if dataset.noise_mask is None or float(dataset.noise_rate) == 0.0:
        print(f"⚠️  Warning: No noisy labels found for noise_type='{config.data.noise_type}'")
        print(f"   Aleatoric evaluation group will be empty")
    
    # =========================================================================
    # STEP 2: CREATE UNCERTAINTY GROUPS
    # =========================================================================
    print(f"\n{'='*70}")
    print("STEP 2: Creating Uncertainty Groups")
    print(f"{'='*70}")
    
    # FIXED: Use correct function signature
    split_spec = sample_indices_for_fast_pilot(
        dataset=dataset,  # Single dataset parameter
        under_supported_classes=config.data.under_supported_classes,
        under_train_per_class=config.data.under_train_per_class,
        regular_train_per_class=config.data.regular_train_per_class,
        eval_per_group=config.data.eval_per_group,
        seed=config.seed,
    )
    
    # Extract indices from SplitSpec
    train_indices = split_spec.train_indices
    eval_clean_indices = split_spec.clean_eval_indices
    eval_aleatoric_indices = split_spec.aleatoric_eval_indices
    eval_epistemic_indices = split_spec.epistemic_eval_indices
    
    # Combine all eval indices
    eval_indices = sorted(set(
        list(eval_clean_indices) + 
        list(eval_aleatoric_indices) + 
        list(eval_epistemic_indices)
    ))
    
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
    
    # FIXED: Use correct function signature with indices parameter
    cache_path_train = build_feature_cache_path(
        cache_dir=feature_cache_dir,
        indices=list(train_indices),  # Convert numpy array to list
        noise_type=config.data.noise_type,
        dinov2_model=config.model.dinov2_model,
    )
    cache_path_eval = build_feature_cache_path(
        cache_dir=feature_cache_dir,
        indices=eval_indices,  # Already a list
        noise_type=config.data.noise_type,
        dinov2_model=config.model.dinov2_model,
    )
    
    # FIXED: Use single dataset for both train and eval (like run_fast_uncertainty_classification.py)
    # Extract all features at once from the train dataset
    all_indices = sorted(set(list(train_indices) + eval_indices))
    cache_path_all = build_feature_cache_path(
        cache_dir=feature_cache_dir,
        indices=all_indices,
        noise_type=config.data.noise_type,
        dinov2_model=config.model.dinov2_model,
    )
    
    all_payload = maybe_load_or_compute_feature_cache(
        dataset=dataset,
        indices=all_indices,
        cache_file=cache_path_all,
        dinov2_model=config.model.dinov2_model,
        batch_size=config.training.feature_batch_size,
        device=device,
    )
    
    # Organize features by split (like run_fast_uncertainty_classification.py)
    original_indices = all_payload["original_indices"].numpy()
    index_to_pos = {int(idx): pos for pos, idx in enumerate(original_indices.tolist())}
    
    def gather(indices):
        positions = torch.as_tensor([index_to_pos[int(idx)] for idx in indices], dtype=torch.long)
        return {
            "features": all_payload["features"][positions],
            "noisy_labels": all_payload["noisy_labels"][positions],
            "clean_labels": all_payload["clean_labels"][positions],
            "is_noisy": all_payload["is_noisy"][positions],
            "original_indices": all_payload["original_indices"][positions],
        }
    
    train_payload = gather(train_indices)
    eval_payload = gather(eval_indices)
    
    # Extract tensors from payload
    train_features = train_payload["features"]
    train_noisy_labels = train_payload["noisy_labels"]
    train_clean_labels = train_payload["clean_labels"]
    train_is_noisy = train_payload["is_noisy"]
    train_original_indices = train_payload["original_indices"]
    
    eval_features = eval_payload["features"]
    eval_noisy_labels = eval_payload["noisy_labels"]
    eval_clean_labels = eval_payload["clean_labels"]
    eval_is_noisy = eval_payload["is_noisy"]
    eval_original_indices = eval_payload["original_indices"]
    
    print(f"✓ Train features: {train_features.shape}")
    print(f"✓ Eval features: {eval_features.shape}")
    
    # =========================================================================
    # STEP 4: TRAIN MLP CLASSIFIER
    # =========================================================================
    print(f"\n{'='*70}")
    print("STEP 4: Training MLP Classifier")
    print(f"{'='*70}")
    
    # =========================================================================
    # CREATE FEATUREDATASET: Why we need this special dataset class
    # =========================================================================
    # EmbeddingDataset is a PyTorch Dataset that wraps pre-extracted DINOv2 embeddings.
    #
    # WHY USE IT?
    # 1. DualXDA compatibility: DualXDA expects a dataset with .targets attribute
    # 2. Metadata tracking: Keeps clean_labels, is_noisy, original_indices together
    # 3. Memory efficiency: Features already extracted, no image loading needed
    #
    # WHY TRAIN ON NOISY LABELS?
    # - We want the model to learn from the SAME data distribution as real-world
    # - CIFAR-10N provides human annotation errors (noisy_labels)
    # - Training on noisy labels creates realistic uncertainty scenarios
    # - Later, we evaluate on clean_labels to measure true performance
    #
    # WHAT'S IN THE DATASET?
    # - features: DINOv2 embeddings [N, 768] (pre-extracted, frozen)
    # - labels (=noisy_labels): What we train on (may have errors)
    # - clean_labels: Ground truth (for evaluation only)
    # - is_noisy: Boolean mask showing which samples have label errors
    # - original_indices: Maps back to original CIFAR-10N dataset
    train_embedding_dataset = EmbeddingDataset(
        features=train_features,
        labels=train_noisy_labels,  # TRAIN ON NOISY LABELS (realistic scenario)
        clean_labels=train_clean_labels,
        is_noisy=train_is_noisy,
        original_indices=train_original_indices,
    )
    
    # FIXED: Correct parameter names
    model = train_feature_model(
        train_dataset=train_embedding_dataset,  # EmbeddingDataset, not raw tensors
        device=device,
        num_classes=10,
        hidden_dim=config.model.hidden_dim,
        dropout=config.model.dropout,
        epochs=config.training.epochs,
        batch_size=config.training.train_batch_size,
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    
    # Compute train accuracy
    model.eval()
    with torch.no_grad():
        train_logits = model(train_features.to(device))
        train_preds = train_logits.argmax(dim=1).cpu()
        train_acc = (train_preds == train_noisy_labels).float().mean().item()
    
    # Compute eval accuracy
    with torch.no_grad():
        eval_logits = model(eval_features.to(device))
        eval_preds = eval_logits.argmax(dim=1).cpu()
        eval_acc = (eval_preds == eval_clean_labels).float().mean().item()
    
    print(f"✓ Train accuracy: {train_acc:.4f}")
    print(f"✓ Eval accuracy: {eval_acc:.4f}")
    
    # =========================================================================
    # STEP 5: COMPUTE MC-DROPOUT UNCERTAINTY (Predictive Baseline)
    # =========================================================================
    print(f"\n{'='*70}")
    print("STEP 5: Computing MC-Dropout Uncertainty")
    print(f"{'='*70}")
    
    # MC-DROPOUT: Bayesian approximation for uncertainty estimation
    #
    # HOW IT WORKS:
    # 1. Run model 20 times with dropout ENABLED during inference
    # 2. Each pass gives slightly different predictions (stochastic)
    # 3. Variance across passes = model uncertainty
    #
    # WHY USE IT?
    # - Baseline uncertainty measure (doesn't distinguish types)
    # - Standard approach in deep learning
    # - Compare against our attribution-based signals
    #
    # WHAT WE GET:
    # - mean_prediction: Average class probabilities [N, 10]
    # - entropy: Predictive uncertainty (high = uncertain)
    # - mutual_info: Model uncertainty (epistemic component)
    mc_predictions = model.mc_forward(eval_features.to(device), n_passes=config.evaluation.mc_passes).cpu()
    uq = calculate_mc_dropout_uncertainty(mc_predictions)
    
    mean_pred = uq["mean_prediction"]
    mean_entropy = uq["entropy"]
    mean_mutual_info = uq["mutual_info"]
    msp_uncertainty = 1.0 - mean_pred.max(dim=1).values
    
    print(f"✓ Mean entropy: {mean_entropy.mean():.4f}")
    print(f"✓ Mean mutual info: {mean_mutual_info.mean():.4f}")
    
    # =========================================================================
    # STEP 6: COMPUTE DUALXDA ATTRIBUTION SIGNALS (Interpretable Uncertainty)
    # =========================================================================
    print(f"\n{'='*70}")
    print("STEP 6: Computing DualXDA Attribution Signals")
    print(f"{'='*70}")
    
    # DUALXDA: Attribution-based explainability for uncertainty
    #
    # WHAT IS DUALXDA?
    # - Traces predictions back to training samples (supporters)
    # - Uses SVM dual variables (α_i) to compute attribution weights
    # - Shows WHICH training samples influenced each prediction
    #
    # WHY USE IT?
    # - Interpretable: "This prediction is uncertain because..."
    # - Distinguishes uncertainty types:
    #   * Aleatoric: Conflicting labels in supporters (noisy data)
    #   * Epistemic: Few/weak supporters (lack of knowledge)
    # - Mathematically grounded (Representer Theorem)
    #
    # HOW IT WORKS:
    # 1. For each eval sample, find top-K training supporters
    # 2. Compute attribution weights: α_i * y_i * ⟨x_i, x⟩
    # 3. Analyze supporter properties:
    #    - mass: Sum of attribution magnitudes (≈ confidence)
    #    - coherence: Agreement among supporters
    #    - dominance: Concentration of support
    #    - label_disagreement: Entropy of supporter labels (aleatoric!)
    #    - attribution_concentration: Few vs many supporters (epistemic!)
    #
    # SETUP: Create tracer with cache for efficiency
    run_cache_dir = results_dir / "cache"
    run_cache_dir.mkdir(parents=True, exist_ok=True)
    
    tracer = DualXDATracer(
        model=model,
        train_dataset=train_embedding_dataset,  # Needs EmbeddingDataset with .targets
        layer_name=infer_classifier_layer_name(model),  # Auto-detect classifier layer
        device=str(device),
        cache_dir=str(run_cache_dir / "dualxda"),  # Cache attributions
    )
    
    # COMPUTE SIGNALS: Get attribution-based uncertainty indicators
    attribution_signals = compute_attribution_structure_signals(
        tracer=tracer,
        model=model,
        eval_features=eval_features,
        mean_predictions=mean_pred,
        train_dataset=train_embedding_dataset,
        device=device,
        batch_size=config.training.train_batch_size,
        top_k=config.evaluation.top_k,  # Analyze top-10 supporters
        num_classes=10,
    )
    
    print(f"✓ Computed {len(attribution_signals)} signals")
    
    # =========================================================================
    # BUILD SIGNAL TABLE: Combine predictive + attribution signals
    # =========================================================================
    # We compare two types of uncertainty signals:
    #
    # 1. PREDICTIVE SIGNALS (baseline - no interpretation):
    #    - msp_uncertainty: 1 - max(softmax) (standard confidence)
    #    - predictive_entropy: Entropy of predictions
    #    - mutual_info: MC-Dropout epistemic uncertainty
    #
    # 2. ATTRIBUTION SIGNALS (interpretable - explains WHY uncertain):
    #    - inverse_mass: Low confidence (few/weak supporters)
    #    - inverse_coherence: Disagreement among supporters
    #    - dominance: Single supporter dominates (epistemic)
    #    - label_disagreement: Supporters have different labels (aleatoric!)
    #    - attribution_concentration: Support concentrated in few samples (epistemic!)
    #
    # GOAL: Show attribution signals can distinguish aleatoric vs epistemic
    signal_table = {
        # Predictive (baseline - cannot distinguish types)
        "msp_uncertainty": msp_uncertainty,
        "predictive_entropy": mean_entropy,
        "mutual_info": mean_mutual_info,
        
        # Attribution (interpretable - distinguishes types)
        "inverse_mass": 1.0 / (attribution_signals["mass"] + 1e-8),
        "inverse_coherence": 1.0 - attribution_signals["coherence"],
        "dominance": attribution_signals["dominance"],
        "label_disagreement": attribution_signals["label_disagreement"],  # HIGH = aleatoric
        "attribution_concentration": attribution_signals["attribution_concentration"],  # HIGH = epistemic
    }
    
    # =========================================================================
    # STEP 7: EVALUATE SIGNALS
    # =========================================================================
    print(f"\n{'='*70}")
    print("STEP 7: Evaluating Signal Performance")
    print(f"{'='*70}")
    
    # =========================================================================
    # CREATE GROUP LABELS: Map eval samples to uncertainty groups
    # =========================================================================
    # REMINDER: How we created these groups (Step 2):
    #
    # GROUP_CLEAN (0):
    #   - Samples from well-supported classes (8 classes, 500 samples each)
    #   - Clean labels (noisy_label == clean_label)
    #   - Expected: Low uncertainty, high confidence
    #
    # GROUP_ALEATORIC (1):
    #   - Samples from well-supported classes
    #   - Noisy labels (noisy_label != clean_label) ← HUMAN ANNOTATION ERRORS
    #   - Expected: High label_disagreement (conflicting supporters)
    #
    # GROUP_EPISTEMIC (2):
    #   - Samples from under-supported classes (2 classes, only 10 samples each)
    #   - Clean labels but insufficient training data
    #   - Expected: High dominance, high attribution_concentration (few supporters)
    eval_group_labels = torch.zeros(len(eval_indices), dtype=torch.long)
    for i, idx in enumerate(eval_original_indices):
        if idx.item() in eval_clean_indices:
            eval_group_labels[i] = GROUP_CLEAN
        elif idx.item() in eval_aleatoric_indices:
            eval_group_labels[i] = GROUP_ALEATORIC
        else:
            eval_group_labels[i] = GROUP_EPISTEMIC
    
    # =========================================================================
    # EVALUATE SIGNALS: Can they distinguish uncertainty types?
    # =========================================================================
    # AUROC (Area Under ROC Curve):
    # - Measures: "Can this signal detect aleatoric/epistemic samples?"
    # - Range: 0.5 (random) to 1.0 (perfect detection)
    # - Interpretation:
    #   * 0.5 = Signal is useless (random guessing)
    #   * 0.7 = Good detection (70% chance of correct ranking)
    #   * 0.9 = Excellent detection (90% chance of correct ranking)
    #
    # WHAT WE EXPECT:
    # - label_disagreement: HIGH AUROC for aleatoric (conflicting labels)
    # - attribution_concentration: HIGH AUROC for epistemic (few supporters)
    # - Predictive signals: LOW AUROC (cannot distinguish types)
    aleatoric_positive = eval_group_labels == GROUP_ALEATORIC
    epistemic_positive = eval_group_labels == GROUP_EPISTEMIC
    
    print(f"\n{'Signal':<30} {'Aleatoric':>10} {'Epistemic':>10}")
    print(f"{'-'*52}")
    
    for name, values in signal_table.items():
        auroc_aleatoric = binary_auroc(values, aleatoric_positive)
        auroc_epistemic = binary_auroc(values, epistemic_positive)
        print(f"{name:<30} {auroc_aleatoric:>10.3f} {auroc_epistemic:>10.3f}")
    
    # FIXED: Correct function signature for save_per_sample_csv
    save_per_sample_csv(
        output_path=results_dir / "per_sample_results.csv",
        eval_group_labels=eval_group_labels,
        eval_clean_labels=eval_clean_labels,
        eval_is_noisy=eval_is_noisy,
        signal_table=signal_table,
        group_names=GROUP_NAMES,
    )
    
    print(f"\n✓ Results saved to: {results_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()

# Made with Bob - Enterprise-grade version with correct type signatures
