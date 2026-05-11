"""
Data loading and feature extraction for uncertainty classification experiments.

Provides functions for:
- Sampling train/eval splits with controlled class support
- Extracting DINOv2 features from images
- Caching features to disk for faster re-runs
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data.cifar10n_loader import CIFAR10NDataset


@dataclass
class SplitSpec:
    """
    Specification of train/eval data splits for uncertainty classification.
    
    Attributes:
        train_indices: Indices for training set
        clean_eval_indices: Indices for clean evaluation samples
        aleatoric_eval_indices: Indices for aleatoric-like samples (noisy labels)
        epistemic_eval_indices: Indices for epistemic-like samples (under-supported classes)
        under_supported_classes: List of intentionally under-supported class IDs
    """
    train_indices: np.ndarray
    clean_eval_indices: np.ndarray
    aleatoric_eval_indices: np.ndarray
    epistemic_eval_indices: np.ndarray
    under_supported_classes: List[int]


def sample_indices_for_fast_pilot(
    dataset: CIFAR10NDataset,
    *,
    under_supported_classes: Sequence[int],
    under_train_per_class: int,
    regular_train_per_class: int,
    eval_per_group: int,
    seed: int,
) -> SplitSpec:
    """
    Sample train/eval indices with controlled class support for uncertainty experiments.
    
    Creates three evaluation groups:
    - Clean: Clean samples from well-supported classes
    - Aleatoric-like: Noisy samples (noisy_label != clean_label) from well-supported classes
    - Epistemic-like: Clean samples from intentionally under-supported classes
    
    Args:
        dataset: CIFAR-10N dataset with noise labels
        under_supported_classes: Classes to intentionally under-support
        under_train_per_class: Number of training samples per under-supported class
        regular_train_per_class: Number of training samples per regular class
        eval_per_group: Number of evaluation samples per group
        seed: Random seed for reproducibility
        
    Returns:
        SplitSpec with train and evaluation indices
    """
    rng = np.random.default_rng(seed)
    clean_labels = np.asarray(dataset.cifar10.targets)
    noise_mask = (
        np.asarray(dataset.noise_mask) 
        if dataset.noise_mask is not None 
        else np.zeros(len(dataset), dtype=bool)
    )
    under_supported_classes = [int(c) for c in under_supported_classes]

    train_indices: List[int] = []

    # Sample training data with controlled class support
    for cls in range(10):
        cls_all = np.where(clean_labels == cls)[0]
        rng.shuffle(cls_all)
        if cls in under_supported_classes:
            # Under-supported: use only clean samples, limited quantity
            cls_clean = cls_all[~noise_mask[cls_all]]
            selected = cls_clean[:under_train_per_class]
        else:
            # Regular: use all samples (clean + noisy), normal quantity
            selected = cls_all[:regular_train_per_class]
        train_indices.extend(selected.tolist())

    train_indices = np.array(sorted(set(train_indices)), dtype=np.int64)
    train_mask = np.zeros(len(dataset), dtype=bool)
    train_mask[train_indices] = True

    # Create evaluation pools
    under_mask = np.isin(clean_labels, np.asarray(under_supported_classes))
    non_under_mask = ~under_mask
    clean_mask = ~noise_mask

    clean_eval_pool = np.where(non_under_mask & clean_mask & ~train_mask)[0]
    aleatoric_eval_pool = np.where(non_under_mask & noise_mask & ~train_mask)[0]
    epistemic_eval_pool = np.where(under_mask & clean_mask & ~train_mask)[0]

    # Sample evaluation sets
    rng.shuffle(clean_eval_pool)
    rng.shuffle(aleatoric_eval_pool)
    rng.shuffle(epistemic_eval_pool)

    clean_eval_indices = clean_eval_pool[:eval_per_group]
    aleatoric_eval_indices = aleatoric_eval_pool[:eval_per_group]
    epistemic_eval_indices = epistemic_eval_pool[:eval_per_group]

    return SplitSpec(
        train_indices=train_indices,
        clean_eval_indices=clean_eval_indices,
        aleatoric_eval_indices=aleatoric_eval_indices,
        epistemic_eval_indices=epistemic_eval_indices,
        under_supported_classes=under_supported_classes,
    )


@torch.no_grad()
def extract_features_for_indices(
    dataset: CIFAR10NDataset,
    indices: Sequence[int],
    *,
    dinov2_model: str,
    batch_size: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """
    Extract DINOv2 features for specified dataset indices.
    
    Args:
        dataset: CIFAR-10N dataset
        indices: Indices to extract features for
        dinov2_model: DINOv2 model size ('small', 'base', 'large', 'giant')
        batch_size: Batch size for feature extraction
        device: Device to run on
        
    Returns:
        Dictionary containing:
            - features: Extracted features [N, feature_dim]
            - noisy_labels: Training labels [N]
            - clean_labels: Ground truth labels [N]
            - is_noisy: Boolean mask [N]
            - original_indices: Original dataset indices [N]
    """
    try:
        from src.models.dinov2_backbone import create_dinov2_model
    except Exception as exc:
        raise RuntimeError(
            "DINOv2 feature extraction requires the DINOv2 dependencies. "
            "Please run this in the project venv where `transformers` is available."
        ) from exc

    subset = Subset(dataset, list(indices))
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)

    model = create_dinov2_model(
        model_name=dinov2_model,
        num_classes=10,
        dropout_rate=0.0,
        mc_dropout=False,
        freeze_backbone=True,
    ).to(device)
    model.eval()

    all_features: List[torch.Tensor] = []
    all_noisy_labels: List[torch.Tensor] = []
    all_clean_labels: List[torch.Tensor] = []
    all_is_noisy: List[torch.Tensor] = []

    for batch in loader:
        images, noisy_labels, clean_labels, is_noisy = batch
        features = model.extract_features(images.to(device))
        all_features.append(features.cpu())
        all_noisy_labels.append(noisy_labels.cpu())
        all_clean_labels.append(clean_labels.cpu())
        all_is_noisy.append(is_noisy.cpu())

    return {
        "features": torch.cat(all_features, dim=0),
        "noisy_labels": torch.cat(all_noisy_labels, dim=0),
        "clean_labels": torch.cat(all_clean_labels, dim=0),
        "is_noisy": torch.cat(all_is_noisy, dim=0).bool(),
        "original_indices": torch.as_tensor(indices, dtype=torch.long),
    }


def maybe_load_or_compute_feature_cache(
    dataset: CIFAR10NDataset,
    indices: Sequence[int],
    *,
    cache_file: Path,
    dinov2_model: str,
    batch_size: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """
    Load features from cache or compute and cache them.
    
    Args:
        dataset: CIFAR-10N dataset
        indices: Indices to extract features for
        cache_file: Path to cache file
        dinov2_model: DINOv2 model size
        batch_size: Batch size for feature extraction
        device: Device to run on
        
    Returns:
        Dictionary with features and labels
    """
    if cache_file.exists():
        print(f"Loading cached features from {cache_file}")
        return torch.load(cache_file, map_location="cpu")

    print(f"Computing features (will cache to {cache_file})")
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    payload = extract_features_for_indices(
        dataset,
        indices,
        dinov2_model=dinov2_model,
        batch_size=batch_size,
        device=device,
    )
    torch.save(payload, cache_file)
    return payload


def build_feature_cache_path(
    cache_dir: Path,
    indices: Sequence[int],
    *,
    noise_type: str,
    dinov2_model: str,
) -> Path:
    """
    Build a stable feature-cache path from the selected data indices.

    The hash keeps the filename short while making the cache reusable across
    result directories whenever the same split and backbone are used again.
    """
    index_bytes = np.asarray(indices, dtype=np.int64).tobytes()
    index_hash = hashlib.sha1(index_bytes).hexdigest()[:12]
    return cache_dir / f"features_{noise_type}_{dinov2_model}_n{len(indices)}_{index_hash}.pt"


def train_feature_model(
    train_dataset,
    *,
    device: torch.device,
    num_classes: int,
    hidden_dim: int,
    dropout: float,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
):
    """
    Train a feature-space classifier with dropout.
    
    Args:
        train_dataset: FeatureDataset with pre-extracted features
        device: Device to train on
        num_classes: Number of output classes
        hidden_dim: Hidden layer dimension
        dropout: Dropout probability
        epochs: Number of training epochs
        batch_size: Training batch size
        learning_rate: Learning rate
        weight_decay: Weight decay for regularization
        
    Returns:
        Trained FeatureDropoutMLP model
    """
    from .models import FeatureDropoutMLP
    import torch.nn as nn
    from torch.utils.data import DataLoader
    
    model = FeatureDropoutMLP(
        input_dim=int(train_dataset.features.shape[1]),
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(device)

    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        if (epoch + 1) % max(1, epochs // 3) == 0 or epoch == epochs - 1:
            print(f"  Epoch {epoch + 1}/{epochs}, loss={total_loss / max(1, len(loader)):.4f}")

    return model

# Made with Bob
