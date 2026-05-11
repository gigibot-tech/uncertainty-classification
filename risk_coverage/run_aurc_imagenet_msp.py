"""
Risk–Coverage (AURC) Baselines (No Training): MSP on ImageNet

This is the "true no-training" classic baseline:
  - Model: ImageNet-pretrained ResNet-50 / VGG-16
  - Dataset: ImageNet (val split) so labels match the pretrained head
  - Uncertainty: MSP (1 - max softmax probability)
  - Metrics: AURC (+ optional E-AURC)

Because ImageNet cannot be downloaded automatically (license), you must provide an ImageNet root.
If you don't have ImageNet locally, you can run the *downloadable* Imagenette subset instead
(`--dataset imagenette_val`), still without training.

Artifacts:
  - results/risk_coverage_baselines_imagenet/msp_imagenet.json
  - results/risk_coverage_baselines_imagenet/risk_coverage_<model>_ImageNetVal.csv
  - results/risk_coverage_baselines_imagenet/risk_coverage_<model>_ImageNetVal.(pdf|png)
"""

from __future__ import annotations

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime, timezone

import torch
import torch.nn as nn
from tqdm import tqdm

# Add dtag root to path
dtag_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, dtag_root)

from src.experiments.risk_coverage_report import build_risk_coverage_report
from src.utils.checkpoints import resolve_imagenet_root
from src.metrics.standard_uq_metrics import StandardUQMetrics


def _msp_uncertainty(probs: torch.Tensor) -> torch.Tensor:
    return 1.0 - probs.max(dim=1).values

def _entropy_uncertainty(probs: torch.Tensor) -> torch.Tensor:
    eps = 1e-12
    return -torch.sum(probs * torch.log(probs + eps), dim=1)


def _margin_uncertainty(probs: torch.Tensor) -> torch.Tensor:
    # margin = p1 - p2 (higher is more confident). Convert to uncertainty where lower is more certain.
    top2 = torch.topk(probs, k=2, dim=1).values
    margin = top2[:, 0] - top2[:, 1]
    return 1.0 - margin


def _gini_uncertainty(probs: torch.Tensor) -> torch.Tensor:
    # Gini impurity: 1 - sum p^2. 0 means one-hot confidence.
    return 1.0 - torch.sum(probs * probs, dim=1)


def _load_imagenet_val(imagenet_root: str, transform):
    from torchvision.datasets import ImageNet

    root = Path(imagenet_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"--imagenet_root does not exist: {root}")

    # torchvision expects ImageNet prepared locally. We keep errors explicit.
    return ImageNet(root=str(root), split="val", transform=transform)

def _load_imagenette_val(transform):
    from torchvision.datasets import Imagenette

    # Downloadable ImageNet-subset with WordNet IDs (wnids).
    # Root under ./data to align with CIFAR layout.
    return Imagenette(root="./data/imagenette", split="val", size="320px", download=True, transform=transform)


def _build_model_and_transform(name: str, device: str, pretrained: bool) -> tuple[nn.Module, object, object]:
    name = name.lower()
    if name == "resnet50":
        from torchvision.models import resnet50

        weights = None
        if pretrained:
            from torchvision.models import ResNet50_Weights

            weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights) if weights is not None else resnet50(weights=None)
        transform = weights.transforms() if weights is not None else None
        return model.to(device), transform, weights

    if name == "vgg16":
        from torchvision.models import vgg16

        weights = None
        if pretrained:
            from torchvision.models import VGG16_Weights

            weights = VGG16_Weights.IMAGENET1K_V1
        model = vgg16(weights=weights) if weights is not None else vgg16(weights=None)
        transform = weights.transforms() if weights is not None else None
        return model.to(device), transform, weights

    raise ValueError(f"Unknown model '{name}'. Supported: resnet50, vgg16")

def _imagenette_to_imagenet_indices(categories: list[str]) -> tuple[list[int], list[str]]:
    """
    Map Imagenette classes (wnid->synonyms) onto ImageNet-1K classifier indices by name matching.

    We prefer exact matches; fall back to substring match. This is not "training", just a fixed mapping.
    """
    from torchvision.datasets import Imagenette

    cats = [c.lower().strip() for c in categories]

    indices: list[int] = []
    debug: list[str] = []
    for wnid, names in Imagenette._WNID_TO_CLASS.items():  # insertion order defines label mapping
        # names is a tuple of synonyms
        candidates = [n.lower().strip() for n in names if n]
        found = None

        # Exact match against categories
        for cand in candidates:
            if cand in cats:
                found = cats.index(cand)
                debug.append(f"{wnid}:{cand} -> {found}:{categories[found]}")
                break

        # Substring fallback (rare)
        if found is None:
            for i, c in enumerate(cats):
                for cand in candidates:
                    if cand and (cand in c or c in cand):
                        found = i
                        debug.append(f"{wnid}:{cand} ~ {i}:{categories[i]}")
                        break
                if found is not None:
                    break

        if found is None:
            raise RuntimeError(f"Failed to map Imagenette wnid={wnid} names={names} into ImageNet categories list.")
        indices.append(int(found))

    return indices, debug


@torch.no_grad()
def _predict_probs(model: nn.Module, loader, device: str, max_samples: int | None, restrict_indices: list[int] | None):
    model.eval()
    all_probs = []
    all_labels = []
    correct = 0
    total = 0

    seen = 0
    for x, y in tqdm(loader, desc="Eval", leave=False):
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=-1)

        if restrict_indices is not None:
            # Slice to K classes and renormalize.
            probs = probs[:, restrict_indices]
            probs = probs / (probs.sum(dim=1, keepdim=True) + 1e-12)

        pred = probs.argmax(dim=1)
        correct += int((pred == y).sum().detach().cpu())
        total += int(y.numel())
        all_probs.append(probs.detach().cpu())
        all_labels.append(y.detach().cpu())

        seen += int(y.numel())
        if max_samples is not None and seen >= int(max_samples):
            break

    probs = torch.cat(all_probs)
    labels = torch.cat(all_labels)
    if max_samples is not None and len(labels) > int(max_samples):
        probs = probs[: int(max_samples)]
        labels = labels[: int(max_samples)]
        total = int(max_samples)

    acc = 0.0 if total == 0 else 100.0 * correct / total
    return probs, labels, float(acc)


def main() -> None:
    p = argparse.ArgumentParser(description="No-training MSP AURC baselines on ImageNet val")
    p.add_argument(
        "--dataset",
        type=str,
        default="imagenet_val",
        choices=["imagenet_val", "imagenette_val"],
        help="Evaluation dataset. imagenet_val requires a local ImageNet root. imagenette_val is downloadable.",
    )
    p.add_argument(
        "--imagenet_root",
        type=str,
        default=None,
        help="Path to ImageNet root prepared for torchvision.datasets.ImageNet. If omitted, uses DTAG_IMAGENET_ROOT or checkpoints/registry.json:imagenet_root",
    )
    p.add_argument("--models", type=str, default="resnet50", help="Comma list: resnet50,vgg16")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--save_dir",
        type=str,
        default="results/risk_coverage_baselines_no_training",
        help="Output directory (script will still label artifacts by dataset).",
    )
    p.add_argument("--compute_eaurc", action="store_true", help="Also compute E-AURC (AURC - optimal AURC).")
    p.add_argument("--max_samples", type=int, default=10000, help="Cap evaluation samples for faster runs (default 10k).")
    p.add_argument("--no_pretrained", action="store_true", help="Disable pretrained weights (debug only).")
    args = p.parse_args()

    imagenet_root = None
    if args.dataset == "imagenet_val":
        imagenet_root = resolve_imagenet_root(args.imagenet_root)
        if imagenet_root is None:
            # UX: default to a downloadable subset so baselines are runnable out-of-the-box.
            # This is still "no training", but it's not full ImageNet val.
            print(
                "ImageNet root not set; falling back to --dataset imagenette_val (downloadable subset, no training).\n"
                "To force full ImageNet val, provide --imagenet_root /path/to/imagenet, or set DTAG_IMAGENET_ROOT, "
                "or add imagenet_root to ./checkpoints/registry.json, or create ./data/imagenet."
            )
            args.dataset = "imagenette_val"

    # Make the two modes visually distinct on disk (use *final* dataset after fallback).
    # Example:
    #   results/risk_coverage_baselines_no_training/imagenette_val/...
    #   results/risk_coverage_baselines_no_training/imagenet_val/...
    save_dir = Path(args.save_dir) / args.dataset
    save_dir.mkdir(parents=True, exist_ok=True)

    want = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    runs = []

    for m in want:
        model, transform, weights = _build_model_and_transform(m, device=args.device, pretrained=not args.no_pretrained)
        if transform is None:
            raise RuntimeError("This script expects torchvision weights with .transforms(); please use a modern torchvision build.")

        restrict = None
        mapping_debug = None
        if args.dataset == "imagenet_val":
            ds = _load_imagenet_val(str(imagenet_root), transform=transform)
        else:
            # Imagenette val is labeled 0..9. We restrict the 1000-way model output to those 10 classes.
            ds = _load_imagenette_val(transform=transform)
            if weights is None or not hasattr(weights, "meta") or "categories" not in weights.meta:
                raise RuntimeError("Imagenette mapping requires pretrained torchvision weights with meta['categories'].")
            restrict, mapping_debug = _imagenette_to_imagenet_indices(list(weights.meta["categories"]))

        loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

        probs, labels, acc = _predict_probs(model, loader, device=args.device, max_samples=args.max_samples, restrict_indices=restrict)
        # Multi-score (all computed from the same probabilities; no extra forward passes).
        scores = {
            "msp": _msp_uncertainty(probs),
            "entropy": _entropy_uncertainty(probs),
            "margin": _margin_uncertainty(probs),
            "gini": _gini_uncertainty(probs),
        }

        standard = StandardUQMetrics(n_bins=15)
        ece = float(standard.calculate_ece(probs, labels))
        nll = float(standard.calculate_nll(probs, labels))

        shared = build_risk_coverage_report(
            predictions=probs,
            labels=labels,
            scores=scores,
            dataset_name=f"{m}_{'ImageNetVal' if args.dataset == 'imagenet_val' else 'ImagenetteVal'}",
            save_dir=save_dir,
            plot_title=f"Risk–Coverage (No Training): {m} on {'ImageNet val' if args.dataset == 'imagenet_val' else 'Imagenette val'}",
            plot_order=["msp", "entropy", "margin", "gini"],
            compute_eaurc=bool(args.compute_eaurc),
        )

        runs.append(
            {
                "model": m,
                "dataset": ("ImageNet (val)" if args.dataset == "imagenet_val" else "Imagenette (val)"),
                "n_samples": int(len(labels)),
                "test_acc": float(acc),
                "ece": float(ece),
                "nll": float(nll),
                "aurc": {k: float(v) for k, v in shared["aurc"].items()},
                "eaurc": (None if shared["eaurc"] is None else {k: float(v) for k, v in shared["eaurc"].items()}),
                "aurc_opt": (None if shared["aurc_opt"] is None else float(shared["aurc_opt"])),
                "curve_csv": shared["curve_csv"],
                "plots": shared["plots"],
                "scores": list(scores.keys()),
                "restricted_imagenet_indices": restrict,
                "mapping_debug": mapping_debug,
            }
        )

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "dataset": args.dataset,
            "imagenet_root": (None if imagenet_root is None else str(imagenet_root.expanduser())),
            "models": want,
            "batch_size": int(args.batch_size),
            "max_samples": int(args.max_samples) if args.max_samples is not None else None,
            "pretrained": bool(not args.no_pretrained),
            "uncertainty": "msp (1 - max softmax prob)",
            "compute_eaurc": bool(args.compute_eaurc),
        },
        "runs": runs,
    }

    out_json = save_dir / f"baselines_{args.dataset}.json"
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved: {out_json}")


if __name__ == "__main__":
    main()
