"""
Risk–Coverage (AURC) Baselines: MSP on ImageNet-pretrained classics

Phase 1 "classic setup" (reviewer-friendly):
  - Models: VGG-16, ResNet-50 (ImageNet pretrained backbones)
  - Downstream: CIFAR-100 (linear probe head, frozen backbone)
  - Uncertainty: MSP (1 - max softmax probability)
  - Metrics: AURC (+ optional E-AURC)

Outputs (thesis artifacts):
  - results/risk_coverage_baselines/msp_baselines.json
  - results/risk_coverage_baselines/risk_coverage_<model>_CIFAR-100.csv
  - results/risk_coverage_baselines/risk_coverage_<model>_CIFAR-100.(pdf|png)
"""

from __future__ import annotations

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Add dtag root to path
dtag_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, dtag_root)

from src.data.dinov2_transforms import dinov2_eval_transform, dinov2_train_transform
from src.metrics.standard_uq_metrics import StandardUQMetrics
from src.models.imagenet_baselines import build_resnet50_linear_probe, build_vgg16_linear_probe
from src.experiments.risk_coverage_report import build_risk_coverage_report


sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)


def _msp_uncertainty(probs: torch.Tensor) -> torch.Tensor:
    # MSP = max prob; uncertainty = 1 - MSP (lower = more certain)
    return 1.0 - probs.max(dim=1).values


def _get_probe_head(model_name: str, model: nn.Module) -> nn.Module:
    mn = model_name.lower()
    if mn == "resnet50":
        return model.fc
    if mn == "vgg16":
        return model.classifier[-1]
    raise ValueError(f"Unknown model '{model_name}'")


@torch.no_grad()
def _evaluate_accuracy_only(model: nn.Module, loader, device: str) -> float:
    model.eval()
    model.to(device)
    correct = 0
    total = 0
    for x, y in tqdm(loader, desc="Val acc", leave=False):
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1)
        correct += int((pred == y).sum().detach().cpu())
        total += int(y.numel())
    return 0.0 if total == 0 else float(100.0 * correct / total)


@torch.no_grad()
def _evaluate_predictions(model: nn.Module, loader, device: str) -> tuple[torch.Tensor, torch.Tensor, float]:
    model.eval()
    model.to(device)
    all_probs = []
    all_labels = []
    correct = 0
    total = 0

    for x, y in tqdm(loader, desc="Eval", leave=False):
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=-1)
        pred = probs.argmax(dim=1)
        correct += int((pred == y).sum().detach().cpu())
        total += int(y.numel())
        all_probs.append(probs.detach().cpu())
        all_labels.append(y.detach().cpu())

    acc = 0.0 if total == 0 else (100.0 * correct / total)
    return torch.cat(all_probs), torch.cat(all_labels), float(acc)


def _train_linear_probe(
    model_name: str,
    model: nn.Module,
    loader,
    val_loader,
    device: str,
    epochs: int,
    lr: float,
    weight_decay: float,
    probe_ckpt_stem: Path | None,
    resume: bool,
) -> None:
    model.train()
    model.to(device)
    # Only parameters with requires_grad=True (the probe head) will be optimized.
    params = [p for p in model.parameters() if p.requires_grad]
    if len(params) == 0:
        raise RuntimeError("No trainable parameters found (expected a linear probe head).")

    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    def _path(suffix: str) -> Path | None:
        if probe_ckpt_stem is None:
            return None
        return Path(str(probe_ckpt_stem) + suffix)

    # Checkpoint layout:
    #  - *_last.pth: written every epoch
    #  - *_best.pth: written when val acc improves
    #  - *_final.pth: written once at the end
    # Legacy (older runs): probe_<model>.pth
    legacy = _path(".pth")
    last_path = _path("_last.pth")
    best_path = _path("_best.pth")
    final_path = _path("_final.pth")

    start_epoch = 0
    best_acc = -1.0
    resume_path = None
    if resume:
        if last_path is not None and last_path.exists():
            resume_path = last_path
        elif legacy is not None and legacy.exists():
            resume_path = legacy
        elif best_path is not None and best_path.exists():
            resume_path = best_path

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(str(resume_path), map_location="cpu")
        if isinstance(ckpt, dict) and ckpt.get("model_name") == model_name:
            head = _get_probe_head(model_name, model)
            head.load_state_dict(ckpt["head_state_dict"])
            try:
                opt.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception:
                pass
            start_epoch = int(ckpt.get("epoch", 0))
            best_acc = float(ckpt.get("best_acc", -1.0))
            if start_epoch > 0:
                print(f"  Resuming probe from epoch {start_epoch} using: {resume_path}")

    for epoch in range(epochs):
        epoch_idx = start_epoch + epoch
        model.train()
        total_loss = 0.0
        n_batches = 0
        for x, y in tqdm(loader, desc=f"Train epoch {epoch+1}/{epochs}", leave=False):
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()
            total_loss += float(loss.detach().cpu())
            n_batches += 1
        print(f"  epoch {epoch_idx+1:02d}/{start_epoch+epochs:02d} | loss={total_loss/max(n_batches,1):.4f}")

        # Evaluate for "best" checkpointing
        val_acc = _evaluate_accuracy_only(model, val_loader, device=device)
        print(f"    val_acc={val_acc:.2f}%")

        payload = {
            "format_version": 1,
            "model_name": model_name,
            "epoch": int(epoch_idx + 1),
            "head_state_dict": _get_probe_head(model_name, model).state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "val_acc": float(val_acc),
            "best_acc": float(max(best_acc, val_acc)),
            "config": {"lr": float(lr), "weight_decay": float(weight_decay)},
        }

        if last_path is not None:
            torch.save(payload, last_path)

        if val_acc > best_acc:
            best_acc = val_acc
            if best_path is not None:
                torch.save(payload, best_path)

    # Final snapshot (same weights as last epoch)
    if final_path is not None:
        payload = {
            "format_version": 1,
            "model_name": model_name,
            "epoch": int(start_epoch + epochs),
            "head_state_dict": _get_probe_head(model_name, model).state_dict(),
            "val_acc": float(best_acc),
            "best_acc": float(best_acc),
            "config": {"lr": float(lr), "weight_decay": float(weight_decay)},
        }
        torch.save(payload, final_path)


def _build_loaders(batch_size: int, num_workers: int):
    from torchvision import datasets

    train_ds = datasets.CIFAR100(root="./data/cifar100", train=True, download=True, transform=dinov2_train_transform())
    test_ds = datasets.CIFAR100(root="./data/cifar100", train=False, download=True, transform=dinov2_eval_transform())
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader


def _run_one(model_name: str, model: nn.Module, train_loader, test_loader, device: str, epochs: int, lr: float, wd: float, save_dir: Path, compute_eaurc: bool) -> dict:
    print(f"\n{'='*70}\nMSP Baseline: {model_name}\n{'='*70}")
    if epochs > 0:
        print(f"Training linear probe head for {epochs} epochs...")
        probe_ckpt_stem = save_dir / f"probe_{model_name}"
        _train_linear_probe(
            model_name=model_name,
            model=model,
            loader=train_loader,
            val_loader=test_loader,
            device=device,
            epochs=epochs,
            lr=lr,
            weight_decay=wd,
            probe_ckpt_stem=probe_ckpt_stem,
            resume=True,
        )

    probs, labels, acc = _evaluate_predictions(model, test_loader, device=device)
    uncertainty_msp = _msp_uncertainty(probs)

    # Reuse the exact same AURC pipeline + artifact schema as the main run_aurc script.
    shared = build_risk_coverage_report(
        predictions=probs,
        labels=labels,
        scores={"msp": uncertainty_msp},
        dataset_name=f"{model_name}_CIFAR-100",
        save_dir=save_dir,
        plot_title=f"Risk–Coverage (MSP): {model_name} on CIFAR-100",
        plot_order=["msp"],
        compute_eaurc=compute_eaurc,
    )

    out = {
        "model": model_name,
        "dataset": "CIFAR-100",
        "epochs_probe": int(epochs),
        "test_acc": float(acc),
        "aurc": float(shared["aurc"]["msp"]),
        "eaurc": (None if shared["eaurc"] is None else float(shared["eaurc"]["msp"])),
        "aurc_opt": (None if shared["aurc_opt"] is None else float(shared["aurc_opt"])),
        "curve_csv": shared["curve_csv"],
        "plots": shared["plots"],
    }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="AURC baselines (MSP) on CIFAR-100 with ImageNet-pretrained classics")
    p.add_argument("--models", type=str, default="resnet50,vgg16", help="Comma list: resnet50,vgg16")
    p.add_argument("--epochs_probe", type=int, default=4, help="Linear probe epochs (set 0 to skip training)")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save_dir", type=str, default="results/risk_coverage_baselines")
    p.add_argument("--no_pretrained", action="store_true", help="Disable ImageNet pretrained weights (debug only).")
    p.add_argument("--compute_eaurc", action="store_true", help="Also compute E-AURC (AURC - optimal AURC).")
    args = p.parse_args()

    train_loader, test_loader = _build_loaders(batch_size=args.batch_size, num_workers=args.num_workers)

    want = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    runs = []
    for m in want:
        if m == "resnet50":
            model = build_resnet50_linear_probe(num_classes=100, pretrained=not args.no_pretrained)
            runs.append(
                _run_one(
                    "resnet50",
                    model,
                    train_loader,
                    test_loader,
                    device=args.device,
                    epochs=args.epochs_probe,
                    lr=args.lr,
                    wd=args.weight_decay,
                    save_dir=Path(args.save_dir),
                    compute_eaurc=bool(args.compute_eaurc),
                )
            )
        elif m == "vgg16":
            model = build_vgg16_linear_probe(num_classes=100, pretrained=not args.no_pretrained)
            runs.append(
                _run_one(
                    "vgg16",
                    model,
                    train_loader,
                    test_loader,
                    device=args.device,
                    epochs=args.epochs_probe,
                    lr=args.lr,
                    wd=args.weight_decay,
                    save_dir=Path(args.save_dir),
                    compute_eaurc=bool(args.compute_eaurc),
                )
            )
        else:
            raise ValueError(f"Unknown model '{m}'. Supported: resnet50, vgg16")

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "dataset": "cifar100",
            "models": want,
            "epochs_probe": int(args.epochs_probe),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "pretrained": bool(not args.no_pretrained),
            "uncertainty": "msp (1 - max softmax prob)",
            "compute_eaurc": bool(args.compute_eaurc),
        },
        "runs": runs,
    }

    out_json = Path(args.save_dir) / "msp_baselines.json"
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved: {out_json}")


if __name__ == "__main__":
    main()
