"""
Risk–Coverage (AURC) Experiment

Primary KPI (governance-friendly):
  - AURC (Area Under the Risk–Coverage Curve): lower is better.

Implementation artifacts (for thesis + B2B reporting):
  - risk_coverage_curves.(pdf|png)
  - risk_coverage_<dataset>.csv
  - aurc_metrics.json

Notes on "triage policy":
  - AURC itself is a ranking KPI: each method defines a *sorting order* over samples.
  - This script does not require explicit Axiom I/II/III labeling.
  - If you pass --write_triage_overlay, we also export a lightweight overlay based on
    the SurgicalScore internals (integrity threshold) to show what kind of samples are
    being rejected first. This is an *optional* diagnostic, not the core AURC definition.
"""

import os
import sys
import json
import argparse
import subprocess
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

from src.models.mc_dropout_model import MCDropoutResNet
from src.models.dinov2_backbone import DINOv2WithMCDropout
from src.metrics.standard_uq_metrics import StandardUQMetrics
from src.metrics.surgical_score import SurgicalScoreCalculator
from src.metrics.mc_dropout_uq import calculate_mc_dropout_uncertainty
from src.data.cifar10_loader import get_cifar10_loaders
from src.data.cifar10n_loader import CIFAR10NDataset, CIFAR10NLabelView, CIFAR10NLoader
from src.data.dinov2_transforms import dinov2_eval_transform
from src.experiments.risk_coverage_report import build_risk_coverage_report
from src.utils.checkpoints import resolve_checkpoint_path, load_checkpoint_weights


sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)


def _git_commit_or_none() -> str | None:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dtag_root, stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return None


def _entropy_from_probs(probs: torch.Tensor) -> torch.Tensor:
    eps = 1e-10
    return -torch.sum(probs * torch.log(probs + eps), dim=1)


def _ensure_mc_probs(mc_predictions: torch.Tensor) -> torch.Tensor:
    """
    Guardrail: make sure [T,B,C] MC predictions are probabilities.
    (We prefer fixing upstream, but this keeps experiments robust.)
    """
    probs_sum = mc_predictions.sum(dim=2)
    if (
        mc_predictions.min().item() < -1e-3
        or mc_predictions.max().item() > 1.0 + 1e-3
        or (probs_sum - 1.0).abs().mean().item() > 1e-2
    ):
        return torch.softmax(mc_predictions, dim=2)
    return mc_predictions


@torch.no_grad()
def collect_risk_coverage_inputs(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    n_passes: int,
    device: str,
    integrity_threshold: float,
    write_triage_overlay: bool,
) -> dict:
    model.eval()
    model.to(device)

    surgical = SurgicalScoreCalculator(off_diagonal_threshold=integrity_threshold)

    all_mean_probs = []
    all_labels = []
    all_entropy = []
    all_mcvar = []
    all_surgical = []
    all_aleatoric_var = []
    all_integrity = []
    all_is_low_integrity = []

    for data, target in tqdm(dataloader, desc="Collecting MC predictions"):
        data = data.to(device)

        mc_predictions = model.mc_forward(data, n_passes=n_passes)
        mc_predictions = _ensure_mc_probs(mc_predictions)

        mean_probs = mc_predictions.mean(dim=0)  # [B,C]

        # Baselines
        entropy = _entropy_from_probs(mean_probs)
        mc_uq = calculate_mc_dropout_uncertainty(mc_predictions)
        mcvar = mc_uq["mean_variance"]

        # Proposed (uses integrity)
        surg = surgical.calculate_surgical_score(mc_predictions)
        surgical_score = surg["surgical_score"]

        # Optional aleatoric head (predicts log-variance); uncertainty proxy is exp(log_var).
        aleatoric_var = None
        if hasattr(model, "predict_aleatoric_var"):
            try:
                aleatoric_var = model.predict_aleatoric_var(data, enable_dropout=False)
            except TypeError:
                aleatoric_var = model.predict_aleatoric_var(data)

        all_mean_probs.append(mean_probs.detach().cpu())
        all_labels.append(target.detach().cpu())
        all_entropy.append(entropy.detach().cpu())
        all_mcvar.append(mcvar.detach().cpu())
        all_surgical.append(surgical_score.detach().cpu())
        if aleatoric_var is not None:
            all_aleatoric_var.append(aleatoric_var.detach().cpu())

        if write_triage_overlay:
            integrity = surg["integrity_score"].detach().cpu()
            is_low_integrity = surg["is_aleatoric"].detach().cpu()
            all_integrity.append(integrity)
            all_is_low_integrity.append(is_low_integrity)

    out = {
        "predictions": torch.cat(all_mean_probs),
        "labels": torch.cat(all_labels),
        "scores": {
            "entropy": torch.cat(all_entropy),
            "mcvar": torch.cat(all_mcvar),
            "surgical": torch.cat(all_surgical),
        },
    }
    if len(all_aleatoric_var) > 0:
        out["scores"]["aleatoric_var"] = torch.cat(all_aleatoric_var)

    if write_triage_overlay:
        out["triage_overlay"] = {
            "integrity": torch.cat(all_integrity),
            "is_low_integrity": torch.cat(all_is_low_integrity),
        }

    return out


def _risk_at_coverage(coverage: np.ndarray, risk: np.ndarray, cov: float) -> float:
    idx = int(np.searchsorted(coverage, cov, side="left"))
    idx = min(max(idx, 0), len(coverage) - 1)
    return float(risk[idx])


def _coverage_at_risk(coverage: np.ndarray, risk: np.ndarray, r: float) -> float:
    # Find smallest coverage where risk <= r
    ok = np.where(risk <= r)[0]
    if len(ok) == 0:
        return float("nan")
    return float(coverage[ok[-1]])  # largest coverage that still meets risk target


def _triage_summary_at_coverage(
    uncertainty: torch.Tensor,
    triage_overlay: dict,
    keep_coverage: float,
) -> dict:
    """
    Optional overlay: among the kept samples (lowest uncertainty), how many are low-integrity?
    This is *not* part of AURC; it's just an audit of what the ranking is doing.
    """
    n = len(uncertainty)
    n_keep = max(1, int(round(keep_coverage * n)))
    idx = torch.argsort(uncertainty)[:n_keep]
    low_integrity = triage_overlay["is_low_integrity"][idx].float().mean().item()
    integrity_mean = triage_overlay["integrity"][idx].float().mean().item()
    return {
        "coverage": float(keep_coverage),
        "kept_low_integrity_frac": float(low_integrity),
        "kept_integrity_mean": float(integrity_mean),
        "n_keep": int(n_keep),
    }


def run_aurc(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    dataset_name: str,
    save_dir: Path,
    n_passes: int,
    device: str,
    integrity_threshold: float,
    write_triage_overlay: bool,
) -> dict:
    inputs = collect_risk_coverage_inputs(
        model=model,
        dataloader=dataloader,
        n_passes=n_passes,
        device=device,
        integrity_threshold=integrity_threshold,
        write_triage_overlay=write_triage_overlay,
    )

    preds = inputs["predictions"]
    labels = inputs["labels"]
    scores = inputs["scores"]

    # Artifacts + core KPI computation are shared across experiments.
    plot_order = ["surgical", "mcvar", "entropy"]
    if "aleatoric_var" in scores:
        plot_order.insert(1, "aleatoric_var")

    shared = build_risk_coverage_report(
        predictions=preds,
        labels=labels,
        scores=scores,
        dataset_name=dataset_name,
        save_dir=save_dir,
        plot_order=plot_order,
        compute_eaurc=False,
    )

    aurc = shared["aurc"]
    curves = shared["curves"]

    report = {
        "dataset": dataset_name,
        "n_samples": int(len(labels)),
        "aurc": aurc,
        "curve_csv": shared["curve_csv"],
        "plots": shared["plots"],
        "operating_points": {
            "risk_at_coverage_0_90": {k: _risk_at_coverage(curves[k]["coverage"], curves[k]["risk"], 0.90) for k in aurc},
            "risk_at_coverage_0_95": {k: _risk_at_coverage(curves[k]["coverage"], curves[k]["risk"], 0.95) for k in aurc},
            "risk_at_coverage_1_00": {k: _risk_at_coverage(curves[k]["coverage"], curves[k]["risk"], 1.00) for k in aurc},
            "coverage_at_risk_0_01": {k: _coverage_at_risk(curves[k]["coverage"], curves[k]["risk"], 0.01) for k in aurc},
            "coverage_at_risk_0_05": {k: _coverage_at_risk(curves[k]["coverage"], curves[k]["risk"], 0.05) for k in aurc},
        },
        "triage_policy": {
            "entropy": "none (pure predictive ranking)",
            "mcvar": "none (pure predictive ranking)",
            "surgical": "implicit (integrity-weighted variance; no explicit Axiom I/II/III assignment)",
        },
    }
    if "aleatoric_var" in aurc:
        report["triage_policy"]["aleatoric_var"] = "none (predicted aleatoric variance; heteroscedastic head)"

    if write_triage_overlay and "triage_overlay" in inputs:
        tri = inputs["triage_overlay"]
        report["triage_overlay"] = {
            "integrity_threshold": float(integrity_threshold),
            "kept_summary_at_coverage": {
                "surgical": _triage_summary_at_coverage(scores["surgical"], tri, 0.90),
                "mcvar": _triage_summary_at_coverage(scores["mcvar"], tri, 0.90),
                "entropy": _triage_summary_at_coverage(scores["entropy"], tri, 0.90),
            },
        }

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Risk–Coverage (AURC) experiment")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained checkpoint (required for ResNet)")
    parser.add_argument("--use_dinov2", action="store_true", help="Use DINOv2 backbone (classifier still needs training for meaningful AURC)")
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "cifar10n"], help="Dataset for evaluation")
    parser.add_argument("--noise_type", type=str, default="worse_label", help="CIFAR-10N noise type")
    parser.add_argument("--max_noisy_samples", type=int, default=10000, help="Max CIFAR-10N noisy samples to evaluate")
    parser.add_argument("--n_passes", type=int, default=50, help="Number of MC forward passes")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device")
    parser.add_argument("--save_dir", type=str, default="results/risk_coverage", help="Where to write artifacts")
    parser.add_argument("--integrity_threshold", type=float, default=0.1, help="Threshold for low-integrity overlay (optional)")
    parser.add_argument("--write_triage_overlay", action="store_true", help="Write optional triage overlay info into JSON")
    args = parser.parse_args()

    # Load model
    ckpt_path = resolve_checkpoint_path(args.checkpoint)

    if args.use_dinov2:
        ckpt = torch.load(str(ckpt_path), map_location=args.device) if ckpt_path else None
        dinov2_name = (ckpt.get("dinov2_model") if isinstance(ckpt, dict) else None) or "large"
        dropout_rate = float(ckpt.get("config", {}).get("dropout_rate", 0.3)) if isinstance(ckpt, dict) else 0.3
        num_classes = int(ckpt.get("config", {}).get("num_classes", 10)) if isinstance(ckpt, dict) else 10
        model = DINOv2WithMCDropout(model_name=dinov2_name, num_classes=num_classes, dropout_rate=dropout_rate)
        if ckpt is not None:
            load_checkpoint_weights(model, ckpt)
        else:
            print("⚠️  DINOv2 selected with no --checkpoint. Classifier is likely untrained; AURC will be meaningless.")
    else:
        if not ckpt_path:
            raise ValueError("ResNet18 requires a checkpoint (or ./checkpoints/best.pth, or env DTAG_CHECKPOINT).")
        ckpt = torch.load(str(ckpt_path), map_location=args.device)
        cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
        dropout_rate = float(cfg.get("dropout_rate", 0.3))
        num_classes = int(cfg.get("num_classes", 10))
        is_aleatoric = bool(cfg.get("aleatoric_head", False)) or (ckpt.get("model_type") == "resnet_mc_dropout_aleatoric")
        if is_aleatoric:
            from src.models.heteroscedastic_mc_dropout import HeteroscedasticMCDropoutResNet

            model = HeteroscedasticMCDropoutResNet(num_classes=num_classes, dropout_rate=dropout_rate, pretrained=False)
        else:
            model = MCDropoutResNet(num_classes=num_classes, dropout_rate=dropout_rate, pretrained=False)
        load_checkpoint_weights(model, ckpt)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    if args.dataset == "cifar10":
        if args.use_dinov2:
            from torchvision import datasets

            ds = datasets.CIFAR10(
                root="./data/cifar10",
                train=False,
                download=True,
                transform=dinov2_eval_transform(),
            )
            loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        else:
            _, loader = get_cifar10_loaders(batch_size=args.batch_size)
        dataset_name = "CIFAR-10 (Clean)"
    else:
        # Evaluate *noisy training subset* against clean labels.
        if args.use_dinov2:
            eval_transform = dinov2_eval_transform()
        else:
            wrapper = CIFAR10NLoader(root="./data/cifar10n", noise_type=args.noise_type)
            eval_transform = wrapper.get_test_transform()
        base_train = CIFAR10NDataset(root="./data/cifar10n", noise_type=args.noise_type, train=True, transform=eval_transform)
        noisy_idx = base_train.get_noisy_samples()
        if len(noisy_idx) == 0:
            raise RuntimeError("CIFAR-10N loaded but found 0 noisy samples.")
        noisy_idx = noisy_idx[: args.max_noisy_samples]
        noisy_view = CIFAR10NLabelView(base_train, label_mode="clean")
        subset = torch.utils.data.Subset(noisy_view, noisy_idx.tolist())
        loader = torch.utils.data.DataLoader(subset, batch_size=args.batch_size, shuffle=False, num_workers=0)
        dataset_name = f"CIFAR-10N (Noisy Subset, eval vs clean) [{args.noise_type}]"

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit_or_none(),
        "config": {
            "dataset": args.dataset,
            "noise_type": args.noise_type,
            "n_passes": int(args.n_passes),
            "batch_size": int(args.batch_size),
            "use_dinov2": bool(args.use_dinov2),
            "checkpoint": (str(ckpt_path) if ckpt_path else None),
            "checkpoint_model_type": (ckpt.get("model_type") if isinstance(ckpt, dict) else None),
            "checkpoint_aleatoric_head": bool(isinstance(ckpt, dict) and ckpt.get("config", {}).get("aleatoric_head", False)),
            "integrity_threshold": float(args.integrity_threshold),
            "write_triage_overlay": bool(args.write_triage_overlay),
        },
        "runs": [],
    }

    run_report = run_aurc(
        model=model,
        dataloader=loader,
        dataset_name=dataset_name,
        save_dir=save_dir,
        n_passes=args.n_passes,
        device=args.device,
        integrity_threshold=args.integrity_threshold,
        write_triage_overlay=args.write_triage_overlay,
    )
    report["runs"].append(run_report)

    out_json = save_dir / "aurc_metrics.json"
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved: {out_json}")
    print(f"Saved: {run_report['curve_csv']}")
    print(f"Saved: {run_report['plots']['pdf']}")


if __name__ == "__main__":
    main()
