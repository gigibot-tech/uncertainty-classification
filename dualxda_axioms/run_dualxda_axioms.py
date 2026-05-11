"""
DualXDA Axiomatic Triage (training-trace based)

This script operationalizes the thesis "tau" axioms using DualDA attributions:

  T_i(x) from DualDA.attribute  ->  mass / signal / dominance  ->  {Void, Pile, Intruder}

Outputs:
  - results/dualxda_axioms/axioms_summary.json
  - results/dualxda_axioms/axioms_figure.png  (bar + coherence–dominance scatter; on by default)
  - results/dualxda_axioms/axioms_samples.csv  (on by default; --no-write-csv to skip)
"""

import os
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import torch

# Add dtag root to path
dtag_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, dtag_root)

from src.models.mc_dropout_model import MCDropoutResNet
from src.models.dinov2_backbone import DINOv2WithMCDropout
from src.utils.checkpoints import resolve_checkpoint_path, load_checkpoint_weights
from src.data.cifar10n_loader import CIFAR10NDataset, CIFAR10NLabelView
from src.triage.dualxda_axioms import AxiomThresholds, DualXDATracer


def _json_sanitize(obj):
    """Recursively replace NaN/Inf with None so JSON is valid (strict parsers)."""
    import math

    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
    return obj


def _save_axioms_figure_png(
    save_path: Path,
    *,
    counts: dict,
    n_eval: int,
    x_metric: np.ndarray,
    dominance: np.ndarray,
    axiom_label: list[str],
    tau_signal: float,
    tau_dom: float,
    pile_metric: str,
    dataset: str,
    eval_split: str,
) -> None:
    """Bar chart of axiom counts + scatter coherence vs dominance with threshold guides."""
    import matplotlib.pyplot as plt

    colors = {
        "void": "#7f7f7f",
        "pile": "#1f77b4",
        "intruder": "#d62728",
        "other": "#ff7f0e",
    }

    fig, (ax_bar, ax_sc) = plt.subplots(1, 2, figsize=(11, 4.5))

    # --- Left: MECE-style buckets (exclude intruder_candidate from bar chart)
    bucket_keys = ["void", "pile", "intruder", "other"]
    vals = [counts.get(k, 0) for k in bucket_keys]
    c_list = [colors[k] for k in bucket_keys]
    bars = ax_bar.bar(bucket_keys, vals, color=c_list, edgecolor="black", linewidth=0.6)
    ax_bar.set_ylabel("Count")
    ax_bar.set_title("DualXDA axiom counts")
    ymax = max(vals + [1])
    ax_bar.set_ylim(0, ymax * 1.12)
    for b, v in zip(bars, vals):
        if v > 0:
            ax_bar.text(b.get_x() + b.get_width() / 2, b.get_height(), str(int(v)), ha="center", va="bottom", fontsize=9)
    ax_bar.text(
        0.02,
        0.98,
        f"n={n_eval}  |  {dataset} / {eval_split}",
        transform=ax_bar.transAxes,
        va="top",
        fontsize=8,
        color="0.35",
    )

    # --- Right: scatter (pile split metric vs dominance)
    if x_metric.size and len(axiom_label) == x_metric.size:
        for lab in bucket_keys:
            mask = np.array([a == lab for a in axiom_label], dtype=bool)
            if not mask.any():
                continue
            ax_sc.scatter(
                x_metric[mask],
                dominance[mask],
                c=colors[lab],
                s=14,
                alpha=0.75,
                label=lab,
                edgecolors="none",
            )
    ax_sc.axvline(tau_signal, color="0.4", linestyle="--", linewidth=1, label=f"τ_signal={tau_signal}")
    ax_sc.axhline(tau_dom, color="0.2", linestyle=":", linewidth=1, label=f"τ_dom={tau_dom}")
    ax_sc.set_xlabel(
        "coherence = |ΣT| / Σ|T|" if pile_metric == "coherence" else "pile_score = |ΣT| (absolute_signal)"
    )
    ax_sc.set_ylabel("dominance = max|T| / Σ|T|")
    ax_sc.set_title(f"Pile vs intruder plane ({pile_metric})")
    ax_sc.legend(loc="upper right", fontsize=7, framealpha=0.9)
    ax_sc.set_xlim(left=0)
    ax_sc.set_ylim(bottom=0)
    ax_sc.grid(True, alpha=0.25)

    fig.suptitle("DualXDA τ-axioms triage", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _device_auto(requested: str) -> str:
    r = (requested or "auto").lower()
    if r != "auto":
        return r
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _build_transforms_for_model(use_dinov2: bool):
    if not use_dinov2:
        return None, None

    # DINOv2 expects 224x224 + ImageNet normalization.
    from torchvision import transforms

    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(imagenet_mean, imagenet_std),
        ]
    )
    return train_transform, train_transform


def _load_train_dataset(dataset: str, noise_type: str, use_dinov2: bool):
    if dataset == "cifar10":
        from torchvision import datasets
        from src.data.cifar10_loader import CIFAR10Dataset

        base = CIFAR10Dataset(root="./data/cifar10", download=True)
        transform = _build_transforms_for_model(use_dinov2)[0] if use_dinov2 else base.get_train_transform(augment=False)
        return datasets.CIFAR10(root="./data/cifar10", train=True, download=True, transform=transform)

    # cifar10n
    cifar10n_root = "./data/cifar10n"
    noise_file = os.path.join(cifar10n_root, "cifar-10-batches-py", "CIFAR-10_human.pt")
    has_noise = os.path.exists(noise_file)

    # If the human noise file isn't present, don't attempt to download CIFAR-10N here.
    # The repo may already have CIFAR-10 extracted under ./data/cifar10, and
    # downloading can fail (e.g., "No space left on device").
    root = cifar10n_root if has_noise else "./data/cifar10"
    download = bool(has_noise)

    wrapper = CIFAR10NDataset(
        root=root,
        noise_type=noise_type,
        train=True,
        transform=None,
        download=download,
    )
    if use_dinov2:
        t = _build_transforms_for_model(True)[0]
        wrapper.transform = t
    else:
        from src.data.cifar10n_loader import CIFAR10NLoader

        t = CIFAR10NLoader(root="./data/cifar10n", noise_type=noise_type).get_train_transform(augment=False)
        wrapper.transform = t
    return CIFAR10NLabelView(wrapper, label_mode="noisy")


def _load_eval_dataset(dataset: str, noise_type: str, use_dinov2: bool, split: str, max_samples: int):
    if dataset == "cifar10":
        from torchvision import datasets
        from src.data.cifar10_loader import CIFAR10Dataset

        base = CIFAR10Dataset(root="./data/cifar10", download=True)
        transform = _build_transforms_for_model(use_dinov2)[1] if use_dinov2 else base.get_test_transform()
        ds = datasets.CIFAR10(root="./data/cifar10", train=False, download=True, transform=transform)
        return torch.utils.data.Subset(ds, list(range(min(max_samples, len(ds)))))

    # cifar10n
    cifar10n_root = "./data/cifar10n"
    noise_file = os.path.join(cifar10n_root, "cifar-10-batches-py", "CIFAR-10_human.pt")
    has_noise = os.path.exists(noise_file)
    root = cifar10n_root if has_noise else "./data/cifar10"
    download = bool(has_noise)

    base = CIFAR10NDataset(
        root=root,
        noise_type=noise_type,
        train=True,
        transform=None,
        download=download,
    )
    if use_dinov2:
        t = _build_transforms_for_model(True)[1]
        base.transform = t
    else:
        from src.data.cifar10n_loader import CIFAR10NLoader

        t = CIFAR10NLoader(root="./data/cifar10n", noise_type=noise_type).get_test_transform()
        base.transform = t

    if split == "train_noisy_subset":
        idx = base.get_noisy_samples()
        idx = idx[: min(max_samples, len(idx))]
        view = CIFAR10NLabelView(base, label_mode="clean")  # eval vs clean if needed later
        return torch.utils.data.Subset(view, idx.tolist())

    # train_all
    view = CIFAR10NLabelView(base, label_mode="clean")
    return torch.utils.data.Subset(view, list(range(min(max_samples, len(view)))))


@torch.no_grad()
def _predict_classes(model, x, use_dinov2: bool):
    model.eval()
    if use_dinov2:
        return model(x).argmax(dim=1)
    try:
        return model(x, enable_dropout=False).argmax(dim=1)
    except TypeError:
        # e.g. DINOv2 forward(x) only — must match actual loaded backbone
        return model(x).argmax(dim=1)


def main() -> None:
    p = argparse.ArgumentParser(description="DualXDA tau-axioms triage using DualDA attributions.")
    p.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path (defaults to ./checkpoints/best.pth or env DTAG_CHECKPOINT).")
    p.add_argument("--use_dinov2", action="store_true", help="Use DINOv2 backbone model.")
    p.add_argument("--dataset", choices=["cifar10", "cifar10n"], default="cifar10n")
    p.add_argument("--noise_type", type=str, default="worse_label")
    p.add_argument("--eval_split", choices=["test", "train_noisy_subset", "train_all"], default="train_noisy_subset")
    p.add_argument("--layer_name", type=str, default="", help="Name of final classification layer (DualDA hook target).")
    p.add_argument("--C", type=float, default=1.0, help="DualDA surrogate SVM C (higher = less sparsity).")
    p.add_argument(
        "--tau_mass",
        type=float,
        default=0.0,
        help="Void iff mass < tau_mass. Default 0 disables void (mass is rarely tiny for full-train DualDA).",
    )
    p.add_argument(
        "--tau_signal",
        type=float,
        default=0.04,
        help="Pile threshold: if pile_metric=coherence, max coherence signal/mass; if absolute_signal, max |sum T|.",
    )
    p.add_argument(
        "--tau_dom",
        type=float,
        default=0.13,
        help="Intruder (non-pile) needs max|T|/sum|T| >= tau_dom. Typical full-train range ~0.05–0.25; default ~p90-ish.",
    )
    p.add_argument(
        "--pile_metric",
        choices=["coherence", "absolute_signal"],
        default="coherence",
        help="How to compare tau_signal for Pile vs Intruder split (coherence is scale-free; recommended for DualDA).",
    )
    p.add_argument(
        "--intruder_rule",
        choices=["structural", "inverse_mirror"],
        default="structural",
        help="structural: intruder := high-dominance non-pile. inverse_mirror: also needs dom label conflict + dom_attr>0.",
    )
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_test_samples", type=int, default=2000)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--cache_dir", type=str, default="cache/dualxda")
    p.add_argument("--save_dir", type=str, default="results/dualxda_axioms")
    p.add_argument(
        "--write-csv",
        "--write_csv",
        action=argparse.BooleanOptionalAction,
        default=True,
        dest="write_csv",
        help="Write axioms_samples.csv (per-sample rows, capped by --max_test_samples). Use --no-write-csv to skip.",
    )
    p.add_argument(
        "--write-png",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write axioms_figure.png (bar + scatter). Use --no-write-png to skip.",
    )
    p.add_argument(
        "--debug_axiom_print",
        type=int,
        default=0,
        metavar="N",
        help="First eval batch only: print τ debug (mass, coherence, dominance, axiom, top-k ±T_i) for first N samples. 0=off.",
    )
    p.add_argument(
        "--debug_axiom_topk",
        type=int,
        default=5,
        help="With --debug_axiom_print: how many largest-positive / most-negative training indices to list per sample.",
    )
    args = p.parse_args()

    device = _device_auto(args.device)
    ckpt_path = resolve_checkpoint_path(args.checkpoint)
    if not ckpt_path:
        raise ValueError("No checkpoint found. Train first (writes ./checkpoints/best.pth) or pass --checkpoint / set DTAG_CHECKPOINT.")

    # Load checkpoint first to detect architecture
    ckpt = torch.load(str(ckpt_path), map_location=device)
    
    # Auto-detect model architecture from checkpoint if not specified
    from src.utils.checkpoints import detect_model_architecture
    detected_arch = detect_model_architecture(ckpt)
    use_dinov2 = (detected_arch == "dinov2") if not args.use_dinov2 else args.use_dinov2
    print(f"Model architecture: {detected_arch} (use_dinov2={use_dinov2})")
    
    # Create model with correct architecture
    if use_dinov2:
        model = DINOv2WithMCDropout(num_classes=10, dropout_rate=0.3)
    else:
        model = MCDropoutResNet(num_classes=10, dropout_rate=0.3, pretrained=False)
    
    # Primary: load into the detected architecture.
    # Fallback: if loading fails (checkpoint/model mismatch), try the other backbone.
    try:
        load_checkpoint_weights(model, ckpt)
    except RuntimeError as e:
        alt_use_dinov2 = not use_dinov2
        print(f"[checkpoint-load] Failed to load into {'dinov2' if use_dinov2 else 'resnet'} model: {e}")
        print(f"[checkpoint-load] Retrying with {'dinov2' if alt_use_dinov2 else 'resnet'} backbone...")
        use_dinov2 = alt_use_dinov2
        if use_dinov2:
            model = DINOv2WithMCDropout(num_classes=10, dropout_rate=0.3)
        else:
            model = MCDropoutResNet(num_classes=10, dropout_rate=0.3, pretrained=False)
        load_checkpoint_weights(model, ckpt)
    model.to(device)
    model.eval()

    # Datasets
    train_ds = _load_train_dataset(args.dataset, args.noise_type, use_dinov2)
    eval_ds = _load_eval_dataset(args.dataset, args.noise_type, use_dinov2, args.eval_split, args.max_test_samples)
    eval_split_effective = args.eval_split
    eval_split_note: str | None = None

    # Graceful fallback (older behavior): noisy subset is empty without CIFAR-10_human.pt — keep the run going.
    if len(eval_ds) == 0 and args.dataset == "cifar10n" and args.eval_split == "train_noisy_subset":
        print(
            "[dualxda_axioms] train_noisy_subset is empty (missing CIFAR-10_human.pt under ./data/cifar10n?). "
            "Falling back to eval_split=train_all."
        )
        eval_ds = _load_eval_dataset(
            args.dataset, args.noise_type, use_dinov2, "train_all", args.max_test_samples
        )
        eval_split_effective = "train_all"
        eval_split_note = (
            "Requested train_noisy_subset but noisy index list was empty; evaluated train_all instead."
        )

    if len(eval_ds) == 0:
        raise ValueError(
            "Eval dataset is still empty after fallback. Check --max_test_samples, data paths, or use --dataset cifar10 --eval_split test."
        )

    eval_loader = torch.utils.data.DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # DualDA hook target layer name
    if args.layer_name:
        layer_name = args.layer_name
    else:
        layer_name = "classifier.4" if use_dinov2 else "fc"

    thresholds = AxiomThresholds(
        tau_mass=args.tau_mass,
        tau_signal=args.tau_signal,
        tau_dom=args.tau_dom,
        pile_metric=args.pile_metric,
    )
    cache_dir = Path(args.cache_dir) / f"{args.dataset}{'_dinov2' if use_dinov2 else ''}"

    tracer = DualXDATracer(
        model=model,
        train_dataset=train_ds,
        layer_name=layer_name,
        device=device,
        cache_dir=str(cache_dir),
        C=args.C,
        thresholds=thresholds,
        intruder_rule=args.intruder_rule,
    )

    # Loop: compute axiom assignments for eval samples
    rows = []
    counts = {"void": 0, "pile": 0, "intruder": 0, "intruder_candidate": 0, "other": 0}
    n = 0
    dom_acc: list[float] = []
    coh_acc: list[float] = []
    pscore_acc: list[float] = []
    mass_acc: list[float] = []
    axiom_acc: list[str] = []

    for batch_idx, (x, _y) in enumerate(eval_loader):
        x = x.to(device)
        targets = _predict_classes(model, x, use_dinov2)
        attr = tracer.traces(x=x, targets=targets)
        tri = tracer.triage(attr, targets=targets)

        if batch_idx == 0 and args.debug_axiom_print > 0:
            tracer.debug_print_batch(
                attr,
                tri,
                batch_indices=range(min(args.debug_axiom_print, x.shape[0])),
                k=max(1, args.debug_axiom_topk),
            )

        b = x.shape[0]
        n += b

        is_void = tri["is_void"].cpu().numpy()
        is_pile = tri["is_pile"].cpu().numpy()
        is_intr = tri["is_intruder"].cpu().numpy()
        counts["intruder_candidate"] += int(tri["intruder_candidate"].sum().cpu())

        counts["void"] += int(is_void.sum())
        counts["pile"] += int(is_pile.sum())
        counts["intruder"] += int(is_intr.sum())
        counts["other"] += int((~(is_void | is_pile | is_intr)).sum())

        dom_b = tri["dominance"].detach().float().cpu().numpy()
        coh_b = tri["coherence"].detach().float().cpu().numpy()
        ps_b = tri["pile_score"].detach().float().cpu().numpy()
        mass_b = tri["mass"].detach().float().cpu().numpy()
        dom_acc.extend(dom_b.tolist())
        coh_acc.extend(coh_b.tolist())
        pscore_acc.extend(ps_b.tolist())
        mass_acc.extend(mass_b.tolist())
        for i in range(b):
            if is_void[i]:
                axiom_acc.append("void")
            elif is_pile[i]:
                axiom_acc.append("pile")
            elif is_intr[i]:
                axiom_acc.append("intruder")
            else:
                axiom_acc.append("other")

        if args.write_csv:
            mass = tri["mass"].cpu().numpy()
            signal = tri["signal"].cpu().numpy()
            dom = tri["dominance"].cpu().numpy()
            coh = tri["coherence"].cpu().numpy()
            pscore = tri["pile_score"].cpu().numpy()
            dom_idx = tri["dom_idx"].cpu().numpy()
            icand = tri["intruder_candidate"].cpu().numpy()
            dom_conflict = tri.get("dom_label_conflict", torch.zeros(b, dtype=torch.bool)).cpu().numpy()
            dom_supports = tri.get("dom_supports_target", torch.zeros(b, dtype=torch.bool)).cpu().numpy()
            for i in range(b):
                rows.append(
                    {
                        "sample_id": int((batch_idx * args.batch_size) + i),
                        "target": int(targets[i].cpu()),
                        "mass": float(mass[i]),
                        "signal": float(signal[i]),
                        "coherence": float(coh[i]),
                        "pile_score": float(pscore[i]),
                        "dominance": float(dom[i]),
                        "dom_idx": int(dom_idx[i]),
                        "intruder_candidate": bool(icand[i]),
                        "dom_label_conflict": bool(dom_conflict[i]),
                        "dom_supports_target": bool(dom_supports[i]),
                        "axiom": ("void" if is_void[i] else ("pile" if is_pile[i] else ("intruder" if is_intr[i] else "other"))),
                    }
                )

    tracer.remove_hook()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    dom_arr = np.asarray(dom_acc, dtype=np.float64)
    coh_arr = np.asarray(coh_acc, dtype=np.float64)
    mass_arr = np.asarray(mass_acc, dtype=np.float64)

    def _pct(a: np.ndarray, q: float) -> float | None:
        if a.size == 0:
            return None
        return float(np.percentile(a, q))

    diagnostics = {
        "dominance_max": float(dom_arr.max()) if dom_arr.size else None,
        "dominance_p50": _pct(dom_arr, 50),
        "dominance_p90": _pct(dom_arr, 90),
        "coherence_p50": _pct(coh_arr, 50),
        "coherence_p90": _pct(coh_arr, 90),
        "mass_p5": _pct(mass_arr, 5),
        "mass_p10": _pct(mass_arr, 10),
        "mass_p50": _pct(mass_arr, 50),
        "mass_p90": _pct(mass_arr, 90),
        "pile_metric": args.pile_metric,
        "intruder_rule": args.intruder_rule,
    }
    if float(args.tau_mass) <= 0.0:
        diagnostics["void_note"] = (
            "tau_mass<=0 disables Void: is_void = (mass < tau_mass) is false for all positive masses. "
            "To enable Void, set tau_mass to a positive cutoff (see mass_p5/mass_p10 as calibration hints)."
        )
    if dom_arr.size and float(args.tau_dom) > float(dom_arr.max()) + 1e-9:
        diagnostics["warning"] = (
            f"tau_dom={args.tau_dom} exceeds max observed dominance ({dom_arr.max():.4f}); "
            "intruder bucket will be empty unless you lower tau_dom."
        )

    summary = {
        "dataset": args.dataset,
        "noise_type": (args.noise_type if args.dataset == "cifar10n" else None),
        "eval_split": eval_split_effective,
        **(
            {
                "eval_split_requested": args.eval_split,
                "eval_split_note": eval_split_note,
            }
            if eval_split_note
            else {}
        ),
        "n_eval": int(n),
        "use_dinov2": bool(use_dinov2),
        "checkpoint": str(ckpt_path),
        "layer_name": layer_name,
        "dualda": {"C": float(args.C), "cache_dir": str(cache_dir)},
        "thresholds": {
            "tau_mass": args.tau_mass,
            "tau_signal": args.tau_signal,
            "tau_dom": args.tau_dom,
            "pile_metric": args.pile_metric,
        },
        "counts": counts,
        "fractions": {k: (counts[k] / max(n, 1)) for k in counts},
        "diagnostics": diagnostics,
        "figure_png": "axioms_figure.png" if args.write_png else None,
        "samples_csv": "axioms_samples.csv" if args.write_csv else None,
    }

    with open(save_dir / "axioms_summary.json", "w") as f:
        json.dump(_json_sanitize(summary), f, indent=2, allow_nan=False)

    if args.write_png:
        try:
            png_path = save_dir / "axioms_figure.png"
            x_plot = np.asarray(pscore_acc if args.pile_metric == "absolute_signal" else coh_acc, dtype=np.float64)
            _save_axioms_figure_png(
                png_path,
                counts=counts,
                n_eval=int(n),
                x_metric=x_plot,
                dominance=dom_arr,
                axiom_label=axiom_acc,
                tau_signal=float(args.tau_signal),
                tau_dom=float(args.tau_dom),
                pile_metric=args.pile_metric,
                dataset=args.dataset,
                eval_split=args.eval_split,
            )
        except ImportError:
            print("[dualxda_axioms] matplotlib not installed; skip axioms_figure.png")
        except Exception as e:
            print(f"[dualxda_axioms] Could not write PNG: {e}")

    if args.write_csv:
        import csv

        with open(save_dir / "axioms_samples.csv", "w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=list(rows[0].keys())
                if rows
                else [
                    "sample_id",
                    "target",
                    "mass",
                    "signal",
                    "coherence",
                    "pile_score",
                    "dominance",
                    "dom_idx",
                    "intruder_candidate",
                    "dom_label_conflict",
                    "dom_supports_target",
                    "axiom",
                ],
            )
            w.writeheader()
            for r in rows:
                w.writerow(r)

    print(f"Saved: {save_dir / 'axioms_summary.json'}")
    if args.write_png:
        print(f"Saved: {save_dir / 'axioms_figure.png'}")
    if diagnostics.get("warning"):
        print(f"[dualxda_axioms] {diagnostics['warning']}")
    if n and counts["other"] == n:
        print(
            "[dualxda_axioms] All samples labeled 'other' — check diagnostics in the summary "
            "(dominance_max vs tau_dom; pile_score vs tau_signal)."
        )
    if args.write_csv:
        print(f"Saved: {save_dir / 'axioms_samples.csv'}")


if __name__ == "__main__":
    main()
