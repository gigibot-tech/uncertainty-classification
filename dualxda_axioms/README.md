# DualXDA τ-axioms triage

Run DualDA (sparse SVM surrogate on penultimate features) on the **training set**, then score eval samples with **mass / coherence / dominance** and bucket them into **Void / Pile / Intruder / other** using thesis-style thresholds.

## Prerequisites

- Repo root: `GigiApps/dtag` (run commands from here).
- Python venv with project deps (`matplotlib`, `torch`, `dualxda`, …).
- A trained checkpoint, e.g. `./checkpoints/best.pth` (or set `DTAG_CHECKPOINT`).
- CIFAR data under `./data/cifar10` (or CIFAR-10N layout as in the loader).

## Jupyter demo (τ helpers, no path hacks)

- [`cifar_dualda_tau_axioms_demo.ipynb`](./cifar_dualda_tau_axioms_demo.ipynb) — run Jupyter **from `GigiApps/dtag`**: synthetic `compute_triage` + `print_dualxda_batch_debug`, optional subprocess calling this script with `--debug_axiom_print`.

## Recommended command (defaults: JSON + PNG + CSV)

PNG and per-sample CSV are **on by default**. You only need flags for checkpoint, dataset, eval split, and sample cap:

```bash
cd ~/Desktop/GigiApps/dtag

/Users/andrearachetta/Desktop/venv/bin/python experiments/dualxda_axioms/run_dualxda_axioms.py \
  --checkpoint checkpoints/best.pth \
  --dataset cifar10 \
  --eval_split test \
  --max_test_samples 200
```

**You do not need** `--write_csv` / `--write-csv` for CSV anymore (it is default **on**).  
Use **`--no-write-csv`** or **`--no-write-png`** if you want to skip those artifacts.

**Debug (first batch):** **`--debug_axiom_print N`** prints mass, coherence, dominance, axiom label, and top-**K** positive/negative training attributions per sample (`K` = **`--debug_axiom_topk`**, default 5). Example: `--debug_axiom_print 3`.

Architecture (**ResNet vs DINOv2**) is inferred from the checkpoint unless you pass **`--use_dinov2`**.

## Outputs (under `--save_dir`, default `results/dualxda_axioms/`)

| File | Description |
|------|-------------|
| `axioms_summary.json` | Counts, fractions, thresholds used, diagnostics (dominance/coherence percentiles), paths to PNG/CSV if written |
| `axioms_figure.png` | Bar chart of axiom counts + scatter (pile metric vs dominance) with τ lines |
| `axioms_samples.csv` | One row per eval sample (up to `--max_test_samples`) |

DualDA caches live under `--cache_dir` (default `cache/dualxda/...`); first run can be slow.

## Main knobs

| Flag | Default | Role |
|------|---------|------|
| `--tau_signal` | `0.04` | **Pile** upper bound on **coherence** `|ΣT| / Σ|T|` (if `--pile_metric coherence`) |
| `--tau_dom` | `0.13` | **Intruder** needs **non-pile** and **dominance** `max|T|/Σ|T| ≥ τ_dom` |
| `--tau_mass` | `0` | **Void** if `mass < τ_mass`; `0` disables void (mass rarely tiny with full-train DualDA) |
| `--pile_metric` | `coherence` | `coherence` (scale-free) vs `absolute_signal` (`|ΣT|` vs `τ_signal`) |
| `--intruder_rule` | `structural` | `structural` = axiom-style intruder; `inverse_mirror` tightens with label conflict + dom sign |

**Calibration:** With attributions over the **full training set**, dominance is usually **well below 0.8**. Use `diagnostics` in the JSON (and the PNG) to set `τ_dom`. If **coherence_p90 ≪ τ_signal**, almost everything becomes **pile**—lower **`τ_signal`** to separate regimes.

### Void and `tau_mass`

- **Default `tau_mass = 0` is intentional:** the Void rule is `mass < tau_mass`. DualDA **mass** \(=\sum_i |T_i|\) is **≥ 0**, so **`mass < 0` is never true** → **Void count stays 0**. That is **OK** if you only care about Pile / Intruder / other.
- To **actually use Void**, set **`--tau_mass`** to a **positive** cutoff on the same mass scale as in `axioms_samples.csv`. Use JSON **`diagnostics.mass_p5` / `mass_p10`** (and `void_note` when `tau_mass≤0`) as starting points, e.g. “void = bottom ~5% mass” → try `tau_mass ≈ mass_p5`. Re-run and check Void isn’t trivially everything/nothing.

### Relating to AURC (risk–coverage)

**DualXDA axioms** and **AURC** answer different questions:

| Piece | What it measures |
|--------|-------------------|
| **τ-axioms** | Geometry of **training-point attributions** (mass / coherence / dominance) → buckets void / pile / intruder / other. |
| **AURC** (`experiments/risk_coverage/run_aurc.py`) | Quality of a **rejection ranking** (e.g. MC entropy, surgical score): area under risk–coverage when you defer in that order. |

They **do not** need to match, but you **should** compare for the thesis:

1. **Stratify AURC / error by axiom**  
   On the **same eval run** (same checkpoint, same order, same `max_test_samples`), compute accuracy or selective risk **within each `axiom` bucket** from `axioms_samples.csv`. Hypothesis example: **intruder** / **other** may carry different error rates than **pile**.

2. **Same ranking, different stories**  
   Run baseline AURC with your usual score (`run_aurc.py`). Separately, check whether **high mass / low coherence** aligns with **early rejections** in that ranking (correlation / overlay plots). `run_aurc.py` already supports an optional **triage overlay** for **SurgicalScore** (`--write_triage_overlay`); a DualXDA overlay would be analogous future work.

3. **Policy experiments (optional)**  
   Define a hybrid deferral order (e.g. reject **void** first, then by MC entropy). That changes the curve and AURC—worth reporting as an **ablation**, not as “the” AURC definition.

**Practical:** `run_aurc.py` writes **curve-level** `risk_coverage_*.csv` (coverage vs risk per method), not per-sample scores. For **axiom × error** tables, use `axioms_samples.csv` plus predictions on the **same** eval indices (same `eval_split`, `max_test_samples`, `shuffle=False`), then group by `axiom`. Comparing **AURC** across buckets needs either separate runs on filtered subsets or a small joint export script (future work).

## CIFAR-10N example

```bash
/Users/andrearachetta/Desktop/venv/bin/python experiments/dualxda_axioms/run_dualxda_axioms.py \
  --checkpoint checkpoints/best.pth \
  --dataset cifar10n \
  --noise_type worse_label \
  --eval_split train_noisy_subset \
  --max_test_samples 500
```

## Implementation notes

- Triage logic: `src/triage/dualxda_axioms.py` (`DualXDATracer`, `AxiomThresholds`).
- Script: `experiments/dualxda_axioms/run_dualxda_axioms.py`.

## Troubleshooting

- **`zsh: command not found: --checkpoint`** — broken line continuation; ensure each line ends with `\` except the last.
- **`train_noisy_subset` empty** — if **`CIFAR-10_human.pt`** is missing, the noisy index list is empty; the script **falls back to `train_all`** with a console warning so the run still completes. For true noisy-only eval, install the human labels or pass **`--eval_split train_all`** explicitly.
- **All `other`** — thresholds incompatible with observed scales; see `diagnostics.warning` in JSON and lower `τ_dom` / fix `τ_signal`.
- **`dualxda` import** — install the package or keep the local `dualxda-pip` path fallback described in `dualxda_axioms.py`.
