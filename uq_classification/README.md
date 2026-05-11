
# Professional ML Research Pipeline for Uncertainty Classification

A **Gold Standard** 3-layer architecture with graceful degradation for uncertainty quantification research.

## 🎯 Architecture Overview

This pipeline implements a professional ML research workflow that works **with OR without** external dependencies:

```
┌─────────────────────────────────────────────────────────────┐
│  Layer 0: Data Management (slingpy - OPTIONAL)              │
│  • Nested cross-validation                                  │
│  • Complex data splits                                      │
│  • Falls back to: Built-in split logic                     │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 1: Experiment Management (py-experimenter - OPTIONAL)│
│  • MySQL-backed experiment tracking                         │
│  • Parameter grid search                                    │
│  • Falls back to: YAML + JSON files                        │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 2: Model Training (PyTorch Lightning - REQUIRED*)    │
│  • Automatic GPU/multi-GPU support                          │
│  • Built-in checkpointing & early stopping                  │
│  • Falls back to: Manual training loop                     │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 3: Tracking (MLflow - OPTIONAL)                      │
│  • Experiment comparison & model registry                   │
│  • Falls back to: TensorBoard → CSV → JSON                 │
└─────────────────────────────────────────────────────────────┘
```

**\*Required but has fallback** - The pipeline works without Lightning, just with more code and fewer features.

## 🚀 Quick Start

### Minimal Setup (Core Only)

```bash
# Install core dependencies
pip install torch torchvision numpy pyyaml

# Run with fallbacks
python run_fast_uncertainty_classification_v2.py --config config.yaml
```

### Recommended Setup (With Lightning)

```bash
# Install core + Lightning
pip install torch torchvision numpy pyyaml pytorch-lightning

# Run with automatic GPU support
python run_fast_uncertainty_classification_v2.py --config config.yaml
```

### Full Setup (All Features)

```bash
# Install all dependencies
pip install -r uq_classification/requirements.txt

# Run with all features
python run_fast_uncertainty_classification_v2.py \
    --config config.yaml \
    --mlflow_uri http://localhost:5000 \
    --database_url mysql://user:pass@localhost/experiments
```

## 📦 Dependencies

### Core (Required)
- `torch>=2.0.0` - Deep learning framework
- `torchvision>=0.15.0` - Vision utilities
- `numpy>=1.24.0` - Numerical computing
- `pyyaml>=6.0` - Configuration files

### Layer 2: PyTorch Lightning (Highly Recommended)
```bash
pip install pytorch-lightning
```

**Benefits:**
- ✅ Automatic GPU/multi-GPU support
- ✅ Built-in checkpointing and early stopping
- ✅ ~100 lines of boilerplate eliminated
- ✅ Cleaner, more maintainable code

**Without Lightning:**
- ⚠️ Manual training loop (slower, more code)
- ⚠️ Manual device management
- ⚠️ Manual checkpointing

### Layer 3: Experiment Tracking (Optional)

#### MLflow (Best for Research)
```bash
pip install mlflow
```

**Benefits:**
- Compare multiple experiments side-by-side
- Track hyperparameters and metrics automatically
- Model versioning and registry
- Artifact storage (models, plots, data)

**Setup:**
```bash
# Start MLflow server
mlflow server --host 0.0.0.0 --port 5000

# Or use file-based tracking
python run_fast_uncertainty_classification_v2.py \
    --mlflow_uri file:./mlruns
```

#### TensorBoard (Good for Visualization)
```bash
pip install tensorboard
```

**View logs:**
```bash
tensorboard --logdir results/logs
```

### Layer 1: Experiment Management (Optional)

#### py-experimenter (For Parameter Grids)
```bash
pip install py-experimenter mysql-connector-python
```

**Benefits:**
- Centralized experiment tracking across machines
- Automatic parameter grid search
- Result aggregation and comparison
- Experiment status tracking (running/done/error)
- Resume interrupted experiments

**Setup MySQL:**
```bash
# Using Docker
docker run -d --name mysql-experiments \
  -e MYSQL_ROOT_PASSWORD=password \
  -e MYSQL_DATABASE=experiments \
  -p 3306:3306 mysql:8.0
```

**Without py-experimenter:**
- ⚠️ Uses YAML + JSON files (still works fine)

## 📁 Project Structure

```
uq_classification/
├── __init__.py                 # Package exports
├── lightning_module.py         # Layer 2: Lightning training
├── data_module.py              # Layer 2: Lightning data loading
├── tracking.py                 # Layer 3: MLflow/TensorBoard/CSV
├── experiment_manager.py       # Layer 1: py-experimenter wrapper
├── models.py                   # Neural network architectures
├── data_loader.py              # Data loading and feature extraction
├── attribution_signals.py      # Attribution-based signals
├── evaluation.py               # Metrics and evaluation
├── utils.py                    # Helper functions
├── requirements.txt            # All dependencies
└── README.md                   # This file

experiments/
├── run_fast_uncertainty_classification_v2.py  # New professional pipeline
├── run_fast_uncertainty_classification.py     # Original script
└── configs/
    └── fast_uq_classification.yaml            # Configuration file
```

## 🔧 Configuration

The pipeline uses YAML configuration files:

```yaml
# config.yaml
seed: 42
device: auto  # auto/cpu/cuda/mps

data:
  noise_type: aggre_label
  under_supported_classes: "3,5"
  under_train_per_class: 50
  regular_train_per_class: 300
  eval_per_group: 600

model:
  dinov2_model: small  # small/base/large/giant
  hidden_dim: 256
  dropout: 0.2

training:
  epochs: 12
  learning_rate: 0.001
  weight_decay: 0.0001
  train_batch_size: 256
  feature_batch_size: 64

evaluation:
  mc_passes: 20
  top_k: 10

paths:
  cifar10n_root: ./data/cifar10n
  feature_cache_dir: ./cache/features
  results_base_dir: ./results

# Optional: Tracking configuration
tracking:
  mlflow_tracking_uri: http://localhost:5000
  # or file-based: file:./mlruns

# Optional: py-experimenter configuration
experiment_management:
  database_url: mysql://user:pass@localhost/experiments
```

## 💻 Usage Examples

### Basic Usage

```bash
# Run with default config
python run_fast_uncertainty_classification_v2.py

# Run with custom config
python run_fast_uncertainty_classification_v2.py --config my_config.yaml

# Override seed and device
python run_fast_uncertainty_classification_v2.py --seed 123 --device cuda
```

### With MLflow Tracking

```bash
# Start MLflow server (in separate terminal)
mlflow server --host 0.0.0.0 --port 5000

# Run experiment with tracking
python run_fast_uncertainty_classification_v2.py \
    --config config.yaml \
    --mlflow_uri http://localhost:5000

# View results
mlflow ui --backend-store-uri http://localhost:5000
```

### With py-experimenter

```bash
# Run with database tracking
python run_fast_uncertainty_classification_v2.py \
    --config config.yaml \
    --database_url mysql://user:pass@localhost/experiments
```

### Get Help

```bash
# Show tracking setup instructions
python run_fast_uncertainty_classification_v2.py --show_tracking_help

# Show py-experimenter setup instructions
python run_fast_uncertainty_classification_v2.py --show_experimenter_help
```

## 🎓 Key Features

### 1. Graceful Degradation

The pipeline automatically detects available dependencies and falls back gracefully:

```python
✅ CORE (Required):
   • PyTorch, torchvision, numpy, pyyaml

✅ Layer 2: PyTorch Lightning (INSTALLED)
   • Automatic GPU/multi-GPU support
   • Built-in checkpointing and early stopping
   • ~100 lines of boilerplate eliminated

⚠️  Layer 3: MLflow (NOT INSTALLED)
   • Will use TensorBoard or CSV fallback
   • Install: pip install mlflow

⚠️  Layer 1: py-experimenter (NOT INSTALLED)
   • Will use YAML + JSON fallback
   • Install: pip install py-experimenter mysql-connector-python
```

### 2. Automatic GPU Support

With Lightning, GPU support is automatic:

```python
# Automatically uses GPU if available
trainer = pl.Trainer(
    max_epochs=12,
    accelerator='auto',  # Detects GPU/CPU
    devices=1,
)
```

### 3. Built-in Checkpointing

```python
# Automatic model checkpointing
callbacks = [
    ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename='best-{epoch:02d}-{val_loss:.4f}',
        monitor='val_loss',
        mode='min',
        save_top_k=1,
    ),
    EarlyStopping(
        monitor='val_loss',
        patience=5,
        mode='min',
    ),
]
```

### 4. Unified Logging

```python
# Logs automatically go to all configured loggers
self.log('train_loss', loss, on_epoch=True, prog_bar=True)
self.log('train_acc', acc, on_epoch=True, prog_bar=True)
```

## 📊 Output

The pipeline generates:

1. **per_sample_signals.csv** - Per-sample uncertainty signals
2. **summary.json** - Structured experiment results
3. **summary.md** - Human-readable results
4. **checkpoints/** - Model checkpoints (with Lightning)
5. **logs/** - Training logs (MLflow/TensorBoard/CSV)

## 🔬 Research Benefits

### Code Reduction

- **Manual training loop:** ~100 lines → **Lightning:** ~20 lines
- **Manual logging:** ~50 lines → **Automatic:** 0 lines
- **Manual GPU handling:** ~30 lines → **Automatic:** 0 lines

**Total:** ~180 lines eliminated per experiment!

### Reproducibility

- Automatic hyperparameter logging
- Deterministic training with seed control
- Experiment versioning and comparison

### Scalability

- Easy multi-GPU training (just change `devices=N`)
- Distributed training support
- Cloud deployment ready

## 🐛 Troubleshooting

### "PyTorch Lightning not found"

```bash
pip install pytorch-lightning
```

Or run without Lightning (uses fallback):
```bash
python run_fast_uncertainty_classification_v2.py --config config.yaml
```

### "MLflow connection failed"

Check if MLflow server is running:
```bash
mlflow server --host 0.0.0.0 --port 5000
```

Or use file-based tracking:
```bash
python run_fast_uncertainty_classification_v2.py \
    --mlflow_uri file:./mlruns
```

### "MySQL connection failed"

Check if MySQL is running:
```bash
docker ps | grep mysql-experiments
```

Or run without database (uses YAML + JSON):
```bash
python run_fast_uncertainty_classification_v2.py --config config.yaml
```

## 📚 Further Reading

- [PyTorch Lightning Docs](https://lightning.ai/docs/pytorch/stable/)
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [py-experimenter Docs](https://py-experimenter.readthedocs.io/)
- [GeneDisco (slingpy example)](https://github.com/genedisco/genedisco)

## 🤝 Contributing

This pipeline is designed to be:
- **Modular:** Each layer is independent
- **Extensible:** Easy to add new features
- **Maintainable:** Clear separation of concerns
- **Production-ready:** Fault-tolerant with graceful degradation

## 📝 License

Same as parent project.

---

**Made with Bob** 🤖
