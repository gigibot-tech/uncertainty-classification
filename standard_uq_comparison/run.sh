#!/bin/bash

# Standard UQ Comparison Experiment Runner
# Assumes venv is already activated

# Get the script's directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
DTAG_ROOT="$( cd "$SCRIPT_DIR/../.." && pwd )"

echo "🔧 Setting up environment..."
echo "📁 DTAG root: $DTAG_ROOT"

# Change to dtag root
cd "$DTAG_ROOT" || exit 1

# Verify torch is installed
python3 -c "import torch; print(f'✓ PyTorch {torch.__version__} found')" || {
    echo "❌ Error: PyTorch not installed"
    echo "Please activate venv and install requirements:"
    echo "  source venv/bin/activate"
    echo "  pip install -r requirements.txt"
    exit 1
}

# Parse arguments
USE_DINOV2=""
CHECKPOINT=""
N_PASSES=50
BATCH_SIZE=128

while [[ $# -gt 0 ]]; do
    case $1 in
        --use_dinov2)
            USE_DINOV2="--use_dinov2"
            shift
            ;;
        --checkpoint)
            CHECKPOINT="--checkpoint $2"
            shift 2
            ;;
        --n_passes)
            N_PASSES="$2"
            shift 2
            ;;
        --batch_size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--use_dinov2] [--checkpoint PATH] [--n_passes N] [--batch_size N]"
            exit 1
            ;;
    esac
done

# Run the experiment
echo ""
echo "🚀 Running Standard UQ Comparison Experiment..."
echo "   Model: $([ -n "$USE_DINOV2" ] && echo "DINOv2" || echo "ResNet18")"
echo "   MC Dropout passes: $N_PASSES"
echo "   Batch size: $BATCH_SIZE"
echo ""

python3 experiments/standard_uq_comparison/run_standard_uq_comparison.py \
    $USE_DINOV2 \
    $CHECKPOINT \
    --n_passes "$N_PASSES" \
    --batch_size "$BATCH_SIZE"

EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo ""
    echo "✅ Experiment completed successfully!"
    echo "📊 Results saved to: experiments/standard_uq_comparison/results/"
else
    echo ""
    echo "❌ Experiment failed with exit code $EXIT_CODE"
fi

exit $EXIT_CODE

# Made with Bob
