#!/bin/bash

# Full ImageNet Training - Optimized Settings
# Based on validation results
# Target: >78% in 70 epochs

set -e

echo "=========================================="
echo "Full ImageNet Training - OPTIMIZED"
echo "=========================================="
echo "Strategy: Fixed 224px, LR=0.3, 5-epoch warmup"
echo "Instance: p4d.24xlarge (8x A100 GPUs)"
echo "Dataset: Full ImageNet (1000 classes)"
echo "Target: >78% Top-1 accuracy"
echo "Epochs: 70 (vs 90 baseline)"
echo "Time: ~10.5 hours (vs 13.5 hours baseline)"
echo "Cost: ~\$105 (vs \$135 baseline)"
echo "=========================================="

# Configuration
if [ -d "/data/imagenet/imagenet-processed/train" ]; then
    DATA_PATH="/data/imagenet/imagenet-processed"
elif [ -d "/data/imagenet/train" ]; then
    DATA_PATH="/data/imagenet"
else
    echo "❌ Error: ImageNet data not found!"
    exit 1
fi

echo "Using ImageNet data at: $DATA_PATH"
echo ""

# Verify data
if [ ! -d "$DATA_PATH/train" ] || [ ! -d "$DATA_PATH/val" ]; then
    echo "❌ Error: Train/Val directories not found!"
    exit 1
fi

echo "✅ ImageNet data verified"
echo ""

OUTPUT_DIR="./outputs_full_optimized"
NUM_GPUS=8
BATCH_SIZE=128
EPOCHS=70
LR=0.3
WARMUP_EPOCHS=5

mkdir -p $OUTPUT_DIR

# Set environment
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TORCH_CUDNN_BENCHMARK=1

echo "Starting full ImageNet training..."
echo "This will take approximately 10.5 hours"
echo ""
echo "Milestones to watch:"
echo "  Epoch 10: ~30% (if <25%, something wrong)"
echo "  Epoch 30: ~65% (if <60%, may not reach 78%)"
echo "  Epoch 50: ~73% (if >70%, will reach 78%!)"
echo "  Epoch 70: >78% ✅ (TARGET)"
echo ""

# Run training
torchrun \
    --nproc_per_node=$NUM_GPUS \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr="localhost" \
    --master_port=12355 \
    train_imagenet_optimized.py \
    --data-path $DATA_PATH \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --lr $LR \
    --num-workers 8 \
    --warmup-epochs $WARMUP_EPOCHS \
    --output-dir $OUTPUT_DIR

echo ""
echo "=========================================="
echo "Full ImageNet Training Completed!"
echo "=========================================="
echo "Results saved to: $OUTPUT_DIR"
echo "Best model: $OUTPUT_DIR/checkpoints/best_model.pth"
echo "Training log: $OUTPUT_DIR/training_log.txt"
echo "=========================================="

