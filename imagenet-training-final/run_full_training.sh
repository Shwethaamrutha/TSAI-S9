#!/bin/bash

# Full ImageNet Training Script - From Scratch
# Purpose: Achieve >78% Top-1 accuracy
# Instance: p4d.24xlarge spot ($10/hour)
# Time: ~12-15 hours
# Cost: ~$120-150

set -e

echo "=========================================="
echo "Full ImageNet Training - From Scratch"
echo "=========================================="
echo "Instance: p4d.24xlarge (8x A100 GPUs)"
echo "Dataset: Full ImageNet (1000 classes)"
echo "Target: >78% Top-1 accuracy"
echo "Time: ~12-15 hours"
echo "Cost: ~\$120-150"
echo "=========================================="

# Configuration
# Check for ImageNet data in multiple possible locations
if [ -d "/data/imagenet/imagenet-processed/train" ]; then
    DATA_PATH="/data/imagenet/imagenet-processed"
elif [ -d "/data/imagenet/train" ]; then
    DATA_PATH="/data/imagenet"
elif [ -d "/data/imagenet/ILSVRC2012/train" ]; then
    DATA_PATH="/data/imagenet/ILSVRC2012"
else
    echo "❌ Error: ImageNet data not found!"
    echo "Please check /data/imagenet structure"
    exit 1
fi

echo "Using ImageNet data at: $DATA_PATH"
OUTPUT_DIR="./outputs_full"
NUM_GPUS=8
BATCH_SIZE=128
EPOCHS=90
LR=0.1

# Check if ImageNet data exists
if [ ! -d "$DATA_PATH/train" ]; then
    echo "❌ Error: ImageNet data not found at $DATA_PATH"
    echo "Please mount ImageNet data before running this script"
    exit 1
fi

echo "✅ ImageNet data found"
echo ""

# Create output directory
mkdir -p $OUTPUT_DIR

# Set environment variables for optimization
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NCCL_DEBUG=WARN
export TORCH_CUDNN_BENCHMARK=1
export OMP_NUM_THREADS=8

echo "Starting full ImageNet training..."
echo "This will take approximately 12-15 hours"
echo ""

# Run training with torchrun (new distributed launcher)
torchrun \
    --nproc_per_node=$NUM_GPUS \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr="localhost" \
    --master_port=12355 \
    train_imagenet.py \
    --data-path $DATA_PATH \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --lr $LR \
    --num-workers 8 \
    --output-dir $OUTPUT_DIR

echo ""
echo "=========================================="
echo "Full ImageNet Training Completed!"
echo "=========================================="
echo "Results saved to: $OUTPUT_DIR"
echo "Check training_log.txt for details"
echo "Best model: $OUTPUT_DIR/checkpoints/best_model.pth"
echo "=========================================="

