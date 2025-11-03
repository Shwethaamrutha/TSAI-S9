#!/bin/bash

# BACKUP PLAN: Ultra-Safe Resume Training with LR=0.0005
# Use this if LR=0.001 shows warning signs in first 3-5 epochs

echo "Starting ULTRA-SAFE resumed training with LR=0.0005..."

# Configuration
DATA_PATH="/data/imagenet/imagenet-processed/"
CHECKPOINT="./outputs_full_baseline/checkpoints/best_model.pth"
ADDITIONAL_EPOCHS=30
RESTART_LR=0.0005  # Ultra-safe!
BATCH_SIZE=128
NUM_WORKERS=8

# Check if checkpoint exists
if [ ! -f "$CHECKPOINT" ]; then
    echo "❌ Error: Checkpoint not found at $CHECKPOINT"
    exit 1
fi

echo "⚠️  ULTRA-SAFE MODE: Using LR=0.0005"
echo "This will be slower but virtually zero risk of catastrophic forgetting"

# Run resumed training with torchrun
torchrun \
    --nproc_per_node=8 \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=localhost \
    --master_port=29500 \
    resume_training.py \
    --data-path $DATA_PATH \
    --resume $CHECKPOINT \
    --additional-epochs $ADDITIONAL_EPOCHS \
    --restart-lr $RESTART_LR \
    --batch-size $BATCH_SIZE \
    --num-workers $NUM_WORKERS \
    --output-dir ./outputs_resumed_safe

echo "✅ Ultra-safe resumed training completed!"

