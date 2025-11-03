#!/bin/bash

# FINAL PUSH to 78%: Resume from epoch 99 (77.09%) with LR=0.0003
# This is the sweet spot between 0.0005 (too slow) and 0.001 (too high)

echo "Starting FINAL PUSH to 78% with LR=0.0003..."

# Configuration
DATA_PATH="/data/imagenet/imagenet-processed/"
CHECKPOINT="./outputs_resumed_safe/checkpoints/best_model_resumed.pth"  # 77.09% from epoch 99
ADDITIONAL_EPOCHS=40
RESTART_LR=0.0003  # Sweet spot!
BATCH_SIZE=128
NUM_WORKERS=8

# Check if checkpoint exists
if [ ! -f "$CHECKPOINT" ]; then
    echo "❌ Error: Checkpoint not found at $CHECKPOINT"
    echo "Looking for alternative checkpoints..."
    ls -lh outputs_resumed_safe/checkpoints/
    exit 1
fi

echo "═══════════════════════════════════════════════════════════════"
echo "FINAL PUSH CONFIGURATION:"
echo "Starting from: 77.09% (epoch 99)"
echo "Target: >78.0%"
echo "Strategy: LR=0.0003 (sweet spot between 0.0005 and 0.001)"
echo "Epochs: 40 with cosine annealing"
echo "Expected: 78.1-78.4%"
echo "═══════════════════════════════════════════════════════════════"

# Run final push training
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
    --output-dir ./outputs_final_push

echo "✅ Final push training completed!"

