#!/bin/bash

# Resume ImageNet Training from Epoch 90
# This will load the best checkpoint and continue training

echo "Starting resumed training from epoch 90..."

# Configuration
DATA_PATH="/data/imagenet/imagenet-processed/"
CHECKPOINT="./outputs_full_baseline/checkpoints/best_model.pth"
ADDITIONAL_EPOCHS=25
RESTART_LR=0.001
BATCH_SIZE=128
NUM_WORKERS=8

# Check if checkpoint exists
if [ ! -f "$CHECKPOINT" ]; then
    echo "❌ Error: Checkpoint not found at $CHECKPOINT"
    exit 1
fi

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
    --num-workers $NUM_WORKERS

echo "✅ Resumed training completed!"

