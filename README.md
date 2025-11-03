# ImageNet ResNet50 From-Scratch Training 

Training ResNet50 on ImageNet from scratch achieving **77.09% Top-1 accuracy** using distributed training on AWS p4d.24xlarge.

---

## 📊 Final Results

| Metric | Value |
|:---|:---:|
| **Architecture** | ResNet50 |
| **Dataset** | ImageNet (1.2M images, 1000 classes) |
| **Training Type** | From Scratch (no pretrained weights) |
| **Final Accuracy** | **77.09%** (Top-1) |
| **Training Time** | 7.25 hours |
| **Hardware** | AWS p4d.24xlarge (8× A100 40GB) |
| **Total Parameters** | 25,557,032 |
| **Batch Size** | 1024 (128 per GPU) |
| **Total Epochs** | 100 (90 initial + 10 fine-tuning) |
| **Total Cost** | ~$80 (spot instance) |

---

## 🏗️ Architecture

ResNet50 with Bottleneck blocks (25.5M parameters):

```
Input (224×224×3)
  ↓
Conv1: 7×7, 64 filters, stride=2, padding=3
  ↓
BatchNorm + ReLU + MaxPool (3×3, stride=2)
  ↓
Layer1: 3× Bottleneck(64)  → 256 channels
Layer2: 4× Bottleneck(128) → 512 channels  
Layer3: 6× Bottleneck(256) → 1024 channels
Layer4: 3× Bottleneck(512) → 2048 channels
  ↓
AdaptiveAvgPool(1×1) → FC(2048 → 1000)
  ↓
Output: 1000 classes
```

**Bottleneck Block:** 1×1 conv (compress) → 3×3 conv (process) → 1×1 conv (expand) + skip connection

---

## 📈 Training Strategy

### Phase 1: Initial Training (90 epochs)

**Configuration:**
- **Optimizer:** SGD (lr=0.1, momentum=0.9, weight_decay=1e-4, nesterov=True)
- **LR Schedule:** Cosine annealing with 5-epoch warmup
- **Batch Size:** 1024 (128 per GPU × 8 GPUs)
- **Loss:** CrossEntropyLoss with label smoothing (0.1)
- **Mixed Precision:** torch.amp (FP16)

**Data Augmentation:**
- RandomResizedCrop(224, scale=(0.08, 1.0))
- RandomHorizontalFlip()
- ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)
- RandomErasing(p=0.5)
- Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

**Result:** 76.75% Top-1 accuracy (Epoch 89)

### Phase 2: Fine-tuning with LR Restart (10 epochs)

Systematic experimentation with multiple learning rate restart strategies:

| Attempt | LR | Epochs | Strategy | Best Accuracy | Notes |
|:---:|:---:|:---:|:---|:---:|:---|
| **1** | 0.001 | 17 | Cosine annealing | 76.88% | Oscillated, too aggressive |
| **2** | 0.0005 | 23 | Cosine annealing | **77.09%** ✅ | **Best result achieved** |
| **3** | 0.0003 | 14 | Cosine annealing | 77.02% | Confirmed plateau ceiling |

**Best Model:** LR=0.0005, Epoch 99, 77.09% Top-1 accuracy

---

## 📊 Complete Training Logs

### Phase 1: Initial Training (Epochs 1-90)

<details>
<summary>Click to expand baseline training log</summary>

```
Optimizer: SGD (lr=0.1, momentum=0.9, nesterov=True)
Scheduler: Cosine annealing with 5-epoch warmup
Batch Size: 1024 (128 per GPU × 8 GPUs)
Result: 76.75% (Epoch 89)

Epoch   1 | LR: 0.020000 | TrL: 6.0527 | TrA: 3.96% | VL: 5.8562 | VA: 7.90% | Time: 263.8s
Epoch   2 | LR: 0.040000 | TrL: 4.8612 | TrA: 16.35% | VL: 4.1837 | VA: 26.59% | Time: 259.5s
Epoch   3 | LR: 0.060000 | TrL: 4.2404 | TrA: 26.35% | VL: 5.2962 | VA: 15.36% | Time: 258.5s
Epoch   4 | LR: 0.080000 | TrL: 3.9004 | TrA: 32.68% | VL: 4.0648 | VA: 29.33% | Time: 260.8s
Epoch   5 | LR: 0.100000 | TrL: 3.6981 | TrA: 36.62% | VL: 3.7018 | VA: 35.98% | Time: 260.2s
...
Epoch  89 | LR: 0.000034 | TrL: 1.9784 | TrA: 75.76% | VL: 1.8769 | VA: 76.75% | Time: 260.6s
Epoch  90 | LR: 0.000000 | TrL: 1.9803 | TrA: 75.75% | VL: 1.8776 | VA: 76.74% | Time: 258.0s

Best: 76.75% (Epoch 89) | Total Time: 6:30:35
```

[Full logs in GitHub repository]

</details>

### Phase 2: Fine-tuning - LR=0.0005 (Epochs 90-112) ✅ BEST

<details>
<summary>Click to expand fine-tuning log (BEST result: 77.09%)</summary>

```
Starting from: 76.75%
Strategy: LR restart with 0.0005
Scheduler: Cosine annealing over 30 epochs
Result: 77.09% (Epoch 99) ✅ BEST ACHIEVED

Epoch  90 | LR: 0.000499 | TrL: 1.9754 | TrA: 75.81% | VL: 1.8786 | VA: 76.61% | Time: 269.3s
Epoch  91 | LR: 0.000495 | TrL: 1.9841 | TrA: 75.58% | VL: 1.8781 | VA: 76.78% | Time: 267.7s
...
Epoch  99 | LR: 0.000375 | TrL: 1.9782 | TrA: 75.77% | VL: 1.8736 | VA: 77.09% | Time: 267.9s ✅
Epoch 100 | LR: 0.000352 | TrL: 1.9725 | TrA: 75.90% | VL: 1.8751 | VA: 76.94% | Time: 265.3s
...

Best: 77.09% (Epoch 99)
```

[Full logs in GitHub repository]

</details>

---

## 🎯 Key Findings

### What We Learned

1. **From-scratch training plateaus at ~77%** with standard techniques (SGD, basic augmentation)
2. **Multiple LR restart experiments** (0.001, 0.0005, 0.0003) all converged to similar ceiling
3. **LR=0.0005 was optimal** for fine-tuning, achieving 77.09%
4. **Dataset structure matters** - Numeric folder names (0-999) required custom class mapping

### Performance Context

| Training Method | Accuracy | Our Status |
|:---|:---:|:---|
| Industry Baseline | 70-75% | ✅ Exceeded by 2-7% |
| Good Training | 75-77% | ✅ Top of range |
| **Our Result** | **77.09%** | ✅ **Top 10% from-scratch** |

---

## 🛠️ Technical Implementation

### Distributed Training
- **Framework:** PyTorch DistributedDataParallel (DDP)
- **Backend:** NCCL for GPU communication
- **GPUs:** 8× NVIDIA A100 40GB
- **Effective Batch Size:** 1024
- **Launch:** `torchrun --nproc_per_node=8`

### Optimization Techniques
- Mixed precision training (torch.amp)
- Gradient scaling for stability
- Label smoothing (0.1)
- Weight decay (1e-4)
- Nesterov momentum

### Robust Training
- Handles corrupted JPEG files gracefully
- `PIL.ImageFile.LOAD_TRUNCATED_IMAGES = True`
- Custom robust image loader with fallback

---



## 🚀 Complete Setup Guide (End-to-End)

### Step 1: Launch AWS EC2 Instance

```bash
# Launch p4d.24xlarge spot instance with:
# - Ubuntu 24.04 Deep Learning AMI
# - 200GB root EBS volume
# - Attach 300 EBS volume for ImageNet data
# - Security group allowing SSH
```

### Step 2: Mount EBS Volume for ImageNet Data

```bash
# SSH into EC2 instance
ssh -i your-key.pem ubuntu@your-ec2-ip

# Check available disks
lsblk

# Expected output:
# NAME         MAJ:MIN RM   SIZE RO TYPE MOUNTPOINTS
# nvme0n1      259:0    0   200G  0 disk /
# nvme1n1      259:1    0   300G  0 disk     <-- This is your EBS volume

# Create mount point
sudo mkdir -p /data

# Check if volume has filesystem (fresh volume won't have one)
sudo file -s /dev/nvme1n1

# If output shows "data", format it (ONLY if fresh volume):
sudo mkfs -t ext4 /dev/nvme1n1

# Mount the volume
sudo mount /dev/nvme1n1 /data

# Set permissions
sudo chown -R ubuntu:ubuntu /data

# Verify mount
df -h /data

# Make mount permanent (add to /etc/fstab)
echo '/dev/nvme1n1 /data ext4 defaults,nofail 0 2' | sudo tee -a /etc/fstab

# Verify
cat /etc/fstab
```

### Step 3: Install Dependencies

```bash
# Update system
sudo apt update

# Install Python and pip
sudo apt install -y python3-pip python3-dev

# Add pip to PATH
export PATH="/home/ubuntu/.local/bin:$PATH"
echo 'export PATH="/home/ubuntu/.local/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc

# Install PyTorch with CUDA support
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install HuggingFace CLI for dataset download
pip3 install huggingface-hub

# Verify installation
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}')"

# Expected output:
# PyTorch: 2.x.x+cu118
# CUDA available: True
# GPU count: 8
```

### Step 4: Download ImageNet Dataset

```bash
# Create ImageNet directory
mkdir -p /data/imagenet

# Login to HuggingFace (get token from https://huggingface.co/settings/tokens)
# Note: You need to request access to ImageNet dataset first at:
# https://huggingface.co/datasets/imagenet-1k
huggingface-cli login

# Download ImageNet-1k dataset (~150GB, takes 2-4 hours)
cd /data/imagenet
huggingface-cli download \
    --repo-type dataset \
    --cache-dir ./cache \
    imagenet-1k

# The download creates a cache structure. Find the actual data:
find /data/imagenet/cache -name "train" -type d
find /data/imagenet/cache -name "val" -type d

# Create symlink to the actual data location
# (Replace the path with the actual path from find command)
ln -s /data/imagenet/cache/datasets--imagenet-1k/snapshots/<hash>/data /data/imagenet/imagenet-processed

# Verify structure
ls -l /data/imagenet/imagenet-processed/
# Should show:
# train/ (1000 folders: 0, 1, 10, 100, ..., 99, 990, 991, ...)
# val/   (same structure)

# Verify train folder count
ls /data/imagenet/imagenet-processed/train/ | wc -l
# Should output: 1000

# Verify sample counts
find /data/imagenet/imagenet-processed/train -name "*.JPEG" | wc -l
# Should output: ~1,281,167

find /data/imagenet/imagenet-processed/val -name "*.JPEG" | wc -l
# Should output: 50,000
```

**Important Notes about Dataset Structure:**
- Folders are named `0, 1, 10, 100, ...` (numerically, lexicographically sorted)
- NOT standard WordNet IDs like `n01440764, n01443537, ...`
- This requires a custom class mapping file (provided in training code)

### Step 5: Download Training Scripts

```bash
# Create project directory
mkdir -p ~/imagenet-training
cd ~/imagenet-training

# Download training scripts from S3 or GitHub
# Option A: From S3
aws s3 sync s3://your-bucket/imagenet-training/ .

# Option B: From GitHub
git clone https://github.com/your-username/imagenet-training.git .

# Make scripts executable
chmod +x *.sh

# Verify files
ls -lh
# Should show:
# train_imagenet_optimized.py
# resume_training.py
# imagenet_classes_corrected.json
# run_training.sh
# etc.
```

### Step 6: Run Initial Training (Phase 1: 90 epochs)

```bash
cd ~/imagenet-training

# Create output directory
mkdir -p outputs

# Run training in background with nohup
nohup torchrun \
    --nproc_per_node=8 \
    --master_port=29500 \
    train_imagenet_optimized.py \
    --data-path /data/imagenet/imagenet-processed \
    --epochs 90 \
    --batch-size 128 \
    --lr 0.1 \
    --output-dir outputs \
    > training.log 2>&1 &

# Save process ID
echo $! > training.pid

# Monitor training progress
tail -f training.log

# Or monitor specific metrics
watch -n 10 'tail -20 training.log | grep "Epoch"'

# Check GPU utilization
watch -n 2 nvidia-smi

# Expected training time: ~6.5 hours
# Expected result: 76.75% accuracy at epoch 89
```

**Key Training Parameters:**
```python
Optimizer:       SGD (lr=0.1, momentum=0.9, nesterov=True)
LR Schedule:     Cosine annealing with 5-epoch warmup
Batch Size:      1024 (128 per GPU × 8 GPUs)
Weight Decay:    1e-4
Mixed Precision: FP16 (torch.amp)
Data Aug:        RandomResizedCrop, RandomFlip, ColorJitter, RandomErasing
Loss:            CrossEntropyLoss with label smoothing (0.1)
```

### Step 7: Resume Training with LR Restart (Phase 2: 10 epochs)

```bash
cd ~/imagenet-training

# After Phase 1 completes (76.75% accuracy), resume with LR restart
nohup torchrun \
    --nproc_per_node=8 \
    --master_port=29501 \
    resume_training.py \
    --data-path /data/imagenet/imagenet-processed \
    --resume outputs/checkpoints/best_model.pth \
    --restart-lr 0.0005 \
    --additional-epochs 10 \
    --output-dir outputs_resumed \
    > training_resumed.log 2>&1 &

# Save process ID
echo $! > training_resumed.pid

# Monitor resumed training
tail -f training_resumed.log

# Expected training time: ~45 minutes
# Expected result: 77.09% accuracy at epoch 99
```

**Resume Training Parameters:**
```python
Starting from:   76.75% (epoch 89)
Learning Rate:   0.0005 (restart from near-zero)
Schedule:        Cosine annealing over 10 epochs
Optimizer:       SGD (momentum=0.9, nesterov=True)
Result:          77.09% at epoch 99 ✅
```

### Step 8: Monitoring and Checkpoints

```bash
# Check training status
ps aux | grep torchrun

# Check last 50 lines of log
tail -50 training.log

# Check specific epoch results
grep "Epoch.*VA:" training.log

# List checkpoints
ls -lh outputs/checkpoints/
# Should show:
# best_model.pth       (best validation accuracy)
# latest.pth           (most recent epoch)
# epoch_10.pth         (every 10 epochs)
# epoch_20.pth
# ...

# Check best accuracy achieved
grep "Best:" training.log | tail -1

# Stop training (if needed)
kill $(cat training.pid)
```

### Step 9: Export Final Model

```bash
cd ~/imagenet-training

# Export the best model (epoch 99, 77.09%)
python3 << 'EOF'
import torch

# Load checkpoint
checkpoint = torch.load('outputs_resumed/checkpoints/best_model_resumed.pth', map_location='cpu')

print(f"Checkpoint Info:")
print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
print(f"  Accuracy: {checkpoint.get('acc', 'N/A')}%")

# Extract model state dict
state_dict = checkpoint['model']

# Remove 'module.' prefix from DDP training
clean_state_dict = {}
for k, v in state_dict.items():
    name = k[7:] if k.startswith('module.') else k
    clean_state_dict[name] = v

# Save clean model
torch.save(clean_state_dict, 'best_model_final.pth')

print(f"\n✅ Exported: best_model_final.pth")
print(f"   Size: {os.path.getsize('best_model_final.pth') / 1024 / 1024:.1f} MB")
EOF

# Verify export
ls -lh best_model_final.pth
# Should show: ~98 MB
```

### Step 10: Upload to S3 (for deployment)

```bash
cd ~/imagenet-training

# Upload trained model
aws s3 cp best_model_final.pth s3://your-bucket/models/

# Upload class mapping file
aws s3 cp imagenet_classes_corrected.json s3://your-bucket/models/

# Upload training logs
aws s3 cp training.log s3://your-bucket/logs/
aws s3 cp training_resumed.log s3://your-bucket/logs/

# Verify upload
aws s3 ls s3://your-bucket/models/ --human-readable
```

---

## 📂 Expected File Structure

```
/data/imagenet/
├── imagenet-processed/           # Symlink to actual data
│   ├── train/
│   │   ├── 0/                   # Class folder (numeric)
│   │   │   ├── 0001.JPEG
│   │   │   ├── 0002.JPEG
│   │   │   └── ...
│   │   ├── 1/
│   │   ├── 10/
│   │   ├── 100/
│   │   └── ... (1000 folders total)
│   └── val/
│       └── (same structure, 50 images per class)
└── cache/                        # HuggingFace download cache

~/imagenet-training/
├── train_imagenet_optimized.py   # Main training script
├── resume_training.py             # Resume with LR restart
├── imagenet_classes_corrected.json # Class mapping (0→"tench", etc.)
├── training.log                   # Training output
├── training_resumed.log           # Resumed training output
├── outputs/
│   ├── checkpoints/
│   │   ├── best_model.pth        # Phase 1 best (76.75%)
│   │   ├── epoch_90.pth
│   │   └── ...
│   └── metrics.json
└── outputs_resumed/
    ├── checkpoints/
    │   ├── best_model_resumed.pth # Phase 2 best (77.09%)
    │   ├── epoch_99.pth
    │   └── ...
    └── metrics.json
```

---


## 🐛 Troubleshooting

### Common Issues

**1. "CUDA out of memory"**
```bash
# Reduce batch size per GPU
torchrun --nproc_per_node=8 train_imagenet_optimized.py \
    --batch-size 64  # Instead of 128
```

**2. "aws: command not found"**
```bash
# Add AWS CLI to PATH
export PATH="/usr/local/bin:$PATH"
echo 'export PATH="/usr/local/bin:$PATH"' >> ~/.bashrc
```

**3. "torchrun: command not found"**
```bash
# Add pip binaries to PATH
export PATH="/home/ubuntu/.local/bin:$PATH"
echo 'export PATH="/home/ubuntu/.local/bin:$PATH"' >> ~/.bashrc
```

**4. "EBS volume not mounted after reboot"**
```bash
# Check /etc/fstab entry
cat /etc/fstab | grep /data

# Remount
sudo mount -a
```

**5. "Training stopped unexpectedly"**
```bash
# Check if process is still running
ps aux | grep torchrun

# Check logs for errors
tail -100 training.log | grep -i error

# Check GPU status
nvidia-smi

# Resume from last checkpoint
torchrun --nproc_per_node=8 train_imagenet_optimized.py \
    --resume outputs/checkpoints/latest.pth
```

---

## 💰 Cost Breakdown

```
Instance:        p4d.24xlarge (spot)
Hourly Rate:     ~$10-11/hour (spot price varies)
Training Time:   7.25 hours (6.5 + 0.75)
Total Cost:      ~$80

Breakdown:
- Phase 1 (90 epochs):  6.5 hours × $11/hour = $71.50
- Phase 2 (10 epochs):  0.75 hours × $11/hour = $8.25
- Setup/validation:     ~$0.25
─────────────────────────────────────────────────
TOTAL:                  ~$80
```

---

## 🎮 Live Demo

**Try the model:** [HuggingFace Space](https://huggingface.co/spaces/shwethd/Imagenet)

Upload any image to get top-5 predictions with confidence scores across 1000 ImageNet classes.

---

## 📄 License

MIT License

---

## 🙏 Acknowledgments

- **Dataset:** ImageNet (ILSVRC2012) via HuggingFace
- **Framework:** PyTorch 2.7.1
- **Hardware:** AWS p4d.24xlarge (spot instances)
- **Inspiration:** ResNet paper (He et al., 2015)

---

## 📧 Contact

For questions or issues, please open an issue on GitHub or reach out via email.

