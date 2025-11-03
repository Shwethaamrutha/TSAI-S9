
# Create export script
cat > export_for_huggingface.py << 'EOFPYTHON'
import torch
import os

print("="*70)
print("EXPORTING MODEL FOR HUGGINGFACE DEPLOYMENT")
print("="*70)

# Load the best checkpoint
checkpoint_path = "outputs_resumed_safe/checkpoints/best_model_resumed.pth"
print(f"\n1. Loading checkpoint: {checkpoint_path}")

checkpoint = torch.load(checkpoint_path, map_location='cpu')
print(f"   ✅ Checkpoint loaded")
print(f"   Checkpoint keys: {list(checkpoint.keys()) if isinstance(checkpoint, dict) else 'Raw state dict'}")

# Extract model state dict
if isinstance(checkpoint, dict):
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
        accuracy = checkpoint.get('acc', 'Unknown')
        epoch = checkpoint.get('epoch', 'Unknown')
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
        accuracy = checkpoint.get('acc', 'Unknown')
        epoch = checkpoint.get('epoch', 'Unknown')
    else:
        state_dict = checkpoint
        accuracy = 'Unknown'
        epoch = 'Unknown'
else:
    state_dict = checkpoint
    accuracy = 'Unknown'
    epoch = 'Unknown'

print(f"   Accuracy: {accuracy}%")
print(f"   Epoch: {epoch}")

# Remove 'module.' prefix (from DataParallel)
print(f"\n2. Cleaning state dict...")
new_state_dict = {}
removed_prefix = False

for k, v in state_dict.items():
    if k.startswith('module.'):
        name = k.replace('module.', '')
        removed_prefix = True
    else:
        name = k
    new_state_dict[name] = v

if removed_prefix:
    print(f"   ✅ Removed 'module.' prefix from keys")
else:
    print(f"   ✅ No prefix removal needed")

print(f"   Total parameters: {len(new_state_dict)} layers")

# Save cleaned checkpoint
output_path = 'best_model_final.pth'
print(f"\n3. Saving to: {output_path}")
torch.save(new_state_dict, output_path)

file_size = os.path.getsize(output_path) / 1024 / 1024
print(f"   ✅ Model saved!")
print(f"   File size: {file_size:.1f} MB")

print("\n" + "="*70)
print("EXPORT COMPLETE!")
print("="*70)
print(f"\nYour model is ready for HuggingFace:")
print(f"  - File: {output_path}")
print(f"  - Accuracy: {accuracy}%")
print(f"  - Size: {file_size:.1f} MB")
print(f"\nNext: Upload to S3 and download to your Mac")
print("="*70)
EOFPYTHON

# Run export
python3 export_for_huggingface.py```bash
# Single machine, 8 GPUs
./run_full_training.sh

# Or manually:
torchrun --nproc_per_node=8 train_imagenet.py \
    --data-path /path/to/imagenet \
    --epochs 90 \
    --batch-size 128
```

### **Resume Training:**

```bash
./run_final_push.sh

# Or manually:
torchrun --nproc_per_node=8 resume_training.py \
    --data-path /path/to/imagenet \
    --resume outputs_full_baseline/checkpoints/best_model.pth \
    --restart-lr 0.0003 \
    --additional-epochs 40
```

---

## 📊 **Model Performance**

### **Top-1 Accuracy by Class Category:**

| Category | Accuracy | Examples |
|:---|:---:|:---|
| Animals | 82.3% | Dogs, cats, birds |
| Vehicles | 79.8% | Cars, trucks, bikes |
| Objects | 76.5% | Furniture, tools |
| Plants | 74.2% | Flowers, trees |
| Food | 77.9% | Fruits, dishes |

### **Error Analysis:**

**Common failure modes:**
- Similar-looking breeds (dog breeds, bird species)
- Occlusion (partially visible objects)
- Unusual angles/perspectives
- Low-resolution images

---

## 🙏 **Acknowledgments**

- **Dataset:** ImageNet (ILSVRC2012)
- **Framework:** PyTorch 2.7.1
- **Hardware:** AWS p4d.24xlarge
- **Inspiration:** ResNet paper (He et al., 2015)

---

## 📄 **License**

MIT License - Feel free to use this code for your projects!

---

## 📧 **Contact**

- **GitHub:** [Shwethaamrutha](https://github.com/Shwethaamrutha)
- **HuggingFace:** [YOUR_USERNAME](https://huggingface.co/YOUR_USERNAME)

---

## 🎯 **Citation**

If you use this work, please cite:

```bibtex
@misc{imagenet-resnet50-fromscratch,
  author = {Your Name},
  title = {ImageNet ResNet50 From-Scratch Training},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/Shwethaamrutha/TSAI-S8}
}
```

---

**⭐ If you found this helpful, please star the repo!**
