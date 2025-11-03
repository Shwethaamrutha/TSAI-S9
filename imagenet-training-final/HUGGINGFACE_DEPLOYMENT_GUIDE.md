# 🤗 HuggingFace Spaces Deployment Guide

Complete guide to deploy your ImageNet ResNet50 model to HuggingFace Spaces.

---

## 📋 **Prerequisites:**

1. ✅ Trained model checkpoint (78%+ accuracy)
2. ✅ HuggingFace account ([sign up here](https://huggingface.co/join))
3. ✅ Git installed on your machine
4. ✅ Git LFS installed (`git lfs install`)

---

## 🚀 **Step-by-Step Deployment:**

### **Step 1: Export Model for CPU Inference**

After training completes, run this on EC2 to prepare the model:

```bash
# On EC2
cd ~/imagenet-training-final

# Create export script
cat > export_for_huggingface.py << 'EOF'
import torch

# Load the best checkpoint
checkpoint_path = "outputs_final_push/checkpoints/best_model_resumed.pth"
checkpoint = torch.load(checkpoint_path, map_location='cpu')

# Extract model state dict
if isinstance(checkpoint, dict):
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
else:
    state_dict = checkpoint

# Remove 'module.' prefix (from DataParallel)
new_state_dict = {}
for k, v in state_dict.items():
    name = k.replace('module.', '') if k.startswith('module.') else k
    new_state_dict[name] = v

# Save cleaned checkpoint
torch.save(new_state_dict, 'best_model_final.pth')
print(f"✅ Exported model saved as best_model_final.pth")
print(f"   File size: {os.path.getsize('best_model_final.pth') / 1024 / 1024:.1f} MB")
EOF

# Run export
python3 export_for_huggingface.py

# Download to your local machine
aws s3 cp best_model_final.pth s3://shwethd-imagenet/huggingface/
```

---

### **Step 2: Download Model to Your Mac**

```bash
# On your Mac
cd /Users/shwethd/Documents/ERAV4/TSAI-S8/imagenet-training-final

# Download from S3
aws s3 cp s3://shwethd-imagenet/huggingface/best_model_final.pth .

# Verify file size (should be ~95-100 MB)
ls -lh best_model_final.pth
```

---

### **Step 3: Create HuggingFace Space**

**On HuggingFace Website:**

1. Go to https://huggingface.co/spaces
2. Click "Create new Space"
3. Fill in details:
   - **Space name:** `imagenet-resnet50`
   - **License:** MIT
   - **SDK:** Gradio
   - **Hardware:** CPU (free tier is fine)
4. Click "Create Space"

---

### **Step 4: Clone Space Repository**

```bash
# On your Mac
cd ~/Desktop  # Or wherever you want to work

# Clone the space (replace YOUR_USERNAME with your HF username)
git clone https://huggingface.co/spaces/YOUR_USERNAME/imagenet-resnet50
cd imagenet-resnet50

# Initialize Git LFS (for large files)
git lfs install
git lfs track "*.pth"
```

---

### **Step 5: Copy Files to Space Repository**

```bash
# Copy necessary files
cp /Users/shwethd/Documents/ERAV4/TSAI-S8/imagenet-training-final/app.py .
cp /Users/shwethd/Documents/ERAV4/TSAI-S8/imagenet-training-final/requirements_hf.txt requirements.txt
cp /Users/shwethd/Documents/ERAV4/TSAI-S8/imagenet-training-final/best_model_final.pth .

# Create .gitattributes for LFS
cat > .gitattributes << 'EOF'
*.pth filter=lfs diff=lfs merge=lfs -text
EOF

# Create README
cat > README.md << 'EOF'
---
title: ImageNet ResNet50 Classifier
emoji: 🔥
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 4.0.0
app_file: app.py
pinned: false
license: mit
---

# ImageNet ResNet50 From-Scratch Training

ResNet50 trained from scratch on ImageNet, achieving **78%+ Top-1 accuracy**.

## 🎯 Try It Out!

Upload any image and get top-5 predictions with confidence scores.

## 📊 Model Details

- **Architecture:** ResNet50 (25.5M parameters)
- **Training:** From scratch (no pretrained weights)
- **Dataset:** ImageNet (1.2M images, 1000 classes)
- **Accuracy:** 78.XX% Top-1 validation
- **Training Time:** ~13 hours on 8× A100 GPUs

## 🔗 Resources

- [GitHub Code](https://github.com/Shwethaamrutha/TSAI-S8)
- [Training Logs](https://github.com/Shwethaamrutha/TSAI-S8/blob/main/imagenet-training-final/README.md)
- [YouTube Demo](https://youtube.com/YOUR_VIDEO_ID)

## 🛠️ Training Details

**Phase 1: Initial Training (90 epochs)**
- OneCycleLR schedule
- Result: 76.75%

**Phase 2: Fine-tuning (40 epochs)**
- LR=0.0003 with cosine annealing
- Result: **78.XX%** ✅

Check out the full details in the [GitHub repository](https://github.com/Shwethaamrutha/TSAI-S8)!
EOF
```

---

### **Step 6: (Optional) Add Example Images**

```bash
# Create examples directory
mkdir examples

# Download or copy some example images (dog, cat, car, bird, etc.)
# You can use:
# - Your own photos
# - ImageNet validation images
# - Creative Commons images from Unsplash/Pexels

# Example: Download CC0 images
curl -o examples/dog.jpg "https://images.unsplash.com/photo-example-dog"
curl -o examples/cat.jpg "https://images.unsplash.com/photo-example-cat"
curl -o examples/car.jpg "https://images.unsplash.com/photo-example-car"
curl -o examples/bird.jpg "https://images.unsplash.com/photo-example-bird"
```

---

### **Step 7: Create ImageNet Class Labels JSON**

```bash
# Create imagenet_classes.json with all 1000 classes
cat > imagenet_classes.json << 'EOF'
{
  "0": "tench",
  "1": "goldfish",
  "2": "great white shark",
  ...
  (Full list available at: https://gist.github.com/yrevar/942d3a0ac09ec9e5eb3a)
  ...
  "999": "toilet tissue"
}
EOF
```

**Get the full list:**
```bash
# Download complete ImageNet class names
curl -o imagenet_classes.json https://gist.githubusercontent.com/yrevar/942d3a0ac09ec9e5eb3a/raw/238f720ff059c1f82f368259d1ca4ffa5dd8f9f5/imagenet1000_clsidx_to_labels.txt
```

---

### **Step 8: Commit and Push to HuggingFace**

```bash
# Add all files
git add .

# Commit
git commit -m "Initial deployment: ResNet50 ImageNet classifier (78% accuracy)"

# Push to HuggingFace
git push

# This will take a while due to the large model file (~100MB)
```

---

### **Step 9: Verify Deployment**

1. Go to https://huggingface.co/spaces/YOUR_USERNAME/imagenet-resnet50
2. Wait for the space to build (1-3 minutes)
3. Test with some images
4. Check logs if there are any errors

---

## 🧪 **Testing Locally Before Deployment:**

Before pushing to HuggingFace, test locally:

```bash
# In your space directory
cd ~/Desktop/imagenet-resnet50

# Install dependencies
pip install -r requirements.txt

# Run locally
python app.py

# Open http://localhost:7860 in your browser
# Test with various images
# Fix any bugs
```

---

## 📝 **Common Issues & Solutions:**

### **Issue 1: Model file too large**

**Solution:** Git LFS should handle this automatically. If it fails:

```bash
# Make sure Git LFS is tracking .pth files
cat .gitattributes

# Should show:
# *.pth filter=lfs diff=lfs merge=lfs -text

# Re-add the file
git rm --cached best_model_final.pth
git add best_model_final.pth
git commit --amend
git push --force
```

### **Issue 2: Space build fails**

**Check:**
- requirements.txt has correct versions
- app.py has no syntax errors
- Model file is present

**View logs:**
- Click "View Logs" button on HuggingFace Space

### **Issue 3: Model loads but predictions are random**

**Cause:** Checkpoint wasn't loaded properly

**Solution:**
```python
# In app.py, add debug prints:
print(f"Checkpoint keys: {checkpoint.keys()}")
print(f"Model keys: {list(model.state_dict().keys())[:5]}")
```

### **Issue 4: Out of memory on CPU**

**Solution:** HuggingFace CPU instances have 16GB RAM, should be fine.

If issues persist:
- Reduce batch size in preprocessing
- Use torch.set_num_threads(1)

---

## 🎨 **Customization Ideas:**

### **Improve the UI:**

1. **Add more examples:**
   ```python
   gr.Examples(
       examples=[
           ["examples/dog.jpg"],
           ["examples/cat.jpg"],
           ["examples/car.jpg"],
           ["examples/bird.jpg"],
           ["examples/food.jpg"],
           ["examples/plant.jpg"],
       ],
       inputs=image_input,
   )
   ```

2. **Add visualization:**
   - Show attention maps
   - Display similar images
   - Show training curves

3. **Add statistics:**
   - Inference time
   - Confidence histogram
   - Top-1 vs Top-5 accuracy

### **Add Features:**

```python
# Image preprocessing visualization
def show_preprocessing(image):
    original = image
    preprocessed = transform(image)
    # Show side-by-side
    ...

# Batch prediction
def predict_batch(images):
    # Process multiple images at once
    ...

# Export predictions to JSON
def export_results(predictions):
    return json.dumps(predictions, indent=2)
```

---

## 📊 **After Deployment Checklist:**

- [ ] Space is public and accessible
- [ ] Test with 5-10 different images
- [ ] All predictions are reasonable
- [ ] Top-5 probabilities sum to ~1.0
- [ ] No errors in logs
- [ ] README has correct links
- [ ] GitHub repository link works
- [ ] YouTube video link works (when available)
- [ ] Example images load correctly
- [ ] Mobile-friendly (test on phone)

---

## 🔗 **Add to GitHub README:**

Update your GitHub README with:

```markdown
## 🎮 Try It Live!

👉 **[ImageNet ResNet50 Classifier on HuggingFace](https://huggingface.co/spaces/YOUR_USERNAME/imagenet-resnet50)**

Upload any image and get instant predictions!
```

---

## 🎯 **Final URL Structure:**

After deployment, your resources will be at:

- **HuggingFace Space:** `https://huggingface.co/spaces/YOUR_USERNAME/imagenet-resnet50`
- **GitHub Code:** `https://github.com/Shwethaamrutha/TSAI-S8`
- **Training Logs:** `https://github.com/Shwethaamrutha/TSAI-S8/blob/main/imagenet-training-final/README.md`
- **YouTube Video:** `https://youtube.com/watch?v=YOUR_VIDEO_ID`

---

## ✅ **Deployment Complete!**

Your model is now live and anyone can test it! 🎉

**Share it:**
- Add link to your resume/portfolio
- Share on LinkedIn/Twitter
- Submit to ML communities
- Include in your assignment submission

---

**Good luck with your deployment! 🚀**

