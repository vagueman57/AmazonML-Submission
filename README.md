# Amazon ML Challenge 2025 – Multimodal Price Prediction


## 🚀 Overview

- **Task:** Predict product prices from **images + text metadata**
- **Modalities:**
  - Product **images** (visual features)
  - Product **titles**, **descriptions**, and other textual attributes
- **Architecture:**
  - **CLIP ViT-L-14** for image feature extraction (768-dimensional embeddings)
  - **CLIP text encoder** for textual embeddings when images unavailable
  - **LightGBM** as the final regression model
- **Objective:** Minimize **Symmetric Mean Absolute Percentage Error (SMAPE)**

---

## 🧠 Model Architecture

### 1. Image Feature Extraction
```python
# CLIP ViT-L-14 for visual features
model = open_clip.create_model_and_transforms('ViT-L-14', pretrained='openai')
features = model.encode_image(images)  # 768-dimensional embeddings
```

### 2. Text Feature Extraction (Fallback)
```python
# CLIP text encoder for missing images
text_features = clip_model.encode_text(tokens)  # 512-dimensional embeddings
# Padded to 768 dimensions for consistency
```

### 3. Regression Model
```python
# LightGBM for final price prediction
model = LGBMRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=128,
    subsample=0.8,
    colsample_bytree=0.8
)
```

---

## 📊 Evaluation Metric – SMAPE
```
SMAPE = (100% / N) × Σ | yᵢ − ŷᵢ |
                    -----------------
                     [(|yᵢ| + |ŷᵢ|) / 2]
```

**Train SMAPE: 29.47%**

The pipeline is optimized to minimize validation SMAPE across diverse product categories.

---

## 🧪 Training Pipeline

### 1. Install Requirements
```bash
pip install torch torchvision open_clip_torch lightgbm scikit-learn pandas numpy pillow tqdm
```

### 2. Download Images
```python
# Parallel image downloading with threading
download_images_parallel(train_df, TRAIN_IMAGES_DIR, 'Train images')
download_images_parallel(test_df, TEST_IMAGES_DIR, 'Test images')
```

### 3. Extract Features
```python
# GPU-accelerated batch processing with CLIP
extractor = FastFeatureExtractor(model_name='clip', device='cuda', batch_size=64)
train_features = extractor.extract_features(train_image_paths)
```

### 4. Train Model
```python
# LightGBM regression with cross-validation
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], eval_metric='l1')
```

### 5. Generate Predictions
```python
# Predict on test set
y_pred = model.predict(X_test)
submission.to_csv('submission.csv', index=False)
```

---

## 🔍 Key Features

### Robust Image Downloading
- **Multiprocessing/Threading** for parallel downloads
- **Automatic retry** with exponential backoff
- **Validation checks** to skip corrupted images
- **Progress tracking** with tqdm

### Efficient Feature Extraction
- **GPU acceleration** with CUDA support
- **Batch processing** (64 images per batch)
- **Memory optimization** with periodic cache clearing
- **10-15x faster** than sequential processing

### Hybrid Feature Strategy
- Primary: **Image features** from CLIP ViT-L-14 (768-dim)
- Fallback: **Text features** from CLIP text encoder (padded to 768-dim)
- Coverage: **99.06% training data**, **57.01% test data**

---

## 📈 Results



| Metric | Value |
|:------:|:-----:|
| **Competition Rank** | **852 / 80,000** |
| **Percentile** | **98.4th** |
| **Train SMAPE** | **29.47%** |
| **Validation MAE** | **14.61** |
| **R² Score** | **0.297** |



---

## 🚧 Potential Improvements

- **Advanced Fusion**: Cross-attention between image and text modalities
- **Feature Engineering**: Category embeddings, price range binning
- **Model Ensemble**: Combine multiple LightGBM models with different seeds
- **Vision Transformers**: Experiment with ViT-H-14 or larger models
- **Text Models**: Add RoBERTa or BERT embeddings for richer text features

---

## 📜 License

This project follows competition rules and is intended for educational purposes.

---

## 🙌 Acknowledgements

- **Amazon ML Challenge 2025** - Competition organizers
- **OpenAI CLIP** - Vision-language model
- **OpenCLIP** - Open-source CLIP implementation
- **LightGBM** - Gradient boosting framework
- **PyTorch** - Deep learning library

---

## 🔗 Key Technologies

- **PyTorch** 2.5.1 + CUDA
- **OpenCLIP** (ViT-L-14)
- **LightGBM** 4.6.0
- **scikit-learn** 1.7.2
- **Pillow** for image processing
- **pandas** for data manipulation

---

**🏆 Achievement: Rank 852 out of 80,000 participants (Top 1.6% / 98.4 percentile)**

This repository contains my solution for the **Amazon ML Challenge 2025**: a **multimodal price prediction model** that combines **image and text features** with **LightGBM** for accurate e-commerce price prediction.


