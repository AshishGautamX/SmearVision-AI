# SmearVision AI

**Binary Classification of Myeloma vs Normal Plasma Cells from Blood Smear Microscopy Images**

A deep learning pipeline for automated detection of multiple myeloma from peripheral blood smear morphology analysis. This project implements an ensemble of state-of-the-art CNN architectures optimized for medical imaging.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Project Structure](#project-structure)
- [Citation](#citation)
- [License](#license)

---

## Overview

Multiple myeloma is a hematological malignancy affecting plasma cells. Early and accurate detection is crucial for patient outcomes. SmearVision AI automates the classification of plasma cells from blood smear images into:

- **Myeloma (Diseased)**: Abnormal plasma cells indicating multiple myeloma
- **Normal**: Healthy plasma cells

The system leverages patient-level diagnosis information to properly label individual cell images, ensuring no data leakage between training and test sets.

---

## Features

- **Patient-Aware Data Splitting**: Ensures cells from the same patient stay in the same split
- **Stain Normalization**: LAB color space normalization for consistent image preprocessing
- **Multiple Architectures**: ResNet50, EfficientNet-B2, DenseNet121, Vision Transformer (ViT)
- **Ensemble Prediction**: Probability averaging across all trained models
- **Hyperparameter Optimization**: Optuna-based automated tuning
- **Early Stopping**: Prevents overfitting with patience-based training
- **Medical Metrics**: Sensitivity, specificity, AUC-ROC for clinical relevance

---

## Dataset

This project uses the **PCMMD (Plasma Cell Multiple Myeloma Dataset)** containing:

- **1,615 plasma cell images** from blood smear microscopy
- **10 patients**: 5 diseased (myeloma) + 5 normal
- Images are segmented individual plasma cells

### Data Split (70/15/15)

| Split | Myeloma | Normal | Total |
|-------|---------|--------|-------|
| Train | 865 | 265 | 1,130 |
| Val | 185 | 56 | 241 |
| Test | 186 | 58 | 244 |

> **Note**: Dataset is not included in this repository. Please obtain the PCMMD dataset separately and update paths in the configuration.

---

## Model Architecture

### Individual Models

| Model | Description |
|-------|-------------|
| ResNet50 | Strong baseline with skip connections |
| EfficientNet-B2 | Efficient compound scaling |
| DenseNet121 | Dense connections for fine-grained features |
| ViT-Base | Vision Transformer for global context |

### Ensemble Strategy

All models contribute equally through probability averaging:

```
P(myeloma) = (P_resnet + P_efficientnet + P_densenet + P_vit) / 4
```

---

## Installation

### Requirements

- Python 3.8+
- PyTorch 1.12+
- CUDA 11.x (recommended for GPU training)

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/SmearVision-AI.git
cd SmearVision-AI

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Training (Google Colab)

1. Upload `notebooks/smear_vision_training.py` to Google Colab
2. Enable GPU runtime (Runtime > Change runtime type > GPU)
3. Update the data paths in the configuration section
4. Run all cells

### Training (Local)

```bash
python src/train.py --config configs/default.yaml
```

### Inference

```python
from src.inference import MorphologyPredictor

# Initialize predictor with trained models
model_paths = {
    'resnet50': 'models/resnet50_final.pth',
    'efficientnet_b2': 'models/efficientnet_b2_final.pth',
    'densenet121': 'models/densenet121_final.pth',
    'vit_base': 'models/vit_base_final.pth'
}

predictor = MorphologyPredictor(model_paths)

# Single image prediction
result = predictor.predict('path/to/blood_smear.jpg')
print(f"Myeloma Probability: {result['myeloma_probability']:.3f}")
print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.3f}")
```

---

## Results

### Performance Metrics (Test Set)

| Model | Accuracy | Precision | Recall | F1 Score | AUC-ROC |
|-------|----------|-----------|--------|----------|---------|
| ResNet50 | 0.762 | 0.762 | 1.000 | 0.865 | 0.450 |
| EfficientNet-B2 | 0.766 | 0.765 | 1.000 | 0.867 | 0.327 |
| DenseNet121 | 0.754 | 0.763 | 0.984 | 0.859 | 0.422 |
| ViT-Base | 0.762 | 0.762 | 1.000 | 0.865 | 0.536 |
| **Ensemble** | 0.762 | 0.762 | 1.000 | 0.865 | 0.356 |

### Best Individual Model: EfficientNet-B2

---

## Project Structure

```
SmearVision-AI/
|-- README.md
|-- LICENSE
|-- requirements.txt
|-- .gitignore
|-- notebooks/
|   |-- smear_vision_training.py     # Main training script (Colab-ready)
|-- src/
|   |-- __init__.py
|   |-- inference.py                  # Inference API
|   |-- dataset.py                    # Dataset classes
|   |-- models.py                     # Model architectures
|   |-- transforms.py                 # Data augmentation
|   |-- train.py                      # Training script
|   |-- utils.py                      # Utility functions
|-- configs/
|   |-- default.yaml                  # Default configuration
```

---

## Future Work

- [ ] Implement Grad-CAM visualization for model interpretability
- [ ] Develop web-based inference interface
- [ ] Add support for batch processing
- [ ] Create Docker container for deployment

---

## Citation

If you use this code in your research, please cite:

```bibtex
@software{smearvision2024,
  title = {SmearVision AI: Deep Learning for Myeloma Detection from Blood Smears},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/SmearVision-AI}
}
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- PCMMD Dataset creators
- PyTorch and timm library developers
- Medical imaging research community
