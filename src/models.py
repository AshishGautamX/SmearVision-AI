# ===============================================================
# SmearVision AI - Model Architectures
# ===============================================================
# Purpose: Build model architectures for blood smear classification
# ===============================================================

import torch.nn as nn
from torchvision import models
import timm
from typing import Optional


def build_model(
    name: str, 
    num_classes: int = 2, 
    pretrained: bool = True
) -> nn.Module:
    """
    Build a model architecture with proper initialization for medical imaging.
    
    Args:
        name: Model architecture name. One of:
              'resnet50', 'efficientnet_b2', 'densenet121', 'vit_base'
        num_classes: Number of output classes (default 2 for binary)
        pretrained: Whether to use ImageNet pretrained weights
        
    Returns:
        PyTorch model ready for training
        
    Raises:
        ValueError: If unknown model name is provided
    """
    if name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        m = models.resnet50(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        
    elif name == "efficientnet_b2":
        weights = models.EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.efficientnet_b2(weights=weights)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        
    elif name == "densenet121":
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.densenet121(weights=weights)
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
        
    elif name == "vit_base":
        m = timm.create_model(
            "vit_base_patch16_224", 
            pretrained=pretrained, 
            num_classes=num_classes
        )
        
    else:
        raise ValueError(f"Unknown model architecture: {name}. "
                        f"Choose from: resnet50, efficientnet_b2, densenet121, vit_base")

    return m


def get_model_info(name: str) -> dict:
    """
    Get information about a model architecture.
    
    Args:
        name: Model name
        
    Returns:
        Dictionary with model information
    """
    info = {
        "resnet50": {
            "description": "ResNet-50 with skip connections",
            "params_approx": "25.6M",
            "input_size": 224,
            "source": "torchvision"
        },
        "efficientnet_b2": {
            "description": "EfficientNet-B2 with compound scaling",
            "params_approx": "9.2M",
            "input_size": 224,
            "source": "torchvision"
        },
        "densenet121": {
            "description": "DenseNet-121 with dense connections",
            "params_approx": "8.0M",
            "input_size": 224,
            "source": "torchvision"
        },
        "vit_base": {
            "description": "Vision Transformer Base with 16x16 patches",
            "params_approx": "86.6M",
            "input_size": 224,
            "source": "timm"
        }
    }
    
    return info.get(name, {"description": "Unknown model"})


# Available models for reference
AVAILABLE_MODELS = [
    "resnet50",
    "efficientnet_b2", 
    "densenet121",
    "vit_base"
]
