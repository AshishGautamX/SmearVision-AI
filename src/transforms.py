# ===============================================================
# SmearVision AI - Data Transforms
# ===============================================================
# Purpose: Data augmentation and preprocessing transforms
# ===============================================================

from torchvision import transforms
from typing import Tuple

# ImageNet normalization constants
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(
    img_size: int = 224, 
    augment: bool = True
) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Get training and testing transforms with medical imaging best practices.
    
    Args:
        img_size: Target image size (default 224)
        augment: Whether to apply augmentation for training
        
    Returns:
        Tuple of (train_transform, test_transform)
    """
    if augment:
        train_tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            # Geometric augmentations (cells have no fixed orientation)
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(180),
            # Color augmentations (account for staining variations)
            transforms.ColorJitter(
                brightness=0.2, 
                contrast=0.2, 
                saturation=0.1, 
                hue=0.02
            ),
            # Spatial augmentations
            transforms.RandomAffine(
                degrees=0, 
                translate=(0.1, 0.1), 
                scale=(0.9, 1.1)
            ),
            # Convert and normalize
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
    else:
        train_tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])

    test_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    return train_tf, test_tf


def get_inverse_normalize() -> transforms.Normalize:
    """
    Get inverse normalization transform for visualization.
    
    Returns:
        Inverse normalize transform
    """
    inv_mean = [-m/s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)]
    inv_std = [1/s for s in IMAGENET_STD]
    return transforms.Normalize(mean=inv_mean, std=inv_std)
