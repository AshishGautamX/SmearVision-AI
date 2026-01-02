# ===============================================================
# SmearVision AI - Dataset Classes
# ===============================================================
# Purpose: PyTorch Dataset implementations for blood smear images
# ===============================================================

import os
from PIL import Image
import numpy as np
import cv2
from torch.utils.data import Dataset
from typing import Optional, Callable, List, Tuple


class StainNormalizer:
    """
    Advanced stain normalization for microscopy images using LAB color space.
    
    Normalizes the color distribution of input images to match a target image,
    which helps reduce batch effects from different staining protocols.
    """
    
    def __init__(self, target_img: Image.Image):
        """
        Initialize normalizer with a target/reference image.
        
        Args:
            target_img: PIL Image to use as normalization reference
        """
        self.target_img = np.array(target_img)
        self.target_lab = cv2.cvtColor(self.target_img, cv2.COLOR_RGB2LAB)
        self.target_means = [np.mean(self.target_lab[..., i]) for i in range(3)]
        self.target_stds = [np.std(self.target_lab[..., i]) for i in range(3)]

    def __call__(self, img: Image.Image) -> Image.Image:
        """
        Apply stain normalization to an image.
        
        Args:
            img: Input PIL Image
            
        Returns:
            Normalized PIL Image
        """
        img = np.array(img)
        img_lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)

        # Normalize each channel to match target statistics
        for i in range(3):
            img_mean = np.mean(img_lab[..., i])
            img_std = np.std(img_lab[..., i])
            if img_std > 1e-6:
                img_lab[..., i] = (img_lab[..., i] - img_mean) / img_std
                img_lab[..., i] = img_lab[..., i] * self.target_stds[i] + self.target_means[i]

        img_lab = np.clip(img_lab, 0, 255).astype(np.uint8)
        img_out = cv2.cvtColor(img_lab, cv2.COLOR_LAB2RGB)
        return Image.fromarray(img_out)


class MyelomaDataset(Dataset):
    """
    PyTorch Dataset for myeloma plasma cell classification.
    
    Loads images from organized folder structure:
        root_dir/
            train/
                myeloma/
                normal/
            val/
                myeloma/
                normal/
            test/
                myeloma/
                normal/
    """
    
    def __init__(
        self, 
        root_dir: str, 
        split: str, 
        transform: Optional[Callable] = None, 
        stain_transform: Optional[StainNormalizer] = None
    ):
        """
        Initialize the dataset.
        
        Args:
            root_dir: Path to organized dataset directory
            split: One of 'train', 'val', 'test'
            transform: PyTorch transforms to apply
            stain_transform: Optional StainNormalizer instance
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.stain_transform = stain_transform

        # Load image paths and labels
        self.samples: List[Tuple[str, int]] = []
        self.class_map = {'myeloma': 0, 'normal': 1}  # Myeloma=0 (positive class)

        for class_name, label in self.class_map.items():
            class_dir = os.path.join(root_dir, split, class_name)
            if os.path.exists(class_dir):
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                        self.samples.append((os.path.join(class_dir, img_name), label))

        # Print dataset info
        labels = [s[1] for s in self.samples]
        myeloma_count = labels.count(0)
        normal_count = labels.count(1)
        print(f"[INFO] {split.upper()}: {len(self.samples)} images loaded")
        print(f"       Myeloma: {myeloma_count}, Normal: {normal_count}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple:
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")

        if self.stain_transform:
            img = self.stain_transform(img)
        if self.transform:
            img = self.transform(img)

        return img, label
    
    def get_class_weights(self) -> List[float]:
        """
        Calculate class weights for handling imbalanced data.
        
        Returns:
            List of weights [myeloma_weight, normal_weight]
        """
        labels = [s[1] for s in self.samples]
        myeloma_count = labels.count(0)
        normal_count = labels.count(1)
        total = len(labels)
        
        # Inverse frequency weighting
        myeloma_weight = total / (2.0 * myeloma_count) if myeloma_count > 0 else 1.0
        normal_weight = total / (2.0 * normal_count) if normal_count > 0 else 1.0
        
        return [myeloma_weight, normal_weight]
