# ===============================================================
# SmearVision AI - Utility Functions
# ===============================================================
# Purpose: Helper functions for training and evaluation
# ===============================================================

import os
import random
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, 
    precision_recall_fscore_support, 
    confusion_matrix, 
    roc_auc_score
)
from typing import Dict, List


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_metrics(
    model: torch.nn.Module, 
    loader: torch.utils.data.DataLoader, 
    device: torch.device
) -> Dict:
    """
    Compute comprehensive evaluation metrics.
    
    Args:
        model: Trained PyTorch model
        loader: DataLoader for evaluation
        device: torch device
        
    Returns:
        Dictionary with metrics:
            - accuracy, precision, recall, f1, auc
            - sensitivity, specificity
            - confusion_matrix
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            probs = torch.softmax(out, dim=1)
            preds = torch.argmax(out, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_probs.extend(probs[:, 0].cpu().numpy())  # Probability of myeloma (class 0)

    # Calculate metrics
    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='binary', pos_label=0
    )

    # AUC-ROC
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = 0.0

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)

    # Sensitivity and Specificity (important for medical diagnosis)
    if cm.size == 4:  # 2x2 matrix
        tn, fp, fn, tp = cm.ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # True Positive Rate
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0  # True Negative Rate
    else:
        sensitivity = 0.0
        specificity = 0.0

    return {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'confusion_matrix': cm
    }


def create_output_dirs(base_path: str, subdirs: List[str]) -> None:
    """
    Create output directories if they don't exist.
    
    Args:
        base_path: Base output directory
        subdirs: List of subdirectory names to create
    """
    for subdir in subdirs:
        path = os.path.join(base_path, subdir)
        os.makedirs(path, exist_ok=True)
        print(f"[INFO] Created directory: {path}")


def format_metrics(metrics: Dict) -> str:
    """
    Format metrics dictionary for logging.
    
    Args:
        metrics: Dictionary of metric values
        
    Returns:
        Formatted string
    """
    lines = []
    for key, value in metrics.items():
        if key != 'confusion_matrix':
            if isinstance(value, float):
                lines.append(f"  {key}: {value:.4f}")
            else:
                lines.append(f"  {key}: {value}")
    return "\n".join(lines)
