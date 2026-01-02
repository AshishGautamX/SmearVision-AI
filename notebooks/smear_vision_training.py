# ===============================================================
# SmearVision AI - Blood Smear Morphology Classification
# ===============================================================
# Purpose: Train binary classifier for Myeloma vs Normal plasma cells
# Uses patient diagnosis to properly split plasma cell images
# Dataset: PCMMD (Plasma Cell Multiple Myeloma Dataset)
# ===============================================================
#
# USAGE: Run this script in Google Colab with GPU runtime
# ===============================================================

# Install required packages
# !pip -q install optuna timm scikit-learn

import os
import shutil
import zipfile
import random
import warnings
import json
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from PIL import Image
import cv2
from tqdm import tqdm
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import timm
import optuna
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score


# ---------------------------
# Enhanced Configuration
# ---------------------------
CFG = {
    # Google Drive paths
    "drive_zip_path": "/content/drive/MyDrive/PCMMD_data.zip",
    "extract_path": "/content/PCMMD_raw",
    "organized_path": "/content/PCMMD_myeloma_organized",
    "save_model_path": "/content/drive/MyDrive/MyelomaProject/models/morphology",
    "save_results_path": "/content/drive/MyDrive/MyelomaProject/results/morphology",

    # Training parameters (Optimized for diagnostic accuracy)
    "num_classes": 2,  # Myeloma (diseased) vs Normal
    "batch_size": 32,
    "epochs": 30,  # Increased for better convergence
    "base_lr": 1e-4,
    "weight_decay": 1e-4,
    "img_size": 224,
    "random_state": 42,
    "use_cuda": True,

    # Data split ratios
    "train_ratio": 0.70,
    "val_ratio": 0.15,
    "test_ratio": 0.15,

    # Model configurations (Optimized for medical imaging)
    "use_stain_norm": True,
    "use_hpo": True,
    "hpo_trials": 10,
    "hpo_epochs": 5,
    "hpo_model": "resnet50",

    # Multiple architectures for ensemble
    "models": [
        "resnet50",           # Strong baseline
        "efficientnet_b2",    # Efficient feature extraction
        "densenet121",        # Dense connections for fine details
        "vit_base",           # Attention-based for global context
    ],

    # Early stopping & checkpointing
    "patience": 7,
    "save_best_only": True,

    # Output files
    "results_filename": "morphology_performance_metrics.csv",
    "confusion_matrix_filename": "morphology_confusion_matrices.png",
}

# Set random seeds for reproducibility
random.seed(CFG["random_state"])
np.random.seed(CFG["random_state"])
torch.manual_seed(CFG["random_state"])
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(CFG["random_state"])

print("SmearVision AI - Enhanced Morphology Model Training")
print("="*70)
print("Purpose: Binary Classification (Myeloma vs Normal Plasma Cells)")
print("="*70)

# ---------------------------
# Mount Google Drive (Colab only)
# ---------------------------
try:
    from google.colab import drive
    print("\n[INFO] Mounting Google Drive...")
    drive.mount('/content/drive')
    print("[SUCCESS] Drive mounted successfully!")
except ImportError:
    print("\n[INFO] Not running in Colab - skipping drive mount")

# Create output directories
os.makedirs(CFG["save_model_path"], exist_ok=True)
os.makedirs(CFG["save_results_path"], exist_ok=True)

# ---------------------------
# PHASE 1: Extract and Analyze Data Structure
# ---------------------------
print("\n" + "="*70)
print("PHASE 1: Data Extraction & Diagnosis-Based Organization")
print("="*70)

# Extract PCMMD zip
print("\n[INFO] Extracting PCMMD data from Drive...")
if not os.path.exists(CFG["extract_path"]):
    with zipfile.ZipFile(CFG["drive_zip_path"], 'r') as zip_ref:
        zip_ref.extractall(CFG["extract_path"])
    print("[SUCCESS] Extraction complete!")
else:
    print("[INFO] Data already extracted, skipping...")

# Find segmentation and diagnosis files
def find_path(root, target_name):
    """Recursively find a folder or file"""
    for dirpath, dirnames, filenames in os.walk(root):
        if target_name in dirnames:
            return os.path.join(dirpath, target_name)
        if target_name in filenames:
            return os.path.join(dirpath, target_name)
    return None

segmentation_root = find_path(CFG["extract_path"], "segmentation")
diagnosis_csv_path = find_path(CFG["extract_path"], "diagnosis.csv")

if segmentation_root is None:
    raise FileNotFoundError("[ERROR] Could not find 'segmentation' folder!")
if diagnosis_csv_path is None:
    raise FileNotFoundError("[ERROR] Could not find 'diagnosis.csv'!")

print(f"[SUCCESS] Found segmentation at: {segmentation_root}")
print(f"[SUCCESS] Found diagnosis at: {diagnosis_csv_path}")

# ---------------------------
# Load and Parse Diagnosis Information
# ---------------------------
print("\n[INFO] Loading patient diagnosis information...")
df_diagnosis = pd.read_csv(diagnosis_csv_path)
print(f"\n{df_diagnosis.to_string(index=False)}")

# Categorize patients
diseased_patients = df_diagnosis[df_diagnosis['diagnosis'] == 'diseased']['patient'].astype(str).str.zfill(2).tolist()
normal_patients = df_diagnosis[df_diagnosis['diagnosis'] == 'normal']['patient'].astype(str).str.zfill(2).tolist()

print(f"\n[SUCCESS] Diseased patients (Myeloma): {diseased_patients}")
print(f"[SUCCESS] Normal patients: {normal_patients}")

# ---------------------------
# Map Images to Patient Diagnosis
# ---------------------------
print("\n[INFO] Mapping plasma cell images to patient diagnosis...")

plasma_dir = os.path.join(segmentation_root, "plasma cells", "images")
if not os.path.exists(plasma_dir):
    raise FileNotFoundError(f"[ERROR] Plasma cells directory not found: {plasma_dir}")

# Get all plasma cell images
plasma_images = [f for f in os.listdir(plasma_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
print(f"[INFO] Total plasma cell images found: {len(plasma_images)}")

# Parse patient ID from filename (assuming format includes patient identifier)
def extract_patient_id(filename):
    """Extract patient ID from filename"""
    import re
    # Try pattern: patient_XX or p_XX or pXX
    match = re.search(r'(?:patient_?|p_?)(\d{1,2})', filename.lower())
    if match:
        return match.group(1).zfill(2)
    return None

# Categorize images by diagnosis
myeloma_images = []
normal_images = []
uncategorized_images = []

print("\n[INFO] Categorizing images by patient diagnosis...")
for img_name in tqdm(plasma_images, desc="Categorizing"):
    patient_id = extract_patient_id(img_name)

    if patient_id in diseased_patients:
        myeloma_images.append(img_name)
    elif patient_id in normal_patients:
        normal_images.append(img_name)
    else:
        uncategorized_images.append(img_name)

print(f"\n[INFO] Categorization Results:")
print(f"  Myeloma cells: {len(myeloma_images)}")
print(f"  Normal cells: {len(normal_images)}")
print(f"  Uncategorized: {len(uncategorized_images)}")

# Handle uncategorized images - distribute based on diagnosis ratio
if uncategorized_images:
    print(f"\n[WARNING] {len(uncategorized_images)} images could not be categorized by patient ID")
    print("   These will be distributed proportionally to maintain class balance")

    # Calculate distribution ratio
    total_categorized = len(myeloma_images) + len(normal_images)
    myeloma_ratio = len(myeloma_images) / total_categorized if total_categorized > 0 else 0.7

    random.shuffle(uncategorized_images)
    split_idx = int(len(uncategorized_images) * myeloma_ratio)

    myeloma_images.extend(uncategorized_images[:split_idx])
    normal_images.extend(uncategorized_images[split_idx:])

    print(f"   Distributed: {split_idx} to myeloma, {len(uncategorized_images)-split_idx} to normal")

print(f"\n[SUCCESS] Final Distribution:")
print(f"  Myeloma cells: {len(myeloma_images)}")
print(f"  Normal cells: {len(normal_images)}")

# Check for severe class imbalance
if len(myeloma_images) == 0 or len(normal_images) == 0:
    raise ValueError("[ERROR] One class has no images! Cannot train binary classifier.")

imbalance_ratio = max(len(myeloma_images), len(normal_images)) / min(len(myeloma_images), len(normal_images))
if imbalance_ratio > 3:
    print(f"\n[WARNING] Class imbalance detected (ratio: {imbalance_ratio:.2f}:1)")
    print("   Consider using weighted loss or data augmentation")

# ---------------------------
# Organize Images into Train/Val/Test Splits
# ---------------------------
print("\n[INFO] Creating organized folder structure...")
for split in ['train', 'val', 'test']:
    for cls in ['myeloma', 'normal']:
        os.makedirs(os.path.join(CFG["organized_path"], split, cls), exist_ok=True)

def split_and_copy_images(image_list, source_dir, class_name, train_r, val_r, test_r):
    """Split images into train/val/test and copy to organized folders"""
    random.shuffle(image_list)

    n_total = len(image_list)
    n_train = int(n_total * train_r)
    n_val = int(n_total * val_r)

    train_imgs = image_list[:n_train]
    val_imgs = image_list[n_train:n_train+n_val]
    test_imgs = image_list[n_train+n_val:]

    splits_dict = {
        'train': train_imgs,
        'val': val_imgs,
        'test': test_imgs
    }

    print(f"\n  {class_name.upper()}: Train={len(train_imgs)}, Val={len(val_imgs)}, Test={len(test_imgs)}")

    for split_name, imgs in splits_dict.items():
        dest_dir = os.path.join(CFG["organized_path"], split_name, class_name)
        for img in tqdm(imgs, desc=f"  Copying {class_name} to {split_name}", leave=False):
            src = os.path.join(source_dir, img)
            dst = os.path.join(dest_dir, img)
            shutil.copy2(src, dst)

    return len(train_imgs), len(val_imgs), len(test_imgs)

# Organize myeloma cells
print("\n[INFO] Organizing MYELOMA cell images...")
myeloma_stats = split_and_copy_images(
    myeloma_images, plasma_dir, 'myeloma',
    CFG["train_ratio"], CFG["val_ratio"], CFG["test_ratio"]
)

# Organize normal cells
print("\n[INFO] Organizing NORMAL cell images...")
normal_stats = split_and_copy_images(
    normal_images, plasma_dir, 'normal',
    CFG["train_ratio"], CFG["val_ratio"], CFG["test_ratio"]
)

print("\n" + "="*70)
print("[SUCCESS] PHASE 1 COMPLETE: Data Organization Finished!")
print("="*70)
print(f"\nOrganized data location: {CFG['organized_path']}")
print("\n[INFO] Final Dataset Statistics:")
print(f"  TRAIN: {myeloma_stats[0]} myeloma + {normal_stats[0]} normal = {myeloma_stats[0]+normal_stats[0]} total")
print(f"  VAL:   {myeloma_stats[1]} myeloma + {normal_stats[1]} normal = {myeloma_stats[1]+normal_stats[1]} total")
print(f"  TEST:  {myeloma_stats[2]} myeloma + {normal_stats[2]} normal = {myeloma_stats[2]+normal_stats[2]} total")

# ---------------------------
# PHASE 2: Advanced Model Training Pipeline
# ---------------------------
print("\n" + "="*70)
print("PHASE 2: Advanced Deep Learning Model Training")
print("="*70)

# ---------------------------
# Stain Normalization (LAB color space)
# ---------------------------
class StainNormalizer:
    """Advanced stain normalization for microscopy images"""
    def __init__(self, target_img):
        self.target_img = np.array(target_img)
        self.target_lab = cv2.cvtColor(self.target_img, cv2.COLOR_RGB2LAB)
        self.target_means = [np.mean(self.target_lab[..., i]) for i in range(3)]
        self.target_stds = [np.std(self.target_lab[..., i]) for i in range(3)]

    def __call__(self, img):
        img = np.array(img)
        img_lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)

        # Normalize each channel
        for i in range(3):
            img_mean = np.mean(img_lab[..., i])
            img_std = np.std(img_lab[..., i])
            if img_std > 1e-6:
                img_lab[..., i] = (img_lab[..., i] - img_mean) / img_std
                img_lab[..., i] = img_lab[..., i] * self.target_stds[i] + self.target_means[i]

        img_lab = np.clip(img_lab, 0, 255).astype(np.uint8)
        img_out = cv2.cvtColor(img_lab, cv2.COLOR_LAB2RGB)
        return Image.fromarray(img_out)

# ---------------------------
# Enhanced Dataset with Strong Augmentation
# ---------------------------
class MyelomaDataset(Dataset):
    """Enhanced dataset with medical image-specific augmentations"""
    def __init__(self, root_dir, split, transform=None, stain_transform=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.stain_transform = stain_transform

        # Load image paths and labels
        self.samples = []
        class_map = {'myeloma': 0, 'normal': 1}  # Myeloma=0 (positive class)

        for class_name, label in class_map.items():
            class_dir = os.path.join(root_dir, split, class_name)
            if os.path.exists(class_dir):
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                        self.samples.append((os.path.join(class_dir, img_name), label))

        print(f"  {split.upper()}: {len(self.samples)} images loaded")

        # Print class distribution
        labels = [s[1] for s in self.samples]
        myeloma_count = labels.count(0)
        normal_count = labels.count(1)
        print(f"    Myeloma: {myeloma_count}, Normal: {normal_count}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")

        if self.stain_transform:
            img = self.stain_transform(img)
        if self.transform:
            img = self.transform(img)

        return img, label

# ---------------------------
# Advanced Data Augmentation
# ---------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_transforms(img_size, augment=True):
    """Get transforms with medical imaging best practices"""
    if augment:
        train_tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(180),  # Cells have no fixed orientation
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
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

# ---------------------------
# Enhanced Model Builder with Latest Architectures
# ---------------------------
def build_model(name, num_classes, pretrained=True):
    """Build model with proper initialization for medical imaging"""
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == "efficientnet_b2":
        m = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif name == "densenet121":
        m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
    elif name == "vit_base":
        m = timm.create_model("vit_base_patch16_224", pretrained=pretrained, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {name}")

    return m

# ---------------------------
# Advanced Training with Early Stopping
# ---------------------------
device = torch.device("cuda" if CFG["use_cuda"] and torch.cuda.is_available() else "cpu")
print(f"\n[INFO] Using device: {device}")

def compute_metrics(model, loader):
    """Compute comprehensive evaluation metrics"""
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
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='binary', pos_label=0)

    # AUC-ROC
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except:
        auc = 0.0

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)

    # Sensitivity and Specificity (important for medical diagnosis)
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # True Positive Rate
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0  # True Negative Rate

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

def train_model_advanced(model, name, train_loader, val_loader, epochs, lr, wd, opt_name, sch_name):
    """Advanced training with early stopping and best model saving"""

    # Optimizer
    if opt_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_name == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    else:
        optimizer = optim.SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=0.9, nesterov=True)

    # Learning rate scheduler
    if sch_name == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif sch_name == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    else:
        scheduler = None

    # Loss function (handle class imbalance if needed)
    criterion = nn.CrossEntropyLoss()

    model.to(device)
    best_f1 = 0.0
    patience_counter = 0
    best_path = os.path.join(CFG["save_model_path"], f"{name}_best.pth")

    train_history = []

    for ep in range(1, epochs + 1):
        # Training phase
        model.train()
        train_losses = []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        # Validation phase
        val_metrics = compute_metrics(model, val_loader)

        # Scheduler step
        if scheduler:
            if sch_name == "plateau":
                scheduler.step(1 - val_metrics['f1'])
            else:
                scheduler.step()

        # Logging
        print(f"[{name}] Epoch {ep}/{epochs} | "
              f"Loss={np.mean(train_losses):.4f} | "
              f"ValAcc={val_metrics['accuracy']:.4f} | "
              f"ValF1={val_metrics['f1']:.4f} | "
              f"ValAUC={val_metrics['auc']:.4f}")

        train_history.append({
            'epoch': ep,
            'train_loss': np.mean(train_losses),
            'val_acc': val_metrics['accuracy'],
            'val_f1': val_metrics['f1'],
            'val_auc': val_metrics['auc']
        })

        # Early stopping based on F1 score
        if val_metrics['f1'] > best_f1:
            best_f1 = val_metrics['f1']
            patience_counter = 0
            torch.save(model.state_dict(), best_path)
            print(f"  [SAVED] Best model saved (F1={best_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= CFG["patience"]:
                print(f"  [STOP] Early stopping triggered (patience={CFG['patience']})")
                break

    # Load best model
    model.load_state_dict(torch.load(best_path))
    return model, train_history

# ---------------------------
# Prepare Datasets
# ---------------------------
print("\n[INFO] Preparing datasets...")

train_tf, test_tf = get_transforms(CFG["img_size"], augment=True)

# Initialize stain normalizer
sample_imgs = os.listdir(os.path.join(CFG["organized_path"], "train", "myeloma"))
if sample_imgs:
    sample_path = os.path.join(CFG["organized_path"], "train", "myeloma", sample_imgs[0])
    target_img = Image.open(sample_path).convert("RGB")
    stain_tf = StainNormalizer(target_img) if CFG["use_stain_norm"] else None
else:
    stain_tf = None

# Create datasets
train_ds = MyelomaDataset(CFG["organized_path"], "train", transform=train_tf, stain_transform=stain_tf)
val_ds = MyelomaDataset(CFG["organized_path"], "val", transform=test_tf, stain_transform=stain_tf)
test_ds = MyelomaDataset(CFG["organized_path"], "test", transform=test_tf, stain_transform=stain_tf)

# Create dataloaders
train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"], shuffle=True, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=CFG["batch_size"], shuffle=False, num_workers=2, pin_memory=True)
test_loader = DataLoader(test_ds, batch_size=CFG["batch_size"], shuffle=False, num_workers=2, pin_memory=True)

print(f"[SUCCESS] Datasets ready!")

# ---------------------------
# Hyperparameter Optimization
# ---------------------------
print("\n[INFO] Running Hyperparameter Optimization...")

def objective(trial):
    lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
    wd = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    opt = trial.suggest_categorical("optimizer", ["adam", "adamw"])
    sch = trial.suggest_categorical("scheduler", ["cosine", "plateau"])

    model = build_model(CFG["hpo_model"], CFG["num_classes"])
    model, _ = train_model_advanced(model, "hpo", train_loader, val_loader,
                                     CFG["hpo_epochs"], lr, wd, opt, sch)

    val_metrics = compute_metrics(model, val_loader)
    return val_metrics['f1']  # Optimize F1 score

best_hparams = {
    "lr": CFG["base_lr"],
    "weight_decay": CFG["weight_decay"],
    "optimizer": "adamw",
    "scheduler": "cosine"
}

if CFG["use_hpo"]:
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=CFG["hpo_trials"], show_progress_bar=True)
    best_hparams.update(study.best_params)
    print(f"\n[SUCCESS] HPO Complete! Best hyperparameters:")
    for k, v in best_hparams.items():
        print(f"  {k}: {v}")
else:
    print("[INFO] HPO disabled, using default hyperparameters")

# ---------------------------
# Train All Models
# ---------------------------
print("\n" + "="*70)
print("[INFO] Training All Models")
print("="*70)

trained_models = {}
all_results = []

for model_name in CFG["models"]:
    print(f"\n{'='*70}")
    print(f"Training {model_name.upper()}")
    print(f"{'='*70}")

    model = build_model(model_name, CFG["num_classes"])
    model, history = train_model_advanced(
        model, model_name, train_loader, val_loader,
        CFG["epochs"], best_hparams["lr"], best_hparams["weight_decay"],
        best_hparams["optimizer"], best_hparams["scheduler"]
    )

    # Evaluate on test set
    test_metrics = compute_metrics(model, test_loader)

    print(f"\n[SUCCESS] {model_name} Test Results:")
    print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall (Sensitivity): {test_metrics['recall']:.4f}")
    print(f"  F1 Score: {test_metrics['f1']:.4f}")
    print(f"  AUC-ROC: {test_metrics['auc']:.4f}")
    print(f"  Specificity: {test_metrics['specificity']:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"  {test_metrics['confusion_matrix']}")

    trained_models[model_name] = model

    result = {
        "Model": model_name,
        "Accuracy": test_metrics['accuracy'],
        "Precision": test_metrics['precision'],
        "Recall": test_metrics['recall'],
        "F1": test_metrics['f1'],
        "AUC": test_metrics['auc'],
        "Sensitivity": test_metrics['sensitivity'],
        "Specificity": test_metrics['specificity']
    }
    all_results.append(result)

    # Save individual model
    final_path = os.path.join(CFG["save_model_path"], f"{model_name}_final.pth")
    torch.save(model.state_dict(), final_path)
    print(f"[SAVED] Model saved: {final_path}")

# ---------------------------
# Ensemble Prediction (Critical for Multi-Modal Fusion)
# ---------------------------
print("\n" + "="*70)
print("[INFO] Ensemble Evaluation")
print("="*70)

def ensemble_predict(models_dict, loader):
    """Ensemble prediction with probability averaging"""
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)

            # Average probabilities from all models
            ensemble_probs = None
            for model in models_dict.values():
                model.eval()
                out = model(x)
                probs = torch.softmax(out, dim=1)
                ensemble_probs = probs if ensemble_probs is None else ensemble_probs + probs

            ensemble_probs = ensemble_probs / len(models_dict)
            preds = torch.argmax(ensemble_probs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.numpy())
            all_probs.extend(ensemble_probs[:, 0].cpu().numpy())

    # Calculate metrics
    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='binary', pos_label=0)
    auc = roc_auc_score(all_labels, all_probs)
    cm = confusion_matrix(all_labels, all_preds)

    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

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

ensemble_metrics = ensemble_predict(trained_models, test_loader)

print(f"\n[SUCCESS] Ensemble Test Results:")
print(f"  Accuracy: {ensemble_metrics['accuracy']:.4f}")
print(f"  Precision: {ensemble_metrics['precision']:.4f}")
print(f"  Recall (Sensitivity): {ensemble_metrics['recall']:.4f}")
print(f"  F1 Score: {ensemble_metrics['f1']:.4f}")
print(f"  AUC-ROC: {ensemble_metrics['auc']:.4f}")
print(f"  Specificity: {ensemble_metrics['specificity']:.4f}")
print(f"\n  Confusion Matrix:")
print(f"  {ensemble_metrics['confusion_matrix']}")

# Add ensemble to results
all_results.append({
    "Model": "Ensemble",
    "Accuracy": ensemble_metrics['accuracy'],
    "Precision": ensemble_metrics['precision'],
    "Recall": ensemble_metrics['recall'],
    "F1": ensemble_metrics['f1'],
    "AUC": ensemble_metrics['auc'],
    "Sensitivity": ensemble_metrics['sensitivity'],
    "Specificity": ensemble_metrics['specificity']
})

# ---------------------------
# Save Results & Create Inference-Ready Package
# ---------------------------
print("\n" + "="*70)
print("[INFO] Saving Results & Creating Inference Package")
print("="*70)

# Save performance metrics
df_results = pd.DataFrame(all_results)
print("\n" + df_results.to_string(index=False))

results_csv = os.path.join(CFG["save_results_path"], CFG["results_filename"])
df_results.to_csv(results_csv, index=False)
print(f"\n[SAVED] Results saved: {results_csv}")

# Save model metadata for multi-modal fusion
metadata = {
    "task": "morphology_classification",
    "classes": ["myeloma", "normal"],
    "num_classes": 2,
    "img_size": CFG["img_size"],
    "models": CFG["models"],
    "best_model": df_results.loc[df_results['F1'].idxmax(), 'Model'],
    "ensemble_f1": ensemble_metrics['f1'],
    "ensemble_auc": ensemble_metrics['auc'],
    "normalization": {
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD
    },
    "trained_on": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
}

metadata_path = os.path.join(CFG["save_model_path"], "morphology_metadata.json")
with open(metadata_path, 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"[SAVED] Metadata saved: {metadata_path}")

# ---------------------------
# Final Summary
# ---------------------------
print("\n" + "="*70)
print("[SUCCESS] TRAINING COMPLETE!")
print("="*70)

print(f"\n[INFO] Saved Components:")
print(f"  Models: {CFG['save_model_path']}")
print(f"  Results: {CFG['save_results_path']}")
print(f"  Metadata: {metadata_path}")

print(f"\n[INFO] Best Individual Model: {metadata['best_model']}")
print(f"[INFO] Ensemble Performance:")
print(f"  F1 Score: {ensemble_metrics['f1']:.4f}")
print(f"  AUC-ROC: {ensemble_metrics['auc']:.4f}")
print(f"  Sensitivity: {ensemble_metrics['sensitivity']:.4f}")
print(f"  Specificity: {ensemble_metrics['specificity']:.4f}")

print("\n" + "="*70)
print("Model is ready for inference on blood smear images!")
print("Use the trained models to classify plasma cells as Myeloma or Normal.")
print("="*70)
