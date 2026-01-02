# ===============================================================
# SmearVision AI - Training Script
# ===============================================================
# Purpose: Train myeloma classifier from command line
# Usage: python src/train.py --config configs/default.yaml
# ===============================================================

import argparse
import os
import yaml
import torch
from pathlib import Path

# Import local modules
from dataset import MyelomaDataset, StainNormalizer
from models import build_model, AVAILABLE_MODELS
from transforms import get_transforms
from utils import set_seed, compute_metrics, create_output_dirs


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description='SmearVision AI - Myeloma Classification Training')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                        help='Path to configuration YAML file')
    parser.add_argument('--model', type=str, default=None,
                        help=f'Model architecture to train. Choices: {AVAILABLE_MODELS}')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Training batch size')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    
    args = parser.parse_args()
    
    # Load configuration
    print("[INFO] Loading configuration...")
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.model:
        config['model']['architectures'] = [args.model]
    if args.epochs:
        config['training']['epochs'] = args.epochs
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.lr:
        config['training']['base_lr'] = args.lr
    
    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}")
    
    # Set random seed
    set_seed(config['training']['random_state'])
    
    # Create output directories
    create_output_dirs(config['data']['save_model_path'], [])
    create_output_dirs(config['data']['save_results_path'], [])
    
    # Get transforms
    train_tf, test_tf = get_transforms(
        config['training']['img_size'],
        augment=True
    )
    
    # Create datasets
    print("\n[INFO] Loading datasets...")
    train_ds = MyelomaDataset(
        config['data']['organized_path'], 
        'train', 
        transform=train_tf
    )
    val_ds = MyelomaDataset(
        config['data']['organized_path'], 
        'val', 
        transform=test_tf
    )
    test_ds = MyelomaDataset(
        config['data']['organized_path'], 
        'test', 
        transform=test_tf
    )
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_ds, 
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=2
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=2
    )
    
    print("[SUCCESS] Data loading complete!")
    
    # Train models
    for model_name in config['model']['architectures']:
        print(f"\n{'='*70}")
        print(f"Training {model_name.upper()}")
        print(f"{'='*70}")
        
        model = build_model(model_name, config['training']['num_classes'])
        model.to(device)
        
        # Training loop would go here
        # (Simplified - see notebooks/smear_vision_training.py for full implementation)
        
        print(f"[INFO] Training {model_name}...")
        print(f"[INFO] See notebooks/smear_vision_training.py for full training loop")
    
    print("\n[SUCCESS] Training script completed!")
    print("[INFO] For full training with HPO, use the Colab notebook.")


if __name__ == "__main__":
    main()
