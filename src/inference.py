# ===============================================================
# SmearVision AI - Blood Smear Inference
# ===============================================================
# Purpose: Standalone predictor for blood smear plasma cell images
# Classifies images as Myeloma or Normal
# ===============================================================

import torch
import torch.nn as nn
from torchvision import transforms, models
import timm
from PIL import Image
import numpy as np
from typing import Dict, List, Union
from pathlib import Path


class MorphologyPredictor:
    """
    Standalone predictor for blood smear morphology images.
    Classifies plasma cells as Myeloma or Normal.
    
    Attributes:
        device: torch device (cuda/cpu)
        models: dictionary of loaded model architectures
        img_size: input image size (default 224)
        transform: preprocessing transforms
    """

    def __init__(self, model_paths: Dict[str, str], device: str = 'cuda'):
        """
        Initialize predictor with trained model weights.
        
        Args:
            model_paths: Dictionary mapping model names to weight file paths
                        e.g., {'resnet50': '/path/to/resnet50_final.pth'}
            device: 'cuda' or 'cpu'
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.models = {}
        self.img_size = 224

        # Load all trained models
        for name, path in model_paths.items():
            model = self._build_model(name)
            model.load_state_dict(torch.load(path, map_location=self.device))
            model.to(self.device)
            model.eval()
            self.models[name] = model

        # Define preprocessing transforms
        self.transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        print(f"[INFO] Loaded {len(self.models)} models on {self.device}")

    def _build_model(self, name: str) -> nn.Module:
        """
        Rebuild model architecture for loading weights.
        
        Args:
            name: Model architecture name
            
        Returns:
            PyTorch model with correct architecture
        """
        if name == "resnet50":
            m = models.resnet50(weights=None)
            m.fc = nn.Linear(m.fc.in_features, 2)
        elif name == "efficientnet_b2":
            m = models.efficientnet_b2(weights=None)
            m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
        elif name == "densenet121":
            m = models.densenet121(weights=None)
            m.classifier = nn.Linear(m.classifier.in_features, 2)
        elif name == "vit_base":
            m = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=2)
        else:
            raise ValueError(f"Unknown model architecture: {name}")
        return m

    def predict(self, image_input: Union[str, Path, np.ndarray, Image.Image]) -> Dict:
        """
        Predict myeloma probability from a single morphology image.

        Args:
            image_input: One of:
                - Path to image file (str or Path)
                - PIL Image
                - numpy array (RGB format)

        Returns:
            Dictionary containing:
                - 'myeloma_probability': float (0-1)
                - 'prediction': str ('myeloma' or 'normal')
                - 'confidence': float (0-1)
                - 'individual_predictions': dict of per-model probabilities
        """
        # Load and preprocess image
        if isinstance(image_input, (str, Path)):
            img = Image.open(image_input).convert('RGB')
        elif isinstance(image_input, np.ndarray):
            img = Image.fromarray(image_input)
        else:
            img = image_input.convert('RGB')

        img_tensor = self.transform(img).unsqueeze(0).to(self.device)

        # Get predictions from all models
        individual_probs = {}
        ensemble_prob = 0.0

        with torch.no_grad():
            for name, model in self.models.items():
                output = model(img_tensor)
                prob = torch.softmax(output, dim=1)[0, 0].item()  # Prob of myeloma (class 0)
                individual_probs[name] = prob
                ensemble_prob += prob

        # Average ensemble prediction
        ensemble_prob /= len(self.models)
        prediction = 'myeloma' if ensemble_prob > 0.5 else 'normal'
        confidence = ensemble_prob if prediction == 'myeloma' else (1 - ensemble_prob)

        return {
            'myeloma_probability': ensemble_prob,
            'prediction': prediction,
            'confidence': confidence,
            'individual_predictions': individual_probs
        }

    def predict_batch(self, image_list: List) -> List[Dict]:
        """
        Batch prediction for multiple images.
        
        Args:
            image_list: List of image inputs (paths, PIL Images, or numpy arrays)
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        for img in image_list:
            results.append(self.predict(img))
        return results


# ===============================================================
# Usage Example
# ===============================================================
if __name__ == "__main__":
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
    print(f"Individual Model Predictions:")
    for model_name, prob in result['individual_predictions'].items():
        print(f"  {model_name}: {prob:.3f}")
