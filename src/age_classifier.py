import os
import glob
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cv2
import numpy as np

class AgeEstimator:
    def __init__(self, models_dir):
        """
        Loads an ENSEMBLE of EfficientNet-V2 models.
        models_dir: Path to a folder containing .pt files.
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = []
        
        # Handle Pathlib objects if passed
        models_dir = str(models_dir)

        # 1. Find Models
        if os.path.isdir(models_dir):
            model_paths = glob.glob(os.path.join(models_dir, "*.pt"))
        else:
            # Fallback if pointing to a single file
            model_paths = [models_dir]
            
        if len(model_paths) == 0:
            print(f"[WARNING] No models found in {models_dir}")
            return

        print(f"   > Loading Ensemble: Found {len(model_paths)} models.")

        # 2. Load Each Model
        for path in model_paths:
            self._load_single_model(path)

        # 3. Define Transforms (Must match training!)
        self.transforms = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def _load_single_model(self, path):
        try:
            # Architecture: EfficientNet-V2-Small
            try:
                model = models.efficientnet_v2_s(weights=None)
            except:
                model = models.efficientnet_b0(weights=None) # Fallback
            
            # Head: Dropout + Linear
            model.classifier[1] = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(model.classifier[1].in_features, 1)
            )
            
            # Load Weights
            state = torch.load(path, map_location=self.device)
            model.load_state_dict(state)
            model.to(self.device)
            model.eval()
            self.models.append(model)
        except Exception as e:
            print(f"[ERROR] Failed to load {os.path.basename(path)}: {e}")

    def predict_age(self, crop_img):
        """
        Runs inference across ALL models + TTA (Flip) and averages.
        """
        if crop_img is None or crop_img.size == 0: return 0.0

        try:
            # Prepare Image
            img_rgb = cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            
            # TTA Batch [Normal, Flipped]
            input_norm = self.transforms(pil_img).unsqueeze(0).to(self.device)
            input_flip = self.transforms(pil_img.transpose(Image.FLIP_LEFT_RIGHT)).unsqueeze(0).to(self.device)
            batch = torch.cat([input_norm, input_flip], dim=0)

            total_age = 0.0
            
            with torch.no_grad():
                for model in self.models:
                    # Output shape: [2] -> [Age_Normal, Age_Flip]
                    outputs = model(batch).squeeze()
                    # Average TTA for this model
                    if outputs.ndim == 0: # Handle single output edge case
                        avg_tta = outputs.item()
                    else:
                        avg_tta = (outputs[0].item() + outputs[1].item()) / 2.0
                    total_age += avg_tta
            
            final_age = total_age / len(self.models)
            return float(final_age)

        except Exception as e:
            print(f"[ERROR] Prediction failed: {e}")
            return 0.0