
## Overview
This repository hosts a hybrid computer vision pipeline for automating the analysis of Baltic Herring otoliths (ear stones) from the Baltic Sea. The system uses a two-stage approach:
1.  **Detection:** A **YOLOv8** model detects and crops the otolith from the raw input image.
2.  **Analysis:** An **EfficientNetV2 Ensemble** estimates the age of the fish from the cropped otolith.

## Dataset & Training
* **Source:** 3,000+ images from commercial trawlers.
* **Detection:** Trained on annotated full-size tray images.
* **Aging:** Regression model trained on high-resolution crops using weighted Huber loss (SmartAgeLoss) to handle class imbalance.

## Project Structure
```text
OTOLITH_PREDICTOR/
├── input_images/          # Drop raw images here
├── output/                # Results saved here (crops + CSVs)
├── models/                # YOLO detectors and Age Ensemble models
├── src/                   # Source code (detection, aging, logic)
├── run_mac.command        # Auto-setup and run script for macOS
├── run_windows.bat        # Auto-setup and run script for Windows
└── requirements.txt       # Dependencies
````

## How to Run

### Option A: One-Click (Recommended)

We provide automated scripts that check for a virtual environment. **If the environment or dependencies are missing, the script will install them for you automatically.**

- **Windows:** Double-click `run_windows.bat`.
    
- **macOS:** Double-click `run_mac.command`.
    

_(Note: On macOS, you may need to grant execution permissions once before the first run. See "Permissions" below.)_

### Option B: Manual / Developer Mode

If you prefer running the pipeline manually via terminal:

1. **Set up environment:**
    
    Bash
    
    ```
    python -m venv venv
    source venv/bin/activate  # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    ```
    
2. **Run the pipeline:**
    
    Bash
    
    ```
    python main.py
    ```
    

### Permissions (macOS/Linux)

If `run_mac.command` does not open or says "Permission Denied," run this command in your terminal once:

Bash

```
chmod +x run_mac.command
```

## Supervision Mode

You can activate **Supervision** in the settings to enable manual verification during the pipeline process.

**When active, the system pauses at each detection allowing you to:**

- **Verify/Adjust Crops:** Manually correct the bounding box if the YOLO detector missed the otolith or included debris.
    
- **Skip Images:** Discard blurry, broken, or invalid images before they are sent to the aging model.
    

This is recommended when processing high-value samples where accuracy is critical.

## Results & Performance

### Model Accuracy

The age estimation model utilizes a 5-Fold Cross-Validation Ensemble.

- **Average Mean Absolute Error (MAE):** 0.408 years
    
- **Interpretation:** On average, the model's prediction is within **~5 months** of the actual biological age.
    

### Outputs

The pipeline generates the following in the `output/` directory:

1. **Excel Report (.xlsx):** A summary file containing filenames and predicted ages.
    
2. **Crops (Optional):** * **Default:** Intermediate crop images are deleted to save space.
    
    - **Keep Crops:** If configured, the pipeline saves the individual otolith images alongside the data.
