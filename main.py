import sys
import os
import shutil  # Added for deleting folders
from pathlib import Path
import cv2
import pandas as pd

# Custom Imports
from src.detector import EnsembleDetector
from src.supervisor import human_verify_crop
from src.age_classifier import AgeEstimator

# --- CONFIG ---
MODELS_DIR = Path("models")
INPUT_DIR = Path("input_images")
OUTPUT_DIR = Path("output")
BASE_RESULTS_NAME = "results"

# PATHS
ENSEMBLE_DIR = MODELS_DIR / "ensemble"
YOLO_SMALL = MODELS_DIR / "yolo_small.pt"
YOLO_BIG = MODELS_DIR / "yolo_big.pt"

def get_unique_setup(directory, base_name):
    """
    Returns unique paths for CSV, Excel, and Crops.
    Example: results(1).csv, results(1).xlsx, crops(1)/
    """
    counter = 1
    while True:
        csv_name = f"{base_name}({counter}).csv" if counter > 1 else f"{base_name}.csv"
        xlsx_name = f"{base_name}({counter}).xlsx" if counter > 1 else f"{base_name}.xlsx"
        crops_name = f"crops({counter})" if counter > 1 else "crops"
        
        csv_path = directory / csv_name
        xlsx_path = directory / xlsx_name
        crops_dir = directory / crops_name
        
        if not csv_path.exists() and not xlsx_path.exists() and not crops_dir.exists():
            return csv_path, xlsx_path, crops_dir
        counter += 1

def perform_automatic_crop(img_path, box):
    img = cv2.imread(str(img_path))
    if img is None or box is None: return None
    x1, y1, x2, y2 = box
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    return img[y1:y2, x1:x2]

def main():
    # 1. Setup
    OUTPUT_DIR.mkdir(exist_ok=True)
    csv_file, xlsx_file, crops_dir = get_unique_setup(OUTPUT_DIR, BASE_RESULTS_NAME)
    crops_dir.mkdir(exist_ok=True)
    
    print("\n" + "="*40)
    print("   🐟 OTOLITH AGE PIPELINE")
    print("="*40)
    print(f"   > Excel Output: {xlsx_file.name}")

    # 2. Ask User for Options
    print("-" * 40)
    
    # Q1: Supervision
    user_input_sup = input("   > Enable Human Verification? (y/N) [default: No]: ").strip().lower()
    human_verification = user_input_sup == 'y'
    mode_msg = "ON (Interactive)" if human_verification else "OFF (Automatic)"
    print(f"     -> Supervision: {mode_msg}")
    
    # Q2: Save Crops/CSV
    user_input_save = input("   > Save intermediate files (crops & csv)? (y/N) [default: No]: ").strip().lower()
    keep_intermediate = user_input_save == 'y'
    save_msg = "YES" if keep_intermediate else "NO (Cleanup after Excel)"
    print(f"     -> Save Crops:  {save_msg}")
    
    print("-" * 40)

    # 3. Initialize Models
    print("   > Loading models...")
    try:
        detector = EnsembleDetector(path_small=YOLO_SMALL, path_big=YOLO_BIG)
        age_model = AgeEstimator(ENSEMBLE_DIR)
    except Exception as e:
        print(f"\n[CRITICAL ERROR] Failed to load models: {e}")
        return

    # 4. Get Images
    target_path = Path(sys.argv[1]) if len(sys.argv) > 1 else INPUT_DIR
    if target_path.is_file():
        images = [target_path]
    else:
        images = list(target_path.rglob("*.jpg")) + list(target_path.rglob("*.png"))

    print(f"\n   > Found {len(images)} images to process.\n")

    # 5. Main Loop
    with open(csv_file, "w") as f:
        f.write("Filename,Predicted_Age,Detection_Source\n")

        for i, img_path in enumerate(images):
            print(f"[{i+1}/{len(images)}] Processing: {img_path.name}")
            
            box, winning_model = detector.detect_best_box(str(img_path))
            
            if box is None:
                print("      > No otolith detected. Skipping.")
                continue
            
            final_crop = None
            
            if human_verification:
                result = human_verify_crop(img_path, box)
                if isinstance(result, str) and result == "QUIT":
                    print("\n[STOP] User pressed ESC. Exiting...")
                    sys.exit(0)
                
                final_crop = result
                if final_crop is None:
                    print("      > Skipped by user.")
                    continue
            else:
                final_crop = perform_automatic_crop(img_path, box)
                if final_crop is None:
                    print("      > Error reading image.")
                    continue

            # Save Crop (Temp)
            crop_save_path = crops_dir / f"crop_{img_path.name}"
            cv2.imwrite(str(crop_save_path), final_crop)

            # Predict
            raw_age = age_model.predict_age(final_crop)
            age = round(raw_age, 2)
            
            print(f"      > Predicted Age: {age}")

            # Write to CSV (Temp)
            f.write(f"{img_path.name},{age},{winning_model}\n")
            f.flush()

    # 6. Finalize (Excel + Cleanup)
    print("\n   > Generating Excel file...")
    try:
        df = pd.read_csv(csv_file)
        df.to_excel(xlsx_file, index=False)
        print(f"Done! Excel saved to: output/{xlsx_file.name}")
        
        # --- CLEANUP LOGIC ---
        if not keep_intermediate:
            print("   > Cleaning up intermediate files...")
            try:
                # Delete CSV
                if csv_file.exists():
                    csv_file.unlink()
                # Delete Crops Folder
                if crops_dir.exists() and crops_dir.is_dir():
                    shutil.rmtree(crops_dir)
                print("   > Cleanup complete (deleted crops/ & csv).")
            except Exception as clean_err:
                print(f"⚠️ Warning: Cleanup failed: {clean_err}")
                
    except Exception as e:
        print(f"Could not create Excel file: {e}")
        print(f"   (Data preserved in {csv_file.name})")

if __name__ == "__main__":
    main()