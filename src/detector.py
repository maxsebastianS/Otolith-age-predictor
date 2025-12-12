import cv2
from ultralytics import YOLO

class EnsembleDetector:
    def __init__(self, path_small, path_big):
        print("Loading Detection Models...")
        # Load models (CPU compatible)
        self.model_small = YOLO(path_small)
        self.model_big = YOLO(path_big)

    def detect_best_box(self, img_path):
        """
        Runs both models. Returns the bounding box from the model 
        with the highest confidence score.
        """
        # 1. Run Inference (Silent Mode)
        res_small = self.model_small(img_path, conf=0.25, verbose=False)[0]
        res_big = self.model_big(img_path, conf=0.25, verbose=False)[0]

        # 2. Extract Confidence and Box for Small Model
        conf_small = 0.0
        box_small = None
        if len(res_small.boxes) > 0:
            # Get the single box with highest confidence
            best_idx = res_small.boxes.conf.argmax()
            conf_small = res_small.boxes.conf[best_idx].item()
            box_small = res_small.boxes.xyxy[best_idx].cpu().numpy().astype(int)

        # 3. Extract Confidence and Box for Big Model
        conf_big = 0.0
        box_big = None
        if len(res_big.boxes) > 0:
            best_idx = res_big.boxes.conf.argmax()
            conf_big = res_big.boxes.conf[best_idx].item()
            box_big = res_big.boxes.xyxy[best_idx].cpu().numpy().astype(int)

        # 4. Print Detailed Report (User Request)
        print(f"   > YOLO Big detected otolith for: {conf_big:.2f} ({conf_big*100:.1f}%)")
        print(f"   > YOLO Small detected otolith for: {conf_small:.2f} ({conf_small*100:.1f}%)")

        # 5. Decision Logic
        if conf_small > conf_big and box_small is not None:
            print("   > Decision: Crop by SMALL model")
            return box_small, "small_model"
        
        elif conf_big > 0 and box_big is not None:
            print("   > Decision: Crop by BIG model")
            return box_big, "big_model"
        
        # Fallback if both are 0.0 (No detection)
        return None, None