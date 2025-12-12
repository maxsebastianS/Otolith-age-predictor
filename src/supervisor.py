import cv2
import numpy as np

# --- COLORS (BGR) ---
COLOR_RED = (0, 0, 255)
COLOR_YELLOW = (0, 255, 255)
COLOR_GREEN = (0, 255, 0)
COLOR_BLACK = (0, 0, 0)
COLOR_WHITE = (255, 255, 255)

# --- CUSTOM MOUSE HANDLER ---
class BoxSelector:
    """Helper class to handle manual box drawing with custom colors."""
    def __init__(self, window_name, image):
        self.window_name = window_name
        self.image = image.copy()
        self.drawing = False
        self.start_point = (-1, -1)
        self.end_point = (-1, -1)
        self.confirmed_box = None

    def mouse_callback(self, event, x, y, flags, param):
        h, w = self.image.shape[:2]
        x, y = max(0, min(w, x)), max(0, min(h, y))

        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
            self.end_point = (x, y)

        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                self.end_point = (x, y)

        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.end_point = (x, y)
            x1, y1 = min(self.start_point[0], self.end_point[0]), min(self.start_point[1], self.end_point[1])
            x2, y2 = max(self.start_point[0], self.end_point[0]), max(self.start_point[1], self.end_point[1])
            
            if (x2 - x1) > 5 and (y2 - y1) > 5:
                self.confirmed_box = (x1, y1, x2, y2)

    def draw_box_with_crosshair(self, img, p1, p2):
        """Draws the box border and the internal crosshair lines."""
        # 1. Draw Border (Thicker)
        cv2.rectangle(img, p1, p2, COLOR_YELLOW, 2)
        
        # 2. Draw Crosshair (Thinner)
        # Calculate midpoints
        mid_x = (p1[0] + p2[0]) // 2
        mid_y = (p1[1] + p2[1]) // 2
        
        # Horizontal line
        cv2.line(img, (p1[0], mid_y), (p2[0], mid_y), COLOR_YELLOW, 1)
        # Vertical line
        cv2.line(img, (mid_x, p1[1]), (mid_x, p2[1]), COLOR_YELLOW, 1)

    def run(self):
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        
        while True:
            display = self.image.copy()
            
            # Banner
            cv2.rectangle(display, (0, 0), (display.shape[1], 100), COLOR_BLACK, -1)
            cv2.putText(display, "DRAW BOX with mouse (Yellow).", (30, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, COLOR_YELLOW, 2)
            cv2.putText(display, "ENTER: Confirm | c: Clear | ESC: Cancel", (30, 90), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, COLOR_YELLOW, 2)

            # Draw Dynamic Box (Dragging)
            if self.drawing and self.start_point != (-1, -1):
                self.draw_box_with_crosshair(display, self.start_point, self.end_point)
            
            # Draw Static Box (Confirmed)
            elif self.confirmed_box:
                p1 = (self.confirmed_box[0], self.confirmed_box[1])
                p2 = (self.confirmed_box[2], self.confirmed_box[3])
                self.draw_box_with_crosshair(display, p1, p2)

            cv2.imshow(self.window_name, display)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == 13 or key == 32: # Enter
                if self.confirmed_box:
                    return self.confirmed_box
            elif key == ord('c'): # Clear
                self.confirmed_box = None
                self.start_point = (-1, -1)
                self.drawing = False
            elif key == 27: # Cancel
                return None

# --- MAIN LOGIC ---
def human_verify_crop(image_path, box):
    img = cv2.imread(str(image_path))
    if img is None:
        return None

    h, w = img.shape[:2]
    window_name = "Otolith Supervisor"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    
    if h > 900:
        cv2.resizeWindow(window_name, int(w * 900/h), 900)

    active_box = box 
    
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 1.2
    THICKNESS = 2

    while True:
        # --- STATE 1: AI PROPOSAL VIEW ---
        display_img = img.copy()

        if active_box is not None:
            x1, y1, x2, y2 = active_box
            cv2.rectangle(display_img, (x1, y1), (x2, y2), COLOR_GREEN, 3)
            cv2.putText(display_img, "AI Proposal", (x1, y1-15), FONT, 0.8, COLOR_GREEN, 2)

        cv2.rectangle(display_img, (0, 0), (w, 80), COLOR_BLACK, -1)
        text = "ENTER: Accept | 'r': Re-draw | 's': Skip | ESC: Quit"
        cv2.putText(display_img, text, (30, 50), FONT, FONT_SCALE, COLOR_GREEN, THICKNESS)

        cv2.imshow(window_name, display_img)
        
        key = cv2.waitKey(0) & 0xFF
        
        if key == 27: # ESC -> Quit
            cv2.destroyAllWindows()
            return "QUIT"

        elif key == 13 or key == 32: # Enter -> Accept
            if active_box is None: continue
            final_box = active_box
            break
        
        elif key == ord('s'): # Skip
            final_box = None
            break

        # --- STATE 2: MANUAL DRAWING ---
        elif key == ord('r'):
            selector = BoxSelector(window_name, img)
            manual_result = selector.run()
            
            if manual_result is not None:
                manual_box = manual_result
                
                # --- STATE 3: CONFIRMATION PREVIEW ---
                while True:
                    preview = img.copy()
                    x1, y1, x2, y2 = manual_box
                    
                    # Draw Final Yellow Box with Crosshair
                    mid_x = (x1 + x2) // 2
                    mid_y = (y1 + y2) // 2
                    cv2.rectangle(preview, (x1, y1), (x2, y2), COLOR_YELLOW, 3)
                    cv2.line(preview, (x1, mid_y), (x2, mid_y), COLOR_YELLOW, 1)
                    cv2.line(preview, (mid_x, y1), (mid_x, y2), COLOR_YELLOW, 1)
                    
                    cv2.rectangle(preview, (0, 0), (w, 80), COLOR_BLACK, -1)
                    cv2.putText(preview, "ENTER: Confirm | 'c': Cancel | ESC: Quit", (30, 50), 
                                FONT, FONT_SCALE, COLOR_YELLOW, THICKNESS)
                    
                    cv2.imshow(window_name, preview)
                    k2 = cv2.waitKey(0) & 0xFF
                    
                    if k2 == 13 or k2 == 32: # Confirm
                        final_box = manual_box
                        cv2.destroyAllWindows()
                        fx1, fy1, fx2, fy2 = final_box
                        return img[fy1:fy2, fx1:fx2]
                    
                    elif k2 == ord('c'): # Cancel
                        break # Back to AI view
                        
                    elif k2 == 27: # Quit
                        cv2.destroyAllWindows()
                        return "QUIT"
            else:
                continue

    cv2.destroyAllWindows()
    
    if final_box is not None:
        x1, y1, x2, y2 = final_box
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        return img[y1:y2, x1:x2]
    
    return None