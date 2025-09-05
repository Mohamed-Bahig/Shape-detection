import cv2
import numpy as np


img_path = r"E:\Collage\MIA\Task 11\Task 11.3\Shap detection\test_image.jpg"

img = cv2.imread(img_path)
if img is None:
    raise FileNotFoundError("Image not found: " + img_path)

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# Parameters
area_thresh = 500
approx_epsilon = 0.02
morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))


color_ranges = {
    'red1':   ((0, 90, 60),   (8, 255, 255)),
    'red2':   ((170,90,60),   (179,255,255)),
    'yellow': ((15,120,120),  (40,255,255)),   # tuned yellow
    'green':  ((36,80,80),    (85,255,255)),
    'blue':   ((85,70,60),    (130,255,255))
}

# Masks
masks = {}
for name, (low, high) in color_ranges.items():
    low = np.array(low, dtype=np.uint8)
    high = np.array(high, dtype=np.uint8)
    mask = cv2.inRange(hsv, low, high)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, morph_kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  morph_kernel)
    masks[name] = mask

# Merge red
masks['red'] = cv2.bitwise_or(masks.pop('red1'), masks.pop('red2'))

# Detection
out = img.copy()
detections = []
for color, mask in masks.items():
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        area = cv2.contourArea(c)
        if area < area_thresh:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, approx_epsilon * peri, True)
        verts = len(approx)

        if verts == 3:
            shape = "Triangle"
        elif verts == 4:
            rect = cv2.minAreaRect(approx)
            (w, h) = rect[1]
            if w == 0 or h == 0:
                shape = "Rectangle"
            else:
                ar = max(w,h)/(min(w,h)+1e-6)
                shape = "Square" if 0.85 <= ar <= 1.15 else "Rectangle"
        else:
            circularity = 4 * np.pi * area / (peri*peri) if peri > 0 else 0
            shape = "Circle" if circularity > 0.65 else "Polygon"

        M = cv2.moments(c)
        cx = int(M["m10"]/M["m00"]) if M["m00"] != 0 else 0
        cy = int(M["m01"]/M["m00"]) if M["m00"] != 0 else 0

        detections.append((color, shape, int(area), (cx,cy), verts))
        cv2.drawContours(out, [c], -1, (0,255,0), 2)
        cv2.putText(out, f"{color} {shape}", (cx-50, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)

# Save
cv2.imwrite("output_detected.jpg", out)
print("Done — saved as output_detected.jpg")
print("Detections:", detections)
