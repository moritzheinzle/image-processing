import cv2
import numpy as np
import matplotlib.pyplot as plt


# ==========================
# Tuning parameters
# ==========================
BLACK_HSV_LOWER = np.array([0, 0, 0])       # Schwarz Hue/Saturation/Value lower
BLACK_HSV_UPPER = np.array([179, 176, 77])  # Schwarz Hue/Saturation/Value upper
MIN_CONTOUR_AREA = 50                        # Minimum area to consider a contour
CONTOUR_THICKNESS = 1                        # Thickness of contour lines
BBOX_THICKNESS = 2                           # Thickness of bounding boxes
AREA_WEIGHT = 1.0                            # Gewichtung für die Fläche
CENTER_WEIGHT = 2.0                          # Gewichtung für die Zentrierung

# ==========================
# Load image
# ==========================
img = cv2.imread("test-images/training/00224.jpg.5of1ncqo.ingestion-85f998989f-sb8tm.jpg")
h_img, w_img = img.shape[:2]
center_img = np.array([w_img/2, h_img/2])

# ==========================
# Convert to HSV and create black mask
# ==========================
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
mask_black = cv2.inRange(hsv, BLACK_HSV_LOWER, BLACK_HSV_UPPER)

# Remove small noise
kernel = np.ones((3,3), np.uint8)
mask_black = cv2.morphologyEx(mask_black, cv2.MORPH_OPEN, kernel)

# ==========================
# Find contours
# ==========================
contours, _ = cv2.findContours(mask_black, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
img_copy = img.copy()

best_score = -1
best_contour = None

for i, cnt in enumerate(contours):
    area = cv2.contourArea(cnt)
    if area > MIN_CONTOUR_AREA:
        # Bounding box
        x, y, w, h = cv2.boundingRect(cnt)
        cx, cy = x + w/2, y + h/2
        dist = np.linalg.norm(center_img - np.array([cx, cy]))

        # Normalisierte Werte
        norm_area = area / (w_img * h_img)              # zwischen 0 und 1
        norm_center = 1 - dist / np.linalg.norm(center_img)  # 1 = perfekt im Zentrum

        score = AREA_WEIGHT * norm_area + CENTER_WEIGHT * norm_center

        print(f"Contour {i}: Area={area:.1f}, Center=({cx:.1f},{cy:.1f}), Score={score:.4f}")

        if score > best_score:
            best_score = score
            best_contour = cnt

        # Debug: zeichnen
        cv2.drawContours(img_copy, [cnt], -1, (0, 255, 0), CONTOUR_THICKNESS)
        cv2.rectangle(img_copy, (x, y), (x+w, y+h), (255, 0, 0), BBOX_THICKNESS)

print(f"Best contour selected with score {best_score:.4f}")

# ==========================
# Zoom on best contour (Original Pixel-Density)
# ==========================
x, y, w, h = cv2.boundingRect(best_contour)
zoomed_contour = np.ones((h, w, 3), dtype=np.uint8) * 255
cv2.drawContours(zoomed_contour, [best_contour - [x, y]], -1, (0,0,0), CONTOUR_THICKNESS)

# ==========================
# Display
# ==========================
def to_rgb(image):
    return image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

axes[0,0].imshow(to_rgb(img))
axes[0,0].set_title("Original")
axes[0,0].axis('off')

axes[0,1].imshow(mask_black, cmap='gray')
axes[0,1].set_title("Black Mask")
axes[0,1].axis('off')

axes[1,0].imshow(to_rgb(img_copy))
axes[1,0].set_title("Contours + Bounding Boxes")
axes[1,0].axis('off')

# Wichtig: kein resize – Original Pixel behalten
axes[1,1].imshow(to_rgb(zoomed_contour))
axes[1,1].set_title("Best Contour (Original Pixels)")
axes[1,1].axis('off')

plt.tight_layout()
plt.show()
