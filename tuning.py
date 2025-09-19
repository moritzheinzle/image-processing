import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# Bild laden und in HSV umwandeln
img = cv2.imread("test-images/training/00020.jpg.5of1neid.ingestion-85f998989f-sld8l.jpg")
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# Anfangswerte
hL_init, hH_init = 0, 179
sL_init, sH_init = 0, 50
vL_init, vH_init = 0, 70


# Maske erzeugen
def get_mask(hL, hH, sL, sH, vL, vH):
    lower = np.array([hL, sL, vL])
    upper = np.array([hH, sH, vH])
    return cv2.inRange(hsv, lower, upper)


# Start-Maske
mask = get_mask(hL_init, hH_init, sL_init, sH_init, vL_init, vH_init)

# Plot Setup
fig, (ax_img, ax_mask) = plt.subplots(1, 2, figsize=(10, 5))
plt.subplots_adjust(left=0.25, bottom=0.35)

ax_img.set_title("Original")
ax_img.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
ax_img.axis("off")

ax_mask.set_title("Mask")
mask_img = ax_mask.imshow(mask, cmap="gray")
ax_mask.axis("off")

# Slider Achsen
axcolor = "lightgoldenrodyellow"
ax_hL = plt.axes([0.25, 0.25, 0.65, 0.03], facecolor=axcolor)
ax_hH = plt.axes([0.25, 0.21, 0.65, 0.03], facecolor=axcolor)
ax_sL = plt.axes([0.25, 0.17, 0.65, 0.03], facecolor=axcolor)
ax_sH = plt.axes([0.25, 0.13, 0.65, 0.03], facecolor=axcolor)
ax_vL = plt.axes([0.25, 0.09, 0.65, 0.03], facecolor=axcolor)
ax_vH = plt.axes([0.25, 0.05, 0.65, 0.03], facecolor=axcolor)

# Slider Objekte
s_hL = Slider(ax_hL, "H_low", 0, 179, valinit=hL_init, valstep=1)
s_hH = Slider(ax_hH, "H_high", 0, 179, valinit=hH_init, valstep=1)
s_sL = Slider(ax_sL, "S_low", 0, 255, valinit=sL_init, valstep=1)
s_sH = Slider(ax_sH, "S_high", 0, 255, valinit=sH_init, valstep=1)
s_vL = Slider(ax_vL, "V_low", 0, 255, valinit=vL_init, valstep=1)
s_vH = Slider(ax_vH, "V_high", 0, 255, valinit=vH_init, valstep=1)


# Update-Funktion
def update(val):
    hL = int(s_hL.val)
    hH = int(s_hH.val)
    sL = int(s_sL.val)
    sH = int(s_sH.val)
    vL = int(s_vL.val)
    vH = int(s_vH.val)

    new_mask = get_mask(hL, hH, sL, sH, vL, vH)
    mask_img.set_data(new_mask)
    fig.canvas.draw_idle()


# Slider verbinden
for s in [s_hL, s_hH, s_sL, s_sH, s_vL, s_vH]:
    s.on_changed(update)

plt.show()
