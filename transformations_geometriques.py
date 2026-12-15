from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

DOSSIER = Path(__file__).parent

img = cv2.imread(str(DOSSIER / "Cameraman.jpg.jpeg"), cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_CUBIC)
h, w = img.shape

# 1. Translation : matrice [[1, 0, tx], [0, 1, ty]], tx vers la droite, ty vers le bas
M_translation = np.float32([[1, 0, 80], [0, 1, 40]])
translation = cv2.warpAffine(img, M_translation, (w, h))

# 2. Rotation de 30 degres autour du centre (angle positif = sens anti-horaire)
M_rotation = cv2.getRotationMatrix2D((w / 2, h / 2), 30, 1.0)
rotation = cv2.warpAffine(img, M_rotation, (w, h))

# 3. Reduction a 128x128 (INTER_AREA est conseille pour reduire)
reduite = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)

images = {
    f"Originale {w}x{h}": img,
    "Translation (80, 40)": translation,
    "Rotation 30°": rotation,
    "Réduite x0,25 (128x128)": reduite,
}

fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
for ax, (titre, im) in zip(axes, images.items()):
    ax.imshow(im, cmap="gray", vmin=0, vmax=255)
    ax.set_title(titre, fontweight="bold")
    ax.axis("off")
fig.tight_layout()
(DOSSIER / "resultats").mkdir(exist_ok=True)
fig.savefig(DOSSIER / "resultats" / "transformations_geometriques.png", dpi=100, bbox_inches="tight")
plt.show()
