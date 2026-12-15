from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

DOSSIER = Path(__file__).parent
SEUIL = 128  # seuil choisi pour la binarisation

# OpenCV lit en BGR, matplotlib affiche en RGB
bgr = cv2.imread(str(DOSSIER / "astronaute.jpg.jpeg"))
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

# Gris sur 8 bits (valeurs de 0 a 255)
gris = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

# Binaire sur 1 bit : 1 si gris > SEUIL, sinon 0
_, binaire = cv2.threshold(gris, SEUIL, 1, cv2.THRESH_BINARY)

# Chaque canal garde sa couleur : on met les deux autres a zero
canaux = []
for i in range(3):
    c = np.zeros_like(rgb)
    c[:, :, i] = rgb[:, :, i]
    canaux.append(c)

images = [
    ("Originale (RGB)", rgb, None),
    ("Gris 8 bits", gris, "gray"),
    (f"Binaire 1 bit (seuil {SEUIL})", binaire, "gray"),
    ("Canal R", canaux[0], None),
    ("Canal G", canaux[1], None),
    ("Canal B", canaux[2], None),
]

fig, axes = plt.subplots(1, 6, figsize=(24, 5))
for ax, (titre, im, cmap) in zip(axes, images):
    ax.imshow(im, cmap=cmap)
    ax.set_title(titre)
    ax.axis("off")
fig.tight_layout()
(DOSSIER / "resultats").mkdir(exist_ok=True)
fig.savefig(DOSSIER / "resultats" / "astronaute_6_resultats.png", dpi=100, bbox_inches="tight")
plt.show()
