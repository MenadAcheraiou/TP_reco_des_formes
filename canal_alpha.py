from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

DOSSIER = Path(__file__).parent

# 1. Charger l'image et la passer en RGB
bgr = cv2.imread(str(DOSSIER / "astronaute.jpg.jpeg"))
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
h, w = rgb.shape[:2]

# 2. Canal alpha artificiel : 0 a gauche (transparent), 255 a droite (opaque)
ligne = np.linspace(0, 255, w).astype(np.uint8)
alpha = np.tile(ligne, (h, 1))  # on repete la meme ligne sur toute la hauteur

# 3. Combiner R, G, B et alpha en une image RGBA (4 canaux)
r, g, b = cv2.split(rgb)
rgba = cv2.merge([r, g, b, alpha])

fig, axes = plt.subplots(1, 2, figsize=(10, 6))

# 4. Image RGBA sur un fond vert : la ou alpha est faible, on voit le fond
axes[0].set_facecolor("green")
axes[0].imshow(rgba)
axes[0].set_title("Image RGBA composée sur fond vert")
axes[0].set_xticks([])
axes[0].set_yticks([])

# 5. Le canal alpha seul, en niveaux de gris
axes[1].imshow(alpha, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("Canal alpha : 0 = transparent, 255 = opaque")
axes[1].axis("off")

fig.tight_layout()
(DOSSIER / "resultats").mkdir(exist_ok=True)
fig.savefig(DOSSIER / "resultats" / "canal_alpha.png", dpi=100, bbox_inches="tight")
plt.show()
