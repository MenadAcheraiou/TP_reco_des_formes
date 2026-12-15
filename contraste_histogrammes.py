from pathlib import Path

import cv2
import matplotlib.pyplot as plt

DOSSIER = Path(__file__).parent

img = cv2.imread(str(DOSSIER / "Cameraman.jpg.jpeg"), cv2.IMREAD_GRAYSCALE)

# convertScaleAbs calcule  a * pixel + b  puis coupe le resultat entre 0 et 255.
# a < 1 resserre les niveaux de gris, b les decale vers le clair.
images = {
    "Bien contrastée": img,
    "Sombre": cv2.convertScaleAbs(img, alpha=0.35, beta=0),
    "Claire": cv2.convertScaleAbs(img, alpha=0.35, beta=160),
    "Faible contraste": cv2.convertScaleAbs(img, alpha=0.35, beta=85),
}

fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for i, (titre, im) in enumerate(images.items()):
    print(f"{titre:17s} min {im.min():3d}  max {im.max():3d}  "
          f"moyenne {im.mean():6.1f}  ecart-type {im.std():5.1f}")

    # Ligne 1 : l'image. vmin/vmax fixes pour que matplotlib ne re-etire pas le contraste
    axes[0, i].imshow(im, cmap="gray", vmin=0, vmax=255)
    axes[0, i].set_title(titre, fontweight="bold")
    axes[0, i].axis("off")

    # Ligne 2 : son histogramme, meme axe 0-255 pour pouvoir comparer
    axes[1, i].hist(im.ravel(), bins=256, range=(0, 256), color="#3b3f4a")
    axes[1, i].set_xlim(0, 255)
    axes[1, i].set_xticks([0, 128, 255])
    axes[1, i].set_yticks([])
    for cote in ("top", "right", "left"):
        axes[1, i].spines[cote].set_visible(False)

fig.tight_layout()
(DOSSIER / "resultats").mkdir(exist_ok=True)
fig.savefig(DOSSIER / "resultats" / "contraste_histogrammes.png", dpi=100, bbox_inches="tight")
plt.show()
