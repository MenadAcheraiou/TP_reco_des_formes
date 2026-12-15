from pathlib import Path

import cv2
import matplotlib.pyplot as plt

DOSSIER = Path(__file__).parent
TAILLE = 512  # taille d'affichage commune

# Le fichier est un BMP malgre l'extension .jpeg : OpenCV lit le contenu, pas l'extension.
img = cv2.imread(str(DOSSIER / "Cameraman.jpg.jpeg"), cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (TAILLE, TAILLE), interpolation=cv2.INTER_CUBIC)  # 256 -> 512

# Echantillonnage : on reduit le nombre de pixels, puis on agrandit a 512x512
# au plus proche voisin pour que chaque pixel devienne un carre visible.
echantillons = {}
for t in (512, 128, 32, 16):
    petite = cv2.resize(img, (t, t), interpolation=cv2.INTER_AREA)
    echantillons[f"{t}×{t} pixels"] = cv2.resize(
        petite, (TAILLE, TAILLE), interpolation=cv2.INTER_NEAREST)

# Quantification : on garde tous les pixels mais on limite le nombre de niveaux de gris.
# Chaque pixel est ramene au milieu de son intervalle de largeur 256 / n.
quantifiees = {}
for n, bits in ((256, 8), (16, 4), (4, 2), (2, 1)):
    pas = 256 // n
    quantifiees[f"{n} niveaux ({bits} bit{'s' if bits > 1 else ''})"] = img // pas * pas + pas // 2

fig, axes = plt.subplots(2, 4, figsize=(16, 8.5))
for ligne, nom, images in ((0, "Échantillonnage", echantillons), (1, "Quantification", quantifiees)):
    for ax, (titre, im) in zip(axes[ligne], images.items()):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(titre, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    axes[ligne, 0].set_ylabel(nom, fontweight="bold", fontsize=12)

fig.tight_layout()
(DOSSIER / "resultats").mkdir(exist_ok=True)
fig.savefig(DOSSIER / "resultats" / "echantillonnage_quantification.png", dpi=100, bbox_inches="tight")
plt.show()
