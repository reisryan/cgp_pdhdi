import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from zipfile import ZipFile
from roifile import ImagejRoi

imagem_path = "../train_x/NVA_19-002.MelanLizaV10_2.S1528447.P4595.png"
zip_path = "NVA_19-002.MelanLizaV10_2.S1528447.P4595.zip"

imagem = cv2.imread(imagem_path)
imagem = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)

sobreposicao = imagem.copy()

with ZipFile(zip_path) as z:
    for nome in z.namelist():
        if nome.lower().endswith(".roi"):
            roi = ImagejRoi.frombytes(z.read(nome))

            coordenadas = roi.coordinates()

            if coordenadas is not None and len(coordenadas) > 0:
                pontos = np.array(coordenadas, dtype=np.int32)
                cv2.polylines(
                    sobreposicao,
                    [pontos],
                    True,
                    (255, 0, 0),
                    3
                )

fig, ax = plt.subplots(1, 2, figsize=(14, 7))

ax[0].imshow(imagem)
ax[0].set_title("Imagem original")

ax[1].imshow(sobreposicao)
ax[1].set_title("Imagem com os 9 ROIs")

for a in ax:
    a.axis("off")

plt.tight_layout()
plt.savefig("rois_visualizados.png", dpi=150)

