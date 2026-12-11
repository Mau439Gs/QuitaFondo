import os
import numpy as np
from PIL import Image
import pymupdf

nombre = input("Ingresa el nombre del documento en la carpeta: ").strip()
if not nombre.lower().endswith(".pdf"):
    nombre += ".pdf"

base_name = os.path.splitext(nombre)[0]
doc = pymupdf.open(nombre)

for i, page in enumerate(doc):
    pix = page.get_pixmap(dpi=300, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, pix.n
    )
    rgb = img[:, :, :3].astype(np.float32)

    alpha = 255.0 - rgb.min(axis=2)
    alpha = np.where(alpha < 8, 0, alpha) 
    alpha_3d = alpha[:, :, None]

    safe_alpha = np.where(alpha_3d > 0, alpha_3d, 1.0)
    color = np.where(
        alpha_3d > 0,
        255.0 - (255.0 - rgb) * 255.0 / safe_alpha,
        255.0,
    )
    color = np.clip(color, 0, 255)

    out = np.dstack([color, alpha]).astype(np.uint8)
    Image.fromarray(out, "RGBA").save(f"{base_name}_p{i + 1}_300.png")

doc.close()