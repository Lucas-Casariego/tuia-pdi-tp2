"""Problema 1: detección y clasificación de monedas y dados."""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = Path(__file__).parent / "data"
OUTPUT_DIR = Path(__file__).parent / "outputs"
IMG_PATH = DATA_DIR / "monedas.jpg"

K_APERTURA = 61
AREA_MIN = 20000        # Umbral de área


def cargar_imagen(ruta):
    img = cv2.imread(str(ruta))
    if img is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {ruta}")
    return img


def guardar_figura(fig, nombre):
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / nombre, dpi=150)
    print(f"  -> outputs/{nombre}")


def elipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def rellenar_huecos(img):
    # Igual que imfillhole_v2 de la cátedra
    inundada = img.copy()
    h, w = img.shape
    mascara = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(inundada, mascara, (0, 0), 255)
    return img | cv2.bitwise_not(inundada)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    img = cargar_imagen(IMG_PATH)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gris_suav = cv2.GaussianBlur(gris, (9, 9), 2)
    H, W = gris.shape
    print(f"Imagen {IMG_PATH.name}: {W} x {H} px")

    fig, axs = plt.subplots(1, 2, figsize=(15, 5.5), sharex=True, sharey=True)
    axs[0].imshow(img_rgb)
    axs[0].set_title("Original")
    axs[1].imshow(gris_suav, cmap="gray")
    axs[1].set_title("Escala de grises + GaussianBlur 9x9, sigma = 2")
    for ax in axs:
        ax.axis("off")
    guardar_figura(fig, "p1_01_original.png")

    # --- Umbralado con Otsu ---
    umbral, binaria = cv2.threshold(gris_suav, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    rellena = rellenar_huecos(binaria)
    apertura = cv2.morphologyEx(rellena, cv2.MORPH_OPEN, elipse(K_APERTURA))
    print("\n[1] Umbralado")
    print(f"  Umbral de Otsu: {umbral:.0f}")
    print(f"  Relleno de huecos y apertura con elipse de {K_APERTURA} px")

    fig, axs = plt.subplots(1, 3, figsize=(18, 5), sharex=True, sharey=True)
    axs[0].imshow(binaria, cmap="gray")
    axs[0].set_title(f"Otsu (umbral {umbral:.0f})")
    axs[1].imshow(rellena, cmap="gray")
    axs[1].set_title("Relleno de huecos")
    axs[2].imshow(apertura, cmap="gray")
    axs[2].set_title(f"Apertura con elipse {K_APERTURA}")
    for ax in axs:
        ax.axis("off")
    guardar_figura(fig, "p1_02_mascara.png")

    # --- Componentes ---
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(apertura, connectivity=8)
    objetos = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < AREA_MIN or x == 0 or y == 0 or x + w == W or y + h == H:
            continue
        objetos.append((x, y, w, h))
    print("\n[2] Componentes conectadas")
    print(f"  {n - 1} componentes en la máscara; {len(objetos)} con área >= {AREA_MIN} px que no tocan el borde")

    etiquetas_norm = np.uint8(255 / (n - 1) * etiquetas)
    color = cv2.cvtColor(cv2.applyColorMap(etiquetas_norm, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    color[etiquetas == 0] = 0
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(color)
    for num, (x, y, w, h) in enumerate(objetos, start=1):
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor="white", linewidth=1))
        ax.text(x, y - 30, str(num), color="white", fontsize=9)
    ax.set_title(f"Componentes conectadas: {n - 1} en la máscara, {len(objetos)} objetos")
    ax.axis("off")
    guardar_figura(fig, "p1_03_componentes.png")

    plt.show()


if __name__ == "__main__":
    main()
