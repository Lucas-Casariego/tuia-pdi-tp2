"""Problema 1: detección y clasificación de monedas y dados."""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = Path(__file__).parent / "data"
OUTPUT_DIR = Path(__file__).parent / "outputs"
IMG_PATH = DATA_DIR / "monedas.jpg"

CANNY_T1 = 50
CANNY_T2 = 150
K_CLAUSURA = 25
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


def segmentar_objetos(gris_suav):
    etapas = {}
    etapas["canny"] = cv2.Canny(gris_suav, CANNY_T1, CANNY_T2)
    etapas["bordes_cerrados"] = cv2.morphologyEx(etapas["canny"], cv2.MORPH_CLOSE, elipse(K_CLAUSURA))
    etapas["rellena"] = rellenar_huecos(etapas["bordes_cerrados"])
    etapas["apertura"] = cv2.morphologyEx(etapas["rellena"], cv2.MORPH_OPEN, elipse(K_APERTURA))
    return etapas


def describir_objetos(mascara):
    n, etiquetas, stats, centroides = cv2.connectedComponentsWithStats(mascara, connectivity=8)
    H, W = mascara.shape
    objetos = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < AREA_MIN or x == 0 or y == 0 or x + w == W or y + h == H:
            continue
        recorte = (etiquetas[y:y + h, x:x + w] == i).astype(np.uint8)
        contornos, _ = cv2.findContours(recorte, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE, offset=(int(x), int(y)))
        contorno = max(contornos, key=cv2.contourArea)
        objetos.append({
            "caja": (x, y, w, h),
            "area": int(area),
            "centro": centroides[i],
            "contorno": contorno,
        })
    return n - 1, etiquetas, objetos


def mostrar_componentes(etiquetas, n, objetos):
    etiquetas_norm = np.uint8(255 / n * etiquetas)
    color = cv2.cvtColor(cv2.applyColorMap(etiquetas_norm, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    color[etiquetas == 0] = 0
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(color)
    for num, obj in enumerate(objetos, start=1):
        x, y, w, h = obj["caja"]
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor="white", linewidth=1))
        ax.text(x, y - 30, str(num), color="white", fontsize=9)
    ax.set_title(f"Componentes conectadas: {n} en la máscara, {len(objetos)} objetos tras filtrar por área y borde")
    ax.axis("off")
    return fig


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

    # --- Bordes y máscara ---
    etapas = segmentar_objetos(gris_suav)
    print("\n[1] Bordes y máscara")
    print(f"  Canny con umbrales {CANNY_T1} y {CANNY_T2}; clausura con elipse de {K_CLAUSURA} px")
    print(f"  Relleno de huecos y apertura con elipse de {K_APERTURA} px")

    fig, axs = plt.subplots(1, 2, figsize=(15, 5.5), sharex=True, sharey=True)
    axs[0].imshow(etapas["canny"], cmap="gray")
    axs[0].set_title(f"Canny ({CANNY_T1}, {CANNY_T2})")
    axs[1].imshow(etapas["bordes_cerrados"], cmap="gray")
    axs[1].set_title(f"Clausura con elipse {K_CLAUSURA}")
    for ax in axs:
        ax.axis("off")
    guardar_figura(fig, "p1_02_bordes.png")

    fig, axs = plt.subplots(1, 2, figsize=(15, 5.5), sharex=True, sharey=True)
    axs[0].imshow(etapas["rellena"], cmap="gray")
    axs[0].set_title("Relleno de huecos")
    axs[1].imshow(etapas["apertura"], cmap="gray")
    axs[1].set_title(f"Apertura con elipse {K_APERTURA}")
    for ax in axs:
        ax.axis("off")
    guardar_figura(fig, "p1_03_mascara.png")

    # --- Componentes ---
    n, etiquetas, objetos = describir_objetos(etapas["apertura"])
    print("\n[2] Componentes conectadas")
    print(f"  {n} componentes en la máscara; {len(objetos)} con área >= {AREA_MIN} px que no tocan el borde")
    guardar_figura(mostrar_componentes(etiquetas, n, objetos), "p1_04_componentes.png")

    plt.show()


if __name__ == "__main__":
    main()
