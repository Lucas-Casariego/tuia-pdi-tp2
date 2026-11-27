"""Problema 1: detección y clasificación de monedas y dados."""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = Path(__file__).parent / "data"
OUTPUT_DIR = Path(__file__).parent / "outputs"
IMG_PATH = DATA_DIR / "monedas.jpg"

# Fondo: mediana grande sobre la imagen achicada 8 veces
FONDO_ESCALA = 8
FONDO_KSIZE = 101
CLARO_TH = 40           # Umbral para gris - fondo

CANNY_T1 = 20
CANNY_T2 = 60
K_CLAUSURA = 25
K_APERTURA = 61
AREA_MIN = 20000        # Umbral de área

# Rectangularidad: un círculo da 0.785 y un cuadrado da 1
RECT_TH = 0.85

# Umbrales de área entre los tres tipos de moneda
AREA_10C_MAX = 75000
AREA_1P_MAX = 98000
COLORES_TIPO = {
    "10 centavos": (42, 120, 214),
    "1 peso": (235, 104, 52),
    "50 centavos": (27, 175, 122),
}

# Puntos de los dados. Los de las caras laterales salen ovalados y no pasan RHO_TH
PUNTO_AREA_REL = 0.01   # Área mínima de un punto (1% del dado)
RHO_TH = 0.8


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


def factor_forma(contorno):
    area = cv2.contourArea(contorno)
    perimetro = cv2.arcLength(contorno, True)
    return 4 * np.pi * area / perimetro**2


def graficar_original(img_rgb, gris_suav):
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.5), sharex=True, sharey=True)
    axs[0].imshow(img_rgb)
    axs[0].set_title("Original")
    axs[1].imshow(gris_suav, cmap="gray")
    axs[1].set_title("Escala de grises + GaussianBlur 9x9, σ = 2")
    for ax in axs:
        ax.axis("off")
    return fig


def estimar_fondo(gris):
    h, w = gris.shape
    chica = cv2.resize(gris, (w // FONDO_ESCALA, h // FONDO_ESCALA), interpolation=cv2.INTER_AREA)
    fondo = cv2.medianBlur(chica, FONDO_KSIZE)
    return cv2.resize(fondo, (w, h), interpolation=cv2.INTER_LINEAR)


def graficar_fondo(fondo, claros, mascara_claros):
    fig, axs = plt.subplots(1, 3, figsize=(18, 5), sharex=True, sharey=True)
    im = axs[0].imshow(fondo, cmap="gray", vmin=0, vmax=255)
    fig.colorbar(im, ax=axs[0], fraction=0.035)
    axs[0].set_title(f"Fondo estimado (mediana {FONDO_KSIZE} sobre la imagen a 1/{FONDO_ESCALA})")
    axs[1].imshow(claros, cmap="gray")
    axs[1].set_title("Gris - fondo (solo lo más claro)")
    axs[2].imshow(mascara_claros, cmap="gray")
    axs[2].set_title(f"Gris - fondo > {CLARO_TH}")
    for ax in axs:
        ax.axis("off")
    return fig


def segmentar_objetos(gris_suav, mascara_claros):
    etapas = {}
    etapas["canny"] = cv2.Canny(gris_suav, CANNY_T1, CANNY_T2)
    etapas["bordes_cerrados"] = cv2.morphologyEx(etapas["canny"], cv2.MORPH_CLOSE, elipse(K_CLAUSURA))

    # Canny no cierra bien los objetos de la zona clara, así que sumo la máscara de claros
    union = cv2.bitwise_or(etapas["bordes_cerrados"], mascara_claros)
    etapas["union"] = cv2.morphologyEx(union, cv2.MORPH_CLOSE, elipse(K_CLAUSURA))
    etapas["rellena"] = rellenar_huecos(etapas["union"])
    etapas["apertura"] = cv2.morphologyEx(etapas["rellena"], cv2.MORPH_OPEN, elipse(K_APERTURA))
    return etapas


def graficar_bordes(etapas):
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.5), sharex=True, sharey=True)
    axs[0].imshow(etapas["canny"], cmap="gray")
    axs[0].set_title(f"Canny ({CANNY_T1}, {CANNY_T2})")
    axs[1].imshow(etapas["bordes_cerrados"], cmap="gray")
    axs[1].set_title(f"Clausura con elipse {K_CLAUSURA}")
    for ax in axs:
        ax.axis("off")
    return fig


def graficar_mascara(etapas):
    fig, axs = plt.subplots(1, 3, figsize=(18, 5), sharex=True, sharey=True)
    axs[0].imshow(etapas["union"], cmap="gray")
    axs[0].set_title("Bordes cerrados OR claros, y clausura")
    axs[1].imshow(etapas["rellena"], cmap="gray")
    axs[1].set_title("Relleno de huecos")
    axs[2].imshow(etapas["apertura"], cmap="gray")
    axs[2].set_title(f"Apertura con elipse {K_APERTURA}")
    for ax in axs:
        ax.axis("off")
    return fig


def medir_objeto(etiquetas, i, caja):
    x, y, w, h = caja
    recorte = (etiquetas[y:y + h, x:x + w] == i).astype(np.uint8)
    contornos, _ = cv2.findContours(recorte, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE, offset=(int(x), int(y)))
    contorno = max(contornos, key=cv2.contourArea)
    (_, _), (ancho_r, alto_r), _ = cv2.minAreaRect(contorno)
    rect = cv2.contourArea(contorno) / (ancho_r * alto_r)
    return contorno, factor_forma(contorno), rect


def describir_objetos(mascara):
    n, etiquetas, stats, centroides = cv2.connectedComponentsWithStats(mascara, connectivity=8)
    H, W = mascara.shape
    objetos = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < AREA_MIN or x == 0 or y == 0 or x + w == W or y + h == H:
            continue
        contorno, rho, rect = medir_objeto(etiquetas, i, (x, y, w, h))
        objetos.append({
            "num": len(objetos) + 1,
            "caja": (x, y, w, h),
            "area": int(area),
            "centro": centroides[i],
            "contorno": contorno,
            "rho": rho,
            "rect": rect,
            "clase": "dado" if rect > RECT_TH else "moneda",
        })
    return n - 1, etiquetas, objetos


def mostrar_componentes(etiquetas, n, objetos):
    etiquetas_norm = np.uint8(255 / n * etiquetas)
    color = cv2.cvtColor(cv2.applyColorMap(etiquetas_norm, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    color[etiquetas == 0] = 0
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(color)
    for obj in objetos:
        x, y, w, h = obj["caja"]
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor="white", linewidth=1))
        ax.text(x, y - 30, str(obj["num"]), color="white", fontsize=9)
    ax.set_title(f"Componentes conectadas: {n} en la máscara, {len(objetos)} objetos tras filtrar por área y borde")
    ax.axis("off")
    return fig


def graficar_objetos(img_rgb, monedas, dados):
    salida = img_rgb.copy()
    for obj in monedas:
        cv2.drawContours(salida, [obj["contorno"]], -1, (0, 255, 255), 12)
    for obj in dados:
        cv2.drawContours(salida, [obj["contorno"]], -1, (255, 0, 255), 12)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(salida)
    for obj in monedas + dados:
        ax.text(*obj["centro"], f"ρ={obj['rho']:.2f}\nR={obj['rect']:.2f}", fontsize=7, ha="center", va="center",
                bbox={"facecolor": "white", "alpha": 0.8, "pad": 1})
    ax.set_title(f"Monedas en celeste ({len(monedas)}) y dados en magenta ({len(dados)})")
    ax.axis("off")
    return fig


def tipo_de_moneda(area):
    if area < AREA_10C_MAX:
        return "10 centavos"
    if area < AREA_1P_MAX:
        return "1 peso"
    return "50 centavos"


def color_mpl(tipo):
    return np.array(COLORES_TIPO[tipo]) / 255


def dibujar_monedas(img_rgb, monedas):
    salida = img_rgb.copy()
    for obj in monedas:
        cv2.drawContours(salida, [obj["contorno"]], -1, COLORES_TIPO[obj["tipo"]], 15)
    return salida


def graficar_monedas(img_rgb, monedas, cantidades):
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(dibujar_monedas(img_rgb, monedas))
    for tipo, cantidad in cantidades.items():
        ax.plot([], [], color=color_mpl(tipo), linewidth=4, label=f"{tipo}: {cantidad}")
    ax.legend(loc="lower left")
    ax.set_title(f"Monedas clasificadas por tipo ({len(monedas)} en total)")
    ax.axis("off")
    return fig


def graficar_areas(monedas):
    ordenadas = sorted(monedas, key=lambda obj: obj["area"])
    fig, ax = plt.subplots(figsize=(10, 5))
    for tipo in COLORES_TIPO:
        pos = [i for i, obj in enumerate(ordenadas) if obj["tipo"] == tipo]
        if not pos:
            continue
        alturas = [ordenadas[i]["area"] for i in pos]
        ax.bar(pos, alturas, width=0.7, color=color_mpl(tipo), label=f"{tipo} ({len(pos)})")
        ax.text(np.mean(pos), max(alturas) + 2500, tipo, ha="center", fontsize=9)
    for umbral in (AREA_10C_MAX, AREA_1P_MAX):
        ax.axhline(umbral, color="0.3", linestyle="--", linewidth=1)
        ax.text(-0.4, umbral + 1500, f"umbral {umbral} px", color="0.3", fontsize=8)
    ax.set_xticks(range(len(ordenadas)), [str(obj["num"]) for obj in ordenadas])
    ax.set_xlabel("Número de objeto (monedas ordenadas por área)")
    ax.set_ylabel("Área [px]")
    ax.set_ylim(0, 1.3 * ordenadas[-1]["area"])
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", ncol=3)
    ax.set_title("Área de cada moneda y umbrales entre tipos")
    return fig


def huecos_de_la_cara(recorte):
    umbral, cara = cv2.threshold(recorte, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Agrego un borde negro para que el floodFill arranque desde el fondo
    cara = cv2.copyMakeBorder(cara, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    huecos = cv2.bitwise_and(rellenar_huecos(cara), cv2.bitwise_not(cara))
    return umbral, cara, huecos


def filtrar_puntos(huecos, area_dado):
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(huecos, connectivity=8)
    candidatos = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < PUNTO_AREA_REL * area_dado:
            continue
        contornos, _ = cv2.findContours((etiquetas == i).astype(np.uint8), cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_NONE, offset=(-1, -1))
        rho = factor_forma(contornos[0])
        candidatos.append({"area": int(area), "rho": rho, "contorno": contornos[0], "contado": rho > RHO_TH})
    return candidatos, n - 1 - len(candidatos)


def contar_puntos(gris_suav, dado):
    x, y, w, h = dado["caja"]
    umbral, cara, huecos = huecos_de_la_cara(gris_suav[y:y + h, x:x + w])
    candidatos, ruido = filtrar_puntos(huecos, dado["area"])
    return {
        "umbral": umbral,
        "cara": cara[1:-1, 1:-1],
        "huecos": huecos[1:-1, 1:-1],
        "ruido": ruido,
        "candidatos": candidatos,
        "valor": sum(c["contado"] for c in candidatos),
    }


def graficar_dados(img_rgb, dados):
    fig, axs = plt.subplots(len(dados), 4, figsize=(14, 4 * len(dados)), squeeze=False)
    for fila, dado in zip(axs, dados):
        x, y, w, h = dado["caja"]
        recorte = img_rgb[y:y + h, x:x + w]
        analisis = dado["analisis"]
        marcados = recorte.copy()
        for c in analisis["candidatos"]:
            color = (0, 200, 0) if c["contado"] else (255, 0, 255)
            cv2.drawContours(marcados, [c["contorno"]], -1, color, 4)
        fila[0].imshow(recorte)
        fila[0].set_title(f"Dado {dado['num']}")
        fila[1].imshow(analisis["cara"], cmap="gray")
        fila[1].set_title(f"Otsu (umbral {analisis['umbral']:.0f})")
        fila[2].imshow(analisis["huecos"], cmap="gray")
        fila[2].set_title("Huecos de la cara blanca")
        fila[3].imshow(marcados)
        fila[3].set_title(f"Valor {analisis['valor']}: verde = contados,\nmagenta = descartados (ρ ≤ {RHO_TH})", fontsize=10)
        for ax in fila:
            ax.axis("off")
    return fig


def graficar_resultado(img_rgb, monedas, dados, titulo):
    salida = dibujar_monedas(img_rgb, monedas)
    for dado in dados:
        cv2.drawContours(salida, [dado["contorno"]], -1, (255, 0, 255), 15)
    fig, ax = plt.subplots(figsize=(12, 8.5))
    ax.imshow(salida)
    rotulos = {"10 centavos": "10 ctvs", "1 peso": "1 peso", "50 centavos": "50 ctvs"}
    for obj in monedas:
        ax.text(*obj["centro"], rotulos[obj["tipo"]], fontsize=9, ha="center", va="center",
                bbox={"facecolor": "white", "alpha": 0.85, "pad": 2})
    for dado in dados:
        ax.text(*dado["centro"], f"Dado: {dado['analisis']['valor']}", fontsize=10, ha="center", va="center",
                bbox={"facecolor": "white", "alpha": 0.85, "pad": 2})
    ax.set_title(titulo)
    ax.axis("off")
    return fig


def preprocesar(img):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gris_suav = cv2.GaussianBlur(gris, (9, 9), 2)
    H, W = gris.shape
    print(f"Imagen {IMG_PATH.name}: {W} x {H} px")
    guardar_figura(graficar_original(img_rgb, gris_suav), "p1_01_original.png")
    return img_rgb, gris_suav


def compensar_fondo(gris_suav):
    fondo = estimar_fondo(gris_suav)
    claros = cv2.subtract(gris_suav, fondo)
    _, mascara_claros = cv2.threshold(claros, CLARO_TH, 255, cv2.THRESH_BINARY)
    print("\n[1] Fondo")
    print(f"  Intensidad del fondo estimado: {fondo.min()} a {fondo.max()} "
          f"(columna izquierda {int(np.median(fondo[:, 0]))}, derecha {int(np.median(fondo[:, -1]))})")
    print(f"  Píxeles más claros que el fondo en más de {CLARO_TH}: {np.count_nonzero(mascara_claros)}")
    guardar_figura(graficar_fondo(fondo, claros, mascara_claros), "p1_02_fondo.png")
    return mascara_claros


def armar_mascara(gris_suav, mascara_claros):
    etapas = segmentar_objetos(gris_suav, mascara_claros)
    print("\n[2] Bordes y máscara")
    print(f"  Canny con umbrales {CANNY_T1} y {CANNY_T2}; clausura con elipse de {K_CLAUSURA} px")
    print(f"  Relleno de huecos y apertura con elipse de {K_APERTURA} px")
    guardar_figura(graficar_bordes(etapas), "p1_03_bordes.png")
    guardar_figura(graficar_mascara(etapas), "p1_04_mascara.png")
    return etapas["apertura"]


def buscar_objetos(mascara):
    n, etiquetas, objetos = describir_objetos(mascara)
    print("\n[3] Componentes conectadas")
    print(f"  {n} componentes en la máscara; {len(objetos)} con área >= {AREA_MIN} px que no tocan el borde")
    guardar_figura(mostrar_componentes(etiquetas, n, objetos), "p1_05_componentes.png")
    return objetos


def separar_monedas_y_dados(img_rgb, objetos):
    print(f"\n[4] Moneda o dado (dado si la rectangularidad R > {RECT_TH})")
    print("   N°   centro (x, y)      área      rho      R     clase")
    for obj in objetos:
        cx, cy = obj["centro"]
        print(f"  {obj['num']:3d}   ({cx:6.0f}, {cy:6.0f})  {obj['area']:7d}   {obj['rho']:.3f}   {obj['rect']:.3f}   {obj['clase']}")
    monedas = [obj for obj in objetos if obj["clase"] == "moneda"]
    dados = [obj for obj in objetos if obj["clase"] == "dado"]
    print(f"  Monedas: {len(monedas)}  |  Dados: {len(dados)}")
    guardar_figura(graficar_objetos(img_rgb, monedas, dados), "p1_06_objetos.png")
    return monedas, dados


def clasificar_monedas(img_rgb, monedas):
    for obj in monedas:
        obj["tipo"] = tipo_de_moneda(obj["area"])
    print(f"\n[5] Tipo de moneda por área: 10 centavos < {AREA_10C_MAX} px <= 1 peso < {AREA_1P_MAX} px <= 50 centavos")
    for tipo in COLORES_TIPO:
        areas = [obj["area"] for obj in monedas if obj["tipo"] == tipo]
        rango = f"  (áreas de {min(areas)} a {max(areas)} px)" if areas else ""
        print(f"  {tipo:12s} {len(areas):2d}{rango}")
    print(f"  Total: {len(monedas)} monedas")
    guardar_figura(graficar_areas(monedas), "p1_07_areas_monedas.png")

    cantidades = {tipo: sum(obj["tipo"] == tipo for obj in monedas) for tipo in COLORES_TIPO}
    guardar_figura(graficar_monedas(img_rgb, monedas, cantidades), "p1_08_monedas.png")
    return cantidades


def valor_de_dados(img_rgb, gris_suav, dados):
    print(f"\n[6] Dados: puntos = huecos de la cara con área >= {PUNTO_AREA_REL:.0%} del dado y rho > {RHO_TH}")
    for dado in dados:
        dado["analisis"] = contar_puntos(gris_suav, dado)
        analisis = dado["analisis"]
        print(f"  Dado {dado['num']}: umbral de Otsu {analisis['umbral']:.0f}, "
              f"{analisis['ruido']} huecos chicos descartados como ruido")
        for c in analisis["candidatos"]:
            estado = "punto" if c["contado"] else "descartado"
            print(f"    hueco de {c['area']:5d} px, rho = {c['rho']:.3f} -> {estado}")
        print(f"    Valor de la cara superior: {analisis['valor']}")
    print(f"  Cantidad de dados: {len(dados)}")
    guardar_figura(graficar_dados(img_rgb, dados), "p1_09_dados.png")


def mostrar_resultado(img_rgb, monedas, dados, cantidades):
    resumen_monedas = ", ".join(f"{cantidad} de {tipo}" for tipo, cantidad in cantidades.items())
    valores = [str(dado["analisis"]["valor"]) for dado in dados]
    resumen_dados = f"{len(dados)} dados, con valores {', '.join(valores)}"
    print("\n[7] Resultado")
    print(f"  Monedas: {resumen_monedas} ({len(monedas)} en total)")
    print(f"  Dados: {resumen_dados}")
    titulo = f"Monedas: {resumen_monedas} ({len(monedas)} en total)\n{resumen_dados}"
    guardar_figura(graficar_resultado(img_rgb, monedas, dados, titulo), "p1_10_resultado.png")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    img_rgb, gris_suav = preprocesar(cargar_imagen(IMG_PATH))
    mascara_claros = compensar_fondo(gris_suav)
    mascara = armar_mascara(gris_suav, mascara_claros)
    objetos = buscar_objetos(mascara)
    monedas, dados = separar_monedas_y_dados(img_rgb, objetos)
    cantidades = clasificar_monedas(img_rgb, monedas)
    valor_de_dados(img_rgb, gris_suav, dados)
    mostrar_resultado(img_rgb, monedas, dados, cantidades)
    plt.show()


if __name__ == "__main__":
    main()
