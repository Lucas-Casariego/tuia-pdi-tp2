"""Problema 2: detección de patentes y segmentación de sus caracteres."""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = Path(__file__).parent / "data"
OUTPUT_DIR = Path(__file__).parent / "outputs"

# Top-hat: deja los trazos claros más finos que la elipse (los caracteres)
K_TOPHAT = 9

# Ningún umbral sirve para todas las imágenes, así que barro este rango
UMBRALES = range(10, 200, 5)

# Candidatos a carácter, en px para imágenes de 640x360
ALTO_MIN, ALTO_MAX = 8, 30
RELACION_MIN, RELACION_MAX = 1.2, 4.5   # Alto / ancho; el "1" es angosto
AREA_MIN = 15

# Siguiente carácter de la cadena, relativo a la altura h del actual
SEP_MAX = 1.6
DIF_ALTO_MAX = 0.2
DIF_Y_MAX = 0.35
N_CARACTERES = 6

# Placa: medio carácter de margen a cada lado y lugar arriba para "ARGENTINA"
MARGEN_X = 0.5
ALTO_ARRIBA = 1.1
ALTO_ABAJO = 0.9

# Caracteres en la placa enderezada. FRANJA es la distancia máxima del centroide
# a la línea de centros, en alturas de carácter
FRANJA = 0.4
AREA_PIEZA_MIN = 3
ALTO_CAR_MIN, ALTO_CAR_MAX = 0.6, 1.4
ANCHO_CAR_MIN = 2


def cargar_imagenes(carpeta=DATA_DIR):
    rutas = sorted(Path(carpeta).glob("img*.png"))
    if not rutas:
        raise FileNotFoundError(f"No hay imágenes img*.png en {carpeta}")
    imagenes = {}
    for ruta in rutas:
        img = cv2.imread(str(ruta))
        if img is None:
            raise FileNotFoundError(f"No se pudo leer la imagen: {ruta}")
        imagenes[ruta.stem] = img
    return imagenes


def candidatos_caracter(binaria):
    _, _, stats, _ = cv2.connectedComponentsWithStats(binaria, connectivity=8)
    candidatos = []
    for x, y, w, h, area in stats[1:]:
        if ALTO_MIN <= h <= ALTO_MAX and RELACION_MIN <= h / w <= RELACION_MAX and area >= AREA_MIN:
            candidatos.append((int(x), int(y), int(w), int(h)))
    return sorted(candidatos)


def siguiente(actual, candidatos):
    x, y, w, h = actual
    mejor, mejor_dx = None, None
    for otro in candidatos:
        x2, y2, w2, h2 = otro
        dx = x2 - (x + w)
        if x2 <= x or dx > SEP_MAX * h:
            continue
        if abs(h2 - h) > max(2, DIF_ALTO_MAX * h) or abs((y2 + h2 / 2) - (y + h / 2)) > DIF_Y_MAX * h:
            continue
        if mejor is None or dx < mejor_dx:
            mejor, mejor_dx = otro, dx
    return mejor


def buscar_cadenas(candidatos):
    # Comparo cada carácter con el siguiente y no con el primero, así la cadena
    # puede estar inclinada
    cadenas = []
    for inicio in candidatos:
        cadena = [inicio]
        while len(cadena) <= N_CARACTERES:
            prox = siguiente(cadena[-1], candidatos)
            if prox is None:
                break
            cadena.append(prox)
        if len(cadena) != N_CARACTERES:
            continue
        # El hueco más grande tiene que estar entre el 3.° y el 4.° carácter
        huecos = [b[0] - (a[0] + a[2]) for a, b in zip(cadena, cadena[1:])]
        if np.argmax(huecos) == 2:
            cadenas.append(cadena)
    return cadenas


def centro_cadena(cadena):
    x_izq = cadena[0][0]
    x_der = cadena[-1][0] + cadena[-1][2]
    y_med = np.mean([y + h / 2 for _, y, _, h in cadena])
    return np.array([(x_izq + x_der) / 2, y_med])


def elegir_cadena(validas):
    # Agrupo las cadenas por ubicación, me quedo con la que aparece en más umbrales
    # y tomo como T* el umbral del medio
    ubicaciones = []
    for umbral, cadena in validas:
        centro = centro_cadena(cadena)
        h = np.median([c[3] for c in cadena])
        for ub in ubicaciones:
            if np.linalg.norm(ub["centro"] - centro) < h:
                ub["cadenas"].setdefault(umbral, cadena)
                break
        else:
            ubicaciones.append({"centro": centro, "cadenas": {umbral: cadena}})
    mejor = max(ubicaciones, key=lambda ub: len(ub["cadenas"]))
    umbrales = sorted(mejor["cadenas"])
    t_elegido = umbrales[len(umbrales) // 2]
    return umbrales, t_elegido, mejor["cadenas"][t_elegido], len(ubicaciones)


def geometria_placa(cadena):
    cajas = np.array(cadena, dtype=float)
    cx = cajas[:, 0] + cajas[:, 2] / 2
    cy = cajas[:, 1] + cajas[:, 3] / 2
    h = np.median(cajas[:, 3])
    pendiente, ordenada = np.polyfit(cx, cy, 1)
    angulo = np.arctan(pendiente)

    x_izq = cajas[0, 0]
    x_der = cajas[-1, 0] + cajas[-1, 2]
    largo = (x_der - x_izq) / np.cos(angulo)
    ancho = largo + 2 * MARGEN_X * h
    alto = (ALTO_ARRIBA + ALTO_ABAJO) * h
    centro = np.array([(x_izq + x_der) / 2, pendiente * (x_izq + x_der) / 2 + ordenada])

    # u sigue la línea de caracteres y v es su perpendicular hacia abajo (en la imagen
    # y crece hacia abajo). Esquinas: sup-izq, sup-der, inf-der, inf-izq
    u = np.array([np.cos(angulo), np.sin(angulo)])
    v = np.array([-np.sin(angulo), np.cos(angulo)])
    esquinas = np.array([
        centro - ancho / 2 * u - ALTO_ARRIBA * h * v,
        centro + ancho / 2 * u - ALTO_ARRIBA * h * v,
        centro + ancho / 2 * u + ALTO_ABAJO * h * v,
        centro - ancho / 2 * u + ALTO_ABAJO * h * v,
    ], dtype=np.float32)
    return {"h": h, "angulo": np.degrees(angulo), "centro": centro,
            "ancho": ancho, "alto": alto, "esquinas": esquinas}


def detectar_placa(gris):
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (K_TOPHAT, K_TOPHAT))
    tophat = cv2.morphologyEx(gris, cv2.MORPH_TOPHAT, se)

    validas = []
    for umbral in UMBRALES:
        _, binaria = cv2.threshold(tophat, umbral, 255, cv2.THRESH_BINARY)
        for cadena in buscar_cadenas(candidatos_caracter(binaria)):
            validas.append((umbral, cadena))

    resultado = {"tophat": tophat, "cadena": None, "umbrales": []}
    if not validas:
        return resultado
    umbrales, t_elegido, cadena, n_ubicaciones = elegir_cadena(validas)
    _, binaria = cv2.threshold(tophat, t_elegido, 255, cv2.THRESH_BINARY)
    resultado.update({
        "umbrales": umbrales,
        "T": t_elegido,
        "cadena": cadena,
        "ubicaciones": n_ubicaciones,
        "binaria": binaria,
        "candidatos": candidatos_caracter(binaria),
    })
    resultado.update(geometria_placa(cadena))
    return resultado


def enderezar_placa(img, esquinas, ancho, alto):
    ancho, alto = int(round(ancho)), int(round(alto))
    destino = np.array([[0, 0], [ancho - 1, 0], [ancho - 1, alto - 1], [0, alto - 1]], dtype=np.float32)
    H, _ = cv2.findHomography(esquinas, destino)
    return cv2.warpPerspective(img, H, (ancho, alto))


def segmentar_caracteres(binaria_placa, h, y_centro):
    # La leyenda, los tornillos y el marco tienen el centroide lejos de la línea de
    # centros. Las piezas más altas que un carácter son marco o caracteres pegados a él
    _, _, stats, centroides = cv2.connectedComponentsWithStats(binaria_placa, connectivity=8)
    piezas = []
    for (x, y, w, hh, area), (_, cy) in zip(stats[1:], centroides[1:]):
        if area >= AREA_PIEZA_MIN and abs(cy - y_centro) <= FRANJA * h and hh <= ALTO_CAR_MAX * h:
            piezas.append((int(x), int(y), int(w), int(hh)))
    piezas.sort()

    # Uno las piezas que se solapan en x, como con la Ñ del TP1, para recuperar los
    # caracteres que el umbral o el enderezado partieron
    cajas = []
    for x, y, w, hh in piezas:
        if cajas and x < cajas[-1][2]:
            x1, y1, x2, y2 = cajas[-1]
            cajas[-1] = (x1, min(y1, y), max(x2, x + w), max(y2, y + hh))
        else:
            cajas.append((x, y, x + w, y + hh))

    caracteres = []
    for x1, y1, x2, y2 in cajas:
        ancho, alto = x2 - x1, y2 - y1
        if ALTO_CAR_MIN * h <= alto <= ALTO_CAR_MAX * h and ANCHO_CAR_MIN <= ancho <= alto:
            caracteres.append((x1, y1, ancho, alto))
    return caracteres


def agrupar(caracteres):
    # Corto en el hueco más grande entre caracteres
    if len(caracteres) < 2:
        return [caracteres]
    huecos = [b[0] - (a[0] + a[2]) for a, b in zip(caracteres, caracteres[1:])]
    corte = int(np.argmax(huecos)) + 1
    return [caracteres[:corte], caracteres[corte:]]


def recortar_caracteres(placa, binaria_placa, caracteres):
    return [(placa[y:y + h, x:x + w], binaria_placa[y:y + h, x:x + w]) for x, y, w, h in caracteres]


def informar_placa(nombre, det):
    print(f"\n{nombre}")
    if det["cadena"] is None:
        print("  Ningún umbral dio 6 caracteres con la geometría de una patente: placa no detectada")
        return
    umbrales = det["umbrales"]
    print(f"  Umbrales válidos: {len(umbrales)} (de {umbrales[0]} a {umbrales[-1]}); T* = {det['T']}")
    if det["ubicaciones"] > 1:
        print(f"  Hubo cadenas válidas en {det['ubicaciones']} lugares; se tomó la más estable")
    cx, cy = det["centro"]
    print(f"  Placa: centro ({cx:.0f}, {cy:.0f}), ancho {det['ancho']:.0f} px, alto {det['alto']:.0f} px, "
          f"ángulo {det['angulo']:.1f}°, altura de caracteres {det['h']:.0f} px")
    grupos = det["grupos"]
    tamanos = " y ".join(str(len(g)) for g in grupos)
    print(f"  Caracteres: {len(det['caracteres'])} (grupos de {tamanos}) -> {det['estado']}")
    for i, grupo in enumerate(grupos, start=1):
        print(f"    grupo {i} (x, y, ancho, alto): " + "  ".join(str(c) for c in grupo))


def procesar(img):
    det = detectar_placa(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if det["cadena"] is None:
        det["estado"] = "placa no detectada"
        return det
    det["placa"] = enderezar_placa(img, det["esquinas"], det["ancho"], det["alto"])
    placa_tophat = enderezar_placa(det["tophat"], det["esquinas"], det["ancho"], det["alto"])
    _, det["placa_binaria"] = cv2.threshold(placa_tophat, det["T"], 255, cv2.THRESH_BINARY)

    # En la placa enderezada la línea de centros queda horizontal, a ALTO_ARRIBA·h de arriba
    det["caracteres"] = segmentar_caracteres(det["placa_binaria"], det["h"], ALTO_ARRIBA * det["h"])
    det["grupos"] = agrupar(det["caracteres"])
    det["recortes"] = recortar_caracteres(det["placa"], det["placa_binaria"], det["caracteres"])
    correcta = [len(g) for g in det["grupos"]] == [3, 3]
    det["estado"] = "ok" if correcta else "segmentación incompleta"
    return det


def guardar_figura(fig, nombre):
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / nombre, dpi=150)
    print(f"  -> outputs/{nombre}")


def grilla(imagenes, titulos, suptitulo, cmap=None):
    filas = int(np.ceil(len(imagenes) / 4))
    fig, axs = plt.subplots(filas, 4, figsize=(16, 2.6 * filas + 0.4), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, img, titulo in zip(axs.ravel(), imagenes, titulos):
        ax.imshow(img, cmap=cmap)
        ax.set_title(titulo, fontsize=10)
    fig.suptitle(suptitulo)
    return fig


def graficar_barrido(detecciones):
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, det in enumerate(detecciones.values()):
        ax.scatter(det["umbrales"], [i] * len(det["umbrales"]), marker="s", s=30, color="tab:blue")
        if det["cadena"] is not None:
            ax.scatter(det["T"], i, marker="D", s=60, color="tab:red", zorder=3)
    ax.scatter([], [], marker="s", color="tab:blue", label="aparecen los 6 caracteres de la patente")
    ax.scatter([], [], marker="D", color="tab:red", label="T* (umbral del medio)")
    ax.set_yticks(range(len(detecciones)), list(detecciones))
    ax.invert_yaxis()
    ax.set_xticks(list(UMBRALES)[::2])
    ax.set_xlim(UMBRALES.start - 5, UMBRALES.stop)
    ax.set_xlabel("Umbral sobre el top-hat")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right")
    ax.set_title("Barrido de umbrales: no hay un umbral que sirva para todas las imágenes")
    return fig


def graficar_candidatos(detecciones):
    imagenes, titulos = [], []
    for nombre, det in detecciones.items():
        if det["cadena"] is None:
            imagenes.append(cv2.cvtColor(det["tophat"], cv2.COLOR_GRAY2RGB))
            titulos.append(f"{nombre}: sin detección")
            continue
        salida = cv2.cvtColor(det["binaria"], cv2.COLOR_GRAY2RGB)
        for x, y, w, h in det["candidatos"]:
            cv2.rectangle(salida, (x - 1, y - 1), (x + w, y + h), (0, 150, 255), 2)
        for x, y, w, h in det["cadena"]:
            cv2.rectangle(salida, (x - 1, y - 1), (x + w, y + h), (255, 0, 0), 2)
        imagenes.append(salida)
        titulos.append(f"{nombre}: T* = {det['T']}, {len(det['candidatos'])} candidatos")
    return grilla(imagenes, titulos, "Binarización con T*: candidatos a carácter en azul y cadena elegida en rojo")


def graficar_placas_detectadas(imagenes, detecciones):
    salidas, titulos = [], []
    for (nombre, img), det in zip(imagenes.items(), detecciones.values()):
        salida = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if det["cadena"] is None:
            titulos.append(f"{nombre}: sin detección")
        else:
            cv2.polylines(salida, [np.int32(np.round(det["esquinas"]))], True, (0, 255, 0), 2)
            titulos.append(f"{nombre}: ángulo {det['angulo']:.1f}°")
        salidas.append(salida)
    return grilla(salidas, titulos, "Placas detectadas")


def graficar_placas(detecciones):
    n = len(detecciones)
    fig, axs = plt.subplots(n, 3, figsize=(9, 1.1 * n + 0.5), squeeze=False)
    for ax, titulo in zip(axs[0], ("Placa enderezada", "Top-hat enderezado > T*", "Caracteres por grupo")):
        ax.set_title(titulo, fontsize=10)
    for fila, (nombre, det) in zip(axs, detecciones.items()):
        for ax in fila:
            ax.set_xticks([])
            ax.set_yticks([])
        fila[0].set_ylabel(nombre, rotation=0, ha="right", va="center")
        if det["cadena"] is None:
            fila[1].text(0.5, 0.5, "sin detección", ha="center", va="center", transform=fila[1].transAxes)
            continue
        placa = cv2.cvtColor(det["placa"], cv2.COLOR_BGR2RGB)
        fila[0].imshow(placa)
        fila[1].imshow(det["placa_binaria"], cmap="gray")
        fila[2].imshow(placa)
        for grupo, color in zip(det["grupos"], ("lime", "magenta")):
            for x, y, w, h in grupo:
                fila[2].add_patch(plt.Rectangle((x - 0.5, y - 0.5), w, h, fill=False, edgecolor=color, linewidth=1))
    return fig


def graficar_caracteres(detecciones):
    # Cada carácter va en color y debajo en binario. Con el borde negro, los trazos
    # blancos no se pierden contra el fondo de la figura
    def con_borde(img):
        return cv2.copyMakeBorder(img, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)

    n = len(detecciones)
    columnas = max([N_CARACTERES] + [len(det.get("recortes", [])) for det in detecciones.values()])
    fig, axs = plt.subplots(n, columnas, figsize=(0.8 * columnas + 1, 1.3 * n), squeeze=False)
    for fila, (nombre, det) in zip(axs, detecciones.items()):
        for ax in fila:
            ax.axis("off")
        etiqueta = nombre if det["estado"] == "ok" else f"{nombre}\n{det['estado']}"
        fila[0].text(-0.4, 0.5, etiqueta, ha="right", va="center", transform=fila[0].transAxes)
        for ax, (color, binaria) in zip(fila, det.get("recortes", [])):
            ax.imshow(np.vstack([con_borde(cv2.cvtColor(color, cv2.COLOR_BGR2RGB)),
                                 con_borde(cv2.cvtColor(binaria, cv2.COLOR_GRAY2RGB))]))
    fig.suptitle("Caracteres segmentados (color y binario)")
    return fig


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    imagenes = cargar_imagenes()
    print(f"{len(imagenes)} imágenes en {DATA_DIR}")
    print(f"Top-hat con elipse de {K_TOPHAT} px; umbrales de {UMBRALES.start} a {UMBRALES.stop - UMBRALES.step} "
          f"de a {UMBRALES.step}")

    detecciones = {}
    for nombre, img in imagenes.items():
        detecciones[nombre] = procesar(img)
        informar_placa(nombre, detecciones[nombre])

    print("\nResumen")
    print("  imagen    T*   ángulo   caracteres   estado")
    for nombre, det in detecciones.items():
        if det["cadena"] is None:
            print(f"  {nombre}     -        -            -   {det['estado']}")
        else:
            grupos = " + ".join(str(len(g)) for g in det["grupos"])
            print(f"  {nombre}   {det['T']:3d}   {det['angulo']:5.1f}°   {grupos:>10s}   {det['estado']}")
    detectadas = sum(det["cadena"] is not None for det in detecciones.values())
    correctas = sum(det["estado"] == "ok" for det in detecciones.values())
    comunes = set(UMBRALES).intersection(*(det["umbrales"] for det in detecciones.values()))
    print(f"  Umbrales válidos para todas las imágenes: {sorted(comunes) if comunes else 'ninguno'}")
    print(f"  Placas detectadas: {detectadas}/{len(imagenes)}")
    print(f"  Caracteres segmentados correctamente: {correctas}/{len(imagenes)}")

    print("\nFiguras")
    nombres = list(imagenes)
    originales = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in imagenes.values()]
    guardar_figura(grilla(originales, nombres, "Imágenes originales"), "p2_01_originales.png")
    tophats = [det["tophat"] for det in detecciones.values()]
    guardar_figura(grilla(tophats, nombres, f"Top-hat con elipse de {K_TOPHAT}x{K_TOPHAT}: resalta los trazos claros finos",
                          cmap="gray"), "p2_02_tophat.png")
    guardar_figura(graficar_barrido(detecciones), "p2_03_barrido_umbrales.png")
    guardar_figura(graficar_candidatos(detecciones), "p2_04_candidatos.png")
    guardar_figura(graficar_placas_detectadas(imagenes, detecciones), "p2_05_placas_detectadas.png")
    guardar_figura(graficar_placas(detecciones), "p2_06_placas.png")
    guardar_figura(graficar_caracteres(detecciones), "p2_07_caracteres.png")
    plt.show()


if __name__ == "__main__":
    main()
