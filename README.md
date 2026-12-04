# TUIA - Procesamiento de Imágenes I - TP2 (2026, 2° semestre)

Resolución de los dos problemas del trabajo práctico. El informe de la resolución
está en `Informe_TP2_PDI.pdf`.

Las imágenes de entrada provistas por la cátedra ya están incluidas en la carpeta
`data/`.

## Archivos principales

```text
data/                monedas.jpg (Problema 1) e img01.png a img12.png (Problema 2)
outputs/             figuras de cada etapa, generadas al ejecutar los scripts
problema1.py         detección y clasificación de monedas y dados
problema2.py         detección de patentes y segmentación de sus caracteres
Informe_TP2_PDI.pdf  descripción, problemas encontrados, resultados y conclusiones
```

Los dos scripts son independientes: cada uno lee sus propias imágenes y guarda sus
figuras con su propio prefijo (`p1_` o `p2_`).

## Versiones utilizadas

La entrega se verificó con estas versiones:

| Componente | Versión |
| --- | --- |
| Python | 3.14.7 |
| NumPy | 2.5.2 |
| OpenCV (`opencv-python`) | 5.0.0.93 |
| Matplotlib | 3.11.1 |

## Instalación

Desde la carpeta del repositorio, crear y activar un entorno virtual e instalar
las dependencias:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.2 opencv-python==5.0.0.93 matplotlib==3.11.1
```

En Windows, activar el entorno con `.venv\Scripts\activate.bat` en CMD o con
`.\.venv\Scripts\Activate.ps1` en PowerShell. Después, ejecutar
`python -m pip install numpy==2.5.2 opencv-python==5.0.0.93 matplotlib==3.11.1`.

## Ejecución

Ejecutar los comandos desde la carpeta del repositorio, con el entorno activado.
Las rutas de entrada y salida se resuelven desde la ubicación de los scripts, así
que también funcionan si se ejecutan desde otra carpeta.

Cada script imprime por consola el resultado de cada etapa y guarda todas sus
figuras en `outputs/` antes de mostrarlas. Al final abre una ventana por figura y
termina cuando se cierran.

### Problema 1: monedas y dados

```bash
python problema1.py
```

Procesa `data/monedas.jpg`. Por consola informa el fondo estimado, la cantidad de
componentes, una tabla con el área, el factor de forma (ρ) y la rectangularidad de
cada objeto, la cantidad de monedas de cada tipo y los puntos contados en cada
dado. Guarda en `outputs/`:

- `p1_01_original.png`: imagen original y en escala de grises suavizada.
- `p1_02_fondo.png`: fondo estimado y zonas más claras que el fondo.
- `p1_03_bordes.png`: bordes de Canny y su clausura.
- `p1_04_mascara.png`: unión de bordes y zonas claras, relleno de huecos y apertura.
- `p1_05_componentes.png`: componentes conectadas y objetos que quedan después de
  filtrar por área y por borde.
- `p1_06_objetos.png`: separación entre monedas y dados.
- `p1_07_areas_monedas.png`: área de cada moneda y umbrales entre tipos.
- `p1_08_monedas.png`: monedas clasificadas por tipo.
- `p1_09_dados.png`: binarización de cada dado y huecos contados o descartados.
- `p1_10_resultado.png`: resultado final con las monedas de cada tipo y el valor
  de cada dado.

### Problema 2: patentes

```bash
python problema2.py
```

Procesa, en orden, `data/img01.png` a `data/img12.png` con los mismos parámetros.
Para cada imagen informa los umbrales con los que aparece la patente y el elegido,
el centro, el tamaño y el ángulo de la placa, y las cajas de los caracteres de
cada grupo. Al final imprime una línea por imagen y el total de placas detectadas
y de placas con sus seis caracteres segmentados. Guarda en `outputs/`:

- `p2_01_originales.png`: las 12 imágenes originales.
- `p2_02_tophat.png`: top-hat que resalta los caracteres claros.
- `p2_03_barrido_umbrales.png`: umbrales con los que aparecen los 6 caracteres
  en cada imagen y umbral elegido.
- `p2_04_candidatos.png`: binarización con el umbral elegido, candidatos a
  carácter y cadena de 6 caracteres elegida.
- `p2_05_placas_detectadas.png`: contorno de la placa sobre cada imagen.
- `p2_06_placas.png`: placa enderezada, su binarización y las cajas de los
  caracteres de cada grupo.
- `p2_07_caracteres.png`: los caracteres recortados de cada placa, en color y
  binarios.
