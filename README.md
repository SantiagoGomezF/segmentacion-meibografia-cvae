# Segmentación automatizada de meibografías mediante CVAE

Aplicación Streamlit para desplegar los dos modelos del proyecto:

- **V3:** segmentación glandular.
- **V4:** segmentación de la región palpebral.

## Estructura del repositorio

```text
segmentacion-meibografia-cvae/
├── app.py
├── inference.py
├── models.py
├── requirements.txt
├── README.md
└── weights/
    ├── .gitkeep
    ├── cvae_mejor_modelo_glandulas.pth
    └── cvae_mejor_modelo_parpado.pth
```

Los archivos `.pth` no se incluyen en este paquete porque deben copiarse
desde los checkpoints finales generados y validados en Google Colab.

## 1. Preparar los checkpoints

Descarga los dos checkpoints completos desde la carpeta `Base de Datos` de
Google Drive. Antes de subirlos al repositorio, conviene retirar el estado del
optimizador y el historial, ya que la aplicación solo necesita `model_state_dict`
y `latent_dim`.

Ejecuta el script de reducción desde la raíz del proyecto:

```bash
python prepare_checkpoints.py ruta/cvae_mejor_modelo_glandulas.pth weights/cvae_mejor_modelo_glandulas.pth
python prepare_checkpoints.py ruta/cvae_mejor_modelo_parpado.pth weights/cvae_mejor_modelo_parpado.pth
```

El script conserva los pesos y los metadatos de inferencia, y elimina
`optimizer_state_dict` e `historial`, que no se usan en la aplicación.

| Checkpoint final esperado | Modelo |
|---|---|
| `weights/cvae_mejor_modelo_glandulas.pth` | V3 glandular |
| `weights/cvae_mejor_modelo_parpado.pth` | V4 palpebral |

No utilices los archivos de historial `.npy` como pesos del modelo.

Los pesos float32 sin optimizador ocupan aproximadamente 73.5 MiB para V3 y
62.2 MiB para V4. GitHub muestra advertencias para archivos de más de 50 MiB,
bloquea archivos mayores de 100 MiB y limita a 25 MiB la carga desde el navegador.
Por eso el repositorio incluye `.gitattributes` para tratar los `.pth` con Git
LFS. Desde una terminal con Git LFS instalado, inicialízalo y sube los pesos:

```bash
git lfs install
git add .gitattributes
git add weights/*.pth
git commit -m "Add inference checkpoints"
git push
```

## 2. Compatibilidad de entrada

Los cuadernos V3 y V4 utilizan el mismo preprocesamiento:

1. Conversión de la imagen a escala de grises con PIL (`convert("L")`).
2. Validación de dimensiones exactas de 640 × 1280 píxeles (alto × ancho).
3. Conversión a `float32` y normalización dividiendo entre 255.
4. No se redimensiona, filtra, recorta ni binariza la meibografía.

Por esta razón, la aplicación rechaza imágenes de otras dimensiones en lugar
de redimensionarlas silenciosamente.

La máscara de referencia, si se proporciona, pasa por la misma conversión a
grises y normalización. No se binariza antes de la comparación.

## 3. Inferencia

La aplicación utiliza el prior condicionado de cada CVAE en modo determinista
(`z = mu_p`), el mismo procedimiento que se empleó para la generación durante
la validación y la evaluación de los checkpoints.

La máscara generada es continua en `[0, 1]`. Para mostrar la máscara binaria y
calcular las métricas se aplica un umbral fijo de `0.50`.

## 4. Métricas

Cuando se carga una máscara de referencia, se calculan Dice e IoU sobre las
máscaras binarias:

- `TP`: píxeles positivos tanto en referencia como en predicción.
- `FP`: píxeles positivos en predicción y negativos en referencia.
- `FN`: píxeles positivos en referencia y negativos en predicción.

La aplicación también muestra un mapa de errores: TP en verde, FP en rojo y
FN en azul. Si ambas máscaras no contienen píxeles positivos, Dice e IoU se
definen como 1, siguiendo la convención de los cuadernos.

## 5. Ejecución local

Se recomienda usar Python 3.11 o superior compatible con la versión de
PyTorch seleccionada.

```bash
python -m venv .venv
```

En Windows:

```bash
.venv\Scripts\activate
```

En macOS/Linux:

```bash
source .venv/bin/activate
```

Instala las dependencias:

```bash
pip install -r requirements.txt
```

Inicia la aplicación desde la raíz del repositorio:

```bash
streamlit run app.py
```

## 6. Despliegue en Streamlit Community Cloud

1. Sube `app.py`, `models.py`, `inference.py`, `requirements.txt` y la carpeta
   `weights/` a la rama configurada en Streamlit.
2. En Streamlit Community Cloud, conserva `app.py` como archivo principal
   (entrypoint).
3. Los cambios en el repositorio se reflejan en el despliegue.
4. Si modificas `requirements.txt`, Community Cloud reinstalará las dependencias.

### Sobre el tamaño de los checkpoints

GitHub advierte sobre archivos de más de 50 MiB y bloquea archivos individuales
mayores de 100 MiB en repositorios Git ordinarios. La carga desde la interfaz
web tiene un límite de 25 MiB por archivo. Si alguno de los checkpoints supera
esos tamaños, considera Git LFS o un almacenamiento externo accesible desde la
aplicación. Streamlit Community Cloud documenta compatibilidad con repositorios
que usan Git LFS.

No subas los cuadernos de entrenamiento completos al repositorio de despliegue
si no son necesarios para ejecutar la aplicación; basta con el código de
arquitectura y los pesos finales.

## 7. Consideración de recursos

La aplicación ejecuta inferencia en CPU para facilitar el despliegue y mantiene
en caché un solo modelo a la vez. Los CVAE tienen aproximadamente 19,25 millones
de parámetros (V3) y 16,30 millones (V4), por lo que el tiempo de procesamiento
puede ser mayor que en Google Colab. Si el servicio alcanza los límites de
memoria o CPU de Community Cloud, será necesario optimizar la ejecución o
utilizar un entorno de despliegue con más recursos.

La métrica binaria interpreta como foreground los píxeles de la máscara con
intensidad normalizada mayor o igual a 0.50. Comprueba que la codificación de
la máscara experta use valores altos/blancos para la región positiva.

## Alcance

Esta aplicación es un prototipo académico de despliegue. No reemplaza la
revisión experta ni constituye una herramienta de diagnóstico.
