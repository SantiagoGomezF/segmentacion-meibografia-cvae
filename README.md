# Segmentación automatizada de meibografías mediante CVAE

Aplicación web experimental desarrollada con **Streamlit** para desplegar dos modelos de Autoencoders Variacionales Condicionados (CVAE) entrenados para tareas de segmentación en imágenes infrarrojas de meibografía:

- **CVAE V3:** segmentación de las estructuras glandulares de Meibomio.
- **CVAE V4:** segmentación de la región palpebral.

La aplicación permite cargar una meibografía, seleccionar la tarea de segmentación y generar una máscara. De manera opcional, se puede proporcionar una máscara de referencia experta para calcular métricas de concordancia y visualizar los aciertos y errores de la predicción.

> **Alcance:** esta es una herramienta académica y experimental. Sus resultados no constituyen un diagnóstico médico ni sustituyen la revisión de personal experto.

## Funcionalidades

- Carga de meibografías en formatos PNG, JPG, JPEG y TIFF.
- Carga opcional de una máscara de referencia experta.
- Selección entre segmentación glandular (V3) y segmentación palpebral (V4).
- Generación determinista de máscaras mediante el prior condicionado de cada CVAE.
- Visualización de la imagen original, la máscara binaria y la superposición.
- Cuando se proporciona una referencia válida, cálculo de Dice e IoU, conteo de TP, FP, FN y TN, y visualización del mapa de concordancia y errores.
- Descarga de las máscaras generadas en formato PNG, tanto continuas como binarias.

## Estructura del repositorio

```text
segmentacion-meibografia-cvae/
├── .gitattributes
├── .gitignore
├── app.py
├── inference.py
├── models.py
├── prepare_checkpoints.py
├── requirements.txt
├── README.md
└── weights/
    ├── README.txt
    ├── cvae_mejor_modelo_glandulas.pth
    └── cvae_mejor_modelo_parpado.pth
```

### Descripción de los archivos

| Archivo o directorio | Función |
|---|---|
| `app.py` | Interfaz de usuario, carga de archivos, selección de tarea, ejecución y presentación de resultados. |
| `inference.py` | Preprocesamiento, carga de checkpoints, inferencia, generación de visualizaciones y cálculo de métricas. |
| `models.py` | Definición de las arquitecturas CVAE V3 y V4. |
| `prepare_checkpoints.py` | Conversión opcional de checkpoints completos de entrenamiento a versiones reducidas para inferencia. |
| `requirements.txt` | Dependencias y versiones utilizadas por la aplicación. |
| `.gitattributes` | Configuración de Git LFS para los archivos `.pth`. |
| `weights/` | Checkpoints finales utilizados por los modelos. |

## Checkpoints y Git LFS

Los dos checkpoints finales **ya forman parte del repositorio**, dentro de `weights/`, y se almacenan mediante **Git Large File Storage (Git LFS)**:

| Archivo | Tarea | Tamaño aproximado |
|---|---|---:|
| `weights/cvae_mejor_modelo_glandulas.pth` | V3 — segmentación glandular | 73.47 MiB |
| `weights/cvae_mejor_modelo_parpado.pth` | V4 — segmentación palpebral | 62.22 MiB |

El archivo `.gitattributes` debe incluir la regla:

```text
*.pth filter=lfs diff=lfs merge=lfs -text
```

### Clonar el repositorio y recuperar los pesos

Para trabajar localmente, instala Git y Git LFS. Después ejecuta:

```bash
git lfs install
git clone https://github.com/SantiagoGomezF/segmentacion-meibografia-cvae.git
cd segmentacion-meibografia-cvae
git lfs pull
```

`git lfs pull` descarga el contenido real de los checkpoints administrados por LFS. Sin este paso, una copia local podría contener únicamente los archivos puntero de Git LFS.

### Preparar o reemplazar checkpoints

Este procedimiento es opcional y solo se necesita cuando se desea sustituir los pesos desplegados por otros checkpoints de entrenamiento. La aplicación en ejecución utiliza los dos archivos finales ubicados en `weights/`.

Los checkpoints completos guardados durante el entrenamiento pueden incluir estados del optimizador e historiales que no son necesarios para la inferencia. `prepare_checkpoints.py` conserva `model_state_dict` y los metadatos de inferencia definidos en el script, y omite `optimizer_state_dict` e `historial`.

Desde la raíz del repositorio, ejecuta el script con la ruta del checkpoint completo y la ruta de destino:

```bash
python prepare_checkpoints.py "ruta/cvae_mejor_modelo_glandulas.pth" "weights/cvae_mejor_modelo_glandulas.pth"
python prepare_checkpoints.py "ruta/cvae_mejor_modelo_parpado.pth" "weights/cvae_mejor_modelo_parpado.pth"
```

Después de generar o reemplazar los archivos, súbelos con Git LFS. Si el seguimiento de `*.pth` todavía no está configurado en el repositorio, inicialízalo una vez:

```bash
git lfs install
git lfs track "*.pth"
```

A continuación, registra los archivos y publica los cambios:

```bash
git add .gitattributes
git add weights/*.pth
git commit -m "Update CVAE inference checkpoints"
git push origin main
```

Se puede comprobar qué archivos están administrados por LFS mediante:

```bash
git lfs ls-files
```

No se deben utilizar los archivos de historial `.npy` como pesos del modelo. Tampoco es necesario incluir los cuadernos completos de entrenamiento en el repositorio de despliegue para ejecutar la aplicación.

## Compatibilidad y preprocesamiento de entrada

Los cuadernos V3 y V4 utilizan el mismo preprocesamiento para la meibografía:

1. Apertura de la imagen y conversión a escala de grises mediante PIL (`convert("L")`).
2. Validación de las dimensiones exactas: **1280 píxeles de ancho × 640 píxeles de alto**.
3. Conversión a `float32` y normalización dividiendo los valores de intensidad entre 255, para obtener datos en el intervalo `[0, 1]`.
4. Construcción del tensor de entrada con forma `[1, 1, 640, 1280]`.

La aplicación **no redimensiona, filtra, recorta ni binariza automáticamente** la meibografía. Por tanto, rechaza imágenes con dimensiones diferentes de 1280 × 640 píxeles para conservar las condiciones de entrada utilizadas durante el entrenamiento.

Si se proporciona una máscara de referencia, también debe tener dimensiones de 1280 × 640 píxeles. Se convierte a escala de grises y se normaliza, pero no se binariza durante el preprocesamiento. La comparación binaria se realiza posteriormente mediante el umbral descrito en la sección de métricas.

Para que la evaluación sea válida, la máscara experta debe corresponder a la misma meibografía y estar espacialmente alineada con ella. La región positiva debe estar codificada con intensidades iguales o superiores al umbral de binarización después de la normalización.

## Inferencia

La aplicación reconstruye la arquitectura correspondiente a la tarea seleccionada y carga el `model_state_dict` del checkpoint asociado:

- V3 utiliza `cvae_mejor_modelo_glandulas.pth`.
- V4 utiliza `cvae_mejor_modelo_parpado.pth`.

La generación se realiza en modo determinista mediante la media del prior condicionado:

$$
z = \mu_p
$$

Este procedimiento reproduce el criterio utilizado para generar las máscaras durante la validación de los modelos. La salida del modelo es una máscara continua con valores en `[0, 1]`. Para obtener la máscara binaria y realizar la evaluación se aplica un umbral fijo de **0.50**.

## Métricas y visualización de errores

Las métricas se calculan únicamente cuando se carga una máscara de referencia válida. Tanto la referencia como la predicción se umbralizan en 0.50 antes de calcular los indicadores.

- **TP (verdaderos positivos):** píxeles positivos tanto en la referencia como en la predicción.
- **FP (falsos positivos):** píxeles positivos en la predicción y negativos en la referencia.
- **FN (falsos negativos):** píxeles positivos en la referencia y negativos en la predicción.
- **TN (verdaderos negativos):** píxeles negativos tanto en la referencia como en la predicción.

El coeficiente Dice y la intersección sobre unión (IoU) se calculan como:

$$
\mathrm{Dice} = \frac{2TP}{2TP + FP + FN}
$$

$$
\mathrm{IoU} = \frac{TP}{TP + FP + FN}
$$

Cuando ambas máscaras no contienen píxeles positivos, la implementación asigna 1.0 a Dice e IoU, siguiendo la convención adoptada en los cuadernos.

El mapa de concordancia y errores utiliza la siguiente convención:

| Componente | Color |
|---|---|
| TP | Verde |
| FP | Rojo |
| FN | Azul |

La aplicación presenta los indicadores de concordancia y el conteo de píxeles, además de la máscara de referencia y el mapa de errores. Si no se carga una máscara experta, se genera y visualiza la segmentación, pero no se calculan Dice ni IoU.

## Ejecución local

Se recomienda utilizar **Python 3.11** y una versión de Python compatible con las dependencias fijadas en `requirements.txt`.

### 1. Crear un entorno virtual

```bash
python -m venv .venv
```

En Windows, desde Git Bash:

```bash
source .venv/Scripts/activate
```

En Windows, desde PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

En macOS o Linux:

```bash
source .venv/bin/activate
```

### 2. Instalar las dependencias

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

El archivo `requirements.txt` configura PyTorch para CPU y fija las dependencias utilizadas por la aplicación.

### 3. Iniciar Streamlit

Ejecuta desde la raíz del repositorio:

```bash
streamlit run app.py
```

## Despliegue en Streamlit Community Cloud

La aplicación se despliega desde el repositorio de GitHub con la siguiente configuración:

| Parámetro | Valor |
|---|---|
| Repositorio | `SantiagoGomezF/segmentacion-meibografia-cvae` |
| Rama | `main` |
| Archivo principal (entrypoint) | `app.py` |

La carpeta `weights/` debe permanecer en el repositorio y contener los dos checkpoints administrados mediante Git LFS. Los archivos de código y dependencias necesarios para la ejecución deben estar en la rama desplegada.

Cuando se actualiza el código en GitHub, Streamlit Community Cloud puede detectar el cambio y actualizar la aplicación. Si se necesita forzar la actualización del entorno desplegado, se puede utilizar la opción **Reboot app** desde la administración de la aplicación.

Para la presentación visual de la interfaz se recomienda seleccionar el tema **Light** en las opciones de apariencia de Streamlit. La preferencia de tema puede depender de la configuración de visualización del usuario.

## Consideraciones de ejecución y recursos

- La inferencia se ejecuta en **CPU** para facilitar el despliegue en Streamlit Community Cloud.
- La aplicación mantiene en caché una instancia del modelo seleccionado para evitar cargar repetidamente sus pesos durante las interacciones.
- Los modelos tienen aproximadamente 19.25 millones de parámetros (V3) y 16.30 millones (V4). El tiempo de procesamiento puede ser mayor que en Google Colab y depende de los recursos disponibles en el entorno de ejecución.
- La aplicación requiere imágenes y máscaras de 1280 × 640 píxeles; no adapta automáticamente dimensiones distintas.
- La evaluación depende de que la máscara de referencia corresponda a la imagen y represente correctamente la región positiva.

Si el servicio alcanza los límites de memoria o CPU del entorno de despliegue, puede ser necesario optimizar la ejecución o utilizar una infraestructura con mayores recursos.

## Alcance y uso responsable

Esta aplicación constituye un prototipo académico para el despliegue y la evaluación experimental de los modelos CVAE V3 y V4. Las máscaras generadas y las métricas dependen de la calidad, las dimensiones y la compatibilidad de los datos de entrada. Los resultados deben revisarse y no deben interpretarse como diagnóstico, recomendación ni decisión clínica.
