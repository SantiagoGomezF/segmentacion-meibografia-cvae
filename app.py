import streamlit as st
import numpy as np
from PIL import Image

# --------------------------------------------------
# CONFIGURACIÓN GENERAL
# --------------------------------------------------

st.set_page_config(
    page_title="Segmentación de Meibografía mediante CVAE",
    page_icon="🔬",
    layout="wide"
)

# --------------------------------------------------
# ENCABEZADO
# --------------------------------------------------

st.title("Segmentación automatizada de imágenes de meibografía")
st.write(
    "Aplicación experimental para la generación de máscaras "
    "glandulares y palpebrales mediante modelos CVAE."
)

st.divider()

# --------------------------------------------------
# CARGA DE IMAGEN
# --------------------------------------------------

st.subheader("1. Cargar imagen biomédica")

archivo = st.file_uploader(
    "Selecciona una imagen de meibografía",
    type=["png", "jpg", "jpeg", "tif", "tiff"]
)

if archivo is not None:
    imagen = Image.open(archivo)

    st.success("Imagen cargada correctamente.")

    columna1, columna2 = st.columns(2)

    with columna1:
        st.image(
            imagen,
            caption="Imagen original",
            use_container_width=True
        )

    with columna2:
        st.write("Información de la imagen")
        st.write(f"Formato: {imagen.format}")
        st.write(f"Dimensiones: {imagen.size}")
        st.write(f"Modo de color: {imagen.mode}")

else:
    st.info("Carga una imagen para comenzar.")

st.divider()

# --------------------------------------------------
# SELECCIÓN DEL MODELO
# --------------------------------------------------

st.subheader("2. Seleccionar modelo de segmentación")

modelo = st.selectbox(
    "Tipo de segmentación",
    [
        "Segmentación glandular (V3)",
        "Segmentación de la región palpebral (V4)"
    ]
)

st.write(f"Modelo seleccionado: **{modelo}**")

st.warning(
    "La generación de máscaras se habilitará en la siguiente "
    "etapa, cuando incorporemos las arquitecturas y los pesos "
    "entrenados de los modelos."
)
