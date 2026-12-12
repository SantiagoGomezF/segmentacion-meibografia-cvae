from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

from inference import (
    THRESHOLD,
    binary_mask_png,
    calculate_metrics,
    generate_mask,
    load_model,
    make_error_map,
    make_overlay,
    prepare_meibography,
    prepare_reference_mask,
    to_grayscale_png,
)

# ---------------------------------------------------------------------
# Configuración general
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="Segmentación de meibografía mediante CVAE",
    page_icon="🔬",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "weights"

MODEL_OPTIONS = {
    "Segmentación glandular (V3)": {
        "task": "glandular",
        "checkpoint": WEIGHTS_DIR / "cvae_mejor_modelo_glandulas.pth",
        "description": (
            "CVAE V3: generación de la máscara correspondiente a las "
            "glándulas de Meibomio."
        ),
    },
    "Segmentación de la región palpebral (V4)": {
        "task": "palpebral",
        "checkpoint": WEIGHTS_DIR / "cvae_mejor_modelo_parpado.pth",
        "description": (
            "CVAE V4: generación de la máscara correspondiente a la "
            "región palpebral."
        ),
    },
}


@st.cache_resource(max_entries=1, show_spinner="Cargando arquitectura y pesos del modelo...")
def cached_model(task: str, checkpoint_path: str):
    """Mantiene una instancia del modelo en memoria entre interacciones."""

    device = torch.device("cpu")
    model, checkpoint = load_model(task, checkpoint_path, device)
    return model, checkpoint


def make_result_key(image_bytes: bytes, reference_bytes: bytes | None,
                    task: str) -> str:
    digest = hashlib.sha256()
    digest.update(task.encode("utf-8"))
    digest.update(image_bytes)
    if reference_bytes is not None:
        digest.update(reference_bytes)
    return digest.hexdigest()


# ---------------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------------

st.title("Segmentación automatizada de imágenes de meibografía")
st.write(
    "Aplicación experimental para generar máscaras glandulares y "
    "palpebrales mediante modelos de Autoencoders Variacionales "
    "Condicionados (CVAE)."
)
st.caption(
    "Uso académico y experimental. Los resultados requieren revisión "
    "y no constituyen un diagnóstico médico."
)
st.divider()

# ---------------------------------------------------------------------
# Entradas
# ---------------------------------------------------------------------

st.subheader("1. Cargar imágenes")

col_img, col_ref = st.columns(2)

with col_img:
    uploaded_image = st.file_uploader(
        "Meibografía de entrada",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
        help="El modelo requiere una imagen de 1280 × 640 píxeles.",
        key="input_meibografia",
    )

with col_ref:
    uploaded_reference = st.file_uploader(
        "Máscara de referencia (opcional)",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
        help=(
            "Carga la máscara de referencia binaria o en escala de grises "
            "para calcular las métricas de comparación."
        ),
        key="input_mascara_referencia",
    )

if uploaded_image is not None:
    try:
        preview_image, preview_array, _ = prepare_meibography(
            uploaded_image.getvalue()
        )
        with col_img:
            st.image(
                preview_image,
                caption="Meibografía cargada (escala de grises)",
                use_container_width=True,
            )
            st.success(
                f"Dimensiones válidas: {preview_image.width} × "
                f"{preview_image.height} píxeles."
            )
    except Exception as exc:
        preview_image = None
        st.error(str(exc))
else:
    preview_image = None
    st.info("Carga una meibografía de 1280 × 640 píxeles para comenzar.")

if uploaded_reference is not None:
    try:
        ref_preview, ref_array_preview = prepare_reference_mask(
            uploaded_reference.getvalue()
        )
        with col_ref:
            st.image(
                ref_preview,
                caption="Máscara de referencia (escala de grises)",
                use_container_width=True,
            )
            st.success("Máscara de referencia cargada y validada.")
    except Exception as exc:
        ref_array_preview = None
        st.error(f"Máscara de referencia no válida: {exc}")
else:
    ref_array_preview = None
    with col_ref:
        st.info(
            "Puedes omitir esta carga. Sin una máscara experta, la aplicación "
            "generará la segmentación, pero no calculará Dice ni IoU."
        )

st.divider()

# ---------------------------------------------------------------------
# Selección del modelo y ejecución
# ---------------------------------------------------------------------

st.subheader("2. Seleccionar modelo de segmentación")

selected_label = st.selectbox(
    "Tipo de segmentación",
    list(MODEL_OPTIONS.keys()),
)
selected_config = MODEL_OPTIONS[selected_label]
st.write(selected_config["description"])

st.info(
    "La inferencia utiliza el prior condicionado de forma determinista "
    "(z = μₚ), igual que en la evaluación de validación de los cuadernos. "
    "Las métricas binarias se calculan con umbral 0.50."
)

image_bytes = uploaded_image.getvalue() if uploaded_image is not None else None
reference_bytes = (
    uploaded_reference.getvalue()
    if uploaded_reference is not None
    else None
)

current_key = (
    make_result_key(image_bytes, reference_bytes, selected_config["task"])
    if image_bytes is not None
    else None
)

can_run = image_bytes is not None and preview_image is not None

if st.button(
    "Generar máscara de segmentación",
    type="primary",
    disabled=not can_run,
    use_container_width=False,
):
    try:
        with st.spinner("Procesando la meibografía con el modelo seleccionado..."):
            # Preprocesamiento de entrada compatible con los cuadernos V3/V4.
            _, original_gray, X = prepare_meibography(image_bytes)

            # La máscara de referencia es opcional, pero si se carga debe
            # superar la misma validación dimensional.
            reference = None
            if reference_bytes is not None:
                _, reference = prepare_reference_mask(reference_bytes)

            model, checkpoint = cached_model(
                selected_config["task"],
                str(selected_config["checkpoint"]),
            )

            prediction = generate_mask(
                model,
                X,
                selected_config["task"],
            )

            metrics = (
                calculate_metrics(reference, prediction, THRESHOLD)
                if reference is not None
                else None
            )

            st.session_state["segmentation_result"] = {
                "key": current_key,
                "task": selected_config["task"],
                "model_label": selected_label,
                "original": original_gray,
                "prediction": prediction,
                "reference": reference,
                "metrics": metrics,
                "epoch": checkpoint.get("epoch"),
                "latent_dim": checkpoint.get("latent_dim", 64),
                "checkpoint_name": selected_config["checkpoint"].name,
            }

    except FileNotFoundError as exc:
        st.error(
            f"{exc}\n\n"
            "Añade el checkpoint correspondiente en la carpeta `weights/` "
            "del repositorio y vuelve a desplegar la aplicación."
        )
    except Exception as exc:
        st.exception(exc)

# ---------------------------------------------------------------------
# Resultados persistentes mientras coincidan los archivos y el modelo
# ---------------------------------------------------------------------

result = st.session_state.get("segmentation_result")

if result is not None and result.get("key") == current_key:
    st.divider()
    st.subheader("3. Resultados de segmentación")

    st.caption(
        f"Modelo: {result['model_label']} · "
        f"Checkpoint: {result['checkpoint_name']} · "
        f"Dimensión latente: {result['latent_dim']} · "
        f"Época guardada: {result['epoch'] if result['epoch'] is not None else 'No registrada'}"
    )

    binary = (result["prediction"] >= THRESHOLD).astype(np.uint8)
    overlay = make_overlay(result["original"], result["prediction"], THRESHOLD)

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.image(
            result["original"],
            caption="Meibografía original",
            clamp=True,
            use_container_width=True,
        )
    with col_b:
        st.image(
            result["prediction"],
            caption="Máscara generada (continua, [0, 1])",
            clamp=True,
            use_container_width=True,
        )
    with col_c:
        st.image(
            binary * 255,
            caption=f"Máscara binaria (umbral = {THRESHOLD:.2f})",
            clamp=True,
            use_container_width=True,
        )

    st.image(
        overlay,
        caption="Superposición de la segmentación sobre la meibografía",
        use_container_width=True,
    )

    download_col1, download_col2 = st.columns(2)
    with download_col1:
        st.download_button(
            "Descargar máscara continua (PNG)",
            data=to_grayscale_png(result["prediction"]),
            file_name=f"mascara_{result['task']}_continua.png",
            mime="image/png",
        )
    with download_col2:
        st.download_button(
            "Descargar máscara binaria (PNG)",
            data=binary_mask_png(result["prediction"], THRESHOLD),
            file_name=f"mascara_{result['task']}_binaria.png",
            mime="image/png",
        )

    # ---------------------------------------------------------------
    # Comparación opcional con referencia experta
    # ---------------------------------------------------------------

    if result["reference"] is not None:
        st.divider()
        st.subheader("4. Comparación con la máscara de referencia")

        reference = result["reference"]
        comparison_map = make_error_map(
            reference,
            result["prediction"],
            THRESHOLD,
        )

        ref_col, err_col = st.columns(2)
        with ref_col:
            st.image(
                reference,
                caption="Máscara de referencia",
                clamp=True,
                use_container_width=True,
            )
        with err_col:
            st.image(
                comparison_map,
                caption=(
                    "Mapa de errores: verde = TP, rojo = FP, azul = FN"
                ),
                use_container_width=True,
            )

        metrics = result["metrics"]
        metric_col1, metric_col2 = st.columns(2)
        metric_col1.metric("Dice", f"{metrics['dice']:.4f}")
        metric_col2.metric("IoU", f"{metrics['iou']:.4f}")

        st.write("**Conteo de píxeles (umbral 0.50)**")
        st.dataframe(
            {
                "Componente": [
                    "Verdaderos positivos (TP)",
                    "Falsos positivos (FP)",
                    "Falsos negativos (FN)",
                    "Verdaderos negativos (TN)",
                ],
                "Píxeles": [
                    metrics["tp"],
                    metrics["fp"],
                    metrics["fn"],
                    metrics["tn"],
                ],
            },
            hide_index=True,
            use_container_width=True,
        )

        st.caption(
            "Dice e IoU se calcularon después de umbralizar ambas máscaras "
            "en 0.50, siguiendo el criterio de evaluación de los cuadernos."
        )
    else:
        st.info(
            "No se cargó una máscara de referencia; por ello se muestran "
            "los resultados de segmentación, pero no se calculan métricas."
        )

st.divider()
st.caption(
    "Prototipo académico de despliegue para los modelos CVAE V3 y V4. "
    "La validez de cada resultado depende de la calidad y compatibilidad "
    "de la imagen de entrada y de la revisión de la máscara generada."
)
