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

# -----------------------------------------------------------------------------
# Configuración general
# -----------------------------------------------------------------------------

st.set_page_config(
    page_title="Análisis de meibografía | CVAE",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "weights"

MODEL_OPTIONS = {
    "Segmentación glandular (V3)": {
        "task": "glandular",
        "checkpoint": WEIGHTS_DIR / "cvae_mejor_modelo_glandulas.pth",
        "description": (
            "Generación de la máscara correspondiente a las glándulas "
            "de Meibomio."
        ),
        "short_description": "Identificación de estructuras glandulares",
        "icon": "🧬",
        "version": "V3",
    },
    "Segmentación de la región palpebral (V4)": {
        "task": "palpebral",
        "checkpoint": WEIGHTS_DIR / "cvae_mejor_modelo_parpado.pth",
        "description": (
            "Generación de la máscara correspondiente a la región palpebral."
        ),
        "short_description": "Delimitación de la región palpebral",
        "icon": "👁️",
        "version": "V4",
    },
}


# -----------------------------------------------------------------------------
# Estilos visuales
# -----------------------------------------------------------------------------

st.markdown(
    """
    <style>
    :root {
        --mv-ink: #183B4E;
        --mv-teal: #167C75;
        --mv-teal-dark: #11665F;
        --mv-mint: #DCEFEB;
        --mv-bg: #EAF0F3;
        --mv-muted: #607681;
        --mv-line: #DCE5E8;
        --mv-white: #FFFFFF;
    }

    .stApp {
        background: var(--mv-bg);
        color: var(--mv-ink);
    }

    [data-testid="stHeader"] {
        background: rgba(234, 240, 243, 0.94);
    }

    .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 3.5rem;
    }

    h1, h2, h3, h4 {
        color: var(--mv-ink);
        letter-spacing: -0.025em;
    }

    p, li, label, [data-testid="stMarkdownContainer"] {
        line-height: 1.55;
    }

    .mv-hero {
        background: linear-gradient(118deg, #183B4E 0%, #205B66 58%, #167C75 100%);
        border-radius: 22px;
        padding: 2rem 2.2rem;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
        box-shadow: 0 12px 30px rgba(24, 59, 78, 0.12);
    }

    .mv-brand-row {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        margin-bottom: 1.15rem;
    }

    .mv-brand-mark {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 2.35rem;
        height: 2.35rem;
        border-radius: 11px;
        background: rgba(255, 255, 255, 0.16);
        font-size: 1.25rem;
    }

    .mv-brand-name {
        color: #E7F5F3;
        font-size: 0.78rem;
        font-weight: 750;
        letter-spacing: 0.13em;
        text-transform: uppercase;
    }

    .mv-status {
        display: inline-block;
        margin-left: auto;
        border: 1px solid rgba(255,255,255,0.27);
        background: rgba(255,255,255,0.12);
        color: #FFFFFF;
        border-radius: 999px;
        padding: 0.3rem 0.7rem;
        font-size: 0.72rem;
        font-weight: 650;
        letter-spacing: 0.04em;
    }

    .mv-hero h1 {
        color: #FFFFFF !important;
        font-size: clamp(1.8rem, 3.2vw, 2.65rem);
        line-height: 1.12;
        margin: 0 0 0.75rem 0;
        max-width: 850px;
    }

    .mv-hero-copy {
        color: #E2EFEE;
        font-size: 1rem;
        max-width: 900px;
        margin-bottom: 1.15rem;
    }

    .mv-chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }

    .mv-chip {
        display: inline-block;
        border-radius: 999px;
        padding: 0.32rem 0.68rem;
        background: rgba(255,255,255,0.13);
        border: 1px solid rgba(255,255,255,0.18);
        color: #F1FAF9;
        font-size: 0.75rem;
        font-weight: 600;
    }

    .mv-section-kicker {
        color: var(--mv-teal);
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.13em;
        text-transform: uppercase;
        margin-bottom: 0.18rem;
    }

    .mv-section-title {
        color: var(--mv-ink);
        font-size: 1.35rem;
        line-height: 1.25;
        font-weight: 760;
        margin-bottom: 0.25rem;
    }

    .mv-section-copy {
        color: var(--mv-muted);
        font-size: 0.91rem;
        margin-bottom: 0.75rem;
    }

    .mv-card-title {
        color: var(--mv-ink);
        font-weight: 750;
        font-size: 1rem;
        margin-bottom: 0.2rem;
    }

    .mv-card-copy {
        color: var(--mv-muted);
        font-size: 0.86rem;
        line-height: 1.5;
    }

    .mv-step {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 1.65rem;
        height: 1.65rem;
        border-radius: 8px;
        background: var(--mv-mint);
        color: var(--mv-teal-dark);
        font-size: 0.78rem;
        font-weight: 800;
        margin-right: 0.45rem;
    }

    .mv-note {
        background: #EAF3F4;
        border-left: 4px solid var(--mv-teal);
        border-radius: 0 10px 10px 0;
        padding: 0.8rem 1rem;
        color: #31515D;
        font-size: 0.88rem;
        line-height: 1.5;
    }

    .mv-footer {
        color: #70838B;
        font-size: 0.78rem;
        text-align: center;
        padding: 1rem 0 0.25rem 0;
    }

    div[data-testid="stFileUploader"] {
        background: #FFFFFF;
        border: 1px dashed #B9CFD0;
        border-radius: 13px;
        padding: 0.65rem;
    }

    div[data-testid="stFileUploader"] section {
        border: 0;
    }

    div[data-testid="stButton"] > button,
    div[data-testid="stDownloadButton"] > button {
        border-radius: 10px;
        font-weight: 700;
        min-height: 2.65rem;
        transition: all 0.15s ease-in-out;
    }

    div[data-testid="stButton"] > button[kind="primary"] {
        background: var(--mv-teal);
        border: 1px solid var(--mv-teal);
        color: #FFFFFF;
    }

    div[data-testid="stButton"] > button[kind="primary"]:hover {
        background: var(--mv-teal-dark);
        border-color: var(--mv-teal-dark);
    }

    /* Tarjetas de métricas: contraste explícito para evitar valores blancos
       sobre tarjetas blancas en distintos temas/versiones de Streamlit. */
    .mv-kpi-card {
        background: #FFFFFF;
        border: 1px solid var(--mv-line);
        border-radius: 13px;
        padding: 1rem 1.15rem;
        min-height: 112px;
        box-shadow: 0 3px 12px rgba(24, 59, 78, 0.045);
    }

    .mv-kpi-label {
        color: #607681 !important;
        font-size: 0.77rem;
        font-weight: 750;
        letter-spacing: 0.055em;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
    }

    .mv-kpi-value {
        color: #183B4E !important;
        font-size: clamp(1.8rem, 3vw, 2.25rem);
        line-height: 1.15;
        font-weight: 800;
        font-variant-numeric: tabular-nums;
    }

    .mv-kpi-caption {
        color: #607681 !important;
        font-size: 0.76rem;
        margin-top: 0.3rem;
    }

    /* -----------------------------------------------------------------
       Pestañas de resultados: botones definidos y alto contraste.
       Se cubren los selectores BaseWeb actuales y el atributo role=tab
       para mantener compatibilidad con distintas versiones de Streamlit.
       ----------------------------------------------------------------- */
    div[data-testid="stTabs"] [data-baseweb="tab-list"],
    div[data-testid="stTabs"] [role="tablist"] {
        display: flex !important;
        flex-wrap: wrap !important;
        gap: 0.55rem !important;
        border-bottom: 0 !important;
        background: transparent !important;
        padding: 0.2rem 0 0.65rem 0 !important;
    }

    div[data-testid="stTabs"] button[data-baseweb="tab"],
    div[data-testid="stTabs"] button[role="tab"] {
        color: #183B4E !important;
        background: #FFFFFF !important;
        border: 1px solid #C8D8DC !important;
        border-radius: 11px !important;
        font-weight: 750 !important;
        padding: 0.68rem 1.05rem !important;
        min-height: 2.75rem !important;
        opacity: 1 !important;
        box-shadow: 0 2px 7px rgba(24, 59, 78, 0.06) !important;
        transition: background 0.15s ease, border-color 0.15s ease,
                    color 0.15s ease, box-shadow 0.15s ease !important;
    }

    div[data-testid="stTabs"] button[data-baseweb="tab"] *,
    div[data-testid="stTabs"] button[data-baseweb="tab"] p,
    div[data-testid="stTabs"] button[data-baseweb="tab"] span,
    div[data-testid="stTabs"] button[role="tab"] *,
    div[data-testid="stTabs"] button[role="tab"] p,
    div[data-testid="stTabs"] button[role="tab"] span {
        color: #183B4E !important;
        opacity: 1 !important;
        font-weight: 750 !important;
    }

    div[data-testid="stTabs"] button[data-baseweb="tab"]:hover,
    div[data-testid="stTabs"] button[role="tab"]:hover {
        color: #11665F !important;
        background: #E3F1EF !important;
        border-color: #8CBDB6 !important;
        box-shadow: 0 3px 9px rgba(22, 124, 117, 0.11) !important;
    }

    div[data-testid="stTabs"] button[data-baseweb="tab"]:hover *,
    div[data-testid="stTabs"] button[role="tab"]:hover * {
        color: #11665F !important;
    }

    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"],
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #FFFFFF !important;
        background: #167C75 !important;
        border-color: #167C75 !important;
        box-shadow: 0 4px 10px rgba(22, 124, 117, 0.19) !important;
    }

    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] *,
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] p,
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] span,
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] *,
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] p,
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] span {
        color: #FFFFFF !important;
    }

    div[data-testid="stTabs"] button[data-baseweb="tab"]:focus,
    div[data-testid="stTabs"] button[data-baseweb="tab"]:focus-visible,
    div[data-testid="stTabs"] button[role="tab"]:focus,
    div[data-testid="stTabs"] button[role="tab"]:focus-visible {
        outline: 2px solid #167C75 !important;
        outline-offset: 2px !important;
    }

    /* Oculta el subrayado nativo: el estado activo se distingue por color. */
    div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
    div[data-testid="stTabs"] [data-baseweb="tab-border"] {
        display: none !important;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid var(--mv-line);
        border-radius: 12px;
        overflow: hidden;
    }

    div[data-testid="stAlert"] {
        border-radius: 11px;
    }

    @media (max-width: 700px) {
        .block-container {
            padding-top: 1rem;
            padding-left: 1rem;
            padding-right: 1rem;
        }
        .mv-hero {
            padding: 1.4rem;
            border-radius: 16px;
        }
        .mv-status {
            display: none;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Utilidades de aplicación
# -----------------------------------------------------------------------------

@st.cache_resource(
    max_entries=1,
    show_spinner="Cargando arquitectura y pesos del modelo...",
)
def cached_model(task: str, checkpoint_path: str):
    """Mantiene una instancia del modelo en memoria entre interacciones."""
    device = torch.device("cpu")
    model, checkpoint = load_model(task, checkpoint_path, device)
    return model, checkpoint


def make_result_key(
    image_bytes: bytes,
    reference_bytes: bytes | None,
    task: str,
) -> str:
    digest = hashlib.sha256()
    digest.update(task.encode("utf-8"))
    digest.update(image_bytes)
    if reference_bytes is not None:
        digest.update(reference_bytes)
    return digest.hexdigest()


def section_heading(number: str, eyebrow: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="mv-section-kicker">{eyebrow}</div>
        <div class="mv-section-title"><span class="mv-step">{number}</span>{title}</div>
        <div class="mv-section-copy">{description}</div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Encabezado principal
# -----------------------------------------------------------------------------

st.markdown(
    """
    <section class="mv-hero">
        <div class="mv-brand-row">
            <span class="mv-brand-mark">🔬</span>
            <span class="mv-brand-name">Plataforma experimental · Análisis biomédico</span>
            <span class="mv-status">MODELOS CVAE V3 / V4</span>
        </div>
        <h1>Segmentación automatizada de imágenes de meibografía</h1>
        <div class="mv-hero-copy">
            Herramienta académica para generar y evaluar máscaras de estructuras
            glandulares y de la región palpebral en imágenes infrarrojas,
            mediante Autoencoders Variacionales Condicionados.
        </div>
        <div class="mv-chip-row">
            <span class="mv-chip">Deep learning</span>
            <span class="mv-chip">Meibografía infrarroja</span>
            <span class="mv-chip">Segmentación glandular</span>
            <span class="mv-chip">Segmentación palpebral</span>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="mv-note">
        <strong>Alcance experimental.</strong> Los resultados corresponden a una
        herramienta académica de análisis de imágenes. No constituyen un
        diagnóstico médico y deben interpretarse junto con la revisión de la
        imagen y de la máscara generada.
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")

# -----------------------------------------------------------------------------
# 1. Carga de imágenes
# -----------------------------------------------------------------------------

section_heading(
    "01",
    "Datos de entrada",
    "Cargar imágenes",
    "Incorpora una meibografía y, opcionalmente, su máscara de referencia experta.",
)

col_img, col_ref = st.columns(2, gap="large")

with col_img:
    with st.container(border=True):
        st.markdown("**Meibografía de entrada**")
        st.caption("Imagen biomédica que será procesada por el modelo seleccionado.")
        uploaded_image = st.file_uploader(
            "Selecciona una meibografía",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            help="El modelo requiere una imagen de 1280 × 640 píxeles (ancho × alto).",
            key="input_meibografia",
        )

with col_ref:
    with st.container(border=True):
        st.markdown("**Máscara de referencia**")
        st.caption("Imagen experta opcional para calcular las métricas de comparación.")
        uploaded_reference = st.file_uploader(
            "Selecciona una máscara experta",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            help=(
                "Carga la máscara de referencia binaria o en escala de grises. "
                "Debe medir 1280 × 640 píxeles y corresponder a la meibografía."
            ),
            key="input_mascara_referencia",
        )

preview_image = None
preview_array = None
ref_preview = None
ref_array_preview = None
reference_is_valid = uploaded_reference is None

if uploaded_image is not None:
    try:
        preview_image, preview_array, _ = prepare_meibography(
            uploaded_image.getvalue()
        )
        with col_img:
            st.image(
                preview_image,
                caption="Meibografía cargada · escala de grises",
                use_container_width=True,
            )
            st.success(
                f"Dimensiones válidas: {preview_image.width} × "
                f"{preview_image.height} píxeles."
            )
    except Exception as exc:
        preview_image = None
        preview_array = None
        with col_img:
            st.error(str(exc))
else:
    with col_img:
        st.info("Carga una meibografía de 1280 × 640 píxeles para comenzar.")

if uploaded_reference is not None:
    try:
        ref_preview, ref_array_preview = prepare_reference_mask(
            uploaded_reference.getvalue()
        )
        reference_is_valid = True
        with col_ref:
            st.image(
                ref_preview,
                caption="Máscara experta cargada · escala de grises",
                use_container_width=True,
            )
            st.success("Máscara de referencia cargada y validada.")
    except Exception as exc:
        reference_is_valid = False
        ref_array_preview = None
        with col_ref:
            st.error(f"Máscara de referencia no válida: {exc}")
else:
    with col_ref:
        st.info(
            "Esta carga es opcional. Sin una máscara experta se genera la "
            "segmentación, pero no se calculan Dice ni IoU."
        )

st.caption(
    "Condición de entrada: 1280 × 640 píxeles. La aplicación no redimensiona "
    "automáticamente las imágenes ni las máscaras."
)

st.divider()

# -----------------------------------------------------------------------------
# 2. Selección del modelo y ejecución
# -----------------------------------------------------------------------------

section_heading(
    "02",
    "Configuración del análisis",
    "Seleccionar modelo de segmentación",
    "Elige la tarea anatómica que deseas ejecutar sobre la meibografía cargada.",
)

selected_label = st.selectbox(
    "Modelo de segmentación",
    list(MODEL_OPTIONS.keys()),
    label_visibility="collapsed",
)
selected_config = MODEL_OPTIONS[selected_label]

with st.container(border=True):
    model_col, status_col = st.columns([1.65, 1], gap="large")

    with model_col:
        st.markdown(
            f"<div class='mv-card-title'>{selected_config['icon']} "
            f"{selected_config['short_description']}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='mv-card-copy'>{selected_config['description']}</div>",
            unsafe_allow_html=True,
        )

    with status_col:
        st.markdown("**Estado de los datos**")
        if uploaded_image is not None and preview_image is not None:
            st.success("Meibografía validada")
        else:
            st.info("Pendiente de meibografía")

        if uploaded_reference is not None and reference_is_valid:
            st.success("Referencia disponible · evaluación activada")
        else:
            st.caption("Sin referencia · solo se generará la máscara")

with st.expander("Consultar detalles metodológicos"):
    st.markdown(
        "La generación utiliza el prior condicionado de forma determinista "
        "(`z = μₚ`). Para la evaluación binaria, las máscaras "
        f"se comparan utilizando un umbral de {THRESHOLD:.2f}."
    )

image_bytes = uploaded_image.getvalue() if uploaded_image is not None else None
reference_bytes = (
    uploaded_reference.getvalue() if uploaded_reference is not None else None
)

current_key = (
    make_result_key(image_bytes, reference_bytes, selected_config["task"])
    if image_bytes is not None
    else None
)

can_run = (
    image_bytes is not None
    and preview_image is not None
    and reference_is_valid
)

if uploaded_reference is not None and not reference_is_valid:
    st.warning(
        "Corrige o retira la máscara de referencia no válida antes de ejecutar "
        "la segmentación."
    )

run_col, run_help_col = st.columns([1, 1.35], gap="medium", vertical_alignment="center")
with run_col:
    run_clicked = st.button(
        "▶  Generar máscara de segmentación",
        type="primary",
        disabled=not can_run,
        use_container_width=True,
    )
with run_help_col:
    st.caption(
        "La segmentación puede ejecutarse sin máscara experta. "
        "La evaluación cuantitativa requiere una referencia válida."
    )

if run_clicked:
    try:
        with st.spinner("Procesando la meibografía con el modelo seleccionado..."):
            # Reproduce el preprocesamiento usado durante el entrenamiento.
            gray_pil, original_normalized, X = prepare_meibography(image_bytes)

            # La superposición implementada en inference.py usa intensidades
            # de imagen en [0, 255]; se conserva por separado la imagen normalizada.
            original_uint8 = np.asarray(gray_pil, dtype=np.uint8).copy()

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
                "original": original_uint8,
                "prediction": prediction,
                "reference": reference,
                "metrics": metrics,
                "epoch": checkpoint.get("epoch"),
                "latent_dim": checkpoint.get("latent_dim", 64),
                "checkpoint_name": selected_config["checkpoint"].name,
            }

        st.success("Segmentación generada correctamente.")

    except FileNotFoundError as exc:
        st.error(
            f"{exc}\n\n"
            "Comprueba que el checkpoint correspondiente esté disponible en "
            "la carpeta `weights/` del repositorio y reinicia la aplicación."
        )
    except Exception as exc:
        st.exception(exc)

# -----------------------------------------------------------------------------
# 3. Resultados
# -----------------------------------------------------------------------------

result = st.session_state.get("segmentation_result")

if result is not None and result.get("key") == current_key:
    st.divider()
    section_heading(
        "03",
        "Salida del modelo",
        "Resultados de segmentación",
        "Inspecciona la máscara generada, su superposición y, cuando exista "
        "referencia, los indicadores de concordancia.",
    )

    epoch_label = (
        str(result["epoch"])
        if result["epoch"] is not None
        else "No registrada"
    )

    st.caption(
        f"Tarea: {result['model_label']}  ·  "
        "Entrada: 1280 × 640 píxeles"
    )

    if result["metrics"] is not None:
        st.markdown("**Indicadores principales de concordancia**")
        metric_col1, metric_col2, metric_note = st.columns([1, 1, 1.45], gap="medium")
        metric_col1.markdown(
            f"""
            <div class="mv-kpi-card">
                <div class="mv-kpi-label">Coeficiente Dice</div>
                <div class="mv-kpi-value">{result['metrics']['dice']:.4f}</div>
                <div class="mv-kpi-caption">Concordancia entre las máscaras</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        metric_col2.markdown(
            f"""
            <div class="mv-kpi-card">
                <div class="mv-kpi-label">Intersection over Union (IoU)</div>
                <div class="mv-kpi-value">{result['metrics']['iou']:.4f}</div>
                <div class="mv-kpi-caption">Solapamiento de las regiones</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with metric_note:
            st.markdown(
                "<div class='mv-note'>"
                "Comparación calculada con la máscara de referencia cargada. "
                f"Umbral binario: {THRESHOLD:.2f}."
                "</div>",
                unsafe_allow_html=True,
            )
    else:
        st.info(
            "La segmentación se generó correctamente. Para obtener Dice e IoU, "
            "carga también una máscara de referencia válida y vuelve a ejecutar el análisis."
        )

    binary = (result["prediction"] >= THRESHOLD).astype(np.uint8)
    overlay = make_overlay(
        result["original"],
        result["prediction"],
        THRESHOLD,
    )

    tab_segmentation, tab_evaluation, tab_downloads = st.tabs(
        ["Resultados visuales", "Evaluación y errores", "Descargar resultados"]
    )

    with tab_segmentation:
        image_col, mask_col = st.columns(2, gap="large")
        with image_col:
            st.markdown("**Meibografía original**")
            st.image(
                result["original"],
                clamp=True,
                use_container_width=True,
            )
        with mask_col:
            st.markdown("**Máscara binaria generada**")
            st.image(
                binary * 255,
                clamp=True,
                use_container_width=True,
            )

        st.markdown("**Superposición de la segmentación**")
        st.image(
            overlay,
            use_container_width=True,
        )

        with st.expander("Consultar máscara continua"):
            st.caption(
                "Salida probabilística del modelo antes de aplicar el umbral "
                f"de binarización ({THRESHOLD:.2f})."
            )
            st.image(
                result["prediction"],
                clamp=True,
                use_container_width=True,
            )

    with tab_evaluation:
        if result["reference"] is not None:
            reference = result["reference"]
            comparison_map = make_error_map(
                reference,
                result["prediction"],
                THRESHOLD,
            )

            ref_col, error_col = st.columns(2, gap="large")
            with ref_col:
                st.markdown("**Máscara de referencia**")
                st.image(
                    reference,
                    clamp=True,
                    use_container_width=True,
                )
            with error_col:
                st.markdown("**Mapa de concordancia y errores**")
                st.image(
                    comparison_map,
                    use_container_width=True,
                )

            st.caption(
                "Verde: verdaderos positivos (TP) · "
                "Rojo: falsos positivos (FP) · "
                "Azul: falsos negativos (FN)."
            )

            metrics = result["metrics"]
            st.markdown("**Conteo de píxeles por categoría**")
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
                f"en {THRESHOLD:.2f}, siguiendo el criterio de evaluación "
                "de los cuadernos."
            )
        else:
            st.info(
                "No se cargó una máscara de referencia. La segmentación se "
                "generó correctamente, pero no es posible calcular Dice ni IoU."
            )

    with tab_downloads:
        st.markdown("**Exportar resultados de segmentación**")
        st.caption(
            "Descarga las máscaras generadas en formato PNG para su inspección "
            "o análisis posterior."
        )

        download_col1, download_col2 = st.columns(2, gap="large")
        with download_col1:
            st.download_button(
                "Descargar máscara continua (PNG)",
                data=to_grayscale_png(result["prediction"]),
                file_name=f"mascara_{result['task']}_continua.png",
                mime="image/png",
                use_container_width=True,
            )
        with download_col2:
            st.download_button(
                "Descargar máscara binaria (PNG)",
                data=binary_mask_png(result["prediction"], THRESHOLD),
                file_name=f"mascara_{result['task']}_binaria.png",
                mime="image/png",
                use_container_width=True,
            )

        if result["reference"] is not None and result["metrics"] is not None:
            st.divider()
            st.markdown("**Resumen de evaluación**")
            st.json(
                {
                    "modelo": result["model_label"],
                    "checkpoint": result["checkpoint_name"],
                    "umbral": result["metrics"]["threshold"],
                    "dice": result["metrics"]["dice"],
                    "iou": result["metrics"]["iou"],
                    "tp": result["metrics"]["tp"],
                    "fp": result["metrics"]["fp"],
                    "fn": result["metrics"]["fn"],
                    "tn": result["metrics"]["tn"],
                },
                expanded=True,
            )

# -----------------------------------------------------------------------------
# Pie de página
# -----------------------------------------------------------------------------

st.divider()
st.markdown(
    """
    <div class="mv-footer">
        Prototipo académico de despliegue · Modelos CVAE V3 y V4 ·
        La interpretación de los resultados requiere revisión de la imagen
        y de la máscara generada.
    </div>
    """,
    unsafe_allow_html=True,
)
