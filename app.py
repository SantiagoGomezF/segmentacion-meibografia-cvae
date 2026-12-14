from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import streamlit as st
import torch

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
            "Generación de una máscara que identifica las estructuras "
            "glandulares de Meibomio visibles en la meibografía infrarroja. "
            "Esta tarea se entrenó con máscaras glandulares y se orienta a "
            "delimitar las glándulas, no la totalidad de la región palpebral."
        ),
        "short_description": "Identificación de estructuras glandulares",
        "icon": "🧬",
        "version": "V3",
        "target": "Glándulas de Meibomio",
        "output": "Máscara glandular",
    },
    "Segmentación de la región palpebral (V4)": {
        "task": "palpebral",
        "checkpoint": WEIGHTS_DIR / "cvae_mejor_modelo_parpado.pth",
        "description": (
            "Generación de una máscara que delimita la región palpebral "
            "visible en la meibografía infrarroja. Esta tarea se entrenó con "
            "máscaras palpebrales y no representa una segmentación individual "
            "de las glándulas de Meibomio."
        ),
        "short_description": "Delimitación de la región palpebral",
        "icon": "👁️",
        "version": "V4",
        "target": "Región palpebral",
        "output": "Máscara palpebral",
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

    .stApp { background: var(--mv-bg); color: var(--mv-ink); }
    [data-testid="stHeader"] { background: rgba(234, 240, 243, 0.94); }

    .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 3.5rem;
    }

    h1, h2, h3, h4 {
        color: var(--mv-ink);
        letter-spacing: -0.025em;
    }

    p, li, label, [data-testid="stMarkdownContainer"] { line-height: 1.55; }

    .mv-hero {
        background: linear-gradient(118deg, #183B4E 0%, #205B66 58%, #167C75 100%);
        border-radius: 22px;
        padding: 2rem 2.2rem;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
        box-shadow: 0 12px 30px rgba(24, 59, 78, 0.12);
    }
    .mv-brand-row {
        display: flex; align-items: center; gap: .65rem;
        margin-bottom: 1.15rem;
    }
    .mv-brand-mark {
        display: inline-flex; align-items: center; justify-content: center;
        width: 2.35rem; height: 2.35rem; border-radius: 11px;
        background: rgba(255,255,255,.16); font-size: 1.25rem;
    }
    .mv-brand-name {
        color: #E7F5F3; font-size: .78rem; font-weight: 750;
        letter-spacing: .13em; text-transform: uppercase;
    }
    .mv-status {
        margin-left: auto; border: 1px solid rgba(255,255,255,.27);
        background: rgba(255,255,255,.12); color: #FFFFFF;
        border-radius: 999px; padding: .3rem .7rem;
        font-size: .72rem; font-weight: 650; letter-spacing: .04em;
    }
    .mv-hero h1 {
        color: #FFFFFF !important; font-size: clamp(1.8rem, 3.2vw, 2.65rem);
        line-height: 1.12; margin: 0 0 .75rem 0; max-width: 900px;
    }
    .mv-hero-copy {
        color: #E2EFEE; font-size: 1rem; max-width: 940px;
        margin-bottom: 1.15rem;
    }
    .mv-chip-row { display: flex; flex-wrap: wrap; gap: .5rem; }
    .mv-chip {
        display: inline-block; border-radius: 999px; padding: .32rem .68rem;
        background: rgba(255,255,255,.13); border: 1px solid rgba(255,255,255,.18);
        color: #F1FAF9; font-size: .75rem; font-weight: 600;
    }

    .mv-section-kicker {
        color: var(--mv-teal); font-size: .72rem; font-weight: 800;
        letter-spacing: .13em; text-transform: uppercase; margin-bottom: .18rem;
    }
    .mv-section-title {
        color: var(--mv-ink); font-size: 1.35rem; line-height: 1.25;
        font-weight: 760; margin-bottom: .25rem;
    }
    .mv-section-copy {
        color: var(--mv-muted); font-size: .91rem; margin-bottom: .75rem;
    }
    .mv-card-title { color: var(--mv-ink); font-weight: 750; font-size: 1rem; }
    .mv-card-copy { color: var(--mv-muted); font-size: .86rem; line-height: 1.5; }
    .mv-step {
        display: inline-flex; align-items: center; justify-content: center;
        width: 1.65rem; height: 1.65rem; border-radius: 8px;
        background: var(--mv-mint); color: var(--mv-teal-dark);
        font-size: .78rem; font-weight: 800; margin-right: .45rem;
    }
    .mv-note {
        background: #EAF3F4; border-left: 4px solid var(--mv-teal);
        border-radius: 0 10px 10px 0; padding: .8rem 1rem;
        color: #31515D; font-size: .88rem; line-height: 1.5;
    }
    .mv-info-card {
        height: 100%; background: #FFFFFF; border: 1px solid var(--mv-line);
        border-radius: 13px; padding: .95rem 1rem;
        box-shadow: 0 3px 12px rgba(24,59,78,.035);
    }
    .mv-info-label {
        color: var(--mv-muted); font-size: .72rem; font-weight: 750;
        letter-spacing: .06em; text-transform: uppercase; margin-bottom: .25rem;
    }
    .mv-info-value { color: var(--mv-ink); font-size: 1rem; font-weight: 800; }
    .mv-info-caption { color: var(--mv-muted); font-size: .78rem; margin-top: .2rem; }

    .mv-kpi-card {
        background: #FFFFFF; border: 1px solid var(--mv-line);
        border-radius: 13px; padding: 1rem 1.15rem; min-height: 112px;
        box-shadow: 0 3px 12px rgba(24,59,78,.045);
    }
    .mv-kpi-label {
        color: #607681 !important; font-size: .77rem; font-weight: 750;
        letter-spacing: .055em; text-transform: uppercase; margin-bottom: .35rem;
    }
    .mv-kpi-value {
        color: #183B4E !important; font-size: clamp(1.8rem, 3vw, 2.25rem);
        line-height: 1.15; font-weight: 800; font-variant-numeric: tabular-nums;
    }
    .mv-kpi-caption { color: #607681 !important; font-size: .76rem; margin-top: .3rem; }

    .mv-flow {
        display: flex; align-items: center; justify-content: space-between;
        gap: .5rem; background: #FFFFFF; border: 1px solid var(--mv-line);
        border-radius: 13px; padding: .9rem 1rem; margin: .6rem 0 1rem 0;
    }
    .mv-flow-node { flex: 1; text-align: center; color: var(--mv-ink); }
    .mv-flow-node strong { display: block; font-size: .85rem; }
    .mv-flow-node span { display: block; color: var(--mv-muted); font-size: .73rem; }
    .mv-flow-arrow { color: var(--mv-teal); font-weight: 900; font-size: 1.1rem; }

    div[data-testid="stFileUploader"] {
        background: #FFFFFF; border: 1px dashed #B9CFD0;
        border-radius: 13px; padding: .65rem;
    }
    div[data-testid="stFileUploader"] section { border: 0; }

    div[data-testid="stButton"] > button,
    div[data-testid="stDownloadButton"] > button {
        border-radius: 10px; font-weight: 700; min-height: 2.65rem;
        transition: all .15s ease-in-out;
    }
    div[data-testid="stButton"] > button[kind="primary"] {
        background: var(--mv-teal); border: 1px solid var(--mv-teal); color: #FFFFFF;
    }
    div[data-testid="stButton"] > button[kind="primary"]:hover {
        background: var(--mv-teal-dark); border-color: var(--mv-teal-dark);
    }

    div[data-testid="stTabs"] [data-baseweb="tab-list"],
    div[data-testid="stTabs"] [role="tablist"] {
        display: flex !important; flex-wrap: wrap !important; gap: .55rem !important;
        border-bottom: 0 !important; background: transparent !important;
        padding: .2rem 0 .65rem 0 !important;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"],
    div[data-testid="stTabs"] button[role="tab"] {
        color: #183B4E !important; background: #FFFFFF !important;
        border: 1px solid #C8D8DC !important; border-radius: 11px !important;
        font-weight: 750 !important; padding: .68rem 1.05rem !important;
        min-height: 2.75rem !important; opacity: 1 !important;
        box-shadow: 0 2px 7px rgba(24,59,78,.06) !important;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"] *,
    div[data-testid="stTabs"] button[role="tab"] * {
        color: #183B4E !important; opacity: 1 !important; font-weight: 750 !important;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"]:hover,
    div[data-testid="stTabs"] button[role="tab"]:hover {
        background: #E3F1EF !important; border-color: #8CBDB6 !important;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"],
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #FFFFFF !important; background: #167C75 !important;
        border-color: #167C75 !important;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] *,
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] * {
        color: #FFFFFF !important;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid var(--mv-line); border-radius: 12px; overflow: hidden;
    }
    div[data-testid="stAlert"] { border-radius: 11px; }
    .mv-footer {
        color: #70838B; font-size: .78rem; text-align: center;
        padding: 1rem 0 .25rem 0;
    }

    /* Ajustes exclusivos de impresión: el sitio interactivo no cambia. */
    @media print {
        @page { size: A4; margin: 12mm; }
        .stApp { background: #FFFFFF !important; }
        [data-testid="stHeader"], [data-testid="stToolbar"],
        [data-testid="stStatusWidget"], [data-testid="stSidebar"],
        [data-testid="stFileUploader"] button,
        [data-testid="stButton"], [data-testid="stDownloadButton"] {
            display: none !important;
        }
        .block-container {
            max-width: 100% !important; padding: 0 !important;
        }
        .mv-hero, .mv-note, .mv-info-card, .mv-kpi-card,
        [data-testid="stVerticalBlockBorderWrapper"] {
            break-inside: avoid !important;
            page-break-inside: avoid !important;
            -webkit-print-color-adjust: exact;
            print-color-adjust: exact;
        }
        .mv-hero { padding: 18px 22px !important; }
        .mv-hero h1 { font-size: 23px !important; }
        .mv-hero-copy { font-size: 10pt !important; }
        .mv-section-title { font-size: 15pt !important; }
        .mv-section-copy { font-size: 9pt !important; }
        .mv-flow { break-inside: avoid !important; }
        img { max-width: 100% !important; height: auto !important; }
        [data-testid="stTabs"] [role="tablist"] { display: none !important; }
        [data-testid="stTabs"] [data-baseweb="tab-panel"] {
            display: block !important;
        }
        .mv-footer { padding-top: 10px !important; }
    }

    @media (max-width: 700px) {
        .block-container { padding: 1rem 1rem 2rem 1rem; }
        .mv-hero { padding: 1.4rem; border-radius: 16px; }
        .mv-status { display: none; }
        .mv-flow { flex-wrap: wrap; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Utilidades
# -----------------------------------------------------------------------------

@st.cache_resource(max_entries=1, show_spinner="Cargando arquitectura y pesos del modelo...")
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


def info_card(label: str, value: str, caption: str = "") -> str:
    return (
        '<div class="mv-info-card">'
        f'<div class="mv-info-label">{label}</div>'
        f'<div class="mv-info-value">{value}</div>'
        f'<div class="mv-info-caption">{caption}</div>'
        '</div>'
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
            Plataforma académica para generar e inspeccionar máscaras de estructuras
            glandulares y de la región palpebral en imágenes infrarrojas, mediante
            Autoencoders Variacionales Condicionados (CVAE).
        </div>
        <div class="mv-chip-row">
            <span class="mv-chip">Deep learning</span>
            <span class="mv-chip">Meibografía infrarroja</span>
            <span class="mv-chip">Segmentación glandular</span>
            <span class="mv-chip">Segmentación palpebral</span>
            <span class="mv-chip">Evaluación cuantitativa</span>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="mv-note">
        <strong>Alcance experimental.</strong> Esta aplicación constituye un
        prototipo académico para el análisis y la segmentación de imágenes.
        Sus resultados no constituyen un diagnóstico médico ni sustituyen la
        valoración de un profesional; deben interpretarse mediante la inspección
        de la imagen y de la máscara generada.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="mv-flow">
        <div class="mv-flow-node"><strong>01 · Entrada</strong><span>Meibografía y referencia opcional</span></div>
        <div class="mv-flow-arrow">→</div>
        <div class="mv-flow-node"><strong>02 · Inferencia</strong><span>Selección y ejecución del CVAE</span></div>
        <div class="mv-flow-arrow">→</div>
        <div class="mv-flow-node"><strong>03 · Salida</strong><span>Máscara, evaluación y exportación</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Resultados experimentales del conjunto TEST
# -----------------------------------------------------------------------------

section_heading(
    "00",
    "Desempeño experimental",
    "Referencia de los modelos en el conjunto TEST",
    "Resultados agregados obtenidos durante la evaluación experimental de los "
    "modelos finales. Se presentan como contexto previo al análisis de nuevas imágenes.",
)

st.markdown(
    "Los valores corresponden al desempeño global sobre imágenes del conjunto "
    "TEST y **no son predicciones de la imagen que se cargue a continuación**. "
    "Las dos versiones resuelven tareas anatómicas diferentes; por tanto, sus "
    "métricas no deben interpretarse como una comparación directa de superioridad."
)

test_v3, test_v4 = st.columns(2, gap="large")

with test_v3:
    with st.container(border=True):
        st.markdown("### 🧬 V3 · Segmentación glandular")
        st.caption("Conjunto TEST · 53 imágenes")
        c1, c2 = st.columns(2, gap="small")
        with c1:
            st.markdown(
                "<div class='mv-kpi-card'><div class='mv-kpi-label'>Dice medio</div>"
                "<div class='mv-kpi-value'>0.7846</div><div class='mv-kpi-caption'>± 0.0630 (DE)</div></div>",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                "<div class='mv-kpi-card'><div class='mv-kpi-label'>IoU medio</div>"
                "<div class='mv-kpi-value'>0.6498</div><div class='mv-kpi-caption'>± 0.0820 (DE)</div></div>",
                unsafe_allow_html=True,
            )
        st.caption("Área positiva: referencia 5.6023 % · generada 6.0273 % · diferencia +0.4250 puntos porcentuales.")
        with st.expander("Estadísticos adicionales de V3"):
            st.dataframe(
                {
                    "Estadístico": ["Mediana Dice", "Mínimo Dice", "Máximo Dice", "Mediana IoU", "Mínimo IoU", "Máximo IoU"],
                    "Valor": [0.792959, 0.587756, 0.873582, 0.656944, 0.416186, 0.775539],
                }, hide_index=True, use_container_width=True
            )

with test_v4:
    with st.container(border=True):
        st.markdown("### 👁️ V4 · Segmentación palpebral")
        st.caption("Conjunto TEST · 50 imágenes")
        c1, c2 = st.columns(2, gap="small")
        with c1:
            st.markdown(
                "<div class='mv-kpi-card'><div class='mv-kpi-label'>Dice medio</div>"
                "<div class='mv-kpi-value'>0.9524</div><div class='mv-kpi-caption'>± 0.0220 (DE)</div></div>",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                "<div class='mv-kpi-card'><div class='mv-kpi-label'>IoU medio</div>"
                "<div class='mv-kpi-value'>0.9099</div><div class='mv-kpi-caption'>± 0.0395 (DE)</div></div>",
                unsafe_allow_html=True,
            )
        st.caption("Área positiva: referencia 17.6838 % · generada 17.8691 % · diferencia +0.1853 puntos porcentuales.")
        with st.expander("Estadísticos adicionales de V4"):
            st.dataframe(
                {
                    "Estadístico": ["Mediana Dice", "Mínimo Dice", "Máximo Dice", "Mediana IoU", "Mínimo IoU", "Máximo IoU"],
                    "Valor": [0.957755, 0.886596, 0.984777, 0.918934, 0.796293, 0.970010],
                }, hide_index=True, use_container_width=True
            )

with st.expander("Cómo interpretar estos resultados y sus límites"):
    st.markdown(
        """
        - **Dice** e **IoU** resumen el solapamiento entre las máscaras generadas y las referencias del conjunto TEST.
        - La desviación estándar (DE) describe la dispersión de los resultados entre imágenes; no es un intervalo de confianza.
        - Los valores agregados no establecen un umbral universal de aceptación para estudios de meibografía. La idoneidad depende del objetivo, los datos, el protocolo de anotación y el uso previsto.
        - V3 segmenta estructuras glandulares y V4 delimita la región palpebral. Al tratarse de objetivos anatómicos distintos, no debe concluirse que una versión es intrínsecamente mejor por presentar métricas mayores.
        - Estos resultados proceden de la evaluación experimental del proyecto y no constituyen validación clínica ni garantizan el mismo desempeño en datos externos.
        """
    )

st.divider()

# -----------------------------------------------------------------------------
# 1. Carga de imágenes
# -----------------------------------------------------------------------------

section_heading(
    "01",
    "Datos de entrada",
    "Cargar imágenes",
    "Incorpora una meibografía y, opcionalmente, su máscara de referencia experta.",
)

dim_col, format_col, reference_col = st.columns(3, gap="medium")
with dim_col:
    st.markdown(info_card("Dimensiones requeridas", "1280 × 640 px", "Ancho × alto"), unsafe_allow_html=True)
with format_col:
    st.markdown(info_card("Formatos admitidos", "PNG · JPG · TIFF", "Imagen en escala de grises durante el preprocesamiento"), unsafe_allow_html=True)
with reference_col:
    st.markdown(info_card("Máscara experta", "Opcional", "Necesaria para calcular Dice e IoU"), unsafe_allow_html=True)

st.write("")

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
        preview_image, preview_array, _ = prepare_meibography(uploaded_image.getvalue())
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
        ref_preview, ref_array_preview = prepare_reference_mask(uploaded_reference.getvalue())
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
            "La máscara experta es opcional. Sin ella se genera la segmentación, "
            "pero no se calculan Dice ni IoU."
        )

with st.expander("Condiciones y preparación de los datos de entrada"):
    st.markdown(
        """
        - **Dimensiones:** 1280 × 640 píxeles (ancho × alto).
        - **Formatos:** PNG, JPG/JPEG y TIFF.
        - **Preprocesamiento:** conversión a escala de grises y normalización
          de intensidades al intervalo `[0, 1]`.
        - **Correspondencia:** la máscara de referencia debe corresponder a la
          misma meibografía, representar la tarea anatómica seleccionada
          (glandular para V3 o palpebral para V4) y estar espacialmente alineada
          con la imagen. Tener las mismas dimensiones no garantiza por sí solo
          que la correspondencia sea correcta.
        - **Redimensionamiento:** la aplicación no modifica automáticamente
          las dimensiones originales; los archivos incompatibles se rechazan.
        """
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
        st.write("")
        target_col, output_col = st.columns(2)
        with target_col:
            st.markdown(info_card("Objetivo anatómico", selected_config["target"]), unsafe_allow_html=True)
        with output_col:
            st.markdown(info_card("Producto de salida", selected_config["output"]), unsafe_allow_html=True)

    with status_col:
        st.markdown("**Estado de los datos**")
        if uploaded_image is not None and preview_image is not None:
            st.success("Meibografía validada")
        else:
            st.info("Pendiente de meibografía")

        if uploaded_reference is not None and reference_is_valid:
            st.success("Referencia disponible · evaluación activada")
        else:
            st.caption("Sin referencia válida · generación sin métricas de comparación")

with st.expander("Consultar detalles metodológicos del modelo"):
    st.markdown(
        f"""
        **Modelo seleccionado:** {selected_config['version']} · {selected_config['target']}.

        El CVAE integra un codificador posterior, un prior condicionado por la
        imagen y un decodificador que genera la máscara. Durante la inferencia,
        la salida se obtiene de forma determinista utilizando la media del prior
        (`z = μₚ`), sin muestreo aleatorio. Para la evaluación binaria, la máscara
        generada y la referencia se umbralizan con **{THRESHOLD:.2f}**.

        La evaluación cuantitativa solo se habilita cuando se proporciona una
        máscara de referencia válida. Esta debe pertenecer a la misma imagen,
        corresponder a la tarea anatómica seleccionada y estar espacialmente alineada.
        """
    )

image_bytes = uploaded_image.getvalue() if uploaded_image is not None else None
reference_bytes = uploaded_reference.getvalue() if uploaded_reference is not None else None

current_key = (
    make_result_key(image_bytes, reference_bytes, selected_config["task"])
    if image_bytes is not None
    else None
)

can_run = (
    image_bytes is not None
    and preview_image is not None
    and (uploaded_reference is None or reference_is_valid)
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
            gray_pil, _, X = prepare_meibography(image_bytes)
            original_uint8 = np.asarray(gray_pil, dtype=np.uint8).copy()

            reference = None
            if reference_bytes is not None:
                _, reference = prepare_reference_mask(reference_bytes)

            model, checkpoint = cached_model(
                selected_config["task"],
                str(selected_config["checkpoint"]),
            )

            prediction = generate_mask(model, X, selected_config["task"])
            metrics = (
                calculate_metrics(reference, prediction, THRESHOLD)
                if reference is not None
                else None
            )

            st.session_state["segmentation_result"] = {
                "key": current_key,
                "task": selected_config["task"],
                "model_label": selected_label,
                "model_version": selected_config["version"],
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
            f"{exc}\n\nComprueba que el checkpoint correspondiente esté "
            "disponible en la carpeta `weights/` del repositorio y reinicia "
            "la aplicación."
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

    epoch_label = str(result["epoch"]) if result["epoch"] is not None else "No registrada"
    latent_label = str(result["latent_dim"]) if result["latent_dim"] is not None else "No registrada"

    st.caption(
        f"Tarea: {result['model_label']}  ·  "
        "Entrada: 1280 × 640 píxeles"
    )

    meta1, meta2, meta3, meta4 = st.columns(4, gap="medium")
    with meta1:
        st.markdown(info_card("Versión", result["model_version"], "Modelo seleccionado"), unsafe_allow_html=True)
    with meta2:
        st.markdown(info_card("Época", epoch_label, "Metadato del checkpoint"), unsafe_allow_html=True)
    with meta3:
        st.markdown(info_card("Dimensión latente", latent_label, "Metadato del checkpoint"), unsafe_allow_html=True)
    with meta4:
        st.markdown(info_card("Umbral", f"{THRESHOLD:.2f}", "Binarización de máscaras"), unsafe_allow_html=True)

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
                "Las métricas se calculan comparando la máscara generada con "
                "la máscara de referencia cargada. "
                f"Umbral binario aplicado: {THRESHOLD:.2f}."
                "</div>",
                unsafe_allow_html=True,
            )
    else:
        st.info(
            "La segmentación se generó correctamente. Para obtener Dice e IoU, "
            "carga también una máscara de referencia válida y vuelve a ejecutar el análisis."
        )

    binary = (result["prediction"] >= THRESHOLD).astype(np.uint8)
    overlay = make_overlay(result["original"], result["prediction"], THRESHOLD)

    tab_segmentation, tab_evaluation, tab_downloads = st.tabs(
        ["Resultados visuales", "Evaluación y errores", "Descargar resultados"]
    )

    with tab_segmentation:
        st.markdown(
            "Visualización de la entrada y de la salida generada por el modelo. "
            "La máscara binaria representa los píxeles que superan el umbral establecido."
        )
        image_col, mask_col = st.columns(2, gap="large")
        with image_col:
            st.markdown("**Meibografía original**")
            st.image(
                result["original"],
                caption="Imagen de entrada en escala de grises",
                clamp=True,
                use_container_width=True,
            )
        with mask_col:
            st.markdown("**Máscara binaria generada**")
            st.image(
                binary * 255,
                caption=f"Máscara umbralizada · umbral = {THRESHOLD:.2f}",
                clamp=True,
                use_container_width=True,
            )

        st.markdown("**Superposición de la segmentación**")
        st.caption(
            "La región resaltada en rojo corresponde a los píxeles positivos "
            "identificados por el modelo."
        )
        st.image(overlay, use_container_width=True)

        with st.expander("Consultar máscara continua"):
            st.caption(
                "Salida del modelo antes de aplicar el umbral de binarización. "
                "Los valores representan intensidades normalizadas en [0, 1]."
            )
            st.image(
                result["prediction"],
                caption="Máscara continua generada",
                clamp=True,
                use_container_width=True,
            )

    with tab_evaluation:
        if result["reference"] is not None:
            reference = result["reference"]
            comparison_map = make_error_map(reference, result["prediction"], THRESHOLD)

            st.markdown(
                "La evaluación compara la máscara generada con la referencia "
                "experta después de aplicar el mismo umbral de binarización."
            )

            ref_col, error_col = st.columns(2, gap="large")
            with ref_col:
                st.markdown("**Máscara de referencia**")
                st.image(
                    reference,
                    caption="Referencia experta",
                    clamp=True,
                    use_container_width=True,
                )
            with error_col:
                st.markdown("**Mapa de concordancia y errores**")
                st.image(
                    comparison_map,
                    caption="Distribución espacial de TP, FP y FN",
                    use_container_width=True,
                )

            legend1, legend2, legend3 = st.columns(3, gap="small")
            with legend1:
                st.markdown(info_card("Verde · TP", "Verdaderos positivos", "Coincidencia positiva entre ambas máscaras"), unsafe_allow_html=True)
            with legend2:
                st.markdown(info_card("Rojo · FP", "Falsos positivos", "Predicción positiva sin correspondencia en la referencia"), unsafe_allow_html=True)
            with legend3:
                st.markdown(info_card("Azul · FN", "Falsos negativos", "Región de referencia no identificada por el modelo"), unsafe_allow_html=True)

            metrics = result["metrics"]
            st.markdown("**Conteo de píxeles por categoría**")
            count_cols = st.columns(4, gap="small")
            count_items = [
                ("TP", metrics["tp"], "Verdaderos positivos"),
                ("FP", metrics["fp"], "Falsos positivos"),
                ("FN", metrics["fn"], "Falsos negativos"),
                ("TN", metrics["tn"], "Verdaderos negativos"),
            ]
            for count_col, (count_label, count_value, count_caption) in zip(count_cols, count_items):
                with count_col:
                    st.markdown(
                        f"<div class='mv-kpi-card'><div class='mv-kpi-label'>{count_label}</div>"
                        f"<div class='mv-kpi-value' style='font-size:1.45rem'>{count_value:,}</div>"
                        f"<div class='mv-kpi-caption'>{count_caption}</div></div>",
                        unsafe_allow_html=True,
                    )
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

            with st.expander("Interpretación de las métricas"):
                st.markdown(
                    r"""
                    - **Dice:** cuantifica la similitud entre las regiones positivas
                      de la máscara generada y la máscara de referencia.
                    - **IoU:** expresa la proporción entre la intersección y la unión
                      de ambas regiones.
                    - **TP, FP y FN:** intervienen directamente en el cálculo de
                      ambas métricas. **TN** representa los píxeles negativos
                      correctamente identificados y se presenta como información
                      complementaria.
                    """
                )
                st.latex(r"\mathrm{Dice} = \frac{2TP}{2TP + FP + FN}")
                st.latex(r"\mathrm{IoU} = \frac{TP}{TP + FP + FN}")

            st.caption(
                "Dice e IoU se calcularon después de umbralizar ambas máscaras "
                f"en {THRESHOLD:.2f}, siguiendo el criterio de evaluación "
                "implementado en los cuadernos."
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
                help="Exporta la salida del modelo antes de la umbralización.",
            )
            st.caption("Conserva los niveles de intensidad de la salida generada.")
        with download_col2:
            st.download_button(
                "Descargar máscara binaria (PNG)",
                data=binary_mask_png(result["prediction"], THRESHOLD),
                file_name=f"mascara_{result['task']}_binaria.png",
                mime="image/png",
                use_container_width=True,
                help="Exporta la máscara después de aplicar el umbral configurado.",
            )
            st.caption("Contiene una representación binaria de la segmentación.")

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
