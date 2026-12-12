"""Preprocesamiento, carga de checkpoints y métricas de segmentación."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from models import GlandularCVAE, PalpebralCVAE

HEIGHT = 640
WIDTH = 1280
THRESHOLD = 0.50


def load_model(task: str, checkpoint_path: str | Path, device: torch.device):
    """Reconstruye la arquitectura y carga el state_dict del checkpoint."""

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"No se encontró el checkpoint del modelo: {checkpoint_path}"
        )

    # Los checkpoints del proyecto son diccionarios con state_dict y metadatos.
    # weights_only=True evita la deserialización general de objetos Python.
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
    except TypeError:
        # Compatibilidad con versiones antiguas de PyTorch.
        checkpoint = torch.load(checkpoint_path, map_location=device)

    if not isinstance(checkpoint, dict):
        raise TypeError("El checkpoint no contiene un diccionario válido.")

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "El checkpoint no contiene 'model_state_dict'. "
            "Debe usarse el archivo .pth generado por el bloque de entrenamiento."
        )

    latent_dim = int(checkpoint.get("latent_dim", 64))

    if task == "glandular":
        model = GlandularCVAE(latent_dim=latent_dim)
    elif task == "palpebral":
        model = PalpebralCVAE(latent_dim=latent_dim)
    else:
        raise ValueError(f"Tarea de segmentación desconocida: {task}")

    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "Los pesos del checkpoint no coinciden con la arquitectura "
            f"configurada para la tarea '{task}'. Verifica que el .pth "
            "corresponda al cuaderno V3 o V4 indicado."
        ) from exc

    model.to(device)
    model.eval()
    return model, checkpoint


def _open_grayscale(image_bytes: bytes) -> tuple[Image.Image, np.ndarray]:
    """Abre el archivo y reproduce la conversión PIL a escala de grises."""

    try:
        with Image.open(BytesIO(image_bytes)) as source:
            gray_image = source.convert("L")
            gray_array = np.asarray(gray_image, dtype=np.uint8).copy()
    except Exception as exc:
        raise ValueError(
            "No fue posible leer la imagen. Usa un archivo PNG, JPG o TIFF válido."
        ) from exc

    if gray_array.shape != (HEIGHT, WIDTH):
        raise ValueError(
            "Dimensiones no compatibles con los modelos. "
            f"La imagen tiene {gray_array.shape[1]} × {gray_array.shape[0]} "
            f"(ancho × alto), pero el entrenamiento requiere "
            f"{WIDTH} × {HEIGHT}. No se redimensiona automáticamente."
        )

    return gray_image, gray_array


def prepare_meibography(image_bytes: bytes):
    """Convierte la meibografía a [1,1,640,1280] float32 en [0,1]."""

    gray_image, gray_array = _open_grayscale(image_bytes)
    normalized = gray_array.astype(np.float32) / 255.0
    tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)
    return gray_image, normalized, tensor


def prepare_reference_mask(mask_bytes: bytes):
    """Carga la máscara experta sin binarizar, como en los cuadernos."""

    gray_image, gray_array = _open_grayscale(mask_bytes)
    normalized = gray_array.astype(np.float32) / 255.0
    return gray_image, normalized


@torch.inference_mode()
def generate_mask(model: torch.nn.Module, X: torch.Tensor, task: str):
    """Genera usando la media del prior z=mu_p, como en la validación de V3/V4."""

    if task == "glandular":
        generated, _z, _mu_p, _logvar_p = model.generate(
            X,
            deterministic=True,
        )
    elif task == "palpebral":
        output = model.generate(X, deterministic=True)
        generated = output["Mgen"]
    else:
        raise ValueError(f"Tarea de segmentación desconocida: {task}")

    if generated.ndim != 4 or tuple(generated.shape) != (1, 1, HEIGHT, WIDTH):
        raise ValueError(
            f"El modelo devolvió una forma inesperada: {tuple(generated.shape)}."
        )

    if not torch.isfinite(generated).all().item():
        raise FloatingPointError("La máscara generada contiene NaN o infinito.")

    mask = generated[0, 0].detach().cpu().numpy().astype(np.float32)
    return np.clip(mask, 0.0, 1.0)


def calculate_metrics(reference: np.ndarray, prediction: np.ndarray,
                      threshold: float = THRESHOLD) -> dict[str, Any]:
    """Calcula Dice e IoU binarios usando el umbral del protocolo de evaluación."""

    if reference.shape != prediction.shape:
        raise ValueError(
            f"Las máscaras deben tener la misma forma: "
            f"{reference.shape} y {prediction.shape}."
        )
    if reference.shape != (HEIGHT, WIDTH):
        raise ValueError(
            f"Las máscaras deben medir {WIDTH} × {HEIGHT} píxeles."
        )
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("El umbral debe pertenecer al intervalo [0,1].")

    ref_bin = reference >= threshold
    pred_bin = prediction >= threshold

    tp = int(np.count_nonzero(ref_bin & pred_bin))
    fp = int(np.count_nonzero(~ref_bin & pred_bin))
    fn = int(np.count_nonzero(ref_bin & ~pred_bin))
    tn = int(np.count_nonzero(~ref_bin & ~pred_bin))

    dice_denominator = 2 * tp + fp + fn
    iou_denominator = tp + fp + fn

    dice = 1.0 if dice_denominator == 0 else (2.0 * tp) / dice_denominator
    iou = 1.0 if iou_denominator == 0 else tp / iou_denominator

    return {
        "dice": float(dice),
        "iou": float(iou),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "threshold": float(threshold),
    }


def to_grayscale_png(array: np.ndarray) -> bytes:
    """Codifica una matriz [0,1] como PNG de 8 bits."""

    image_u8 = np.rint(np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    buffer = BytesIO()
    Image.fromarray(image_u8).save(buffer, format="PNG")
    return buffer.getvalue()


def binary_mask_png(array: np.ndarray, threshold: float = THRESHOLD) -> bytes:
    """Codifica la máscara umbralizada como PNG binario blanco/negro."""

    binary = (array >= threshold).astype(np.uint8) * 255
    buffer = BytesIO()
    Image.fromarray(binary).save(buffer, format="PNG")
    return buffer.getvalue()


def make_overlay(gray_image: np.ndarray, mask: np.ndarray,
                 threshold: float = THRESHOLD) -> np.ndarray:
    """Superpone en rojo los píxeles positivos sobre la imagen en grises."""

    base = np.repeat(gray_image[..., None], 3, axis=2).astype(np.float32)
    foreground = mask >= threshold
    red = np.zeros_like(base)
    red[..., 0] = 255.0
    base[foreground] = 0.45 * base[foreground] + 0.55 * red[foreground]
    return np.clip(base, 0, 255).astype(np.uint8)


def make_error_map(reference: np.ndarray, prediction: np.ndarray,
                   threshold: float = THRESHOLD) -> np.ndarray:
    """Mapa de errores: TP verde, FP rojo, FN azul (convención del cuaderno)."""

    ref_bin = reference >= threshold
    pred_bin = prediction >= threshold

    tp = ref_bin & pred_bin
    fp = (~ref_bin) & pred_bin
    fn = ref_bin & (~pred_bin)

    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    image[tp] = (26, 191, 38)       # Verde: verdadero positivo
    image[fp] = (255, 26, 26)       # Rojo: falso positivo
    image[fn] = (26, 89, 255)       # Azul: falso negativo
    return image
