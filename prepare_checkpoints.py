"""Convierte checkpoints de entrenamiento en archivos ligeros para inferencia.

Uso:
    python prepare_checkpoints.py ruta_checkpoint_completo.pth weights/checkpoint_web.pth

Se conservan los pesos y metadatos de inferencia. Se omiten optimizer_state_dict
e historial, que no son necesarios para desplegar el modelo.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


METADATA_KEYS = (
    "latent_dim",
    "epoch",
    "val_prior_seg_loss",
    "val_prior_dice_binario",
    "best_metric",
    "selection_threshold",
    "validation_generation",
    "architecture",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="Checkpoint completo de Colab.")
    parser.add_argument("destination", type=Path, help="Checkpoint reducido de inferencia.")
    args = parser.parse_args()

    if not args.source.is_file():
        raise FileNotFoundError(f"No existe el checkpoint: {args.source}")

    try:
        original = torch.load(
            args.source,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        original = torch.load(args.source, map_location="cpu")

    if not isinstance(original, dict) or not isinstance(
        original.get("model_state_dict"), dict
    ):
        raise ValueError(
            "El archivo no contiene el diccionario model_state_dict esperado."
        )

    reduced = {
        "model_state_dict": original["model_state_dict"],
    }
    for key in METADATA_KEYS:
        if key in original:
            reduced[key] = original[key]

    args.destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(reduced, args.destination)

    source_mb = args.source.stat().st_size / (1024 ** 2)
    destination_mb = args.destination.stat().st_size / (1024 ** 2)

    print(f"Checkpoint fuente: {args.source} ({source_mb:.2f} MiB)")
    print(f"Checkpoint web:    {args.destination} ({destination_mb:.2f} MiB)")
    print("Se conservaron model_state_dict y metadatos de inferencia.")
    print("Se omitieron optimizer_state_dict e historial.")


if __name__ == "__main__":
    main()
