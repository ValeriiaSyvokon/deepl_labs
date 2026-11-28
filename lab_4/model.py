"""Loading the trained ResNet-18 checkpoint from Lab 3."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision.models import resnet18

EXPECTED_CLASSES = ("buildings", "forest", "glacier", "mountain", "sea", "street")


def load_lab3_checkpoint(model_path: Path) -> tuple[nn.Module, dict[str, Any], int]:
    if not model_path.is_file():
        raise FileNotFoundError(f"Не знайдено файл моделі ЛР3: {model_path}")

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(checkpoint, dict):
        raise TypeError("Очікується checkpoint-словник із ЛР3.")

    required = {"state_dict", "regime", "seed", "classes", "img_size"}
    missing = sorted(required.difference(checkpoint))
    if missing:
        raise KeyError(f"У checkpoint відсутні обов'язкові ключі: {missing}")

    classes = tuple(str(name).lower() for name in checkpoint["classes"])
    if classes != EXPECTED_CLASSES:
        raise ValueError(
            f"Порядок classes у checkpoint {classes} не збігається з порядком ЛР3: "
            f"{EXPECTED_CLASSES}"
        )

    raw_size = checkpoint["img_size"]
    if isinstance(raw_size, (tuple, list)):
        if len(raw_size) != 2 or int(raw_size[0]) != int(raw_size[1]):
            raise ValueError(f"Очікується квадратний img_size, отримано {raw_size!r}.")
        image_size = int(raw_size[0])
    else:
        image_size = int(raw_size)
    if image_size <= 0:
        raise ValueError(f"Некоректний img_size у checkpoint: {raw_size!r}")

    model = resnet18(weights=None)
    model.fc = nn.Linear(512, len(EXPECTED_CLASSES))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.cpu().eval()
    return model, checkpoint, image_size
