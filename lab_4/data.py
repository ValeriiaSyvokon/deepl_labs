"""Dataset and deterministic split/calibration handling for Lab 4."""
from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
EXPECTED_SPLIT = {
    "train": {"count": 1200, "filename_sum": 11_993_084},
    "test": {"count": 1502, "filename_sum": 33_351_444},
}
EXPECTED_CALIBRATION = {
    "count": 200,
    "filename_sum": 1_921_470,
    "class_counts": {
        "buildings": 40,
        "forest": 35,
        "glacier": 36,
        "mountain": 33,
        "sea": 29,
        "street": 27,
    },
}


@dataclass(frozen=True)
class SplitRecord:
    part: str
    filename: str
    class_name: str
    path_value: str


def _find_column(fieldnames: list[str], candidates: Iterable[str], purpose: str) -> str:
    normalized = {name.strip().lower(): name for name in fieldnames if name}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    raise ValueError(
        f"Не вдалося визначити стовпець {purpose!r} у split.csv. "
        f"Наявні стовпці: {fieldnames}. Очікувані назви: {list(candidates)}."
    )


def _normalise_class(value: str, classes: tuple[str, ...]) -> str:
    value = value.strip().lower()
    if value in classes:
        return value
    if value.isdigit():
        index = int(value)
        if 0 <= index < len(classes):
            return classes[index]
    raise ValueError(
        f"Невідомий клас {value!r}. Очікуються назви {classes} "
        "або їхні індекси від 0 до 5."
    )


def _infer_class(raw_path: str, classes: tuple[str, ...]) -> str | None:
    parts = [part.lower() for part in Path(raw_path.replace("\\", "/")).parts]
    for part in parts:
        if part in classes:
            return part
    return None


def _numeric_filename(filename: str) -> int:
    name = Path(filename.replace("\\", "/")).name
    match = re.match(r"^(\d+)", Path(name).stem)
    if not match:
        raise ValueError(
            f"Ім'я файлу {filename!r} не починається з числового ID; "
            "неможливо перевірити контрольну суму split.csv."
        )
    return int(match.group(1))


def read_split(split_csv: Path, classes: tuple[str, ...]) -> list[SplitRecord]:
    if not split_csv.is_file():
        raise FileNotFoundError(f"Не знайдено split.csv: {split_csv}")

    with split_csv.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError("split.csv порожній або не містить заголовка.")
        fieldnames = list(reader.fieldnames)
        part_col = _find_column(
            fieldnames, ("part", "split", "subset", "set"), "частини поділу"
        )
        filename_col = _find_column(
            fieldnames,
            ("filename", "file_name", "file", "image", "image_name", "image_id", "id", "path", "image_path", "filepath", "file_path", "relative_path", "image_file"),
            "імені файлу/шляху",
        )
        class_col = next(
            (
                {name.strip().lower(): name for name in fieldnames if name}[candidate]
                for candidate in ("class", "class_name", "label", "category", "target")
                if candidate in {name.strip().lower() for name in fieldnames if name}
            ),
            None,
        )

        records: list[SplitRecord] = []
        for line_no, row in enumerate(reader, start=2):
            part = (row.get(part_col) or "").strip().lower()
            if part not in {"train", "test"}:
                # Validation may be present in the original CSV, but this lab
                # deliberately uses only train and test.
                continue
            raw_path = (row.get(filename_col) or "").strip()
            if not raw_path:
                raise ValueError(f"Порожнє ім'я файлу у split.csv, рядок {line_no}.")
            filename = Path(raw_path.replace("\\", "/")).name
            if not Path(filename).suffix:
                filename += ".jpg"
            class_value = (row.get(class_col) or "").strip() if class_col else ""
            if class_value:
                class_name = _normalise_class(class_value, classes)
            else:
                inferred = _infer_class(raw_path, classes)
                if inferred is None:
                    raise ValueError(
                        f"У рядку {line_no} немає стовпця класу, а клас не вдається "
                        f"визначити зі шляху {raw_path!r}. Додайте стовпець class/label."
                    )
                class_name = inferred
            records.append(
                SplitRecord(part=part, filename=filename, class_name=class_name, path_value=raw_path)
            )

    if not records:
        raise ValueError("У split.csv не знайдено рядків part=train або part=test.")
    return records


def _first_existing(candidates: list[Path], description: str) -> Path:
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Не вдалося знайти теку {description}. Перевірені шляхи:\n" +
        "\n".join(f"  - {p}" for p in candidates)
    )


def resolve_dataset_dirs(data_root: Path) -> tuple[Path, Path]:
    root = data_root.expanduser().resolve()
    train_dir = _first_existing(
        [root / "seg_train" / "seg_train", root / "seg_train"], "seg_train"
    )
    test_dir = _first_existing(
        [root / "seg_test" / "seg_test", root / "seg_test"], "seg_test"
    )
    return train_dir, test_dir


def resolve_image_path(
    record: SplitRecord,
    data_root: Path,
    train_dir: Path,
    test_dir: Path,
) -> Path:
    raw = record.path_value.replace("\\", "/")
    raw_path = Path(raw)
    base_dir = train_dir if record.part == "train" else test_dir
    candidates: list[Path] = []
    if raw_path.is_absolute():
        candidates.append(raw_path)
    else:
        candidates.extend(
            [
                data_root / raw_path,
                base_dir / raw_path,
                base_dir / record.class_name / record.filename,
            ]
        )
        # Rows sometimes store seg_train/<class>/<file> or seg_test/<class>/<file>.
        parts = list(raw_path.parts)
        if len(parts) > 1 and parts[0].lower() in {"seg_train", "seg_test"}:
            candidates.append(base_dir.joinpath(*parts[1:]))
        candidates.append(base_dir / record.filename)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Не знайдено зображення {record.path_value!r} (part={record.part}, "
        f"class={record.class_name}). Перевірені шляхи:\n" +
        "\n".join(f"  - {p}" for p in candidates)
    )


class IntelImageDataset(Dataset):
    def __init__(
        self,
        records: list[SplitRecord],
        data_root: Path,
        train_dir: Path,
        test_dir: Path,
        classes: tuple[str, ...],
        image_size: int,
    ) -> None:
        self.records = records
        self.classes = classes
        self.class_to_idx = {name: i for i, name in enumerate(classes)}
        self.paths = [resolve_image_path(r, data_root, train_dir, test_dir) for r in records]
        self.labels = [self.class_to_idx[r.class_name] for r in records]
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[index]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, self.labels[index]

    def image_tensor(self, index: int) -> torch.Tensor:
        return self[index][0]


def validate_split(records: list[SplitRecord]) -> dict[str, Any]:
    by_part = {
        part: [record for record in records if record.part == part]
        for part in ("train", "test")
    }
    actual: dict[str, Any] = {}
    errors: list[str] = []
    for part, rows in by_part.items():
        filename_sum = sum(_numeric_filename(row.filename) for row in rows)
        actual[part] = {"count": len(rows), "filename_sum": filename_sum}
        expected = EXPECTED_SPLIT[part]
        if len(rows) != expected["count"] or filename_sum != expected["filename_sum"]:
            errors.append(
                f"{part}: фактично count={len(rows)}, сума ID={filename_sum}; "
                f"очікується count={expected['count']}, сума ID={expected['filename_sum']}"
            )
    if errors:
        raise ValueError(
            "Контроль split.csv не пройдено. Виправте split.csv за результатами ЛР3:\n" +
            "\n".join(errors)
        )
    return actual


def select_calibration_records(records: list[SplitRecord]) -> tuple[list[SplitRecord], dict[str, Any]]:
    train_rows = [row for row in records if row.part == "train"]
    # The assignment explicitly requires sorting by filename as strings.
    train_rows.sort(key=lambda row: row.filename)
    indices = np.random.default_rng(0).permutation(len(train_rows))[:200]
    selected = [train_rows[int(index)] for index in indices]
    class_counts = dict(Counter(row.class_name for row in selected))
    class_counts = {name: class_counts.get(name, 0) for name in EXPECTED_CALIBRATION["class_counts"]}
    filename_sum = sum(_numeric_filename(row.filename) for row in selected)

    actual = {
        "count": len(selected),
        "filename_sum": filename_sum,
        "class_counts": class_counts,
        "selected_filenames": [row.filename for row in selected],
    }
    expected = EXPECTED_CALIBRATION
    if (
        actual["count"] != expected["count"]
        or actual["filename_sum"] != expected["filename_sum"]
        or actual["class_counts"] != expected["class_counts"]
    ):
        raise ValueError(
            "Контроль калібрувальної вибірки не пройдено. "
            f"Отримано: count={actual['count']}, сума ID={actual['filename_sum']}, "
            f"класи={actual['class_counts']}; очікується: count={expected['count']}, "
            f"сума ID={expected['filename_sum']}, класи={expected['class_counts']}. "
            "Перевірте split.csv та сортування filename як рядків."
        )
    return selected, actual


def make_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
