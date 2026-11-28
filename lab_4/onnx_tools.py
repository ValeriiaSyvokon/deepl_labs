"""ONNX export, ONNX Runtime sessions, calibration reader and inference."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import checker
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch.utils.data import DataLoader

from data import IntelImageDataset, SplitRecord, make_transform


def export_fp32(model: torch.nn.Module, image_size: int, output_path: Path) -> float:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros((1, 3, image_size, image_size), dtype=torch.float32)
    start = time.perf_counter()
    with torch.inference_mode():
        torch.onnx.export(
            model,
            dummy,
            str(output_path),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={
                "input": {0: "batch"},
                "logits": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )
    elapsed = time.perf_counter() - start
    onnx_model = onnx.load(str(output_path))
    checker.check_model(onnx_model)
    return elapsed


def create_ort_session(model_path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    # Leave graph_optimization_level at the ONNX Runtime default, as required.
    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


class ImageCalibrationReader(CalibrationDataReader):
    """Feeds exactly one normalized image per calibration step."""

    def __init__(
        self,
        records: list[SplitRecord],
        data_root: Path,
        train_dir: Path,
        test_dir: Path,
        image_size: int,
    ) -> None:
        from data import resolve_image_path

        self.paths = [
            resolve_image_path(record, data_root, train_dir, test_dir)
            for record in records
        ]
        self.transform = make_transform(image_size)
        self._iterator: Iterator[dict[str, np.ndarray]] | None = None

    def _make_iterator(self) -> Iterator[dict[str, np.ndarray]]:
        from PIL import Image

        def generate():
            for path in self.paths:
                with Image.open(path) as image:
                    tensor = self.transform(image.convert("RGB"))
                array = tensor.unsqueeze(0).cpu().numpy().astype(np.float32, copy=False)
                yield {"input": array}

        return iter(generate())

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._iterator is None:
            self._iterator = self._make_iterator()
        return next(self._iterator, None)

    def rewind(self) -> None:
        self._iterator = self._make_iterator()


def preprocess_for_quantization(fp32_path: Path, prep_path: Path) -> float:
    prep_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    quant_pre_process(
        str(fp32_path),
        str(prep_path),
        skip_symbolic_shape=True,
    )
    return time.perf_counter() - start


def quantize_int8(
    prep_path: Path,
    output_path: Path,
    reader: ImageCalibrationReader,
    per_channel: bool,
) -> float:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    quantize_static(
        model_input=str(prep_path),
        model_output=str(output_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=CalibrationMethod.MinMax,
    )
    return time.perf_counter() - start


def collect_torch_and_ort_outputs(
    model: torch.nn.Module,
    session: ort.InferenceSession,
    dataset: IntelImageDataset,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    torch_chunks: list[np.ndarray] = []
    ort_chunks: list[np.ndarray] = []
    labels_chunks: list[np.ndarray] = []
    max_abs_diff = 0.0

    for images, labels in loader:
        with torch.inference_mode():
            torch_logits = model(images).cpu().numpy()
        ort_logits = session.run(["logits"], {"input": images.cpu().numpy()})[0]
        diff = np.max(np.abs(ort_logits - torch_logits))
        max_abs_diff = max(max_abs_diff, float(diff))
        torch_chunks.append(torch_logits)
        ort_chunks.append(ort_logits)
        labels_chunks.append(labels.numpy())

    return (
        np.concatenate(torch_chunks, axis=0),
        np.concatenate(ort_chunks, axis=0),
        np.concatenate(labels_chunks, axis=0),
        np.asarray([max_abs_diff], dtype=np.float64),
    )


def collect_ort_outputs(
    session: ort.InferenceSession,
    dataset: IntelImageDataset,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    logits_chunks: list[np.ndarray] = []
    labels_chunks: list[np.ndarray] = []
    for images, labels in loader:
        logits = session.run(["logits"], {"input": images.cpu().numpy()})[0]
        logits_chunks.append(logits)
        labels_chunks.append(labels.numpy())
    return np.concatenate(logits_chunks, axis=0), np.concatenate(labels_chunks, axis=0)
