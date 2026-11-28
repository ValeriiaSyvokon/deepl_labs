"""Run all computational parts (1–5) of Lab 4: FP32 vs INT8."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx

from benchmark import benchmark_both, environment_info
from data import (
    IntelImageDataset,
    read_split,
    resolve_dataset_dirs,
    select_calibration_records,
    validate_split,
)
from metrics import classification_metrics, paired_accuracy_comparison
from model import load_lab3_checkpoint
from onnx_tools import (
    ImageCalibrationReader,
    collect_ort_outputs,
    collect_torch_and_ort_outputs,
    create_ort_session,
    export_fp32,
    preprocess_for_quantization,
    quantize_int8,
)
from weight_analysis import analyze_conv_weight_ranges


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ЛР4: експорт ResNet-18 у ONNX, PTQ INT8, якість, ваги та latency."
    )
    parser.add_argument("--model", required=True, type=Path, help="Шлях до lab3_model.pt")
    parser.add_argument("--split", required=True, type=Path, help="Шлях до split.csv з ЛР3")
    parser.add_argument(
        "--data-root",
        required=True,
        type=Path,
        help="Корінь Intel Image Classification, що містить seg_train/ і seg_test/",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Тека для ONNX-файлів та lab4_results.json (типово: тека lab4/)",
    )
    return parser.parse_args()


def _metrics_without_predictions(metrics: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metrics.items() if key != "predictions"}


def _json_dump(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    temp_path.replace(path)


def main() -> int:
    args = parse_args()
    model_path = args.model.expanduser().resolve()
    split_path = args.split.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    fp32_path = output_dir / "lab4_fp32.onnx"
    prep_path = output_dir / "lab4_prep.onnx"
    int8_path = output_dir / "lab4_int8.onnx"
    int8_per_tensor_path = output_dir / "lab4_int8_per_tensor.onnx"
    results_path = output_dir / "lab4_results.json"

    print("[1/7] Завантаження моделі та перевірка split.csv", flush=True)
    model, checkpoint, image_size = load_lab3_checkpoint(model_path)
    classes = tuple(str(value).lower() for value in checkpoint["classes"])
    records = read_split(split_path, classes)
    split_check = validate_split(records)
    calibration_records, calibration_check = select_calibration_records(records)
    train_dir, test_dir = resolve_dataset_dirs(data_root)

    test_records = [record for record in records if record.part == "test"]
    if len(test_records) != 1502:
        raise RuntimeError(f"Очікується 1502 test-зображення, отримано {len(test_records)}.")
    test_dataset = IntelImageDataset(
        test_records,
        data_root,
        train_dir,
        test_dir,
        classes,
        image_size,
    )

    print(
        f"  split: train={split_check['train']['count']}, test={split_check['test']['count']}; "
        f"calibration={calibration_check['count']}, сума ID={calibration_check['filename_sum']}",
        flush=True,
    )
    print(f"  модель: regime={checkpoint['regime']}, seed={checkpoint['seed']}, img_size={image_size}", flush=True)

    print("[2/7] Експорт FP32 ONNX", flush=True)
    export_seconds = export_fp32(model, image_size, fp32_path)
    fp32_onnx = onnx.load(str(fp32_path))
    node_counts: dict[str, int] = {}
    for node in fp32_onnx.graph.node:
        node_counts[node.op_type] = node_counts.get(node.op_type, 0) + 1
    conv_count = int(node_counts.get("Conv", 0))
    bn_count = int(node_counts.get("BatchNormalization", 0))

    print("[3/7] Перевірка PyTorch проти ONNX FP32", flush=True)
    fp32_session = create_ort_session(fp32_path)
    torch_logits, fp32_logits, y_true, max_abs_array = collect_torch_and_ort_outputs(
        model,
        fp32_session,
        test_dataset,
        batch_size=64,
    )
    max_abs_diff = float(max_abs_array[0])
    torch_predictions = np.argmax(torch_logits, axis=1)
    fp32_predictions = np.argmax(fp32_logits, axis=1)
    export_prediction_agreement = float(np.mean(torch_predictions == fp32_predictions))
    torch_metrics = classification_metrics(y_true, torch_logits, len(classes))
    fp32_metrics = classification_metrics(y_true, fp32_logits, len(classes))

    print("[4/7] Підготовка графа та побудова двох INT8-моделей", flush=True)
    preprocess_seconds = preprocess_for_quantization(fp32_path, prep_path)
    calibration_reader_channel = ImageCalibrationReader(
        calibration_records, data_root, train_dir, test_dir, image_size
    )
    quant_channel_seconds = quantize_int8(
        prep_path, int8_path, calibration_reader_channel, per_channel=True
    )
    calibration_reader_tensor = ImageCalibrationReader(
        calibration_records, data_root, train_dir, test_dir, image_size
    )
    quant_tensor_seconds = quantize_int8(
        prep_path, int8_per_tensor_path, calibration_reader_tensor, per_channel=False
    )

    print("[5/7] Оцінювання FP32, INT8 per-channel та INT8 per-tensor", flush=True)
    int8_session = create_ort_session(int8_path)
    int8_per_tensor_session = create_ort_session(int8_per_tensor_path)

    int8_logits, int8_labels = collect_ort_outputs(int8_session, test_dataset, batch_size=64)
    tensor_logits, tensor_labels = collect_ort_outputs(
        int8_per_tensor_session, test_dataset, batch_size=64
    )
    if not np.array_equal(y_true, int8_labels) or not np.array_equal(y_true, tensor_labels):
        raise RuntimeError("Порядок/мітки test-вибірки відрізняються між варіантами інференсу.")

    fp32_quality = _metrics_without_predictions(fp32_metrics)
    fp32_quality["prediction_agreement_with_fp32"] = 1.0
    int8_metrics = classification_metrics(
        y_true, int8_logits, len(classes), reference_predictions=fp32_predictions
    )
    tensor_metrics = classification_metrics(
        y_true, tensor_logits, len(classes), reference_predictions=fp32_predictions
    )
    int8_predictions = int8_metrics["predictions"]
    tensor_predictions = tensor_metrics["predictions"]

    paired_channel = paired_accuracy_comparison(y_true, fp32_predictions, int8_predictions)
    paired_tensor = paired_accuracy_comparison(y_true, fp32_predictions, tensor_predictions)

    print("[6/7] Аналіз діапазонів ваг Conv", flush=True)
    weight_ranges = analyze_conv_weight_ranges(fp32_path)

    print("[7/7] Вимірювання затримки за протоколом (3 × (20 прогрівів + 100 вимірів))", flush=True)
    first_image = test_dataset.image_tensor(0).unsqueeze(0).cpu().numpy().astype(np.float32, copy=False)
    latency = benchmark_both(
        fp32_session,
        int8_session,
        first_image,
        fp32_path,
        int8_path,
    )

    warnings: list[str] = []
    if max_abs_diff >= 1e-3:
        warnings.append(
            f"max |z_ONNX-z_PyTorch| = {max_abs_diff:.6g}, очікується менше 1e-3."
        )
    if export_prediction_agreement != 1.0:
        warnings.append("Передбачення PyTorch та ONNX FP32 не збігаються на всіх test-зображеннях.")
    if not np.isclose(torch_metrics["macro_f1"], fp32_metrics["macro_f1"], atol=1e-12):
        warnings.append("Macro-F1 PyTorch та ONNX FP32 відрізняються.")
    if conv_count != 20 or bn_count != 0:
        warnings.append(
            f"У графі очікується Conv=20 і BatchNormalization=0; отримано Conv={conv_count}, BN={bn_count}."
        )

    results: dict[str, Any] = {
        "lab": "ЛР4. FP32 проти INT8",
        "inputs": {
            "model": str(model_path),
            "split_csv": str(split_path),
            "data_root": str(data_root),
            "output_dir": str(output_dir),
        },
        "model": {
            "regime": str(checkpoint["regime"]),
            "seed": int(checkpoint["seed"]),
            "classes": list(classes),
            "image_size": int(image_size),
            "architecture": "torchvision.models.resnet18(weights=None), fc=Linear(512, 6)",
        },
        "data_checks": {
            "split": split_check,
            "calibration": calibration_check,
            "test_order": "same order as rows with part == 'test' in split.csv",
            "transform": [
                f"Resize(({image_size}, {image_size}))",
                "ToTensor()",
                "Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))",
                "Pillow Image.convert('RGB')",
            ],
        },
        "export": {
            "file": str(fp32_path),
            "seconds": float(export_seconds),
            "max_abs_logit_difference": max_abs_diff,
            "prediction_agreement_torch_vs_onnx": export_prediction_agreement,
            "macro_f1_pytorch": float(torch_metrics["macro_f1"]),
            "macro_f1_onnx_fp32": float(fp32_metrics["macro_f1"]),
            "node_counts": node_counts,
            "conv_nodes": conv_count,
            "batch_normalization_nodes": bn_count,
        },
        "quantization": {
            "preprocessed_graph": str(prep_path),
            "preprocess_seconds": float(preprocess_seconds),
            "int8_per_channel_file": str(int8_path),
            "int8_per_channel_quantize_seconds": float(quant_channel_seconds),
            "int8_per_tensor_file": str(int8_per_tensor_path),
            "int8_per_tensor_quantize_seconds": float(quant_tensor_seconds),
            "parameters": {
                "quant_format": "QDQ",
                "activation_type": "QUInt8",
                "weight_type": "QInt8",
                "per_channel_main_model": True,
                "calibrate_method": "MinMax",
                "calibration_samples": 200,
                "calibration_batch_shape": [1, 3, image_size, image_size],
                "other_quantize_static_arguments": "library defaults",
            },
        },
        "quality": {
            "fp32": fp32_quality,
            "int8_per_channel": _metrics_without_predictions(int8_metrics),
            "int8_per_tensor": _metrics_without_predictions(tensor_metrics),
            "paired_comparison_int8_per_channel_vs_fp32": paired_channel,
            "paired_comparison_int8_per_tensor_vs_fp32": paired_tensor,
        },
        "weight_ranges": weight_ranges,
        "latency": latency,
        "environment": environment_info(),
        "warnings": warnings,
    }

    _json_dump(results_path, results)
    print("\nГотово. Основні результати:")
    print(f"  max |logits ONNX - PyTorch|: {max_abs_diff:.8g}")
    print(f"  prediction agreement export: {export_prediction_agreement:.4f}")
    print(
        f"  macro-F1: FP32={fp32_quality['macro_f1']:.6f}; "
        f"INT8 per-channel={int8_metrics['macro_f1']:.6f}; "
        f"INT8 per-tensor={tensor_metrics['macro_f1']:.6f}"
    )
    print(
        f"  INT8 per-channel agreement={int8_metrics['prediction_agreement_with_fp32']:.4f}; "
        f"b={paired_channel['b_int8_correct_fp32_wrong']}, "
        f"c={paired_channel['c_int8_wrong_fp32_correct']}, "
        f"Δacc={paired_channel['delta_accuracy']:+.6f} ± {paired_channel['paired_se_delta_accuracy']:.6f}"
    )
    print(
        f"  latency p50: FP32={latency['fp32']['p50_ms']:.4f} ms; "
        f"INT8={latency['int8_per_channel']['p50_ms']:.4f} ms; "
        f"speedup={latency['speedup_fp32_p50_div_int8_p50']:.3f}x"
    )
    print(f"  JSON: {results_path}")
    if warnings:
        print("\nПопередження:")
        for warning in warnings:
            print(f"  - {warning}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ПОМИЛКА: {exc}", file=sys.stderr)
        raise
