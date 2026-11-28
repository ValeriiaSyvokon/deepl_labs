"""The exact three-round, B=1 latency protocol from the assignment."""
from __future__ import annotations

import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import PIL
import sklearn
import torch
import torchvision


def _measure_one_round(session: ort.InferenceSession, sample: np.ndarray) -> list[float]:
    for _ in range(20):
        session.run(["logits"], {"input": sample})

    measurements: list[float] = []
    for _ in range(100):
        start = time.perf_counter()
        session.run(["logits"], {"input": sample})
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        measurements.append(float(elapsed_ms))
    return measurements


def _summarise_measurements(rounds: list[list[float]]) -> dict[str, Any]:
    all_measurements = [value for one_round in rounds for value in one_round]
    round_p50 = [float(np.percentile(one_round, 50)) for one_round in rounds]
    return {
        "measurements_ms": all_measurements,
        "round_p50_ms": round_p50,
        "p50_ms": float(np.percentile(all_measurements, 50)),
        "p95_ms": float(np.percentile(all_measurements, 95)),
        "round_p50_min_ms": float(min(round_p50)),
        "round_p50_max_ms": float(max(round_p50)),
    }


def file_size_info(path: Path) -> dict[str, Any]:
    size_bytes = int(path.stat().st_size)
    return {
        "file_size_bytes": size_bytes,
        "file_size_mb_decimal": float(size_bytes / 1_000_000),
    }


def cpu_name() -> str:
    candidates = [platform.processor()]
    import os

    candidates.extend([os.environ.get("PROCESSOR_IDENTIFIER", "")])
    if Path("/proc/cpuinfo").is_file():
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith(("model name", "hardware")):
                    candidates.append(line.split(":", 1)[-1].strip())
                    break
        except OSError:
            pass
    return next((value.strip() for value in candidates if value and value.strip()), "unknown")


def environment_info() -> dict[str, Any]:
    return {
        "cpu": cpu_name(),
        "architecture": platform.machine(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "pillow": PIL.__version__,
        "onnxruntime_provider": "CPUExecutionProvider",
        "onnxruntime_intra_op_num_threads": 1,
        "onnxruntime_inter_op_num_threads": 1,
        "batch_size": 1,
        "latency_rounds": 3,
        "warmup_calls_per_round": 20,
        "measurements_per_round": 100,
        "total_measurements_per_variant": 300,
    }


def benchmark_both(
    fp32_session: ort.InferenceSession,
    int8_session: ort.InferenceSession,
    first_test_image: np.ndarray,
    fp32_path: Path,
    int8_path: Path,
) -> dict[str, Any]:
    # Both sessions are created before timing. Within each round, FP32 is
    # measured first, immediately followed by INT8, as prescribed in the PDF.
    fp32_rounds: list[list[float]] = []
    int8_rounds: list[list[float]] = []
    for _round_index in range(3):
        fp32_rounds.append(_measure_one_round(fp32_session, first_test_image))
        int8_rounds.append(_measure_one_round(int8_session, first_test_image))

    fp32 = _summarise_measurements(fp32_rounds)
    int8 = _summarise_measurements(int8_rounds)
    fp32.update(file_size_info(fp32_path))
    int8.update(file_size_info(int8_path))

    fp32_min, fp32_max = fp32["round_p50_min_ms"], fp32["round_p50_max_ms"]
    int8_min, int8_max = int8["round_p50_min_ms"], int8["round_p50_max_ms"]
    if fp32_max < int8_min:
        measured = True
        verdict = "FP32 стабільно швидша за INT8 за інтервалами p50 раундів"
    elif int8_max < fp32_min:
        measured = True
        verdict = "INT8 стабільно швидша за FP32 за інтервалами p50 раундів"
    else:
        measured = False
        verdict = "інтервали p50 раундів перетинаються; зміну затримки не визнано виміряною"

    return {
        "fp32": fp32,
        "int8_per_channel": int8,
        "speedup_fp32_p50_div_int8_p50": float(fp32["p50_ms"] / int8["p50_ms"]),
        "latency_change_measured": measured,
        "latency_verdict": verdict,
        "round_p50_intervals_overlap": not measured,
        "measurement_protocol": {
            "input_shape": list(first_test_image.shape),
            "sample": "first image in test split.csv order",
            "round_order": "FP32 first, then INT8 in each round",
            "timer": "time.perf_counter immediately around one sess.run call",
            "file_size_unit": "decimal MB (bytes / 1,000,000)",
        },
    }
