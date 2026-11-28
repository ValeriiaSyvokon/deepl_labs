"""Per-output-channel weight range analysis for Conv nodes in ONNX."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper


def analyze_conv_weight_ranges(model_path: Path) -> dict[str, Any]:
    model = onnx.load(str(model_path))
    initializers = {initializer.name: initializer for initializer in model.graph.initializer}
    rows: list[dict[str, Any]] = []

    for node in model.graph.node:
        if node.op_type != "Conv" or len(node.input) < 2:
            continue
        weight_name = node.input[1]
        initializer = initializers.get(weight_name)
        if initializer is None:
            continue
        weights = numpy_helper.to_array(initializer)
        if weights.ndim != 4:
            continue
        out_channels = int(weights.shape[0])
        flattened = np.abs(weights).reshape(out_channels, -1)
        alpha = np.max(flattened, axis=1)
        median_alpha = float(np.median(alpha))
        max_alpha = float(np.max(alpha))
        ratio = float(max_alpha / median_alpha) if median_alpha > 0 else float("inf")
        rows.append(
            {
                "node_name": node.name or weight_name,
                "weight_initializer": weight_name,
                "out_channels": out_channels,
                "max_channel_alpha": max_alpha,
                "median_channel_alpha": median_alpha,
                "r_max_over_median": ratio,
                "median_channel_bit_cost_log2_r": float(np.log2(ratio)) if ratio > 0 else None,
            }
        )

    if not rows:
        raise RuntimeError("У графі ONNX не знайдено Conv-вузлів з доступними вагами.")

    ratios = np.asarray([row["r_max_over_median"] for row in rows], dtype=np.float64)
    median_r = float(np.median(ratios))
    return {
        "conv_count": len(rows),
        "top3_largest_r": sorted(rows, key=lambda item: item["r_max_over_median"], reverse=True)[:3],
        "median_r_all_convs": median_r,
        "median_channel_bit_cost_log2_median_r": float(np.log2(median_r)) if median_r > 0 else None,
        "all_convolutions": rows,
    }
