"""Compare Cambricon-style and absMX-controller weight-range metrics.

The Cambricon-style proxy first performs symmetric INT8 quantization and then
records the maximal absolute INT8 code in every 64-element dot-product vector.
Two scale granularities are reported because Fig. 5 of Cambricon-CIM states
that INT8 operands and 64-row arrays are used, but its caption does not state
the weight-quantization scale granularity.

The absMX-controller metric instead records each 32-element block maximum
relative to the largest block in the same up-to-32-block controller group.
It is the relevant statistic for block-exponent-gap scheduling, but it is not
directly comparable to a globally scaled INT8-vector maximum.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from absmx_simulator.config import load_config


VECTOR_LENGTH = 64
BLOCK_SIZE = 32
GROUP_SIZE_BLOCKS = 32
FULL_SCALE = 127.0
METRIC_KEYS = ("per_matrix_int8", "per_channel_int8", "controller_relative")
SCOPE_KEYS = ("overall", "fc1", "fc2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Cambricon-style INT8-vector and absMX-controller metrics."
    )
    parser.add_argument(
        "--config",
        default="absmx_simulator/configs/opt125m_dynamic_e2e.yaml",
        help="Simulator YAML containing the local OPT-125M model directory.",
    )
    parser.add_argument(
        "--output-dir",
        default="absmx_simulator/results/opt125m_cambricon_metric_comparison",
        help="Directory for figures, statistics, and source data.",
    )
    return parser.parse_args()


def load_ffn_weights(config_path: str) -> Dict[str, torch.Tensor]:
    config = load_config(config_path)
    checkpoint = Path(config["accuracy"]["model_dir"]) / "pytorch_model.bin"
    if not checkpoint.exists():
        raise FileNotFoundError(f"OPT-125M checkpoint not found: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = {
        name: tensor.float()
        for name, tensor in state.items()
        if name.endswith(".fc1.weight") or name.endswith(".fc2.weight")
    }
    if len(weights) != 24:
        raise RuntimeError(f"Expected 24 FFN matrices, found {len(weights)}")
    return weights


def int8_vector_maxima(weight: torch.Tensor, scale_granularity: str) -> np.ndarray:
    """Return max |INT8 code| in each contiguous 64-element row vector."""
    if weight.ndim != 2 or weight.shape[1] % VECTOR_LENGTH:
        raise ValueError(f"Unexpected FFN weight shape: {tuple(weight.shape)}")
    if scale_granularity == "per_matrix":
        denominator = weight.abs().amax().clamp_min(1e-30)
    elif scale_granularity == "per_output_channel":
        denominator = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
    else:
        raise ValueError(f"Unsupported scale granularity: {scale_granularity}")
    q = torch.round(weight / denominator * FULL_SCALE).clamp(-127, 127)
    maxima = q.abs().reshape(weight.shape[0], -1, VECTOR_LENGTH).amax(dim=-1)
    return maxima.reshape(-1).cpu().numpy().astype(np.float32, copy=False)


def controller_relative_maxima(weight: torch.Tensor) -> np.ndarray:
    """Return 32-element block maxima normalized within controller groups."""
    if weight.ndim != 2 or weight.shape[1] % BLOCK_SIZE:
        raise ValueError(f"Unexpected FFN weight shape: {tuple(weight.shape)}")
    blocks = weight.shape[1] // BLOCK_SIZE
    block_max = weight.abs().reshape(weight.shape[0], blocks, BLOCK_SIZE).amax(dim=-1)
    normalized_groups = []
    for start in range(0, blocks, GROUP_SIZE_BLOCKS):
        group = block_max[:, start : start + GROUP_SIZE_BLOCKS]
        group_max = group.amax(dim=-1, keepdim=True).clamp_min(1e-30)
        normalized_groups.append(group / group_max * FULL_SCALE)
    return (
        torch.cat(normalized_groups, dim=-1)
        .reshape(-1)
        .cpu()
        .numpy()
        .astype(np.float32, copy=False)
    )


def summarize(values: np.ndarray) -> Dict[str, float | int]:
    result: Dict[str, float | int] = {
        "samples": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
        "fraction_equal_0": float(np.mean(np.isclose(values, 0.0))),
        "fraction_le_1": float(np.mean(values <= 1.0)),
        "fraction_le_16": float(np.mean(values <= 16.0)),
        "fraction_le_32": float(np.mean(values <= 32.0)),
        "fraction_le_64": float(np.mean(values <= 64.0)),
        "fraction_le_96": float(np.mean(values <= 96.0)),
        "fraction_equal_127": float(np.mean(np.isclose(values, 127.0))),
    }
    for label, quantile in (
        ("p01", 0.01),
        ("p05", 0.05),
        ("p10", 0.10),
        ("p25", 0.25),
        ("p50", 0.50),
        ("p80", 0.80),
        ("p90", 0.90),
        ("p95", 0.95),
        ("p99", 0.99),
    ):
        result[label] = float(np.quantile(values, quantile))
    return result


def probability_curve(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    edges = np.arange(-0.5, 128.5, 1.0)
    counts, _ = np.histogram(values, bins=edges)
    probability = counts.astype(np.float64) / values.size
    probability = gaussian_filter1d(probability, sigma=1.15, mode="nearest")
    probability /= probability.sum()
    return np.arange(128, dtype=np.float64), probability


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.2,
            "axes.labelsize": 7.5,
            "axes.titlesize": 7.8,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def draw_distribution_panels(
    output_base: Path,
    panel_specs: list[tuple[str, str, str]],
    values: Dict[str, Dict[str, np.ndarray]],
    summaries: Dict[str, Dict[str, Dict[str, float | int]]],
    title: str,
    footer: str,
) -> None:
    configure_style()
    line_color = "#EE6A00"
    fill_color = "#F7D89C"
    accent_color = "#A62F21"
    grid_color = "#CACACA"
    curves = {}
    centers = np.arange(128, dtype=np.float64)
    for metric, scope, _ in panel_specs:
        _, curves[(metric, scope)] = probability_curve(values[metric][scope])
    ymax = max(float(curve.max()) for curve in curves.values()) * 1.18

    fig, axes = plt.subplots(
        len(panel_specs),
        1,
        figsize=(3.50, 4.62),
        sharex=True,
        sharey=True,
        gridspec_kw={"hspace": 0.14},
    )
    axes = np.atleast_1d(axes)
    for panel_index, (ax, (metric, scope, panel_title)) in enumerate(zip(axes, panel_specs)):
        curve = curves[(metric, scope)]
        p80 = float(summaries[metric][scope]["p80"])
        mask = centers <= p80
        ax.fill_between(
            centers[mask], 0, curve[mask], color=fill_color, alpha=0.82, linewidth=0, zorder=1
        )
        ax.plot(centers, curve, color=line_color, linewidth=1.65, zorder=3)
        ax.axvline(p80, color=accent_color, linewidth=0.85, linestyle="--", zorder=2)
        ax.grid(
            True,
            axis="both",
            linestyle="--",
            linewidth=0.45,
            color=grid_color,
            alpha=0.72,
        )
        ax.set_axisbelow(True)
        ax.set_xlim(0, 127)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("Frequency")
        ax.text(
            0.50,
            0.88,
            panel_title,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.3,
            color="#292929",
        )
        ax.text(
            0.50,
            0.69,
            f"n = {int(summaries[metric][scope]['samples']):,}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=6.2,
            color="#666666",
        )
        # Keep the wide P80 label fully inside the axes when P80 is near zero.
        annotation_x = max(24.0, p80 * 0.54)
        ax.text(
            annotation_x,
            ymax * 0.30,
            f"80% area  (P80 = {p80:.1f})",
            ha="center",
            va="center",
            fontsize=6.4,
            color=accent_color,
            bbox={
                "boxstyle": "square,pad=0.20",
                "facecolor": "white",
                "edgecolor": accent_color,
                "linewidth": 0.65,
                "alpha": 0.96,
            },
            zorder=5,
        )
        ax.text(
            -0.16,
            1.00,
            chr(ord("a") + panel_index),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.2,
            fontweight="bold",
        )

    axes[-1].set_xlabel("Maximal absolute value (INT8-equivalent code)")
    axes[-1].set_xticks([0, 20, 40, 60, 80, 100, 120])
    fig.suptitle(title, x=0.54, y=0.995, fontsize=8.3, fontweight="semibold")
    fig.text(0.54, 0.012, footer, ha="center", va="bottom", fontsize=5.8, color="#666666")
    fig.subplots_adjust(left=0.19, right=0.98, top=0.955, bottom=0.115, hspace=0.14)

    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def write_source_data(
    path: Path,
    values: Dict[str, Dict[str, np.ndarray]],
) -> None:
    centers = np.arange(128, dtype=np.float64)
    curves = {
        (metric, scope): probability_curve(values[metric][scope])[1]
        for metric in METRIC_KEYS
        for scope in SCOPE_KEYS
    }
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        header = ["int8_equivalent_code"]
        for metric in METRIC_KEYS:
            for scope in SCOPE_KEYS:
                header.extend(
                    [
                        f"{metric}_{scope}_smoothed_probability",
                        f"{metric}_{scope}_cumulative_probability",
                    ]
                )
        writer.writerow(header)
        cumulative = {key: np.cumsum(curve) for key, curve in curves.items()}
        for index, center in enumerate(centers):
            row: list[str | int] = [int(center)]
            for metric in METRIC_KEYS:
                for scope in SCOPE_KEYS:
                    key = (metric, scope)
                    row.extend(
                        [
                            f"{curves[key][index]:.12g}",
                            f"{min(cumulative[key][index], 1.0):.12g}",
                        ]
                    )
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    weights = load_ffn_weights(args.config)

    parts: Dict[str, Dict[str, list[np.ndarray]]] = {
        metric: {"fc1": [], "fc2": []} for metric in METRIC_KEYS
    }
    layer_summaries: Dict[str, Dict[str, Dict[str, float | int]]] = {}
    for name, weight in sorted(weights.items()):
        kind = "fc1" if name.endswith(".fc1.weight") else "fc2"
        layer_values = {
            "per_matrix_int8": int8_vector_maxima(weight, "per_matrix"),
            "per_channel_int8": int8_vector_maxima(weight, "per_output_channel"),
            "controller_relative": controller_relative_maxima(weight),
        }
        layer_summaries[name] = {}
        for metric, array in layer_values.items():
            parts[metric][kind].append(array)
            layer_summaries[name][metric] = summarize(array)

    values: Dict[str, Dict[str, np.ndarray]] = {}
    summaries: Dict[str, Dict[str, Dict[str, float | int]]] = {}
    for metric in METRIC_KEYS:
        fc1 = np.concatenate(parts[metric]["fc1"])
        fc2 = np.concatenate(parts[metric]["fc2"])
        values[metric] = {"fc1": fc1, "fc2": fc2, "overall": np.concatenate((fc1, fc2))}
        summaries[metric] = {scope: summarize(values[metric][scope]) for scope in SCOPE_KEYS}

    write_source_data(output_dir / "opt125m_metric_comparison_source_data.csv", values)
    summary_document = {
        "model": "OPT-125M local checkpoint",
        "scope": "all 12 FC1 and 12 FC2 FFN matrices",
        "definitions": {
            "per_matrix_int8": {
                "observation": "maximum absolute INT8 code in one contiguous 64-element weight vector",
                "quantization": "symmetric INT8, one max-abs scale per FFN weight matrix",
                "status": "Cambricon-style proxy; the paper caption does not disclose scale granularity",
            },
            "per_channel_int8": {
                "observation": "maximum absolute INT8 code in one contiguous 64-element weight vector",
                "quantization": "symmetric INT8, one max-abs scale per output channel",
                "status": "scale-granularity sensitivity analysis",
            },
            "controller_relative": {
                "observation": "one output-channel x 32-element block",
                "normalization": "127 * block max / max block in the same up-to-32-block controller group",
                "status": "absMX inter-block exponent-gap scheduling metric",
            },
        },
        "summary": summaries,
        "layers": layer_summaries,
    }
    (output_dir / "opt125m_metric_comparison_summary.json").write_text(
        json.dumps(summary_document, indent=2), encoding="utf-8"
    )

    draw_distribution_panels(
        output_dir / "opt125m_cambricon_style_per_matrix",
        [
            ("per_matrix_int8", "overall", "Overall FFN weights"),
            ("per_matrix_int8", "fc1", "FC1 weights"),
            ("per_matrix_int8", "fc2", "FC2 weights"),
        ],
        values,
        summaries,
        "OPT-125M under a Cambricon-style metric",
        "Per-matrix symmetric INT8; maximal code in each 64-element vector.",
    )
    draw_distribution_panels(
        output_dir / "opt125m_metric_definition_comparison",
        [
            ("per_matrix_int8", "overall", "Global scale: per-matrix INT8"),
            ("per_channel_int8", "overall", "Local scale: per-output-channel INT8"),
            ("controller_relative", "overall", "absMX: controller-group relative"),
        ],
        values,
        summaries,
        "The metric changes the apparent weight concentration",
        "Panels a-b use 64-element vectors; panel c uses 32-element blocks in 32-block groups.",
    )
    print(json.dumps({"output_dir": str(output_dir), "summary": summaries}, indent=2))


if __name__ == "__main__":
    main()
