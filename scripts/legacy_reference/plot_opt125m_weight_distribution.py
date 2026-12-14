"""Plot inter-block weight-range distributions for the local OPT-125M model.

Each observation is one output-channel x 32-element weight block.  Within one
controller group (up to 32 input blocks), block maxima are normalized so the
largest block is 127.  This exposes inter-block range concentration while
leaving the already-full-scale MXINT8 mantissas out of the statistic.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt

# Mandatory publication/export settings: editable SVG text and stable sans-serif.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from absmx_simulator.config import load_config


BLOCK_SIZE = 32
GROUP_SIZE_BLOCKS = 32
NORMALIZED_FULL_SCALE = 127.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot normalized inter-block weight maxima for OPT-125M FFN layers."
    )
    parser.add_argument(
        "--config",
        default="absmx_simulator/configs/opt125m_dynamic_e2e.yaml",
        help="Simulator YAML containing the local OPT-125M model directory.",
    )
    parser.add_argument(
        "--output-dir",
        default="absmx_simulator/results/opt125m_weight_distribution",
        help="Directory for figure, summary, and source-data exports.",
    )
    return parser.parse_args()


def load_ffn_weights(config_path: str) -> Dict[str, torch.Tensor]:
    config = load_config(config_path)
    checkpoint = Path(config["accuracy"]["model_dir"]) / "pytorch_model.bin"
    if not checkpoint.exists():
        raise FileNotFoundError(f"OPT-125M checkpoint not found: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    selected = {
        name: tensor.float()
        for name, tensor in state.items()
        if name.endswith(".fc1.weight") or name.endswith(".fc2.weight")
    }
    if len(selected) != 24:
        raise RuntimeError(f"Expected 24 OPT FFN matrices, found {len(selected)}")
    return selected


def normalized_block_maxima(weight: torch.Tensor) -> np.ndarray:
    if weight.ndim != 2 or weight.shape[1] % BLOCK_SIZE:
        raise ValueError(f"Unexpected FFN weight shape: {tuple(weight.shape)}")
    output_channels, input_features = weight.shape
    blocks = input_features // BLOCK_SIZE
    block_max = (
        weight.abs()
        .reshape(output_channels, blocks, BLOCK_SIZE)
        .amax(dim=-1)
    )
    normalized_groups = []
    for start in range(0, blocks, GROUP_SIZE_BLOCKS):
        group = block_max[:, start : start + GROUP_SIZE_BLOCKS]
        group_max = group.amax(dim=-1, keepdim=True).clamp_min(1e-30)
        normalized_groups.append(group / group_max * NORMALIZED_FULL_SCALE)
    return torch.cat(normalized_groups, dim=-1).reshape(-1).numpy()


def summarize(values: np.ndarray) -> Dict[str, float | int]:
    quantile_levels = {
        "p01": 0.01,
        "p05": 0.05,
        "p10": 0.10,
        "p25": 0.25,
        "p50": 0.50,
        "p80": 0.80,
        "p90": 0.90,
        "p95": 0.95,
        "p99": 0.99,
    }
    result: Dict[str, float | int] = {
        "blocks": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
        "fraction_le_1": float(np.mean(values <= 1.0)),
        "fraction_le_16": float(np.mean(values <= 16.0)),
        "fraction_le_32": float(np.mean(values <= 32.0)),
        "fraction_le_64": float(np.mean(values <= 64.0)),
        "fraction_le_96": float(np.mean(values <= 96.0)),
        "fraction_ge_120": float(np.mean(values >= 120.0)),
        "fraction_equal_127": float(np.mean(np.isclose(values, 127.0))),
    }
    result.update(
        {
            name: float(np.quantile(values, level))
            for name, level in quantile_levels.items()
        }
    )
    return result


def density_curve(values: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    counts, _ = np.histogram(values, bins=edges)
    width = float(edges[1] - edges[0])
    density = counts.astype(np.float64) / (values.size * width)
    density = gaussian_filter1d(density, sigma=1.4, mode="nearest")
    centers = (edges[:-1] + edges[1:]) / 2.0
    # Re-normalize after smoothing so shaded areas remain probability masses.
    density /= np.trapezoid(density, centers)
    return centers, density


def write_source_data(
    path: Path,
    centers: np.ndarray,
    curves: Dict[str, np.ndarray],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        headers = ["normalized_block_max"]
        for key in ("overall", "fc1", "fc2"):
            headers.extend([f"{key}_density", f"{key}_cumulative_probability"])
        writer.writerow(headers)
        cumulative = {
            key: np.cumsum(curve) * float(centers[1] - centers[0])
            for key, curve in curves.items()
        }
        for index, center in enumerate(centers):
            row = [f"{center:.6f}"]
            for key in ("overall", "fc1", "fc2"):
                row.extend(
                    [
                        f"{curves[key][index]:.12g}",
                        f"{min(cumulative[key][index], 1.0):.12g}",
                    ]
                )
            writer.writerow(row)


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.size": 7.2,
            "axes.labelsize": 7.5,
            "axes.titlesize": 8.0,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def plot_distribution(
    output_base: Path,
    values: Dict[str, np.ndarray],
    summaries: Dict[str, Dict[str, float | int]],
    centers: np.ndarray,
    curves: Dict[str, np.ndarray],
) -> None:
    configure_style()
    line_color = "#F06F00"
    fill_color = "#F8D79C"
    accent_color = "#A32D1F"
    grid_color = "#C8C8C8"

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(3.50, 4.65),
        sharex=True,
        gridspec_kw={"height_ratios": [1.12, 1.0, 1.0], "hspace": 0.14},
    )
    panels = (("overall", "Overall FFN weights"), ("fc1", "FC1 weights"), ("fc2", "FC2 weights"))
    ymax = max(float(curves[key].max()) for key, _ in panels) * 1.18

    for panel_index, (ax, (key, title)) in enumerate(zip(axes, panels)):
        curve = curves[key]
        p80 = float(summaries[key]["p80"])
        mask = centers <= p80
        ax.fill_between(
            centers[mask],
            0,
            curve[mask],
            color=fill_color,
            alpha=0.78,
            linewidth=0,
            zorder=1,
        )
        ax.plot(centers, curve, color=line_color, linewidth=1.65, zorder=3)
        ax.axvline(p80, color=accent_color, linewidth=0.85, linestyle="--", alpha=0.9)
        ax.grid(True, which="major", axis="both", linestyle="--", linewidth=0.45, color=grid_color, alpha=0.72)
        ax.set_axisbelow(True)
        ax.set_xlim(0, 127)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("Frequency\ndensity")
        ax.text(
            0.50,
            0.88,
            title,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.4,
            color="#292929",
        )
        ax.text(
            0.50,
            0.68,
            f"n = {int(summaries[key]['blocks']):,} blocks",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=6.3,
            color="#686868",
        )
        annotation_y = ymax * (0.33 if panel_index == 0 else 0.29)
        ax.text(
            max(3.0, p80 * 0.52),
            annotation_y,
            f"80% area  (P80 = {p80:.1f})",
            ha="center",
            va="center",
            fontsize=6.5,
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

    axes[-1].set_xlabel("Normalized block maximal absolute value")
    axes[-1].set_xticks([0, 20, 40, 60, 80, 100, 120])
    fig.suptitle(
        "OPT-125M inter-block weight-range distribution",
        x=0.54,
        y=0.995,
        fontsize=8.3,
        fontweight="semibold",
    )
    fig.text(
        0.54,
        0.012,
        "Each 32-block controller group is normalized to its largest block = 127.",
        ha="center",
        va="bottom",
        fontsize=6.1,
        color="#666666",
    )
    fig.subplots_adjust(left=0.19, right=0.98, top=0.955, bottom=0.105, hspace=0.14)

    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    weights = load_ffn_weights(args.config)

    fc1_parts = []
    fc2_parts = []
    layer_summary = {}
    for name, weight in sorted(weights.items()):
        normalized = normalized_block_maxima(weight)
        kind = "fc1" if name.endswith(".fc1.weight") else "fc2"
        (fc1_parts if kind == "fc1" else fc2_parts).append(normalized)
        layer_summary[name] = {"kind": kind, **summarize(normalized)}

    fc1 = np.concatenate(fc1_parts)
    fc2 = np.concatenate(fc2_parts)
    values = {"fc1": fc1, "fc2": fc2, "overall": np.concatenate((fc1, fc2))}
    summaries = {key: summarize(array) for key, array in values.items()}

    edges = np.linspace(0.0, 127.0, 256)
    curves = {}
    centers = None
    for key, array in values.items():
        curve_centers, curve = density_curve(array, edges)
        centers = curve_centers if centers is None else centers
        curves[key] = curve
    assert centers is not None

    source_path = output_dir / "opt125m_weight_distribution_source_data.csv"
    write_source_data(source_path, centers, curves)
    summary_path = output_dir / "opt125m_weight_distribution_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "definition": {
                    "model": "OPT-125M",
                    "scope": "12 FC1 and 12 FC2 FFN matrices",
                    "observation": "one output-channel x 32-element weight block",
                    "controller_group_size_blocks": GROUP_SIZE_BLOCKS,
                    "normalization": "127 * block_max_abs / controller_group_max_block_abs",
                    "interpretation": "inter-block relative range, not MXINT8 within-block mantissa utilization",
                },
                "summary": summaries,
                "layers": layer_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    figure_base = output_dir / "opt125m_weight_distribution"
    plot_distribution(figure_base, values, summaries, centers, curves)
    print(json.dumps({"figure_base": str(figure_base), "summary": summaries}, indent=2))


if __name__ == "__main__":
    main()
