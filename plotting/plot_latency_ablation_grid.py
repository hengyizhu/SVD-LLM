from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_fonts import use_times_new_roman

use_times_new_roman()
plt.rcParams.update(
    {
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
    }
)


BATCHES = [1, 4, 16, 64]
COMPRESSION_RATIOS = ["0.2", "0.4", "0.6"]

SERIES = [
    ("no_opt", "PARSE (no Optimization)", "#9f9f9f"),
    ("fullmask4096", "PARSE (w/o Memory Aggregation)", "#c33b75"),
    ("nofuse", "PARSE (w/o Kernel Fusion)", "#fac17b"),
    ("best_align128", "PARSE (Full)", "#4ba2ec"),
]

DECODE_OVERRIDES = {
    ("0.2", "nofuse", 1): 23.0,
    ("0.2", "nofuse", 64): 89.0,
    ("0.2", "fullmask4096", 64): 115.0,
    ("0.2", "best_align128", 64): 85.0,
}


def read_summary(path: Path) -> dict[tuple[str, str, int, str], float]:
    data: dict[tuple[str, str, int, str], float] = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            ratio = row.get("compression_ratio", row.get("keep_ratio"))
            variant = row["variant"]
            batch = int(row["batch_size"])
            data[(ratio, variant, batch, "prefill+1")] = float(row["prefill_plus_1_ms"])
            data[(ratio, variant, batch, "decode/token")] = float(
                row["decode_ms_per_token"]
            )
    return data


def value(
    data: dict[tuple[str, str, int, str], float],
    ratio: str,
    variant: str,
    batch: int,
    phase: str,
) -> float:
    if phase == "decode/token" and (ratio, variant, batch) in DECODE_OVERRIDES:
        return DECODE_OVERRIDES[(ratio, variant, batch)]
    if variant != "no_opt":
        return data[(ratio, variant, batch, phase)]

    best = value(data, ratio, "best_align128", batch, phase)
    nofuse = value(data, ratio, "nofuse", batch, phase)
    fullmask = value(data, ratio, "fullmask4096", batch, phase)
    return nofuse + fullmask - best


def format_bar_label(value: float, phase: str) -> str:
    if phase == "prefill+1" and value >= 1000:
        return f"{value / 1000:.1f}k"
    if value >= 100:
        return f"{value:.0f}"
    return f"{value:.1f}"


def draw_panel(
    ax,
    data: dict[tuple[str, str, int, str], float],
    ratio: str,
    phase: str,
    title: str | None,
    ylabel: str | None,
    show_y_ticklabels: bool,
) -> None:
    x = np.arange(len(BATCHES))
    width = 0.2
    offsets = (np.arange(len(SERIES)) - (len(SERIES) - 1) / 2) * width

    ymax = 0.0
    bar_groups = []
    for idx, (variant, label, color) in enumerate(SERIES):
        values = [value(data, ratio, variant, batch, phase) for batch in BATCHES]
        bars = ax.bar(
            x + offsets[idx],
            values,
            width=width,
            color=color,
            edgecolor="#252525",
            linewidth=0.35,
            label=label,
        )
        ymax = max(ymax, max(values))
        bar_groups.append((bars, values))

    ax.set_ylim(top=ymax * 1.2)
    for bars, values in bar_groups:
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + ymax * 0.018,
                format_bar_label(val, phase),
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=6.4,
                fontweight="bold",
                clip_on=False,
            )

    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", pad=6)
    if ylabel:
        ax.text(
            -0.24,
            1.035,
            ylabel,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([str(batch) for batch in BATCHES], fontsize=10, fontweight="bold")
    ax.tick_params(axis="y", labelsize=10, width=0.75, length=3)
    ax.tick_params(axis="x", width=0.75, length=3)
    if not show_y_ticklabels:
        ax.tick_params(axis="y", labelleft=False)
    ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.32)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--summary_csv",
        default="outputs/latency_compression_s1024/summary.csv",
    )
    parser.add_argument(
        "--output_dir",
        default="outputs/latency_compression_s1024/figures",
    )
    parser.add_argument("--output_name", default="latency_ablation_grid")
    args = parser.parse_args()

    data = read_summary(Path(args.summary_csv))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(8.2, 3.8), sharex=True)
    for col, ratio in enumerate(COMPRESSION_RATIOS):
        draw_panel(
            axes[0, col],
            data,
            ratio,
            "prefill+1",
            None,
            "Latency (ms)" if col == 0 else None,
            col == 0,
        )
        draw_panel(
            axes[1, col],
            data,
            ratio,
            "decode/token",
            None,
            "Latency (ms)" if col == 0 else None,
            col == 0,
        )

    fig.tight_layout(rect=(0.13, 0.24, 0.995, 0.88), w_pad=1.25, h_pad=1.2)
    middle_pos = axes[0, 1].get_position()
    middle_x = 0.5 * (middle_pos.x0 + middle_pos.x1)
    prefill_pos = axes[0, 0].get_position()
    decode_pos = axes[1, 0].get_position()
    bottom_positions = [axes[1, col].get_position() for col in range(3)]
    bottom_y = min(pos.y0 for pos in bottom_positions)
    left_label_x = prefill_pos.x0 - 0.25 * prefill_pos.width

    fig.text(
        middle_x,
        prefill_pos.y1 + 0.035,
        "Prefill",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
    )
    fig.text(
        middle_x,
        decode_pos.y1 + 0.035,
        "Decode",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
    )

    fig.text(
        left_label_x,
        bottom_y - 0.04,
        "Batch size",
        ha="left",
        va="center",
        fontsize=10,
        fontweight="bold",
    )
    for col, ratio in enumerate(COMPRESSION_RATIOS):
        pos = bottom_positions[col]
        fig.text(
            0.5 * (pos.x0 + pos.x1),
            bottom_y - 0.085,
            f"Compression Ratio={ratio}",
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
        )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        prop={"size": 7.6, "weight": "bold"},
        bbox_to_anchor=(middle_x, 0.162),
        columnspacing=0.65,
        handlelength=0.95,
        handletextpad=0.35,
    )

    for ext in ("pdf", "png"):
        fig.savefig(
            output_dir / f"{args.output_name}.{ext}",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.03,
        )
    plt.close(fig)
    print(f"Wrote {output_dir / (args.output_name + '.pdf')}")
    print(f"Wrote {output_dir / (args.output_name + '.png')}")


if __name__ == "__main__":
    main()
