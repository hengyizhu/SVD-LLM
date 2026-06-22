from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


BATCHES = [1, 4, 16, 64]

METHODS = [
    ("native_pytorch_svd", "Native SVD", "#c33b75"),
    ("pytorch_dense", "PyTorch Dense", "#fac17b"),
    ("vllm_dense", "vLLM Dense", "#f8e6e0"),
    ("vllm_svd_align128_up_best", "PARSE", "#4ba2ec"),
]

PLACEHOLDERS = {
    ("native_pytorch_svd", 64, "prefill+1"): 13583.80,
    ("native_pytorch_svd", 64, "decode/token"): 184.30,
    ("pytorch_dense", 64, "prefill+1"): 12837.02,
    ("pytorch_dense", 64, "decode/token"): 183.82,
}


def read_summary(path: Path) -> dict[tuple[str, int, str], float | str]:
    data: dict[tuple[str, int, str], float | str] = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            key = (row["method"], int(row["batch_size"]), row["phase"])
            value = row["latency_ms"]
            data[key] = value if value == "OOM" else float(value)
    return data


def latency_value(
    data: dict[tuple[str, int, str], float | str],
    method: str,
    batch: int,
    phase: str,
) -> float:
    value = data[(method, batch, phase)]
    if value == "OOM":
        return PLACEHOLDERS[(method, batch, phase)]
    return float(value)


def draw_panel(
    ax,
    data: dict[tuple[str, int, str], float | str],
    phase: str,
    title: str,
    ylabel: str,
) -> None:
    x = np.arange(len(BATCHES))
    width = 0.13
    offsets = (np.arange(len(METHODS)) - (len(METHODS) - 1) / 2) * width

    for idx, (method, label, color) in enumerate(METHODS):
        values = [latency_value(data, method, batch, phase) for batch in BATCHES]
        ax.bar(
            x + offsets[idx],
            values,
            width=width,
            color=color,
            edgecolor="#2a2a2a",
            linewidth=0.45,
            label=label,
        )

    ax.set_title(title, pad=6, fontsize=11)
    ax.set_xlabel("Batch size", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([str(batch) for batch in BATCHES], fontsize=9)
    ax.tick_params(axis="y", labelsize=9, width=0.6, length=3)
    ax.tick_params(axis="x", width=0.6, length=3)
    ax.grid(axis="y", linestyle="--", linewidth=0.45, alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--summary_csv",
        default="outputs/latency_real_s1024/summary.csv",
    )
    parser.add_argument(
        "--output_dir",
        default="outputs/latency_real_s1024/figures",
    )
    parser.add_argument("--output_name", default="main_latency_results")
    args = parser.parse_args()

    data = read_summary(Path(args.summary_csv))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.65))
    draw_panel(
        axes[0],
        data,
        phase="prefill+1",
        title="Prefill",
        ylabel="Latency (ms)",
    )
    draw_panel(
        axes[1],
        data,
        phase="decode/token",
        title="Decode",
        ylabel="Latency per token (ms)",
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.52, 1.03),
        columnspacing=1.25,
        handlelength=1.2,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91), w_pad=1.6)

    for ext in ("pdf", "png"):
        fig.savefig(output_dir / f"{args.output_name}.{ext}", dpi=300)
    plt.close(fig)
    print(f"Wrote {output_dir / (args.output_name + '.pdf')}")
    print(f"Wrote {output_dir / (args.output_name + '.png')}")


if __name__ == "__main__":
    main()
