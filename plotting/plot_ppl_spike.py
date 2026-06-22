import argparse
import csv
import json
import math
from pathlib import Path

from matplotlib import pyplot as plt

from plot_fonts import use_times_new_roman

BLUE = "#5184b2"
RED = "#cd4432"
FILL = "#f1a7b5"
SPIKE_LINE = "#cd4432"


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def load_trace(path):
    with open(path) as f:
        payload = json.load(f)
    dense = payload["dense"]
    compressed = payload["compressed"]
    if len(dense) != len(compressed):
        n = min(len(dense), len(compressed))
        dense = dense[:n]
        compressed = compressed[:n]
    return payload, dense, compressed


def find_spike_index(dense, compressed, metric):
    best_idx = 0
    best_score = -float("inf")
    for idx, (dense_row, compressed_row) in enumerate(zip(dense, compressed)):
        dense_ppl = dense_row["ppl"]
        compressed_ppl = compressed_row["ppl"]
        if not finite(dense_ppl) or not finite(compressed_ppl):
            continue
        if metric == "relative_gap":
            score = (compressed_ppl - dense_ppl) / max(dense_ppl, 1e-12)
        elif metric == "absolute_gap":
            score = compressed_ppl - dense_ppl
        elif metric == "compressed_ppl":
            score = compressed_ppl
        else:
            raise ValueError(f"Unknown spike metric: {metric}")
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx, best_score


def write_slice_csv(path, dense_slice, compressed_slice):
    fieldnames = [
        "window_index",
        "start_token",
        "end_token",
        "dense_ppl",
        "compressed_ppl",
        "absolute_gap",
        "relative_gap_pct",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for dense_row, compressed_row in zip(dense_slice, compressed_slice):
            dense_ppl = dense_row["ppl"]
            compressed_ppl = compressed_row["ppl"]
            gap = compressed_ppl - dense_ppl
            rel = 100.0 * gap / max(dense_ppl, 1e-12)
            writer.writerow(
                {
                    "window_index": dense_row["window_index"],
                    "start_token": dense_row["start_token"],
                    "end_token": dense_row["end_token"],
                    "dense_ppl": dense_ppl,
                    "compressed_ppl": compressed_ppl,
                    "absolute_gap": gap,
                    "relative_gap_pct": rel,
                }
            )


def make_x_values(dense_slice, x_axis):
    if x_axis == "window":
        return [row["window_index"] for row in dense_slice], "Window index"
    if x_axis == "token_k":
        return [
            0.5 * (row["start_token"] + row["end_token"]) / 1000.0
            for row in dense_slice
        ], "Token position (K)"
    raise ValueError(f"Unknown x axis: {x_axis}")


def sparse_ticks(values, target=5, center_value=None):
    if center_value is not None and len(values) > 2:
        return [values[0], center_value, values[-1]]
    if len(values) <= target:
        return values
    positions = []
    for idx in range(target):
        pos = round(idx * (len(values) - 1) / (target - 1))
        if pos not in positions:
            positions.append(pos)
    return [values[pos] for pos in positions]


def main():
    use_times_new_roman()
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace_json", type=str, default="outputs/wikitext2_ppl_trace/wikitext2_ppl_trace.json")
    parser.add_argument("--output_dir", type=str, default="outputs/wikitext2_ppl_trace/figures")
    parser.add_argument("--output_name", type=str, default="wikitext2_ppl_spike")
    parser.add_argument("--window_radius", type=int, default=4)
    parser.add_argument("--window_right_radius", type=int, default=6)
    parser.add_argument("--spike_metric", choices=["relative_gap", "absolute_gap", "compressed_ppl"], default="relative_gap")
    parser.add_argument("--x_axis", choices=["token_k", "window"], default="window")
    parser.add_argument("--yscale", choices=["linear", "log"], default="linear")
    parser.add_argument("--figsize", type=float, default=3.2)
    parser.add_argument("--height_scale", type=float, default=0.8)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    payload, dense, compressed = load_trace(args.trace_json)
    spike_idx, spike_score = find_spike_index(dense, compressed, args.spike_metric)
    left = max(0, spike_idx - args.window_radius)
    right = min(len(dense), spike_idx + args.window_right_radius + 1)
    dense_slice = dense[left:right]
    compressed_slice = compressed[left:right]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{args.output_name}_slice.csv"
    write_slice_csv(csv_path, dense_slice, compressed_slice)

    x, xlabel = make_x_values(dense_slice, args.x_axis)
    dense_y = [row["ppl"] for row in dense_slice]
    compressed_y = [row["ppl"] for row in compressed_slice]
    spike_local_idx = spike_idx - left
    spike_x = x[spike_local_idx]
    spike_dense = dense[spike_idx]["ppl"]
    spike_compressed = compressed[spike_idx]["ppl"]
    spike_gap = spike_compressed - spike_dense
    spike_rel_pct = 100.0 * (spike_compressed - spike_dense) / max(spike_dense, 1e-12)
    compressed_peak_idx = max(range(len(compressed_y)), key=lambda idx: compressed_y[idx])
    compressed_peak_x = x[compressed_peak_idx]
    compressed_peak_y = compressed_y[compressed_peak_idx]

    fig, ax = plt.subplots(figsize=(args.figsize, args.figsize * args.height_scale))
    ax.fill_between(
        x,
        dense_y,
        compressed_y,
        where=[c >= d for c, d in zip(compressed_y, dense_y)],
        color=FILL,
        alpha=0.14,
        interpolate=True,
        label="Gap",
    )
    ax.plot(
        x,
        dense_y,
        label="Dense",
        color=BLUE,
        linewidth=1.8,
        marker="o",
        markersize=3.8,
    )
    ax.plot(
        x,
        compressed_y,
        label="Compressed",
        color=RED,
        linewidth=1.8,
        marker="s",
        markersize=3.8,
    )
    ax.scatter(
        [spike_x],
        [spike_compressed],
        color=RED,
        edgecolors="black",
        linewidths=0.5,
        s=34,
        zorder=3,
    )
    ax.annotate(
        "",
        xy=(spike_x, spike_compressed),
        xytext=(spike_x, spike_dense),
        arrowprops={
            "arrowstyle": "->",
            "color": "black",
            "linewidth": 1.8,
            "linestyle": "--",
            "mutation_scale": 19,
            "shrinkA": 4,
            "shrinkB": 5,
        },
        zorder=5,
    )
    ax.annotate(
        f"+{spike_gap:.1f} PPL",
        xy=(spike_x, 0.5 * (spike_dense + spike_compressed)),
        xytext=(9, -4),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color="#2b2b2b",
    )
    ax.annotate(
        f"{compressed_peak_y:.1f}",
        xy=(compressed_peak_x, compressed_peak_y),
        xytext=(-12, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color=RED,
    )
    ax.set_yscale(args.yscale)
    ax.set_xlabel(xlabel, fontsize=11.0, fontweight="bold")
    ax.set_ylabel("PPL", fontsize=11.0, fontweight="bold")
    ax.legend(
        frameon=False,
        prop={"size": 9.5, "weight": "bold"},
        loc="best",
        handlelength=1.8,
        markerscale=0.9,
    )
    if args.x_axis == "window":
        ax.set_xticks(sparse_ticks(x, target=5, center_value=spike_x))
    elif len(x) <= 12:
        ax.set_xticks(sparse_ticks(x, target=5))
    if len(x) > 1:
        pad = 0.06 * (max(x) - min(x))
        ax.set_xlim(min(x) - pad, max(x) + pad)
    ymin = min(dense_y + compressed_y)
    ymax = max(dense_y + compressed_y)
    if args.yscale == "linear" and ymax > ymin:
        lower_pad = 0.06 * (ymax - ymin)
        upper_pad = 0.18 * (ymax - ymin)
        ax.set_ylim(max(0, ymin - lower_pad), ymax + upper_pad)
    ax.tick_params(axis="both", labelsize=10.0)
    plt.setp(ax.get_xticklabels() + ax.get_yticklabels(), fontweight="bold")
    fig.tight_layout()

    png_path = output_dir / f"{args.output_name}.png"
    pdf_path = output_dir / f"{args.output_name}.pdf"
    fig.savefig(png_path, dpi=args.dpi)
    fig.savefig(pdf_path)

    metadata = {
        "trace_json": args.trace_json,
        "config": payload.get("config", {}),
        "spike_metric": args.spike_metric,
        "x_axis": args.x_axis,
        "spike_score": spike_score,
        "spike_window_index": dense[spike_idx]["window_index"],
        "spike_start_token": dense[spike_idx]["start_token"],
        "spike_end_token": dense[spike_idx]["end_token"],
        "spike_dense_ppl": spike_dense,
        "spike_compressed_ppl": spike_compressed,
        "spike_absolute_gap_ppl": spike_gap,
        "spike_relative_gap_pct": spike_rel_pct,
        "window_left_radius": args.window_radius,
        "window_right_radius": args.window_right_radius,
        "slice_left_window_index": dense[left]["window_index"],
        "slice_right_window_index": dense[right - 1]["window_index"],
        "slice_csv": str(csv_path),
        "figure_png": str(png_path),
        "figure_pdf": str(pdf_path),
    }
    with open(output_dir / f"{args.output_name}_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Wrote figure: {pdf_path}")
    print(f"Wrote slice: {csv_path}")


if __name__ == "__main__":
    main()
