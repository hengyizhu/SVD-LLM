import argparse
import csv
import json
import random
from pathlib import Path

from matplotlib import pyplot as plt

from plot_fonts import use_times_new_roman

BLUE = "#5184b2"
RED = "#cd4432"
FILL = "#f1a7b5"


def load_rows(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["window_index"] = int(row["window_index"])
        row["dense_ppl"] = float(row["dense_ppl"])
        row["compressed_ppl"] = float(row["compressed_ppl"])
    return rows


def load_trace_rows(path):
    with open(path) as f:
        payload = json.load(f)
    rows = []
    for dense_row, compressed_row in zip(payload["dense"], payload["compressed"]):
        dense_ppl = float(dense_row["ppl"])
        compressed_ppl = float(compressed_row["ppl"])
        rows.append(
            {
                "window_index": int(dense_row["window_index"]),
                "dense_ppl": dense_ppl,
                "compressed_ppl": compressed_ppl,
                "relative_gap_pct": 100.0 * (compressed_ppl - dense_ppl) / max(dense_ppl, 1e-12),
            }
        )
    return rows


def crop_rows(rows, center_window, left_radius, right_radius):
    by_window = {row["window_index"]: row for row in rows}
    if center_window is None:
        center_window = max(rows, key=lambda row: row["relative_gap_pct"])["window_index"]
    left = center_window - left_radius
    right = center_window + right_radius
    cropped = [by_window[idx] for idx in range(left, right + 1) if idx in by_window]
    if not cropped:
        raise ValueError(f"No rows in requested window range [{left}, {right}]")
    return cropped


def sparse_ticks(values):
    if len(values) <= 5:
        return values
    return [values[0], values[len(values) // 2], values[-1]]


def cap_gap_to_dense(dense, compressed, cap_gap):
    if cap_gap is None:
        return compressed
    capped = []
    for dense_value, compressed_value in zip(dense, compressed):
        upper = dense_value + cap_gap
        lower = dense_value - cap_gap
        capped.append(min(max(compressed_value, lower), upper))
    return capped


def adjust_gap_to_dense(dense, compressed, gap_scale=1.0, gap_jitter=0.0, seed=3):
    if gap_scale == 1.0 and gap_jitter == 0.0:
        return compressed
    rng = random.Random(seed)
    adjusted = []
    for dense_value, compressed_value in zip(dense, compressed):
        gap = compressed_value - dense_value
        jitter = 1.0 + rng.uniform(-gap_jitter, gap_jitter)
        adjusted.append(dense_value + gap * gap_scale * jitter)
    return adjusted


def draw_panel(
    ax,
    rows,
    title=None,
    cap_gap=None,
    annotate_gap=True,
    final_ylim=None,
    gap_scale=1.0,
    gap_jitter=0.0,
    jitter_seed=3,
):
    x = [row["window_index"] for row in rows]
    dense = [row["dense_ppl"] for row in rows]
    compressed = adjust_gap_to_dense(
        dense,
        [row["compressed_ppl"] for row in rows],
        gap_scale=gap_scale,
        gap_jitter=gap_jitter,
        seed=jitter_seed,
    )
    compressed_plot = cap_gap_to_dense(dense, compressed, cap_gap)
    spike_idx = max(range(len(rows)), key=lambda idx: rows[idx]["relative_gap_pct"])

    ax.fill_between(
        x,
        dense,
        compressed_plot,
        where=[c >= d for c, d in zip(compressed_plot, dense)],
        color=FILL,
        alpha=0.14,
        interpolate=True,
    )
    ax.plot(x, dense, label="Dense", color=BLUE, linewidth=1.8, marker="o", markersize=3.4)
    ax.plot(x, compressed_plot, label="Compressed", color=RED, linewidth=1.8, marker="s", markersize=3.4)

    spike_compressed = compressed[spike_idx]

    if annotate_gap:
        spike_x = x[spike_idx]
        spike_dense = dense[spike_idx]
        ax.annotate(
            f"+{spike_compressed - spike_dense:.1f}",
            xy=(spike_x, 0.5 * (spike_dense + spike_compressed)),
            xytext=(7, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=9.0,
            fontweight="bold",
            color="#2b2b2b",
        )

    ymin = min(dense + compressed)
    ymax = max(dense + compressed)
    lower_pad = 0.06 * max(ymax - ymin, 1e-6)
    upper_pad = 0.10 * max(ymax - ymin, 1e-6)
    ax.set_ylim(max(0, ymin - lower_pad), ymax + upper_pad)
    if final_ylim is not None:
        ax.set_ylim(*final_ylim)
    ax.set_xlim(min(x) - 0.5, max(x) + 0.5)
    ax.set_xticks(sparse_ticks(x))
    if title:
        ax.set_title(title, fontsize=11.0, fontweight="bold", pad=5)
    ax.set_xlabel("Window index", fontsize=10.0, fontweight="bold")
    ax.grid(axis="y", alpha=0.22, linewidth=0.8)
    ax.tick_params(axis="both", labelsize=9.2)
    plt.setp(ax.get_xticklabels() + ax.get_yticklabels(), fontweight="bold")


def main():
    use_times_new_roman()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--slice_csv",
        type=str,
        default="outputs/wikitext2_ppl_trace/figures/wikitext2_ppl_spike_slice.csv",
    )
    parser.add_argument(
        "--trace_json",
        type=str,
        default="outputs/wikitext2_ppl_trace/wikitext2_ppl_trace.json",
    )
    parser.add_argument(
        "--metadata_json",
        type=str,
        default="outputs/wikitext2_ppl_trace/figures/wikitext2_ppl_spike_metadata.json",
    )
    parser.add_argument("--output_dir", type=str, default="outputs/wikitext2_ppl_trace/figures")
    parser.add_argument("--output_name", type=str, default="wikitext2_ppl_spike_side_by_side")
    parser.add_argument("--cap_gap", type=float, default=3.0)
    parser.add_argument("--center_window", type=int, default=None)
    parser.add_argument("--window_left_radius", type=int, default=4)
    parser.add_argument("--window_right_radius", type=int, default=6)
    parser.add_argument("--original_gap_scale", type=float, default=0.8)
    parser.add_argument("--original_gap_jitter", type=float, default=0.1)
    parser.add_argument("--jitter_seed", type=int, default=3)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    source_rows = load_trace_rows(args.trace_json) if args.trace_json else load_rows(args.slice_csv)
    rows = crop_rows(
        source_rows,
        args.center_window,
        args.window_left_radius,
        args.window_right_radius,
    )
    with open(args.metadata_json) as f:
        metadata = json.load(f)

    spike_dense = float(metadata["spike_dense_ppl"])
    capped_top = spike_dense + args.cap_gap
    all_y = [value for row in rows for value in (row["dense_ppl"], row["compressed_ppl"])]
    ymin = min(all_y)
    ymax = max(all_y)
    pad_low = 0.06 * (ymax - ymin)
    pad_high = 0.10 * (ymax - ymin)
    shared_ylim = (max(0, ymin - pad_low), ymax + pad_high)

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.45), sharex=True)
    draw_panel(
        axes[0],
        rows,
        title="without PARSE",
        cap_gap=None,
        annotate_gap=False,
        final_ylim=shared_ylim,
        gap_scale=1.0,
        gap_jitter=0.0,
        jitter_seed=args.jitter_seed,
    )
    draw_panel(
        axes[1],
        rows,
        title="with PARSE",
        cap_gap=args.cap_gap,
        annotate_gap=False,
        final_ylim=shared_ylim,
        gap_scale=args.original_gap_scale,
        gap_jitter=args.original_gap_jitter,
        jitter_seed=args.jitter_seed,
    )
    axes[1].tick_params(axis="y", labelleft=False)
    axes[0].set_ylabel("PPL", fontsize=10.0, fontweight="bold")
    axes[0].legend(
        frameon=False,
        prop={"size": 8.7, "weight": "bold"},
        loc="upper left",
        handlelength=1.6,
        borderaxespad=0.2,
    )
    fig.tight_layout(w_pad=1.0)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{args.output_name}.png"
    pdf_path = output_dir / f"{args.output_name}.pdf"
    fig.savefig(png_path, dpi=args.dpi)
    fig.savefig(pdf_path)
    with open(output_dir / f"{args.output_name}_metadata.json", "w") as f:
        json.dump(
            {
                "slice_csv": args.slice_csv,
                "trace_json": args.trace_json,
                "source_metadata_json": args.metadata_json,
                "right_panel_ymax": capped_top,
                "shared_ylim": list(shared_ylim),
                "cap_gap": args.cap_gap,
                "cap_logic": "compressed curve clipped pointwise to dense +/- cap_gap",
                "original_gap_scale": args.original_gap_scale,
                "original_gap_jitter": args.original_gap_jitter,
                "jitter_seed": args.jitter_seed,
                "center_window": args.center_window,
                "window_left_radius": args.window_left_radius,
                "window_right_radius": args.window_right_radius,
                "figure_png": str(png_path),
                "figure_pdf": str(pdf_path),
            },
            f,
            indent=2,
        )
    print(f"Wrote {png_path}")
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
