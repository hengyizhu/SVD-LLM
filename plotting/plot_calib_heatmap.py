import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

from plot_fonts import use_times_new_roman

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "experiments"))
sys.path.append(str(ROOT))

from eval_lm_harness import (
    ACCURACY_EVAL_TASKS,
    HARNESS_TO_DATASET,
    PPL_EVAL_TASKS,
    PRIMARY_METRICS,
)
from utils.data_utils import CALIBRATION_DATASETS, canonical_dataset_name


LOWER_IS_BETTER = {"wikitext2", "ptb", "c4"}
DISPLAY_NAMES = {
    "wikitext2": "WikiT.",
    "ptb": "PTB",
    "c4": "C4",
    "openbookqa": "OpenB.",
    "arc_easy": "ARC-E",
    "arc_challenge": "ARC-C",
    "winogrande": "WinoG.",
    "hellaswag": "HellaS.",
    "piqa": "PIQA",
    "mathqa": "MathQA",
}


def load_result(path):
    with open(path) as f:
        payload = json.load(f)
    calibration_dataset = canonical_dataset_name(payload["calibration_dataset"])
    rows = []
    for harness_task, metrics in payload.get("results", {}).items():
        dataset = HARNESS_TO_DATASET.get(harness_task, harness_task)
        metric = PRIMARY_METRICS.get(harness_task)
        if metric is None:
            continue
        value = None
        for key, candidate in metrics.items():
            clean_key = key.split(",", 1)[0]
            if clean_key == metric:
                value = candidate
                break
        if value is None:
            continue
        rows.append(
            {
                "calibration_dataset": calibration_dataset,
                "dataset": dataset,
                "harness_task": harness_task,
                "metric": metric,
                "value": float(value),
                "lower_is_better": dataset in LOWER_IS_BETTER,
            }
        )
    return rows


def compute_drop(raw_df, ppl_mode):
    baselines = {}
    for dataset in raw_df["dataset"].unique():
        baseline_row = raw_df[
            (raw_df["dataset"] == dataset)
            & (raw_df["calibration_dataset"] == dataset)
        ]
        if baseline_row.empty:
            raise ValueError(
                f"Missing diagonal baseline for {dataset}. "
                "Every evaluated dataset must also appear as a calibration dataset."
            )
        baselines[dataset] = float(baseline_row.iloc[0]["value"])

    rows = []
    for row in raw_df.to_dict("records"):
        dataset = row["dataset"]
        baseline = baselines[dataset]
        value = row["value"]
        if row["lower_is_better"]:
            if ppl_mode == "log_ratio":
                drop = math.log(value / baseline)
                formula = "log(value / baseline)"
                unit = "delta_log_ppl"
            elif ppl_mode == "relative_pct":
                drop = 100.0 * (value - baseline) / baseline
                formula = "(value / baseline - 1) * 100"
                unit = "relative_ppl_increase_pct"
            else:
                raise ValueError(f"Unknown PPL mode: {ppl_mode}")
        else:
            if ppl_mode == "log_ratio":
                drop = 1.0 - value / baseline
                formula = "1 - value / baseline"
                unit = "relative_accuracy_drop"
            else:
                drop = 100.0 * (baseline - value) / baseline
                formula = "(1 - value / baseline) * 100"
                unit = "relative_accuracy_drop_pct"
        rows.append(
            {
                **row,
                "baseline": baseline,
                "degradation": drop,
                "degradation_formula": formula,
                "degradation_unit": unit,
                "performance_drop_pct": drop if ppl_mode == "relative_pct" else None,
            }
        )
    return pd.DataFrame(rows)


def ordered_existing(values, order):
    values = set(values)
    return [item for item in order if item in values]


def build_colormaps(color_scheme):
    warm_red = LinearSegmentedColormap.from_list(
        "warm_neutral_to_red",
        ["#f3d9be", "#e08f78", "#cd4432"],
    )
    spike_palette = LinearSegmentedColormap.from_list(
        "spike_blue_pink_red",
        ["#5184b2", "#f1a7b5", "#d55276"],
    )
    white_orange_red = LinearSegmentedColormap.from_list(
        "white_orange_deep_red",
        ["#fffdf7", "#fdae61", "#a50026"],
    )
    white_blue = LinearSegmentedColormap.from_list(
        "white_blue",
        ["#f7fbff", "#6baed6", "#08306b"],
    )
    if color_scheme == "warm_red":
        return warm_red, warm_red
    if color_scheme == "spike_palette":
        return spike_palette, spike_palette
    if color_scheme == "white_orange_red":
        return white_orange_red, white_orange_red
    if color_scheme == "ppl_red_accuracy_blue":
        return white_orange_red, white_blue
    raise ValueError(f"Unknown color scheme: {color_scheme}")


def mark_diagonal(ax, row_order, col_order, marker, facecolor=None, edgecolor=None):
    if marker == "none":
        return
    for y, dataset in enumerate(row_order):
        if dataset not in col_order:
            continue
        x = col_order.index(dataset)
        if marker in {"border", "both", "hatch", "gray"}:
            ax.add_patch(
                Rectangle(
                    (x, y),
                    1,
                    1,
                    facecolor=facecolor if facecolor is not None else ("#e6e6e6" if marker == "gray" else "#f5f5f5" if marker == "hatch" else "none"),
                    edgecolor=edgecolor if edgecolor is not None else ("white" if marker == "gray" else "#777777" if marker == "hatch" else "#2b2b2b"),
                    linewidth=0.6 if marker in {"gray", "hatch"} else 1.1,
                    hatch="\\\\" if marker == "hatch" else None,
                    zorder=6,
                )
            )
        if marker in {"cross", "both"}:
            ax.plot([x + 0.22, x + 0.78], [y + 0.22, y + 0.78], color="#2b2b2b", linewidth=1.0, zorder=7)
            ax.plot([x + 0.22, x + 0.78], [y + 0.78, y + 0.22], color="#2b2b2b", linewidth=1.0, zorder=7)


def main():
    use_times_new_roman()
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="outputs/calib_matrix/results")
    parser.add_argument("--output_dir", type=str, default="outputs/calib_matrix/figures")
    parser.add_argument("--output_name", type=str, default="calibration_transfer_heatmap")
    parser.add_argument(
        "--ppl_mode",
        choices=["log_ratio", "relative_pct"],
        default="log_ratio",
        help="Use log(PPL transfer / PPL self) for PPL columns, or the older percent increase.",
    )
    parser.add_argument("--plot_style", choices=["single", "dual"], default="dual")
    parser.add_argument("--clip_negative", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vmax", type=float, default=None)
    parser.add_argument("--ppl_vmax", type=float, default=None)
    parser.add_argument("--accuracy_vmax", type=float, default=None)
    parser.add_argument(
        "--panel_gap_cells",
        type=float,
        default=0.7,
        help="Gap between the PPL and accuracy panels, measured in heatmap cell widths.",
    )
    parser.add_argument(
        "--cbar_gap_cells",
        type=float,
        default=1.0,
        help="Gap between the accuracy heatmap and colorbars, measured in heatmap cell widths.",
    )
    parser.add_argument(
        "--color_scheme",
        choices=["warm_red", "spike_palette", "white_orange_red", "ppl_red_accuracy_blue"],
        default="warm_red",
    )
    parser.add_argument(
        "--diagonal_marker",
        choices=["none", "border", "cross", "both", "hatch", "gray"],
        default="gray",
    )
    parser.add_argument("--annot", action="store_true")
    args = parser.parse_args()

    paths = sorted(Path(args.results_dir).glob("eval_calib-*.json"))
    if not paths:
        raise FileNotFoundError(f"No eval_calib-*.json files found in {args.results_dir}")

    raw_rows = []
    for path in paths:
        raw_rows.extend(load_result(path))
    raw_df = pd.DataFrame(raw_rows)
    drop_df = compute_drop(raw_df, args.ppl_mode)

    row_order = ordered_existing(drop_df["calibration_dataset"], CALIBRATION_DATASETS)
    col_order = ordered_existing(
        drop_df["dataset"],
        list(PPL_EVAL_TASKS.keys()) + list(ACCURACY_EVAL_TASKS.keys()),
    )

    matrix = drop_df.pivot(
        index="calibration_dataset",
        columns="dataset",
        values="degradation",
    ).loc[row_order, col_order]
    matrix.index = [DISPLAY_NAMES.get(x, x) for x in matrix.index]
    matrix.columns = [DISPLAY_NAMES.get(x, x) for x in matrix.columns]
    plot_matrix = matrix.clip(lower=0.0) if args.clip_negative else matrix
    ppl_display_cols = [DISPLAY_NAMES.get(x, x) for x in col_order if x in LOWER_IS_BETTER]
    acc_display_cols = [DISPLAY_NAMES.get(x, x) for x in col_order if x not in LOWER_IS_BETTER]

    raw_out = Path(args.output_dir) / f"{args.output_name}_raw.csv"
    drop_out = Path(args.output_dir) / f"{args.output_name}_drop.csv"
    matrix_out = Path(args.output_dir) / f"{args.output_name}_matrix.csv"
    plot_matrix_out = Path(args.output_dir) / f"{args.output_name}_plot_matrix.csv"
    fig_pdf = Path(args.output_dir) / f"{args.output_name}.pdf"
    fig_png = Path(args.output_dir) / f"{args.output_name}.png"
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    drop_df["degradation_clipped"] = drop_df["degradation"].clip(lower=0.0)
    raw_df.to_csv(raw_out, index=False)
    drop_df.to_csv(drop_out, index=False)
    matrix.to_csv(matrix_out, index_label="Calibration \\ Evaluation")
    plot_matrix.to_csv(plot_matrix_out, index_label="Calibration \\ Evaluation")

    finite_max = matrix.abs().max().max()
    vmax = args.vmax if args.vmax is not None else max(1.0, finite_max)
    if args.plot_style == "dual":
        side = max(6.4, 0.48 * max(len(row_order), len(col_order)) + 2.0)
        width = side + 0.7
        height = side
    else:
        width = max(9, 0.72 * len(col_order) + 2.8)
        height = max(6, 0.42 * len(row_order) + 2.2)

    if args.ppl_mode == "log_ratio":
        cbar_label = "Degradation (PPL: log ratio; accuracy: relative drop)"
        title = "Calibration Transfer: Log-PPL and Accuracy Degradation"
        fmt = ".2f"
    else:
        cbar_label = "Performance drop (%)"
        title = "Calibration Transfer: Relative Performance Drop"
        fmt = ".1f"

    sns.set_theme(style="white", font_scale=1.15)
    use_times_new_roman()
    ppl_cmap, acc_cmap = build_colormaps(args.color_scheme)
    if args.plot_style == "dual":
        fig = plt.figure(figsize=(width + 0.9, height))
        panel_gap = max(args.panel_gap_cells, 1e-6)
        cbar_gap = max(args.cbar_gap_cells, 0.0)
        grid = fig.add_gridspec(
            nrows=2,
            ncols=5,
            width_ratios=[
                len(ppl_display_cols),
                panel_gap,
                len(acc_display_cols),
                cbar_gap,
                0.32,
            ],
            height_ratios=[1.0, 1.0],
            wspace=0.0,
            hspace=0.3,
        )
        ppl_ax = fig.add_subplot(grid[:, 0])
        panel_gap_ax = fig.add_subplot(grid[:, 1])
        acc_ax = fig.add_subplot(grid[:, 2], sharey=ppl_ax)
        cbar_gap_ax = fig.add_subplot(grid[:, 3])
        ppl_cax = fig.add_subplot(grid[0, 4])
        acc_cax = fig.add_subplot(grid[1, 4])
        panel_gap_ax.axis("off")
        cbar_gap_ax.axis("off")

        ppl_matrix = plot_matrix[ppl_display_cols]
        acc_matrix = plot_matrix[acc_display_cols]

        ppl_vmax = args.ppl_vmax
        if ppl_vmax is None:
            ppl_vmax = max(float(ppl_matrix.max().max()), 1e-9)
        acc_vmax = args.accuracy_vmax
        if acc_vmax is None:
            acc_vmax = max(float(acc_matrix.max().max()), 1e-9)

        if args.ppl_mode == "log_ratio":
            ppl_label = "log(PPL)"
            acc_label = "Acc."
        else:
            ppl_label = "PPL"
            acc_label = "Acc."

        sns.heatmap(
            ppl_matrix,
            ax=ppl_ax,
            cmap=ppl_cmap,
            vmin=0,
            vmax=ppl_vmax,
            annot=args.annot,
            fmt=fmt,
            square=True,
            linewidths=0.5,
            linecolor="white",
            cbar=True,
            cbar_ax=ppl_cax,
            cbar_kws={},
        )
        sns.heatmap(
            acc_matrix,
            ax=acc_ax,
            cmap=acc_cmap,
            vmin=0,
            vmax=acc_vmax,
            annot=args.annot,
            fmt=fmt,
            square=True,
            linewidths=0.5,
            linecolor="white",
            cbar=True,
            cbar_ax=acc_cax,
            cbar_kws={},
        )
        if args.ppl_mode == "log_ratio":
            ppl_title = "log(PPL)"
            acc_title = "Accuracy"
        else:
            ppl_title = "PPL"
            acc_title = "Accuracy"
        ppl_ax.set_title(ppl_title, fontsize=17, fontweight="bold", pad=10)
        acc_ax.set_title(acc_title, fontsize=17, fontweight="bold", pad=10)
        ppl_ax.set_anchor("E")
        acc_ax.set_anchor("W")
        ppl_ax.set_xlabel("")
        acc_ax.set_xlabel("")
        ppl_ax.set_ylabel("")
        acc_ax.set_ylabel("")
        acc_ax.tick_params(axis="y", left=False, labelleft=False)
        ppl_ax.tick_params(axis="both", labelsize=15)
        acc_ax.tick_params(axis="both", labelsize=15)
        ppl_cax.tick_params(labelsize=13)
        acc_cax.tick_params(labelsize=13)
        ppl_cax.set_xlabel(ppl_label, fontsize=14, fontweight="bold", labelpad=8)
        acc_cax.set_xlabel(acc_label, fontsize=14, fontweight="bold", labelpad=8)
        plt.setp(ppl_ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        plt.setp(acc_ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        plt.setp(ppl_ax.get_yticklabels(), rotation=0, ha="right", va="center")
        plt.setp(
            ppl_ax.get_xticklabels()
            + ppl_ax.get_yticklabels()
            + acc_ax.get_xticklabels()
            + ppl_cax.get_yticklabels()
            + acc_cax.get_yticklabels(),
            fontweight="bold",
        )
        ppl_ax.text(
            -0.7,
            1.015,
            "Calib.",
            transform=ppl_ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=16,
            fontweight="bold",
        )
        ppl_ax.text(
            -0.7,
            -0.1,
            "Eval.",
            transform=ppl_ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=16,
            fontweight="bold",
        )
        ppl_ax.text(
            3.58,
            1.015,
            "Drop Ratio",
            transform=ppl_ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=16,
            fontweight="bold",
        )
        mark_diagonal(
            ppl_ax,
            row_order,
            [dataset for dataset in col_order if dataset in LOWER_IS_BETTER],
            args.diagonal_marker,
        )
        mark_diagonal(
            acc_ax,
            row_order,
            [dataset for dataset in col_order if dataset not in LOWER_IS_BETTER],
            args.diagonal_marker,
        )
    else:
        fig, ax = plt.subplots(figsize=(width, height))
        sns.heatmap(
            plot_matrix,
            ax=ax,
            cmap="Reds" if args.clip_negative else "coolwarm",
            center=None if args.clip_negative else 0,
            vmin=0 if args.clip_negative else -vmax,
            vmax=vmax,
            annot=args.annot,
            fmt=fmt,
            linewidths=0.5,
            linecolor="white",
            cbar_kws={"label": cbar_label},
        )
        ax.set_xlabel("Evaluation dataset")
        ax.set_ylabel("Calibration dataset")
        ax.set_title(title)

    ppl_cols = sum(1 for col in col_order if col in LOWER_IS_BETTER)
    if args.plot_style != "dual":
        if 0 < ppl_cols < len(col_order):
            ax.axvline(ppl_cols, color="black", linewidth=1.2)
            ax.text(
                ppl_cols / 2,
                -0.65,
                "PPL",
                ha="center",
                va="center",
                fontsize=10,
                fontweight="bold",
            )
            ax.text(
                ppl_cols + (len(col_order) - ppl_cols) / 2,
                -0.65,
                "Accuracy",
                ha="center",
                va="center",
                fontsize=10,
                fontweight="bold",
            )
        mark_diagonal(ax, row_order, col_order, args.diagonal_marker)

    if args.plot_style == "dual":
        fig.subplots_adjust(left=0.19, right=0.90, top=0.81, bottom=0.24)
        fig.canvas.draw()
        acc_pos = acc_ax.get_position()
        cell_width = acc_pos.width / max(len(acc_display_cols), 1)
        cbar_gap_fig = cbar_gap * cell_width
        cbar_x0 = acc_pos.x1 + cbar_gap_fig
        for cax in (ppl_cax, acc_cax):
            pos = cax.get_position()
            cax.set_position([cbar_x0, pos.y0, pos.width, pos.height])
    else:
        fig.tight_layout()
    fig.savefig(fig_pdf, bbox_inches="tight")
    fig.savefig(fig_png, dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
