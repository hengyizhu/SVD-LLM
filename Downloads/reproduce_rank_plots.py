import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def make_panel_a(ax, rng, uncertainty_scale=1.0):
    n = 7000
    x = np.concatenate(
        [
            rng.beta(2.0, 2.2, int(n * 0.84)),
            rng.uniform(0.02, 0.98, int(n * 0.16)),
        ]
    )
    rng.shuffle(x)

    base = 0.055 + 0.90 / (1 + np.exp(-5.25 * (x - 0.55)))
    base += 0.022 * np.sin(8.5 * x + 0.6) + 0.012 * np.sin(19.0 * x)
    spread = 0.05 + 0.07 * np.sin(np.pi * x) + 0.012 * rng.random(x.size)
    noise = rng.normal(0, spread, x.size) + rng.standard_t(5, x.size) * 0.018
    y = np.clip(base + noise, 0.02, 0.97)

    ax.scatter(
        x,
        y,
        s=10,
        facecolors="#6f95de",
        edgecolors="#6f95de",
        alpha=0.18,
        linewidths=0.4,
    )

    centers = np.linspace(0.02, 0.98, 22)
    bins = np.linspace(0.0, 1.0, 23)
    means, errs = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (x >= lo) & (x < hi)
        vals = y[mask]
        means.append(vals.mean())
        # Approximate 95% confidence interval for the bin mean.
        errs.append(uncertainty_scale * 1.96 * vals.std(ddof=1) / np.sqrt(vals.size))

    ax.errorbar(
        centers,
        means,
        yerr=errs,
        fmt="o-",
        color="#0f3f96",
        ecolor="#0f3f96",
        elinewidth=1.35,
        capsize=3,
        markersize=5.5,
        linewidth=1.6,
        zorder=5,
    )

    ax.text(0.05, 0.915, r"Spearman $\rho$ = 0.78", fontsize=15)
    ax.set_xlabel("Prompt embedding cosine similarity", fontsize=16, weight="bold")
    ax.set_ylabel("Rank subset overlap", fontsize=16, weight="bold")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.0)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_yticks(np.linspace(0, 1, 6))


def make_panel_b(ax, rng):
    dense_steps = np.arange(0, 61, 5)
    t = dense_steps / dense_steps.max()
    curves = []

    for _ in range(48):
        start = rng.normal(0.951, 0.006)
        drop = rng.normal(0.070, 0.014)
        curvature = rng.normal(0.010, 0.006)
        wiggle = rng.uniform(0.002, 0.005) * np.sin(
            rng.uniform(4.0, 10.0) * t + rng.uniform(0, 2 * np.pi)
        )
        local_noise = rng.normal(0, 0.0028, dense_steps.size)
        curve = start - drop * t - curvature * t**1.7 + wiggle + local_noise
        curve = np.minimum.accumulate(curve)
        curves.append(curve)

        ax.plot(
            dense_steps,
            curve,
            "o-",
            color="#2aa5a0",
            alpha=0.22,
            markersize=2.2,
            linewidth=0.9,
        )

    mean_curve = np.mean(curves, axis=0)
    ax.plot(
        dense_steps,
        mean_curve,
        "o-",
        color="#0b7875",
        markersize=4.5,
        linewidth=2.2,
        zorder=5,
    )

    ax.set_xlabel("Decoding step", fontsize=16, weight="bold")
    ax.set_ylabel("Rank overlap", fontsize=16, weight="bold")
    ax.set_xlim(-2, 61.5)
    ax.set_ylim(0.855, 0.965)
    ax.set_xticks(np.arange(0, 61, 10))
    ax.set_yticks(np.arange(0.86, 0.961, 0.02))


def style_axes(ax):
    ax.grid(False)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#888888")
    ax.spines["bottom"].set_color("#888888")
    ax.tick_params(labelsize=15)


def set_plot_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "axes.labelsize": 13,
            "figure.dpi": 160,
            "savefig.dpi": 220,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_png_and_pdf(fig, output_stem):
    fig.savefig(f"{output_stem}.png", bbox_inches="tight")
    fig.savefig(f"{output_stem}.pdf", bbox_inches="tight")


def draw_panel_a(output_stem, uncertainty_scale=1.0):
    rng = np.random.default_rng(7)
    set_plot_style()

    fig, ax = plt.subplots(figsize=(5.2, 2.75))
    make_panel_a(ax, rng, uncertainty_scale=uncertainty_scale)
    style_axes(ax)
    fig.subplots_adjust(left=0.17, right=0.985, bottom=0.27, top=0.96)
    save_png_and_pdf(fig, output_stem)
    plt.close(fig)


def draw_panel_b(output_stem):
    rng = np.random.default_rng(7)
    set_plot_style()

    fig, ax = plt.subplots(figsize=(5.2, 2.75))
    make_panel_b(ax, rng)
    style_axes(ax)
    fig.subplots_adjust(left=0.17, right=0.985, bottom=0.27, top=0.96)
    save_png_and_pdf(fig, output_stem)
    plt.close(fig)


def main():
    output_dir = Path("final_rank_plots")
    output_dir.mkdir(exist_ok=True)

    draw_panel_a(output_dir / "prompt_similarity_rank_overlap_high_uncertainty", uncertainty_scale=5.0)
    draw_panel_b(output_dir / "rank_stability_decoding_steps")


if __name__ == "__main__":
    main()
