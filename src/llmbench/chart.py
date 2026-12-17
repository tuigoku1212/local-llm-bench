"""One PNG per run: decode speed (short prompt) and time to first token (long prompt).

Two panels rather than one dual-axis chart, because the two measures have different units.
Bars are medians, whiskers the interquartile range. Each runtime keeps the same colour in every
chart (colour follows the runtime, not its rank); the palette's first three categorical slots
were checked for colour-vision-deficiency separation. The report's tables carry the exact
values, so bars are not individually labelled.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from llmbench.runtimes import DISPLAY, RUNTIME_NAMES

if TYPE_CHECKING:
    from llmbench.report import Cell, Run

RUNTIME_COLORS = {"ollama": "#257de0", "llamacpp": "#f47230", "mlx": "#00b894"}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

PANELS = (
    ("decode_tps", "short", "Decode speed, short prompt", "generated tokens per second"),
    ("ttft", "long", "Time to first token, long prompt", "seconds (lower is better)"),
)


def render_chart(run: Run, cells: list[Cell], path: Path) -> Path | None:
    # Only the normal short/long cells; a prompt-cache test run has none and gets no chart.
    panel_prompts = {prompt for _metric, prompt, _title, _unit in PANELS}
    cells = [c for c in cells if c.prompt in panel_prompts and c.prompt_cache == "default"]
    if not cells:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    models = [m for m in run.model_order() if any(c.model == m for c in cells)]
    runtimes = [r for r in RUNTIME_NAMES if any(c.runtime == r for c in cells)]
    if not models or not runtimes:
        return None
    index = {(c.runtime, c.model, c.prompt): c for c in cells}

    step = 0.8 / len(runtimes)
    height = step - 0.06
    fig_h = 1.3 + 0.5 * len(models)
    plt.rcParams.update(
        {
            "font.size": 9,
            "text.color": TEXT,
            "axes.labelcolor": TEXT_2,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT,
        }
    )
    fig, axes = plt.subplots(1, len(PANELS), figsize=(10, fig_h), sharey=True, dpi=150)
    fig.patch.set_facecolor("white")

    for ax, (metric, prompt, title, unit) in zip(axes, PANELS, strict=True):
        ax.set_facecolor("white")
        for j, rt in enumerate(runtimes):
            ys, xs, lo, hi = [], [], [], []
            for i, model in enumerate(models):
                cell = index.get((rt, model, prompt))
                s = getattr(cell, metric) if cell else None
                if s is None:
                    continue
                y = i - 0.4 + step * (j + 0.5)
                ys.append(y)
                xs.append(s.median)
                lo.append(s.median - s.q1)
                hi.append(s.q3 - s.median)
            if not ys:
                continue
            ax.barh(
                ys,
                xs,
                height=height,
                color=RUNTIME_COLORS.get(rt, TEXT_2),
                label=DISPLAY.get(rt, rt),
                zorder=2,
            )
            ax.errorbar(
                xs,
                ys,
                xerr=[lo, hi],
                fmt="none",
                ecolor=TEXT_2,
                elinewidth=0.8,
                capsize=0,
                zorder=3,
            )
        ax.set_title(title, loc="left", fontsize=10, color=TEXT, pad=6)
        ax.set_xlabel(unit)
        ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(left=0)

    axes[0].set_yticks(range(len(models)), models)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper right",
        ncol=len(runtimes),
        frameon=False,
        bbox_to_anchor=(0.99, 1.0),
    )
    fig.suptitle(f"{run.label}: median, whiskers = IQR", x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path
