"""Notebook-ready Matplotlib figures for the Phase II elongation experiments."""

from collections import Counter

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np


TARGET = "#9EE9ED"
NEIGHBOR = "#FFD58A"
EDIT = "#F5A7EE"
MASK_COLORS = ("#2672C9", "#E25E38", "#7C48A8", "#329574")
SPLIT_COLOR = "#A93E2B"
CONTROL_COLOR = "#226D82"

ARMS = {
    "original": "Original",
    "neighbor_blurred": "Neighbor interior blurred",
    "background_blurred": "Background blurred",
}
OUTCOMES = {
    "separate": ("Separate masks", "#176D6C"),
    "merged": ("Merged", "#97501B"),
    "one or both missed": ("One or both missed", "#A44065"),
    "other error": ("Other error", "#546278"),
}


def _gray(image):
    """Make a neutral display channel without changing the model input."""
    values = np.asarray(image, dtype=float)
    return values.mean(axis=-1) if values.ndim == 3 else values


def _display_limits(images):
    low, high = np.nanpercentile(np.concatenate([img.ravel() for img in images]), [1, 99])
    return low, high if high > low else low + 1


def _outline(ax, mask, *, color, linestyle="solid", linewidth=1.6):
    # Padding lets contours close around objects touching an image edge.
    if mask.any():
        padded = np.pad(mask, 1)
        height, width = padded.shape
        ax.contour(np.arange(width) - 1, np.arange(height) - 1, padded,
                   levels=[0.5], colors=[color], linestyles=linestyle,
                   linewidths=linewidth)


def _overlay_masks(ax, masks, relevant_pixels):
    """Outline all predicted instances overlapping the selected annotations."""
    ids, counts = np.unique(masks[relevant_pixels & (masks > 0)], return_counts=True)
    order = np.argsort(-counts, kind="stable")
    for number, mask_id in enumerate(ids[order]):
        _outline(ax, masks == mask_id, color=MASK_COLORS[number % len(MASK_COLORS)],
                 linewidth=2.2)


def _focus(ax, region, margin=18):
    """Set a tight view around the annotated cells or edit footprint."""
    y, x = np.where(region)
    if not len(y):
        return
    height, width = region.shape
    ax.set_xlim(max(-0.5, x.min() - margin - 0.5), min(width - 0.5, x.max() + margin + 0.5))
    ax.set_ylim(min(height - 0.5, y.max() + margin + 0.5), max(-0.5, y.min() - margin - 0.5))


def _instance_key():
    return Line2D([0], [0], color=MASK_COLORS[0], linewidth=2.2, label="Predicted mask contours")


def plot_split_example(case, control):
    """Show annotations, predicted fragments and cell-score coverage profiles.

    Both profiles use percentage of annotated pixels above the model cutoff.
    Markers come from mask transitions alone. The dotted position on the
    control indicates the same fractional location along its long axis.
    """
    if case.outcome != "split" or control.outcome != "correct":
        raise ValueError("Provide a verified split case and a correct control")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained",
                             gridspec_kw={"height_ratios": [2.4, 1.15]})
    for col, (run, name, color) in enumerate((
        (case, "Split cell", SPLIT_COLOR),
        (control, "Matched correct cell", CONTROL_COLOR),
    )):
        target = run.crop.labels == run.true_id
        img = _gray(run.crop.image)
        vmin, vmax = _display_limits([img])
        view = axes[0, col]
        view.imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
        _overlay_masks(view, run.prediction.masks, target)
        _outline(view, target, color=TARGET, linestyle="dashed")
        _focus(view, target)
        view.set_title(name, loc="left", fontweight="bold")
        view.axis("off")

        profile = run.profile
        axis = axes[1, col]
        axis.plot(profile["position"], 100 * profile["active_fraction"],
                  color=color, marker="o", markersize=3, linewidth=1.8)
        for position in case.split_positions:
            axis.axvline(position, color=SPLIT_COLOR, linestyle="--" if col == 0 else ":",
                         linewidth=1.1, alpha=0.8)
        axis.set(xlim=(0, 1), ylim=(-3, 103), xticks=[0, .25, .5, .75, 1],
                 yticks=[0, 50, 100], xlabel="Position along cell length")
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.yaxis.set_major_formatter(PercentFormatter(100))
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", alpha=0.22)
    axes[1, 0].set_ylabel("Annotated pixels\nabove cell-score cutoff")
    if len(case.split_positions):
        axes[1, 0].legend(handles=[
            Line2D([0], [0], color=SPLIT_COLOR, linestyle="--", label="Mask break")
        ], frameon=False, loc="lower left", fontsize=8)
    axes[0, 1].legend(handles=[
        Line2D([0], [0], color=TARGET, linestyle="--", label="Annotated cell"),
        _instance_key(),
    ], loc="upper right", facecolor="#21282C", edgecolor="none", labelcolor="white", fontsize=8)
    fig.suptitle("Does the cell score drop where an elongated cell splits?",
                 fontsize=16, fontweight="bold")
    return fig


def plot_split_summary(paired_summaries):
    """Show signed coverage changes for each matched pair.

    Coverage change is coverage near the split position minus coverage
    elsewhere. The control uses corresponding positions along its long axis.
    """
    values = []
    skipped = 0
    for table in paired_summaries:
        pair = table.set_index("outcome").loc[["split", "correct"]]
        change = (pair["active_near_split_positions"] - pair["active_elsewhere"]).to_numpy()
        if np.isfinite(change).all():
            values.append(100 * change)
        else:
            skipped += 1
    if not values:
        raise ValueError("No complete split/control activity summaries to plot")
    values = np.asarray(values)
    fig, ax = plt.subplots(figsize=(7.1, 4.7), layout="constrained")
    for split, control in values:
        ax.plot([0, 1], [split, control], color="#8997A1", alpha=0.55, linewidth=1)
    for x, color in enumerate((SPLIT_COLOR, CONTROL_COLOR)):
        ax.scatter(np.full(len(values), x), values[:, x], color=color, alpha=0.75, s=28)
        ax.scatter(x, np.median(values[:, x]), color=color, edgecolor="#17232A", marker="D",
                   s=80, linewidth=0.9, zorder=4)
    ax.axhline(0, color="#58636A", linestyle=":", linewidth=1)
    ax.set(xlim=(-0.4, 1.4), xticks=[0, 1], xticklabels=["Split cells", "Matched correct cells"],
           ylabel="Coverage near break minus elsewhere\n(percentage points)")
    count = len(values)
    pair_label = "pair" if count == 1 else "pairs"
    ax.set_title(f"Coverage change in {count} matched {pair_label}", loc="left", fontweight="bold")
    ax.legend(handles=[Line2D([0], [0], linestyle="None", marker="D", color="#45525D",
                              label="Group median")], frameon=False, loc="best")
    if skipped:
        ax.text(1, -0.15, f"{skipped} pair(s) with incomplete windows omitted",
                transform=ax.transAxes, ha="right", fontsize=9, color="#58636A")
    ax.spines[["right", "top"]].set_visible(False)
    return fig


def plot_neighbor_example(run):
    """Show the three aligned crops with annotation, prediction and edit contours."""
    images = [_gray(run.images[name]) for name in ARMS]
    vmin, vmax = _display_limits(images[:1])
    target = run.crop.labels == run.target_id
    neighbor = run.crop.labels == run.neighbor_id
    focus = target | neighbor
    for footprint in run.edit_weights.values():
        focus |= footprint > 0

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.5), layout="constrained")
    for ax, (name, title), img in zip(axes, ARMS.items(), images):
        ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
        _overlay_masks(ax, run.predictions[name].masks, target | neighbor)
        _outline(ax, target, color=TARGET, linestyle="dashed")
        _outline(ax, neighbor, color=NEIGHBOR, linestyle="dashed")
        if name in run.edit_weights:
            _outline(ax, run.edit_weights[name] > 0, color=EDIT, linestyle="dotted")
        _focus(ax, focus)
        outcome, color = OUTCOMES[run.outcomes[name]]
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.text(0.5, -0.02, outcome, color=color, transform=ax.transAxes, ha="center",
                va="top", fontsize=11, fontweight="bold")
        ax.axis("off")

    fig.suptitle("Does blurring the neighbor change which pixels share a mask?",
                 fontsize=15, fontweight="bold")
    fig.legend(handles=[
        Line2D([0], [0], color="#337682", linestyle="--", label="Target annotation"),
        Line2D([0], [0], color="#956324", linestyle="--", label="Neighbor annotation"),
        _instance_key(),
        Line2D([0], [0], color="#974884", linestyle=":", label="Blurred region"),
    ], loc="outside lower center", ncols=4, frameon=False, fontsize=9)
    return fig


def plot_neighbor_summary(runs):
    """Count complete three-arm comparisons by initial merge/separation status.

    Accept NeighborRun objects or their outcome dictionaries. Pass dictionaries
    when collecting a cohort without keeping all image arrays in memory.
    """
    groups = {"merged": [], "separate": []}
    for item in runs:
        outcomes = item if isinstance(item, dict) else item.outcomes
        if set(outcomes) != set(ARMS) or any(value not in OUTCOMES for value in outcomes.values()):
            raise ValueError("Every pair must have a valid outcome for all three arms")
        initial = outcomes["original"]
        if initial not in groups:
            raise ValueError("Expected an originally merged or separate pair")
        groups[initial].append(outcomes)
    present = {key: items for key, items in groups.items() if items}
    if not present:
        raise ValueError("No completed neighbor experiments to plot")

    fig, panes = plt.subplots(1, len(present), figsize=(5.4 * len(present), 4.6),
                              squeeze=False, layout="constrained")
    for ax, (initial, items) in zip(panes[0], present.items()):
        arm_names = list(ARMS)[1:]
        counts = [Counter(item[name] for item in items) for name in arm_names]
        bottom = np.zeros(len(arm_names), dtype=int)
        for key, (label, color) in OUTCOMES.items():
            n = np.asarray([count[key] for count in counts])
            bars = ax.bar(range(len(arm_names)), n, bottom=bottom, color=color, width=0.65)
            ax.bar_label(bars, labels=[str(value) if value else "" for value in n],
                         label_type="center", color="white", fontsize=10)
            bottom += n
        ax.set(xticks=[0, 1], xticklabels=["Neighbor blurred", "Background blurred"],
               ylim=(0, len(items) * 1.07), ylabel="Number of cell pairs")
        ax.yaxis.get_major_locator().set_params(integer=True)
        status = "Originally merged" if initial == "merged" else "Originally separate"
        ax.set_title(f"{status} (n = {len(items)})", loc="left", fontweight="bold")
        ax.spines[["right", "top"]].set_visible(False)
    fig.legend(handles=[Patch(color=color, label=label) for label, color in OUTCOMES.values()],
               loc="outside lower center", ncols=4 if len(present) == 2 else 2,
               frameon=False, fontsize=9)
    return fig
