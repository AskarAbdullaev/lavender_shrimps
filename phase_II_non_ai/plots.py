import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import normalize

from common import PATCH, PHASE1, crop, get_activations, load_annotation, load_image

COLORS = {"official test": "#5b7fa8", "glioma found": "#1f9e6a", "glioma missed": "#e0a000"}
SEED = 0


def plot_umap(cells, features):
    # unit length vectors + PCA first, then UMAP with cosine distance
    x = PCA(50, random_state=SEED).fit_transform(normalize(features))
    xy = umap.UMAP(n_neighbors=15, min_dist=0.2, metric="cosine", random_state=SEED).fit_transform(x)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for group, color in COLORS.items():
        s = (cells.group == group).to_numpy()
        ax.scatter(xy[s, 0], xy[s, 1], s=8, c=color, alpha=0.8, linewidths=0, label=f"{group} ({s.sum()})")
    ax.set(xticks=[], yticks=[], title="Learned features of each cell (last block, UMAP)")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def probe_scores(cells, x):
    """Linear probe: a logistic regression that predicts found vs. missed for the glioma cells.
    """
    glioma = (cells.group != "official test").to_numpy()
    y = (cells.group[glioma] == "glioma missed").to_numpy()
    probe = LogisticRegression(C=0.1, max_iter=3000)
    p = cross_val_predict(probe, x[glioma], y, groups=cells.image_id[glioma], cv=GroupKFold(5), method="predict_proba")
    return y, p[:, 1]


def plot_probe(cells, features):
    """ROC AUC of the linear probe for each block 
    """
    auc = [roc_auc_score(*probe_scores(cells, features[b])) for b in features]

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(list(features), auc, marker="o", color="#1f9e6a")
    for i, (b, a) in enumerate(zip(features, auc)):
        offset = 8 if i % 2 == 0 else -14  
        ax.annotate(f"{a:.2f}", (b, a), textcoords="offset points", xytext=(0, offset), ha="center", fontsize=8)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    ax.set(xlabel="transformer block", ylabel="ROC AUC", ylim=(0.4, 1.0),
           xticks=list(features), title="Can the features distinguish found from missed glioma cells?")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_pca_maps(net, cells, blocks=(0, 3, 6, 12, 18, 24)):
    """The patch vectors around each cell, reduced to 3 numbers with PCA and shown as RGB colours.
    """
    manifest = pd.read_parquet(PHASE1 / "manifest.parquet").set_index("image_id")
    windows, masks = [], []
    for c in cells.itertuples():
        windows.append(crop(load_image(manifest.loc[c.image_id, "image_path"]), c.cy, c.cx))
        masks.append(crop(load_annotation(c.image_id), c.cy, c.cx) == c.label)
    acts = get_activations(net, windows, blocks)

    colors = {}
    for b in blocks:
        x = acts[b].numpy().reshape(-1, 1024)
        z = PCA(3, random_state=SEED).fit_transform(x)
        low, high = np.percentile(z, [1, 99], axis=0)
        z = np.clip((z - low) / (high - low), 0, 1)
        colors[b] = z.reshape(len(cells), 32, 32, 3)

    fig, axes = plt.subplots(len(cells), len(blocks) + 1, figsize=(2 * (len(blocks) + 1), 2.1 * len(cells)),
                             layout="constrained")
    for row, c in enumerate(cells.itertuples()):
        mask = masks[row]
        y0, y1, x0, x1 = around(mask)
        axes[row, 0].imshow(windows[row].mean(-1)[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=1)
        axes[row, 0].set_ylabel(f"{c.group}", fontsize=8)
        for col, b in enumerate(blocks, start=1):
            rgb = np.kron(colors[b][row], np.ones((PATCH, PATCH, 1)))  # back to pixel resolution
            axes[row, col].imshow(rgb[y0:y1, x0:x1])
            if row == 0:
                axes[row, col].set_title("patch embedding" if b == 0 else f"block {b}", fontsize=9)
        for ax in axes[row]:
            ax.contour(mask[y0:y1, x0:x1], levels=[0.5], colors="white", linewidths=0.8)
            ax.set(xticks=[], yticks=[])
    axes[0, 0].set_title("image", fontsize=9)
    return fig


def typical_pairs(cells, features, n=3):
    """A found and a missed glioma cell from the same image, for n images.
    It takes the most typical cells, i.e. the ones whose feature vector is closest to the mean of all glioma cells.
    This is done to not cherrypick outliers, but show typical cells.
    """
    features = normalize(features)
    cells = cells.copy()
    for group in ["glioma found", "glioma missed"]:
        s = (cells.group == group).to_numpy()
        center = normalize(features[s].mean(0, keepdims=True))[0]
        cells.loc[s, "typical"] = features[s] @ center

    glioma = cells[cells.group.isin(["glioma found", "glioma missed"])]
    best = glioma.sort_values("typical", ascending=False).drop_duplicates(["image_id", "group"])
    best = best.groupby("image_id").filter(lambda rows: len(rows) == 2)
    images = best.groupby("image_id").typical.sum().nlargest(n).index
    return best[best.image_id.isin(images)].sort_values(["image_id", "group"])


def around(mask):
    """Bounding box of the cell plus one cell diameter on each side."""
    ys, xs = np.nonzero(mask)
    pad = int(np.sqrt(mask.sum()))
    size = mask.shape[0]
    return max(ys.min() - pad, 0), min(ys.max() + pad + 1, size), max(xs.min() - pad, 0), min(xs.max() + pad + 1, size)

