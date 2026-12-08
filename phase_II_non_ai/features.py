import numpy as np
import pandas as pd

from common import BLOCKS, PHASE1, cell_vector, crop, get_activations, load_annotation, load_image

N_PER_GROUP = 500
SEED = 0


def sample_cells():
    """
    Sample 500 cells from glioma found, glioma missed and official test from the outcomes
    of phase 1. 
    """
    objects = pd.read_parquet(PHASE1 / "objects.parquet")
    cells = objects[(objects.kind == "gt") & ~objects.touches_border & ~objects.below_min_size]

    groups = {
        "glioma found": (cells.dataset == "glioma") & (cells.outcome == "correct"),
        "glioma missed": (cells.dataset == "glioma") & (cells.outcome == "missed"),
        "official test": (cells.dataset == "official_test") & (cells.outcome == "correct"),
    }
    parts = []
    for name, selected in groups.items():
        part = cells[selected].sample(N_PER_GROUP, random_state=SEED)
        parts.append(part.assign(group=name))
    cells = pd.concat(parts, ignore_index=True)
    return cells[["image_id", "dataset", "label", "group", "cy", "cx", "area"]]


def extract_features(net, cells, blocks=BLOCKS, batch_size=8):
    """
    Extract features from the specified blocks of the model for each cell in cells.
    """
    manifest = pd.read_parquet(PHASE1 / "manifest.parquet").set_index("image_id")
    features = {b: np.zeros((len(cells), 1024), np.float32) for b in blocks}

    for image_id, rows in cells.groupby("image_id"):
        img = load_image(manifest.loc[image_id, "image_path"])
        annotation = load_annotation(image_id)
        windows = [crop(img, r.cy, r.cx) for r in rows.itertuples()]
        masks = [crop(annotation, r.cy, r.cx) == r.label for r in rows.itertuples()]

        for start in range(0, len(rows), batch_size):
            acts = get_activations(net, windows[start:start + batch_size], blocks)
            for b in blocks:
                for k, act in enumerate(acts[b]):
                    features[b][rows.index[start + k]] = cell_vector(act, masks[start + k]).numpy()
    return features
