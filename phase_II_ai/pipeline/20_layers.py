"""Where along the encoder do the Phase I failure groups become different from correct cells?

For each layer: a linear probe (cross-validated, folds split by image group so no image is in both
train and test), kNN neighbourhood purity, and the cosine distance between group centroids. The
same probes on the Phase I input features (size, contrast, crowding, ...) give the baseline: if a
layer beats it, the model encodes more about failure than these simple properties do.

A shared UMAP sample per layer, Procrustes-aligned to the last block, feeds the page's layer slider.

Outputs in out/layers/: probes.csv, knn.csv, centroids.json, umap.parquet
"""
import json

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common2 import LAYERS, OUT, P1_OUT

INPUT_FEATURES = ["diameter", "aspect_ratio", "solidity", "touching_frac", "gap_rel", "border_dist",
                  "contrast", "edge_strength", "internal_std"]
SEED = 0
UMAP_PER_CELL_GROUP = 400   # cells per (dataset, outcome) in the shared UMAP sample


def load_cells():
    """Embedding index joined with the Phase I outcome and input features of each annotated cell."""
    cells = pd.read_parquet(OUT / "emb" / "base" / "cells.parquet")
    obj = pd.read_parquet(P1_OUT / "objects.parquet")
    obj = obj[obj.kind == "gt"][["image_id", "label", "outcome", "group", "touches_border", "best_iou"]]
    feat = pd.read_parquet(P1_OUT / "object_features.parquet")
    feat = feat[feat.kind == "gt"].drop(columns="kind")
    c = cells.merge(obj, on=["image_id", "label"], how="left").merge(feat, on=["image_id", "label"], how="left")
    assert c.outcome.notna().all(), "cells without a Phase I outcome"
    c["row"] = np.arange(len(c))
    # Size class within each dataset (lower / upper third of annotated diameters)
    q = c.groupby("dataset").diameter.transform(lambda s: pd.qcut(s, 3, labels=["small", "mid", "large"]))
    c["size_class"] = q.astype(str)
    c["touching"] = c.touching_frac > 0
    return c


def contrasts(c):
    """Binary questions asked at every layer: (name, mask of cells used, label 1 = failure)."""
    out = []
    for ds in ["official_test", "breast", "flow", "glioma"]:
        d = c.dataset == ds
        out.append((f"{ds}: missed vs correct", d & c.outcome.isin(["missed", "correct"]), c.outcome == "missed"))
        t = d & c.touching
        out.append((f"{ds}: merged vs correct (touching cells)", t & c.outcome.isin(["merged", "correct"]),
                    c.outcome == "merged"))
    sm = (c.dataset == "official_test") & (c.size_class == "small")
    out.append(("official_test small: missed vs correct", sm & c.outcome.isin(["missed", "correct"]), c.outcome == "missed"))
    return out


def probe(X, y, groups):
    """Mean balanced accuracy and AUC of a logistic probe over 5 image-grouped folds."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    ba, auc = [], []
    for tr, te in cv.split(X, y, groups):
        clf = make_pipeline(StandardScaler(), PCA(n_components=min(64, X.shape[1]), random_state=SEED),
                            LogisticRegression(max_iter=3000, class_weight="balanced"))
        if X.shape[1] <= 16:   # input features: no PCA
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        ba.append(balanced_accuracy_score(y[te], p > 0.5))
        auc.append(roc_auc_score(y[te], p))
    return float(np.mean(ba)), float(np.mean(auc)), float(np.std(auc))


def knn_purity(Z, labels, k=15):
    """Share of a cell's k nearest neighbours (cosine, PCA-50) that have its outcome, per outcome."""
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(Z)
    idx = nn.kneighbors(Z, return_distance=False)[:, 1:]
    same = (labels[idx] == labels[:, None]).mean(1)
    return pd.Series(same).groupby(labels).mean()


def main():
    dest = OUT / "layers"
    dest.mkdir(parents=True, exist_ok=True)
    c = load_cells()
    print(pd.crosstab(c.dataset, c.outcome))
    mats = {k: np.load(OUT / "emb" / "base" / f"{k}.npy", mmap_mode="r") for k in LAYERS}

    # 1) Probes per contrast and layer, plus the input-feature baseline
    rows = []
    for name, use, y in contrasts(c):
        s = c[use]
        yy = y[use].to_numpy(int)
        if yy.sum() < 20 or (1 - yy).sum() < 20 or s.group.nunique() < 5:
            print("skip", name, "n_fail", yy.sum(), "n_ok", (1 - yy).sum())
            continue
        Xin = s[INPUT_FEATURES].fillna(s[INPUT_FEATURES].median()).to_numpy(float)
        ba, auc, sd = probe(Xin, yy, s.group.to_numpy())
        rows.append(dict(contrast=name, layer="input features", depth=-1, n_fail=int(yy.sum()), n_ok=int((1 - yy).sum()),
                         bal_acc=ba, auc=auc, auc_sd=sd))
        for i, k in enumerate(LAYERS):
            X = np.asarray(mats[k][s.row.to_numpy()], np.float32)
            ba, auc, sd = probe(X, yy, s.group.to_numpy())
            rows.append(dict(contrast=name, layer=k, depth=i, n_fail=int(yy.sum()), n_ok=int((1 - yy).sum()),
                             bal_acc=ba, auc=auc, auc_sd=sd))
        print(name, " ".join(f"{r['layer']}={r['auc']:.2f}" for r in rows if r["contrast"] == name), flush=True)
    pd.DataFrame(rows).to_csv(dest / "probes.csv", index=False)

    # 2) Shared sample for kNN purity, centroids and UMAP
    sh = c.sample(frac=1, random_state=SEED)
    sample = sh[sh.groupby(["dataset", "outcome"]).cumcount() < UMAP_PER_CELL_GROUP].sort_values("row")
    key = (sample.dataset + "|" + sample.outcome).to_numpy()
    knn_rows, cents, embs = [], {}, {}
    import umap
    for k in LAYERS:
        X = np.asarray(mats[k][sample.row.to_numpy()], np.float32)
        Z = PCA(n_components=50, random_state=SEED).fit_transform(StandardScaler().fit_transform(X))
        for ds in sample.dataset.unique():
            m = (sample.dataset == ds).to_numpy()
            pur = knn_purity(Z[m], sample.outcome.to_numpy()[m])
            for o, v in pur.items():
                base = (sample.outcome.to_numpy()[m] == o).mean()
                knn_rows.append(dict(layer=k, dataset=ds, outcome=o, purity=v, chance=base))
        G = pd.DataFrame(X).groupby(key).mean()
        Gn = G.to_numpy() / np.linalg.norm(G.to_numpy(), axis=1, keepdims=True)
        cents[k] = dict(groups=list(G.index), dist=(1 - Gn @ Gn.T).round(4).tolist())
        embs[k] = umap.UMAP(n_neighbors=30, min_dist=0.2, metric="cosine", random_state=SEED).fit_transform(Z)
        print("umap", k, flush=True)
    pd.DataFrame(knn_rows).to_csv(dest / "knn.csv", index=False)
    (dest / "centroids.json").write_text(json.dumps(cents))

    # Align every layer's map to the last block so the slider moves points, not the whole picture
    ref = embs["b24"] - embs["b24"].mean(0)
    ref /= np.linalg.norm(ref)
    u = sample[["image_id", "label", "dataset", "outcome", "size_class", "touching", "diameter"]].copy()
    for k, e in embs.items():
        e = e - e.mean(0)
        e /= np.linalg.norm(e)
        R, _ = orthogonal_procrustes(e, ref)
        e = e @ R
        u[f"{k}_x"], u[f"{k}_y"] = e[:, 0], e[:, 1]
    u.to_parquet(dest / "umap.parquet")
    print("done")


if __name__ == "__main__":
    main()
