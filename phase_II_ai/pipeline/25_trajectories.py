"""The same glioma cell at five input scales: does its representation move to where found cells live?

The model and the cell stay fixed; only the assumed diameter changes (native, 60, 80, 100 px, so the
image is shrunk by 30/diameter). For every layer:

  p_found   a probe trained on the other three datasets (found vs missed, base run) applied to glioma
            cells at each scale: does the representation look like that of a found cell?
  knn_found share of a cell's 15 nearest reference cells (other datasets) that were found

and per selected layer a joint UMAP of reference cells plus glioma cells at all scales, so each
glioma cell becomes a path of four points.

Outputs in out/traj/: scores.parquet, umap_<layer>.parquet
"""
import numpy as np
import pandas as pd
import umap
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common2 import LAYERS, OUT, RUNS, p1_run_dir

SEED = 0
SCALE = {"base": "native", "glioma_d60": "d60", "glioma_d80": "d80", "glioma_d100": "d100", "glioma_d120": "d120"}
UMAP_LAYERS = ["b04", "b12", "b24"]
N_TRAJ = 1500            # glioma cells drawn as paths
N_REF = 1500             # reference cells per other dataset in the joint UMAP


def load(run):
    cells = pd.read_parquet(OUT / "emb" / run / "cells.parquet")
    obj = pd.read_parquet(p1_run_dir(run) / "objects.parquet")
    obj = obj[obj.kind == "gt"][["image_id", "label", "outcome"]]
    c = cells.merge(obj, on=["image_id", "label"], how="left")
    c["row"] = np.arange(len(c))
    c["run"] = run
    return c


def main():
    dest = OUT / "traj"
    dest.mkdir(parents=True, exist_ok=True)
    runs = {r: load(r) for r in RUNS}
    base = runs["base"]
    ref = base[(base.dataset != "glioma") & base.outcome.isin(["correct", "missed"])]
    gl_keys = base[base.dataset == "glioma"][["image_id", "label"]]
    # Cells present in all runs, in one fixed order
    for r in RUNS:
        gl_keys = gl_keys.merge(runs[r][["image_id", "label"]], on=["image_id", "label"])
    rng = np.random.default_rng(SEED)
    traj_keys = gl_keys.iloc[rng.choice(len(gl_keys), min(N_TRAJ, len(gl_keys)), replace=False)]
    ref_u = ref.groupby("dataset", group_keys=False).sample(n=N_REF, random_state=SEED, replace=False) \
        if (ref.groupby("dataset").size() >= N_REF).all() else ref.sample(min(len(ref), 3 * N_REF), random_state=SEED)

    score_rows = []
    for k in LAYERS:
        mats = {r: np.load(OUT / "emb" / r / f"{k}.npy", mmap_mode="r") for r in RUNS}
        Xref = np.asarray(mats["base"][ref.row.to_numpy()], np.float32)
        yref = (ref.outcome == "correct").to_numpy(int)
        clf = make_pipeline(StandardScaler(), PCA(n_components=64, random_state=SEED),
                            LogisticRegression(max_iter=3000, class_weight="balanced")).fit(Xref, yref)
        sc = make_pipeline(StandardScaler(), PCA(n_components=50, random_state=SEED)).fit(Xref)
        nn = NearestNeighbors(n_neighbors=15, metric="cosine").fit(sc.transform(Xref))
        for r, c in runs.items():
            g = c[c.dataset == "glioma"].merge(gl_keys, on=["image_id", "label"])
            X = np.asarray(mats[r][g.row.to_numpy()], np.float32)
            p = clf.predict_proba(X)[:, 1]
            idx = nn.kneighbors(sc.transform(X), return_distance=False)
            score_rows.append(pd.DataFrame(dict(layer=k, scale=SCALE[r], image_id=g.image_id, label=g.label,
                                                outcome=g.outcome, p_found=p, knn_found=yref[idx].mean(1))))
        print("scores", k, flush=True)

        if k in UMAP_LAYERS:
            parts = [pd.DataFrame(dict(kind="reference", dataset=ref_u.dataset.to_numpy(), image_id=ref_u.image_id.to_numpy(),
                                       label=ref_u.label.to_numpy(), scale="native", outcome=ref_u.outcome.to_numpy()))]
            Xs = [np.asarray(mats["base"][ref_u.row.to_numpy()], np.float32)]
            for r, c in runs.items():
                g = traj_keys.merge(c, on=["image_id", "label"], how="left")
                parts.append(pd.DataFrame(dict(kind="glioma", dataset="glioma", image_id=g.image_id, label=g.label,
                                               scale=SCALE[r], outcome=g.outcome)))
                Xs.append(np.asarray(mats[r][g.row.to_numpy()], np.float32))
            X = np.concatenate(Xs)
            Z = PCA(n_components=50, random_state=SEED).fit_transform(StandardScaler().fit_transform(X))
            e = umap.UMAP(n_neighbors=30, min_dist=0.2, metric="cosine", random_state=SEED).fit_transform(Z)
            u = pd.concat(parts, ignore_index=True)
            u["x"], u["y"] = e[:, 0], e[:, 1]
            u.to_parquet(dest / f"umap_{k}.parquet")
            print("umap", k, flush=True)

    s = pd.concat(score_rows, ignore_index=True)
    s.to_parquet(dest / "scores.parquet")
    pd.set_option("display.width", 200)
    print(s.pivot_table(index=["layer"], columns=["scale"], values="p_found", aggfunc="mean").round(3))
    print(s[s.layer == "b24"].pivot_table(index="outcome", columns="scale", values="p_found", aggfunc="mean").round(3))


if __name__ == "__main__":
    main()
