"""Turn the analysis outputs into the page's data: a few JSON files and PNG sprite sheets.

Outputs in page/data/: layers.json, channels.json, rescale.json (each also as .js) and gal_<layer>.png,
plus page/standalone.html with all of them inline.
"""
import json
import sys

import numpy as np
import pandas as pd
from matplotlib import colormaps
from PIL import Image
from scipy import ndimage as ndi

from common2 import LAYERS, OUT, P1_OUT, PAGE, RUNS, p1_run_dir

D = PAGE / "data"
TILE = 64
DIV = colormaps["RdBu_r"]
SEQ = colormaps["magma"]


def r(x, n=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def norm_xy(df, xc, yc):
    """Scale a 2-D map into 0..1000 integers, keeping the aspect ratio."""
    x, y = df[xc].to_numpy(), df[yc].to_numpy()
    s = max(np.ptp(x), np.ptp(y)) or 1
    return ((x - x.min()) / s * 1000).round().astype(int).tolist(), ((y - y.min()) / s * 1000).round().astype(int).tolist()


def outline(mask):
    return mask & ~ndi.binary_erosion(mask)


def gray_rgb(v):
    v = np.clip((v - np.percentile(v, 1)) / (np.ptp(v) + 1e-6), 0, 1)
    return np.repeat((v * 255)[..., None], 3, -1)


def attr_rgb(a, scale):
    return DIV(np.clip(0.5 + 0.5 * a / scale, 0, 1))[..., :3] * 255


def paint(rgb, own, others):
    rgb = rgb.copy()
    rgb[outline(others)] = (120, 200, 255)
    rgb[outline(own)] = (255, 220, 0)
    return rgb


def layers():
    d = OUT / "layers"
    p = pd.read_csv(d / "probes.csv")
    k = pd.read_csv(d / "knn.csv")
    u = pd.read_parquet(d / "umap.parquet")
    pts = dict(dataset=u.dataset.tolist(), outcome=u.outcome.tolist(), size=u.size_class.tolist(),
               touching=u.touching.astype(int).tolist(), diameter=u.diameter.round(1).tolist(), xy={})
    # Phase I input features of the same cells, for colouring the map
    f = pd.read_parquet(P1_OUT / "object_features.parquet")
    f = f[f.kind == "gt"][["image_id", "label", "aspect_ratio", "solidity", "contrast", "touching_frac"]]
    f = u[["image_id", "label"]].merge(f, on=["image_id", "label"], how="left")
    assert len(f) == len(u), "duplicate feature rows"
    ar = f.aspect_ratio.to_numpy()
    feats = dict(eccentricity=np.sqrt(np.clip(1 - 1 / ar ** 2, 0, 1)), solidity=f.solidity, contrast=f.contrast,
                 touching_frac=f.touching_frac)
    for name, v in feats.items():
        pts[name] = [r(x) for x in np.asarray(v, dtype=float)]
    for L in LAYERS:
        x, y = norm_xy(u, f"{L}_x", f"{L}_y")
        pts["xy"][L] = [x, y]
    return dict(layers=LAYERS, probes=p.round(4).to_dict("records"), knn=k.round(4).to_dict("records"),
                centroids=json.loads((d / "centroids.json").read_text()), points=pts)


def traj():
    d = OUT / "traj"
    s = pd.read_parquet(d / "scores.parquet")
    summ = (s.groupby(["layer", "scale", "outcome"]).agg(p_found=("p_found", "mean"), knn_found=("knn_found", "mean"),
                                                         n=("p_found", "size")).reset_index())
    maps = {}
    for f in sorted(d.glob("umap_*.parquet")):
        u = pd.read_parquet(f)
        x, y = norm_xy(u, "x", "y")
        maps[f.stem[5:]] = dict(kind=u.kind.tolist(), dataset=u.dataset.tolist(), scale=u.scale.tolist(),
                               outcome=u.outcome.fillna("?").tolist(),
                               cell=(u.image_id + "#" + u.label.astype(str)).tolist(), x=x, y=y)
    # Share found per scale, from Phase I outcomes, for the same cells
    found = s[s.layer == s.layer.iloc[0]].groupby("scale").outcome.apply(lambda o: float((o == "correct").mean()))
    # Outcome counts of all glioma cells at each scale (Phase I)
    counts = {}
    for run in RUNS:
        sc = "native" if run == "base" else run.split("_")[-1]
        o = pd.read_parquet(p1_run_dir(run) / "objects.parquet")
        counts[sc] = o[(o.kind == "gt") & (o.dataset == "glioma")].outcome.value_counts().astype(int).to_dict()
    return dict(summary=summ.round(4).to_dict("records"), maps=maps, found=found.round(4).to_dict(), counts=counts)


def attr():
    d = OUT / ("attr_smoke" if "--smoke" in sys.argv else "attr")   # --smoke: preview with the smoke-test cells
    c = pd.read_parquet(d / "cells.parquet")
    groups = list(dict.fromkeys(c.group))
    out = dict(groups=groups, radial_edges=[-0.5, -0.3, -0.15, 0, 0.15, 0.3, 0.5, 0.75, 1.0, 1.5], cells=[])
    for gi, g in enumerate(groups):
        cc = c[(c.group == g) & (c.technique == "IG")]
        rows = []
        for j, row in enumerate(cc.itertuples()):
            z = np.load(d / "maps" / f"{row.key}.npz")
            own, oth = z["own"], z["others"]
            ig, oc = z["ig"].astype(np.float32), z["occ"].astype(np.float32)
            panels = [paint(gray_rgb(z["img"].astype(np.float32)), own, oth),
                      paint(attr_rgb(ig, np.abs(ig).max() + 1e-9), own, oth),
                      paint(attr_rgb(oc, np.abs(oc).max() + 1e-9), own, oth)]
            rows.append(np.concatenate(panels, 1))
            oc_row = c[(c.key == row.key) & (c.technique == "Occlusion")].iloc[0]
            out["cells"].append(dict(
                key=row.key, g=gi, sprite=gi, row=j, dataset=row.dataset, outcome=row.outcome,
                diam=r(row.diameter_px, 1), f=r(row.f_x, 2), rho=r(row.spearman), jac=r(row.top20_jaccard),
                ig=[r(row.share_cell), r(row.share_neighbour), r(row.share_background)],
                oc=[r(oc_row.share_cell), r(oc_row.share_neighbour), r(oc_row.share_background)],
                ig_rad=[r(v) for v in row.radial], oc_rad=[r(v) for v in oc_row.radial]))
        Image.fromarray(np.concatenate(rows, 0).astype(np.uint8)).save(D / f"attr_{gi}.png", optimize=True)
    return out


def b24(show=10):
    """Example grid: per dataset and outcome, `show` cells as rows of input | block-24 map | cell probability."""
    d = OUT / "b24"
    c = pd.read_parquet(d / "cells.parquet")
    ds_order, oc_order = ["official_test", "breast", "glioma"], ["correct", "missed", "merged"]
    out = dict(datasets=ds_order, outcomes=oc_order, groups=[], cells=[])
    for ds in ds_order:
        for oc in oc_order:
            g = c[(c.dataset == ds) & (c.outcome == oc)].sort_values("order")
            if g.empty:
                continue
            gi = len(out["groups"])
            out["groups"].append(dict(dataset=ds, outcome=oc, n=len(g), own=r(g.share_cell.mean()), nb=r(g.share_neighbour.mean()),
                                      bg=r(g.share_background.mean()), prob=r(g.prob_cell.mean())))
            rows = []
            for j, row in enumerate(g.head(show).itertuples()):
                z = np.load(d / "crops" / f"{row.key}.npz")
                own, pred = z["own"], z["pred"]
                pe = np.zeros_like(own)                                     # predicted outlines, no wrap-around at the crop edge
                pe[1:] |= pred[1:] != pred[:-1]
                pe[:, 1:] |= pred[:, 1:] != pred[:, :-1]
                pe &= pred > 0

                def over(rgb):
                    rgb = rgb.copy()
                    rgb[pe] = (95, 180, 240)
                    rgb[outline(own)] = (255, 220, 0)
                    return rgb
                b = z["b24"].astype(np.float32)
                rows.append(np.concatenate([over(gray_rgb(z["img"].astype(np.float32))),
                                            over(attr_rgb(b, np.abs(b).max() + 1e-9)),
                                            over(np.repeat((np.clip(z["prob"].astype(np.float32), 0, 1) * 255)[..., None], 3, -1))], 1))
                out["cells"].append(dict(g=gi, row=j, diam=r(row.diameter_px, 1), iou=r(row.best_iou, 2), prob=r(row.prob_cell, 2),
                                         own=r(row.share_cell, 2), nb=r(row.share_neighbour, 2), bg=r(row.share_background, 2)))
            Image.fromarray(np.concatenate(rows, 0).astype(np.uint8)).save(D / f"b24_{gi}.png", optimize=True)
    return out


def rescale():
    """Outcome at native vs rescaled input, per dataset, scale and cell-size bin (from 27_rescale.py)."""
    s = pd.read_parquet(OUT / "rescale" / "summary.parquet")
    s["size"] = s["size"].astype(str)
    cols = ["dataset", "scale", "size", "n", "found_native", "found_scaled", "missed_native", "missed_scaled",
            "n_missed_native", "rescued_missed", "n_merged_native", "rescued_merged", "n_found_native", "lost_found"]
    return [{k: (r(v, 4) if isinstance(v, float) else v) for k, v in row.items()} for row in s[cols].to_dict("records")]


def within_corr(L, chans, feats):
    """Spearman correlation of each channel with the Phase I features, inside each dataset.

    The pooled correlation in heat_<L>.json mixes datasets: glioma cells are large and low-contrast,
    so a channel that only tells datasets apart looks like a 'contrast' or 'elongation' channel.
    Within one dataset that confound is gone."""
    from scipy.stats import spearmanr
    cells = pd.read_parquet(OUT / "emb" / "base" / "cells.parquet")[["image_id", "label"]].reset_index()
    o = pd.read_parquet(P1_OUT / "objects.parquet").query("kind == 'gt'")[["image_id", "label", "dataset"]]
    f = pd.read_parquet(P1_OUT / "object_features.parquet").query("kind == 'gt'").drop(columns=["kind"])
    c = cells.merge(o, on=["image_id", "label"]).merge(f, on=["image_id", "label"])
    X = np.load(OUT / "emb" / "base" / f"{L}.npy", mmap_mode="r")
    out = {}
    for ds, s in c.groupby("dataset"):
        Xs = np.asarray(X[s["index"].to_numpy()][:, chans], dtype=np.float32)
        for j, ch in enumerate(chans):
            out.setdefault(str(ch), {})[ds] = {k: r(spearmanr(Xs[:, j], s[k], nan_policy="omit").statistic) for k in feats}
    return out


def channels():
    d = OUT / "channels"
    out = {}
    for f in sorted(d.glob("heat_*.json")):
        L = f.stem[5:]
        h = json.loads(f.read_text())
        h["feature_corr_ds"] = within_corr(L, h["channels"], list(next(iter(h["feature_corr"].values()))))
        rows, meta = [], []
        for ch in h["channels"]:
            z = np.load(d / "gallery" / f"{L}_{ch}.npz")
            act = z["act"].astype(np.float32)
            lo, hi = np.percentile(act, [2, 98])
            cells = []
            for i in range(len(z["img"])):
                g = paint(gray_rgb(z["img"][i].astype(np.float32)), z["own"][i], np.zeros_like(z["own"][i]))
                a = SEQ(np.clip((act[i] - lo) / (hi - lo + 1e-6), 0, 1))[..., :3] * 255
                a = paint(a, z["own"][i], np.zeros_like(z["own"][i]))
                cells.append(np.concatenate([g, a], 0))
            rows.append(np.concatenate(cells, 1))
            meta.append(dict(channel=ch, outcome=z["outcome"].tolist(), dataset=z["dataset"].tolist()))
        Image.fromarray(np.concatenate(rows, 0).astype(np.uint8)).save(D / f"gal_{L}.png", optimize=True)
        eff = pd.read_parquet(d / "effects.parquet")
        eff = eff[(eff.layer == L) & eff.channel.isin(h["channels"])]
        out[L] = dict(**h, gallery=meta, effects=eff.round(3).to_dict("records"))
    return out


def standalone(datasets, images):
    """page/standalone.html: index.html with all data and images inline, so one downloaded file works."""
    import base64
    html = (PAGE / "index.html").read_text(encoding="utf-8")
    data = json.dumps(datasets, separators=(",", ":")).replace("</", "<\\/")   # keep "</script>" out of the data
    imgs = {n: "data:image/png;base64," + base64.b64encode((D / n).read_bytes()).decode() for n in images}
    inline = f"<script>window.PAGE_DATA={data};\nwindow.PAGE_IMG={json.dumps(imgs)};</script>\n"
    i = html.index("<script>")
    out = PAGE / "standalone.html"
    out.write_text(html[:i] + inline + html[i:], encoding="utf-8")
    print("standalone.html", f"{out.stat().st_size / 1e6:.1f} MB")


def main():
    D.mkdir(parents=True, exist_ok=True)
    built = {}
    # traj(), attr() and b24() still exist for the analyses, but their sections are no longer on the page
    # (glioma rescaling was already shown in Phase I)
    for name, fn in [("layers", layers), ("channels", channels), ("rescale", rescale)]:
        try:
            data = fn()
        except FileNotFoundError as e:
            print("skip", name, e)
            continue
        txt = json.dumps(data, separators=(",", ":"))
        (D / f"{name}.json").write_text(txt)
        # same data as a script, so index.html also works when opened from disk (file:// blocks fetch)
        (D / f"{name}.js").write_text(f"(window.PAGE_DATA=window.PAGE_DATA||{{}})[{json.dumps(name)}]={txt};\n")
        print(name, f"{(D / f'{name}.json').stat().st_size / 1e3:.0f} kB")
        built[name] = data
    standalone(built, [f"gal_{L}.png" for L in built.get("channels", {})])


if __name__ == "__main__":
    main()
