"""Which channels of the encoder separate failed from found cells, and what do they respond to?

For each layer in CH_LAYERS and each failure contrast (within one dataset), every channel gets an
effect size (Cohen's d, failure minus found). The strongest channels are then described three ways:
  - the mean activation of every (dataset, outcome) group, z-scored per channel (heatmap rows)
  - Spearman correlation with the Phase I input features (what the channel tracks)
  - the cells that activate it most, with the channel's token map over the cell (gallery)

Outputs in out/channels/: effects.parquet, heat_<layer>.json, gallery/<layer>_<channel>.npz
"""
import importlib
import json

import numpy as np
import pandas as pd
import torch
from cellpose import io, models
from scipy.stats import spearmanr

from common2 import BLOCK_OUT, DATA, LAYERS, MODEL, OUT, P1_OUT

attr = importlib.import_module("40_attribution")
lay = importlib.import_module("20_layers")

CH_LAYERS = ["b12", "b24"]
TOP_PER_CONTRAST = 4
TOP_CELLS = 6
FEATS = ["diameter", "aspect_ratio", "solidity", "touching_frac", "gap_rel", "contrast", "edge_strength", "internal_std"]


def cohens_d(a, b):
    s = np.sqrt((a.var(0) * (len(a) - 1) + b.var(0) * (len(b) - 1)) / (len(a) + len(b) - 2)) + 1e-6
    return (a.mean(0) - b.mean(0)) / s


def main():
    dest = OUT / "channels"
    (dest / "gallery").mkdir(parents=True, exist_ok=True)
    c = lay.load_cells()
    key = (c.dataset + "|" + c.outcome).to_numpy()
    eff_rows, picks = [], {k: [] for k in CH_LAYERS}
    for k in CH_LAYERS:
        X = np.load(OUT / "emb" / "base" / f"{k}.npy").astype(np.float32)
        for name, use, y in lay.contrasts(c):
            u, yy = use.to_numpy(), y.to_numpy()
            fail, ok = X[u & yy], X[u & ~yy]
            if len(fail) < 20 or len(ok) < 20:
                continue
            d = cohens_d(fail, ok)
            order = np.argsort(-np.abs(d))
            for rank, ch in enumerate(order[:20]):
                eff_rows.append(dict(layer=k, contrast=name, channel=int(ch), d=float(d[ch]), rank=rank))
            picks[k] += [int(ch) for ch in order[:TOP_PER_CONTRAST]]
        chans = list(dict.fromkeys(picks[k]))
        Z = (X[:, chans] - X[:, chans].mean(0)) / (X[:, chans].std(0) + 1e-6)
        G = pd.DataFrame(Z, columns=chans).groupby(key).mean()
        corr = {ch: {f: float(spearmanr(X[:, ch], c[f], nan_policy="omit").statistic) for f in FEATS} for ch in chans}
        (dest / f"heat_{k}.json").write_text(json.dumps(dict(
            channels=chans, groups=list(G.index), z=G.to_numpy().round(3).tolist(), feature_corr=corr,
            n={g: int((key == g).sum()) for g in G.index})))
        print(k, "channels", chans, flush=True)
        picks[k] = [(ch, c.iloc[np.argsort(-X[:, ch])[:TOP_CELLS * 3]]) for ch in chans]   # spares: some cells vanish when resized
    pd.DataFrame(eff_rows).to_parquet(dest / "effects.parquet")

    # Gallery: token map of each picked channel over its top cells
    model = models.CellposeModel(gpu=True, pretrained_model=MODEL)
    rec = attr.TileRecorder(model.net)
    blk = {v: i for i, v in BLOCK_OUT.items()}
    store = {}
    for k in CH_LAYERS:
        model.net.encoder.blocks[blk[k]].register_forward_hook(
            lambda m, a, out, k=k: store.setdefault(k, []).append(out.detach().float().cpu()))
    man = pd.read_parquet(P1_OUT / "manifest.parquet").set_index("image_id")
    for k in CH_LAYERS:
        for ch, top in picks[k]:
            imgs, maps, owns = [], [], []
            used = []
            for cell in top.itertuples():
                if len(used) == TOP_CELLS:
                    break
                img = io.imread(str(DATA / man.loc[cell.image_id].image_path))
                gt = np.load(P1_OUT / "gt" / f"{cell.image_id}.npz")["gt"].astype(np.int64)
                store.clear()
                with torch.no_grad():
                    tiles = rec.run(model, img, None)
                full = rec.labels_padded(gt)
                if not (full == cell.label).any():
                    continue
                t, _ = attr.best_tile(rec, full, cell.label)
                ys, xs = rec.ysub[t], rec.xsub[t]
                lab = full[ys[0]:ys[1], xs[0]:xs[1]]
                own = lab == cell.label
                if own.sum() < 4:
                    continue
                tok = torch.cat(store[k])[t, :, :, ch].numpy()                    # 32 x 32
                amap = np.kron(tok, np.ones((8, 8)))
                yy, xx = np.nonzero(own)
                diam = np.sqrt(4 * own.sum() / np.pi)
                pad = int(np.ceil(diam))
                box = (max(yy.min() - pad, 0), min(yy.max() + pad + 1, 256), max(xx.min() - pad, 0), min(xx.max() + pad + 1, 256))
                imgs.append(attr.crop_resize(tiles[t].max(0).values.numpy(), box))
                maps.append(attr.crop_resize(amap, box))
                owns.append(attr.crop_resize(own, box) > 0.5)
                used.append(cell.Index)
            top = top.loc[used]
            np.savez_compressed(dest / "gallery" / f"{k}_{ch}.npz", img=np.array(imgs, np.float16),
                                act=np.array(maps, np.float16), own=np.array(owns),
                                keys=np.array([f"{a}__{b}" for a, b in zip(top.image_id, top.label)]),
                                outcome=top.outcome.to_numpy().astype(str), dataset=top.dataset.to_numpy().astype(str))
            print("gallery", k, ch, flush=True)


if __name__ == "__main__":
    main()
