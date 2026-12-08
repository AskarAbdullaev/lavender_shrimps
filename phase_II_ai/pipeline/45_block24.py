"""Block-24 examples: where, at the last encoder block, the model's evidence for "this is a cell" sits,
for random cells of each dataset and outcome, next to what the model actually predicted.

For each cell, on the exact 256 px tile Cellpose fed the network (as in 40_attribution.py):
  gradient x activation at the output of block 24 (32 x 32 tokens of 8 x 8 px), summed over the
  1,024 channels, for the same target f(x) = mean cell probability over the annotated cell;
  the network's cell probability (sigmoid of the cellprob output);
  the Phase I predicted masks, mapped into the tile like the annotations.
Shares of |grad x act| on the own cell, neighbouring cells and background are computed inside the
cell's box grown by one diameter, as for the pixel attributions.

    python 45_block24.py --per-group 40      # the page shows the first 10 of each group

Outputs in out/b24/: cells.parquet and crops/<key>.npz
"""
import argparse
import importlib
import time

import cv2
import numpy as np
import pandas as pd
import torch
from cellpose import io, models
from scipy import ndimage as ndi

from common2 import BSIZE, DATA, MODEL, OUT, P1_OUT, PS

attr = importlib.import_module("40_attribution")
DEVICE = torch.device("cuda")
CROP = 96
DATASETS = ["official_test", "breast", "glioma"]          # flow has only 7 missed and 4 merged cells
OUTCOMES = ["correct", "missed", "merged"]


def square_box(own, diam):
    """Square window around the cell, one diameter of context on each side, kept inside the tile."""
    yy, xx = np.nonzero(own)
    side = int(min(BSIZE, max(np.ptp(yy), np.ptp(xx)) + 1 + 2 * np.ceil(diam)))
    cy, cx = (yy.min() + yy.max()) // 2, (xx.min() + xx.max()) // 2
    y0 = int(np.clip(cy - side // 2, 0, BSIZE - side))
    x0 = int(np.clip(cx - side // 2, 0, BSIZE - side))
    return y0, y0 + side, x0, x0 + side


def crop(a, box, interp):
    y0, y1, x0, x1 = box
    return cv2.resize(np.ascontiguousarray(a[y0:y1, x0:x1]).astype(np.float32), (CROP, CROP), interpolation=interp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-group", type=int, default=40)
    args = ap.parse_args()

    tab = attr.gt_table("base")
    sel = []
    for ds in DATASETS:
        for oc in OUTCOMES:
            g = tab[(tab.dataset == ds) & (tab.outcome == oc)]
            print(f"{ds:14s} {oc:8s} available {len(g):6d}")
            # random, not hand-picked; extra rows replace cells lost to resizing or the tile edge
            sel.append(g.sample(min(len(g), args.per_group + 10), random_state=0).assign(rank=range(min(len(g), args.per_group + 10))))
    sel = pd.concat(sel, ignore_index=True)

    rec_model = models.CellposeModel(gpu=True, pretrained_model=MODEL)
    rec = attr.TileRecorder(rec_model.net, skip_net=True)
    net = models.CellposeModel(gpu=True, pretrained_model=MODEL, use_bfloat16=False).net
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    store = {}

    def keep(m, a, out):
        out.retain_grad()
        store["a"] = out
    net.encoder.blocks[23].register_forward_hook(keep)

    man = pd.read_parquet(P1_OUT / "manifest.parquet").set_index("image_id")
    dest = OUT / "b24"
    (dest / "crops").mkdir(parents=True, exist_ok=True)
    rows, done, start = [], {}, time.time()
    for image_id, cells in sel.groupby("image_id", sort=False):
        need = cells[[done.get((c.dataset, c.outcome), 0) < args.per_group for c in cells.itertuples()]]
        if need.empty:
            continue
        img = io.imread(str(DATA / man.loc[image_id].image_path))
        gt = np.load(P1_OUT / "gt" / f"{image_id}.npz")["gt"].astype(np.int64)
        pred = np.load(P1_OUT / "raw" / f"{image_id}.npz")["pred"].astype(np.int64)
        with torch.no_grad():
            tiles = rec.run(rec_model, img, None)
        full, fullp = rec.labels_padded(gt), rec.labels_padded(pred)
        for cell in need.sort_values("rank").itertuples():
            k = (cell.dataset, cell.outcome)
            if done.get(k, 0) >= args.per_group or not (full == cell.label).any():
                continue
            t, margin = attr.best_tile(rec, full, cell.label)
            ys, xs = rec.ysub[t], rec.xsub[t]
            lab, labp = full[ys[0]:ys[1], xs[0]:xs[1]], fullp[ys[0]:ys[1], xs[0]:xs[1]]
            own = lab == cell.label
            if own.sum() < 4:
                continue
            mask_t = torch.as_tensor(own, device=DEVICE, dtype=torch.float32)
            x = tiles[t:t + 1].to(DEVICE).requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(x)[0]
            prob = torch.sigmoid(out[0, 2].float())
            f = (out[:, 2].float() * mask_t).sum((1, 2)) / mask_t.sum()
            f.backward()
            a = store["a"]
            gxa = (a.grad.float() * a.float()).sum(-1)[0].detach().cpu().numpy()          # 32 x 32 tokens
            A = np.kron(gxa, np.ones((PS, PS)))                                              # back to pixels, blocky on purpose
            diam = float(np.sqrt(4 * own.sum() / np.pi))
            yy, xx = np.nonzero(own)
            pad = int(np.ceil(diam))
            R = np.zeros_like(own)
            R[max(yy.min() - pad, 0):yy.max() + pad + 1, max(xx.min() - pad, 0):xx.max() + pad + 1] = True
            dist_d = (ndi.distance_transform_edt(~own) - ndi.distance_transform_edt(own)) / diam
            s = attr.summarize(A, lab, cell.label, R, dist_d)
            box = square_box(own, diam)
            key = f"{image_id}__{cell.label}"
            v = x[0].detach().max(0).values.cpu().numpy()
            np.savez_compressed(dest / "crops" / f"{key}.npz",
                                img=crop(v, box, cv2.INTER_AREA).astype(np.float16),
                                b24=crop(A, box, cv2.INTER_NEAREST).astype(np.float16),
                                prob=crop(prob.detach().cpu().numpy(), box, cv2.INTER_AREA).astype(np.float16),
                                own=crop(own, box, cv2.INTER_NEAREST) > 0.5,
                                pred=crop(labp, box, cv2.INTER_NEAREST).astype(np.int32))
            rows.append(dict(key=key, image_id=image_id, label=cell.label, dataset=cell.dataset, outcome=cell.outcome,
                             order=done.get(k, 0), diameter_px=diam, best_iou=cell.best_iou, f_x=float(f.detach()),
                             prob_cell=float(prob.detach().cpu().numpy()[own].mean()), **{k_: v_ for k_, v_ in s.items() if k_ != "radial"}))
            done[k] = done.get(k, 0) + 1
        print(f"{len(rows)} cells  {time.time() - start:.0f}s", flush=True)

    out = pd.DataFrame(rows)
    out.to_parquet(dest / "cells.parquet")
    print(out.groupby(["dataset", "outcome"])[["share_cell", "share_neighbour", "share_background", "prob_cell"]].agg(["mean", "size"]).round(3))


if __name__ == "__main__":
    main()
