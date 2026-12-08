"""Which pixels does cpsam_v2 use to decide that a cell is a cell? Two techniques, compared.

Target f(x): the mean cell probability the network outputs over one annotated cell, computed on the
exact 256 px tile Cellpose fed to the network (captured during CellposeModel.eval, so normalisation
and rescaling match Phase I). The tile chosen is the one where the cell sits furthest from the edge.

  Integrated Gradients  (captum; black baseline, i.e. the 1st-percentile intensity after normalisation)
  Occlusion             (16x16-ish black patch slid over the cell and its surroundings; window scales
                         with cell size, so every cell is probed at the same relative resolution)

Both maps are summarised inside the same region R (the cell's box grown by one diameter):
  share of |attribution| on the cell itself, on neighbouring annotated cells and on background;
  a radial profile against signed distance to the cell edge in diameters;
  agreement between the techniques: Spearman correlation and top-20 % overlap.

    python 40_attribution.py --per-group 80
    python 40_attribution.py --smoke

Outputs in out/attr/: cells.parquet (one row per cell and technique) and maps/<key>.npz (crops)
"""
import argparse
import time

import cv2
import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients
from cellpose import core, io, models, transforms
from scipy import ndimage as ndi
from scipy.stats import spearmanr

from common2 import BSIZE, DATA, MODEL, OUT, P1_OUT, RUNS, p1_run_dir

DEVICE = torch.device("cuda")
RADIAL_EDGES = np.array([-0.5, -0.3, -0.15, 0, 0.15, 0.3, 0.5, 0.75, 1.0, 1.5])
CROP = 64       # side of the stored map crops


class TileRecorder:
    """Keeps the network input tiles of one eval call and where they sit in the padded image."""

    def __init__(self, net, skip_net=False):
        """skip_net: only the preprocessed tiles are needed, so the network is not run (zeros returned)."""
        self.tiles = []
        net.register_forward_pre_hook(lambda m, a: self.tiles.append(a[0].detach().float().cpu()))
        if skip_net:
            def fake_forward(net_, x):
                self.tiles.append(torch.as_tensor(np.asarray(x, np.float32)))
                return np.zeros((len(x), 3, *x.shape[-2:]), np.float32), np.zeros((len(x), 256), np.float32)
            core.__dict__["_forward"] = fake_forward
        orig_run_net, orig_make_tiles = models.run_net, transforms.make_tiles

        def run_net(net_, imgi, *a, rsz=None, bsize=BSIZE, **k):
            _, ly0, lx0, _ = imgi.shape
            r = [rsz, rsz] if rsz is not None and np.isscalar(rsz) else rsz
            self.resized = (int(ly0 * r[0]), int(lx0 * r[1])) if r is not None else (ly0, lx0)
            self.pads = transforms.get_pad_yx(*self.resized, min_size=(bsize, bsize))
            return orig_run_net(net_, imgi, *a, rsz=rsz, bsize=bsize, **k)

        def make_tiles(imgi, *a, **k):
            res = orig_make_tiles(imgi, *a, **k)
            self.ysub, self.xsub, self.padded = res[1], res[2], imgi.shape[-2:]
            return res

        models.run_net, transforms.make_tiles = run_net, make_tiles

    def run(self, model, img, diameter):
        self.tiles = []
        model.eval(img, diameter=diameter, compute_masks=False)
        return torch.cat(self.tiles)

    def labels_padded(self, gt):
        lyr, lxr = self.resized
        g = gt if gt.shape == (lyr, lxr) else cv2.resize(gt.astype(np.float32), (lxr, lyr),
                                                         interpolation=cv2.INTER_NEAREST).astype(np.int64)
        full = np.zeros(self.padded, np.int64)
        y1, _, x1, _ = self.pads
        full[y1:y1 + lyr, x1:x1 + lxr] = g
        return full


def groups(c):
    """Cells to explain, as (group name, run, boolean mask over the Phase I GT table of that run)."""
    out = []
    o, b = c["base"], {}
    off = o.dataset == "official_test"
    small = o.groupby("dataset").diameter.transform(lambda s: s <= s.quantile(1 / 3))
    out += [("official small · correct", "base", off & small & (o.outcome == "correct")),
            ("official small · missed", "base", off & small & (o.outcome == "missed")),
            ("official large · correct", "base", off & ~small & (o.outcome == "correct"))]
    touch = o.touching_frac > 0.1
    # Merges are rare: about 210 in the official test set and 75 in breast; flow has only 4
    for ds, label in [("official_test", "official"), ("breast", "breast")]:
        d = o.dataset == ds
        out += [(f"{label} touching · correct", "base", d & touch & (o.outcome == "correct")),
                (f"{label} touching · merged", "base", d & touch & (o.outcome == "merged"))]
    gl = o.dataset == "glioma"
    out += [("glioma native · missed", "base", gl & (o.outcome == "missed")),
            ("glioma native · correct", "base", gl & (o.outcome == "correct"))]
    # The same glioma cells once rescaled (d80): which of the natively missed cells are now found?
    if "glioma_d80" in c:
        o80 = c["glioma_d80"]
        missed_native = set(map(tuple, o[gl & (o.outcome == "missed")][["image_id", "label"]].to_numpy()))
        k80 = list(map(tuple, o80[["image_id", "label"]].to_numpy()))
        was_missed = np.array([k in missed_native for k in k80])
        out += [("glioma d80 · correct (was missed)", "glioma_d80", pd.Series(was_missed, o80.index) & (o80.outcome == "correct")),
                ("glioma d80 · touching merged", "glioma_d80", (o80.touching_frac > 0.1) & (o80.outcome == "merged"))]
    return out


def gt_table(run):
    obj = pd.read_parquet(p1_run_dir(run) / "objects.parquet")
    obj = obj[obj.kind == "gt"][["image_id", "label", "dataset", "outcome", "best_iou"]]
    feat = pd.read_parquet(P1_OUT / "object_features.parquet")   # input features do not depend on the run
    feat = feat[feat.kind == "gt"][["image_id", "label", "diameter", "touching_frac", "contrast"]]
    return obj.merge(feat, on=["image_id", "label"], how="left").reset_index(drop=True)


def best_tile(rec, full, label):
    """Tile in which the cell is furthest from the tile border, and the cell's box inside it."""
    ys, xs = np.nonzero(full == label)
    best, bt = -1e9, None
    for t, (a, b) in enumerate(zip(rec.ysub, rec.xsub)):
        margin = min(ys.min() - a[0], a[1] - 1 - ys.max(), xs.min() - b[0], b[1] - 1 - xs.max())
        if margin > best:
            best, bt = margin, t
    return bt, best


def radial(dist_d, A, R):
    a = np.abs(A)[R]
    d = dist_d[R]
    tot = a.mean() + 1e-12
    idx = np.digitize(d, RADIAL_EDGES) - 1
    return [float(a[idx == i].mean() / tot) if (idx == i).any() else np.nan for i in range(len(RADIAL_EDGES) - 1)]


def summarize(A, lab, label, R, dist_d):
    own, nb = lab == label, (lab > 0) & (lab != label)
    bg = lab == 0
    a = np.abs(A)
    tot = a[R].sum() + 1e-12
    return dict(share_cell=float(a[R & own].sum() / tot), share_neighbour=float(a[R & nb].sum() / tot),
                share_background=float(a[R & bg].sum() / tot),
                signed_cell=float(A[R & own].sum()), signed_neighbour=float(A[R & nb].sum()),
                signed_background=float(A[R & bg].sum()), radial=radial(dist_d, A, R))


def crop_resize(a, box):
    y0, y1, x0, x1 = box
    return cv2.resize(np.ascontiguousarray(a[y0:y1, x0:x1]).astype(np.float32), (CROP, CROP),
                      interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-group", type=int, default=80)
    ap.add_argument("--ig-steps", type=int, default=32)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    n_per = 2 if args.smoke else args.per_group

    tabs = {r: gt_table(r) for r in RUNS if (p1_run_dir(r) / "objects.parquet").exists()}
    sel = []
    for name, run, mask in groups(tabs):
        g = tabs[run][mask.to_numpy()]
        print(f"{name:40s} available {len(g):6d}")
        g = g.sample(min(len(g), n_per), random_state=0).assign(group=name, run=run)
        sel.append(g)
    sel = pd.concat(sel, ignore_index=True)

    rec_model = models.CellposeModel(gpu=True, pretrained_model=MODEL)                      # as Phase I
    rec = TileRecorder(rec_model.net, skip_net=True)
    net = models.CellposeModel(gpu=True, pretrained_model=MODEL, use_bfloat16=False).net    # fp32 weights
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    m = pd.read_parquet(P1_OUT / "manifest.parquet").set_index("image_id")

    dest = OUT / ("attr_smoke" if args.smoke else "attr")
    (dest / "maps").mkdir(parents=True, exist_ok=True)
    rows, start = [], time.time()
    for (run, image_id), cells in sel.groupby(["run", "image_id"], sort=False):
        r = m.loc[image_id]
        img = io.imread(str(DATA / r.image_path))
        gt = np.load(P1_OUT / "gt" / f"{image_id}.npz")["gt"].astype(np.int64)
        with torch.no_grad():
            tiles = rec.run(rec_model, img, RUNS[run])
        full = rec.labels_padded(gt)
        for cell in cells.itertuples():
            if not (full == cell.label).any():      # cell lost when the labels were resized
                print("skip empty", image_id, cell.label, flush=True)
                continue
            t, margin = best_tile(rec, full, cell.label)
            ys, xs = rec.ysub[t], rec.xsub[t]
            lab = full[ys[0]:ys[1], xs[0]:xs[1]]
            own = lab == cell.label
            if own.sum() < 4:
                print("skip clipped", image_id, cell.label, flush=True)
                continue
            mask_t = torch.as_tensor(own, device=DEVICE, dtype=torch.float32)
            x = tiles[t:t + 1].to(DEVICE)

            def f(inp):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = net(inp)[0][:, 2].float()
                return (y * mask_t).sum((1, 2)) / mask_t.sum()

            diam = float(np.sqrt(4 * own.sum() / np.pi))
            with torch.no_grad():
                f_x, f_0 = float(f(x)), float(f(torch.zeros_like(x)))

            # Integrated Gradients
            ig = IntegratedGradients(f)
            A_ig = ig.attribute(x, baselines=torch.zeros_like(x), n_steps=args.ig_steps,
                                internal_batch_size=1).sum(1)[0].float().cpu().numpy()   # larger batches overflow 8 GB (18x slower)

            # Occlusion inside region R: cell box grown by one diameter
            yy, xx = np.nonzero(own)
            pad = int(np.ceil(diam))
            box = (max(yy.min() - pad, 0), min(yy.max() + pad + 1, BSIZE), max(xx.min() - pad, 0), min(xx.max() + pad + 1, BSIZE))
            R = np.zeros_like(own)
            R[box[0]:box[1], box[2]:box[3]] = True
            w = int(np.clip(round(diam / 3), 4, 32))
            s = max(2, w // 2)
            pos = [(a, b) for a in range(box[0], max(box[1] - w, box[0]) + 1, s)
                   for b in range(box[2], max(box[3] - w, box[2]) + 1, s)]
            acc, cnt = np.zeros((BSIZE, BSIZE)), np.zeros((BSIZE, BSIZE))
            with torch.no_grad():
                for i in range(0, len(pos), 16):
                    chunk = pos[i:i + 16]
                    xb = x.repeat(len(chunk), 1, 1, 1)
                    for j, (a, b) in enumerate(chunk):
                        xb[j, :, a:a + w, b:b + w] = 0
                    drop = (f_x - f(xb)).cpu().numpy()
                    for j, (a, b) in enumerate(chunk):
                        acc[a:a + w, b:b + w] += drop[j]
                        cnt[a:a + w, b:b + w] += 1
            A_oc = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.0)
            R &= cnt > 0

            # Signed distance to the cell edge, in diameters (negative inside)
            dist_d = (ndi.distance_transform_edt(~own) - ndi.distance_transform_edt(own)) / diam

            # Agreement: IG smoothed to the occlusion window, compared pixel-wise inside R
            ig_s = cv2.blur(A_ig, (w, w))
            rho = spearmanr(ig_s[R], A_oc[R]).statistic
            top = lambda a: a[R] >= np.quantile(a[R], 0.8)
            ti, to = top(ig_s), top(A_oc)
            jac = float((ti & to).sum() / max((ti | to).sum(), 1))

            key = f"{run}__{image_id}__{cell.label}"
            base = dict(key=key, group=cell.group, run=run, image_id=image_id, label=cell.label,
                        dataset=cell.dataset, outcome=cell.outcome, diameter_px=diam, tile_margin=margin,
                        f_x=f_x, f_baseline=f_0, ig_sum=float(A_ig.sum()), occ_window=w,
                        spearman=float(rho), top20_jaccard=jac)
            for tech, A in [("IG", A_ig), ("Occlusion", A_oc)]:
                rows.append({**base, "technique": tech, **summarize(A, lab, cell.label, R, dist_d)})

            v = x[0].max(0).values.cpu().numpy()
            np.savez_compressed(dest / "maps" / f"{key}.npz", img=crop_resize(v, box).astype(np.float16),
                                ig=crop_resize(A_ig, box).astype(np.float16), occ=crop_resize(A_oc, box).astype(np.float16),
                                own=(crop_resize(own, box) > 0.5), others=(crop_resize((lab > 0) & ~own, box) > 0.5))
        print(f"{len(rows) // 2}/{len(sel)} cells  {time.time() - start:.0f}s  last: {cells.group.iloc[-1]}", flush=True)

    out = pd.DataFrame(rows)
    out.to_parquet(dest / "cells.parquet")
    print(out.groupby(["group", "technique"])[["share_cell", "share_neighbour", "share_background"]].mean().round(3))
    print(out[out.technique == "IG"].groupby("group")[["spearman", "top20_jaccard", "f_x"]].mean().round(3))


if __name__ == "__main__":
    main()
