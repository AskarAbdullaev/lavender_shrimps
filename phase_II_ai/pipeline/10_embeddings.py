"""Per-cell representations from inside cpsam_v2, at several depths of the encoder.

For every annotated cell, the tokens at each layer in LAYERS are averaged over the cell's mask,
weighted by how many of the cell's pixels each 8x8 token covers. Tiles overlap, so a cell seen in
two tiles gets the pixel-weighted mean over both.

The image goes through CellposeModel.eval exactly as in Phase I (same normalisation, rescaling and
tiling); the masks step is skipped. Two cellpose functions are wrapped only to learn where each
tile sits in the padded, resized image, so the annotation can be mapped onto the token grid.

    python 10_embeddings.py                 # base run, all images
    python 10_embeddings.py --run glioma_d80
    python 10_embeddings.py --smoke         # one image per dataset, no files written

Output: out/emb/<run>/cells.parquet (image_id, label, n_px) and <layer>.npy (float16, cells x dim)
"""
import argparse
import time

import cv2
import numpy as np
import pandas as pd
import torch
from cellpose import io, models, transforms

from common2 import BLOCK_OUT, BSIZE, DATA, LAYERS, MODEL, OUT, P1_OUT, PS, RUNS

DEVICE = torch.device("cuda")
NT = BSIZE // PS  # tokens per tile side (32)


class Capture:
    """Holds the per-image state the hooks need: where tiles are, and the running per-cell sums."""

    def __init__(self, net):
        self.net = net
        self.reset(None, 1.0)
        blocks = net.encoder.blocks
        blocks[0].register_forward_pre_hook(lambda m, a: self.add("embed", a[0]))
        for i, name in BLOCK_OUT.items():
            blocks[i].register_forward_hook(lambda m, a, out, name=name: self.add(name, out))
        net.encoder.neck.register_forward_hook(lambda m, a, out: self.add("neck", out.permute(0, 2, 3, 1)))

        orig_run_net, orig_make_tiles = models.run_net, transforms.make_tiles

        def run_net(net_, imgi, *a, rsz=None, bsize=BSIZE, **k):
            _, ly0, lx0, _ = imgi.shape
            r = [rsz, rsz] if rsz is not None and np.isscalar(rsz) else rsz
            lyr, lxr = (int(ly0 * r[0]), int(lx0 * r[1])) if r is not None else (ly0, lx0)
            self.pads = transforms.get_pad_yx(lyr, lxr, min_size=(bsize, bsize))
            self.resized = (lyr, lxr)
            return orig_run_net(net_, imgi, *a, rsz=rsz, bsize=bsize, **k)

        def make_tiles(imgi, *a, **k):
            res = orig_make_tiles(imgi, *a, **k)
            self.set_tiles(res[1], res[2], imgi.shape[-2:])
            return res

        models.run_net, transforms.make_tiles = run_net, make_tiles

    def reset(self, gt, _):
        self.gt, self.tile_w, self.seen = gt, [], 0
        self.sums, self.weight = {}, None

    def set_tiles(self, ysub, xsub, padded_shape):
        """Map the annotation into the padded, resized frame and build one weight matrix per tile."""
        lyr, lxr = self.resized
        g = self.gt
        if g.shape != (lyr, lxr):
            g = cv2.resize(g.astype(np.float32), (lxr, lyr), interpolation=cv2.INTER_NEAREST).astype(np.int64)
        y1, _, x1, _ = self.pads
        full = np.zeros(padded_shape, np.int64)
        full[y1:y1 + lyr, x1:x1 + lxr] = g
        self.n_cells = int(self.gt.max())
        self.weight = torch.zeros(self.n_cells + 1, device=DEVICE)
        self.tile_w = []
        for ys, xs in zip(ysub, xsub):
            crop = full[ys[0]:ys[1], xs[0]:xs[1]]
            tok = (np.arange(BSIZE)[:, None] // PS) * NT + np.arange(BSIZE)[None, :] // PS
            sel = crop > 0
            if not sel.any():
                self.tile_w.append(None)
                continue
            code, cnt = np.unique(crop[sel] * (NT * NT) + tok[sel], return_counts=True)
            cells, toks = code // (NT * NT), code % (NT * NT)
            ids, inv = np.unique(cells, return_inverse=True)
            w = torch.zeros(len(ids), NT * NT, device=DEVICE)
            w[torch.as_tensor(inv, device=DEVICE), torch.as_tensor(toks, device=DEVICE)] = torch.as_tensor(
                cnt, dtype=torch.float32, device=DEVICE)
            self.tile_w.append((torch.as_tensor(ids, device=DEVICE), w))
            self.weight.index_add_(0, torch.as_tensor(ids, device=DEVICE), w.sum(1))
        self.seen = 0

    def add(self, name, x):
        """x: (batch, 32, 32, C) for the tiles of the current batch, in tile order."""
        n = x.shape[0]
        first = self.seen
        if name == "neck":                # neck is the last hook of a batch: advance the tile counter
            self.seen += n
        if name not in self.sums:
            self.sums[name] = torch.zeros(self.n_cells + 1, x.shape[-1], device=DEVICE)
        f = x.reshape(n, NT * NT, x.shape[-1]).float()
        for j in range(n):
            tw = self.tile_w[first + j]
            if tw is not None:
                self.sums[name].index_add_(0, tw[0], tw[1] @ f[j])

    def result(self):
        w = self.weight.clamp(min=1)[:, None]
        return {k: (v / w)[1:].cpu().numpy() for k, v in self.sums.items()}, self.weight[1:].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="base", choices=list(RUNS))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    diameter = RUNS[args.run]

    m = pd.read_parquet(P1_OUT / "manifest.parquet")
    if diameter is not None:
        m = m[m.dataset == "glioma"]
    if args.smoke:
        m = m.groupby("dataset").head(1)
    model = models.CellposeModel(gpu=True, pretrained_model=MODEL)
    cap = Capture(model.net)

    dest = OUT / "emb" / args.run
    part = dest / "per_image"
    part.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for i, r in enumerate(m.itertuples(), 1):
        f = part / f"{r.image_id}.npz"
        if f.exists() and not args.smoke:
            continue
        img = io.imread(str(DATA / r.image_path))
        gt = np.load(P1_OUT / "gt" / f"{r.image_id}.npz")["gt"].astype(np.int64)
        cap.reset(gt, None)
        with torch.no_grad():
            model.eval(img, diameter=diameter, compute_masks=False)
        feats, n_px = cap.result()
        present = np.unique(gt[gt > 0])           # labels are 1..N but some may be absent
        idx = present - 1
        if args.smoke:
            print(r.image_id, "cells", len(present), "zero-coverage", int((n_px[idx] == 0).sum()),
                  {k: v.shape for k, v in feats.items()})
            continue
        np.savez(f, label=present, n_px=n_px[idx], **{k: v[idx].astype(np.float16) for k, v in feats.items()})
        print(f"[{i}/{len(m)}] {r.image_id} cells={len(present)} {time.time() - start:.0f}s", flush=True)
    if args.smoke:
        return

    # Combine into one table plus one matrix per layer
    rows, mats = [], {k: [] for k in LAYERS}
    for r in m.itertuples():
        z = np.load(part / f"{r.image_id}.npz")
        rows.append(pd.DataFrame(dict(image_id=r.image_id, dataset=r.dataset, label=z["label"], n_px=z["n_px"])))
        for k in LAYERS:
            mats[k].append(z[k])
    pd.concat(rows, ignore_index=True).to_parquet(dest / "cells.parquet")
    for k in LAYERS:
        np.save(dest / f"{k}.npy", np.concatenate(mats[k]))
    print("done", sum(len(x) for x in rows), "cells")


if __name__ == "__main__":
    main()
