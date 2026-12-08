import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from cellpose import io, models, transforms

ROOT = Path(__file__).resolve().parents[1]
PHASE1 = ROOT / "phase_I_ai" / "out"  # results from phase I (run the phase_I_ai pipeline first)
DATA = Path(os.environ.get("ATLAS_DATA", ROOT / "phase_I_ai" / "data"))  # same data folder as phase I
OUT = Path(__file__).resolve().parent / "out"
FIG = Path(__file__).resolve().parent / "figures"

WINDOW = 256  # same as cellpose model
PATCH = 8     # the vit splits a tile into 8x8 patches 
BLOCKS = (0, 1, 2, 3, 6, 12, 18, 24)  # 0 = patch embedding, 1-24 = transformer blocks


def load_model():
    # float32 instead of the default bfloat16, so activations are a bit more precise
    model = models.CellposeModel(gpu=True, pretrained_model="cpsam_v2", use_bfloat16=False)
    model.net.eval()
    return model.net


def load_image(path):
    # same preprocessing as CellposeModel.eval: 3 channels, 1st/99th percentile normalisation
    img = io.imread(str(DATA / path))
    img = transforms.convert_image(img, channel_axis=None, z_axis=None)
    img = transforms.normalize_img(img[np.newaxis], normalize=True)[0]
    return img.astype(np.float32)


def load_annotation(image_id):
    return np.load(PHASE1 / "gt" / f"{image_id}.npz")["gt"]


def crop(a, cy, cx):
    """Crop square window of size WINDOW around (cy, cx) from image a"""
    y0 = int(round(cy)) - WINDOW // 2
    x0 = int(round(cx)) - WINDOW // 2
    out = np.zeros((WINDOW, WINDOW) + a.shape[2:], a.dtype)
    ys, xs = max(y0, 0), max(x0, 0)
    ye, xe = min(y0 + WINDOW, a.shape[0]), min(x0 + WINDOW, a.shape[1])
    out[ys - y0:ye - y0, xs - x0:xe - x0] = a[ys:ye, xs:xe]
    return out


def get_activations(net, windows, blocks):
    """Run a list of windows through the model.
    Returns a activations from the specified blocks
    """
    acts = {}
    hooks = []
    for b in blocks:
        if b == 0:
            # cellpose applies the patch embedding itself, so take the input of block 1 and remove the position
            hook = net.encoder.blocks[0].register_forward_pre_hook(
                lambda m, inp: acts.update({0: inp[0] - net.encoder.pos_embed}))
        else:
            hook = net.encoder.blocks[b - 1].register_forward_hook(lambda m, inp, out, b=b: acts.update({b: out}))
        hooks.append(hook)

    x = torch.from_numpy(np.stack(windows)).permute(0, 3, 1, 2).cuda()
    with torch.no_grad():
        net(x)
    for hook in hooks:
        hook.remove()
    return {b: a.cpu() for b, a in acts.items()}


def patch_weights(mask):
    """Patch weights for a cell mask, normalized to sum to 1.0"""
    w = torch.from_numpy(mask.astype(np.float32))[None, None]
    w = F.avg_pool2d(w, PATCH)[0, 0]
    return w / w.sum()


def cell_vector(act, mask):
    """Mean activation (1024 values) of the patches under the cell mask."""
    return (act * patch_weights(mask)[..., None]).sum((0, 1))
