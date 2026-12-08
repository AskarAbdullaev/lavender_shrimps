"""Phase II split and merge experiments using Phase I CSVs to shortlist crops.

Typical workflow: load_phase_i -> split_candidates or touching_candidates ->
load_example -> run_split or run_neighbor_test. Use the same model and inference
settings for each crop. Outcomes are checked again because cropping can change
a prediction. Plotting belongs in the notebook.
"""

from collections import deque
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
import json
import os
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
import warnings
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from scipy import ndimage, signal
from scipy.optimize import linear_sum_assignment


CELL_COLUMNS = [
    "image_id", "dataset", "model", "true_id", "pixel_area", "eccentricity",
    "min_x", "min_y", "max_x", "max_y", "group_id", "group_type", "is_TP",
]
IMAGE_COLUMNS = [
    "image_id", "dataset", "model", "match_iou", "min_overlap",
]
RUN_KEYS = ["dataset", "image_id", "model"]
FOUR_CONNECTED = ndimage.generate_binary_structure(2, 1)


def load_phase_i(root, *, datasets=("official_dataset/test",), model="cpsam_v2"):
    """Read the Phase I image metrics and cell outcomes, scoped by dataset."""
    root = Path(root)
    images = pd.read_csv(root / "combined_segmentation_quality_v2.csv", usecols=IMAGE_COLUMNS)
    cells = pd.read_csv(root / "combined_segmentation_quality_per_cell_v2.csv", usecols=CELL_COLUMNS)
    for table in (images, cells):
        for name in ("image_id", "dataset"):
            table[name] = table[name].str.replace("\\", "/", regex=False)
    images = images.loc[images["dataset"].isin(datasets) & images["model"].eq(model)].copy()
    if images.empty:
        raise ValueError(f"No Phase I image rows for {datasets} and {model}")
    cells = cells.merge(images, on=RUN_KEYS, validate="many_to_one")
    if cells.duplicated([*RUN_KEYS, "true_id"]).any():
        raise ValueError("Phase I contains duplicate cell IDs within an image run")
    return images, cells


def _candidate_frame(rows, columns):
    return pd.DataFrame.from_records(rows, columns=columns)


def split_candidates(cells, *, min_eccentricity=0.8, max_area_ratio=1.5, max_ecc_gap=0.1):
    """Match elongated split cases to same-image correct controls without reuse.

    The assignment first maximizes the number of matches inside the calipers,
    then minimizes the combined log-area and eccentricity differences.
    """
    if not (0 <= min_eccentricity <= 1 and max_area_ratio > 1 and max_ecc_gap > 0):
        raise ValueError("Use an eccentricity in [0, 1], area ratio > 1 and positive eccentricity gap")
    eligible = cells[cells["eccentricity"].ge(min_eccentricity) & cells["pixel_area"].gt(0)]
    rows = []
    for key, group in eligible.sort_values("true_id").groupby(RUN_KEYS):
        cases = group[group["group_type"].eq("split")]
        controls = group[group["group_type"].eq("matched") & group["is_TP"]]
        if cases.empty or controls.empty:
            continue
        log_ratio = np.log(max_area_ratio)
        area_gap = np.abs(np.log(cases["pixel_area"].to_numpy())[:, None]
                          - np.log(controls["pixel_area"].to_numpy()))
        ecc_gap = np.abs(cases["eccentricity"].to_numpy()[:, None]
                         - controls["eccentricity"].to_numpy())
        allowed = (area_gap <= log_ratio) & (ecc_gap <= max_ecc_gap)
        distance = area_gap / log_ratio + ecc_gap / max_ecc_gap
        cost = np.where(allowed, distance, 2 * min(distance.shape) + 1)
        ii, jj = linear_sum_assignment(cost)
        for i, j in zip(ii, jj):
            if allowed[i, j]:
                case, control = cases.iloc[i], controls.iloc[j]
                rows.append((*key, int(case.true_id), int(control.true_id),
                             float(np.exp(area_gap[i, j])), float(ecc_gap[i, j]),
                             float(case.min_overlap), float(case.match_iou)))
    return _candidate_frame(rows, [
        *RUN_KEYS, "split_id", "control_id", "area_ratio", "eccentricity_gap",
        "min_overlap", "match_iou",
    ])


def touching_candidates(cells, *, min_eccentricity=0.8, max_gap=0):
    """Shortlist two-cell merge groups and touching correct controls.

    CSV bounding boxes only screen candidates. load_example and the
    neighbor experiment verify contact from the actual annotations.
    The Phase I bbox columns use row, column order despite their x/y names.
    """
    if max_gap < 0:
        raise ValueError("max_gap must be nonnegative")
    rows = []
    for key, group in cells.groupby(RUN_KEYS):
        merged = group[group["group_type"].eq("merged")]
        correct = group[group["group_type"].eq("matched") & group["is_TP"]]
        for outcome, pool in (
            ("merged", (g for _, g in merged.groupby("group_id") if len(g) == 2)),
            ("separate", (correct,)),
        ):
            for members in pool:
                for first, second in combinations(members.itertuples(index=False), 2):
                    if max(first.eccentricity, second.eccentricity) < min_eccentricity:
                        continue
                    if (max(first.min_x, second.min_x) - min(first.max_x, second.max_x) > max_gap
                            or max(first.min_y, second.min_y) - min(first.max_y, second.max_y) > max_gap):
                        continue
                    target, neighbor = sorted((first, second),
                                              key=lambda cell: (-cell.eccentricity, cell.true_id))
                    rows.append((*key, int(target.true_id), int(neighbor.true_id), outcome,
                                 target.eccentricity, float(target.min_overlap), float(target.match_iou)))
    return _candidate_frame(rows, [
        *RUN_KEYS, "target_id", "neighbor_id", "phase_i_outcome", "target_eccentricity",
        "min_overlap", "match_iou",
    ])


def load_example(root, image_id):
    """Load a Phase I image plus its original integer annotation mask."""
    from cellpose import io

    relative = PurePosixPath(image_id.replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Expected an image_id relative to the project root")
    image_path = Path(root).joinpath(*relative.parts)
    if relative.name.endswith("_img.png"):
        mask_path = image_path.with_name(relative.name.removesuffix("_img.png") + "_masks.png")
    elif image_path.parent.name == "training_source":
        mask_path = image_path.parent.parent / "training_target" / image_path.name
    else:
        raise ValueError(f"Unknown Phase I mask layout: {image_id}")
    for path in (image_path, mask_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    image = io.imread(str(image_path))
    labels = io.imread(str(mask_path))
    if (image is None or labels is None or image.ndim not in (2, 3) or labels.ndim != 2
            or image.shape[:2] != labels.shape or labels.dtype.kind not in "biu"
            or np.any(labels < 0)):
        raise ValueError(f"Expected a 2D image and aligned integer instance labels: {image_id}")
    return image, labels


def load_model(weights="~/.cellpose/models/cpsam_v2", *, device="cpu", use_bfloat16=False):
    """Load the local Phase I checkpoint. CPU float32 is the default."""
    import torch
    from cellpose.models import CellposeModel

    path = Path(weights).expanduser().resolve(strict=True)
    return CellposeModel(pretrained_model=str(path), device=torch.device(device),
                         use_bfloat16=use_bfloat16)


@dataclass(frozen=True)
class Crop:
    """An image, its original label IDs, and the crop offset in source pixels."""

    image: np.ndarray
    labels: np.ndarray
    origin_yx: tuple[int, int]


class IneligibleCrop(ValueError):
    """A candidate cannot be evaluated under the requested crop or edit protocol."""


def crop_cells(image, labels, cell_ids, *, max_side=256, margin=24):
    """Center a small crop on all requested cells without cutting their annotations."""
    if max_side < 1 or margin < 0 or not cell_ids or any(i <= 0 for i in cell_ids):
        raise ValueError("Use positive cell IDs and max_side, and a nonnegative margin")
    target = np.isin(labels, cell_ids)
    if not np.all(np.isin(cell_ids, np.unique(labels[target]))):
        raise IneligibleCrop("At least one requested annotation is absent")
    coordinates = np.argwhere(target)
    low = coordinates.min(axis=0)
    high = coordinates.max(axis=0) + 1
    shape = np.array(labels.shape)
    side = np.minimum(shape, max_side)
    if np.any((high - low) > side):
        raise IneligibleCrop("Target annotations do not fit in the requested crop")
    needed_low = np.maximum(0, low - margin)
    needed_high = np.minimum(shape, high + margin)
    if np.any((needed_high - needed_low) > side):
        raise IneligibleCrop("Target annotations fit, but the requested context does not")
    start = np.clip((low + high - side) // 2, 0, shape - side)
    start = np.minimum(start, needed_low)
    start = np.maximum(start, needed_high - side)
    y, x = map(int, start)
    box = np.s_[y:y + side[0], x:x + side[1]]
    return Crop(image[box].copy(), labels[box].copy(), (y, x))


@dataclass(frozen=True)
class Prediction:
    """Crop-aligned instance masks, raw cell score and predicted Y/X flows."""

    masks: np.ndarray
    cell_score: np.ndarray
    flow_yx: np.ndarray
    threshold: float


def predict_crop(model, image, *, normalize=True, cache=None, **settings):
    """Predict one crop with Cellpose or reuse a matching disk entry."""
    if cache is not None:
        if cache.model is not model:
            raise ValueError("The crop cache belongs to a different loaded model")
        return cache.get(image, normalize=normalize, **settings)
    options = dict(batch_size=1, resample=True, compute_masks=True, do_3D=False,
                   channel_axis=-1 if image.ndim == 3 else None)
    options.update(settings)
    if not options["resample"] or not options["compute_masks"] or options["do_3D"]:
        raise ValueError("The experiments require aligned 2D scores, flows and masks")
    masks, flows, _ = model.eval(image, normalize=normalize, **options)
    masks, score, flow = map(np.asarray, (masks, flows[2], flows[1]))
    if masks.shape != image.shape[:2] or score.shape != masks.shape or flow.shape != (2, *masks.shape):
        raise ValueError("Cellpose returned incompatible output dimensions")
    return Prediction(masks, score, flow, float(options.get("cellprob_threshold", 0.0)))


class CropPredictionCache:
    """Store lossless crop predictions for one loaded Cellpose checkpoint.

    The cache key includes the decoded image, checkpoint, runtime, normalization
    and inference options. Annotation labels and analysis settings are not
    part of the key because they do not affect inference.
    """

    # Bump this when changing the prediction format or predict_crop() semantics.
    _FORMAT_VERSION = 1

    def __init__(self, directory: str | Path, model, *, refresh=False, cache_only=False):
        if refresh and cache_only:
            raise ValueError("Cache-only mode requires refresh=False")
        self.directory = Path(directory).expanduser()
        self.model = model
        self.refresh = refresh
        self.cache_only = cache_only
        self.hits = 0
        self.misses = 0
        with Path(model.pretrained_model).open("rb") as checkpoint:
            weights_digest = sha256()
            for chunk in iter(lambda: checkpoint.read(8 * 1024 * 1024), b""):
                weights_digest.update(chunk)
        self._model_info = {
            "checkpoint_sha256": weights_digest.hexdigest(),
            "cellpose_version": version("cellpose"),
            "torch_version": version("torch"),
            "numpy_version": np.__version__,
            "device": str(model.device),
            "dtype": str(model.net.dtype),
            "format_version": self._FORMAT_VERSION,
        }

    def get(self, image: np.ndarray, *, normalize=True, run_if_not_found: bool = True, **settings) -> Prediction:
        """Reuse a prediction or run Cellpose and save the result atomically.

        Pass the same inference arguments as predict_crop. Settings must be JSON values.
        """
        image = np.ascontiguousarray(image)
        metadata = json.dumps({
            **self._model_info,
            "image_sha256": sha256(image).hexdigest(),
            "image_shape": image.shape,
            "image_dtype": image.dtype.str,
            "normalize": normalize,
            "settings": settings,
        }, sort_keys=True, allow_nan=False)
        key = sha256(metadata.encode("utf-8")).hexdigest()
        path = self.directory / f"{key}.npz"

        if not self.refresh and path.is_file():
            try:
                with np.load(path, allow_pickle=False) as entry:
                    if entry["metadata"].item() != metadata:
                        raise ValueError("cache metadata does not match")
                    masks, score, flow = (entry["masks"], entry["cell_score"], entry["flow_yx"])
                    if masks.shape != image.shape[:2] or score.shape != masks.shape or flow.shape != (2, *masks.shape):
                        raise ValueError("cache arrays have unexpected dimensions")
                    threshold = float(entry["cellprob_threshold"].item())
                self.hits += 1
                return Prediction(masks, score, flow, threshold)
            except (BadZipFile, EOFError, KeyError, ValueError) as error:
                if self.cache_only:
                    raise IneligibleCrop("Matching crop prediction cache is unreadable") from error
                warnings.warn(f"Recomputing invalid prediction cache {path}: {error}", stacklevel=2)

        if self.cache_only:
            raise IneligibleCrop("A matching crop prediction is missing from the cache")

        if not run_if_not_found:
            return None
        
        self.misses += 1
        prediction = predict_crop(self.model, image, normalize=normalize, **settings)
        self.directory.mkdir(parents=True, exist_ok=True)
        # Keep temporary writes beside the final file and close before replacing on Windows.
        with NamedTemporaryFile(dir=self.directory, suffix=".npz", delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            np.savez_compressed(
                temporary_path,
                metadata=metadata,
                masks=prediction.masks,
                cell_score=prediction.cell_score,
                flow_yx=prediction.flow_yx,
                cellprob_threshold=prediction.threshold,
            )
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)
        return prediction

def _outcomes(labels, masks, true_ids, *, min_overlap, match_iou):
    """Apply the Phase I overlap graph and one-to-one IoU assignment to a crop."""
    truth, t = np.unique(labels.ravel(), return_inverse=True)
    preds, p = np.unique(masks.ravel(), return_inverse=True)
    counts = np.bincount(t * len(preds) + p, minlength=len(truth) * len(preds))
    counts = counts.reshape(len(truth), len(preds))
    ta = counts.sum(axis=1)[truth > 0]
    pa = counts.sum(axis=0)[preds > 0]
    intersections = counts[np.ix_(truth > 0, preds > 0)]
    truth, preds = truth[truth > 0], preds[preds > 0]
    iou = intersections / (ta[:, None] + pa - intersections)
    edges = intersections / np.minimum(ta[:, None], pa) >= min_overlap
    assigned = {}
    if iou.size:
        cost = -(iou >= match_iou).astype(float) - iou / (2 * min(iou.shape))
        rr, cc = linear_sum_assignment(cost)
        assigned = {int(truth[r]): int(preds[c]) for r, c in zip(rr, cc)
                    if iou[r, c] >= match_iou}

    result = {}
    for true_id in true_ids:
        matches = np.flatnonzero(truth == true_id)
        if not len(matches):
            raise IneligibleCrop(f"Annotation {true_id} is absent from the crop")
        row = int(matches[0])
        true_group, pred_group = {row}, set()
        queue = deque([row])
        while queue:
            for column in np.flatnonzero(edges[queue.popleft()]):
                if column not in pred_group:
                    pred_group.add(column)
                    new_rows = set(np.flatnonzero(edges[:, column])) - true_group
                    true_group.update(new_rows)
                    queue.extend(new_rows)
        signature = (len(true_group), len(pred_group))
        if signature == (1, 0):
            outcome = "missed"
        elif signature == (1, 1):
            outcome = "correct" if true_id in assigned else "boundary"
        elif signature[0] == 1:
            outcome = "split"
        elif signature[1] == 1:
            outcome = "merged"
        else:
            outcome = "complex"
        result[true_id] = (outcome, tuple(int(preds[c]) for c in sorted(pred_group)))
    return result


def longitudinal_profile(crop, prediction, true_id, *, n_bins=16, instance_ids=()):
    """Summarize raw scores in slices perpendicular to the cell's major axis.

    Each slice pools only the annotated pixels, even if a predicted mask is
    missing there. The dominant prediction ignores unrelated masks. This is
    a straight-axis profile, so inspect it alongside the crop for bent cells.
    """
    if n_bins < 3 or true_id <= 0:
        raise ValueError("Use at least three bins and a positive annotation ID")
    coords = np.argwhere(crop.labels == true_id)
    if len(coords) < 2:
        raise IneligibleCrop("Too few annotated pixels to estimate an axis")
    centered = coords - coords.mean(axis=0)
    _, vectors = np.linalg.eigh(centered.T @ centered)
    axis = vectors[:, -1]
    axis *= np.sign(axis[np.argmax(np.abs(axis))])
    projected = centered @ axis
    length = np.ptp(projected)
    if length <= 0:
        raise IneligibleCrop("Could not estimate a nonzero cell length")
    bins = np.minimum(((projected - projected.min()) / length * n_bins).astype(int), n_bins - 1)
    yy, xx = coords.T
    scores = prediction.cell_score[yy, xx]
    predicted = prediction.masks[yy, xx]
    rows = []
    for index in range(n_bins):
        keep = bins == index
        ids = predicted[keep]
        eligible = np.isin(ids, instance_ids) if instance_ids else ids > 0
        values, counts = np.unique(ids[eligible], return_counts=True)
        dominant = int(values[counts.argmax()]) if values.size else 0
        rows.append((index, (index + 0.5) / n_bins, int(keep.sum()),
                     scores[keep].mean() if keep.any() else np.nan,
                     (scores[keep] > prediction.threshold).mean() if keep.any() else np.nan,
                     dominant))
    return _candidate_frame(rows, [
        "bin", "position", "annotated_pixels", "mean_cell_score", "active_fraction",
        "dominant_mask_id",
    ])


def split_locations(profile):
    """Locate changes between dominant predicted instances using masks alone.

    Adjacent occupied slices give a midpoint. If a gap has no dominant
    instance, the midpoint lies between the closest occupied slices.
    """
    occupied = profile.loc[profile["dominant_mask_id"].gt(0)]
    positions = occupied["position"].to_numpy()
    ids = occupied["dominant_mask_id"].to_numpy()
    changes = ids[1:] != ids[:-1]
    return (positions[:-1][changes] + positions[1:][changes]) / 2


@dataclass(frozen=True)
class SplitRun:
    """One verified split or correct crop with plot-ready profile and markers."""

    crop: Crop
    prediction: Prediction
    profile: pd.DataFrame
    split_positions: np.ndarray
    true_id: int
    outcome: str


def run_split(model, image, labels, true_id, *, expected, max_side=256, margin=24,
              n_bins=16, min_overlap=0.3, match_iou=0.5, **settings):
    """Profile one split case or control and reject baseline drift.

    Pass cache in settings to reuse the raw crop prediction.
    """
    if expected not in {"split", "correct"}:
        raise ValueError("expected must be split or correct")
    crop = crop_cells(image, labels, (true_id,), max_side=max_side, margin=margin)
    prediction = predict_crop(model, crop.image, **settings)
    outcome, instances = _outcomes(crop.labels, prediction.masks, (true_id,),
                                   min_overlap=min_overlap, match_iou=match_iou)[true_id]
    if outcome != expected:
        raise IneligibleCrop(f"Unedited crop gives {outcome}, expected {expected}")
    profile = longitudinal_profile(crop, prediction, true_id, n_bins=n_bins, instance_ids=instances)
    positions = split_locations(profile)
    return SplitRun(crop, prediction, profile, positions, true_id, outcome)


def _translated_background_alpha(alpha, labels, *, boundary_pixels):
    """Translate the neighbor's exact edit shape to nearby annotated background."""
    coords = np.argwhere(alpha > 0)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    patch = alpha[y0:y1, x0:x1]
    foreground_buffer = ndimage.binary_dilation(
        labels > 0, structure=FOUR_CONNECTED, iterations=boundary_pixels
    )
    # Correlation counts foreground overlap for every possible top-left corner.
    overlap = signal.correlate(foreground_buffer.astype(float), (patch > 0).astype(float),
                               mode="valid", method="fft")
    positions = np.argwhere(overlap < 0.5)
    if not len(positions):
        raise IneligibleCrop("No nearby background region fits the neighbor edit footprint")
    dist = np.square(positions - (y0, x0)).sum(axis=1)
    y, x = positions[dist.argmin()]
    background = np.zeros_like(alpha)
    background[y:y + patch.shape[0], x:x + patch.shape[1]] = patch
    return background


def _normalize_crop(image):
    """Normalize once so edits cannot alter normalization of the whole crop."""
    from cellpose import models, transforms

    channels = -1 if image.ndim == 3 else None
    prepared = transforms.convert_image(image, channel_axis=channels, do_3D=False)
    options = dict(models.normalize_default, normalize=True, norm3D=False)
    return transforms.normalize_img(prepared.copy(), **options)


def _touching(target, neighbor):
    return bool(np.any(ndimage.binary_dilation(target, structure=FOUR_CONNECTED) & neighbor))


def _pair_outcome(labels, prediction, true_ids, *, min_overlap, match_iou):
    groups = _outcomes(labels, prediction.masks, true_ids,
                       min_overlap=min_overlap, match_iou=match_iou)
    first, second = (groups[i] for i in true_ids)
    if first[0] == second[0] == "correct" and first[1] != second[1]:
        return "separate"
    if first[0] == second[0] == "merged" and first[1] == second[1]:
        return "merged"
    if first[0] == "missed" or second[0] == "missed":
        return "one or both missed"
    return "other error"


@dataclass(frozen=True)
class NeighborRun:
    """Aligned original and edited crops, predictions and pair outcomes."""

    crop: Crop
    target_id: int
    neighbor_id: int
    images: dict[str, np.ndarray]
    predictions: dict[str, Prediction]
    outcomes: dict[str, str]
    edit_weights: dict[str, np.ndarray]


def run_neighbor_test(model, image, labels, target_id, neighbor_id, *, expected,
                      max_side=256, margin=24, sigma=4.0, boundary_pixels=3,
                      feather_pixels=3, min_overlap=0.3, match_iou=0.5, **settings):
    """Compare unedited, neighbor blur and a footprint-matched background blur.

    Run the same normalized input and mask construction settings in each arm.
    An edit can only count as separation when both cells get distinct correct
    masks. The test measures sensitivity to the edit on this crop. Pass cache
    in settings to reuse the predictions for all three arms.
    """
    if expected not in {"merged", "separate"} or target_id == neighbor_id:
        raise ValueError("Use distinct cells and a merged or separate baseline")
    if sigma <= 0 or boundary_pixels < 1 or feather_pixels <= 0:
        raise ValueError("Blur, protected boundary, and feather widths must be positive")
    if "normalize" in settings:
        raise ValueError("This experiment always normalizes once before editing")

    ids = (target_id, neighbor_id)
    crop = crop_cells(image, labels, ids, max_side=max_side, margin=margin)
    target, neighbor = (crop.labels == i for i in ids)
    if not _touching(target, neighbor):
        raise IneligibleCrop("The annotations do not share a pixel edge")

    # The taper lies wholly inside the neighbor and leaves its boundary intact.
    distance = ndimage.distance_transform_edt(np.pad(neighbor, 1))[1:-1, 1:-1]
    alpha = np.clip((distance - boundary_pixels) / feather_pixels, 0, 1).astype(np.float32)
    if not alpha.any():
        raise IneligibleCrop("The neighbor has no editable interior")
    background_alpha = _translated_background_alpha(alpha, crop.labels,
                                                     boundary_pixels=boundary_pixels)
    normalized = _normalize_crop(crop.image)
    baseline = predict_crop(model, normalized, normalize=False, **settings)
    criteria = dict(min_overlap=min_overlap, match_iou=match_iou)
    baseline_outcome = _pair_outcome(crop.labels, baseline, ids, **criteria)
    if baseline_outcome != expected:
        raise IneligibleCrop(f"Unedited crop gives {baseline_outcome}, expected {expected}")

    # Blur a shared image and blend only inside each arm's edit footprint.
    blurred = ndimage.gaussian_filter(normalized, sigma=(sigma, sigma, 0))
    images = {"original": normalized}
    predictions = {"original": baseline}
    outcomes = {"original": baseline_outcome}
    edits = {"neighbor_blurred": alpha, "background_blurred": background_alpha}
    for name, weight in edits.items():
        edited = normalized + weight[..., None] * (blurred - normalized)
        prediction = predict_crop(model, edited, normalize=False, **settings)
        images[name] = edited
        predictions[name] = prediction
        outcomes[name] = _pair_outcome(crop.labels, prediction, ids, **criteria)

    return NeighborRun(crop, target_id, neighbor_id, images, predictions, outcomes, edits)


def summarize_split_windows(case: SplitRun, control: SplitRun, *, half_width=0.1):
    """Compare activity around the mask-defined breaks with the rest of each cell.

    Match the windows on the normalized long axis. Return one row per cell,
    so a cell with multiple predicted fragments does not inflate sample size.
    """
    if case.outcome != "split" or control.outcome != "correct":
        raise ValueError("Provide a verified split case and a correct control")
    if len(case.profile) != len(control.profile) or not 0 < half_width < 0.5:
        raise ValueError("Use profiles with equal bin counts and a half-width in (0, 0.5)")
    if not len(case.split_positions):
        raise IneligibleCrop("The split has no detectable transition along the major axis")
    positions = case.profile["position"].to_numpy()
    near = (np.abs(positions[:, None] - case.split_positions) <= half_width).any(axis=1)
    rows = []
    for run in (case, control):
        scores = run.profile["active_fraction"].to_numpy()
        weights = run.profile["annotated_pixels"].to_numpy()
        means = []
        for region in (near, ~near):
            valid = region & (weights > 0) & np.isfinite(scores)
            means.append(np.average(scores[valid], weights=weights[valid]) if valid.any() else np.nan)
        rows.append((run.true_id, run.outcome, *means, means[1] - means[0]))
    return _candidate_frame(rows, [
        "true_id", "outcome", "active_near_split_positions", "active_elsewhere", "activity_dip",
    ])
