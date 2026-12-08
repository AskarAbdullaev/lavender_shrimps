"""Does telling Cellpose a different cell size rescue the cells it misses, and what does it cost?

Glioma cells are large (median 79 px), so their runs shrink the image (d = 60..120). Official and
breast failures are small (median 14-18 px, found cells 24-26 px), so their runs enlarge it
(d = 20, 15: the image is resized by 30 / d). For each dataset and scale this compares every
annotated cell's outcome with its outcome at the native scale (Phase I base run):

  - rescued: missed (or merged) at native, found at this scale
  - lost:    found at native, not found at this scale

and splits the result by cell size, because a single image-wide scale helps small cells and can hurt
large ones in the same image.

    python 27_rescale.py

Needs the Phase I runs out/runs/<dataset>_d<d>/objects.parquet (02_infer.py + 03_match.py).
Output: out/rescale/transitions.parquet, out/rescale/summary.parquet
"""
import pandas as pd

from common2 import OUT, P1_OUT

SCALES = {"glioma": [60, 80, 100, 120], "official_test": [20, 15], "breast": [20, 15]}
SIZE_BINS = [0, 15, 20, 30, 60, 1e9]
SIZE_LABELS = ["<15 px", "15-20 px", "20-30 px", "30-60 px", ">60 px"]


def gt(run_dir, ds):
    o = pd.read_parquet(run_dir / "objects.parquet")
    return o[(o.kind == "gt") & (o.dataset == ds)][["image_id", "label", "outcome"]]


def main():
    dest = OUT / "rescale"
    dest.mkdir(parents=True, exist_ok=True)
    feats = pd.read_parquet(P1_OUT / "object_features.parquet").query("kind == 'gt'")[["image_id", "label", "diameter"]]
    rows = []
    for ds, ds_scales in SCALES.items():
        base = gt(P1_OUT, ds).merge(feats, on=["image_id", "label"], how="left").rename(columns={"outcome": "native"})
        base["size"] = pd.cut(base.diameter, SIZE_BINS, labels=SIZE_LABELS, right=False)
        for d in ds_scales:
            run = P1_OUT / "runs" / f"{ds}_d{d}"
            if not (run / "objects.parquet").exists():
                print("skip", run.name)
                continue
            t = base.merge(gt(run, ds).rename(columns={"outcome": "scaled"}), on=["image_id", "label"])
            t["dataset"], t["scale"] = ds, f"d{d}"
            rows.append(t)
    t = pd.concat(rows, ignore_index=True)
    t.to_parquet(dest / "transitions.parquet")

    def summarise(g):
        found_n, found_s = g.native == "correct", g.scaled == "correct"
        return pd.Series(dict(
            n=len(g),
            found_native=found_n.mean(), found_scaled=found_s.mean(),
            missed_native=(g.native == "missed").mean(), missed_scaled=(g.scaled == "missed").mean(),
            n_missed_native=int((g.native == "missed").sum()),
            rescued_missed=(found_s[g.native == "missed"]).mean() if (g.native == "missed").any() else float("nan"),
            n_merged_native=int((g.native == "merged").sum()),
            rescued_merged=(found_s[g.native == "merged"]).mean() if (g.native == "merged").any() else float("nan"),
            n_found_native=int(found_n.sum()),
            lost_found=(~found_s[found_n]).mean() if found_n.any() else float("nan"),
        ))

    by_all = t.groupby(["dataset", "scale"]).apply(summarise, include_groups=False).reset_index()
    by_all["size"] = "all"
    by_size = t.groupby(["dataset", "scale", "size"], observed=True).apply(summarise, include_groups=False).reset_index()
    s = pd.concat([by_all, by_size], ignore_index=True)
    s.to_parquet(dest / "summary.parquet")
    pd.set_option("display.width", 220, "display.max_columns", 20)
    print(by_all.round(3).to_string())
    print(by_size[by_size.dataset != "glioma"].round(3).to_string())


if __name__ == "__main__":
    main()
