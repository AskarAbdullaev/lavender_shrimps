# Phase II (AI-aided pair): inside CellposeSAM

Phase I found three groups of cells that `cpsam_v2` gets wrong: glioma cells at their native scale
(mostly missed), touching cells (merged), and small cells in the official test set (missed). This
folder looks inside the model to see where and why those cells are lost.

Interactive page: https://claude.ai/artifact/J3SpVD4Xust5V5bsnFCXVa?sk=jIS1CVG93ySYpT8ZKChqKw

Offline: download `page/standalone.html` and open it in a browser; it holds all data and images
(about 3 MB). `page/index.html` is the same page but loads `page/data/`, which is not in the
repository and is rebuilt by `50_page_data.py` (that script also rewrites `standalone.html`).

| Step | Script | Question | Technique (course slide) |
|---|---|---|---|
| 1 | `10_embeddings.py` | — | per-cell tokens from 8 depths of the encoder (input, blocks 4–24, neck) |
| 2 | `20_layers.py` | At which depth do failed cells become different from found ones? | linear probes per layer vs. a probe on input features; kNN purity; centroid distance heatmaps; UMAP per layer (ChannelExplorer, Alsallakh et al.) |
| 3 | `25_trajectories.py` | Does rescaling move glioma cells to where found cells live? | the same cell at 5 input scales as a path (ProjectionPathExplorer, with scale in place of training time). *Run, but not shown on the page: that glioma rescaling turns misses into finds was already shown in Phase I.* |
| 3b | `27_rescale.py` | Does another assumed cell size rescue missed cells in the other datasets, and what does it cost? | per-cell outcome at native vs rescaled input (glioma shrunk, official and breast enlarged), by cell size |
| 4 | `30_channels.py` | Which channels separate the groups and what do they respond to? | effect size per channel, top-activating cells with the channel's map (Neurocartography, Alsallakh et al.) |
| 5 | `40_attribution.py` | Which pixels decide that a cell is a cell? | Integrated Gradients and Occlusion on the cell-probability output, summarised by cell geometry, and their agreement (Lapuschkin et al., Visagreement). *Run, but not shown on the page: not informative enough for the failures.* |
| 5b | `45_block24.py` | What does the last encoder block use, cell by cell, for found, missed and merged cells? | gradient × activation at block 24 on random example cells, with the predicted outlines. *Run, but not shown on the page.* |
| 6 | `50_page_data.py` | — | writes `page/data/` and the single-file `page/standalone.html` for the interactive page |

## Rebuild

Needs the Phase I outputs (`phase_I_ai/out/`, see `phase_I_ai/README.md`) and an NVIDIA GPU. The
environment used is the project's `msclip` conda env (cellpose 4.2.1.1, as in Phase I) plus
`pyarrow` and `captum`.

```bash
cd pipeline
python 10_embeddings.py                       # base run, ~47k cells
for r in glioma_d60 glioma_d80 glioma_d100 glioma_d120; do python 10_embeddings.py --run $r; done
python 20_layers.py
python 25_trajectories.py
python 27_rescale.py                          # needs the Phase I runs listed below
python 30_channels.py
python 40_attribution.py --per-group 80
python 50_page_data.py
python -m http.server 8768 --bind 127.0.0.1 --directory ../page
```

Extra Phase I runs used here (same scripts as Phase I, new run folders only):

```bash
cd ../../phase_I_ai/pipeline
python 02_infer.py --dataset glioma --diameter 120 --run glioma_d120 && python 03_match.py --run glioma_d120
for ds in official_test breast; do for d in 15 20; do
  python 02_infer.py --dataset $ds --diameter $d --run ${ds}_d$d && python 03_match.py --run ${ds}_d$d
done; done
```

## Checks

- **Token-to-cell mapping.** The embedding step reuses `CellposeModel.eval`, so normalisation,
  rescaling and tiling are exactly those of Phase I. Pooling the model's own cell-probability output
  through the same mapping reproduces the returned probability map to within 0.005 for cells away
  from the image border (border tokens also contain padding).
- **Precision.** Phase I ran in bfloat16 (the cellpose default). Attribution uses fp32 weights with
  bfloat16 autocast; `f_x` in `out/attr/cells.parquet` records the explained value for each cell.
