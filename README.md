# lavender_shrimps
AI and Visualisation Group Project (VIS4AI). We study where and why the cell-segmentation model
**CellposeSAM** (`cpsam_v2`, Cellpose 4.2.1.1) fails on four microscopy datasets.

## Team and pairs

| Phase | Non-AI pair | AI-aided pair |
|---|---|---|
| Phase I: how does the model behave? | Angelika Vizintin, Askar Abdullaev | Bernhard Ruhm, Hettikankanamalage Sanduni Keshala Hettikankanama |
| Phase II: what did the model learn? | Bernhard Ruhm, Hettikankanamalage Sanduni Keshala Hettikankanama | Angelika Vizintin, Askar Abdullaev |

Student IDs and GitHub users are in `team-info.json`, the workload split in `workload.json`.

## Project structure

```
lavender_shrimps/
├── README.md                    this file
├── team-info.json, workload.json
│
├── preprocessing.ipynb          Phase I, non-AI pair: model inference -> segmentation-quality table
├── preprocessing_v2.ipynb       (second version of the same)
├── combined_segmentation_quality*.csv(.zip)   resulting quality tables (per image / per cell)
├── msclip_embeddings.npy        Phase I, non-AI pair: MS-CLIP image embeddings
├── msclip_embeddings_image_ids.csv            image ids for the rows of the embeddings
├── phase_I_non_ai/              Phase I, non-AI pair: notebooks, plots, environment
│
├── phase_I_ai/                  Phase I, AI-aided pair: pipeline + interactive atlas (see its README)
├── ai_reflection_midpoint.md    Phase I, AI-aided pair: reflection on AI use
│
├── phase_II_non_ai/             Phase II, non-AI pair: notebook (phase_II.ipynb), helper modules, figures
├── phase_II_ai/                 Phase II, AI-aided pair: pipeline + interactive page (see its README)
├── ai_reflection_phase_II.md    Phase II, AI-aided pair: reflection on AI use
│
└── ai-interactions/             detailed records of AI use
    ├── phase_I_records.txt      Phase I, AI-aided pair
    └── phase_II_records.txt     Phase II, AI-aided pair (one record per member)
```

The datasets themselves and all generated outputs (`phase_I_ai/out/`, `phase_II_non_ai/out/`, `phase_II_ai/out/`,
`phase_II_ai/page/data/`) are not in the repository; they are listed in the `.gitignore` files and
are rebuilt by each folder's pipeline.

## Phase I: how does the model behave?

- **Non-AI pair** (`phase_I_non_ai/`, root notebooks and tables): segmentation-quality metrics per
  dataset, image features, best and worst examples, and MS-CLIP image embeddings projected to 2D.
- **AI-aided pair** (`phase_I_ai/`): every annotated cell (47,428 in four datasets) gets an outcome
  (correct, inaccurate boundary, merged, split, missed) and input features; an interactive atlas
  shows them on a UMAP map with the images. Found three failure groups: glioma cells missed at their
  native scale, touching cells merged, and small cells missed in the official test set.
  Page: https://claude.ai/artifact/VA64KU6UADvuHJWjhPpCX9

## Phase II: what did the model learn?

- **Non-AI pair** (`phase_II_non_ai/`): `phase_II.ipynb` takes 500 random cells each of glioma found, glioma missed and official test (from the
  Phase I outcomes), averages the encoder's patch vectors under each cell mask and
  shows them as a UMAP, a linear probe per block (found vs. missed glioma 
  embedding) and PCA colour maps of the patch vectors. Needs the
  `phase_I_ai` pipeline to have been run first.
- **AI-aided pair** (`phase_II_ai/`): opens the encoder of CellposeSAM to follow the Phase I failure
  groups through the network. Techniques: per-cell representations at 8 depths with linear probes
  against an image-feature baseline, kNN purity and distances between groups (aligned UMAP),
  rescaling tests for the official and breast sets (glioma rescaling was already covered in
  Phase I), and channels that separate failed from found cells. Details and rebuild steps in
  `phase_II_ai/README.md`.
  Page: https://claude.ai/artifact/J3SpVD4Xust5V5bsnFCXVa?sk=jIS1CVG93ySYpT8ZKChqKw
  (offline: download `phase_II_ai/page/standalone.html` and open it in a browser)

## Documentation of AI use

- Phase I: `ai_reflection_midpoint.md` (reflection) and `ai-interactions/phase_I_records.txt`
  (prompts, decisions, failure patterns).
- Phase II: `ai_reflection_phase_II.md` (reflection) and `ai-interactions/phase_II_records.txt`
  (prompts, decisions, failure patterns and best practices, one record per member).

Model:
------

cellpose

url: http://www.cellpose.org

citation: Cellpose: a generalist algorithm for cellular segmentation
Carsen Stringer, Michalis Michaelos, Marius Pachitariu
bioRxiv 2020.02.02.931238; doi: https://doi.org/10.1101/2020.02.02.931238


Datasets:
---------

Datasets 1–4 are the ones analysed in both phases; 5 was a candidate at the start.

1. Official dataset:

url: http://www.cellpose.org/dataset

citation:

description: 540 fluorescent rob images (512 × 383 pixels) with 16-bit masks as a training data. 

2. Breast Cancer Dataset

url: https://zenodo.org/records/4034976

citation: Guillaume Jacquemet. (2020). Combining StarDist and TrackMate example 1 - Breast cancer cell dataset (Version 1) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.4034976

description: Contains a StarDist example training dataset, a test dataset, and the StarDist model generated using ZeroCostDL4Mic. 72 Paired microscopy images (fluorescence) and corresponding masks. 1024x1024 (Pixel size: 634 nm). 16-bit for fluorescence and 8 and 16-bit for the masks.

3. Flow chamber dataset

url: https://zenodo.org/records/4034939

citation: Gautier Follain, & Guillaume Jacquemet. (2020). Combining StarDist and TrackMate example 3 - Flow chamber dataset (Version 1) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.4034939

description: Contains a StarDist example training dataset, a test dataset, and the StarDist model generated using ZeroCostDL4Mic. 1024x1024 pixels, 8-bit for brightfield images and 8 and 16-bit for the masks. 58 training instances.

4. Glioma C6 dataset for cell segmentation

url: https://zenodo.org/records/15083188

citation: Ilyukhin, D., Malashin, R., Pashkevich, S., Volkov, A., Yachnaya, V., Denisov, A., & Mikhalkova, M. (2025). Glioma C6 dataset for cell segmentation (Version 1.1) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.15083188

description: Training and test images of Glioma C6 cells imaged using phase-contrast microscopy for the task of cell segmentation. 2592 × 1944 pixels, 8-bit. 31 training instances.

5. SegPC-2021-dataset

url: https://www.kaggle.com/datasets/sbilab/segpc2021dataset

citation: Anubha Gupta, Ritu Gupta, Shiv Gehlot, Shubham Goswami, April 29, 2021, "SegPC-2021: Segmentation of Multiple Myeloma Plasma Cells in Microscopic Images", IEEE Dataport, doi: https://dx.doi.org/10.21227/7np1-2q42.

description: Segmentation of Multiple Myeloma Plasma Cells in Microscopic Images. The dataset consists of a total of 298 images.
