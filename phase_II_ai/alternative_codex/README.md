# Phase II CellposeSAM analysis

This notebook follows up on Phase I's observation that elongated cells were more often segmented incorrectly. It uses the Cellpose official test set and two crop-based experiments.

- **Split cells.** Compare cell-score coverage near a predicted mask break with coverage elsewhere, using a matched correctly segmented cell from the same image as a control.
- **Merged cells.** Compare the original crop with two edits, one that blurs a neighboring cell's interior and one that blurs a similarly located background region with the same footprint. A pair counts as separated when both cells receive distinct correct masks.

The notebook includes figures, tables, and interpretations from a saved run. Those interpretations describe the saved sample.

## Setup

Use Python 3.12. From this folder, install the dependencies and open the notebook.

```sh
python -m pip install -r requirements.txt
python -m jupyterlab analysis.ipynb
```

Open the notebook with the Python environment where you installed the requirements. The setup cell uses CPU by default.

## Data and checkpoint

The bundled CSVs cover 68 official test images and 7,201 annotated cells. They contain the columns needed to regenerate the candidate lists. To run the crop experiments, obtain the [official Cellpose dataset](https://www.cellpose.org/dataset) and use the same test images and instance masks as in Phase I. The notebook expects this layout.

```text
CellPose/
  official_dataset/
    test/
      000_img.png
      000_masks.png
      ...
  phase_ii_ai/
    analysis.ipynb
    elongation_analysis.py
    plotting.py
    combined_segmentation_quality_v2.csv
    combined_segmentation_quality_per_cell_v2.csv
```

Set `PROJECT_ROOT` to the directory containing `official_dataset` if you keep the dataset elsewhere. The notebook reads the CSVs alongside the Python modules.

Use the CellposeSAM `cpsam_v2` checkpoint. This command downloads it through Cellpose and prints its local path.

```sh
python -c "from cellpose.models import cache_model_path; print(cache_model_path('cpsam_v2'))"
```

The notebook defaults to `~/.cellpose/models/cpsam_v2`. Set `WEIGHTS` in the setup cell if the command prints a different path.

## Run the notebook

1. For a fresh checkout, set `PILOT = True`, `CACHE_ONLY = False`, and `REFRESH_PREDICTIONS = False` in the setup cell. Run the cells in order. The pilot limits each experiment to a few verified crops.
2. Set `PILOT = False` to use the larger sample. Review the attempt limits and the skip tables alongside the figures.
3. Set `CACHE_ONLY = True` to restrict the run to candidates with all required predictions already saved. Matching entries are reused with either cache setting. The notebook reports how many crop predictions it reused and computed.

The notebook writes generated predictions to `cache/crop_predictions/`. For a GitHub upload, include the notebook, Python modules, bundled CSVs, and setup files. Leave out the generated cache, Python bytecode, local environments, dataset files, and checkpoint weights.
