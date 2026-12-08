# AI reflection, Phase II

| First name | Last name | Student ID |
|---|---|---|
| Angelika | Vizintin | k12227403 |
| Askar | Abdullaev | k12133168 |

*This reflection is written by Angelika; the detailed record is in `ai-interactions/phase_II_records.txt`.*

## How AI was used

**Claude Code** was used throughout: to plan the analysis from the Phase I results and the lab
examples, to write the whole pipeline (per-cell tokens from 8 depths of the CellposeSAM encoder,
probes, distances, scale paths, channel analysis, rescaling experiments) and to build and refine
the interactive page. I directed the analysis, reviewed every version of the page and decided what
stayed in it.

## Strengths

- **Coding.** The pipeline and the interactive page are more than I could have implemented on my
  own in the time available.
- **Broader ideas.** Working alone I would probably have stayed with the examples shown in the lab.
  The AI mapped those techniques onto our model and suggested further ones: probes compared against
  an image-feature baseline, following the same glioma cells across input scales, and rescaling
  the other datasets.
- **Fast extra experiments.** When I asked whether rescaling would also help the other datasets,
  the AI ran the new inference and analysis within the same session and reported a clear,
  negative result.

## Getting it right is iterative

The first versions worked, but often over-claimed or were hard to read: headings stated results
before the data existed, plots had no axis labels or keys, and some colours were hard to tell
apart for colour-blind readers. The biggest corrections came when I said I did not understand a
figure. Explaining it made the AI re-check its numbers, and twice the claim turned out to be wrong
(a comparison without a matched group, and channel correlations confounded by pooling datasets).

## How AI suggestions affected the analysis

| Suggestion | Decision | Why |
|---|---|---|
| Continue from the three Phase I failure groups (glioma at native scale, merged touching cells, small official cells) | Accepted | Direct continuation of Phase I |
| Linear probes per encoder depth, compared with a probe on image features | Accepted | Shows where failures become readable beyond what the image measurements already say |
| Follow the same glioma cells across input scales (scale in place of training checkpoints) | Accepted | A controlled change of the input on a frozen model |
| Merge groups in the flow dataset | Modified | Flow has only 4 merged and 7 missed cells; merge groups moved to official and breast |
| Headline "failures become visible at block 12" | Modified (by me) | In the map, missed cells only separate at block 24; reworded to "builds up through the blocks" |
| Channels "track contrast and elongation" | Corrected | Correlations were pooled over datasets; within a dataset they mostly track cell size |
| Rescale the other datasets (my question) | Accepted, refined by AI | Their missed cells are small, so they needed enlarging, not shrinking; it does not help official, so those misses are not a size problem |
| Attribution (IG vs Occlusion) and block-24 saliency maps | Rejected (removed from the page) | I did not find them informative for understanding why the model fails on certain images |
| Colour maps, marker styles, unclear plots | Modified (by me) | Colour-blind friendly colours, markers for dataset and outcome, clearer plots in place of unclear ones |

## Failure patterns

1. **Stating results before checking them.** Headings drafted before the data, the earliest
   probe signal reported as the visible change, and a result from two datasets generalised to all.
2. **Unfair comparisons.** No matched comparison group, and correlations over pooled datasets.
   The AI found both only after I asked about a figure I did not understand.
3. **Acting before measuring.** Code changed for an assumed bottleneck; a crashed run reported
   as a success.
4. **Correct but unreadable figures.** Missing axis labels, keys and explanations; the AI did not
   flag this itself.
5. **Analyses that do not answer the question.** The attribution and saliency views were
   technically sound but did not help me understand the failures.
6. **Deliverables that only work on the AI's machine.** The page pushed to GitHub was empty when
   downloaded, because its data had been excluded from the repository and the AI never tested it
   from there. Fixed with a single-file version of the page.

## Best practices

- When a figure is unclear, ask the AI how to read it; this exposed wrong claims.
- Make the AI verify every written claim against the numbers.
- Keep a non-learned baseline next to every probe.
- Run a small smoke test before a long computation.
- Keep the visual and interpretation decisions yourself: the AI builds fast, but did not judge
  well what a reader understands.
