# AI reflection, Phase II

| First name | Last name | Student ID |
|---|---|---|
| Angelika | Vizintin | k12227403 |
| Askar | Abdullaev | k12133168 |

*This reflection is written by Angelika and later amplified by Askar; the detailed record is in `ai-interactions/phase_II_records.txt`.*

## Note

For Phase II, we chose different AI coding assistants within the pair (namely  - Claude Code and
ChatGPT through Codex). Both agents we Working with the same CellposeSAM model and a common basis
(Phase I results). In both cases, each tool helped with planning, implementation, debugging, and
verification. Agents suggested different questions and stratagies and worked wihtin the boundaries
of different computing constraints. We therefore could use the records to compare how each workflow
proceeded, where people had to intervene, etc.

## How AI was used (Angelika)

**Claude Code** was used throughout: to plan the analysis from the Phase I results and the lab
examples, to write the whole pipeline (per-cell tokens from 8 depths of the CellposeSAM encoder,
probes, distances, scale paths, channel analysis, rescaling experiments) and to build and refine
the interactive page. I directed the analysis, reviewed every version of the page and decided what
stayed in it.

## How AI was used (Askar)

**ChatGPT (Codex)** was used for: to read the output of Phase I and the slides from the course to
produce a list of suggestions for visualisation. After those were accepted, it was asked to write
Python machinery for preliminary processing and for checking of its consistency, including inference
wrapper, cell-to-neighbour mapping, cropping, etc. After that, AI was asked to crate a set of plotting
utilities and use them in the Jupyter notebook with explanations and comments.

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

- **Reliable routine.** AI showed its carnality to quickly create a lot of valuable comments and
  docstrings as well as assertions and test units.
- 

## Getting it right is iterative

The first versions worked, but often over-claimed or were hard to read: headings stated results
before the data existed, plots had no axis labels or keys, and some colours were hard to tell
apart for colour-blind readers. The biggest corrections came when I said I did not understand a
figure. Explaining it made the AI re-check its numbers, and twice the claim turned out to be wrong
(a comparison without a matched group, and channel correlations confounded by pooling datasets).

## How AI suggestions affected the analysis (Angelika)

| Suggestion | Decision | Why |
|---|---|---|
| Continue from the three Phase I failure groups (glioma at native scale, merged touching cells, small official cells) | Accepted | Direct continuation of Phase I |
| Linear probes per encoder depth, compared with a probe on image features | Accepted | Shows where failures become readable beyond what the image measurements already say |
| Follow the same glioma cells across input scales (scale in place of training checkpoints) | Accepted, later removed from the page (by me) | A controlled change of the input on a frozen model, but its main result (shrinking glioma images helps) was already shown in Phase I |
| Merge groups in the flow dataset | Modified | Flow has only 4 merged and 7 missed cells; merge groups moved to official and breast |
| Headline "failures become visible at block 12" | Modified (by me) | In the map, missed cells only separate at block 24; reworded to "builds up through the blocks" |
| Channels "track contrast and elongation" | Corrected | Correlations were pooled over datasets; within a dataset they mostly track cell size |
| Rescale the other datasets (my question) | Accepted, refined by AI | Their missed cells are small, so they needed enlarging, not shrinking; it does not help official, so those misses are not a size problem |
| Attribution (IG vs Occlusion) and block-24 saliency maps | Rejected (removed from the page) | I did not find them informative for understanding why the model fails on certain images |
| Colour maps, marker styles, unclear plots | Modified (by me) | Colour-blind friendly colours, markers for dataset and outcome, clearer plots in place of unclear ones |

## How AI suggestions affected the analysis (Askar)

| Suggestion | Decision | Why |
|---|---|---|
| Track the same Glioma cells across inference scales using encoder activations and saliency | Accepted for the pilot run, then set aside | Full-image inference was slow on CPU, and only one cell completed the explanation probes at both scales. This left no comparison across outcome groups. |
| Use Phase I results to match elongated split cells with correctly segmented cells from the same image | Accepted | Matching on area and eccentricity gave each split cell a comparable control. Small crops made the experiment feasible on CPU. |
| Blur the neighbor’s interior and use a same-shaped background blur as a control | Accepted | The comparison tested whether editing the neighbor changed the merge. A recovery required separate correct masks for both cells. |
| Summarize the split comparison as a positive “activity dip” | Modified after review | The sign was easy to misread. The revised plot shows coverage near the break minus coverage elsewhere, so a decrease falls below zero. |
| Save crop predictions to disk and add a cache-only mode | Accepted | Both experiments could be revisited without rerunning Cellpose for cases whose predictions were already saved. |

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
7. **Repeating earlier work as if it were new.** The glioma rescaling section restated a Phase I
   result in a new view. The AI knew the Phase I result but did not flag the overlap, so I
   removed the section.

8. **Too complex ideas.** At first, AI suggestions were too far from what we discussed in the
   VL/UE courses, so that it was even difficult to understand the gist.
9. **Overestimation of user expertise.** The first trial showed that AI assumes a bit too much
   expertise both from the user and a potential consumer that is not always true.
10. **Leaving no room for user experiments.** Sometimes AI focused on creating a complete pipeline
   while hardcoding many crucial decisions and also making it not efficient for multiple manual
   runs.

## Best practices

- When a figure is unclear, ask the AI how to read it; this exposed wrong claims.
- Make the AI verify every written claim against the numbers.
- Keep a non-learned baseline next to every probe.
- Run a small smoke test before a long computation.
- Keep the visual and interpretation decisions yourself: the AI builds fast, but did not judge
  well what a reader understands.

- Provide LLM with a list of topics and techniques that are already familiar to you so that
  it suggests something you can understand or close to that.
- Be precise in coding requirements and file management.
- Work in steps while checking that everything works after each step.
- Explicitly ask for a flexible and modular design and leaving easily accessible handles through
  the code for manual refinement.

  
