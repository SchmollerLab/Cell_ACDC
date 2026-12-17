# CLAUDE.md: workflow GUI

Rules and pitfalls for `cellacdc/workflow_gui/` (`WorkflowGui`, `workflow_gui/main_window.py`; the package docstring `workflow_gui/__init__.py` is the spec; work in progress, PR #1067). Claude Code loads this file when it reads a file in `cellacdc/workflow_gui/`. The repository-wide rules are in the root `CLAUDE.md`, also those of the shared dialogs the cards use (under "Workflow GUI").

## Cards

- Cards (`workflow_gui/cards.py`, one `WorkflowBaseFunctions` subclass per card, identified by `card_key`) open dialogs that mostly subclass shared dialogs (`workflow_gui/dialogs/`), so changes to those shared dialogs can break the cards: `tests/test_workflow_gui.py` builds every card's preview and dialog.
- The Segment and model tracker cards' content is the shared recipe of `QDialogModelParams` (`entireRecipeConfigPars` / `loadRecipeFromConfigPars`, with the `<model>.additional_segm_params` toggles, among them input 2 as second channel, which gives the card its input 2): keep new dialog state in it; parameters named like metadata keys start from `metadata.csv` and then keep the card's value (`SegmModelParamsDialogWorkflow` drops `isMetadataValue`, which `loadLastSelection` skips).
- The Segment card reads model parameters through `ModelExecution` (the model's environment), as the segmentation module does.

## Data

- The window loads only its first Position, as the segmentation module does (`WorkflowGui._loadFirstPosition`: channel file → `loadData` → `getBasenameAndChNames` → `buildPaths` → `loadImgData` → `loadOtherFiles(load_metadata=True)`), so SizeY/SizeX come from the image (metadata.csv of the data structure has none): `loadData` takes a channel file, never an Images folder.
- Input cards (`WorkflowInputDataDialog`, class docstring) take an option's sizes from that posData (read again unless edited in `QDialogMetadata`; `<end name>_isSegm3D` False -> SizeZ 1) and a browsed file's from its own folder.
- The metadata of every Position (`execution/metadata.py`, headers only) is collected by `initData`; its prompt after loading (`_warnPositionsMetadata`) is patched out in `test_workflow_gui.py` (autouse `noMetadataPrompt`, minimal metadata.csv there), and the validation's per-Position issues are cached per `_captureWorkflowState` because each snapshot (temp files) costs tens of ms on Windows.

## Saving and undo

- Saved workflows (`main.json`) store card titles and `card_key`, never class names; saving replaces only the files of the previous save.
- Undo states hold each card's confirmed content (`WorkflowCardZoneWidget._confirmed_content`: set at creation, load and OK), never a dialog's live content, and leave out cards whose first dialog is pending; a confirmed card choice that new data lacks is kept and reported invalid (red card), never replaced silently.

## Runs

- Runs (Run workflow, `acdc -p <folder>/workflow.ini` via `_run.run_cli`) execute the saved folder with the Qt-free `workflow_gui/execution/` (spec: its docstring; one `CardRunner` per `card_key`), in the GUI through `workers.WorkflowRunWorker`. Runners pass `WorkflowData` ((T, Z, Y, X) arrays; build outputs with `dataclasses.replace(input, ...)` so that `crop`, `table` and `tracked_lost_centroids` follow): cards that change the objects drop the table (logged), cards with several inputs check `data.same_crop`, and the Save cards write only files that fit the Position (crops padded back), never outside its Images folder.
- The validation reports unconnected outputs (only the Save cards write files): tests expecting a valid workflow connect a Save card, and tests globbing a saved workflow's `*.ini` card files must skip `workflow.ini`.

## Previews

- Previews (`workflow_gui/preview.py`; spec: both package docstrings) and runs share one evaluator (`engine.WorkflowExecution.plan`/`execute`): a card computes only the frames/z-slices asked (`data.Region`); a runner narrows `input_regions` only where the partial result equals the full result's subset (`tests/test_workflow_regions_*.py` compare both: extend them for new cards or modes), else asks `Region.ALL`, and partial outputs set `frames`/`z_slices`/`full_tz` (frame lookups through `data.frame_indices`, never 0..len).
- Cached results (`execution/cache.py`) are keyed by signatures of the card content, the inputs' signatures, `file_dependencies` and the Position as loaded (`Position.loadedFileStats`): anything new a card's result depends on (a file it reads, a user setting) must enter its signature, or previews and runs reuse stale results; cached arrays are read-only (runners never write into their inputs).
- `ComputeMeasurementsKernel.run(frames=)` needs `segm_data`/images indexed by Position frame, with frames f-1 and f+1 present.
- Card dialogs emit OK before they hide: code that needs every dialog closed reacts to their Hide event (`WorkflowCardZoneWidget.eventFilter`); undo/redo keep the card IDs (the preview is keyed by them).
