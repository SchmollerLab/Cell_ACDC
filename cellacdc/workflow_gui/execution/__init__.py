"""Execution of the workflows of the workflow GUI, from the GUI (Run
workflow) and headless (`acdc -p <workflow folder>/workflow.ini`).

Both run the saved workflow folder (`main.json` and the card files, see the
`workflow_gui` package docstring) with the same code, which never imports
Qt at module level (`acdc -p` runs without a GUI):

- `engine.py`: `Workflow` (the saved folder: cards, their content and
  connections, experiment folders, card signatures), `CardRunner` (base
  of the card types' execution), `WorkflowExecution` (prepare models
  once, then evaluate the cards on the Positions: whole runs and regions
  of outputs, see "Evaluation" below), `PreviewSession` (cards prepared
  for previews) and the files of the Save
  cards (`SAVE_CARD_FILENAMES`): `Workflow.existingSaveFiles` (the GUI asks
  before overwriting them, `acdc -p` logs them), `duplicateSaveNames`
  (Save cards that would write the same files) and `measuredOtherSegm`
  (measurements of another segmentation than the one they are saved or
  filtered with), both refused by `Workflow`.
- `data.py`: `WorkflowData` (what flows between cards, whole or a part),
  `Region` (a part of an output: frames and z-slices), `Meta` (kind and
  sizes of an output known without computing it) and `Position` (a
  Position loaded with the shared loader `load.loadData`: basename, paths,
  metadata, segmInfo, data prep ROIs).
- `cache.py`: `ResultCache` (card outputs kept between evaluations).
- `metadata.py`: the metadata of the Positions and their mismatches (see
  "Metadata of the Positions" below).
- one module of `CardRunner`s per theme: `inputs.py` (input cards),
  `images.py` (combine channels, pre-processing, z-stack, crop),
  `segmentation.py` (segment, post-process, track), `measurements.py` (set
  measurements), `saving.py` (save image, save segmentation), `preview.py`
  (the Preview card: never evaluated, runs skip it).

Conventions of the runners:

- Images and segmentations are (T, Z, Y, X) arrays (`data.to_tzyx` reads
  files with the Position's SizeT and SizeZ), measurements are DataFrames
  indexed by (frame_i, Cell_ID).
- The Position's SizeT and SizeZ are those of its metadata.csv. Sizes edited
  in an input card (`edited_sizes`, set with Metadata... in its dialog)
  replace the guesses of a Position without metadata.csv (every input card
  must give the same) and must agree with an existing metadata.csv; a 2D
  segmentation card (SizeZ 1, also for z-stack images) gives only SizeT.
- An input segmentation of the Position (`segm_<name>`) comes with its
  existing table (`acdc_output_<name>.csv`, read raw with the loaders'
  compatibility fixes), so measuring and saving it keeps its annotations;
  a browsed file has none.
- Save cards write files that fit the Position: data that a Crop card cut
  (`WorkflowData.crop`) is put back into the whole frame (zeros outside; the
  centroids of the table and the tracked lost centroids moved by the crop
  offset), and data whose frames, z-slices (images: SizeZ, segmentations:
  1 or SizeZ) or Y, X size differ from the Position's is refused. Save
  segmentation writes the table before the labels (a table open in another
  program stops the run before the segmentation is replaced). Save
  segmentation refuses Positions without metadata.csv (it would save
  guessed sizes) and end names with "segm"; both save cards refuse end
  names with other characters than the dialog allows, and two save cards
  of the same type with the same end name (also up to case).
- A runner never changes its inputs in place (the same output can feed
  several cards): copy before calling functions that do.
- Files are read and written with the shared code of the other modules
  (`load.py`, `io.py`, `myutils/image_utils.py`) and their file names.
  Only the Save cards write files: models and trackers get their data in
  memory (the delta tracker its original images, input 2 of the Track
  card, as `track(original_video=)`) and save none of their own files
  (the Track card turns TAPIR's `save_napari_tracks` off: without an
  export path it writes into the current folder). The delta tracker runs
  only its 2D model (the mothermachine one resizes the uint32
  segmentation, which OpenCV refuses).
- Errors are raised (`WorkflowError` for problems of the workflow or of the
  data) and stop the run: nothing is skipped silently. A segmentation
  without objects is valid data: Set measurements logs it and outputs a
  table without rows, which Save segmentation writes.

Evaluation (`WorkflowExecution.plan` / `execute`, used by runs and
previews):

- Regions: a request asks a `Region` of a card's output (`Region.ALL` =
  everything; frames are Position frames, z-slices those of the output's
  own Z axis). Each runner tells what its inputs must hold for a region of
  its outputs (`CardRunner.input_regions`: all by default, narrower only
  where the result equals that part of the whole result, e.g. a
  projection needs every z-slice of the frames asked) from the inputs'
  `Meta`s (`CardRunner.output_meta`, cheap: the input cards read file
  headers). A `WorkflowData` holding a part keeps the whole output's
  `SizeT`/`SizeZ` (`full_tz`) and tells what it holds (`region`);
  `subset` cuts it (views of the arrays where possible). The input cards
  read only the part asked where the file format allows it
  (`inputs.read_tzyx`); Segment and Post-process compute the frames asked
  (every z-slice of them), Track every frame, Set measurements the frames
  asked (`cli.ComputeMeasurementsKernel.run(frames=)`); cards whose result
  depends on every frame of the annotations of their input (`Meta.table`,
  `Meta.cell_cycle`; Set measurements: its columns depend on the frames
  of the table measured) ask it whole.
- Plan: downstream first, each card is asked the union of what its readers
  and the requests ask, so an output read by several cards is computed
  once; a card whose asked outputs the cache holds is not computed and
  asks nothing upstream. A run asks every card to run whole
  (`(card_id, None)`): with a cache, cards whose readers find all they
  need in it are not computed again (also when the readers were taken
  from the cache: the outputs they read are then looked up whole); Save
  cards always run. Runs leave out the cards whose runner does not run
  (`CardRunner.runs`: the Preview card) and the cards that only they read
  (`Workflow.runOrder`): they are not prepared (models), asked or
  computed, and the progress counts only the others, but their input
  cards still check and set the sizes of each Position
  (`WorkflowExecution.preparePosition`), as in previews. A workflow
  without other cards (e.g. Input image -> Preview) has nothing to run:
  `WorkflowExecution.run` raises `WorkflowError`.
- Execute: upstream first, only the computed cards, each once, with their
  inputs cut to what they asked; each output is stored in the cache (if
  given) and kept only until its last reader ran, except the requested
  ones. Every card of the plan gets a `NodeInfo` (computed, cached, error,
  aborted; regions, output shapes, time) in `WorkflowExecution.nodeInfo`
  ({(images_path, card_id): latest}); runs log and report progress per
  card as before.
- Signatures (`Workflow.signatures`): a hash of each card (type, choice,
  content, connected ports: `own_signature`), of the signatures of its
  inputs, of its `file_dependencies` (`file_stat`: content of small
  files, else (also folders) mtime and size; the files the Position reads
  when it loads,
  `Position.loadedFileStats`, as they were then) and of the Position (its
  Images folder and loaded metadata values, not metadata.csv, to which
  saves add rows). Results are cached by (signature, output port): a changed
  card changes its signature and those downstream, so their results are
  never used again (invalidation), and `ResultCache.retain` frees them.
- Cache (`ResultCache`): thread-safe, least recently used results dropped
  beyond its byte budget (a quarter of the RAM; an array that a card
  passes on unchanged counts once), stored arrays read-only
  (a runner writing into its input fails loudly); `regions` lists what it
  holds for a signature (the GUI's cache marks). The headless run uses
  none.
- Previews (`PreviewSession`): on the GUI thread `plan` (once per
  request), `cardsToPrepare` (the cards the plan computes that are not
  prepared) and `prepare` (a card whose preparation is cancelled or fails
  is released, so the next preview prepares it again); in a worker
  `evaluate` of that plan (its cached results are its own references, so
  the cache can drop them meanwhile); `update` takes a new snapshot of the
  workflow and releases only the prepared cards whose own signature
  changed.

Metadata of the Positions (`metadata.py`, without Qt):

- `collect` reads, for every Position, its metadata.csv and the headers of
  its files (never the pixels; `data.file_shape`): SizeT, SizeZ, SizeY,
  SizeX, PhysicalSizeX/Y/Z and TimeIncrement with where each value comes
  from (metadata.csv; the image: SizeY, SizeX, which the runs read there
  also when metadata.csv has them, and SizeT, SizeZ guessed without
  metadata.csv by `load.guess_SizeT_SizeZ`; the last metadata entered,
  `load.last_entries_metadata_path`, shared by all experiments; the
  default 1), as `load.loadData` reads them for the runs; the shape of
  the first channel file, the channels, the segmentations with their 2D or
  3D file, the data prep files (ROI table and its ROI IDs, free-hand ROI,
  the image files that segmInfo.csv has rows of, aligned images). A raw
  file linked by symlink.ini has no header: with metadata.csv its shape
  (and SizeY, SizeX) stays unknown, without it is read from the pixels
  (to guess SizeT, SizeZ). A Position whose files cannot be read gets its
  error. The folders are listed a few times per Position: the window
  collects again before each explicit validation.
- `data_mismatches` (levels 'warning', 'info'): Positions that cannot be
  read, without metadata.csv or with values from the fallbacks, sizes
  that do not fit the image (also SizeY, SizeX of metadata.csv), values
  that differ between the Positions (SizeT only 'info': video lengths
  often differ; compared as shown, 6 significant digits; values from the
  last metadata entered or the defaults are reported as such, not
  compared), channels and segmentations missing in some Positions or 2D
  in some and 3D in others. PhysicalSizeZ counts only for z-stacks,
  TimeIncrement only for time-lapses.
- `workflow_issues` of a `Workflow` on every Position: errors (level
  'error') are the cases its run refuses, found before running: sizes
  edited in the input cards that disagree with a Position's metadata.csv
  or with each other (`CardRunner.preparePosition` on a Position made of
  the collected sizes; one error per card and message, naming the
  Positions), and for the cards that runs run, input channels and
  segmentations missing in some Positions, z-slices of the z-stack card
  beyond a Position's SizeZ (single plane or browsed), browsed z-slices
  that are not one per frame of a Position, segmInfo.csv missing (or
  without the rows of the input channel, for inputs straight from an
  image input card) or the data prep ROI table (or its ROI) missing where
  the z-stack or crop mode reads them, Save segmentation in Positions
  without metadata.csv. Warnings: parameters of the Segment and Track
  cards named like a metadata.csv row (their dialogs take the first
  Position's value as default) whose value differs from a Position's (to
  the 6 decimals that the dialogs keep).
- Nothing here blocks a run: the window shows the data mismatches after
  loading, the workflow errors as validation issues (which block Run, as
  the run would stop there) and the warnings in the validation (Run asks
  "Run anyway?"), also the Positions that cannot be read
  (`unreadable_positions`: a run stops there, after the Positions before
  them); `acdc -p` logs all of them (`report_lines`) before running as
  before.
"""
