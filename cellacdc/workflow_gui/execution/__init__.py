"""Execution of the workflows of the workflow GUI, from the GUI (Run
workflow) and headless (`acdc -p <workflow folder>/workflow.ini`).

Both run the saved workflow folder (`main.json` and the card files, see the
`workflow_gui` package docstring) with the same code, which never imports
Qt at module level (`acdc -p` runs without a GUI):

- `engine.py`: `Workflow` (the saved folder: cards, their content and
  connections, experiment folders), `CardRunner` (base of the card types'
  execution) and `WorkflowExecution` (prepare models once, then run every
  card on every Position, upstream cards first, keeping each output only
  until the last card that reads it ran), and the files of the Save
  cards (`SAVE_CARD_FILENAMES`): `Workflow.existingSaveFiles` (the GUI asks
  before overwriting them, `acdc -p` logs them), `duplicateSaveNames`
  (Save cards that would write the same files) and `measuredOtherSegm`
  (measurements of another segmentation than the one they are saved or
  filtered with), both refused by `Workflow`.
- `data.py`: `WorkflowData` (what flows between cards) and `Position` (a
  Position loaded with the shared loader `load.loadData`: basename, paths,
  metadata, segmInfo, data prep ROIs).
- one module of `CardRunner`s per theme: `inputs.py` (input cards),
  `images.py` (combine channels, pre-processing, z-stack, crop),
  `segmentation.py` (segment, post-process, track), `measurements.py` (set
  measurements), `saving.py` (save image, save segmentation).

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
- Errors are raised (`WorkflowError` for problems of the workflow or of the
  data) and stop the run: nothing is skipped silently. A segmentation
  without objects is valid data: Set measurements logs it and outputs a
  table without rows, which Save segmentation writes.
"""
