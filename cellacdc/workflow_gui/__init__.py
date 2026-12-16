"""Workflow GUI: build image analysis workflows from cards on a canvas
(launcher button "Automatic workflow: launch workflow module...").

The user drags cards from the sidebar onto the canvas and connects the output
circles of a card to the input circles of others. Each card is a processing
step (input image or segmentation, combine channels, pre-processing, z-stack
manipulation, cropping, segmentation, tracking, post-processing, set
measurements, save image, save segmentation) whose parameters are set in its
dialog, or the Preview card (sidebar group "Preview": shows the image,
segmentation or measurements connected to its input; runs skip it, see
"Previews"). Only the save cards write files: "Save image" saves an image
as a new channel `<basename><end name>.tif`, "Save segmentation" saves a
segmentation as `<basename>segm_<end name>.npz` (and its table, e.g. the
measurements of its optional input 2 or the existing table of an input
segmentation, as `<basename>acdc_output_<end name>.csv`) into each Position;
their dialogs ask the end name in the shared file name dialog
(`filenameDialog`) and warn about the channels and segmentations of any
loaded Position that it would overwrite. The saved files always fit the
Position (details: the `execution` package docstring).

Modules (paths relative to this package):

- `main_window.py`: `WorkflowGui`, the window (toolbar, menus, log, undo and
  redo, loading experiment folders, saving, loading, validating and running
  workflows) and `FUNCTIONS_TO_ADD`, the cards of the sidebar.
- `widgets.py`: the canvas (`WorkflowZone`), the sidebar (`WorkflowSidebar`),
  the cards on the canvas (`WorkflowCardZoneWidget`) with their input/output
  circles and the connection lines.
- `cards.py`: one `WorkflowBaseFunctions` subclass per card type (`card_key`,
  title, inputs and outputs, accepted input types): creates the card's
  dialog, renders its preview and passes the connected input types to it.
- `dialogs/`: the dialogs of the cards, by theme (`input_data.py`,
  `preprocessing.py`, `segmentation.py`, `measurements.py`, `saving.py`,
  `preview.py`),
  mostly subclasses of the shared dialogs that save and load their content
  (`saveContent` / `loadContent`) and stay open as tool windows, and the
  table of the metadata of the Positions (`metadata.py`).
- `data_types.py`: the data types that flow between cards (`WfImageDC`,
  `WfSegmDC`, `WfMetricsDC`) with their sizes. An input takes one
  connection; connections between incompatible types are reported (and
  blink) by the workflow validation (toolbar button); a card's outputs
  follow its inputs.
- `preview.py`: the previews of the card outputs (`WorkflowPreview`, the
  window's `preview`) and the preview window (`WorkflowPreviewWindow`).
- `execution/`: running a saved workflow, without Qt (spec: its package
  docstring); `workers.py` runs it, and evaluates the previews, in a
  QThread for the window.

The workflow validation (toolbar button, also before a run) reports invalid
selections, required inputs not connected (the input of the Preview card is
optional), outputs not connected (open ends: only the save cards save
results; an output read only by a Preview card is connected), connections
between incompatible types, stale feature selections, Save cards of the
same type with the same confirmed end name (ignoring the case: they would
write the same files), measurements of another segmentation than input 1
of a Save segmentation or Post-process card
(`execution.engine.measuredOtherSegm`, also refused by `acdc -p`), loops
and the errors of the workflow on the loaded Positions
(`execution.metadata.workflow_issues`: the run would stop there, e.g. a
z-slice beyond a Position's SizeZ). Its warnings (model parameters named
like a metadata.csv row that differ from a Position's, Positions that
cannot be read: the run stops there) are shown too (the
toolbar button counts them when there are no issues) but do not block:
Run asks "Run anyway?" first (the messages in its details). The issues are
computed again only when the data or what a save writes changed (every
card, also one whose first dialog is open, with its dialog's content, and
the connections); the label is refreshed after every change, OK and
Cancel of a dialog and data load, and Run and a click on the label read
the metadata of the Positions again (the user may have fixed the files
meanwhile; if it changed, the preview loads its Position again and an
open table of the metadata is shown again).

Metadata of the Positions: the dialogs take their sizes and defaults from
the first Position, while every Position runs with its own metadata.
Loading data (New, Load Workflow with its folders, Open New Image Folder)
reads the metadata.csv and file headers of every Position
(`execution.metadata.collect`, spec: the `execution` package docstring),
logs the mismatches and shows the warnings in one prompt (their number in
the text, the messages in its details; "Show metadata table..." opens the
table). "Metadata of the Positions..." (File menu, enabled with loaded
Positions) shows a read-only table, Positions by fields (value per cell,
its source in the tool tip, mismatching cells highlighted), with the
mismatches below it; loading other data closes it.

"Run workflow..." (toolbar, File menu, Ctrl+R) refuses while a card dialog
is open (as Save does: the checks would read its unconfirmed content) and a
workflow with issues, and asks to save unsaved changes first: a run reads
the saved folder,
with the same code as `acdc -p <workflow folder>/workflow.ini` (`_run.run_cli`)
runs it without the GUI. If files that the Save cards write already exist in
any Position (`execution.engine.Workflow.existingSaveFiles`, also for a
loaded workflow or new data), it asks once whether to overwrite them (Cancel
stops the run; `acdc -p` logs each one). The cards are prepared on the GUI
thread (models may ask questions; a cancel stops the run), run in a worker
thread with a progress window (Ctrl+Alt+C stops the run after the current
card) and released at the end, also after errors; the window refuses to
close from Run workflow... until the run ended; the end of the run is
reported in a message (the problem of the workflow or its data, or the
error, whose traceback is logged).

A workflow is saved to a folder: `main.json` lists the cards (`kind` = card
title, `card_key`, position, `save_path` of the card's settings file) and
the connections (`from`/`to` card id and port), plus the selected experiment
folders; each card writes its dialog content next to it, and `workflow.ini`
(`[workflow] type`, next to main.json) lets `acdc -p` run it. Saving
copies the previous workflow's files (its `main.json`, `workflow.ini` and the
card files it lists) to `backups/workflow_<timestamp>` (the last 5 are kept)
and replaces them; other files and folders of the save folder are never
touched. The card files are
written to a temporary folder first: a card that cannot be saved leaves the
previous save as it is (the user is warned).

Previews (the eye button of a card with outputs or "Preview output..."
in its menu, once data is loaded; on the Preview card they open the
output connected to its input, or say that none is until one is
connected) show a frame and
z-slice of a card's output on a loaded Position (default: the first
one) in the image viewer of `plot.imshow` (`ImShow`, embedded): the
image (gray, automatic levels) or the labels (colored by ID), with the
pixel values on hover, or the rows of the frame of a measurements table
(above the viewer's frames scroll bar). The viewer's scroll bars choose
the frame and z-slice (numbered from 1, hidden for a single one; its MAX
checkbox shows the maximum projection of the z-slices of the frame,
which asks all of them), and its status bar tells the cards computed and
taken from the cache, and the error (`WorkflowError` text; other errors
also log their traceback). They evaluate
(`execution.engine.PreviewSession`) a snapshot of the workflow:
the window's workflow written as a save into a temporary folder (never
the saved folder) and read back with the signatures of its cards on the
preview Position (no evaluation, no model preparation), rebuilt after
each change (also new data; card moves change no signature: they do not
rebuild it) while data is loaded, no card dialog is open
(open dialogs hold edits not confirmed yet: the snapshot waits until the
last one closes, also by cancelling a new card) and no preview evaluation
runs. A snapshot that cannot be built (e.g. a cycle, a Position that
fails to load) is the preview's error until the next change or request
builds it again. Only
the frame and z-slice asked are computed where the cards allow it, in a
worker thread, the latest request first (requests made meanwhile replace
the waiting one; a result superseded by a waiting request is not
shown); the cards to compute are prepared before on the GUI thread
(models may ask questions; New, Load, Open images, Run and closing the
window are refused meanwhile), prepared again at the next preview if
their preparation was cancelled or failed, and released when data
loads, a workflow is new or loaded, or the window closes (which waits
for the card running). The results of the preview Position are kept in a cache
(`execution.cache.ResultCache`) by card signature, so a changed card
recomputes only itself and the cards downstream; Run workflow fills it
too (its results are then previewed without computing). From the moment
it is added, each card shows its cache state on the preview Position
(toolbar legend "Preview:"), read from what the cache holds for its
current signature (of the files as they are at each preview and after
each run: a run may overwrite a file that an input card reads): a mark
(gray ring: not computed, nothing cached;
green: cached; gray: outdated, only an older version of the card or of a
card upstream was evaluated; red: the last evaluation of its current
version failed) and a tool tip (what is cached: frames and z-slices or
all; the last evaluation: status, frames and z-slices asked, outputs,
time, error). While the snapshot waits for the open card dialogs, the
cached and failed results show as outdated (the tool tip tells why).
Cards without outputs (Save cards) show only errors and
outdated runs, Preview cards the state of the output connected to their
input. The thumbnail of a Preview card shows the image (or labels)
that the preview window last showed of the output connected to its input
(the dialog again after a new connection, new data or a change of the
output's card or of a card upstream, seen by the snapshot; not for
measurements; its own dialog changes nothing). Whole runs (Run workflow,
`acdc -p`) skip the Preview cards and the cards that only they read
(`execution.engine.Workflow.runOrder`): they are not computed, and a
workflow with nothing else to run is refused.

Loading a workflow reports in a prompt the cards it cannot restore (unknown
type, unreadable settings file), and a folder that is not a saved workflow
(no or malformed `main.json`, missing card file) is not loaded and reported
in a prompt too. If its experiment folders cannot be loaded
(e.g. moved), the user can continue without images: the workflow keeps saving
those folders until others are selected. New Workflow, Load Workflow and the
recent workflows ask to save unsaved changes first; Open New Image Folder
keeps the cards and marks the workflow as changed (main.json saves the
folders).

Undo and redo restore whole workflow states (the cards keep their IDs),
which hold each card's confirmed content (set at each OK and when the workflow changes a closed
dialog), never the edits of an open dialog, and leave out the new cards
whose first dialog is still open (Cancel removes them). An OK undoes back to
when its dialog opened, with the connections and the dialogs downstream that
its edits changed, unless other undo steps came meanwhile.
"""
