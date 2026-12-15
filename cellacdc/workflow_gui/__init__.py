"""Workflow GUI: build image analysis workflows from cards on a canvas
(launcher button "Automatic workflow: launch workflow module...").

The user drags cards from the sidebar onto the canvas and connects the output
circles of a card to the input circles of others. Each card is a processing
step (input image or segmentation, combine channels, pre-processing, z-stack
manipulation, cropping, segmentation, tracking, post-processing, set
measurements) whose parameters are set in its dialog.

Modules (paths relative to this package):

- `main_window.py`: `WorkflowGui`, the window (toolbar, menus, log, undo and
  redo, loading experiment folders, saving, loading and validating
  workflows) and `FUNCTIONS_TO_ADD`, the cards of the sidebar.
- `widgets.py`: the canvas (`WorkflowZone`), the sidebar (`WorkflowSidebar`),
  the cards on the canvas (`WorkflowCardZoneWidget`) with their input/output
  circles and the connection lines.
- `cards.py`: one `WorkflowBaseFunctions` subclass per card type (`card_key`,
  title, inputs and outputs, accepted input types): creates the card's
  dialog, renders its preview and passes the connected input types to it.
- `dialogs/`: the dialogs of the cards, by theme (`input_data.py`,
  `preprocessing.py`, `segmentation.py`, `measurements.py`), mostly
  subclasses of the shared dialogs that save and load their content
  (`saveContent` / `loadContent`) and stay open as tool windows.
- `data_types.py`: the data types that flow between cards (`WfImageDC`,
  `WfSegmDC`, `WfMetricsDC`) with their sizes. An input takes one
  connection; connections between incompatible types are reported (and
  blink) by the workflow validation (toolbar button); a card's outputs
  follow its inputs.
- `execution.py`: running a workflow without the GUI (not implemented yet).

A workflow is saved to a folder: `main.json` lists the cards (`kind` = card
title, `card_key`, position, `save_path` of the card's settings file) and
the connections (`from`/`to` card id and port), plus the selected experiment
folders; each card writes its dialog content next to it. Saving copies the
previous workflow's files (its `main.json` and the card files it lists) to
`backups/workflow_<timestamp>` (the last 5 are kept) and replaces them; other
files and folders of the save folder are never touched. The card files are
written to a temporary folder first: a card that cannot be saved leaves the
previous save as it is (the user is warned).

Loading a workflow reports in a prompt the cards it cannot restore (unknown
type, unreadable settings file), and a folder that is not a saved workflow
(no or malformed `main.json`, missing card file) is not loaded and reported
in a prompt too. If its experiment folders cannot be loaded
(e.g. moved), the user can continue without images: the workflow keeps saving
those folders until others are selected. New Workflow, Load Workflow and the
recent workflows ask to save unsaved changes first; Open New Image Folder
keeps the cards and marks the workflow as changed (main.json saves the
folders).

Undo and redo restore whole workflow states, which hold each card's
confirmed content (set at each OK and when the workflow changes a closed
dialog), never the edits of an open dialog, and leave out the new cards
whose first dialog is still open (Cancel removes them). An OK undoes back to
when its dialog opened, with the connections and the dialogs downstream that
its edits changed, unless other undo steps came meanwhile.
"""
