---
name: acdc-review
description: Review a Cell-ACDC change (uncommitted changes, a commit, a branch or a pull request) for correctness, user data safety, tests, the rules of CLAUDE.md and code structure. Use before opening a pull request or pushing a larger change, and for "review this", "review my branch", "is this ready for a PR", /acdc-review.
---

# Cell-ACDC change review

Review the change as the maintainer who will answer the bug reports it
causes. Report the findings; edit files only when the user asks for fixes.
Order of importance: correct and safe for user data, tested, follows the
repository's rules, simple structure, style.

## 1. What to review

- The change the user names: files, a commit, a branch, a PR (`gh pr diff <n>`).
  Nothing named: the branch's changes since the merge base with its base
  branch (`origin/main`, or the PR's base for collection and stacked PRs),
  plus uncommitted and untracked files.
- First read `CLAUDE.md` (and `CLAUDE.local.md` if present), the CLAUDE.md of
  each folder the change touches (`cellacdc/gui/CLAUDE.md`,
  `cellacdc/measurements_viewer/CLAUDE.md`, `tests/CLAUDE.md`: a diff read
  with `git` or `gh` does not load them) and the entries of the touched
  modules in `CODEMAP.md`. Module and class docstrings that serve
  as specifications (the `measurements_viewer` package, `timepoint_predictors.py`,
  `phase_translator.py`, `AnnotationsAfterEditsGuiElements`, ...) are part of
  the spec: the change must keep them true.
- Read the diff, then the code it touches: the callers of every changed
  function (grep them: a changed signature, return value or behaviour breaks
  code the diff does not show), the functions it calls, the tests.

## 2. Correctness and user data (blockers)

Trace the real flow: what is read from disk, what is stored, what is written
back. For each change ask which input or state makes it fail, crash or lose
data. Frequent traps (details in CLAUDE.md "Data I/O", "Background work", and
in `cellacdc/measurements_viewer/CLAUDE.md` and `cellacdc/gui/CLAUDE.md`):

- Tables: a calculation never drops rows of `acdc_df`; saves keep the old file
  until the new one is complete; flag columns are read with
  `timepoint_predictors.parse_flags`, never `astype(bool)`; per-frame tables
  get no nullable `boolean` columns; masked frames of the viewer go through
  `analysisLastFrame` / `analysisDf`.
- Equations: every pandas `eval`/`query` calls `_equations.check_equation`
  first, and no table or file value is pasted into an expression string.
- Qt: no `self.sender()` in helpers or in slots that code calls directly; no
  worker destroyed in its own thread; `QMutex.unlock()` only on a locked
  mutex; main GUI jobs on `self.thread` disable the window first.
- `gui/mixins/` is shared by the main GUI and the measurements viewer: check
  the change in both windows.
- PyQt5 and PyQt6, Python 3.10 to 3.13, Windows, macOS and Linux
  (CLAUDE.md "Code style notes", tests/CLAUDE.md "Platform pitfalls seen in
  CI").

## 3. Tests

- A bug fix comes with a test that fails without the fix; a feature with tests
  of its behaviour, not of its implementation. They go in the existing test
  file of the feature (tests/CLAUDE.md "Writing and marking tests").
- Markers: one area marker per file, in its only `pytestmark`; `slow` on
  every test that the section "tests without @pytest.mark.slow over the
  limit" lists at the end of a run of the whole file; `flaky` only with CI
  run ids.
- Tests are fast (small synthetic data, no long `qWait`), pass alone (`-k`),
  run offscreen and never block.
- Run the related tests with the interpreter of `CLAUDE.local.md`:
  `python tests/related_tests.py --run` (add `--base <branch>` for another
  base), in the background when the selection is large, never wrapped in
  `timeout`. Say so when you could not run them.

## 4. Repository rules

Checked by tests, so a run of the related tests shows them (read the change
for them anyway): import aliases and layering (`tests/test_import_paths.py`,
`tests/test_import_layering.py`), no old import paths
(`tests/test_no_old_paths.py`), window mixin layout
(`tests/test_gui_window_layout.py`, `tests/test_viewer_window_layout.py`), an
up-to-date `CODEMAP.md` (`tests/test_codemap.py`), viewer tool tips
(`tests/test_tooltip_line_length.py`), icons (`tests/test_resources.py`), area
markers (`tests/test_area_markers.py`).

Not checked by any test, so read for them:

- New code sits where CODEMAP.md "Where new code goes" puts it; `core/` and
  `myutils/` import without Qt; shared modules never import a part package.
- `qtpy` imports, never `PyQt5`/`PyQt6`; no leftover `printl` or debug prints.
- User texts: polite prompts ("Please, ...", and "Thank you for your
  patience!" when the user must do something); modules called by their name,
  never by a number; tool tip lines of at most 80 characters, balanced
  (`qutils.balanced_wrap`, `qutils.wrap_tooltip`), also outside the viewer;
  `myMessageBox` button texts worded so that they get the right icon.
- Docs in sync: `measurements-viewer.rst` and `equation-editor.rst` for viewer
  and equation editor changes (their section titles are link anchors), the
  docstrings that are specifications, `contributing.rst` for changes to the
  contributor workflow.
- Shortcuts: new viewer actions get a non-Shift modifier and are registered in
  `widgetsWithShortcut`; keys of the main GUI's `keyPressEvent` are listed in
  `guiWin.KEY_EVENT_KEYS`.
- Settings: display toggles via `_get_setting_value` / `_set_setting_value`,
  analysis options in the viewer configuration, display settings shared by
  open windows in `channel_display_settings.json`.
- Unused code moves to `_deprecated/` or is commented out under the
  `# Unused (#1350 item N)` marker.
  Names used by spotMAX are not unused: check its source first (CLAUDE.md
  "Architecture", entry "Layout").
- A non-obvious lesson of the change gets an entry in the CLAUDE.md of the
  folder it is about (CLAUDE.md "Maintaining this file").

## 5. Structure

Adapted from Cursor's thermo-nuclear code quality review (MIT, see
`LICENSE.thermo-nuclear` in this folder). Working code is not enough when it
leaves the code harder to read. This repository also asks for the smallest
change that fully solves the task, so report a restructuring beyond the change
as a proposal for the user to decide, not as a blocker, unless the change
itself makes the code worse.

- Delete rather than move: is there a reframing that makes branches, flags,
  helpers or modes unnecessary? A refactor that moves complexity around without
  reducing what a reader must keep in mind is no simplification.
- No spaghetti growth: special-case `if`s in unrelated flows, one-off booleans
  or nullable modes threaded through existing code, edge cases handled in the
  middle of a busy function. Host-specific behaviour of shared code goes
  through hooks with main GUI defaults (cellacdc/gui/CLAUDE.md "Host-specific
  behaviour of shared code"), feature logic into its own module.
- Canonical layer and helpers: the logic lives in the package that owns the
  concept; reuse the existing helper (grep for it) instead of adding a
  near-duplicate; no copy-pasted logic.
- No thin wrappers, pass-through helpers or options "for later"; no generic
  magic that hides a simple data shape; no silent fallback that papers over an
  unclear invariant (validate at the boundary instead).
- Atomic updates: related state (tables, settings files, undo history) is not
  left half-applied when a step fails.
- Size, a soft rule: keep the diff as small as possible without giving up much
  readability or documentation quality. Flag a change that makes a file much
  larger, especially past about 1000 lines, and ask whether the new code
  belongs in its own module. The large existing modules (`load.py`,
  `timepoint_predictors.py`, ...) may grow when the code belongs there and
  stays readable.

## 6. Report

- Rank the findings: data loss or crash, wrong behaviour, missing or broken
  tests, rule violations, structure, nits. Prefer a few well-founded findings
  to a long list; leave out cosmetic nits when bigger problems exist.
- For each finding: `path:line`, what is wrong, a concrete failure scenario
  (input or state, then the wrong result) and the smallest fix.
- End with the tests you ran and their results, and what you did not check.
