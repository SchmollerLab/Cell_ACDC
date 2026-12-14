# tools/dev: development scripts

Scripts for developers, not part of the `cellacdc` package (not shipped,
not collected by pytest). They open windows or run a model when started.
Run them from the repository root, with this checkout first on the path:

```bash
PYTHONPATH=. python tools/dev/view_all_icons.py
```

| Script | What it does |
| --- | --- |
| `print_app_palette.py` | prints the colors of Qt's Fusion palette |
| `view_all_buttons.py` | shows every PushButton class of `cellacdc/shared/widgets/push_buttons.py` |
| `view_all_icons.py` | shows every icon of the Qt resources (`SCHEME` at the top: light or dark) |
| `try_segm_model.py` | segments an image with a model chosen in dialogs, outside the GUI, and shows the result |
| `try_tracker.py` | tracks a segmentation video with a tracker, outside the GUI |

They were `cellacdc/_get_app_palette.py`, `_view_all_buttons.py`,
`_view_all_icons.py`, `test_segm_model.py` and `test_tracker.py` before the
package-layout refactor (no old import path is kept for them).
