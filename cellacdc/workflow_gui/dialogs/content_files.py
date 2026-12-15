"""Card settings files of the workflow GUI dialogs: helpers of their
`saveContent` / `loadContent` (called by the window when it saves and loads
a workflow).
"""
import json


def withExt(path, ext):
    """`path` with the extension `ext` (appended if missing)."""
    return path if path.endswith(ext) else f'{path}{ext}'


def readJson(path):
    """Content saved as JSON to `path` (.json appended if missing)."""
    with open(withExt(path, '.json')) as f:
        return json.load(f)


def applyAndAccept(dialog, apply, accept):
    """Apply loaded card content with `apply()` and accept it with
    `accept()` (the OK slot), which needs the dialog shown (the base dialogs
    stay open on invalid values). Errors (e.g. a malformed card file) are
    raised: the window logs them."""
    dialog.show()
    try:
        apply()
        accept()
    finally:
        dialog.hide()


class JsonContentFile:
    """`saveContent` / `loadContent` of the dialogs whose content
    (`getContent` / `setContent`) is saved as JSON; loading accepts it with
    `ok_cb`."""

    def saveContent(self, path):
        with open(withExt(path, '.json'), 'w') as f:
            json.dump(self.getContent(), f, indent=2)

    def loadContent(self, path):
        content = readJson(path)
        applyAndAccept(self, lambda: self.setContent(content), self.ok_cb)
