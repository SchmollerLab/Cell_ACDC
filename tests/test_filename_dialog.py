"""The file name dialog (`shared/dialogs/file_selection.py` `filenameDialog`)."""
import pytest
from qtpy.QtWidgets import QApplication

from cellacdc.shared.dialogs import file_selection as dialogs_file_selection
from cellacdc.shared.widgets import message_box as widgets_message_box

pytestmark = pytest.mark.gui


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def test_name_differing_only_in_case_asks_before_overwriting(
        app, monkeypatch
    ):
    """Windows and macOS disks ignore the case: "Phase" would replace
    `segm_phase.npz` (#1350 item 11)."""
    warnings = []

    class _AnswerNo:
        clickedButton = None

        def warning(self, parent, title, txt, buttonsTexts=()):
            warnings.append(title)
            return 'No', 'Yes'

    monkeypatch.setattr(
        widgets_message_box, 'myMessageBox', lambda *a, **k: _AnswerNo()
    )
    win = dialogs_file_selection.filenameDialog(
        basename='exp_segm', existingNames={'exp_segm_phase.npz'}
    )
    win.lineEdit.setText('Phase')
    assert win.filenameLabel.text() == 'exp_segm_Phase.npz'

    assert win.checkExistingNames() is False
    assert warnings == ['File name existing']

    win.lineEdit.setText('Fluo')
    assert win.checkExistingNames() is True
    assert warnings == ['File name existing']
    win.deleteLater()
