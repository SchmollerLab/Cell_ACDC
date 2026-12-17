"""Image properties dialog (`QDialogMetadata`): 2D/3D masks prompt on OK.

The main GUI asks whether to work with 3D segmentation masks when it creates
a new segmentation file for a z-stack and the user did not click the toggle.
"""
from types import SimpleNamespace

import pytest
from qtpy.QtWidgets import QApplication

from cellacdc.shared.dialogs import metadata as dialogs_metadata
from cellacdc.shared.widgets import message_box as widgets_message_box

pytestmark = pytest.mark.gui


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def prompts(monkeypatch):
    """Replace `myMessageBox` with a fake answering `prompts.answer`
    ('2D', '3D' or 'cancel'); records the titles in `prompts.asked`."""
    prompts = SimpleNamespace(answer='3D', asked=[])

    class FakeMessageBox:
        def __init__(self, *args, **kwargs):
            self.cancel = True
            self.clickedButton = None

        def question(self, parent, title, txt, buttonsTexts=()):
            prompts.asked.append(title)
            _, twoDButton, threeDButton = buttonsTexts
            if prompts.answer != 'cancel':
                self.cancel = False
                self.clickedButton = (
                    threeDButton if prompts.answer == '3D' else twoDButton
                )
            return buttonsTexts

        def warning(self, parent, title, txt, buttonsTexts=()):
            # Shape-metadata mismatch: answer "Let me correct"
            prompts.asked.append(title)
            self.cancel = False
            self.clickedButton = buttonsTexts[1]
            return buttonsTexts

    monkeypatch.setattr(widgets_message_box, 'myMessageBox', FakeMessageBox)
    return prompts


SEGM3D_TITLE = 'Work with 3D segmentation masks?'


def make_dialog(
        SizeZ=5, askSegm3DIfNotClicked=True, imgDataShape=None, SizeT=1,
        ask_PhysicalSizes=False
    ):
    if imgDataShape is None:
        imgDataShape = (SizeZ, 10, 10) if SizeZ > 1 else (10, 10)
    # New segmentation file: no segmentation data found yet (no exp_path:
    # the "Apply to ALL Positions" branch would raise)
    posData = SimpleNamespace(getIsSegm3D=lambda: None, segmFound=False)
    return dialogs_metadata.QDialogMetadata(
        SizeT, SizeZ, 1.0, 1.0, 1.0, 1.0,
        True, False, ask_PhysicalSizes,
        imgDataShape=imgDataShape,
        posData=posData, askSegm3DIfNotClicked=askSegm3DIfNotClicked
    )


@pytest.mark.parametrize('answer, isSegm3D', [('3D', True), ('2D', False)])
def test_untouched_toggle_asks_2D_or_3D(app, prompts, answer, isSegm3D):
    prompts.answer = answer
    dialog = make_dialog()
    dialog.okButton.click()
    assert prompts.asked == [SEGM3D_TITLE]
    assert not dialog.cancel
    assert dialog.isSegm3D is isSegm3D


def test_cancel_returns_to_the_dialog_and_asks_again(app, prompts):
    prompts.answer = 'cancel'
    dialog = make_dialog()
    dialog.okButton.click()
    assert dialog.cancel
    assert dialog.isSegm3D is False

    prompts.answer = '3D'
    dialog.okButton.click()
    assert len(prompts.asked) == 2
    assert dialog.isSegm3D is True


@pytest.mark.parametrize('clicks', [1, 2])
def test_clicked_toggle_is_not_asked(app, prompts, clicks):
    dialog = make_dialog()
    for _ in range(clicks):
        dialog.isSegm3Dtoggle.click()
    dialog.okButton.click()
    assert prompts.asked == []
    assert dialog.isSegm3D is (clicks == 1)


@pytest.mark.parametrize(
    'SizeZ, askSegm3DIfNotClicked', [(1, True), (5, False)]
)
def test_not_asked_without_z_stack_or_request(
        app, prompts, SizeZ, askSegm3DIfNotClicked
    ):
    dialog = make_dialog(
        SizeZ=SizeZ, askSegm3DIfNotClicked=askSegm3DIfNotClicked
    )
    dialog.okButton.click()
    assert prompts.asked == []
    assert not dialog.cancel
    assert dialog.isSegm3D is False


def test_disabled_toggle_is_not_asked(app, prompts):
    dialog = make_dialog()
    dialog.isSegm3Dtoggle.setDisabled(True)
    dialog.okButton.click()
    assert prompts.asked == []


def test_not_asked_for_2D_image_data_or_only_editing_metadata(app, prompts):
    # SizeZ typed for 2D image data: the toggle stays hidden
    dialog = make_dialog(imgDataShape=(10, 10))
    dialog.okButton.click()
    assert SEGM3D_TITLE not in prompts.asked

    # "Let me edit it": loading stops after saving the metadata
    prompts.asked.clear()
    dialog = make_dialog()
    dialog.allowEditSizeTcheckbox.setChecked(True)
    dialog.okButton.click()
    assert SEGM3D_TITLE not in prompts.asked


def test_asked_only_after_shape_mismatch_is_corrected(app, prompts):
    # Time-lapse of 20 frames whose metadata wrongly says 5 z-slices
    dialog = make_dialog(SizeZ=5, imgDataShape=(20, 10, 10))
    dialog.okButton.click()
    assert prompts.asked == ['Shape-metadata mismatch']

    dialog.SizeT_SpinBox.setValue(20)
    dialog.SizeZ_SpinBox.setValue(1)
    dialog.okButton.click()
    assert SEGM3D_TITLE not in prompts.asked
    assert dialog.isSegm3D is False


def test_direct_ok_cb_call_is_ok_for_loaded_positions(app, prompts):
    # AutoPilot calls ok_cb() without a button: it must not take the
    # "Apply to ALL Positions" branch (posData has no exp_path)
    dialog = make_dialog(ask_PhysicalSizes=True)
    dialog.ok_cb()
    assert not dialog.cancel
    assert dialog.isSegm3D is True
