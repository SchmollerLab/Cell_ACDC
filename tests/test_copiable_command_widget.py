"""Commands in message boxes (``CopiableCommandWidget``) are shown and copied
as given (issue #1366: the install prompt showed ``&gt;`` instead of ``>``).
"""
import pytest
from qtpy.QtGui import QTextDocument
from qtpy.QtWidgets import QApplication

from cellacdc.myutils import installs
from cellacdc.shared.widgets import message_box as widgets_message_box

pytestmark = pytest.mark.gui


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


def displayed_text(widget):
    doc = QTextDocument()
    doc.setHtml(widget.text())
    return doc.toPlainText().strip()


def copied_text(widget):
    widget.copyToClipboard()
    return QApplication.clipboard().text()


@pytest.mark.parametrize('command', [
    'pip install --upgrade "bioio-bioformats>=1.0.0,<2.0.0"',
    'echo "a & b" &gt; C:\\Data\\&copy1',
])
def test_plain_command_is_shown_and_copied_as_given(qapp, command):
    widget = widgets_message_box.CopiableCommandWidget(command=command)

    assert displayed_text(widget) == command
    assert copied_text(widget) == command
    assert widget.command() == command


def test_html_command_is_shown_and_copied_unescaped(qapp):
    widget = widgets_message_box.CopiableCommandWidget(
        command='pip install "torch&gt;=2.0"&nbsp;torchvision',
        escape_html=False
    )

    assert displayed_text(widget).replace('\xa0', ' ') == (
        'pip install "torch>=2.0" torchvision'
    )
    assert copied_text(widget) == 'pip install "torch>=2.0" torchvision'


def test_set_command_replaces_the_command(qapp):
    widget = widgets_message_box.CopiableCommandWidget(command='pip install a')

    widget.setCommand('pip install "b<2"')

    assert displayed_text(widget) == 'pip install "b<2"'
    assert copied_text(widget) == 'pip install "b<2"'


def test_copiable_text_of_a_message_is_shown_as_given(qapp):
    path = 'C:\\Data\\R&D\\Position_1'
    msg = widgets_message_box.myMessageBox()
    labelsWidget = msg.addText(f'Saved to:<copiable>{path}</copiable>')

    widgets = [
        label for label in labelsWidget.labels
        if isinstance(label, widgets_message_box.CopiableCommandWidget)
    ]

    assert [displayed_text(widget) for widget in widgets] == [path]
    assert copied_text(widgets[0]) == path
    msg.deleteLater()


def test_install_prompt_shows_the_version_specifiers(qapp, monkeypatch):
    exec_path = '"C:\\Users\\Me\\Envs\\ACDC\\python.exe"'
    monkeypatch.setattr(
        installs, 'get_pip_conda_prefix',
        lambda *args, **kwargs: (
            'conda install -y -c conda-forge', f'{exec_path} -m pip install'
        )
    )
    shown = []
    copied = []

    def exec_(self):
        # The box is deleted once the prompt returns: read it while shown
        widgets = self.findChildren(widgets_message_box.CopiableCommandWidget)
        shown.extend(displayed_text(widget) for widget in widgets)
        copied.extend(copied_text(widget) for widget in widgets)

    monkeypatch.setattr(widgets_message_box.myMessageBox, 'exec_', exec_)

    installs._install_package_gui_msg(
        'bioio-bioformats', min_version='1.0.0', max_version='2.0.0',
        including_lower_version=True
    )

    # Version specifiers shown as typed, the path keeps its case
    expected = (
        f'{exec_path} -m pip install --upgrade '
        '"bioio-bioformats>=1.0.0,<2.0.0"'
    )
    assert shown == [expected]
    assert copied == [expected]
