"""Warning message boxes used by several program parts or library modules
(from _warnings.py): the restart prompts after a color scheme change
(launcher and gui/mixins/viewer_tools.py,
warnRestartCellACDCcolorModeToggled) and after an icon update
(warnRestartAcdcIconsUpdated, imported by _run.py inside _setup_app).
Each function imports the message box inside its body.
"""
from cellacdc import html_utils
from cellacdc import issues_url


def warnRestartCellACDCcolorModeToggled(
        scheme, app_name='Cell-ACDC', parent=None
    ):
    from ..widgets import message_box as widgets_message_box
    msg = widgets_message_box.myMessageBox(wrapText=False)
    txt = (
        'In order for the change to take effect, '
        f'<b>please restart {app_name}</b>'
    )
    if scheme == 'dark':
        issues_href = f'<a href="{issues_url}">GitHub page</a>'
        note_txt = (
            'NOTE: <b>dark mode</b> is a recent feature so if you see '
            'if you see anything odd,<br>'
            'please, <b>report it</b> by opening an issue '
            f'on our {issues_href}.<br><br>'
            'Thanks!'
        )
        txt = f'{txt}<br><br>{note_txt}'
    txt = html_utils.paragraph(txt)
    msg.information(parent, f'Restart {app_name}', txt)


def warnRestartAcdcIconsUpdated(qparent=None):
    from ..widgets import message_box as widgets_message_box
    txt = (
        'Cell-ACDC had to update the GUI icons. '
        'Please re-start the application.\n\n'
        'Thank you for your patience!'
    )
    print('*'*100)
    print(txt)
    print('^'*100)
    html_txt = html_utils.paragraph(txt.replace('\n', '<br>'))
    msg = widgets_message_box.myMessageBox(wrapText=False)
    msg.information(qparent, 'GUI icons updated', txt)
