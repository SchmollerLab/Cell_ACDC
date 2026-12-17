"""Data structure workflow files (GV-23).

The "Run now / Save and run later" question of GUI Module 0 after the first
metadata dialog, the INI file written by `acdc_datastruct.workflow`, its
conversion to `acdc-data convert` arguments (`data_cli.workflow_argv`,
`check_argv`, `run_workflow_file`) and `acdc -p` (`_run.run_cli`):

- `gui_convert_workflow`: only the values edited in the dialog are written
  (every metadata value with "Use the above metadata" and several files),
  on-existing, other files, and the settings that cannot be saved (edited
  sizes);
- the file: round trip, `is_workflow_file`, errors of `read_workflow_file`,
  `workflow_argv` and `check_argv`;
- a saved workflow converts like `acdc-data convert` with the same options;
- `run_cli` runs a data structure workflow file with `acdc-data`;
- `bioFormatsWorker` asks once, after the first accepted dialog: "Save"
  moves and writes nothing, "Run now" converts as before;
- the `createDataStructWin` slots with scripted message boxes and file
  dialogs;
- GUI parity (real bioio): "Save and run later", then the saved file through
  `run_workflow_file`, writes the same files as "Run now".
"""
from __future__ import annotations

import dataclasses
import logging
import os
import re

import pytest

from cellacdc import data_cli
from cellacdc.acdc_datastruct import (
    backends, convert, errors, metadata, planning, runner, sources, workflow
)

from . import conditions, fake_bioio, manifest
from .test_cli_gui_parity import CLI_FLAGS
from .test_convert_inprocess import (
    csv_of, dialog_values, fake, layout0_inputs, layout1_inputs,
    layout2_inputs, make_request
)

pytestmark = pytest.mark.core

FACTORY = fake_bioio.FakeBioImage
LAYOUT0, LAYOUT1, LAYOUT2 = (sources.RawLayout(n) for n in range(3))
SETUP_OPTIONS = [
    'input', 'output', 'layout', 'files', 'on-existing', 'move-raw',
    'use-symlinks', 'lazy-load', 'image-format',
]
QUIET_JSON = ['--format', 'json', '--no-log-file', '-q']


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    """Log files in tmp_path; no worker test hooks; the yes/debug flags of
    config restored."""
    import cellacdc
    from cellacdc import config
    monkeypatch.setattr(cellacdc, 'logs_path', str(tmp_path / 'logs'))
    for flag in ('debug', 'yes'):
        monkeypatch.setitem(
            config.parser_args, flag, config.parser_args.get(flag, False)
        )
    monkeypatch.delenv(runner.TEST_HOOKS_ENV, raising=False)
    monkeypatch.delenv(backends.READER_FACTORY_ENV, raising=False)
    FACTORY.reset_log()
    yield
    FACTORY.reset_log()


# ------------------------------------------------------------------ helpers
def fake_backend() -> backends.InProcessBackend:
    return backends.InProcessBackend(reader_factory=FACTORY)


def first_context(request: convert.ConvertRequest) -> convert.ConfirmContext:
    """`ConfirmContext` of the first metadata unit of `request` (an
    interactive run cancelled in the first dialog: nothing changes)."""
    seen = []

    def confirm(ctx):
        seen.append(ctx)

    request = dataclasses.replace(request, schedule='interactive')
    convert.convert(
        request, callbacks=convert.ConvertCallbacks(confirm=confirm),
        backend=fake_backend()
    )
    return seen[0]


def gui_workflow(request, button='ok', **edits) -> workflow.ConvertWorkflow:
    """What the GUI saves for `request` after the first dialog closed with
    `button` and `edits` (`dialog_values`)."""
    ctx = first_context(request)
    settings, apply_to_next = metadata.settings_from_dialog_values(
        dialog_values(ctx, button, **edits), file_size_t=ctx.raw.size_t
    )
    return workflow.gui_convert_workflow(request, ctx, settings, apply_to_next)


def shown_dialog_values(ctx, button='ok', **edits):
    """`dialog_values` as the real dialog returns them for an unedited
    file: LensNA and wavelengths rounded to 2 decimals, the frame interval
    to 6 and the pixel sizes to 7 in the file's unit (then converted)."""
    from cellacdc.acdc_datastruct import units
    r = ctx.resolved
    win = dialog_values(ctx, button)
    win.LensNA = round(r.lens_na, 2)
    win.TimeIncrement = units.time_increment_to_seconds(
        round(r.time_increment, 6), r.time_increment_unit
    )
    for axis in 'XYZ':
        value = getattr(r, f'physical_size_{axis.lower()}')
        setattr(win, f'PhysicalSize{axis}', units.physical_size_to_um(
            round(value, 7), r.physical_size_unit
        ))
    win.emWavelens = [round(w, 2) for w in r.em_wavelens]
    vars(win).update(edits)
    return win


def gui_request(src, dst, layout=LAYOUT1, files=None, **kwargs):
    """The request of `bioFormatsWorker.run` (interactive, ADD = the GUI
    policy without existing Positions)."""
    kwargs.setdefault('on_existing', planning.OnExisting.ADD)
    return make_request(src, dst, layout, files, schedule='interactive',
                        **kwargs)


def names(convert_workflow) -> list[str]:
    return [name for name, _ in convert_workflow.options]


def write_ini(path, text: str) -> str:
    with open(path, 'w', encoding='utf-8') as file:
        file.write(text)
    return str(path)


def convert_ini(*lines: str) -> str:
    return '\n'.join(
        ['[workflow]', 'type = data structure', '', '[convert]', *lines]
    ) + '\n'


def files_of(root) -> dict[str, tuple]:
    """Relative path -> (size, sha256) of every file under `root`."""
    snapshot = conditions.tree_snapshot(str(root))
    return {
        key.split('/', 1)[1]: (size, digest)
        for key, (size, _, digest) in snapshot.items()
        if '/' in key and digest not in ('dir',)
    }


# ------------------------------------------------ gui_convert_workflow rules
def test_unedited_dialog_writes_only_the_setup_options(tmp_path):
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    files = layout1_inputs(src, count=2)
    saved = gui_workflow(gui_request(src, dst, files=files))
    assert names(saved) == SETUP_OPTIONS
    assert saved.option('input') == str(src).replace('\\', '/')
    assert saved.option('files') == ('pos1.czi', 'pos2.czi')
    # The GUI writes into an empty destination: the command line default
    assert saved.option('on-existing') == 'error'
    assert (saved.option('move-raw'), saved.option('use-symlinks'),
            saved.option('lazy-load')) == (False, False, True)
    assert saved.option('image-format') == 'tif'
    assert dict(saved.file_values)['channels'] == 'GFP,mCherry'
    assert 'save-channels' not in dict(saved.file_values)
    assert saved.unsupported == ()
    assert (saved.first_file, saved.num_files) == ('pos1.czi', 2)


def test_edited_values_are_written(tmp_path):
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    files = layout1_inputs(src, count=2)
    saved = gui_workflow(
        gui_request(src, dst, files=files), LensNA=0.9,
        chNames=['A', 'B'], saveChannels=[True, False],
        timeRangeToSave=(2, 3), to_h5=True,
    )
    assert names(saved) == SETUP_OPTIONS + [
        'lens-na', 'channels', 'save-channels', 'time-range',
    ]
    assert saved.option('image-format') == 'h5'
    assert saved.option('lens-na') == '0.9'
    assert saved.option('channels') == 'A,B'
    assert saved.option('save-channels') == 'A'
    assert saved.option('time-range') == '2:3'
    assert 'time-increment' in dict(saved.file_values)


def test_trust_writes_only_the_edited_values(tmp_path):
    """Like "Ok": the other files use their own metadata (a file with
    another number of channels must not make the command line fail)."""
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    files = layout1_inputs(src, count=3, overrides={2: {'C': 3}})
    saved = gui_workflow(
        gui_request(src, dst, files=files), 'trust', LensNA=0.9
    )
    assert names(saved) == SETUP_OPTIONS + ['lens-na']
    assert saved.apply_to_next == 'trust'


def test_reuse_writes_every_metadata_value(tmp_path):
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    files = layout1_inputs(src, count=2)
    saved = gui_workflow(gui_request(src, dst, files=files), 'reuse')
    assert names(saved) == SETUP_OPTIONS + [
        'lens-na', 'time-increment', 'physical-size-x', 'physical-size-y',
        'physical-size-z', 'channels', 'em-wavelens',
    ]
    assert saved.file_values == ()


def test_reuse_with_one_file_writes_only_the_edited_values(tmp_path):
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    files = layout1_inputs(src, count=1)
    saved = gui_workflow(gui_request(src, dst, files=files), 'reuse')
    assert names(saved) == SETUP_OPTIONS


def test_positions_of_a_single_multi_position_file(tmp_path):
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    files = layout0_inputs(src)
    saved = gui_workflow(
        gui_request(src, dst, LAYOUT0, files),
        selectedPos=['Position_1', 'Position_3'],
    )
    assert saved.option('layout') == 'single-multi-pos'
    assert saved.option('positions') == '1,3'


@pytest.mark.parametrize('layout, other_files, expected', [
    (LAYOUT2, 'copy', 'copy'), (LAYOUT2, 'leave', 'leave'),
    (LAYOUT1, 'leave', None),
])
def test_other_files_only_for_one_file_per_channel(
        tmp_path, layout, other_files, expected):
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    if layout == LAYOUT2:
        files = layout2_inputs(src)
    else:
        files = layout1_inputs(src, count=1)
    saved = gui_workflow(
        gui_request(src, dst, layout, files, other_files=other_files)
    )
    assert saved.option('other-files') == expected


@pytest.mark.parametrize('existing, on_existing, expected', [
    (False, planning.OnExisting.ADD, 'error'),
    (True, planning.OnExisting.ADD, 'add'),
    (True, planning.OnExisting.OVERWRITE, 'overwrite'),
    (True, planning.OnExisting.CREATE_NEW, 'create-new'),
])
def test_on_existing(tmp_path, existing, on_existing, expected):
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    files = layout1_inputs(src, count=1)
    if existing:
        images = dst / 'Position_1' / 'Images'
        images.mkdir(parents=True)
        (images / 'previous_run.txt').write_text('x')
    saved = gui_workflow(gui_request(
        src, dst, files=files, on_existing=on_existing,
        start_pos_n=2 if on_existing == planning.OnExisting.CREATE_NEW
        else None
    ))
    assert saved.option('on-existing') == expected


@pytest.mark.parametrize('edits, label', [
    ({'SizeT': 2, 'timeRangeToSave': (1, 2)}, 'SizeT'),
    ({'SizeZ': 1}, 'SizeZ'),
])
def test_edited_sizes_cannot_be_saved(tmp_path, edits, label):
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    files = layout1_inputs(src, count=1, Z=2)
    saved = gui_workflow(gui_request(src, dst, files=files), **edits)
    assert len(saved.unsupported) == 1
    assert saved.unsupported[0].startswith(label)


def test_names_with_outer_spaces_cannot_be_saved(tmp_path):
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    layout1_inputs(src, count=1)
    os.rename(src / 'pos1.czi', src / ' pos1.czi')
    saved = gui_workflow(gui_request(src, dst, files=[' pos1.czi']))
    assert any('" pos1.czi"' in problem for problem in saved.unsupported)


SIZES_1 = [0.5, 0.10833333333333334, 0.10833333333333334]
SIZES_2 = [0.5, 0.21666666666666667, 0.21666666666666667]


@pytest.mark.slow
def test_values_only_rounded_by_the_dialog_are_unedited(tmp_path, capsys):
    """With several files a value the dialog only rounded is not written:
    the second file keeps its own pixel size (with "Trust", as Run now)."""
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    files = layout1_inputs(src, count=2, overrides={
        1: {'physical_pixel_sizes': SIZES_1},
        2: {'physical_pixel_sizes': SIZES_2},
    })
    request = gui_request(src, dst, files=files)
    ctx = first_context(request)
    settings, mode = metadata.settings_from_dialog_values(
        shown_dialog_values(ctx, 'trust'), file_size_t=ctx.raw.size_t
    )
    assert settings.physical_size_x_um == 0.1083333
    saved = workflow.gui_convert_workflow(request, ctx, settings, mode)
    assert names(saved) == SETUP_OPTIONS and saved.notes == ()

    path = str(tmp_path / 'wf.ini')
    workflow.write_workflow_file(path, saved)
    assert data_cli.run_workflow_file(
        path, QUIET_JSON, backend_factory=fake_backend
    ) == 0, capsys.readouterr().err
    assert csv_of(dst, 1)['PhysicalSizeX'] == repr(SIZES_1[2])
    assert csv_of(dst, 2)['PhysicalSizeX'] == repr(SIZES_2[2])


def test_rounded_value_of_a_single_file_is_written(tmp_path):
    """One file: exactly the value of Run now (the rounded one)."""
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    files = layout1_inputs(src, count=1, physical_pixel_sizes=SIZES_1)
    request = gui_request(src, dst, files=files)
    ctx = first_context(request)
    settings, mode = metadata.settings_from_dialog_values(
        shown_dialog_values(ctx), file_size_t=ctx.raw.size_t
    )
    saved = workflow.gui_convert_workflow(request, ctx, settings, mode)
    assert saved.option('physical-size-x') == '0.1083333'


def test_notes_on_differences_from_run_now(tmp_path):
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    request = gui_request(src, dst, files=layout1_inputs(src, count=2))
    trust = gui_workflow(request, 'trust', LensNA=0.9)
    assert len(trust.notes) == 1
    assert trust.notes[0].startswith('The changed lens-na apply to every')
    edited = gui_workflow(request, chNames=['A', 'B'], timeRangeToSave=(2, 3))
    assert len(edited.notes) == 1
    assert 'stops the whole run' in edited.notes[0]
    assert '(channels, time-range)' in edited.notes[0]
    assert 'gets its own channels' not in edited.notes[0]
    trust_names = gui_workflow(request, 'trust', chNames=['A', 'B'])
    assert 'gets its own channels instead' in trust_names.notes[-1]
    assert gui_workflow(request).notes == ()

    one = tmp_path / 'one'
    single = gui_request(one / 'src', one / 'dst',
                         files=layout1_inputs(one / 'src', count=1))
    assert gui_workflow(single, 'trust', chNames=['A', 'B']).notes == ()

    path = str(tmp_path / 'wf.ini')
    workflow.write_workflow_file(path, edited)
    text = open(path, encoding='utf-8').read()
    assert '; Differences from "Run now":\n; - A later file' in text
    assert data_cli.workflow_argv(path)[-2:] == [
        '--channels=A,B', '--time-range=2:3'
    ]


@pytest.mark.parametrize('edits', [
    {'chNames': ['GFP', 'gfp'], 'saveChannels': [True, False]},
    {'chNames': ['', 'mCherry'], 'saveChannels': [False, True]},
])
def test_unsaved_channels_need_unique_names(tmp_path, edits):
    """The command line selects the saved channels by name."""
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    files = layout1_inputs(src, count=1)
    saved = gui_workflow(gui_request(src, dst, files=files), **edits)
    assert len(saved.unsupported) == 1
    assert 'not unique (ignoring case)' in saved.unsupported[0]


def test_symbolic_links_ignore_the_image_format(tmp_path):
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    files = layout1_inputs(src, count=1)
    saved = gui_workflow(
        gui_request(src, dst, files=files, use_symlinks=True), to_h5=True
    )
    assert saved.option('image-format') == 'tif'


@pytest.mark.parametrize('name, problem, rename_invalid', [
    ('-pos1.czi', None, None),
    ('+pos1.czi', None, 'underscore'),
    ('(pos1).czi', 'invalid characters', None),
    ('#pos1.czi', 'starts with "#" or ";"', 'underscore'),
    (';pos1.czi', 'starts with "#" or ";"', 'underscore'),
])
def test_file_names(tmp_path, name, problem, rename_invalid):
    """Names the command line refuses or would rename, or that the file
    would read as comments, cannot be saved; '+pos1.czi' (the leading
    invalid character is kept by the rename plan, as by the GUI's rename
    buttons) needs rename-invalid; '-pos1.czi' is one --files=... value."""
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    fake(src, name)
    saved = gui_workflow(gui_request(src, dst, files=[name]))
    assert saved.option('rename-invalid') == rename_invalid
    if problem is not None:
        assert len(saved.unsupported) == 1
        assert problem in saved.unsupported[0]
        return
    assert saved.unsupported == ()
    path = str(tmp_path / 'wf.ini')
    workflow.write_workflow_file(path, saved)
    argv = data_cli.workflow_argv(path)
    assert f'--files={name}' in argv
    assert data_cli.check_argv(argv).files == [name]
    assert data_cli.run_workflow_file(
        path, QUIET_JSON, backend_factory=fake_backend
    ) == 0
    assert os.listdir(src) == [name]
    assert os.listdir(dst) == ['Position_1']


def test_path_text_keeps_backslashes_outside_windows():
    assert workflow.path_text('/data/exp\\2024', sep='/') == '/data/exp\\2024'
    assert workflow.path_text('C:\\data\\exp', sep='\\') == 'C:/data/exp'


def test_values_without_baseline_are_all_written(tmp_path, monkeypatch):
    """When the command line cannot derive the values from the file (e.g.
    an unknown unit), every metadata value is written."""
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    files = layout1_inputs(src, count=1)

    def fail(*args, **kwargs):
        raise errors.SettingsError('Unknown unit')

    request = gui_request(src, dst, files=files)
    ctx = first_context(request)
    settings, _ = metadata.settings_from_dialog_values(
        dialog_values(ctx), file_size_t=ctx.raw.size_t
    )
    monkeypatch.setattr(metadata, 'settings_from_metadata', fail)
    saved = workflow.gui_convert_workflow(request, ctx, settings)
    assert 'lens-na' in names(saved) and 'channels' in names(saved)
    assert saved.file_values == ()


# --------------------------------------------------------------- the file
def test_file_round_trip(tmp_path):
    src = tmp_path / 'raw 50%_é'
    dst = tmp_path / 'exp'
    files = layout1_inputs(src, count=2)
    saved = gui_workflow(gui_request(src, dst, files=files), LensNA=0.9)
    path = str(tmp_path / 'wf.ini')
    workflow.write_workflow_file(path, saved)

    assert workflow.is_workflow_file(path)
    command, options = workflow.read_workflow_file(path)
    assert command == 'convert'
    assert [name for name, _ in options] == names(saved)
    assert dict(options)['input'] == str(src).replace('\\', '/')
    assert dict(options)['files'].split() == files
    text = open(path, encoding='utf-8').read()
    assert 'acdc -p' in text
    assert '; channels = GFP,mCherry' in text
    assert data_cli.workflow_argv(path)[:3] == [
        'convert', f'--input={src.as_posix()}', f'--output={dst.as_posix()}'
    ]


@pytest.mark.parametrize('text', [
    '[workflow]\ntype = segmentation and/or tracking\n\n[paths_info]\n'
    'paths =\n\tC:/data\n',
    '[initialization]\nmodel_name = cellpose\n',
    'not an ini file',
    '',
])
def test_other_files_are_not_workflow_files(tmp_path, text):
    path = write_ini(tmp_path / 'other.ini', text)
    assert not workflow.is_workflow_file(path)
    assert not workflow.is_workflow_file(str(tmp_path / 'missing.ini'))


def test_file_edited_with_a_byte_order_mark(tmp_path):
    path = tmp_path / 'wf.ini'
    path.write_text(convert_ini('layout = one-per-pos'), encoding='utf-8-sig')
    assert workflow.is_workflow_file(str(path))
    assert data_cli.workflow_argv(str(path)) == [
        'convert', '--layout=one-per-pos'
    ]


def test_write_replaces_the_file_only_after_the_check(tmp_path):
    saved = saved_workflow(tmp_path)
    out = tmp_path / 'out'
    out.mkdir()
    path = out / 'wf.ini'
    path.write_text('previous file')
    checked = []

    def refuse(temp_path):
        checked.append(temp_path)
        assert workflow.is_workflow_file(temp_path)
        raise errors.UsageError('refused')

    with pytest.raises(errors.UsageError, match='refused'):
        workflow.write_workflow_file(str(path), saved, check=refuse)
    assert os.path.dirname(checked[0]) == str(out)
    assert path.read_text() == 'previous file'
    assert os.listdir(out) == ['wf.ini']

    assert workflow.write_workflow_file(
        str(path), saved, check=lambda temp_path: 'checked'
    ) == 'checked'
    assert workflow.is_workflow_file(str(path))
    assert os.listdir(out) == ['wf.ini']
    with pytest.raises(OSError):
        workflow.write_workflow_file(str(out / 'missing' / 'wf.ini'), saved)


def test_undecodable_file_is_not_a_workflow_file(tmp_path):
    path = tmp_path / 'binary.ini'
    path.write_bytes(b'\xff\xfe[workflow]\x00\x81')
    assert not workflow.is_workflow_file(str(path))


@pytest.mark.parametrize('text, match', [
    ('[workflow]\ntype = measurements\n[convert]\n', 'not a data structure'),
    ('[workflow]\ntype = data structure\n', 'exactly one'),
    (convert_ini('layout = one-per-pos') + '[restructure]\n', 'exactly one'),
    ('[workflow]\ntype = data structure\n[restructure]\n', 'exactly one'),
    (convert_ini('layout = a', 'layout = b'), 'Invalid workflow file'),
])
def test_read_errors(tmp_path, text, match):
    path = write_ini(tmp_path / 'wf.ini', text)
    with pytest.raises(errors.UsageError, match=match):
        workflow.read_workflow_file(path)


# ---------------------------------------------------- workflow_argv / checks
def test_workflow_argv_maps_every_kind_of_option(tmp_path):
    out = tmp_path / 'out'
    path = write_ini(tmp_path / 'wf.ini', convert_ini(
        'input = raw', f'output = {out.as_posix()}', 'layout = one-per-pos',
        'files =', '\tb.czi', '\ta.czi', 'move-raw = False',
        'no-lazy-load = yes', 'use-symlinks = False', 'add-image-name = True',
        'yes = on', 'lens-na =', 'time-range = -5:7', 'positions = 1-3',
    ))
    assert data_cli.workflow_argv(path) == [
        'convert', f'--input={tmp_path / "raw"}', f'--output={out.as_posix()}',
        '--layout=one-per-pos', '--files=b.czi', '--files=a.czi',
        '--no-move-raw',
        '--no-lazy-load', '--add-image-name', '--yes', '--time-range=-5:7',
        '--positions=1-3',
    ]


@pytest.mark.parametrize('line, match', [
    ('unknown = 1', 'Unknown option "unknown"'),
    ('i = raw', 'Unknown option "i"'),
    ('help = True', 'Unknown option "help"'),
    ('trust-metadata = True', 'was removed'),
    ('size-t = 3', 'was removed'),
    ('move-raw = maybe', 'use True or False'),
    ('layout =\n\tone-per-pos\n\tone-per-channel', 'takes one value'),
])
def test_workflow_argv_errors(tmp_path, line, match):
    path = write_ini(tmp_path / 'wf.ini', convert_ini(line))
    with pytest.raises(errors.UsageError, match=match):
        data_cli.workflow_argv(path)


def test_check_argv(tmp_path):
    argv = ['convert', '-i', str(tmp_path), '-o', str(tmp_path / 'o'),
            '--layout', 'one-per-pos']
    assert data_cli.check_argv(argv).command == 'convert'
    for extra, match in [
        (['--lens-na', '0'], 'greater than 0'),
        (['--other-files', 'copy'], 'only for --layout one-per-channel'),
        (['--time-range', '5:2'], 'is after END'),
        (['--channels', 'A,'], 'empty item'),
        (['--image-format', 'png'], 'invalid choice'),
    ]:
        with pytest.raises(errors.UsageError, match=match):
            data_cli.check_argv(argv + extra)


# ---------------------------------------------------------------- running
def test_saved_workflow_converts_like_the_command_line(tmp_path, capsys):
    """The saved file through `run_workflow_file` writes the same files as
    `acdc-data convert` with the same options."""
    src, dst = tmp_path / 'gui' / 'src', tmp_path / 'gui' / 'dst'
    files = layout1_inputs(src, count=2)
    saved = gui_workflow(
        gui_request(src, dst, files=files), LensNA=0.9,
        chNames=['A', 'B'], saveChannels=[True, False],
    )
    path = str(tmp_path / 'wf.ini')
    workflow.write_workflow_file(path, saved)
    assert data_cli.run_workflow_file(
        path, QUIET_JSON, backend_factory=fake_backend
    ) == 0
    err = capsys.readouterr().err
    assert 'acdc-data convert' in err and '--lens-na=0.9' in err

    cli_src, cli_dst = tmp_path / 'cli' / 'src', tmp_path / 'cli' / 'dst'
    layout1_inputs(cli_src, count=2)
    assert data_cli.main([
        'convert', '-i', str(cli_src), '-o', str(cli_dst), '--layout',
        'one-per-pos', '--lens-na', '0.9', '--channels', 'A,B',
        '--save-channels', 'A', *QUIET_JSON,
    ], backend_factory=fake_backend) == 0
    written = files_of(dst)
    assert any(key.endswith('_A.tif') for key in written)
    assert written == files_of(cli_dst)


def test_invalid_workflow_file_runs_nothing(tmp_path, capsys):
    path = write_ini(tmp_path / 'wf.ini', convert_ini('unknown = 1'))
    assert data_cli.run_workflow_file(path, backend_factory=fake_backend) == 2
    err = capsys.readouterr().err
    assert err.startswith('ERROR: Unknown option "unknown"')
    assert os.listdir(tmp_path) == ['wf.ini']


@dataclasses.dataclass
class CliRun:
    """`run_cli`, the calls of `data_cli.run_workflow_file` and the exit
    code it returns."""
    run_cli: object
    calls: list
    exit_code: int = 0
    streams: list = dataclasses.field(default_factory=list)


@pytest.fixture
def cli_run(monkeypatch, tmp_path):
    """`_run.run_cli` without its logger setup (which replaces
    sys.stdout/sys.stderr) and model downloads, with a recording
    `data_cli.run_workflow_file`."""
    from cellacdc import _run
    from cellacdc.myutils import app_info

    def setup_logger(**kwargs):
        return (logging.getLogger('test_workflow_file'), str(tmp_path),
                str(tmp_path / 'cli.log'), 'cli.log')

    def run_workflow_file(path, extra_args=()):
        import sys
        result.calls.append((path, list(extra_args)))
        result.streams.append((sys.stdout, sys.stderr))
        return result.exit_code

    monkeypatch.setattr(app_info, 'setupLogger', setup_logger)
    monkeypatch.setattr(_run, 'download_model_params', lambda: None)
    monkeypatch.setattr(data_cli, 'run_workflow_file', run_workflow_file)
    result = CliRun(_run.run_cli, [])
    return result


def test_run_cli_runs_data_structure_workflows(tmp_path, cli_run,
                                               monkeypatch):
    from cellacdc import config
    path = write_ini(tmp_path / 'wf.ini', convert_ini('layout = one-per-pos'))
    cli_run.run_cli(path)
    assert cli_run.calls == [(path, [])]

    monkeypatch.setitem(config.parser_args, 'yes', True)
    monkeypatch.setitem(config.parser_args, 'debug', True)
    cli_run.exit_code = 2
    with pytest.raises(SystemExit) as info:
        cli_run.run_cli(path)
    assert info.value.code == 2
    assert cli_run.calls[-1] == (path, ['--yes', '--debug'])


def test_run_cli_gives_acdc_data_the_terminal_streams(tmp_path, cli_run,
                                                      monkeypatch):
    """`app_info.setupLogger` wraps sys.stdout/sys.stderr (without file
    descriptors or TTY state); acdc-data gets the wrapped streams and the
    wrappers are back afterwards."""
    import io
    import sys

    class Wrapper(io.StringIO):
        def __init__(self, attribute, stream) -> None:
            super().__init__()
            setattr(self, attribute, stream)

    terminal_out, terminal_err = io.StringIO(), io.StringIO()
    wrapped_out = Wrapper('_stdout', terminal_out)
    wrapped_err = Wrapper('_sys_stderr', terminal_err)
    monkeypatch.setattr(sys, 'stdout', wrapped_out)
    monkeypatch.setattr(sys, 'stderr', wrapped_err)
    path = write_ini(tmp_path / 'wf.ini', convert_ini('layout = one-per-pos'))
    cli_run.run_cli(path)
    assert cli_run.streams == [(terminal_out, terminal_err)]
    assert (sys.stdout, sys.stderr) == (wrapped_out, wrapped_err)


def test_run_cli_reads_other_workflows_as_before(tmp_path, cli_run,
                                                 monkeypatch):
    from cellacdc import load

    def read(path):
        raise LookupError('segmentation workflow reader')

    monkeypatch.setattr(load, 'read_segm_workflow_from_config', read)
    path = write_ini(
        tmp_path / 'segm.ini',
        '[workflow]\ntype = segmentation and/or tracking\n'
    )
    with pytest.raises(LookupError, match='segmentation workflow reader'):
        cli_run.run_cli(path)
    assert cli_run.calls == []


# ------------------------------------------------------------------ worker
def worker_run(tmp_path, files, *, run_now, answers=(), **kwargs):
    """`WorkerRun` (synchronous worker, fake bioio) offering to save a
    workflow; the question is answered with `run_now`. Returns the run and
    the questions: (ConvertWorkflow or exception, signal names so far)."""
    from .test_module0_adapter import SpyBackend, WorkerRun

    run = WorkerRun(tmp_path / 'src', files, tmp_path / 'dst',
                    backend=SpyBackend(), answers=answers, **kwargs)
    asked = []

    def answer(convert_workflow) -> None:
        asked.append((convert_workflow, list(run.names)))
        run.worker.runNow = run_now

    run.worker.offerSaveWorkflow = True
    run.worker.sigAskRunNowOrSaveWorkflow.connect(answer)
    return run.run(), asked


@conditions.requires_qt
def test_worker_asks_once_after_the_first_dialog(tmp_path):
    from .test_module0_adapter import one_per_pos_files, written_positions

    files = one_per_pos_files(tmp_path / 'src', count=2)
    run, asked = worker_run(tmp_path, files, run_now=True)
    assert len(asked) == 1
    convert_workflow, names_then = asked[0]
    assert names_then.count('confirmMetadata') == 1
    assert names_then[-1] == 'confirmMetadata'
    assert convert_workflow.option('files') == tuple(files)
    assert run.names.count('confirmMetadata') == 2
    assert run.task_ended == 'ended'
    assert written_positions(tmp_path / 'dst') == ['Position_1', 'Position_2']


@conditions.requires_qt
def test_save_moves_and_writes_nothing(tmp_path):
    from .test_module0_adapter import one_per_pos_files

    files = one_per_pos_files(tmp_path / 'src', count=2)
    before = conditions.tree_snapshot(str(tmp_path / 'src'),
                                      str(tmp_path / 'dst'))
    run, asked = worker_run(tmp_path, files, run_now=False,
                            move_raw_microscopy_files=True)
    assert conditions.tree_snapshot(
        str(tmp_path / 'src'), str(tmp_path / 'dst')
    ) == before
    assert run.worker.backend.tasks == ['read_metadata', 'read_sample']
    assert run.task_ended == 'cancelled'
    convert_workflow = asked[0][0]
    assert convert_workflow.option('move-raw') is True
    assert convert_workflow.option('input') == \
        str(tmp_path / 'src').replace('\\', '/')


@conditions.requires_qt
def test_not_asked_after_cancel_and_asked_after_the_eye_reread(tmp_path):
    from .test_module0_adapter import one_per_pos_files

    files = one_per_pos_files(tmp_path / 'src', count=1, Z=2)
    _, asked = worker_run(tmp_path, files, run_now=True,
                          answers=[{'cancel': True}])
    assert asked == []

    reread = {'requestedReadingSampleImageDataAgain': True, 'SizeZ': 1}
    run, asked = worker_run(tmp_path, files, run_now=False,
                            answers=[reread, {'SizeZ': 1}])
    assert len(asked) == 1
    assert asked[0][1].count('confirmMetadata') == 2
    # SizeZ edited: the command line cannot reproduce it
    assert asked[0][0].unsupported[0].startswith('SizeZ')


@conditions.requires_qt
def test_builder_error_is_passed_to_the_gui(tmp_path, monkeypatch):
    from .test_module0_adapter import one_per_pos_files, written_positions

    def fail(*args, **kwargs):
        raise RuntimeError('builder failed')

    monkeypatch.setattr(workflow, 'gui_convert_workflow', fail)
    files = one_per_pos_files(tmp_path / 'src', count=1)
    run, asked = worker_run(tmp_path, files, run_now=True)
    assert isinstance(asked[0][0], RuntimeError)
    assert written_positions(tmp_path / 'dst') == ['Position_1']


# ------------------------------------------------------- createDataStructWin
def plain(text) -> str:
    text = re.sub(r'<br\s*/?>', '\n', str(text))
    return ' '.join(re.sub(r'<[^>]+>', ' ', text).split())


class Boxes:
    """Scripted `widgets_message_box.myMessageBox`: every box shown is
    logged as (method, title, plain text, button texts, kwargs) and clicks
    the next scripted answer (an index into its buttons; 'cancel' or no
    answer: Cancel)."""
    def __init__(self) -> None:
        self.log: list[tuple] = []
        self.script: list = []

    def __call__(self, *args, **kwargs):
        boxes = self

        class Box:
            def __init__(self) -> None:
                self.cancel = True
                self.clickedButton = None

            def _show(self, method, parent, title, text,
                      buttonsTexts=('Ok',), **kwargs):
                answer = boxes.script.pop(0) if boxes.script else 'cancel'
                boxes.log.append((
                    method, title, plain(text),
                    [b if isinstance(b, str) else b.text().strip()
                     for b in buttonsTexts],
                    kwargs,
                ))
                if answer != 'cancel':
                    self.cancel = False
                    self.clickedButton = buttonsTexts[answer]
                return buttonsTexts

            def question(self, *args, **kwargs):
                return self._show('question', *args, **kwargs)

            def warning(self, *args, **kwargs):
                return self._show('warning', *args, **kwargs)

            def critical(self, *args, **kwargs):
                return self._show('critical', *args, **kwargs)

            def information(self, *args, **kwargs):
                return self._show('information', *args, **kwargs)

        return Box()

    def titles(self) -> list[str]:
        return [entry[1] for entry in self.log]


SAVE, RUN_NOW = 1, 2
"""Buttons of the question: Cancel, Save and run later, Run now."""


@pytest.fixture(scope='module')
def qapp():
    """The QApplication, kept alive for the widgets of the module."""
    return conditions.qapp()


@pytest.fixture
def host(qapp, monkeypatch, tmp_path):
    """A stand-in for `createDataStructWin` with its workflow slots, scripted
    message boxes (`host.boxes`) and file dialogs (`host.filenames`: next
    file names, None = Cancel; the folder is `host.folder`)."""
    from cellacdc.data_structure import data_struct
    from cellacdc.myutils import filesystem
    from cellacdc.shared.dialogs import (
        file_selection as dialogs_file_selection
    )
    from cellacdc.shared.widgets import message_box as widgets_message_box

    from .test_module0_adapter import CheckingWaitCondition, RecordingMutex

    Win = data_struct.createDataStructWin
    boxes = Boxes()
    monkeypatch.setattr(widgets_message_box, 'myMessageBox', boxes)
    monkeypatch.setattr(filesystem, 'getMostRecentPath', lambda: '')

    class Host:
        askRunNowOrSaveWorkflow = Win.askRunNowOrSaveWorkflow
        _askRunNowOrSaveWorkflow = Win._askRunNowOrSaveWorkflow
        _runNowOrSaveWorkflowText = Win._runNowOrSaveWorkflowText
        warnWorkflowCannotBeSaved = Win.warnWorkflowCannotBeSaved
        saveWorkflowToConfigFile = Win.saveWorkflowToConfigFile
        showWorkflowSaved = Win.showWorkflowSaved
        taskEnded = Win.taskEnded

        def __init__(self) -> None:
            self.boxes = boxes
            self.filenames = []
            self.filename_dialogs = []
            self.folder = str(tmp_path / 'workflows')
            self.logs = []
            self.closed = False
            self.mutex = RecordingMutex()
            self.waitCond = Wakes()
            self.worker = type('Worker', (), {'runNow': None})()
            self.savedWorkflowFilepath = None

        def log(self, text) -> None:
            self.logs.append(text)

        def close(self) -> None:
            self.closed = True

    class Wakes(CheckingWaitCondition):
        def __init__(self) -> None:
            self.wakes = []

        def wakeAll(self) -> None:
            self.wakes.append(the_host.mutex.locked)

    class FilenameDialog:
        def __init__(self, **kwargs) -> None:
            the_host.filename_dialogs.append(kwargs)
            filename = the_host.filenames.pop(0) if the_host.filenames \
                else None
            self.cancel = filename is None
            self.filename = filename

        def exec_(self) -> None:
            pass

    monkeypatch.setattr(dialogs_file_selection, 'filenameDialog',
                        FilenameDialog)
    monkeypatch.setattr(
        dialogs_file_selection, 'get_existing_directory',
        lambda **kwargs: the_host.folder
    )
    the_host = Host()
    os.makedirs(the_host.folder)
    return the_host


def saved_workflow(tmp_path, **kwargs) -> workflow.ConvertWorkflow:
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    files = layout1_inputs(src, count=2)
    return gui_workflow(gui_request(src, dst, files=files), **kwargs)


@conditions.requires_qt
def test_run_now(host, tmp_path):
    host.boxes.script = [RUN_NOW]
    host.askRunNowOrSaveWorkflow(saved_workflow(tmp_path))
    assert host.worker.runNow is True
    assert host.waitCond.wakes == [True] and not host.mutex.locked
    assert host.boxes.titles() == ['Run conversion now?']
    method, _, text, buttons, _ = host.boxes.log[0]
    assert buttons == ['Cancel', 'Save and run later', 'Run now']
    assert 'Nothing has been moved or written yet' in text
    assert 'acdc -p' in text
    assert 'NOTE: The workflow does not show the metadata dialog for the ' \
        'other 1 file(s)' in text
    assert host.savedWorkflowFilepath is None
    assert os.listdir(host.folder) == []


@conditions.requires_qt
def test_save_and_run_later(host, tmp_path):
    host.boxes.script = [SAVE]
    host.filenames = ['wf.ini']
    host.askRunNowOrSaveWorkflow(saved_workflow(tmp_path, LensNA=0.9))
    path = os.path.join(host.folder, 'wf.ini')
    assert host.worker.runNow is False and host.waitCond.wakes == [True]
    assert host.savedWorkflowFilepath == path
    assert workflow.is_workflow_file(path)
    argv = data_cli.workflow_argv(path)
    assert '--lens-na=0.9' in argv
    assert host.logs == [
        f'Data structure workflow saved to "{path}"',
        f'Run it with: acdc -p "{path}"',
        f'Equivalent command: {data_cli.command_line(argv)}',
    ]
    entry = host.filename_dialogs[0]
    assert entry['ext'] == '.ini'
    assert entry['defaultEntry'].endswith(workflow.FILENAME_SUFFIX)

    # taskEnded after the save: the "workflow saved" box, not "cancelled"
    host.worker.cancelled, host.worker.isCriticalError = True, False
    host.taskEnded()
    method, title, text, _, kwargs = host.boxes.log[-1]
    assert (method, title) == ('information', 'Workflow saved')
    assert 'nothing was converted' in text
    assert kwargs['commands'] == (f'acdc -p "{path}"',)
    assert host.closed


@conditions.requires_qt
def test_reuse_note(host, tmp_path):
    host.boxes.script = [RUN_NOW]
    host.askRunNowOrSaveWorkflow(saved_workflow(tmp_path, overWrite=True))
    assert 'as "Use the above metadata for all the next positions"' in \
        host.boxes.log[0][2]


@conditions.requires_qt
def test_cancel_stops(host, tmp_path):
    host.boxes.script = ['cancel']
    host.askRunNowOrSaveWorkflow(saved_workflow(tmp_path))
    assert host.worker.runNow is False and host.waitCond.wakes == [True]
    assert host.logs == ['Conversion process cancelled.']
    assert host.savedWorkflowFilepath is None


@conditions.requires_qt
def test_unsupported_settings_warn_and_ask_again(host, tmp_path):
    convert_workflow = dataclasses.replace(
        saved_workflow(tmp_path),
        unsupported=('SizeT (number of frames) was changed from 3 to 2: '
                     'the command line reads it from the files.',)
    )
    host.boxes.script = [SAVE, 0, RUN_NOW]
    host.askRunNowOrSaveWorkflow(convert_workflow)
    assert host.boxes.titles() == [
        'Run conversion now?', 'Workflow file not available',
        'Run conversion now?',
    ]
    assert 'SizeT (number of frames) was changed' in host.boxes.log[1][2]
    assert host.worker.runNow is True
    assert host.filename_dialogs == []


@conditions.requires_qt
def test_builder_exception_cannot_be_saved(host):
    host.boxes.script = [SAVE, 0, 'cancel']
    host.askRunNowOrSaveWorkflow(RuntimeError('builder failed'))
    assert 'RuntimeError: builder failed' in host.boxes.log[1][2]
    assert 'Traceback' not in host.boxes.log[1][2]
    assert host.worker.runNow is False


@conditions.requires_qt
def test_cancelled_file_dialog_and_kept_file_ask_again(host, tmp_path):
    existing = os.path.join(host.folder, 'old.ini')
    write_ini(existing, 'keep me')
    # Save -> file name Cancel; Save -> existing name, do not overwrite;
    # Save -> existing name, overwrite
    host.boxes.script = [SAVE, SAVE, 'cancel', SAVE, 1]
    host.filenames = [None, 'old.ini', 'old.ini']
    host.askRunNowOrSaveWorkflow(saved_workflow(tmp_path))
    assert host.boxes.titles() == [
        'Run conversion now?', 'Run conversion now?', 'File exists',
        'Run conversion now?', 'File exists',
    ]
    assert host.savedWorkflowFilepath == existing
    assert workflow.is_workflow_file(existing)


@conditions.requires_qt
def test_file_refused_by_the_command_line_is_not_saved(host, tmp_path):
    """The file the user agreed to overwrite is kept."""
    convert_workflow = saved_workflow(tmp_path)
    convert_workflow = dataclasses.replace(
        convert_workflow,
        options=convert_workflow.options + (('lens-na', '0.0'),)
    )
    existing = write_ini(os.path.join(host.folder, 'wf.ini'), 'keep me')
    host.boxes.script = [SAVE, 1, 0, 'cancel']
    host.filenames = ['wf.ini']
    host.askRunNowOrSaveWorkflow(convert_workflow)
    assert host.boxes.titles() == [
        'Run conversion now?', 'File exists', 'Workflow file not saved',
        'Run conversion now?',
    ]
    method, _, _, _, kwargs = host.boxes.log[2]
    assert method == 'critical'
    assert 'greater than 0' in kwargs['detailsText']
    assert os.listdir(host.folder) == ['wf.ini']
    assert open(existing).read() == 'keep me'
    assert host.savedWorkflowFilepath is None


@conditions.requires_qt
def test_unwritable_folder_asks_again(host, tmp_path):
    host.folder = str(tmp_path / 'missing')
    host.boxes.script = [SAVE, 0, RUN_NOW]
    host.filenames = ['wf.ini']
    host.askRunNowOrSaveWorkflow(saved_workflow(tmp_path))
    assert host.boxes.titles() == [
        'Run conversion now?', 'Workflow file not saved',
        'Run conversion now?',
    ]
    method, _, text, _, _ = host.boxes.log[1]
    assert method == 'warning' and 'could not be written' in text
    assert host.worker.runNow is True
    assert host.savedWorkflowFilepath is None


@conditions.requires_qt
def test_question_lists_the_differences_from_run_now(host, tmp_path):
    host.boxes.script = [RUN_NOW]
    host.askRunNowOrSaveWorkflow(saved_workflow(tmp_path, chNames=['A', 'B']))
    text = host.boxes.log[0][2]
    assert 'Differences from "Run now":' in text
    assert 'stops the whole run before anything is written' in text


# ---------------------------------------------------------- GUI parity
@pytest.mark.slow
@conditions.requires_qt
@conditions.requires_bioio
@pytest.mark.parametrize('scenario_id', list(CLI_FLAGS))
def test_saved_workflow_writes_the_same_files_as_run_now(
        scenario_id, tmp_path, monkeypatch, capsys):
    """Every golden scenario with a command line equivalent (the edited
    sizes of S14/S18 cannot be saved; S15 cancels and S16 is unreadable):
    "Save and run later" in the first dialog changes nothing, and the saved
    file run like `acdc -p` writes the same files as "Run now"."""
    from cellacdc.data_structure import data_struct

    from . import harness_module0
    from .test_cli_gui_parity import (
        _assert_same_files, _gui_run, _make_inputs, _manifests
    )

    saved = []

    class SavingWorker(data_struct.bioFormatsWorker):
        """Answers "Save and run later" (the GUI then writes the file)."""
        def __init__(self, *args, backend=None, **kwargs) -> None:
            # `backend` named: the harness checks the signature for it
            super().__init__(*args, backend=backend, **kwargs)
            self.offerSaveWorkflow = True
            self.sigAskRunNowOrSaveWorkflow.connect(self.save)

        def save(self, convert_workflow) -> None:
            saved.append(convert_workflow)
            self.runNow = False

    with monkeypatch.context() as patch:
        patch.setattr(data_struct, 'bioFormatsWorker', SavingWorker)
        record = harness_module0.run_module0_scenario(
            scenario_id, str(tmp_path / 'saved'),
            backend=backends.InProcessBackend()
        )
    assert record['exceptions'] == [] and len(saved) == 1
    assert saved[0].unsupported == ()
    # "Save and run later" changed nothing
    fresh_src, fresh_dst = _make_inputs(scenario_id, tmp_path / 'fresh')
    fresh = _manifests(fresh_src, fresh_dst)
    for part in ('src', 'dst'):
        assert manifest.diff_manifests(fresh[part], record[part]) == []

    path = str(tmp_path / 'wf.ini')
    workflow.write_workflow_file(path, saved[0])
    assert data_cli.run_workflow_file(
        path, QUIET_JSON, backend_factory=backends.InProcessBackend
    ) == 0, capsys.readouterr().err

    src, dst = tmp_path / 'saved' / 'src', tmp_path / 'saved' / 'dst'
    _assert_same_files(
        _gui_run(scenario_id, tmp_path / 'gui'),
        _manifests(str(src), str(dst))
    )
