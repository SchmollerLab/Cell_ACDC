"""Data structure workflow files: a conversion of the data structure module
("Create data structure from microscopy/image file(s)...") saved as an INI
file, to run it later (e.g. on a computer without a display) with
``acdc -p <file>``.

The GUI asks "Run now / Save and run later" once, after the first metadata
dialog was confirmed and before any file was moved or written
(``createDataStructWin.askRunNowOrSaveWorkflow``). "Save" writes the file
with ``write_workflow_file(path, gui_convert_workflow(...))`` and converts
nothing. ``acdc -p`` (``_run.run_cli``) recognises the file with
``is_workflow_file`` and runs the equivalent ``acdc-data convert`` command
(``data_cli.run_workflow_file``: ``data_cli.workflow_argv`` turns the
options into the command line).

File layout (UTF-8)::

    [workflow]
    type = data structure

    [convert]
    input = C:/data/raw
    output = C:/data/experiment
    layout = one-per-pos
    files =
        pos1.czi
        pos2.czi
    on-existing = error
    move-raw = True
    ...

The ``[convert]`` section has one option per long option of ``acdc-data
convert`` (the name without the leading ``--``; ``acdc-data convert -h``
lists them, including the common options such as ``yes`` or
``log-file``). Booleans are True/False (``move-raw = False`` gives
``--no-move-raw``), options with several values (``files``) take one value
per line, an empty value keeps the default and relative paths are relative
to the folder of the workflow file.

What the GUI writes (``gui_convert_workflow``):

- the setup dialog choices: source and destination folders, layout, the
  selected files, ``move-raw``, ``use-symlinks``, ``lazy-load``,
  ``other-files`` (one file per channel) and ``on-existing``: the choice of
  the "existing Position folders" box when the destination had Position
  folders, else ``error`` (the command line default; the GUI's "Run now"
  writes into the empty destination). ``image-format`` is ``tif`` with
  symbolic links (they ignore the format). ``rename-invalid`` is written
  when a selected name is invalid but its planned rename keeps it as it
  is (a leading run of invalid characters, which the setup dialog's rename
  buttons keep too);
- the metadata confirmed in the first dialog. A metadata option is written
  when the command line would not derive the same value from the file
  itself (``metadata.settings_from_metadata`` without overrides, the
  "baseline"), so a single file is converted exactly as with "Run now".
  With several files (one file per position) the dialog choice for the
  next files decides what the other files get:

  * "Use the above metadata for all the next positions" ('reuse'): every
    metadata option is written, so every file gets the confirmed values;
  * "Ok" ('ask') and "Trust metadata reader" ('trust'): only the edited
    values are written, so the other files use their own metadata with
    the same edits, without a dialog. A value that differs from the file
    only by the rounding of its dialog field (LensNA and wavelengths 2
    decimals, frame interval 6, pixel sizes 7, in the file's unit) counts
    as unedited: the files get their exact values, the first file too
    (with "Run now" it gets the rounded one).

  The metadata options that are not written are listed as comments with
  the value of the first file. Where several files can give another result
  than "Run now", ``ConvertWorkflow.notes`` says so (shown by the GUI's
  question and written as comments): with "Trust", an edited reader value
  (LensNA, frame interval, pixel sizes, wavelengths) reaches every file
  instead of only the first one; a later file with another number of
  channels or fewer frames than the frames to save, for which the GUI
  asks again (with "Trust", a file with another number of channels gets
  its own channels instead), stops the whole run before anything is
  written when the channels, wavelengths, saved channels or frames are
  written.

What cannot be saved (``ConvertWorkflow.unsupported``, the GUI refuses):
edited SizeT, SizeZ, SizeC or SizeS (the command line reads them from the
files); channel names that are empty or not unique, ignoring case, when
names or saved channels are written (also unsaved channels: the command
line selects the saved channels by name); folder or file names that an
INI value or the command line cannot keep (leading or trailing spaces,
line breaks, a file name starting with "#" or ";" or with invalid
characters that the command line would rename).
"""
from __future__ import annotations

import configparser
import datetime
import os
import tempfile
import textwrap
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Sequence, Union

from . import errors, metadata, planning, sources, units

if TYPE_CHECKING:
    from .convert import ConfirmContext, ConvertRequest

WORKFLOW_SECTION = 'workflow'
TYPE_OPTION = 'type'
WORKFLOW_TYPE = 'data structure'
COMMANDS = ('convert',)
"""``acdc-data`` commands a workflow file can run (its section name)."""
FILENAME_SUFFIX = '_acdc_data_structure_workflow'
"""End of the default file name (after a timestamp), without extension."""
ENCODING = 'utf-8'
READ_ENCODING = 'utf-8-sig'
"""Files edited with some editors start with a byte order mark."""

OptionValue = Union[str, bool, tuple]
"""Text, True/False, or a tuple of texts (one per line)."""

METADATA_OPTIONS = (
    'lens-na', 'time-increment', 'physical-size-x', 'physical-size-y',
    'physical-size-z', 'channels', 'em-wavelens', 'save-channels',
    'positions', 'time-range', 'add-image-name',
)
"""Metadata options in the order they are written."""
READER_OPTIONS = (
    'lens-na', 'time-increment', 'physical-size-x', 'physical-size-y',
    'physical-size-z', 'em-wavelens',
)
"""Metadata options that "Trust metadata reader" reads from each later
file."""
FIT_OPTIONS = ('channels', 'em-wavelens', 'save-channels', 'time-range')
"""Metadata options that every file must fit (number of channels, channel
names, frames)."""
DIALOG_DECIMALS = {
    'lens_na': 2, 'time_increment': 6, 'physical_size': 7, 'em_wavelen': 2,
}
"""Decimals of the metadata dialog fields (values in the file's unit)."""
COMMENT_PREFIXES = ('#', ';')
"""Lines starting with these are INI comments (also in multi-line
values)."""

_SIZE_LABELS = (
    ('size_t', 'SizeT (number of frames)'),
    ('size_z', 'SizeZ (number of z-slices)'),
    ('size_c', 'SizeC (number of channels)'),
    ('size_s', 'SizeS (number of positions)'),
)


@dataclass(frozen=True)
class ConvertWorkflow:
    """``acdc-data convert`` options equivalent to a GUI conversion.

    Attributes
    ----------
    options : tuple of (name, value)
        Options of the ``[convert]`` section in file order (name without
        ``--``; value: text, bool or tuple of texts).
    file_values : tuple of (name, value)
        Metadata options left out (each file's own metadata is used) with
        the value of the first file, written as comments.
    unsupported : tuple of str
        GUI settings the command line cannot reproduce; the GUI refuses to
        save the workflow when there is any.
    notes : tuple of str
        Where the saved workflow can give another result than "Run now"
        (several files only); shown by the GUI and written as comments.
    first_file : str
        Label of the first metadata unit (file name; one file per channel:
        the basename).
    num_files : int
        Number of metadata units (files with their own metadata dialog).
    apply_to_next : str
        Dialog choice for the next files ('ask', 'trust' or 'reuse').
    """
    options: tuple[tuple[str, OptionValue], ...]
    file_values: tuple[tuple[str, OptionValue], ...] = ()
    unsupported: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    first_file: str = ''
    num_files: int = 1
    apply_to_next: str = 'ask'

    def option(self, name: str, default: OptionValue | None = None):
        """Value of option ``name`` (``default`` when not written)."""
        for key, value in self.options:
            if key == name:
                return value
        return default


def _number(value: float) -> str:
    """Shortest text that reads back as the same float."""
    return repr(float(value))


def metadata_option_values(
        settings: metadata.ConversionSettings
    ) -> dict[str, OptionValue | None]:
    """Value of every metadata option for ``settings`` (None or False: the
    command line default, i.e. nothing to write)."""
    names = settings.channel_names
    saved = [name for name, save in zip(names, settings.save_channels) if save]
    positions = settings.selected_positions
    time_range = settings.time_range
    return {
        'lens-na': _number(settings.lens_na),
        'time-increment': _number(settings.time_increment_s),
        'physical-size-x': _number(settings.physical_size_x_um),
        'physical-size-y': _number(settings.physical_size_y_um),
        'physical-size-z': _number(settings.physical_size_z_um),
        'channels': ','.join(names),
        'em-wavelens': ','.join(_number(w) for w in settings.em_wavelens),
        'save-channels': (
            None if len(saved) == len(names) else ','.join(saved)
        ),
        'positions': (
            None if positions is None
            else ','.join(str(pos) for pos in sorted(positions))
        ),
        'time-range': (
            None if time_range is None else f'{time_range[0]}:{time_range[1]}'
        ),
        'add-image-name': bool(settings.add_image_name),
    }


def _is_default(value: OptionValue | None) -> bool:
    return value is None or value is False


def _baseline(ctx: ConfirmContext) -> metadata.ConversionSettings | None:
    """Settings the command line derives from the first file without
    overrides (None when it cannot: e.g. an unknown unit)."""
    try:
        settings, _ = metadata.settings_from_metadata(
            ctx.resolved, None, layout=ctx.layout, context=ctx.unit.label,
            scene_names=ctx.raw.scene_names
        )
    except errors.SettingsError:
        return None
    return settings


def _shown(value: float, decimals: int) -> set[float]:
    """What a dialog field with ``decimals`` shows for ``value`` (Python's
    and printf's rounding, which differ only for exact halves)."""
    return {round(value, decimals), float(f'{value:.{decimals}f}')}


def rounding_only_options(
        settings: metadata.ConversionSettings,
        baseline: metadata.ConversionSettings,
        resolved: metadata.ResolvedMetadata
    ) -> set[str]:
    """Metadata options whose dialog value is the file value as its field
    shows it (``DIALOG_DECIMALS``, in the file's unit, then converted like
    the dialog does): unedited, although not equal to the exact value."""
    decimals = DIALOG_DECIMALS
    names = set()
    if settings.lens_na in _shown(baseline.lens_na, decimals['lens_na']):
        names.add('lens-na')
    em_wavelens = settings.em_wavelens
    if len(em_wavelens) == len(baseline.em_wavelens) and all(
            value in _shown(file_value, decimals['em_wavelen'])
            for value, file_value in zip(em_wavelens, baseline.em_wavelens)):
        names.add('em-wavelens')
    try:
        shown = {
            units.time_increment_to_seconds(
                value, resolved.time_increment_unit
            )
            for value in _shown(
                resolved.time_increment, decimals['time_increment']
            )
        }
        if settings.time_increment_s in shown:
            names.add('time-increment')
        for axis in 'xyz':
            shown = {
                units.physical_size_to_um(value, resolved.physical_size_unit)
                for value in _shown(
                    getattr(resolved, f'physical_size_{axis}'),
                    decimals['physical_size']
                )
            }
            if getattr(settings, f'physical_size_{axis}_um') in shown:
                names.add(f'physical-size-{axis}')
    except (errors.SettingsError, TypeError, ValueError):
        pass
    return names


def _on_existing(request: ConvertRequest) -> str:
    """``on-existing`` value: the GUI policy when the destination has
    Position folders, else 'error' (the GUI's ADD then only means "write
    into the empty destination")."""
    on_existing = planning.OnExisting(request.on_existing)
    if (
        on_existing == planning.OnExisting.ADD
        and not planning.existing_position_numbers(request.dst_dir)
    ):
        return planning.OnExisting.ERROR.value
    return on_existing.value


def path_text(path: str, sep: str = os.sep) -> str:
    """``path`` as written in the file: '/' separators on Windows (as the
    segmentation workflow files), unchanged elsewhere (a backslash is a
    file name character there)."""
    return path.replace('\\', '/') if sep == '\\' else path


def _text_problems(what: str, texts: Sequence[str]) -> list[str]:
    """Texts that an INI value cannot keep (leading/trailing spaces, line
    breaks, empty)."""
    problems = []
    for text in texts:
        if not text or text != text.strip() or '\n' in text or '\r' in text:
            problems.append(
                f'The {what} "{text}" starts or ends with a space or '
                'contains a line break: a workflow file cannot store it.'
            )
    return problems


def _file_name_problems(files: Sequence[str]) -> tuple[list[str], bool]:
    """(problems, whether ``rename-invalid`` is needed) of the selected
    file names: names that would be read as INI comments, and invalid
    names. The command line refuses invalid names unless
    ``--rename-invalid``, which renames them; names whose planned rename is
    no rename (a leading run of invalid characters, kept by the setup
    dialog's rename buttons too) are accepted as they are with it."""
    problems = _text_problems('file name', files)
    for name in files:
        if name.strip().startswith(COMMENT_PREFIXES):
            problems.append(
                f'The file name "{name}" starts with "#" or ";": a workflow '
                'file would read it as a comment. Rename the file.'
            )
    invalid = sources.find_invalid_filenames(files)
    renamed = [
        name for name in invalid
        if sources.planned_valid_filename(name, '_') != name
    ]
    if renamed:
        problems.append(
            'These file names contain invalid characters, which the '
            f'command line would replace: {", ".join(renamed)}. Rename '
            'the files (e.g. with the rename buttons of the setup dialog).'
        )
    return problems, bool(invalid) and not renamed


def _channel_name_problems(names: Sequence[str]) -> list[str]:
    """Channel names the command line cannot use when it gets them (or the
    channels to save) as options: empty or not unique ignoring case (it
    selects the saved channels by name)."""
    keys = [name.casefold() for name in names]
    if all(names) and len(set(keys)) == len(keys):
        return []
    return [
        f'The channel names {", ".join(repr(n) for n in names)} are empty '
        'or not unique (ignoring case): in a workflow file every channel, '
        'also one that is not saved, needs its own name.'
    ]


def _notes(
        written: Sequence[str], num_files: int, apply_to_next: str
    ) -> list[str]:
    """Where several files can be converted differently than with "Run
    now" (``ConvertWorkflow.notes``)."""
    if num_files < 2:
        return []
    notes = []
    edited = [name for name in READER_OPTIONS if name in written]
    if apply_to_next == 'trust' and edited:
        notes.append(
            f'The changed {", ".join(edited)} apply to every file (with '
            '"Trust metadata reader", Run now uses them for the first file '
            'only and the values read from each file for the others).'
        )
    fit = [name for name in FIT_OPTIONS if name in written]
    if fit:
        notes.append(
            'A later file with another number of channels, other channel '
            'names or fewer frames than the frames to save stops the whole '
            f'run before anything is written ({", ".join(fit)}); Run now '
            'asks again for that file'
            + (
                ' (with "Trust metadata reader", a file with another number '
                'of channels gets its own channels instead).'
                if apply_to_next == 'trust' else '.'
            )
        )
    return notes


def gui_convert_workflow(
        request: ConvertRequest, ctx: ConfirmContext,
        settings: metadata.ConversionSettings, apply_to_next: str = 'ask'
    ) -> ConvertWorkflow:
    """Options of ``acdc-data convert`` equivalent to the GUI conversion of
    ``request`` with ``settings`` confirmed in the dialog of the first
    metadata unit ``ctx`` (see the module docstring for the rules).

    Read-only: it only checks the destination for existing Position
    folders.
    """
    layout = sources.RawLayout(request.layout)
    num_files = len(sources.metadata_units(
        layout, request.files, request.one_per_channel
    ))
    resolved = ctx.resolved
    unsupported = []
    for field, label in _SIZE_LABELS:
        file_value = getattr(resolved, field)
        value = getattr(settings, field)
        if value != file_value:
            unsupported.append(
                f'{label} was changed from {file_value} to {value}: the '
                'command line reads it from the files.'
            )
    unsupported.extend(_text_problems(
        'folder', (request.src_dir, request.dst_dir)
    ))
    file_problems, rename_invalid = _file_name_problems(request.files)
    unsupported.extend(file_problems)

    # Symbolic links ignore the image format
    to_h5 = settings.to_h5 and not request.use_symlinks
    options: list[tuple[str, OptionValue]] = [
        ('input', path_text(request.src_dir)),
        ('output', path_text(request.dst_dir)),
        ('layout', layout.cli_name),
        ('files', tuple(request.files)),
    ]
    if rename_invalid:
        options.append(('rename-invalid', 'underscore'))
    options.extend([
        ('on-existing', _on_existing(request)),
        ('move-raw', bool(request.move_raw)),
        ('use-symlinks', bool(request.use_symlinks)),
        ('lazy-load', bool(request.lazy_load)),
        ('image-format', 'h5' if to_h5 else 'tif'),
    ])
    if layout == sources.RawLayout.ONE_FILE_PER_CHANNEL:
        options.append(('other-files', request.other_files))

    values = metadata_option_values(settings)
    baseline = _baseline(ctx)
    file_values = None if baseline is None else metadata_option_values(
        baseline
    )
    write_all = file_values is None or (
        num_files > 1 and apply_to_next == 'reuse'
    )
    unedited = set()
    if not write_all and num_files > 1:
        unedited = rounding_only_options(settings, baseline, resolved)
    written = []
    commented = []
    for name in METADATA_OPTIONS:
        value = values[name]
        file_value = None if file_values is None else file_values[name]
        write = write_all or (value != file_value and name not in unedited)
        if write and not _is_default(value):
            options.append((name, value))
            written.append(name)
        elif not write and not _is_default(file_value):
            commented.append((name, file_value))
    if 'channels' in written or 'save-channels' in written:
        unsupported.extend(_channel_name_problems(settings.channel_names))
    return ConvertWorkflow(
        options=tuple(options), file_values=tuple(commented),
        unsupported=tuple(unsupported),
        notes=tuple(_notes(written, num_files, apply_to_next)),
        first_file=ctx.unit.label, num_files=num_files,
        apply_to_next=apply_to_next,
    )


# ------------------------------------------------------------------ files
def default_filename(now: datetime.datetime | None = None) -> str:
    """``<YYYY-mm-dd_HH-MM>_acdc_data_structure_workflow`` (no extension;
    the timestamp convention of the segmentation workflow files)."""
    now = datetime.datetime.now() if now is None else now
    return f'{now.strftime("%Y-%m-%d_%H-%M")}{FILENAME_SUFFIX}'


def _value_lines(name: str, value: OptionValue) -> list[str]:
    if isinstance(value, bool):
        return [f'{name} = {value}']
    if isinstance(value, tuple):
        return [f'{name} ='] + [f'\t{item}' for item in value]
    return [f'{name} = {value}']


def _comment_text(value: OptionValue) -> str:
    if isinstance(value, tuple):
        return ', '.join(value)
    return str(value)


def format_workflow(
        workflow: ConvertWorkflow, *, command: str = 'convert',
        now: datetime.datetime | None = None
    ) -> str:
    """Text of the workflow file (module docstring layout), with a header
    comment that says how to run it."""
    now = datetime.datetime.now() if now is None else now
    lines = [
        '; Cell-ACDC data structure workflow, saved on '
        f'{now.strftime("%Y-%m-%d %H:%M")} by the module',
        '; "Create data structure from microscopy/image file(s)".',
        ';',
        '; Run it (no display needed) with:',
        ';     acdc -p "<path of this file>"',
        f'; which runs "acdc-data {command}" with the options of the '
        f'[{command}] section.',
        f'; Option names are the long options of "acdc-data {command} -h" '
        'without "--".',
        '; Booleans are True or False, one file name per line, an empty '
        'value uses',
        '; the default and relative paths are relative to the folder of '
        'this file.',
    ]
    if workflow.notes:
        lines.extend([';', '; Differences from "Run now":'])
        for note in workflow.notes:
            wrapped = textwrap.wrap(note, width=74)
            lines.append(f'; - {wrapped[0]}')
            lines.extend(f';   {line}' for line in wrapped[1:])
    lines.extend([
        '',
        f'[{WORKFLOW_SECTION}]',
        f'{TYPE_OPTION} = {WORKFLOW_TYPE}',
        '',
        f'[{command}]',
    ])
    for name, value in workflow.options:
        lines.extend(_value_lines(name, value))
    if workflow.file_values:
        if workflow.num_files > 1:
            whose = "each file's own metadata is used"
        else:
            whose = 'the metadata of the file is used'
        lines.extend([
            '',
            f'; Not set above, so {whose}. Values of the first file',
            f'; ({workflow.first_file}); uncomment a line to use the value '
            'for every file:',
        ])
        lines.extend(
            f'; {name} = {_comment_text(value)}'
            for name, value in workflow.file_values
        )
    return '\n'.join(lines) + '\n'


def write_workflow_file(
        path: str, workflow: ConvertWorkflow, *, command: str = 'convert',
        check: Callable[[str], object] | None = None
    ):
    """Write ``workflow`` to ``path`` (UTF-8, ``format_workflow``) and
    return what ``check`` returned.

    The text goes to a temporary file in the folder of ``path`` first;
    ``check(temporary path)`` may raise to refuse it (e.g. the command line
    checks). Only then the file replaces ``path``, so an existing file is
    kept when writing or the check fails.

    Raises
    ------
    OSError
        The file cannot be written (the temporary file is removed).
    Exception
        Whatever ``check`` raised.
    """
    text = format_workflow(workflow, command=command)
    folder = os.path.dirname(os.path.abspath(path))
    handle, temp_path = tempfile.mkstemp(
        prefix='.', suffix='.ini.tmp', dir=folder
    )
    try:
        with os.fdopen(handle, 'w', encoding=ENCODING, newline='') as file:
            file.write(text)
        result = None if check is None else check(temp_path)
        os.replace(temp_path, path)
    except BaseException:
        try:
            os.remove(temp_path)
        except OSError:
            pass
        raise
    return result


def _new_parser() -> configparser.ConfigParser:
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str
    return parser


def is_workflow_file(path: str) -> bool:
    """True when ``path`` is a data structure workflow file (its
    ``[workflow]`` type); False for any other or unreadable file (e.g. a
    segmentation workflow file)."""
    parser = _new_parser()
    try:
        with open(path, 'r', encoding=READ_ENCODING, errors='replace') as file:
            parser.read_file(file)
    except (OSError, configparser.Error):
        return False
    return parser.get(WORKFLOW_SECTION, TYPE_OPTION, fallback='').strip() \
        == WORKFLOW_TYPE


def read_workflow_file(path: str) -> tuple[str, list[tuple[str, str]]]:
    """``(command, [(option, raw text), ...])`` of the workflow file
    ``path``, options in file order.

    Raises
    ------
    UsageError
        The file cannot be read or parsed, its ``[workflow]`` type is not
        ``WORKFLOW_TYPE``, or it has not exactly one command section (one
        of ``COMMANDS``) besides ``[workflow]``.
    """
    hint = 'Save the workflow again from the GUI or fix the file.'
    parser = _new_parser()
    try:
        with open(path, 'r', encoding=READ_ENCODING) as file:
            parser.read_file(file)
    except OSError as err:
        raise errors.UsageError(
            f'Cannot read the workflow file {path}: {err}'
        ) from err
    except (configparser.Error, UnicodeDecodeError) as err:
        raise errors.UsageError(
            f'Invalid workflow file {path}: {err}', hint=hint
        ) from err
    workflow_type = parser.get(
        WORKFLOW_SECTION, TYPE_OPTION, fallback=''
    ).strip()
    if workflow_type != WORKFLOW_TYPE:
        raise errors.UsageError(
            f'{path} is not a data structure workflow file: its '
            f'[{WORKFLOW_SECTION}] section must have "{TYPE_OPTION} = '
            f'{WORKFLOW_TYPE}" (found "{workflow_type}").', hint=hint
        )
    sections = [s for s in parser.sections() if s != WORKFLOW_SECTION]
    if len(sections) != 1 or sections[0] not in COMMANDS:
        found = ', '.join(f'[{s}]' for s in sections) or 'none'
        raise errors.UsageError(
            f'The workflow file {path} must have exactly one '
            f'{" or ".join(f"[{c}]" for c in COMMANDS)} section besides '
            f'[{WORKFLOW_SECTION}] (found: {found}).', hint=hint
        )
    command = sections[0]
    return command, [
        (name, value) for name, value in parser.items(command, raw=True)
    ]
