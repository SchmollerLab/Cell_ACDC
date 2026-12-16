"""Metadata of the Positions of a workflow: what each Position's
metadata.csv and image headers give (`collect`, never the pixels), the
mismatches between the Positions and in their files (`data_mismatches`)
and the problems of a workflow on them (`workflow_issues`); spec: the
`execution` package docstring, "Metadata of the Positions"."""
import dataclasses
import os
import types

import numpy as np

from cellacdc import load
from cellacdc.myutils import filesystem
from . import data as execution_data
from . import engine
from . import inputs as execution_inputs

WorkflowError = execution_data.WorkflowError

SIZE_FIELDS = ('SizeT', 'SizeZ', 'SizeY', 'SizeX')
PHYSICAL_FIELDS = (
    'PhysicalSizeX', 'PhysicalSizeY', 'PhysicalSizeZ', 'TimeIncrement'
)
FIELDS = (*SIZE_FIELDS, *PHYSICAL_FIELDS)

# Where a value comes from (`PositionMetadata.sources`)
METADATA_CSV = 'metadata.csv'
IMAGE = 'image'
GUESSED = 'guessed from the image'
LAST_ENTERED = 'last metadata entered'
DEFAULT = 'default'
SOURCE_TEXTS = {
    METADATA_CSV: 'From metadata.csv',
    IMAGE: 'From the image file',
    GUESSED: 'Guessed from the image (no metadata.csv)',
    LAST_ENTERED: 'Last metadata entered (not in metadata.csv)',
    DEFAULT: 'Default value (not in metadata.csv)',
}

# Columns of the table of the Positions besides `FIELDS`
METADATA_COLUMN = 'metadata.csv'
SHAPE_COLUMN = 'Image shape'
CHANNELS_COLUMN = 'Channels'
SEGMS_COLUMN = 'Segmentations'
DATA_PREP_COLUMN = 'Data prep'
COLUMNS = (
    METADATA_COLUMN, *FIELDS, SHAPE_COLUMN, CHANNELS_COLUMN, SEGMS_COLUMN,
    DATA_PREP_COLUMN,
)

# Positions named in a message (the others are counted)
MAX_NAMES = 10


def position_name(images_path):
    """'<experiment folder>/<Position folder>' of an Images folder."""
    position_path = os.path.dirname(images_path)
    return '/'.join((
        os.path.basename(os.path.dirname(position_path)),
        os.path.basename(position_path),
    ))


def _names(paths):
    names = [position_name(path) for path in paths]
    if len(names) > MAX_NAMES:
        return f'{", ".join(names[:MAX_NAMES])} and {len(names) - MAX_NAMES} more'
    return ', '.join(names)


def _format(value):
    return f'{value:g}' if isinstance(value, float) else str(value)


def _isUsed(record, field):
    """Whether the value of `field` of `record` is known and used:
    PhysicalSizeZ only for z-stacks, TimeIncrement only for time-lapses."""
    if field not in record.values:
        return False
    if field == 'PhysicalSizeZ':
        return record.values['SizeZ'] > 1
    if field == 'TimeIncrement':
        return record.values['SizeT'] > 1
    return True


@dataclasses.dataclass
class PositionMetadata:
    """What the files of a Position tell (`collect`).

    Attributes:
        images_path (str): The Images folder.
        error (str): Why the Position cannot be read (the other attributes
            are then empty), else None.
        basename (str): Basename of its files.
        metadata_csv (str): Path of its metadata.csv, None if missing.
        metadata_rows (dict): {row: value text} of its metadata.csv.
        values (dict): {field of `FIELDS`: value}, as the runs read them
            (`load.loadData`; without SizeY, SizeX when `image_shape` is
            not read).
        sources (dict): {field: where its value comes from}: `METADATA_CSV`,
            `IMAGE` (SizeY, SizeX: the runs read them from the image, also
            when metadata.csv has them), `GUESSED` (SizeT, SizeZ without
            metadata.csv), `LAST_ENTERED` or `DEFAULT`.
        image_file (str): The first channel file
            (`data.first_channel_file`).
        image_shape (tuple): Its shape (squeezed), from the file header;
            None for a raw file linked by symlink.ini of a Position with
            metadata.csv (only its pixels would tell).
        shape_problems (list): Why SizeT, SizeZ (or the SizeY, SizeX of
            metadata.csv) do not fit `image_shape`.
        channels (tuple): The channel names.
        segmentations (dict): {segmentation end name: SizeZ of its file (1:
            2D)}.
        roi_ids (tuple): IDs of the ROIs of the data prep ROI table, None
            without the table.
        free_roi (bool): The data prep has a free-hand ROI.
        segm_info (set): Names of the image files that segmInfo.csv has
            rows of (`inputs.segm_info_name`), None without segmInfo.csv.
        aligned (bool): The data prep aligned the images.
        channel_files (dict): {channel: its file (None if missing)} found
            by the workflow checks (`_zstackIssues`), so that they list the
            folder once per collection (not compared).
    """
    images_path: str
    error: str = None
    basename: str = ''
    metadata_csv: str = None
    metadata_rows: dict = dataclasses.field(default_factory=dict)
    values: dict = dataclasses.field(default_factory=dict)
    sources: dict = dataclasses.field(default_factory=dict)
    image_file: str = None
    image_shape: tuple = None
    shape_problems: list = dataclasses.field(default_factory=list)
    channels: tuple = ()
    segmentations: dict = dataclasses.field(default_factory=dict)
    roi_ids: tuple = None
    free_roi: bool = False
    segm_info: set = None
    aligned: bool = False
    channel_files: dict = dataclasses.field(default_factory=dict, compare=False)

    @property
    def name(self):
        return position_name(self.images_path)


@dataclasses.dataclass(frozen=True)
class Mismatch:
    """A mismatch of the Positions' metadata or a problem of a workflow on
    them.

    Attributes:
        level (str): 'error' (the run would stop), 'warning' or 'info'.
        message (str): What is wrong, naming the Positions.
        positions (tuple): Images folders of the Positions concerned.
        fields (tuple): Columns of `COLUMNS` (or metadata rows) concerned.
        card_id (str): The card concerned (workflow issues), else None.
    """
    level: str
    message: str
    positions: tuple = ()
    fields: tuple = ()
    card_id: str = None


def _rows(metadata_df):
    """{row: value text} of a metadata table (`load.read_metadata_csv`),
    the first of duplicated rows."""
    metadata_df = metadata_df[~metadata_df.index.duplicated()]
    return {
        str(name): str(value) for name, value in metadata_df['values'].items()
    }


def last_entered_metadata():
    """{row: value text} of the metadata last entered by the user (shared by
    all experiments, `loadData.last_md_df`), {} without it."""
    path = load.last_entries_metadata_path
    if not os.path.isfile(path):
        return {}
    return _rows(load.read_metadata_csv(path))


def _setValue(record, field, rows, last_entered):
    """`field` from `rows` (metadata.csv), else the last metadata entered,
    else 1, as `loadData.extractMetadata` reads it."""
    cast = int if field in SIZE_FIELDS else float
    for source, texts in ((METADATA_CSV, rows), (LAST_ENTERED, last_entered)):
        if field in texts:
            record.values[field] = cast(float(texts[field]))
            record.sources[field] = source
            return
    record.values[field], record.sources[field] = cast(1), DEFAULT


def _collectPosition(images_path, last_entered):
    """`PositionMetadata` of a Position (raises on unreadable files)."""
    basename, channels = filesystem.getBasenameAndChNames(images_path)
    files = filesystem.listdir(images_path)
    image_file, channel = execution_data.first_channel_file(
        images_path, basename, channels
    )
    record = PositionMetadata(
        images_path, basename=basename, image_file=image_file,
        channels=tuple(channels),
    )
    # As `loadData.loadOtherFiles` finds it (the last one wins)
    metadata_files = [
        file for file in files
        if file.endswith('metadata.csv') and not file.endswith('segm_metadata.csv')
    ]
    rows = {}
    if metadata_files:
        record.metadata_csv = os.path.join(images_path, metadata_files[-1])
        rows = _rows(load.read_metadata_csv(record.metadata_csv))
        record.metadata_rows = rows
    # shortcut: a raw file linked by symlink.ini has no header that we
    # read, so its shape is read (from the pixels) only to guess the sizes
    # without metadata.csv; read the dims of bioio if its checks are wanted
    if ';;' not in image_file or record.metadata_csv is None:
        record.image_shape = execution_data.file_shape(image_file)
    if record.metadata_csv is not None:
        for field in ('SizeT', 'SizeZ'):
            _setValue(record, field, rows, last_entered)
    else:
        # loadData reads no pixels of .h5 files, so it guesses nothing
        SizeTZ = (
            (1, 1) if image_file.endswith('.h5')
            else load.guess_SizeT_SizeZ(record.image_shape)
        )
        for field, value in zip(('SizeT', 'SizeZ'), SizeTZ):
            record.values[field], record.sources[field] = int(value), GUESSED
    for field in PHYSICAL_FIELDS:
        _setValue(record, field, rows, last_entered)

    SizeT, SizeZ = record.values['SizeT'], record.values['SizeZ']
    if record.image_shape is not None:
        shape = record.image_shape
        # The runs read them from the image: those of metadata.csv may be
        # stale (the crop of the data prep does not update them)
        image_YX = tuple(int(size) for size in shape[-2:])
        for field, value in zip(('SizeY', 'SizeX'), image_YX):
            record.values[field], record.sources[field] = value, IMAGE
        filename = os.path.basename(image_file.split(';;')[0])
        try:
            execution_data.to_tzyx(
                np.broadcast_to(np.uint8(0), shape), SizeT, SizeZ,
                name=f'The image "{filename}"'
            )
        except WorkflowError as err:
            record.shape_problems.append(str(err))
        if 'SizeY' in rows:
            metadata_YX = (int(float(rows['SizeY'])), int(float(rows['SizeX'])))
            if metadata_YX != image_YX:
                record.shape_problems.append(
                    f'Its metadata.csv has SizeY = {metadata_YX[0]} and SizeX '
                    f'= {metadata_YX[1]}, but the image "{filename}" has '
                    f'{image_YX[0]} x {image_YX[1]} pixels.'
                )

    # The .npz first, as the input card reads them
    segm_files = sorted(
        load.get_segm_files(images_path),
        key=lambda file: not file.endswith('.npz')
    )
    for file in segm_files:
        endname = os.path.splitext(file)[0][len(basename):]
        if endname in record.segmentations:
            continue
        ndim = len(execution_data.file_shape(os.path.join(images_path, file)))
        record.segmentations[endname] = execution_data.segm_SizeZ(
            ndim, SizeT, SizeZ
        )

    # As `loadData.loadOtherFiles` finds them (the last one wins)
    roi_files = [file for file in files if file.endswith('dataPrepROIs_coords.csv')]
    if roi_files:
        roi_df = load.read_dataprep_roi_coords_csv(
            os.path.join(images_path, roi_files[-1])
        )
        if roi_df is not None:
            record.roi_ids = tuple(sorted({
                int(roi_id) for roi_id in roi_df.index.get_level_values(0)
            }))
    record.free_roi = f'{basename}dataPrepFreeRoi.npz' in files
    segm_info_files = [file for file in files if file.endswith('segmInfo.csv')]
    if segm_info_files:
        segm_info_df = load.read_segm_info_csv(
            os.path.join(images_path, segm_info_files[-1]),
            # Of old tables without file names, as `loadData` reads them
            execution_inputs.segm_info_name(image_file, channel)
        )
        record.segm_info = set(segm_info_df.index.get_level_values(0))
    record.aligned = any(
        file.endswith(('_aligned.npz', '_aligned.h5', 'align_shift.npy'))
        for file in files
    )
    return record


def collect(images_paths):
    """`PositionMetadata` of the Positions of `images_paths` (Images
    folders), from their metadata.csv and file headers; a Position whose
    files cannot be read gets its `error`."""
    last_entered = last_entered_metadata()
    records = []
    for images_path in images_paths:
        try:
            records.append(_collectPosition(images_path, last_entered))
        except Exception as err:
            # Missing or malformed files: reported by `data_mismatches`
            # (the runs stop there)
            records.append(PositionMetadata(
                images_path, error=f'{type(err).__name__}: {err}'
            ))
    return records


def cell_text(record, column):
    """Text of the cell of `record` in the column `column` of the table of
    the Positions."""
    if record.error is not None:
        return 'cannot be read' if column == METADATA_COLUMN else ''
    if column == METADATA_COLUMN:
        return 'no' if record.metadata_csv is None else 'yes'
    if column in FIELDS:
        return _format(record.values[column]) if column in record.values else ''
    if column == SHAPE_COLUMN:
        if record.image_shape is None:
            return ''
        return ' x '.join(str(size) for size in record.image_shape)
    if column == CHANNELS_COLUMN:
        return ', '.join(record.channels)
    if column == SEGMS_COLUMN:
        return ', '.join(
            f'{name} ({"2D" if SizeZ == 1 else "3D"})'
            for name, SizeZ in record.segmentations.items()
        )
    if column == DATA_PREP_COLUMN:
        parts = []
        if record.roi_ids is not None:
            parts.append(f'ROIs {", ".join(map(str, record.roi_ids))}')
        for has, text in (
                (record.free_roi, 'free-hand ROI'),
                (record.segm_info is not None, 'segmInfo.csv'),
                (record.aligned, 'aligned')):
            if has:
                parts.append(text)
        return ', '.join(parts) or 'none'
    raise KeyError(column)


def cell_source(record, column):
    """Where the cell of `record` in the column `column` comes from (its
    tool tip)."""
    if record.error is not None:
        return f'The Position cannot be read: {record.error}'
    if column == METADATA_COLUMN:
        return record.metadata_csv or 'The Position has no metadata.csv'
    if column in FIELDS and column in record.sources:
        return SOURCE_TEXTS[record.sources[column]]
    if column in (*FIELDS, SHAPE_COLUMN) and record.image_shape is None:
        return 'Not read: the image is a raw file linked by symlink.ini'
    if column == SHAPE_COLUMN:
        return f'From the header of {os.path.basename(record.image_file)}'
    if column == DATA_PREP_COLUMN:
        return 'Files of the data prep module'
    return 'Files of the Images folder'


def unreadable_positions(records):
    """Warnings of the Positions of `records` (`collect`) that cannot be
    read (runs stop there)."""
    return [
        Mismatch(
            'warning', f'{record.name} cannot be read: {record.error}',
            (record.images_path,), (METADATA_COLUMN,)
        )
        for record in records if record.error is not None
    ]


def data_mismatches(records):
    """Mismatches of the metadata of the Positions of `records`
    (`collect`): Positions that cannot be read, without metadata.csv or
    with values from fallbacks (last metadata entered, defaults), sizes
    not fitting the image, values that differ between the Positions
    (SizeT only 'info': video lengths often differ; values from the
    fallbacks are reported as such; compared as shown, `_format`),
    channels and segmentations missing in some Positions or 2D in some and
    3D in others. PhysicalSizeZ counts only for z-stacks and TimeIncrement
    only for time-lapses (`_isUsed`). Levels: 'warning' or 'info'."""
    issues = unreadable_positions(records)
    readable = [record for record in records if record.error is None]

    no_csv = tuple(
        record.images_path for record in readable if record.metadata_csv is None
    )
    if no_csv:
        issues.append(Mismatch(
            'warning',
            f'metadata.csv is missing in {_names(no_csv)}: SizeT and SizeZ '
            'are guessed from the image (a stack of more than 49 images is '
            'a time-lapse, else a z-stack).',
            no_csv, (METADATA_COLUMN, 'SizeT', 'SizeZ')
        ))

    fallbacks = {}
    for record in readable:
        for source in (LAST_ENTERED, DEFAULT):
            items = tuple(
                (field, record.values[field]) for field in FIELDS
                if _isUsed(record, field) and record.sources[field] == source
            )
            if items:
                fallbacks.setdefault((source, items), []).append(
                    record.images_path
                )
    for (source, items), paths in fallbacks.items():
        values = ', '.join(f'{field} = {_format(value)}' for field, value in items)
        verb = 'comes' if len(items) == 1 else 'come'
        what = (
            'the last metadata entered (shared by all experiments)'
            if source == LAST_ENTERED else 'the default values'
        )
        issues.append(Mismatch(
            'warning',
            f'{_names(paths)}: {values} {verb} from {what}, not from '
            'metadata.csv.',
            tuple(paths), tuple(field for field, _ in items)
        ))

    for record in readable:
        for problem in record.shape_problems:
            issues.append(Mismatch(
                'warning', f'{record.name}: {problem}', (record.images_path,),
                (SHAPE_COLUMN, *SIZE_FIELDS)
            ))

    for field in FIELDS:
        # {value as shown: Images folders}
        by_value = {}
        for record in readable:
            # Fallback values: reported above
            if not _isUsed(record, field):
                continue
            if record.sources[field] in (LAST_ENTERED, DEFAULT):
                continue
            by_value.setdefault(_format(record.values[field]), []).append(
                record.images_path
            )
        if len(by_value) < 2:
            continue
        common = max(by_value, key=lambda value: len(by_value[value]))
        groups = '; '.join(
            f'{value} in {_names(paths)}' for value, paths in by_value.items()
        )
        issues.append(Mismatch(
            'info' if field == 'SizeT' else 'warning',
            f'{field} differs between the Positions: {groups}.',
            tuple(
                path for value, paths in by_value.items() if value != common
                for path in paths
            ),
            (field,)
        ))

    for column, attr, what in (
            (CHANNELS_COLUMN, 'channels', 'channel'),
            (SEGMS_COLUMN, 'segmentations', 'segmentation')):
        names = dict.fromkeys(
            name for record in readable for name in getattr(record, attr)
        )
        for name in names:
            missing = tuple(
                record.images_path for record in readable
                if name not in getattr(record, attr)
            )
            if missing:
                issues.append(Mismatch(
                    'warning', f'The {what} "{name}" is missing in '
                    f'{_names(missing)}.', missing, (column,)
                ))
    for name in dict.fromkeys(
            name for record in readable for name in record.segmentations):
        is2D = {
            record.images_path: record.segmentations[name] == 1
            for record in readable if name in record.segmentations
        }
        if len(set(is2D.values())) > 1:
            paths2D = [path for path, flag in is2D.items() if flag]
            paths3D = [path for path, flag in is2D.items() if not flag]
            issues.append(Mismatch(
                'warning', f'The segmentation "{name}" is 2D in '
                f'{_names(paths2D)} and 3D in {_names(paths3D)}.',
                tuple(is2D), (SEGMS_COLUMN,)
            ))
    return issues


# `_MetadataPosition.relPath`: the messages of `preparePosition` name it,
# then the Positions with the same message (`workflow_issues`)
_POSITIONS = '\x00'


class _MetadataPosition:
    """A Position as `CardRunner.preparePosition` and the `output_meta` of
    the cards read it (sizes, paths), from its `PositionMetadata` (no image
    is read)."""
    def __init__(self, record):
        self.images_path = record.images_path
        self.basename = record.basename
        self.relPath = _POSITIONS
        self.sizesSetBy = None
        self.posData = types.SimpleNamespace(
            SizeT=record.values['SizeT'], SizeZ=record.values['SizeZ'],
            metadataFound=record.metadata_csv is not None,
        )


def _inputMeta(execution, card, position):
    """`data.Meta` of input 1 of `card` on `position`, None if not
    connected or for a problem that the runs and the other checks report."""
    if 0 not in card.inputs:
        return None
    source_id, port = card.inputs[0]
    try:
        return execution.outputMetas(position, source_id)[port]
    except WorkflowError:
        return None


def _sameValue(first, second):
    """Whether two texts of values (card parameter, metadata.csv) are the
    same number to the 6 decimals that the dialogs keep (`FloatLineEdit`:
    a pixel size of 0.1083333 becomes 0.108333), or the same text."""
    try:
        return round(float(first), 6) == round(float(second), 6)
    except ValueError:
        return first == second


def _issue(level, card, items, message):
    """[Mismatch] of the Positions of `items` ([(record, ...)]) with the
    message `message(names)`, [] without items."""
    paths = tuple(item[0].images_path for item in items)
    if not paths:
        return []
    return [Mismatch(level, message(_names(paths)), paths, (), card.card_id)]


def _zstackIssues(card, positions, execution):
    """Problems of the z-stack card `card` on `positions` ([(record,
    prepared _MetadataPosition)]) that its `run` refuses: z-slices beyond
    the input's SizeZ, browsed z-slices that are not one per frame,
    segmInfo.csv missing or without the rows of the input channel."""
    content = card.content
    mode = content['collapse_3d_to_2d']
    # Only z-stacks are collapsed: [(record, position, input meta)]
    zstacks = []
    for record, position in positions:
        meta = _inputMeta(execution, card, position)
        if meta is not None and meta.SizeZ is not None and meta.SizeZ > 1:
            zstacks.append((record, position, meta))
    issues = []
    if mode == 'single_plane_data_prep_loaded':
        issues += _issue('error', card, [
            item for item in zstacks if item[0].segm_info is None
        ], lambda names: (
            f'{card.label} uses the z-slices of the data prep, but '
            f'segmInfo.csv is missing in {names}: run the data prep '
            'module there or select another mode.'
        ))
        if not zstacks:
            return issues
        # The rows of the channel file: known only for input cards
        source = execution.workflow.cards[card.inputs[0][0]]
        if source.card_key != 'input_image':
            return issues
        channel = source.content['selected_value']
        if not channel or os.path.isabs(channel):
            return issues
        missing = []
        for record, position, _ in zstacks:
            if channel not in record.channel_files:
                record.channel_files[channel] = load.get_filename_from_channel(
                    position.images_path, channel, basename=position.basename
                )
            filepath = record.channel_files[channel]
            # No file: reported by the input card
            if record.segm_info is None or not filepath:
                continue
            name = execution_inputs.segm_info_name(filepath, channel)
            if name not in record.segm_info:
                missing.append((record,))
        issues += _issue('error', card, missing, lambda names: (
            f'{card.label} uses the z-slices of the data prep, but '
            f'segmInfo.csv has none of the channel "{channel}" in {names}: '
            'run the data prep module on this channel there or select '
            'another mode.'
        ))
        return issues

    if mode == 'single_plane_z_slice':
        # 0-based
        z_slices = [content['single_plane_z_slice'] - 1]
    elif mode == 'single_plane_data_prep_browse':
        z_slices = content['single_plane_browse_values'] or []
        source = content['single_plane_browse_source']
        SizeTs = {meta.SizeT for *_, meta in zstacks} - {len(z_slices), None}
        for SizeT in sorted(SizeTs):
            issues += _issue('error', card, [
                item for item in zstacks if item[2].SizeT == SizeT
            ], lambda names: (
                f'{card.label} has {len(z_slices)} z-slices from "{source}", '
                f'but the input has {SizeT} frames in {names}: browse a table '
                'with one z-slice per frame.'
            ))
    else:
        return []
    for SizeZ in sorted({meta.SizeZ for *_, meta in zstacks}):
        beyond = [z + 1 for z in z_slices if not 0 <= z < SizeZ]
        if not beyond:
            continue
        issues += _issue('error', card, [
            item for item in zstacks if item[2].SizeZ == SizeZ
        ], lambda names: (
            f'{card.label} uses z-slice {beyond[0]}, but the input has '
            f'{SizeZ} z-slices in {names}.'
        ))
    return issues


def _cardIssues(card, positions, execution):
    """Problems of the card `card` of a run on `positions` ([(record,
    prepared _MetadataPosition)])."""
    content = card.content
    issues = []
    if card.card_key in ('input_image', 'input_segmentation'):
        selection = content['selected_value']
        if not selection or os.path.isabs(selection):
            return []
        isImage = card.card_key == 'input_image'
        missing = [
            item for item in positions
            if selection not in (
                item[0].channels if isImage else item[0].segmentations
            )
        ]
        what = 'channel' if isImage else 'segmentation'
        issues += _issue('error', card, missing, lambda names: (
            f'The {what} "{selection}" of {card.label} is missing in {names}.'
        ))
    elif card.card_key == 'zstack_manipulation':
        issues += _zstackIssues(card, positions, execution)
    elif card.card_key == 'crop_images':
        if content['crop_images_mode'] != 'crop_data_prep_loaded':
            return []
        roi_id = content['selected_roi_id']
        issues += _issue('error', card, [
            item for item in positions if item[0].roi_ids is None
        ], lambda names: (
            f'{card.label} crops to the ROI of the data prep, but its ROI '
            f'table is missing in {names}: set a rectangular ROI in the '
            'data prep module or select another crop source.'
        ))
        issues += _issue('error', card, [
            item for item in positions
            if item[0].roi_ids is not None and roi_id not in item[0].roi_ids
        ], lambda names: (
            f'{card.label} crops to ROI {roi_id}, which is missing in the '
            f'data prep ROI table of {names}.'
        ))
    elif card.card_key == 'save_segmentation':
        issues += _issue('error', card, [
            item for item in positions if item[0].metadata_csv is None
        ], lambda names: (
            f'{card.label} cannot save the segmentation where metadata.csv '
            f'is missing (the sizes are guesses): {names}. Load these '
            'Positions once in the segmentation module or in the GUI, which '
            'ask for their metadata.'
        ))
    elif card.card_key in ('segment', 'track'):
        # The model parameters named like a metadata row take its value of
        # the first Position as default (`QDialogModelParams`)
        for section_name, section in content.items():
            if not isinstance(section, dict):
                continue
            if not section_name.endswith(('.init', '.segment')):
                continue
            for name, text in section.items():
                differing = [
                    (record, record.metadata_rows[name])
                    for record, _ in positions
                    if name in record.metadata_rows
                    and not _sameValue(text, record.metadata_rows[name])
                ]
                values = ', '.join(sorted({value for _, value in differing}))
                issues += _issue('warning', card, differing, lambda names: (
                    f'The parameter "{name}" = {text} of {card.label} '
                    f'differs from the metadata.csv of {names} ({values}).'
                ))
    return issues


def workflow_issues(workflow, records):
    """Problems of `workflow` (`engine.Workflow`) on the Positions of
    `records` (`collect`; those that cannot be read are skipped).

    Errors (level 'error', the run would stop there): sizes edited in the
    input cards that disagree with a Position's metadata.csv or with each
    other (`CardRunner.preparePosition` of every card; one error per card
    and message), and for the cards that runs run (`Workflow.runOrder`):
    input channels and segmentations missing in some Positions, the
    z-stack card's problems (`_zstackIssues`), the ROI table of the data
    prep missing where the crop mode reads it, and Save segmentation in
    Positions without metadata.csv. Warnings: parameters of the Segment
    and Track cards named like a metadata.csv row whose value differs from
    a Position's (their default is the first Position's value).

    Returns:
        list: [Mismatch] with the card IDs.
    """
    issues = []
    execution = engine.WorkflowExecution(workflow)
    positions = []
    # {(card ID, message): [(record,)]} of the Positions that cannot be
    # prepared (as `WorkflowExecution.preparePosition`)
    unprepared = {}
    for record in records:
        if record.error is not None:
            continue
        position = _MetadataPosition(record)
        try:
            for card_id in workflow.order:
                card = workflow.cards[card_id]
                workflow.runners[card.card_key].preparePosition(card, position)
        except WorkflowError as err:
            unprepared.setdefault((card_id, str(err)), []).append((record,))
            continue
        positions.append((record, position))
    for (card_id, message), items in unprepared.items():
        issues += _issue('error', workflow.cards[card_id], items, lambda names: (
            message.replace(_POSITIONS, names)
        ))
    for card_id in workflow.runOrder:
        issues += _cardIssues(workflow.cards[card_id], positions, execution)
    return issues


def report_lines(workflow):
    """Log lines of `data_mismatches` and `workflow_issues` of `workflow`
    on its Positions (`acdc -p` logs them before running)."""
    records = collect(workflow.imagesPaths())
    issues = data_mismatches(records) + workflow_issues(workflow, records)
    return [f'[{issue.level.upper()}]: {issue.message}' for issue in issues]
