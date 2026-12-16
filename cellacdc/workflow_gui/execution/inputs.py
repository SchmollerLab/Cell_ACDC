"""Runners of the input cards: a channel image or a segmentation file of the
Position (or a file chosen with Browse..., the same for every Position)."""
import os

from cellacdc import load
from . import data as execution_data
from . import engine

WorkflowError = execution_data.WorkflowError


def _selection(card):
    selection = card.content['selected_value']
    if not selection:
        raise WorkflowError(f'Nothing is selected in {card.label}.')
    return selection


class _InputRunner(engine.CardRunner):
    def preparePosition(self, card, position):
        """Read the Position with the SizeT and SizeZ edited in the card
        (`edited_sizes`: {'SizeT', 'SizeZ'}, None if not edited), which
        must agree with its metadata.csv and with the other input cards."""
        # Missing in the files of older versions
        edited = card.content.get('edited_sizes')
        if edited is None:
            return
        sizes = (int(edited['SizeT']), int(edited['SizeZ']))
        posData = position.posData
        current = (posData.SizeT, posData.SizeZ)
        # A 2D segmentation (SizeZ 1 also for z-stack images) gives only
        # the SizeT of the Position
        is2Dsegm = (
            self.card_key == InputSegmRunner.card_key and sizes[1] == 1
        )
        if is2Dsegm:
            sizes = (sizes[0], current[1])
        if posData.metadataFound:
            if sizes != current:
                raise WorkflowError(
                    f'{card.label} reads the data with SizeT = {sizes[0]} '
                    f'and SizeZ = {sizes[1]}, but the metadata.csv of '
                    f'{position.relPath} has SizeT = {current[0]} and SizeZ '
                    f'= {current[1]}: correct the sizes in the card '
                    '(Metadata...) or in the metadata.csv file.'
                )
            return
        if position.sizesSetBy is not None and sizes != current:
            raise WorkflowError(
                f'{card.label} reads the data of {position.relPath} (no '
                f'metadata.csv) with SizeT = {sizes[0]} and SizeZ = '
                f'{sizes[1]}, but {position.sizesSetBy} with SizeT = '
                f'{current[0]} and SizeZ = {current[1]}: set the same sizes '
                'in both cards (Metadata...).'
            )
        posData.SizeT, posData.SizeZ = sizes
        if not is2Dsegm:
            position.sizesSetBy = card.label


class InputImageRunner(_InputRunner):
    """Channel image (`selected_value`: channel name, as the data structure
    names the files, or the path of a browsed file)."""
    card_key = 'input_image'

    def run(self, card, inputs, position, context):
        selection = _selection(card)
        if os.path.isabs(selection):
            filepath = selection
        else:
            # The file of the channel as every module finds it (aligned
            # data of the data prep first)
            filepath = load.get_filename_from_channel(
                position.images_path, selection, basename=position.basename
            )
            if not filepath:
                raise WorkflowError(
                    f'The channel "{selection}" of {card.label} is missing '
                    f'in {position.relPath}.'
                )
        filename, ext = os.path.splitext(os.path.basename(filepath))
        # Name of the rows of segmInfo.csv, as `load.loadData` names them
        # (symlink.ini files are shared by the channels)
        if ext.startswith('.ini;;'):
            filename = f'{filename};;{selection}'
        posData = position.posData
        img = execution_data.to_tzyx(
            load.load_image_file(filepath), posData.SizeT, posData.SizeZ,
            name=f'"{os.path.basename(filepath)}"'
        )
        return {0: execution_data.WorkflowData('img', img, filename=filename)}


def _existingTable(position, selection):
    """The acdc_output table of the Position's segmentation `selection`
    (e.g. 'segm_cp' -> `<basename>acdc_output_cp.csv`), indexed by
    (frame_i, Cell_ID); None without the file. Read raw (no NaN -> 0 fill)
    with the compatibility fixes of every loader (e.g. the cell cycle
    columns that older versions did not save, which Set measurements
    reads)."""
    # One replacement: the name `loadData.setFilePaths` gives the table
    endname = selection.replace('segm', 'acdc_output', 1)
    csv_path = os.path.join(
        position.images_path, f'{position.basename}{endname}.csv'
    )
    if not os.path.isfile(csv_path):
        return None
    return load._ensure_acdc_df_latest_compatibility(
        load.read_acdc_df_csv(csv_path)
    )


class InputSegmRunner(_InputRunner):
    """Segmentation file (`selected_value`: end name after the basename,
    e.g. 'segm' or 'segm_cp', as `load.get_endnames` lists them, or the
    path of a browsed file), with the existing acdc_output table of a
    segmentation of the Position (annotations, measurements)."""
    card_key = 'input_segmentation'

    def run(self, card, inputs, position, context):
        selection = _selection(card)
        table = None
        if os.path.isabs(selection):
            filepath = selection
        else:
            # The .npz first: an old `_segm.npy` next to it is stale, as
            # `loadData.loadOtherFiles` reads them
            segm_files = sorted(
                load.get_segm_files(position.images_path),
                key=lambda file: not file.endswith('.npz')
            )
            filepath = next((
                os.path.join(position.images_path, file)
                for file in segm_files
                if os.path.splitext(file)[0] == f'{position.basename}{selection}'
            ), None)
            if filepath is None:
                raise WorkflowError(
                    f'The segmentation file "{selection}" of {card.label} is '
                    f'missing in {position.relPath}.'
                )
            table = _existingTable(position, selection)
        posData = position.posData
        segm = execution_data.segm_to_tzyx(
            load.load_image_file(filepath), posData.SizeT, posData.SizeZ,
            name=f'"{os.path.basename(filepath)}"'
        )
        return {0: execution_data.WorkflowData(
            'segm', segm.astype('uint32', copy=False), table=table
        )}
