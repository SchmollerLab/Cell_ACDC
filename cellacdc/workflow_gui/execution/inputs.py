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


class InputImageRunner(engine.CardRunner):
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


class InputSegmRunner(engine.CardRunner):
    """Segmentation file (`selected_value`: end name after the basename,
    e.g. 'segm' or 'segm_cp', as `load.get_endnames` lists them, or the
    path of a browsed file)."""
    card_key = 'input_segmentation'

    def run(self, card, inputs, position, context):
        selection = _selection(card)
        if os.path.isabs(selection):
            filepath = selection
        else:
            filepath = next((
                os.path.join(position.images_path, file)
                for file in load.get_segm_files(position.images_path)
                if os.path.splitext(file)[0] == f'{position.basename}{selection}'
            ), None)
            if filepath is None:
                raise WorkflowError(
                    f'The segmentation file "{selection}" of {card.label} is '
                    f'missing in {position.relPath}.'
                )
        posData = position.posData
        segm = execution_data.segm_to_tzyx(
            load.load_image_file(filepath), posData.SizeT, posData.SizeZ,
            name=f'"{os.path.basename(filepath)}"'
        )
        return {0: execution_data.WorkflowData('segm', segm.astype('uint32'))}
