import logging

import pytest

from cellacdc.service import worker


@pytest.fixture
def cellpose_logger():
    logger = logging.getLogger('cellpose')
    level = logger.level
    handlers = logger.handlers[:]
    yield logger
    for handler in logger.handlers[:]:
        if handler not in handlers:
            logger.removeHandler(handler)
    logger.setLevel(level)


def _worker_handlers(logger):
    return [
        h for h in logger.handlers
        if h.get_name() == worker._CELLPOSE_HANDLER_NAME
    ]


def test_cellpose_logger_gets_one_handler_at_info(cellpose_logger):
    worker._show_cellpose_progress()
    worker._show_cellpose_progress()

    assert cellpose_logger.level == logging.INFO
    assert len(_worker_handlers(cellpose_logger)) == 1


def test_cellpose_progress_is_printed_to_stdout(cellpose_logger, capsys):
    worker._show_cellpose_progress()

    logging.getLogger('cellpose.models').info('3/6 [00:30<00:30, 10.0s/it]')

    out = capsys.readouterr().out
    assert out == 'cellpose.models: 3/6 [00:30<00:30, 10.0s/it]\n'
