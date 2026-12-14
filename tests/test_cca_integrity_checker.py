"""Cell cycle annotations integrity checker of the main GUI
(`CcaIntegrityCheckerWorker`, gui/workers/annotation_checks.py): every
frame change re-checks only the frames that changed, and a new frame change
aborts the check that is running."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from qtpy.QtCore import QMutex, QWaitCondition

from cellacdc.core import lineage as core_lineage
from cellacdc.gui.workers import annotation_checks

pytestmark = pytest.mark.gui


def _cca_df(rows):
    # rows: {ID: (stage, relationship, relative_ID, generation_num)}
    df = pd.DataFrame(
        [
            {
                'Cell_ID': ID, 'cell_cycle_stage': stage,
                'relationship': relationship, 'relative_ID': relID,
                'generation_num': gen_num, 'is_history_known': True,
            }
            for ID, (stage, relationship, relID, gen_num) in rows.items()
        ]
    )
    return df.set_index('Cell_ID')


def _pos_data(frames):
    return SimpleNamespace(allData_li=[
        {
            'labels': np.zeros((4, 4), dtype=np.uint16),
            'regionprops': SimpleNamespace(IDs=list(cca_df.index)),
            'cca_df_checker': cca_df,
        }
        for cca_df in frames
    ])


G1 = {1: ('G1', 'mother', -1, 1)}
BUDDING = {1: ('S', 'mother', 2, 1), 2: ('S', 'bud', 1, 0)}


@pytest.fixture
def counts(monkeypatch):
    counts = {'frames': [], 'global': 0}

    class CountingChecker(core_lineage.CcaIntegrityChecker):
        def __init__(self, cca_df, lab, lab_IDs):
            super().__init__(cca_df, lab, lab_IDs)
            if lab is not None:
                counts['frames'].append(cca_df)

        def get_IDs_cycles_without_G1(self, global_cca_df):
            counts['global'] += 1
            return super().get_IDs_cycles_without_G1(global_cca_df)

    monkeypatch.setattr(core_lineage, 'CcaIntegrityChecker', CountingChecker)
    return counts


def _worker():
    worker = annotation_checks.CcaIntegrityCheckerWorker(
        QMutex(), QWaitCondition()
    )
    # Skip the 1 s throttle at the end of `check`
    worker.exit = True
    warnings = []
    worker.sigWarning.connect(lambda txt, category: warnings.append(category))
    return worker, warnings


def test_only_changed_frames_are_checked_again(counts):
    worker, warnings = _worker()
    posData = _pos_data([_cca_df(G1), _cca_df(BUDDING), _cca_df(BUDDING)])

    worker.check(posData)
    assert len(counts['frames']) == 3
    assert counts['global'] == 1

    # A frame change stores a new copy of the current frame's table
    allData_li = posData.allData_li
    allData_li[2]['cca_df_checker'] = allData_li[2]['cca_df_checker'].copy()
    worker.check(posData)
    assert len(counts['frames']) == 3
    assert counts['global'] == 1

    # Annotations changed --> that frame and the global checks run again
    changed = _cca_df({**BUDDING, 3: ('G1', 'mother', -1, 2)})
    allData_li[1]['cca_df_checker'] = changed
    allData_li[1]['regionprops'].IDs = [1, 2, 3]
    worker.check(posData)
    assert len(counts['frames']) == 4
    assert counts['frames'][3] is changed
    assert counts['global'] == 2

    # Objects changed with the same annotations --> checked again
    allData_li[0]['regionprops'].IDs = [1, 4]
    worker.check(posData)
    assert counts['frames'][4] is allData_li[0]['cca_df_checker']
    assert len(counts['frames']) == 5
    assert warnings == []


def test_frames_with_issues_warn_on_every_check(counts):
    worker, warnings = _worker()
    wrong_bud = _cca_df({1: ('S', 'mother', 2, 1), 2: ('S', 'bud', 1, 1)})
    posData = _pos_data([_cca_df(G1), wrong_bud])

    worker.check(posData)
    worker.check(posData)

    assert warnings == ['buds whose generation number is not zero'] * 2
    # Frame 0 passed and is not checked again, frame 1 is
    checked = [id(df) for df in counts['frames']]
    first = posData.allData_li[0]['cca_df_checker']
    assert checked == [id(first), id(wrong_bud), id(wrong_bud)]
    assert counts['global'] == 0


def test_enqueue_during_a_check_aborts_it():
    worker, _ = _worker()
    worker.exit = False
    posData = _pos_data([_cca_df(G1)])
    # `check` popped its data: the queue is empty while it runs
    worker.isChecking = True

    worker.enqueue(posData)

    assert worker.abortChecking
    assert list(worker.dataQ) == [posData]
