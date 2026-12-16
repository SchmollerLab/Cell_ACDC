"""Regions, result cache, signatures and the evaluator of the workflow
execution (`cellacdc.workflow_gui.execution`, spec: package docstring):
`data.Region`, `WorkflowData.subset`, `cache.ResultCache` (also what it
holds: `regions`), `engine.Workflow.signatures`,
`WorkflowExecution.plan/evaluate`, `NodeInfo`, `PreviewSession` and runs
skipping the Preview cards, mostly with instrumented fake runners."""
import dataclasses
import os
import types

import numpy as np
import pandas as pd
import pytest

from cellacdc.workflow_gui.execution import cache as execution_cache
from cellacdc.workflow_gui.execution import data as execution_data
from cellacdc.workflow_gui.execution import engine as execution_engine
from cellacdc.workflow_gui.execution import inputs as input_runners
from cellacdc.workflow_gui.execution import preview as preview_runners
from tests.test_workflow_execution import (
    write_position, write_workflow, zstack_content
)

pytestmark = pytest.mark.core

Region = execution_data.Region
WorkflowData = execution_data.WorkflowData
SizeT, SizeZ = 4, 3


def test_region_algebra():
    region = Region(frames=[2, 0, 2], z_slices=range(2))
    assert region == Region(frames=(0, 2), z_slices=(0, 1))
    assert Region.ALL == Region() and Region.ALL.covers(region)
    assert not region.covers(Region.ALL)
    assert region.covers(Region(frames=(2,), z_slices=(1,)))
    assert not region.covers(Region(frames=(1,), z_slices=(1,)))
    assert not region.covers(Region(frames=(0,)))
    assert region.union(Region(frames=(1,), z_slices=(0,))) == Region(
        frames=(0, 1, 2), z_slices=(0, 1)
    )
    assert region.union(Region(z_slices=(0,))) == Region(z_slices=(0, 1))
    assert region.frame_indices(5) == (0, 2)
    assert Region.ALL.frame_indices(3) == (0, 1, 2)
    assert Region.ALL.z_indices(1) == (0,)


def _tzyx(T=SizeT, Z=SizeZ):
    """(T, Z, 2, 2) array whose values are 10 * frame + z."""
    values = 10 * np.arange(T)[:, None] + np.arange(Z)[None, :]
    return np.broadcast_to(values[:, :, None, None], (T, Z, 2, 2)).copy()


def test_subset_of_images_and_segmentations():
    image = WorkflowData('img', _tzyx(), filename='x')
    assert not image.is_partial and image.subset(Region.ALL) is image
    part = image.subset(Region(frames=(1, 2), z_slices=(2,)))
    assert np.shares_memory(part.data, image.data)
    assert part.data[:, :, 0, 0].tolist() == [[12], [22]]
    assert (part.SizeT, part.SizeZ) == (SizeT, SizeZ) and part.is_partial
    assert part.region == Region(frames=(1, 2), z_slices=(2,))
    assert part.frame_indices == (1, 2) and part.filename == 'x'
    smaller = part.subset(Region(frames=(2,), z_slices=(2,)))
    assert smaller.data[:, :, 0, 0].tolist() == [[22]]
    assert part.subset(part.region) is part
    with pytest.raises(ValueError):
        part.subset(Region(frames=(0,)))
    # Not contiguous: a copy, right values
    assert image.subset(Region(frames=(0, 3))).data[:, 1, 0, 0].tolist() == [1, 31]
    # Every frame and z-slice: the whole data
    assert image.subset(Region(frames=range(SizeT))).region == Region.ALL

    table = pd.DataFrame(
        {'generation_num_tree': [1, 2, 1]},
        index=pd.MultiIndex.from_tuples(
            [(0, 1), (1, 1), (2, 1)], names=['frame_i', 'Cell_ID']
        ),
    )
    segm = WorkflowData(
        'segm', _tzyx(Z=1), table=table,
        tracked_lost_centroids={1: [[3, 4]], 2: [[5, 6]]},
    )
    part = segm.subset(Region(frames=(1,), z_slices=(0,)))
    assert part.region == Region(frames=(1,))
    assert part.table.index.tolist() == [(1, 1)]
    assert part.tracked_lost_centroids == {1: [[3, 4]]}


def test_subset_of_measurements():
    table = pd.DataFrame(
        {'cell_area_pxl': [1, 2, 3]},
        index=pd.MultiIndex.from_tuples(
            [(0, 1), (1, 1), (3, 2)], names=['frame_i', 'Cell_ID']
        ),
    )
    metrics = WorkflowData('metrics', table, full_tz=(SizeT, 1))
    # z is ignored
    part = metrics.subset(Region(frames=(1, 3), z_slices=(2,)))
    assert part.data['cell_area_pxl'].tolist() == [2, 3]
    assert part.region == Region(frames=(1, 3)) and part.SizeT == SizeT
    assert part.subset(Region(frames=(3,))).data.index.tolist() == [(3, 2)]


def test_cache_coverage_lru_and_read_only_arrays():
    image = WorkflowData('img', _tzyx())
    nbytes = image.data.nbytes
    cache = execution_cache.ResultCache(max_bytes=int(2.5 * nbytes))
    frame1 = image.subset(Region(frames=(1,)))
    cache.put('a', 0, frame1)
    assert cache.regions('a') == {0: [Region(frames=(1,))]}
    assert cache.regions('b') == {}
    assert cache.get('a', 0, Region(frames=(1,), z_slices=(2,))).data[0, 0, 0, 0] == 12
    assert cache.get('a', 0, Region(frames=(0,))) is None
    assert cache.get('a', 1, Region(frames=(1,))) is None
    assert cache.get('b', 0, Region(frames=(1,))) is None
    # Covered entries of the same output are dropped
    cache.put('a', 0, image)
    assert cache.regions('a') == {0: [Region.ALL]}
    assert cache.nbytes == nbytes
    assert cache.get('a', 0, Region.ALL) is image

    # The arrays stored are read-only: writing into a cached input fails
    with pytest.raises(ValueError, match='read-only'):
        image.data[0] = 0

    other = WorkflowData('img', _tzyx())
    cache.put('b', 0, other)
    cache.get('a', 0, Region.ALL)  # 'a' used last: 'b' is evicted first
    cache.put('c', 0, WorkflowData('img', _tzyx()))
    assert cache.get('b', 0, Region.ALL) is None
    assert cache.get('a', 0, Region.ALL) is image
    assert cache.nbytes == 2 * nbytes

    # Too large: not stored (and not made read-only)
    large = WorkflowData('img', _tzyx(T=3 * SizeT))
    cache.put('d', 0, large)
    assert cache.get('d', 0, Region.ALL) is None and large.data.flags.writeable

    cache.retain({'a'})
    assert cache.get('c', 0, Region.ALL) is None
    assert cache.get('a', 0, Region.ALL) is image and cache.nbytes == nbytes
    cache.clear()
    assert cache.nbytes == 0 and cache.get('a', 0, Region.ALL) is None


def test_cache_counts_an_array_passed_on_unchanged_once():
    image = WorkflowData('img', _tzyx())
    cache = execution_cache.ResultCache()
    cache.put('input', 0, image)
    # A card that passes its input on (e.g. z-stack manipulation "none")
    cache.put('pass', 0, image)
    assert cache.nbytes == image.data.nbytes
    cache.put('other', 0, WorkflowData('img', _tzyx()))
    assert cache.nbytes == 2 * image.data.nbytes


class _FakeRunner(execution_engine.CardRunner):
    """Test-only cards that record what they compute in `calls`:
    'src' (no input, `_tzyx` values + `content['add']`, file dependency
    `content['file']`), 'same' (input + `content['add']`, pixel-wise: the
    same region of its input), 'add' (sum of its two inputs, pixel-wise)
    and 'proj' (max z-projection: every z of the frames asked)."""
    calls = []

    def __init__(self, card_key):
        self.card_key = card_key

    def output_meta(self, card, input_metas, position):
        if self.card_key == 'src':
            return {0: execution_data.Meta('img', SizeT, SizeZ)}
        meta = input_metas[0]
        if self.card_key == 'proj':
            meta = dataclasses.replace(meta, SizeZ=1)
        return {0: meta}

    def input_regions(self, card, region, input_metas, position):
        if self.card_key == 'proj':
            region = Region(frames=region.frames)
        return dict.fromkeys(card.inputs, region)

    def file_dependencies(self, card, position):
        return [card.content['file']] if 'file' in card.content else []

    def run(self, card, inputs, position, context, region=Region.ALL):
        self.calls.append((
            card.card_id, region,
            {port: data.region for port, data in inputs.items()},
        ))
        if self.card_key == 'src':
            full = WorkflowData('img', _tzyx() + card.content.get('add', 0))
            return {0: full.subset(region)}
        if self.card_key == 'proj':
            source = inputs[0]
            return {0: dataclasses.replace(
                source, data=source.data.max(axis=1, keepdims=True),
                z_slices=None, full_tz=(source.SizeT, 1)
            )}
        data = inputs[0].data + card.content.get('add', 0)
        if self.card_key == 'add':
            data = data + inputs[1].data
        return {0: dataclasses.replace(inputs[0], data=data)}


def _runners():
    return {key: _FakeRunner(key) for key in ('src', 'same', 'add', 'proj')}


# 0 src -> 1 same, 2 same -> 3 add (1, 2); 0 -> 4 proj
LINES = [((0, 0), (1, 0)), ((0, 0), (2, 0)), ((1, 0), (3, 0)),
         ((2, 0), (3, 1)), ((0, 0), (4, 0))]


def _workflow(tmp_path, add2=0, file=None):
    src = {} if file is None else {'file': file}
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {0: ('src', src), 1: ('same', {}), 2: ('same', {'add': add2}),
         3: ('add', {}), 4: ('proj', {})},
        LINES, {},
    )
    return execution_engine.Workflow(save_dir, runners=_runners())


def _position(tmp_path):
    return types.SimpleNamespace(
        images_path=str(tmp_path / 'Images'), relPath='Position_1',
        posData=types.SimpleNamespace(
            basename='pos_', SizeT=SizeT, SizeZ=SizeZ, PhysicalSizeX=1.0,
            PhysicalSizeY=1.0, PhysicalSizeZ=1.0, TimeIncrement=1.0,
        ),
        loadedFileStats={},
    )


@pytest.fixture
def calls():
    _FakeRunner.calls = []
    return _FakeRunner.calls


def _computed(calls):
    return {card_id: region for card_id, region, _ in calls}


def test_signatures_propagate_changes_downstream(tmp_path, monkeypatch):
    file = tmp_path / 'dependency.csv'
    file.write_text('a')
    position = _position(tmp_path)
    signatures = _workflow(tmp_path, file=str(file)).signatures(position)
    changed = _workflow(tmp_path, add2=1, file=str(file)).signatures(position)
    assert {
        card_id for card_id in signatures
        if signatures[card_id] != changed[card_id]
    } == {'2', '3'}
    workflow = _workflow(tmp_path, file=str(file))
    assert workflow.signatures(position) == signatures
    # Small files by content (loaders rewrite some with the same content),
    # large files by modification time and size
    stat = os.stat(file)
    os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    assert workflow.signatures(position) == signatures
    file.write_text('b')
    assert all(
        new != signatures[card_id]
        for card_id, new in workflow.signatures(position).items()
    )
    monkeypatch.setattr(execution_data, 'SMALL_FILE_BYTES', 0)
    large = workflow.signatures(position)
    os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2 * 10**9))
    assert all(
        new != large[card_id]
        for card_id, new in workflow.signatures(position).items()
    )


def test_evaluator_computes_shared_upstream_once_for_the_union(tmp_path, calls):
    workflow = _workflow(tmp_path)
    execution = execution_engine.WorkflowExecution(workflow)
    requests = {
        ('3', 0): Region(frames=(1,), z_slices=(2,)),
        ('4', 0): Region(frames=(2,), z_slices=(0,)),
    }
    outputs, infos = execution.evaluate(_position(tmp_path), requests)
    # Upstream first, each card once
    assert [card_id for card_id, _, _ in calls] == ['0', '1', '2', '4', '3']
    # z: all for card 4, any z for card 3
    assert _computed(calls)['0'] == Region(frames=(1, 2))
    # Each input gets only what the card asked of it
    inputs = {card_id: regions for card_id, _, regions in calls}
    assert inputs['1'] == {0: Region(frames=(1,), z_slices=(2,))}
    assert inputs['4'] == {0: Region(frames=(2,))}
    assert outputs[('3', 0)].data[:, :, 0, 0].tolist() == [[24]]
    assert outputs[('4', 0)].data[:, :, 0, 0].tolist() == [[22]]
    assert outputs[('4', 0)].region == Region(frames=(2,))
    infos = {info.card_id: info for info in infos}
    assert {info.status for info in infos.values()} == {'computed'}
    assert infos['0'].region == Region(frames=(1, 2))
    assert infos['3'].outputs == {
        0: ('img', (1, 1, 2, 2), 'int64', Region(frames=(1,), z_slices=(2,)))
    }
    assert execution.nodeInfo[(str(tmp_path / 'Images'), '3')] is infos['3']


def test_cached_results_are_not_computed_again(tmp_path, calls):
    position = _position(tmp_path)
    cache = execution_cache.ResultCache()
    execution = execution_engine.WorkflowExecution(_workflow(tmp_path))
    region = Region(frames=(1,), z_slices=(2,))
    execution.evaluate(position, {('3', 0): region}, cache)
    assert len(calls) == 4

    # The same preview again, and parts of what was computed: nothing runs,
    # the cards upstream are not even asked
    calls.clear()
    outputs, infos = execution.evaluate(position, {('3', 0): region}, cache)
    assert calls == [] and outputs[('3', 0)].data[0, 0, 0, 0] == 24
    assert [(info.card_id, info.status) for info in infos] == [('3', 'cached')]
    _, infos = execution.evaluate(position, {('2', 0): region}, cache)
    assert calls == [] and [info.status for info in infos] == ['cached']

    # Another frame: only the cards on its path run, for that frame
    execution.evaluate(position, {('1', 0): Region(frames=(3,))}, cache)
    assert _computed(calls) == {'0': Region(frames=(3,)), '1': Region(frames=(3,))}

    # A changed card runs again with what is downstream of it, the others
    # come from the cache
    calls.clear()
    changed = execution_engine.WorkflowExecution(_workflow(tmp_path, add2=100))
    outputs, infos = changed.evaluate(position, {('3', 0): region}, cache)
    assert list(_computed(calls)) == ['2', '3']
    assert {info.card_id: info.status for info in infos} == {
        '0': 'cached', '1': 'cached', '2': 'computed', '3': 'computed'
    }
    assert outputs[('3', 0)].data[0, 0, 0, 0] == 124


def test_full_run_fills_the_cache(tmp_path, calls):
    position = _position(tmp_path)
    cache = execution_cache.ResultCache()
    execution = execution_engine.WorkflowExecution(_workflow(tmp_path))
    done = []
    infos = execution.runPosition(position, cache=cache, on_card=done.append)
    assert [card.card_id for card in done] == ['0', '1', '2', '4', '3']
    assert {region for _, region, _ in calls} == {Region.ALL}
    assert [info.status for info in infos] == ['computed'] * 5

    calls.clear()
    outputs, _ = execution.evaluate(
        position, {('4', 0): Region(frames=(0,)), ('3', 0): Region(frames=(2,))},
        cache
    )
    assert calls == []
    assert outputs[('4', 0)].data[0, 0, 0, 0] == 2
    # A second run takes the cards with readers from the cache
    infos = execution.runPosition(position, cache=cache)
    assert {info.card_id: info.status for info in infos} == {
        '0': 'cached', '1': 'cached', '2': 'cached', '3': 'computed',
        '4': 'computed',
    }


def test_second_run_of_a_chain_computes_only_the_cards_without_readers(
        tmp_path, calls
    ):
    """A card whose only reader comes from the cache is not computed again
    (its output is taken from the cache too)."""
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {0: ('src', {}), 1: ('same', {}), 2: ('same', {}), 3: ('same', {})},
        [((0, 0), (1, 0)), ((1, 0), (2, 0)), ((2, 0), (3, 0))], {},
    )
    execution = execution_engine.WorkflowExecution(
        execution_engine.Workflow(save_dir, runners=_runners())
    )
    position = _position(tmp_path)
    cache = execution_cache.ResultCache()
    execution.runPosition(position, cache=cache)
    calls.clear()
    infos = execution.runPosition(position, cache=cache)
    assert [card_id for card_id, _, _ in calls] == ['3']
    assert {info.card_id: info.status for info in infos} == {
        '0': 'cached', '1': 'cached', '2': 'cached', '3': 'computed',
    }


def test_runner_errors_are_recorded(tmp_path, calls, monkeypatch):
    execution = execution_engine.WorkflowExecution(_workflow(tmp_path))

    def fail(*args, **kwargs):
        raise execution_data.WorkflowError('bad data')

    monkeypatch.setattr(execution.workflow.runners['proj'], 'run', fail)
    with pytest.raises(execution_data.WorkflowError, match='bad data'):
        execution.evaluate(_position(tmp_path), {('4', 0): Region(frames=(0,))})
    info = execution.nodeInfo[(str(tmp_path / 'Images'), '4')]
    assert (info.status, info.error) == ('error', 'bad data')


class _PreparedRunner(_FakeRunner):
    prepared = []

    def prepare(self, card, context):
        self.prepared.append(card.card_id)
        return True

    def release(self, card, context):
        self.prepared.remove(card.card_id)


def test_preview_session_prepares_only_the_cards_it_computes(tmp_path, calls):
    _PreparedRunner.prepared = []
    runners = {key: _PreparedRunner(key) for key in ('src', 'same', 'add', 'proj')}

    def workflow(add2=0):
        return execution_engine.Workflow(
            _workflow(tmp_path, add2=add2).save_dir, runners=runners
        )

    position = _position(tmp_path)
    cache = execution_cache.ResultCache()
    session = execution_engine.PreviewSession(workflow(), cache)
    region = Region(frames=(0,), z_slices=(1,))

    def toPrepare(card_id):
        return session.cardsToPrepare(session.plan(position, card_id, 0, region))

    plan = session.plan(position, '1', 0, region)
    assert session.cardsToPrepare(plan) == ['0', '1']
    assert session.prepare(['0', '1'])
    data, infos = session.evaluate(position, plan)
    assert data.data[0, 0, 0, 0] == 1 and len(infos) == 2
    assert toPrepare('1') == []
    assert toPrepare('3') == ['2', '3']

    # Card 2 changed: only it is released; card 1's results stay cached
    session.update(workflow(add2=1), positions=[position])
    assert sorted(_PreparedRunner.prepared) == ['0', '1']
    assert toPrepare('1') == []
    session.release()
    assert _PreparedRunner.prepared == []


@pytest.mark.parametrize('failure', ['cancel', 'error'])
def test_preview_session_prepares_again_cards_whose_preparation_failed(
        tmp_path, calls, failure
    ):
    """A card whose `prepare` was cancelled or raised is released (its
    half-made resource freed) and prepared again at the next preview."""
    _PreparedRunner.prepared = []
    failing = {'1'}

    class Runner(_PreparedRunner):
        def prepare(self, card, context):
            super().prepare(card, context)
            if card.card_id not in failing:
                return True
            if failure == 'error':
                raise RuntimeError('no model')
            return False

    runners = {key: Runner(key) for key in ('src', 'same', 'add', 'proj')}
    workflow = execution_engine.Workflow(
        _workflow(tmp_path).save_dir, runners=runners
    )
    position = _position(tmp_path)
    session = execution_engine.PreviewSession(
        workflow, execution_cache.ResultCache()
    )
    region = Region(frames=(0,), z_slices=(1,))
    plan = session.plan(position, '1', 0, region)
    if failure == 'error':
        with pytest.raises(RuntimeError, match='no model'):
            session.prepare(session.cardsToPrepare(plan))
    else:
        assert not session.prepare(session.cardsToPrepare(plan))
    assert _PreparedRunner.prepared == ['0']
    assert session.cardsToPrepare(plan) == ['1']

    failing.clear()
    assert session.prepare(session.cardsToPrepare(plan))
    data, _ = session.evaluate(position, plan)
    assert data.data[0, 0, 0, 0] == 1
    session.release()
    assert _PreparedRunner.prepared == []


def test_runs_skip_the_preview_cards_and_the_cards_only_they_read(
        tmp_path, calls
    ):
    """0 src -> 1 same -> 2 preview, 0 -> 3 same, 0 -> 4 preview: runs
    prepare and compute only cards 0 and 3; previews of card 1 work as
    without the Preview cards."""
    _PreparedRunner.prepared = []
    runners = {key: _PreparedRunner(key) for key in ('src', 'same')}
    runners['preview'] = preview_runners.PreviewRunner()
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {0: ('src', {}), 1: ('same', {}), 2: ('preview', {}),
         3: ('same', {}), 4: ('preview', {})},
        [((0, 0), (1, 0)), ((1, 0), (2, 0)), ((0, 0), (3, 0)),
         ((0, 0), (4, 0))],
        {},
    )
    workflow = execution_engine.Workflow(save_dir, runners=runners)
    assert workflow.runOrder == ['0', '3']
    execution = execution_engine.WorkflowExecution(workflow)
    assert execution.prepare()
    assert _PreparedRunner.prepared == ['0', '3']
    position = _position(tmp_path)
    done = []
    infos = execution.runPosition(position, on_card=done.append)
    assert [card.card_id for card in done] == ['0', '3']
    assert [card_id for card_id, _, _ in calls] == ['0', '3']
    assert [info.card_id for info in infos] == ['0', '3']
    execution.release()

    calls.clear()
    session = execution_engine.PreviewSession(
        workflow, execution_cache.ResultCache()
    )
    plan = session.plan(position, '1', 0, Region(frames=(2,), z_slices=(1,)))
    assert session.cardsToPrepare(plan) == ['0', '1']
    assert session.prepare(['0', '1'])
    data, _ = session.evaluate(position, plan)
    assert data.data[0, 0, 0, 0] == 21
    session.release()


def test_full_run_of_real_cards_with_a_cache_then_previews(tmp_path):
    """Real runners work on the read-only arrays of the cache, a full run
    caches every output and previews of it compute nothing."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path, SizeT=2, SizeZ=3)
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: ('input_image', {'selected_value': 'phase', 'metadata_state': {}}),
            1: ('zstack_manipulation', zstack_content(collapse_3d_to_2d='max')),
            2: ('segment', '[thresholding.segment]\ngauss_sigma = 1.0\n'
                'threshold_method = threshold_otsu\n', 'Automatic thresholding'),
            3: ('postprocess_segmentation', {
                'kwargs': {'min_solidity': None, 'min_area': None,
                           'max_elongation': None, 'min_obj_no_zslices': None},
                'selected_features_range': {}, 'selected_features_group': {},
            }),
        },
        [((0, 0), (1, 0)), ((1, 0), (2, 0)), ((2, 0), (3, 0))],
        {exp_path: ['Position_1']},
    )
    cache = execution_cache.ResultCache()
    workflow = execution_engine.Workflow(save_dir)
    execution = execution_engine.WorkflowExecution(
        workflow, execution_engine.RunContext(logger_func=lambda line: None)
    )
    assert execution.prepare()
    try:
        execution.run(caches={images_path: cache})
    finally:
        execution.release()
    position = execution_data.Position(images_path)
    assert execution.outputMetas(position, '1') == {
        0: execution_data.Meta('img', 2, 1)
    }
    assert execution.outputMetas(position, '2') == {
        0: execution_data.Meta('segm', 2, 1)
    }
    session = execution_engine.PreviewSession(workflow, cache)
    plan = session.plan(position, '3', 0, Region(frames=(1,), z_slices=(0,)))
    assert session.cardsToPrepare(plan) == []
    data, infos = session.evaluate(position, plan)
    assert data.data.shape == (1, 1, 12, 14) and data.data.any()
    assert [(info.card_id, info.status) for info in infos] == [('3', 'cached')]


def test_input_segmentation_meta_reads_the_header(tmp_path, monkeypatch):
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path, SizeT=2, SizeZ=3)
    position = execution_data.Position(images_path)
    runner = execution_engine.card_runners()['input_segmentation']
    card = execution_engine.CardSpec(
        '0', 'input_segmentation', 'Input', {'selected_value': 'segm'}, None, {}
    )
    # Header only: the loader is never called
    monkeypatch.setattr(input_runners.load, 'load_image_file', None)
    assert runner.output_meta(card, {}, position) == {
        0: execution_data.Meta('segm', 2, 1)
    }
    assert runner.file_dependencies(card, position) == [
        os.path.join(images_path, 'exp_s01_segm.npz'),
        os.path.join(images_path, 'exp_s01_acdc_output.csv'),
    ]
