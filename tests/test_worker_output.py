"""Signals given to a worker model's `segment3DT` come back on the worker's
stdout (`cellacdc/service/worker_output.py`)."""

import asyncio
import collections
import io
import threading
import time
import types

import numpy as np
import pytest
import requests

from cellacdc.service import payload, worker_output
from cellacdc.service.client import LocalBackend, ModelClient
from cellacdc.service.schema import Capabilities, InfoResponse

pytestmark = pytest.mark.models


class _Signal:
    def __init__(self, name, calls):
        self.name = name
        self.calls = calls

    def emit(self, *args):
        self.calls.append((self.name, args))


class _FakeSignals:
    """Records emits like `cli.KernelCliSignals` would receive them."""

    def __init__(self):
        self.calls = []
        for name in ('create_tqdm', 'progress_tqdm', 'signal_close_tqdm',
                     'progressBar', 'innerProgressBar'):
            setattr(self, name, _Signal(name, self.calls))


def _stdout_lines(capsys):
    return capsys.readouterr().out.splitlines()


def test_worker_signals_print_markers_the_relay_emits_again(capsys):
    signals = worker_output.WorkerSignals()
    signals.create_tqdm.emit(np.int64(3))
    signals.progress_tqdm.emit(1)
    signals.signal_close_tqdm.emit()
    worker_output.print_end_marker()
    lines = _stdout_lines(capsys)
    assert all(line.startswith('@@acdc-signal') for line in lines)
    assert lines[-1] == worker_output.END_MARKER

    fake = _FakeSignals()
    relay = worker_output.SignalRelay()
    with relay.relaying(fake):
        assert all(relay.handle(line) is None for line in lines)

    assert fake.calls == [
        ('create_tqdm', (3,)), ('progress_tqdm', (1,)),
        ('signal_close_tqdm', ()),
    ]


def test_relay_leaves_other_lines_to_the_caller():
    marker = worker_output.SIGNAL_MARKER
    relay = worker_output.SignalRelay()
    # No call running: a marker is not relayed
    line = f'{marker}["progress_tqdm", [1]]'
    assert relay.handle(line) == line

    fake = _FakeSignals()
    relay._signals = fake
    for line in (
            'cellpose.core: >>>> using GPU (CUDA)',
            f'{marker}["no_such_signal", [1]]',
            f'{marker}not json',
            f'{marker}["progress_tqdm"]',
        ):
        assert relay.handle(line) == line
    assert fake.calls == []


def test_relay_finds_a_marker_after_output_without_a_newline():
    """A progress bar that ends without a newline puts the next marker on
    its line."""
    marker = worker_output.SIGNAL_MARKER
    bar = '1/3 ━━━━━━━ 2s 300ms/step'
    fake = _FakeSignals()
    relay = worker_output.SignalRelay()
    with relay.relaying(fake):
        assert relay.handle(f'{bar}{marker}["innerProgressBar", [1]]') == bar
        assert relay.handle(f'{bar}{worker_output.END_MARKER}') == bar
    assert fake.calls == [('innerProgressBar', (1,))]


def _backend_reading(lines, output_func):
    backend = LocalBackend.__new__(LocalBackend)
    backend.model_name = 'cellpose_v4'
    backend.proc = types.SimpleNamespace(stdout=io.BytesIO(
        ''.join(f'{line}\n' for line in lines).encode()
    ))
    backend._output = collections.deque(maxlen=200)
    backend.signal_relay = worker_output.SignalRelay()
    backend.output_func = output_func
    return backend


def test_read_output_emits_markers_and_passes_lines_on(capsys):
    marker = worker_output.SIGNAL_MARKER
    access = 'INFO:     127.0.0.1:42796 - "POST /segment3DT HTTP/1.1" 200 OK'
    unknown = f'{marker}["no_such_signal", []]'
    passed_on = []
    backend = _backend_reading([
        'cellpose.core: >>>> using GPU (CUDA)',
        f'{marker}["progress_tqdm", [1]]',
        access,
        unknown,
        worker_output.END_MARKER,
    ], passed_on.append)
    fake = _FakeSignals()

    with backend.signal_relay.relaying(fake):
        backend._read_output()

    assert fake.calls == [('progress_tqdm', (1,))]
    assert _stdout_lines(capsys) == [
        '[cellpose_v4 worker] cellpose.core: >>>> using GPU (CUDA)',
        f'[cellpose_v4 worker] {access}',
        f'[cellpose_v4 worker] {unknown}',
    ]
    assert passed_on == ['cellpose.core: >>>> using GPU (CUDA)', unknown]


def _client(post):
    client = ModelClient.__new__(ModelClient)
    client.base_url = 'http://testserver'
    client.timeout = None
    client.info = InfoResponse(
        name='fake', capabilities=Capabilities(segment3DT=True)
    )
    client.is_segment3DT_available = True
    client.model_name = 'fake'
    client.session = types.SimpleNamespace(post=post)
    return client


def _labels_response(url, labels):
    buf = io.BytesIO()
    np.save(buf, labels)
    res = requests.Response()
    res.status_code = 200
    res.url = url
    res._content = buf.getvalue()
    return res


def test_segment3DT_returns_after_the_last_relayed_signal():
    labels = np.ones((2, 4, 4), dtype=np.uint32)
    relay = worker_output.SignalRelay()
    sent = []

    def post(url, files, timeout):
        sent.append(payload.decode(files['params'][1]))

        def worker_output_arrives_late():
            time.sleep(0.2)
            relay.handle(f'{worker_output.SIGNAL_MARKER}["progressBar", [1]]')
            relay.handle(worker_output.END_MARKER)

        threading.Thread(target=worker_output_arrives_late).start()
        return _labels_response(url, labels)

    client = _client(post)
    client.signal_relay = relay
    fake = _FakeSignals()

    result = client.segment3DT(np.zeros((2, 4, 4)), signals=(fake, False))

    np.testing.assert_array_equal(result, labels)
    assert sent[0][worker_output.RELAY_KWARG] is False
    assert fake.calls == [('progressBar', (1,))]


def test_remote_client_sends_no_signals():
    sent = []

    def post(url, files, timeout):
        sent.append(payload.decode(files['params'][1]))
        return _labels_response(url, np.zeros((1, 2, 2), np.uint32))

    _client(post).segment3DT(
        np.zeros((1, 2, 2)), signals=(_FakeSignals(), True), diameter=30
    )

    assert sent == [{'diameter': 30}]


def _segment3DT_endpoint(monkeypatch, segment3DT):
    from cellacdc.myutils import model_modules
    from cellacdc.service import worker

    class Model:
        def segment(self, image):
            return image

    Model.segment3DT = segment3DT
    monkeypatch.setattr(
        model_modules, 'import_segment_module',
        lambda name: types.SimpleNamespace(Model=Model),
    )
    app = worker.create_app('fake')
    for route in app.routes:
        if getattr(route, 'path', None) == '/segment3DT':
            return route.endpoint


class _Upload:
    def __init__(self, content):
        self.content = content

    async def read(self):
        return self.content


def _call(endpoint, kwargs):
    buf = io.BytesIO()
    np.save(buf, np.zeros((2, 3, 3), np.uint8))
    return asyncio.run(endpoint(
        image=_Upload(buf.getvalue()),
        params=_Upload(payload.encode(kwargs)),
    ))


def test_worker_gives_the_model_signals_and_prints_the_end_marker(
        monkeypatch, capsys
    ):
    received = []

    def segment3DT(self, video, signals=None):
        received.append(signals)
        if signals is not None:
            signals[0].progressBar.emit(1)
        return video

    endpoint = _segment3DT_endpoint(monkeypatch, segment3DT)

    _call(endpoint, {worker_output.RELAY_KWARG: True})
    assert received[-1][1] is True
    assert _stdout_lines(capsys) == [
        f'{worker_output.SIGNAL_MARKER}["progressBar", [1]]',
        worker_output.END_MARKER,
    ]

    _call(endpoint, {})
    assert received[-1] is None
    assert _stdout_lines(capsys) == []


def test_worker_prints_the_end_marker_when_the_model_fails(
        monkeypatch, capsys
    ):
    from fastapi import HTTPException

    def segment3DT(self, video, signals=None):
        raise ValueError('frame 2 failed')

    endpoint = _segment3DT_endpoint(monkeypatch, segment3DT)
    with pytest.raises(HTTPException, match='frame 2 failed'):
        _call(endpoint, {worker_output.RELAY_KWARG: False})

    assert _stdout_lines(capsys) == [worker_output.END_MARKER]


def test_access_lines():
    assert worker_output.is_access_line(
        'INFO:     127.0.0.1:5000 - "POST /segment HTTP/1.1" 200 OK'
    )
    assert not worker_output.is_access_line('INFO:     Started server process')
    assert not worker_output.is_access_line('cellpose.models: >>>> loading')
