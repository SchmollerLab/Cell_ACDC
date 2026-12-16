"""Cache of the card outputs of workflow evaluations (`ResultCache`), shared
by the previews and the runs of the workflow GUI (see the package
docstring: signatures, regions)."""
import collections
import threading

import numpy as np
import psutil


def data_nbytes(data):
    """Bytes of a `WorkflowData`: its array or table and its table."""
    nbytes = 0
    for value in (data.data, data.table):
        if isinstance(value, np.ndarray):
            nbytes += value.nbytes
        elif value is not None:
            nbytes += int(value.memory_usage(deep=True).sum())
    return nbytes


class ResultCache:
    """Outputs of cards (`WorkflowData`, whole or a `Region` of them) by
    (card signature, output port), thread-safe (the GUI thread retains
    while a worker stores).

    Stored arrays are made read-only: a runner that writes into its input
    (which the package forbids) then fails loudly. Entries are evicted
    least recently used first when they hold more than `max_bytes`; an
    entry larger than `max_bytes` is not stored. An entry whose array
    another entry holds (an output passed on unchanged) counts 0 bytes.
    `regions` tells what is held for a signature (the GUI's cache marks).

    Args:
        max_bytes (int): Default: a quarter of the computer's RAM.
    """
    def __init__(self, max_bytes=None):
        if max_bytes is None:
            max_bytes = psutil.virtual_memory().total // 4
        self.max_bytes = max_bytes
        self.nbytes = 0
        self._lock = threading.Lock()
        # {(signature, port, region): (data, nbytes)}, least recent first
        self._entries = collections.OrderedDict()

    def get(self, signature, port, region):
        """The data of (signature, port) holding `region` (subset to it),
        else None. The most recently stored or used entry covering it
        wins."""
        with self._lock:
            for key in reversed(self._entries):
                if key[:2] == (signature, port) and key[2].covers(region):
                    self._entries.move_to_end(key)
                    data = self._entries[key][0]
                    break
            else:
                return None
        return data.subset(region)

    def put(self, signature, port, data):
        """Store `data` (output `port` of the card with `signature`),
        replacing the entries of the same output that it covers."""
        region = data.region
        nbytes = data_nbytes(data)
        if nbytes > self.max_bytes:
            return
        if isinstance(data.data, np.ndarray):
            data.data.flags.writeable = False
        with self._lock:
            for key in list(self._entries):
                if key[:2] == (signature, port) and region.covers(key[2]):
                    self._pop(key)
            # An output passed on unchanged holds no new memory.
            # shortcut: its bytes are not counted again when the entry that
            # counted them is evicted first; count references if the budget
            # must be exact
            if any(held.data is data.data for held, _ in self._entries.values()):
                nbytes = 0
            self._entries[(signature, port, region)] = (data, nbytes)
            self.nbytes += nbytes
            while self.nbytes > self.max_bytes:
                self._pop(next(iter(self._entries)))

    def regions(self, signature):
        """{port: [Region]} held for the outputs of the card with
        `signature` (least recently used first), {} for none."""
        held = {}
        with self._lock:
            for entry_signature, port, region in self._entries:
                if entry_signature == signature:
                    held.setdefault(port, []).append(region)
        return held

    def _pop(self, key):
        self.nbytes -= self._entries.pop(key)[1]

    def retain(self, signatures):
        """Drop everything stored for signatures not in `signatures` (the
        cards changed: their results are never asked again)."""
        signatures = set(signatures)
        with self._lock:
            for key in list(self._entries):
                if key[0] not in signatures:
                    self._pop(key)

    def clear(self):
        self.retain(())
