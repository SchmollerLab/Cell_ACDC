"""Startup check of the NumPy version against the installed Numba
(`_run._setup_numpy`, run on every GUI start)."""
import importlib.metadata

import pytest

from cellacdc import _run

pytestmark = pytest.mark.infra


def test_no_warning_without_numba(monkeypatch, capsys):
    # Numba is optional: a fresh install without it must not warn (#1312)
    def requires(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, 'requires', requires)

    _run._setup_numpy()

    assert '[WARNING]' not in capsys.readouterr().out
