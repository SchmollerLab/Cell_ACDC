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


def _unreadable_requirements(name):
    raise OSError(f'cannot read the metadata of {name}')


@pytest.mark.parametrize('requires', [
    lambda name: ['llvmlite>=0.44'], _unreadable_requirements
], ids=['no numpy requirement', 'unreadable'])
def test_warning_when_numba_numpy_requirement_is_unknown(
        monkeypatch, capsys, requires
    ):
    # An installed Numba whose NumPy requirement can't be read still warns
    monkeypatch.setattr(importlib.metadata, 'requires', requires)

    _run._setup_numpy()

    assert '[WARNING]' in capsys.readouterr().out
