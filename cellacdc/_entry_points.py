"""Entry points that parse their own command line (standard library only).

``cellacdc.config`` parses ``sys.argv`` with the ``acdc`` parser when it is
imported. For the programs listed here that parse is skipped entirely, so
their own ``-h``, ``-i``, ``-p`` ... are not taken (or rejected) by the
``acdc`` parser.

``acdc-data`` also exits with 130 on a ``Ctrl+C`` during its startup
(``exit_on_ctrl_c_during_data_cli_startup``).
"""
from __future__ import annotations

import signal
import sys
from typing import Iterator, Sequence

OWN_PARSER_SCRIPTS = {
    'acdc-setup-models': 'cellacdc.service.setup_models',
    'acdc-data': 'cellacdc.data_cli',
}
"""Console script name -> module run by ``python -m``."""
OWN_PARSER_MODULES = (
    frozenset(OWN_PARSER_SCRIPTS.values())
    | {'cellacdc.acdc_datastruct._worker'}
)
_LAUNCHER_SUFFIXES = ('-script.pyw', '-script.py', '.exe')


def script_name(argv0: str) -> str:
    """Lower-cased program name of ``argv[0]``: basename (both '/' and '\\'
    separators) without a trailing '.exe', '-script.py' or '-script.pyw'
    (case-insensitive), e.g. 'C:\\x\\Scripts\\ACDC-DATA.EXE' gives
    'acdc-data'."""
    name = argv0.replace('\\', '/').rsplit('/', 1)[-1].lower()
    for suffix in _LAUNCHER_SUFFIXES:
        if name.endswith(suffix):
            return name[:-len(suffix)]
    return name


def _dash_m_modules(orig_argv: Sequence[str]) -> Iterator[str]:
    """Module names given as '-m X' or '-mX' anywhere in ``orig_argv``."""
    for i, arg in enumerate(orig_argv):
        if arg == '-m' and i + 1 < len(orig_argv):
            yield orig_argv[i + 1]
        elif arg.startswith('-m') and len(arg) > 2:
            yield arg[2:]


def parses_own_args(
        argv: Sequence[str] | None = None,
        orig_argv: Sequence[str] | None = None
    ) -> bool:
    """True when the running program parses its own command line.

    That is the case when ``script_name(argv[0])`` is a key of
    ``OWN_PARSER_SCRIPTS`` (exact match, so 'acdc-database' does not
    count), or when ``orig_argv`` runs one of ``OWN_PARSER_MODULES`` with
    ``-m``. ``argv`` defaults to ``sys.argv`` and ``orig_argv`` to
    ``sys.orig_argv``; empty or missing values are tolerated.
    (Known harmless false positive: ``python -c "..." -m cellacdc.data_cli``.)
    """
    return _runs(OWN_PARSER_SCRIPTS, OWN_PARSER_MODULES, argv, orig_argv)


def _runs(scripts, modules, argv=None, orig_argv=None) -> bool:
    """True when ``script_name(argv[0])`` is in ``scripts`` or ``orig_argv``
    runs one of ``modules`` with ``-m`` (defaults as in
    ``parses_own_args``)."""
    if argv is None:
        argv = getattr(sys, 'argv', None) or []
    if orig_argv is None:
        orig_argv = getattr(sys, 'orig_argv', None) or []
    if argv and script_name(str(argv[0])) in scripts:
        return True
    return any(
        module in modules
        for module in _dash_m_modules([str(arg) for arg in orig_argv])
    )


def _exit_interrupted(signum, frame):
    sys.stderr.write('ERROR: Interrupted (Ctrl+C).\n')
    raise SystemExit(130)


def exit_on_ctrl_c_during_data_cli_startup() -> None:
    """In ``acdc-data`` (console script or ``python -m cellacdc.data_cli``),
    make ``Ctrl+C`` exit with 130 and data_cli's message until
    ``restore_ctrl_c`` (called by ``data_cli`` once a command runs).

    Called first thing by ``cellacdc/__init__.py``: importing the package
    takes seconds, and an unhandled KeyboardInterrupt exits with
    0xC000013A on Windows (-SIGINT on POSIX).
    """
    if _runs({'acdc-data'}, {OWN_PARSER_SCRIPTS['acdc-data']}):
        signal.signal(signal.SIGINT, _exit_interrupted)


def restore_ctrl_c() -> None:
    """Make ``Ctrl+C`` raise KeyboardInterrupt again if
    ``exit_on_ctrl_c_during_data_cli_startup`` changed it."""
    if signal.getsignal(signal.SIGINT) is _exit_interrupted:
        signal.signal(signal.SIGINT, signal.default_int_handler)
