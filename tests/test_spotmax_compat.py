"""spotMAX (https://github.com/ElpadoCan/SpotMAX) keeps working with
Cell-ACDC.

spotMAX is built on Cell-ACDC: it calls many of its functions (some without
any caller in Cell-ACDC, e.g. ``io.get_filepath_from_channel_name``, whose
removal broke spotMAX AI: ElpadoCan/SpotMAX#181), its window is a subclass of
``guiWin`` and its latest release may still use old import paths
(``cellacdc/_compat.py``). The tests check that

- the ``cellacdc`` names that the spotMAX source reaches through its imports
  exist and accept the arguments spotMAX calls them with, and so do the
  methods it calls on ``posData``;
- the attributes that spotMAX classes read from themselves (``self.<name>``,
  ``super().<name>``) and inherit from Cell-ACDC classes exist, and the
  methods accept the arguments;
- the methods in ``INSTANCE_METHODS`` exist: spotMAX calls them on other
  Cell-ACDC objects, which a scan of the source cannot tell from any other
  object (add new ones there);
- the loading of the spotMAX AI input, a complete analysis from an INI file
  and the spotMAX GUI (start, loading a Position and its spots) work.

They are skipped without spotMAX. The workflow ``.github/workflows/spotmax.yml``
runs them, and spotMAX's own tests, with spotMAX's ``main`` branch and its
latest release. Locally: ``PYTHONPATH=<clone of SpotMAX> python -m pytest
tests/test_spotmax_compat.py``.
"""
import ast
import functools
import importlib
import importlib.util
import inspect
import sys
import textwrap
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import skimage.io
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication

from cellacdc import io, load

pytestmark = [
    pytest.mark.core,
    # The latest release of spotMAX may use the old import paths
    pytest.mark.filterwarnings('ignore:Cell-ACDC import path moved'),
    pytest.mark.filterwarnings('ignore:DataFrame is highly fragmented'),
]

requires_spotmax = pytest.mark.skipif(
    importlib.util.find_spec('spotmax') is None, reason='needs spotMAX'
)

# Modules of spotMAX with classes that inherit from Cell-ACDC classes
SPOTMAX_MODULES = ('core', 'dialogs', 'gui', 'io', 'qtworkers', 'widgets')
# Developers' scratch files, ignored by spotMAX's git
SCRATCH_FILES = {'test.py', 'qtest.py'}


# Methods without a caller in Cell-ACDC that spotMAX calls on instances of
# Cell-ACDC classes
INSTANCE_METHODS = {
    'cellacdc.shared.dialogs.combine_measurements.CombineFeaturesCalculator':
        ('setExpandedAll',),
    'cellacdc.shared.dialogs.model_params.QDialogModelParams':
        ('setValuesFromParams',),
    'cellacdc.shared.dialogs.set_measurements.SetMeasurementsGroupBox':
        ('resizeWidthNoScrollBarNeeded',),
    'cellacdc.shared.widgets.plot_items.ScatterPlotItem':
        ('itemBrush', 'itemPen', 'removePoint'),
    'cellacdc.shared.widgets.push_buttons.copyPushButton':
        ('setTextToCopy',),
}
# Bugs of spotMAX (also with Cell-ACDC 1.9.0): remove them once fixed there
KNOWN_SPOTMAX_BUGS = {
    'QDialogBioimageIOModelParams: self.scrollArea',
    'QDialogBioimageIOModelParams: super().__init__',
    'SpotsItemPropertiesDialog: self.internalNames',
    # In a try/except AttributeError
    'spotMAX_Win: self.LeftClickButtons',
}


def _pop_spotmax_modules():
    names = [n for n in sys.modules if n.split('.')[0] == 'spotmax']
    return {name: sys.modules.pop(name) for name in names}


@pytest.fixture(scope='module')
def spotmax(tmp_path_factory):
    """The spotmax package with its settings and logs in a temporary home
    folder. Its paths are set when it is imported, so it is imported again
    if the launcher imported it already."""
    QApplication.instance() or QApplication([])
    imported = _pop_spotmax_modules()
    with pytest.MonkeyPatch.context() as monkeypatch:
        home = str(tmp_path_factory.mktemp('home'))
        monkeypatch.setenv('HOME', home)
        monkeypatch.setenv('USERPROFILE', home)
        package = importlib.import_module('spotmax')
        assert package.spotmax_appdata_path.startswith(home)
        yield package
    _pop_spotmax_modules()
    sys.modules.update(imported)


# ---------------------------------------------------------------------------
# Names and signatures


def _walk_current_layout(tree):
    """Nodes of `tree` without the ``else`` branches of
    ``if ACDC_PACKAGE_LAYOUT:`` (imports for Cell-ACDC <= 1.9.0)."""
    nodes = [tree]
    while nodes:
        node = nodes.pop()
        yield node
        children = list(ast.iter_child_nodes(node))
        if isinstance(node, ast.If) and (
                getattr(node.test, 'id', '') == 'ACDC_PACKAGE_LAYOUT'
            ):
            children = node.body
        nodes.extend(children)


def _resolve(path):
    """Object at the dotted `path`, None below an object that is neither a
    module nor a class (its attributes are not known statically)."""
    parts = path.split('.')
    obj = importlib.import_module(parts[0])
    for i, name in enumerate(parts[1:], start=2):
        if inspect.ismodule(obj):
            if not hasattr(obj, name):
                try:
                    importlib.import_module('.'.join(parts[:i]))
                except ModuleNotFoundError:
                    pass
        elif not inspect.isclass(obj):
            return None
        obj = getattr(obj, name)
    return obj


def _call_problem(obj, call, *bound_args):
    """Why calling `obj` with the arguments of the ``ast.Call`` `call` fails,
    or None."""
    keywords = {kw.arg: None for kw in call.keywords}
    if None in keywords or any(isinstance(a, ast.Starred) for a in call.args):
        return  # called with *args or **kwargs
    try:
        signature = inspect.signature(obj)
    except (TypeError, ValueError):
        return  # Qt classes
    try:
        signature.bind(*bound_args, *call.args, **keywords)
    except TypeError as err:
        return f'{signature}: {err}'


def _problem(path, call=None):
    """Why the use of the Cell-ACDC name `path` fails, or None."""
    try:
        obj = _resolve(path)
    except (AttributeError, ImportError) as err:
        return f'{path}: {err}'
    if call is None or not callable(obj):
        return
    problem = _call_problem(obj, call)
    return problem and f'{path}{problem}'


def _dotted(node, bindings):
    """Path of an expression such as ``acdc_io.name``, None if it is not a
    Cell-ACDC name."""
    names = []
    while isinstance(node, ast.Attribute):
        names.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name) and node.id in bindings:
        return '.'.join([bindings[node.id], *reversed(names)])


def find_problems(source):
    """Lines of `source` that use a Cell-ACDC name that does not exist or call
    it with arguments it does not accept, as ``{line number: reason}``.

    A name missing in the body of a ``try`` is no problem when an ``except``
    block uses other Cell-ACDC names and all of them exist (support of several
    versions of Cell-ACDC), nor is one missing in an ``except`` block when
    the body has no problem."""
    nodes = list(_walk_current_layout(ast.parse(source)))
    bindings, uses = {}, []
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split('.')[0] == 'cellacdc':
                    name = alias.asname or 'cellacdc'
                    bindings[name] = alias.name if alias.asname else name
                    uses.append((node, _problem(alias.name)))
        elif isinstance(node, ast.ImportFrom) and not node.level:
            if node.module.split('.')[0] != 'cellacdc':
                continue
            for alias in node.names:
                path = f'{node.module}.{alias.name}'
                problem = _problem(path)
                uses.append((node, problem))
                if problem is None:
                    bindings[alias.asname or alias.name] = path
    for node in nodes:
        call = node if isinstance(node, ast.Call) else None
        path = _dotted(node.func if call else node, bindings)
        if path is not None:
            uses.append((node, _problem(path, call=call)))

    accepted = set()
    for node in nodes:
        if not isinstance(node, ast.Try):
            continue
        blocks = []
        for stmts in (node.body, node.handlers):
            inside = {child for stmt in stmts for child in ast.walk(stmt)}
            blocks.append([use for use in uses if use[0] in inside])
        for block, other in (blocks, blocks[::-1]):
            if other and not any(problem for _, problem in other):
                accepted.update(user for user, _ in block)

    return {
        node.lineno: problem for node, problem in uses
        if problem is not None and node not in accepted
    }


@pytest.mark.parametrize('source, is_problem', [
    ('from cellacdc import io as acdc_io\nacdc_io.no_such_name()', True),
    ('import cellacdc.io\ncellacdc.io.no_such_name', True),
    ('from cellacdc.io import no_such_name', True),
    ('import cellacdc.no_such_module', True),
    ('from cellacdc import io\nio.get_filepath_from_channel_name("a")', True),
    ('from cellacdc import io\nio.get_filepath_from_channel_name("a", c="b")',
     True),
    ('from cellacdc import io\nio.get_filepath_from_channel_name("a", "b")',
     False),
    ('try:\n  from cellacdc import nope as io\n'
     'except Exception:\n  from cellacdc import io', False),
    ('try:\n  from cellacdc import io\n'
     'except Exception:\n  from cellacdc import nope', False),
    ('try:\n  from cellacdc import nope\n'
     'except Exception:\n  from cellacdc import nope2', True),
    ('try:\n  from cellacdc import nope\nexcept Exception:\n  pass', True),
    ('if ACDC_PACKAGE_LAYOUT:\n  from cellacdc import io\n'
     'else:\n  from cellacdc import nope', False),
])
def test_find_problems(source, is_problem):
    assert bool(find_problems(source)) == is_problem


@requires_spotmax
@pytest.mark.slow
def test_cellacdc_names_used_by_spotmax_exist(spotmax):
    folder = Path(spotmax.__file__).parent
    problems = [
        f'{path.relative_to(folder)}:{line} {problem}'
        for path in sorted(folder.rglob('*.py'))
        if path.relative_to(folder).as_posix() not in SCRATCH_FILES
        for line, problem in
        find_problems(path.read_text(encoding='utf-8')).items()
    ]
    assert not problems, (
        'spotMAX uses these Cell-ACDC names (restore them, or keep the old '
        'name or signature working):\n' + '\n'.join(problems)
    )


@functools.lru_cache(maxsize=None)
def _assigned_attributes(cls):
    """Names that the methods of `cls` and of its bases assign to ``self``."""
    names = set()
    for base in cls.__mro__:
        if base.__module__.split('.')[0] in ('cellacdc', 'spotmax'):
            source = textwrap.dedent(inspect.getsource(base))
            names.update(
                node.attr for node in ast.walk(ast.parse(source))
                if isinstance(node, ast.Attribute)
                and isinstance(node.ctx, ast.Store)
                and ast.unparse(node.value) == 'self'
            )
    return names


def _attribute_problem(cls, name, call=None, is_super=False):
    """Why ``self.<name>`` (``super().<name>``) fails in a method of `cls`, or
    None. `call` is the ``ast.Call`` of a method."""
    for base in cls.__mro__[int(is_super):]:
        if name in vars(base):
            break
    else:
        if not is_super and name in _assigned_attributes(cls):
            return
        return f'{cls.__name__} has no {name!r}'
    method = vars(base)[name]
    if call is not None and inspect.isfunction(method):
        return _call_problem(method, call, None)


def _attribute_uses(tree):
    """``(node, owner, name, call)`` of the attributes read in `tree`, `call`
    is None if the attribute is not called."""
    calls = {
        node.func: node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            yield node, ast.unparse(node.value), node.attr, calls.get(node)


@pytest.mark.parametrize('name, args, is_super, is_problem', [
    ('getAcdcDfEndname', '', False, False),
    ('getAcdcDfEndname', '1', False, True),
    ('no_such_name', None, False, True),
    ('basename', None, False, False),  # assigned to self
    ('getAcdcDfEndname', '', True, True),
])
def test_attribute_problem(name, args, is_super, is_problem):
    call = None
    if args is not None:
        call = ast.parse(f'f({args})', mode='eval').body
    problem = _attribute_problem(load.loadData, name, call, is_super)
    assert bool(problem) == is_problem


@requires_spotmax
@pytest.mark.slow
def test_attributes_spotmax_inherits_from_cellacdc_exist(spotmax):
    problems, num_checked = [], 0
    for module_name in SPOTMAX_MODULES:
        module = importlib.import_module(f'spotmax.{module_name}')
        tree = ast.parse(Path(module.__file__).read_text(encoding='utf-8'))
        for class_def in tree.body:
            if not isinstance(class_def, ast.ClassDef):
                continue
            cls = getattr(module, class_def.name)
            if not any(
                    base.__module__.split('.')[0] == 'cellacdc'
                    for base in cls.__mro__
                ):
                continue
            for node, owner, name, call in _attribute_uses(class_def):
                if owner not in ('self', 'super()'):
                    continue
                num_checked += 1
                problem = _attribute_problem(
                    cls, name, call, is_super=owner == 'super()'
                )
                use = f'{cls.__name__}: {owner}.{name}'
                if problem and use not in KNOWN_SPOTMAX_BUGS:
                    problems.append(
                        f'{module_name}.py:{node.lineno} {use} {problem}'
                    )
    assert num_checked
    assert not problems, (
        'spotMAX classes expect these from their Cell-ACDC base classes:\n'
        + '\n'.join(problems)
    )


@requires_spotmax
@pytest.mark.slow
def test_posdata_methods_used_by_spotmax_exist(spotmax):
    folder = Path(spotmax.__file__).parent
    trees = {
        path: ast.parse(path.read_text(encoding='utf-8'))
        for path in sorted(folder.glob('*.py'))
        if path.name not in SCRATCH_FILES
    }
    # spotMAX has its own posData classes too
    own_names = {
        node.name for tree in trees.values() for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }
    uses = [
        (path, node, name, call) for path, tree in trees.items()
        for node, owner, name, call in _attribute_uses(tree)
        if owner in ('posData', '_posData') and call is not None
        and name not in own_names
    ]
    assert uses
    problems = [
        f'{path.name}:{node.lineno} posData.{name} {problem}'
        for path, node, name, call in uses
        if (problem := _attribute_problem(load.loadData, name, call))
    ]
    assert not problems, (
        'spotMAX calls these methods of load.loadData:\n'
        + '\n'.join(problems)
    )


@pytest.mark.parametrize('path', INSTANCE_METHODS)
def test_instance_methods_used_by_spotmax_exist(path):
    cls = _resolve(path)
    missing = [name for name in INSTANCE_METHODS[path] if not hasattr(cls, name)]
    assert not missing, f'spotMAX calls these methods of {path}: {missing}'


# ---------------------------------------------------------------------------
# Workflows


@pytest.mark.parametrize('files, channel_name, expected', [
    (['exp_mid.tif', 'exp_other.tif'], 'mid', 'exp_mid.tif'),
    (['exp_mid.tif', 'exp_mid_aligned.npz'], 'mid', 'exp_mid_aligned.npz'),
    (['exp_mid_aligned.npz', 'exp_mid_aligned.h5'], 'mid',
     'exp_mid_aligned.h5'),
    (['exp_segm.npy', 'exp_segm.npz'], 'segm', 'exp_segm.npz'),
    (['exp_mid.tif', 'exp_mid.npz'], 'mid.tif', 'exp_mid.tif'),
    (['exp_other.tif'], 'mid', ''),
])
def test_get_filepath_from_channel_name(
        tmp_path, files, channel_name, expected
    ):
    # Called by spotMAX only (ElpadoCan/SpotMAX#181)
    for file in files:
        (tmp_path / file).touch()

    filepath = io.get_filepath_from_channel_name(str(tmp_path), channel_name)

    assert filepath == (str(tmp_path / expected) if expected else '')


SPOTS_ZYX = [(4, 20, 20), (4, 20, 44), (4, 44, 32)]
SHAPE = (8, 64, 64)

ANALYSIS_PARAMETERS = """\
[File paths and channels]
Experiment folder path(s) to analyse = {exp_path}
Spots channel end name = mid
Cells segmentation end name = segm
Run number = 1
File extension of the output tables = .csv

[METADATA]
Number of frames (SizeT) = 1
Analyse until frame number = 1
Number of z-slices (SizeZ) = 8
Pixel width (μm) = 0.07
Pixel height (μm) = 0.07
Voxel depth (μm) = 0.3
Numerical aperture = 1.4
Spots reporter emission wavelength (nm) = 500.0
Spot minimum z-size (μm) = 0.6
Resolution multiplier in y- and x- direction = 1.0

[Spots channel]
Spots segmentation method = Thresholding
Spot detection threshold function = threshold_otsu
Spots detection method = peak_local_max
Compute spots size (fit gaussian peak(s)) = True

[Configuration]
Disable saving of the final report = True
Use default values for missing parameters = True
Stop analysis on critical error = True
Use CUDA-compatible GPU = False
Number of threads used by numba = -1
Reduce logging verbosity = False
"""


@pytest.fixture
def exp_path(tmp_path):
    """Experiment folder with one Position: a z-stack with a cell with a
    bright spot at each of `SPOTS_ZYX`."""
    images_path = tmp_path / 'exp' / 'Position_1' / 'Images'
    images_path.mkdir(parents=True)
    zz, yy, xx = np.indices(SHAPE)
    image = np.random.default_rng(0).normal(100, 5, SHAPE)
    for z, y, x in SPOTS_ZYX:
        image += 2000*np.exp(
            -((zz-z)**2/2 + (yy-y)**2/4.5 + (xx-x)**2/4.5)
        )
    skimage.io.imsave(
        images_path / 'exp_s1_mid.tif', image.astype(np.uint16),
        check_contrast=False
    )
    segm = np.zeros(SHAPE, np.uint16)
    segm[:, 6:58, 6:58] = 1
    np.savez_compressed(images_path / 'exp_s1_segm.npz', segm)
    (images_path / 'exp_s1_metadata.csv').write_text(
        'Description,values\nbasename,exp_s1_\nSizeT,1\nSizeZ,8\n'
        'PhysicalSizeX,0.07\nPhysicalSizeY,0.07\nPhysicalSizeZ,0.3\n'
    )
    return tmp_path / 'exp'


@requires_spotmax
@pytest.mark.slow
def test_load_spotmax_ai_input(spotmax, exp_path):
    # The step that failed in ElpadoCan/SpotMAX#181, without the network
    transformations = importlib.import_module('spotmax.transformations')
    model = types.SimpleNamespace(preprocess=lambda images: images)

    data = transformations.load_preprocess_nnet_data_across_exp(
        str(exp_path), ['Position_1'], 'mid', model
    )

    assert data['Position_1'].shape[-3:] == SHAPE


@pytest.fixture
def analysed_exp_path(spotmax, exp_path, monkeypatch):
    """`exp_path` after the analysis of ``spotmax -p <INI file>``."""
    params_path = exp_path.parent / 'analysis_parameters.ini'
    params_path.write_text(
        ANALYSIS_PARAMETERS.format(exp_path=exp_path), encoding='utf-8'
    )
    core = importlib.import_module('spotmax.core')
    # Process that watches the RAM usage and outlives a failed test
    monkeypatch.setattr(core.Kernel, 'start_watchdog', lambda self: None)
    monkeypatch.setattr(core.utils, 'stop_watchdog', lambda watchdog_id: False)
    # spotMAX replaces the streams
    monkeypatch.setattr(sys, 'stdout', sys.stdout)
    monkeypatch.setattr(sys, 'stderr', sys.stderr)
    # Not through `spotmax.__main__`: importing it deletes the spotMAX in
    # site-packages if another copy is imported
    parser_args = {
        'params': str(params_path), 'version': False, 'log_filepath': '',
        'cli': False, 'debug': False, 'identifier': 'test',
    }
    with pytest.raises(SystemExit):
        importlib.import_module('spotmax._run').run_cli(parser_args)
    return exp_path


@requires_spotmax
@pytest.mark.slow
def test_spotmax_analysis_finds_the_spots(analysed_exp_path):
    # The exit code is 0 also after an error: check the output
    out_path = analysed_exp_path / 'Position_1' / 'spotMAX_output'
    df = pd.read_csv(out_path / '1_1_valid_spots.csv')
    assert set(SPOTS_ZYX) <= set(zip(df['z'], df['y'], df['x']))
    assert (out_path / '1_2_spotfit.csv').exists()


def _wait_until(condition, timeout=30):
    end = time.monotonic() + timeout
    while not condition() and time.monotonic() < end:
        QTest.qWait(50)
    return condition()


@requires_spotmax
@pytest.mark.slow
def test_spotmax_gui_loads_position_and_spots(
        spotmax, analysed_exp_path, monkeypatch
    ):
    gui = importlib.import_module('spotmax.gui')
    # Prompt shown by a timer after the start
    monkeypatch.setattr(gui.spotMAX_Win, 'askAnalysisMode', lambda self: None)
    win = gui.spotMAX_Win(QApplication.instance())
    try:
        win.run()
        assert win.isVisible()
        # Opening the experiment folder would ask which Positions to load
        win.openFolder(exp_path=str(analysed_exp_path / 'Position_1'))
        # Loaded in a thread
        assert _wait_until(lambda: win.isDataLoaded)
        assert win.data[win.pos_i].basename == 'exp_s1_'
        win.addSpotsCoordinatesTriggered(selected_file='1_1_valid_spots.csv')
        assert len(win.spotsItems.buttons) == 1
    finally:
        win.close()
