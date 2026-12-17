from unittest.mock import Mock
from pathlib import Path

import sys
import types

import pytest

from cellacdc import _run, config
from cellacdc.service import environment, setup_models

pytestmark = pytest.mark.models


def _parse_acdc_args(monkeypatch, argv):
    args, unknown = config.ap.parse_known_args(argv)
    monkeypatch.setattr(config, 'parser_args', vars(args))
    monkeypatch.setattr(config, 'unknown', unknown)


def test_acdc_model_flags_set_up_the_environments(monkeypatch):
    setup = Mock(return_value='model-python')
    weights = Mock()
    monkeypatch.setattr(environment, 'get_or_create_model_env', setup)
    monkeypatch.setattr(_run, '_download_model_weights', weights)
    _parse_acdc_args(
        monkeypatch, [
            '-y', '--cellpose_v3', '--StarDist', '--cpModelsDownload',
            '--cpv4ModelsDownload',
        ]
    )
    _run.download_model_params()
    assert [call.args[0] for call in setup.call_args_list] == [
        'cellpose_v3', 'StarDist', 'cellpose_v4',
    ]
    handler = setup.call_args.kwargs['prompt_func'].__self__
    assert handler.__class__.__name__ == 'AutoHandler'
    # Only the old flags download the weights
    assert [call.args for call in weights.call_args_list] == [
        ('cellpose_v3', 'model-python'), ('cellpose_v4', 'model-python'),
    ]


def test_acdc_without_model_flags_sets_up_nothing(monkeypatch):
    setup = Mock()
    monkeypatch.setattr(environment, 'get_or_create_model_env', setup)
    _parse_acdc_args(monkeypatch, [])
    _run.download_model_params()
    setup.assert_not_called()


def test_acdc_model_flag_failures_and_unknown_options_are_reported(
        monkeypatch, capsys
    ):
    setup = Mock(side_effect=[
        RuntimeError('no internet'), 'model-python', 'model-python',
    ])
    weights = Mock()
    monkeypatch.setattr(environment, 'get_or_create_model_env', setup)
    monkeypatch.setattr(_run, '_download_model_weights', weights)
    # No abbreviations: --cellpose is ambiguous, --AllModelsDownload removed
    _parse_acdc_args(monkeypatch, [
        '--cellpose', '--AllModelsDownload', '--TrackastraModelsDownload',
        '--YeaZ', '--DeepSea',
    ])
    _run.download_model_params()
    # The old Trackastra flag sets up its environment (no weights)
    assert [call.args[0] for call in setup.call_args_list] == [
        'YeaZ', 'DeepSea', 'Trackastra',
    ]
    weights.assert_not_called()
    handler = setup.call_args.kwargs['prompt_func'].__self__
    assert handler.__class__.__name__ == 'CliHandler'
    out = capsys.readouterr().out
    assert 'Unknown option "--cellpose"' in out
    assert 'Unknown option "--AllModelsDownload"' in out
    assert 'Failed to set up YeaZ: no internet' in out


def test_acdc_flags_set_up_promptable_models_and_trackers(monkeypatch, capsys):
    setup = Mock(return_value='model-python')
    monkeypatch.setattr(environment, 'get_or_create_model_env', setup)
    _parse_acdc_args(monkeypatch, [
        '-y', '--Trackastra', '--ConvPaint', '--micro-sam_v1', '--trackpy',
        # Shared with the segmentation model of the same name
        '--sam2', '--BABY',
        # Run in the Cell-ACDC environment: nothing to set up
        '--CellACDC', '--thresholding',
    ])
    _run.download_model_params()
    assert [call.args[0] for call in setup.call_args_list] == [
        'Trackastra', 'ConvPaint', 'micro-sam_v1', 'trackpy', 'sam2', 'BABY',
    ]
    out = capsys.readouterr().out
    assert 'Unknown option "--CellACDC"' in out
    assert 'Unknown option "--thresholding"' in out
    # Every tracker that runs in a worker has a flag
    assert set(config.tracker_env_names) == {
        'BABY', 'BayesianTracker', 'DeepSea', 'TAPIR', 'Trackastra', 'delta',
        'trackpy',
    }
    assert set(config.promptable_model_names) <= set(config.ap.parse_known_args(
        [f'--{name}' for name in config.promptable_model_names]
    )[0].setup_models)


@pytest.mark.parametrize('model, fake_modules, expected', [
    (
        'cellpose_v3',
        {
            'cellpose.models': {'model_path': None, 'size_model_path': None},
            'cellpose.denoise': {
                'MODEL_NAMES': ['denoise_cyto3', 'oneclick_per_cyto2']
            },
        },
        [
            ('model_path', 'cyto'), ('size_model_path', 'cyto'),
            ('model_path', 'cyto2'),  # fails, see below
            ('model_path', 'cyto3'), ('size_model_path', 'cyto3'),
            ('model_path', 'nuclei'), ('size_model_path', 'nuclei'),
            ('model_path', 'denoise_cyto3'),
        ],
    ),
    (
        # cellpose >= 4.2 without dinov3: the cpdino models are skipped
        'cellpose_v4',
        {'cellpose.models': {
            'MODEL_NAMES': ['cpsam_v2', 'cpdino', 'cpdino-vitb', 'cpsam'],
            'cache_model_path': None, 'model_path': None,
        }},
        [('cache_model_path', 'cpsam_v2'), ('cache_model_path', 'cpsam')],
    ),
    (
        'cellpose_v4',
        {'cellpose.models': {
            'MODEL_NAMES': ['cpsam_v2', 'cpdino', 'cpsam'],
            'cache_model_path': None, 'CPDINO': object,
        }},
        [
            ('cache_model_path', 'cpsam_v2'), ('cache_model_path', 'cpdino'),
            ('cache_model_path', 'cpsam'),
        ],
    ),
    (
        # cellpose 4.0-4.1
        'cellpose_v4',
        {'cellpose.models': {'MODEL_NAMES': ['cpsam'], 'model_path': None}},
        [('model_path', 'cpsam')],
    ),
])
def test_old_flags_download_the_weights_in_the_model_environment(
        monkeypatch, capsys, model, fake_modules, expected
    ):
    run = Mock()
    monkeypatch.setattr(environment, 'run_streaming', run)
    _run._download_model_weights(model, 'model-python')
    python_exec, flag, code = run.call_args.args[0]
    assert (python_exec, flag) == ('model-python', '-c')
    # Run the code with fake cellpose modules: a failed weight is reported
    calls = []
    def fake_download(func):
        def download(name):
            calls.append((func, name))
            if name == 'cyto2':
                raise OSError('offline')
        return download
    monkeypatch.setitem(sys.modules, 'cellpose', types.ModuleType('cellpose'))
    for name, attrs in fake_modules.items():
        module = types.ModuleType(name)
        for attr, value in attrs.items():
            setattr(module, attr, fake_download(attr) if value is None else value)
        setattr(sys.modules['cellpose'], name.split('.')[1], module)
        monkeypatch.setitem(sys.modules, name, module)
    exec(code, {})
    assert calls == expected
    if model == 'cellpose_v3':
        assert 'Failed to download cyto2 model weights: offline' in (
            capsys.readouterr().out
        )


def test_preselected_models_use_isolated_setup(monkeypatch):
    setup = Mock(return_value='model-python')
    monkeypatch.setattr(setup_models, 'get_or_create_model_env', setup)
    setup_models.main(['cellpose3', 'cellpose_v3', 'stardist', '--yes'])
    assert [call.args[0] for call in setup.call_args_list] == [
        'cellpose_v3', 'StarDist',
    ]
    for call in setup.call_args_list:
        assert call.kwargs['auto_install'] is True
        assert call.kwargs['prompt_func'].__self__.__class__.__name__ == 'AutoHandler'


def test_setup_command_offers_promptable_models_and_trackers(monkeypatch):
    setup = Mock(return_value='model-python')
    monkeypatch.setattr(setup_models, 'get_or_create_model_env', setup)
    setup_models.main(['Trackastra', 'micro-sam_v2', 'BABY', '--yes'])
    assert [call.args[0] for call in setup.call_args_list] == [
        'Trackastra', 'micro-sam_v2', 'BABY',
    ]
    for name in ('CellACDC', 'thresholding', 'skip_segmentation'):
        with pytest.raises(SystemExit):
            # Runs in the Cell-ACDC environment
            setup_models.main([name])


def test_setup_errors_propagate(monkeypatch):
    setup = Mock(side_effect=RuntimeError('installation failed'))
    monkeypatch.setattr(setup_models, 'get_or_create_model_env', setup)
    with pytest.raises(RuntimeError, match='installation failed'):
        setup_models.main(['cellpose', '--yes'])


def test_setup_command_is_registered():
    tomllib = pytest.importorskip('tomllib')
    path = Path(__file__).resolve().parents[1] / 'pyproject.toml'
    data = tomllib.loads(path.read_text(encoding='utf-8'))
    assert data['project']['scripts']['acdc-setup-models'] == (
        'cellacdc.service.setup_models:main'
    )
