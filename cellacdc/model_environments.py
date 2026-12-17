"""Where segmentation models, promptable models and trackers run, and how
their isolated environments are built.

When a model runs in its own environment (``_acdc_<model folder name>``),
this file defines how that environment is built. To add a model, add an
entry to ``MODEL_ENVS`` using the model folder name as key. Models without
an entry get the defaults (host Python version, no extra packages).
Segmentation models, promptable models and trackers with the same name
share the entry, and so the environment.

Segmentation models (``cellacdc/models/<name>/``) listed in
``SEGMENTATION_MODEL_ENVS`` (only ``MAIN_ENV``) run in the Cell-ACDC
process: never in a worker, nothing to set up. Trackers
(``cellacdc/trackers/<name>/``) run where ``TRACKER_ENVS`` says: ``MAIN_ENV``
or the ``MODEL_ENVS`` key of their environment. Unlisted ones run in their
own environment (``_acdc_<folder name>``), as every promptable model does.

Entry fields (all optional):
    python: Python version of the environment, e.g. "3.11". Default is the
        Python version of the main Cell-ACDC environment.
    torch: True if the model needs PyTorch. It is installed automatically
        with the build matching the machine.
    torch_version: optional PyTorch release, e.g. "2.5.1", or PEP 440 version
        constraint, e.g. "<2" or ">=1.13,<2", used with torch=True.
        Plain versions are exact pins. Omit it to install the latest compatible
        release. CUDA builds are filtered for this constraint; pip resolves a
        compatible torchvision version. Existing environments must satisfy it too.
        Wheel compatibility is checked using the model environment's Python,
        not the Python running Cell-ACDC (e.g. use python="3.10" for torch<2).
    packages: list of packages to install. Each item is either a string
        (pip name, also used as import name) or a dict with the keys
        accepted by ``installs.check_install_package``
        (``pkg_name``, ``import_pkg_name``, ``pypi_name``,
        ``min_version``, ``max_version``, ...). ``distribution_name`` is
        also accepted; it is only used to detect an existing installation.
    main_env_packages: optional package specs used only to detect an existing
        main-environment installation, without importing any model modules.
        Defaults to packages; torch/torchvision are also checked when torch is
        True. Use distribution_name for a distribution whose install source is
        a URL. Detection checks metadata and versions, not runtime importability.
    setup_steps: ordered steps executed after torch and packages. Each has a
        name, optional description, commands (lists of arguments appended to
        the model environment's Python, e.g. ["-m", "pip", "install", URL]),
        and optional check (Python code). A successful check skips the step;
        after setup the check must succeed. Output is streamed and errors raised.
        Commands never use a shell. Without a check, a step runs on every setup.
        A step with optional=True (e.g., a dependency of only some model
        types) logs a warning instead of raising when it fails or is declined.
    init_timeout: seconds allowed to start the model worker and initialize
        the model (default 120). Increase it for models that download large
        weights the first time they are initialized.
    required_env: environment variables the model needs at runtime (e.g.
        access tokens). Each item is a dict with ``name``, optional
        ``description``, ``secret`` (mask the input) and
        ``unless_init_kwargs`` (list of init kwargs; if any of them is set,
        the variable is not needed). Missing variables are asked for before
        the model starts and kept only in memory for the current session.

This module is pure data and imports nothing: ``cellacdc.config`` imports
it whenever Cell-ACDC starts (also in model workers and ``acdc -p``).
"""

# PyPI only has pomBseen 0.2.0b0, whose `pomBseg` lacks the newer arguments
# (e.g. `apply_convex_hull`) that the Cell-ACDC wrapper passes.
_POMBSEEN_GIT_STEP = {
    'name': 'pomBseen from GitHub',
    'description': 'Install the current pomBseen version from GitHub.',
    'check': 'import inspect, pombseen.main as m\n'
             'assert "apply_convex_hull" in '
             'inspect.signature(m.pomBseg).parameters',
    'commands': [
        ['-m', 'pip', 'install', '--force-reinstall', '--no-deps',
         'git+https://github.com/Teranis/pomBseen.git'],
    ],
}

MODEL_ENVS = {
    'cellpose_v2': {
        'torch': True,
        'packages': [
            {'pkg_name': 'cellpose', 'min_version': '2.3.2',
             'max_version': '3.0',
             'include_lower_version': True},
        ],
    },
    'cellpose_v3': {
        'torch': True,
        'python': '3.11',
        'main_env_packages': [
            {'pkg_name': 'cellpose', 'min_version': '3.1.1.2',
             'max_version': '4.0', 'include_lower_version': True},
        ],
        'packages': [
            {'pkg_name': 'cellpose', 'min_version': '3.1.1.2',
             'max_version': '4.0',
             'include_lower_version': True,},
        ],
    },
    'cellpose_v4': {
        'torch': True,
        'packages': [
            {'pkg_name': 'cellpose', 'min_version': '4.0.6',
             'include_lower_version': True},
        ],
    },
    'Cellpose_germlineNuclei': {
        'torch': True,
        'packages': [
            {'pkg_name': 'cellpose', 'min_version': '2.3.2',
             'max_version': '3.0',
             'include_lower_version': True},
        ],
    },
    'StarDist': {
        'python': '3.11',
        'packages': [
            {'pkg_name': 'tensorflow', 'max_version': '2.19.2'},
            {'pkg_name': 'numpy', 'max_version': '2.0.0'},
            {'pkg_name': 'tifffile', 'max_version': '2025'},
            {'pkg_name': 'scipy', 'max_version': '1.14'},
            'stardist',
        ],
    },
    'YeaZ': {
        'python': '3.11',
        'packages': [{'pkg_name': 'tensorflow', 'max_version': '2.17'}],
    },
    'YeaZ_v2': {
        'torch': True,
        'packages': ['yeaz'],
    },
    'DeepSea': {
        'torch': True,
        'packages': ['deepsea', 'munkres'],
    },
    'YeastMate': {
        'torch': True,
        'torch_version': '<2',
        'python': '3.8',
        'packages': [
            {'pkg_name': 'Pillow', 'max_version': '10.0.0', 'import_pkg_name': 'PIL'},
        ],
        'main_env_packages': ['detectron2', 'yeastmatedetector'],
        'setup_steps': [
            {
                'name': 'detectron2',
                'description': 'Build detectron2 v0.5. Windows requires the '
                               'Visual C++ build tools; Git must be installed.',
                'check': 'import detectron2',
                'commands': [
                    ['-m', 'pip', 'install', 'Cython'],
                    ['-m', 'pip', 'install', '--no-build-isolation',
                     'git+https://github.com/facebookresearch/detectron2.git@v0.5'],
                ],
            },
            {
                'name': 'YeastMate and headless OpenCV',
                'check': 'import yeastmatedetector\n'
                         'from importlib.metadata import distributions\n'
                         'names = {d.metadata["Name"].lower() for d in distributions()}\n'
                         'assert "opencv-python" not in names\n'
                         'assert "opencv-python-headless" in names',
                'commands': [
                    ['-m', 'pip', 'install',
                     'git+https://github.com/hoerlteam/YeastMate.git'],
                    ['-m', 'pip', 'uninstall', '-y',
                     'opencv-python', 'opencv-python-headless'],
                    ['-m', 'pip', 'install', 'opencv-python-headless'],
                ],
            },
        ],
    },
    'InstanSeg': {
        'torch': True,
        'packages': [
            {'pkg_name': 'InstanSeg', 'import_pkg_name': 'instanseg',
             'pypi_name': 'instanseg-torch'},
        ],
    },
    'sam2': {
        'torch': True,
        'packages': ['sam2'],
    },
    'segment_anything': {
        'torch': True,
        'packages': ['segment_anything'],
    },
    'nnInteractive': {
        'python': '3.12',
        'torch': True,
        'packages': ['nnInteractive', 'huggingface_hub'],
    },
    # Promptable model. `napari_convpaint/__init__.py` imports napari and Qt,
    # which the model does not need: napari-convpaint is installed without
    # dependencies (setup step) and its model is imported without running
    # `__init__.py` (see promptable_models/ConvPaint/acdcPromptSegment.py).
    # `packages` are the dependencies of the model (keep in sync with
    # `model_installs._CONVPAINT_PACKAGES`).
    'ConvPaint': {
        'python': '3.12',
        'torch': True,
        'packages': [
            {'pkg_name': 'catboost', 'min_version': '1.2.8',
             'include_lower_version': True},
            {'pkg_name': 'timm', 'min_version': '1.0.20',
             'include_lower_version': True},
            'einops',
            'joblib',
            'pandas',
            {'pkg_name': 'pyyaml', 'import_pkg_name': 'yaml'},
            'requests',
            {'pkg_name': 'scikit-image', 'import_pkg_name': 'skimage'},
            {'pkg_name': 'scikit-learn', 'import_pkg_name': 'sklearn'},
            'scipy',
        ],
        'main_env_packages': [
            {'pkg_name': 'napari-convpaint', 'min_version': '1.2',
             'include_lower_version': True},
        ],
        'setup_steps': [
            {
                'name': 'napari-convpaint',
                'description': 'Install napari-convpaint without its '
                               'napari and Qt dependencies (only the '
                               'ConvPaint model is used).',
                'check': 'import importlib.util\n'
                         'import importlib.metadata as m\n'
                         'from packaging.version import Version\n'
                         "assert importlib.util.find_spec('napari_convpaint') "
                         'is not None\n'
                         "assert Version(m.version('napari-convpaint')) "
                         ">= Version('1.2')",
                'commands': [
                    ['-m', 'pip', 'install', '--no-deps',
                     'napari-convpaint>=1.2'],
                ],
            },
        ],
    },
    # Promptable model (SAM1 models of micro-sam, `micro_sam.v1`, which
    # requires micro-sam >= 2.0), installed with pip as in the official
    # micro-sam documentation (it also installs napari and Qt, which only live
    # in this isolated environment). MobileSAM, needed only by the `vit_t`
    # models, is not on PyPI: it is installed from the GitHub archive (no git
    # required) at the commit pinned by micro-sam.
    'micro-sam_v1': {
        'python': '3.12',
        'torch': True,
        'torch_version': '>=2.5,<3',
        # The first initialization of each model downloads its weights
        # (from ~40 MB for vit_t up to ~2.5 GB for vit_h)
        'init_timeout': 3600,
        'packages': [
            # micro-sam 2.0.0 is enough for the SAM1 API (`micro_sam.v1`).
            # Unlike micro-sam v2 (>= 2.0.1), it does not need `sam2`, which
            # has no wheel and would be built from source
            {'pkg_name': 'micro_sam', 'min_version': '2.0',
             'include_lower_version': True},
        ],
        'setup_steps': [
            {
                'name': 'MobileSAM',
                'description': 'Install MobileSAM from GitHub (optional, '
                               'required only by the vit_t models of '
                               'micro-sam).',
                # The other micro-sam models do not need it
                'optional': True,
                'check': 'import mobile_sam',
                'commands': [
                    ['-m', 'pip', 'install',
                     'https://github.com/ChaoningZhang/MobileSAM/archive/'
                     'f706ad9c4eb7f219c00d9050e46328518ffb65d2.zip'],
                ],
            },
        ],
    },
    # Promptable model (SAM2 models of micro-sam, `micro_sam.v2`), installed
    # with pip as in the official micro-sam documentation (it also installs
    # napari and Qt, which only live in this isolated environment).
    'micro-sam_v2': {
        'python': '3.12',
        'torch': True,
        'torch_version': '>=2.5,<3',
        # The first initialization of each model downloads its weights
        # (from ~160 MB for hvit_t up to ~900 MB for hvit_l)
        'init_timeout': 3600,
        'packages': [
            # micro-sam 2.0.0 does not declare its `sam2` dependency (added in
            # 2.0.1). `sam2` has no wheel (only an sdist), so the first
            # `pip install --only-binary=:all:` attempt of Cell-ACDC would
            # silently install micro-sam 2.0.0 without `sam2`. With >= 2.0.1
            # that attempt fails and the retry with `--prefer-binary` builds
            # `sam2`. It also repairs environments with micro-sam 2.0.0.
            # Keep in sync with `micro-sam_v2/__init__.py`
            {'pkg_name': 'micro_sam', 'min_version': '2.0.1',
             'include_lower_version': True},
        ],
    },
    'cellsam': {
        'torch': True,
        'main_env_packages': [{'pkg_name': 'cellSAM'}],
        'packages': [
            {'pkg_name': 'cellSAM', 'import_pkg_name': 'cellSAM',
             'pypi_name': 'git+https://github.com/vanvalenlab/cellSAM.git'},
        ],
        'required_env': [
            {
                'name': 'DEEPCELL_ACCESS_TOKEN',
                'description': (
                    'CellSAM downloads its pretrained models from DeepCell, '
                    'which requires a personal access token.\n'
                    'Create one (free) at https://users.deepcell.org and '
                    'paste it below.\n\n'
                    'The token is only kept for this session. To avoid this '
                    'prompt, set the DEEPCELL_ACCESS_TOKEN environment '
                    'variable.'
                ),
                'secret': True,
                'unless_init_kwargs': ['model_path'],
            },
        ],
    },
    'omnipose': {
        'torch': True,
        'packages': [
            {'pkg_name': 'omnipose', 'pypi_name': 'omnipose_acdc'},
        ],
    },
    'omnipose_custom': {
        'torch': True,
        'packages': [
            {'pkg_name': 'omnipose_acdc', 'import_pkg_name': 'omnipose'},
        ],
    },
    'BABY': {
        'python': '3.10',
        'packages': [
            # TF 2.12.1 and 2.13 pin typing-extensions<4.6, which breaks the
            # pydantic of the HTTP runtime: the typing-extensions pin below
            # makes pip pick TF 2.12.0 (BABY runs with typing-extensions 4.16).
            {'pkg_name': 'tensorflow', 'min_version': '2.12',
             'include_lower_version': True, 'max_version': '2.13'},
            {'pkg_name': 'numpy', 'max_version': '1.24'},
            {'pkg_name': 'scikit-image', 'import_pkg_name': 'skimage',
             'max_version': '0.25'},
            {'pkg_name': 'opencv-python-headless', 'import_pkg_name': 'cv2',
             'max_version': '4.12'},
            {'pkg_name': 'typing-extensions', 'import_pkg_name': 'typing_extensions',
             'min_version': '4.16', 'include_lower_version': True},
            {'pkg_name': 'baby', 'pypi_name': 'baby-seg'},
        ],
    },
    'delta': {
        'packages': [{'pkg_name': 'delta', 'pypi_name': 'delta2'}],
    },
    'pomBseen': {
        'packages': [{'pkg_name': 'pombseen', 'pypi_name': 'pomBseen'}],
        'setup_steps': [_POMBSEEN_GIT_STEP],
    },
    'pomBseen_nuclear': {
        'packages': [{'pkg_name': 'pombseen', 'pypi_name': 'pomBseen'}],
        'setup_steps': [_POMBSEEN_GIT_STEP],
    },
    # Trackers with their own environment (see `TRACKER_ENVS`)
    'BayesianTracker': {
        'packages': [
            {'pkg_name': 'btrack', 'min_version': '0.5',
             'include_lower_version': True},
        ],
    },
    'TAPIR': {
        'packages': [
            {'pkg_name': 'tapnet',
             'pypi_name': 'git+https://github.com/ElpadoCan/TAPIR.git'},
        ],
    },
    'Trackastra': {
        'torch': True,
        'packages': ['trackastra'],
    },
    'trackpy': {
        'packages': ['trackpy'],
    },
}

MAIN_ENV = 'main'

# Segmentation models without dependencies beyond Cell-ACDC: they run in the
# Cell-ACDC process. Only `MAIN_ENV` is supported here (`acdc --<name>` and
# `acdc-setup-models` set up a model's own environment). The others run in
# their own environment
SEGMENTATION_MODEL_ENVS = {
    'thresholding': MAIN_ENV,
    'skip_segmentation': MAIN_ENV,
}

# Where each tracker runs: `MAIN_ENV` (in the Cell-ACDC process, never in a
# worker: real-time tracking calls the tracker for every frame) for trackers
# without dependencies beyond Cell-ACDC, else the `MODEL_ENVS` key of its
# environment
TRACKER_ENVS = {
    'CellACDC': MAIN_ENV,
    'CellACDC_2steps': MAIN_ENV,
    'CellACDC_normal_division': MAIN_ENV,
    # Only main dependencies (`munkres` is optional): not the environment of
    # the YeaZ model, which installs TensorFlow
    'YeaZ': MAIN_ENV,
    # The environment of the model with the same dependencies
    'BABY': 'BABY',
    'DeepSea': 'DeepSea',
    'delta': 'delta',
    'BayesianTracker': 'BayesianTracker',
    'TAPIR': 'TAPIR',
    'Trackastra': 'Trackastra',
    'trackpy': 'trackpy',
}
