"""Decide where a segmentation model runs and create it.

Shared by every GUI caller that segments with a model:

* the segmentation module (`segm_window.segmWin`),
* the main GUI (`guiWin.repeatSegm`, `repeatSegmVideo`, segmentation
  for lost IDs via `gui_workers_segmentation_tracking.SegForLostIDsWorker`, and YeastMate budding
  prediction in `autoAssignBud_YeastMate`).

Execution modes (`ModelExecution.backend_type`):

* ``'local'``: the model runs in its isolated environment ``_acdc_<model>``
  as a worker process (see `service/worker.py`). The returned model is a
  `ModelClient`, which has the same methods as `acdcSegment.Model`.
* ``'in_process'``: the model is imported and run in the Cell-ACDC process.

``env_name`` (`environment.model_env_name`) is the environment where the
model runs: ``SEGMENTATION_MODEL_ENVS`` and ``TRACKER_ENVS`` of
``cellacdc/model_environments.py`` (e.g. the BABY tracker in the BABY model's
environment). Models and trackers of the main environment always run
in-process, without asking. An isolated tracker is a `TrackerClient`, and
every `init_model` gives a new tracker, as in-process (trackers may keep
state between `track` calls, e.g. BABY's crawler). Executions of different
kinds never share workers.

Errors in the isolated mode are raised; there is no silent fallback to the
in-process mode.

GPU checks in the client must pass ``execution.env_python`` to
``model_installs.check_gpu_available`` after ``prepare()``. This inspects the selected
model environment and targets GPU installation instructions to it. In-process
executions leave ``env_python`` as None.
"""
from typing import Any, Callable, Dict, List, Optional, Tuple
import dataclasses
import hashlib
import itertools
import json

from cellacdc.myutils import segm_models
from cellacdc.service import prompts
from cellacdc._model_startup import startup_timer
from cellacdc.service.client import LocalBackend
from cellacdc.service import environment
from cellacdc.service.environment import (
    ensure_required_env, get_or_create_model_env, load_model_env_config,
    model_env_name, model_installed_in_main_env, required_env_fingerprint,
)

# False runs every model in-process (previous behaviour)
USE_MODEL_ENV = True

# Unused workers kept running per model, ready to be re-initialized
MAX_IDLE_WORKERS = 1
# Orders releases (time.monotonic() can tie on Windows)
_release_counter = itertools.count(1)

ISOLATED_ENV_CHOICE = 'Use isolated model environment (Recommended)'
MAIN_ENV_CHOICE = 'Use existing main environment'


@dataclasses.dataclass(eq=False)
class _Worker:
    """A running worker process and the parameters its model was created with."""
    backend: LocalBackend
    model: Any
    key: str
    env_key: str
    users: int = 0
    released_at: int = 0


def _kwargs_key(init_kwargs: Dict[str, Any]) -> str:
    """Fingerprint of init kwargs, including array and DataFrame contents."""
    import numpy as np

    digest = hashlib.sha256()
    for name in sorted(init_kwargs):
        value = init_kwargs[name]
        digest.update(name.encode())
        if isinstance(value, np.ndarray):
            digest.update(f'{value.dtype}{value.shape}'.encode())
            digest.update(np.ascontiguousarray(value).tobytes())
        elif hasattr(value, 'to_json') and hasattr(value, 'columns'):
            digest.update(value.to_json(orient='split').encode())
        else:
            digest.update(json.dumps(value, sort_keys=True, default=str).encode())
            digest.update(_path_stamp(value))
    return digest.hexdigest()


def _path_stamp(value: Any) -> bytes:
    """Modification time of a file/folder path value.

    Existing paths contribute their mtime, so editing the file changes the
    key. Path-like values whose mtime cannot be read contribute a unique
    token, so the key never matches and the model is always re-initialized.
    """
    import os
    import uuid

    if not isinstance(value, (str, os.PathLike)):
        return b''
    path = os.fspath(value)
    if not isinstance(path, str) or not path:
        return b''
    try:
        return f'|mtime={os.stat(path).st_mtime_ns}'.encode()
    except OSError:
        pass
    if os.sep in path or '/' in path:
        return f'|unavailable={uuid.uuid4().hex}'.encode()
    return b''


def _call_directly(func, *args, **kwargs):
    return func(*args, **kwargs)


def run_in_background(parent, func, *args, log_func=None, **kwargs):
    """Run `func` in a QThread while keeping the GUI responsive.

    Must be called from the GUI thread. If `func` accepts `logger_func` or
    `prompt_func`, they are passed so that logs and prompts are shown safely
    in the GUI. Exceptions are re-raised in the calling thread.

    The other windows of the application (not the window of `parent` and
    its child windows) are disabled meanwhile, as in the measurements
    viewer's `runInThread`: a model setup started from them would run its
    own event loop inside this one, and this call could return only once
    that setup ended.
    """
    import inspect
    from qtpy.QtCore import QEventLoop, QObject, QThread, Signal
    from qtpy.QtWidgets import QApplication

    class _Task(QObject):
        log = Signal(str)

    class _Thread(QThread):
        result = None
        error = None

        def run(thread):
            try:
                thread.result = func(*args, **kwargs)
            except BaseException as err:
                thread.error = err

    task = _Task()
    if log_func is not None:
        task.log.connect(log_func)
    params = inspect.signature(func).parameters
    if 'logger_func' in params:
        kwargs['logger_func'] = task.log.emit
    if 'prompt_func' in params:
        kwargs['prompt_func'] = prompts.QtHandler(parent).ask

    loop = QEventLoop(parent)
    thread = _Thread(parent)
    thread.finished.connect(loop.quit)
    window = parent.window() if parent is not None else None

    def is_owned_by_window(widget):
        # Parent chain: `isAncestorOf` stops at child windows (dialogs)
        while widget is not None:
            if widget is window:
                return True
            widget = widget.parentWidget()
        return False

    other_windows = [
        other for other in QApplication.topLevelWidgets()
        if other.isVisible() and other.isEnabled()
        and not is_owned_by_window(other)
    ]
    for other in other_windows:
        other.setEnabled(False)
    try:
        thread.start()
        loop.exec_()
        thread.wait()
    finally:
        for other in other_windows:
            try:
                other.setEnabled(True)
            except RuntimeError:
                # Deleted meanwhile
                pass
    result, error = thread.result, thread.error
    thread.result = thread.error = None
    thread.deleteLater()
    loop.deleteLater()
    task.deleteLater()
    del thread, loop, task
    if error is not None:
        raise error
    return result


class ModelExecution:
    """Execution environment and running instances of one model.

    Usage::

        execution = ModelExecution.for_qt(model_name, parent)
        spec = execution.prepare()   # None if the user cancelled
        init_params, segment_params, url = spec
        model = execution.init_model(init_kwargs, posData)  # None if cancelled
        labels = model.segment(image, **segment_kwargs)
        model = execution.init_model(other_kwargs, posData, replace=model)
        execution.release(model)     # worker stays running for reuse
        execution.stop()             # stops all workers of this model

    `prepare` decides the environment once; later calls return the cached
    parameter spec without asking again. In isolated mode it retains a
    deferred-init worker, so `init_model` can reuse the parameter-inspection
    process. Call `cancel_preparation` when the parameter dialog is cancelled.
    Initialized workers are kept
    running and reused by `init_model` (shared when the parameters are the
    same, re-initialized with `POST /init` otherwise), so the model server is
    not restarted for every segmentation. Different parameters used at the
    same time run in separate workers. Trackers are never shared: an unused
    worker is re-initialized for each `init_model`.

    Parameters
    ----------
    model_name : str
        Folder name in `cellacdc/models` (`cellacdc/promptable_models` or
        `cellacdc/trackers` for the other `model_kind`s).
    run_in_background : callable, optional
        `run_in_background(func, *args)` used for slow steps (environment
        creation, worker startup). Default: call directly.
    prompt_func : callable, optional
        Asks the user (see `service/prompts.py`). Without it, the isolated
        environment is used and missing required variables cancel `init_model`.
    log_func : callable, optional
        Receives progress messages.
    use_model_env : bool, optional
        Defaults to the module-level `USE_MODEL_ENV`.
    output_func : callable, optional
        Receives each line the model worker prints, from another thread
        (`LocalBackend`'s `output_func`).
    """

    def __init__(
            self,
            model_name: str,
            run_in_background: Optional[Callable] = None,
            prompt_func: Optional[Callable] = None,
            log_func: Callable = print,
            use_model_env: Optional[bool] = None,
            model_kind: str = 'segmentation',
            output_func: Optional[Callable[[str], None]] = None,
        ):
        self.model_name = model_name
        self.model_kind = model_kind
        # `MODEL_ENVS` key of the environment, None for a model or tracker
        # that runs in the main environment
        self.env_name = model_env_name(model_name, model_kind)
        self.output_func = output_func
        self.run_in_background = run_in_background or _call_directly
        self.prompt_func = prompt_func
        self.log = log_func
        self.use_model_env = (
            USE_MODEL_ENV if use_model_env is None else use_model_env
        )
        self.backend_type: Optional[str] = None
        self.env_python: Optional[str] = None
        self.acdcSegment = None
        self.spec: Optional[Tuple[list, list, Any]] = None
        self._workers: List[_Worker] = []
        self._last_started: Optional[_Worker] = None
        self._prepared_backend: Optional[LocalBackend] = None
        self._prepared_env_key: Optional[str] = None

    @classmethod
    def for_qt(
            cls, model_name: str, parent, log_func: Optional[Callable] = None,
            model_kind: str = 'segmentation',
        ):
        """Create an execution that shows prompts and progress in `parent`."""
        if log_func is None:
            log_func = parent.logger.info
        return cls(
            model_name,
            run_in_background=lambda func, *args, **kwargs: run_in_background(
                parent, func, *args, log_func=log_func, **kwargs
            ),
            prompt_func=lambda prompt: prompts.QtHandler(parent).ask(prompt),
            log_func=log_func,
            model_kind=model_kind,
        )

    @property
    def backend(self) -> Optional[LocalBackend]:
        """Backend of the most recently started worker (None in-process)."""
        worker = self._last_started
        if worker is None or worker not in self._workers:
            return None
        return worker.backend

    @property
    def backend_url(self) -> Optional[str]:
        backend = self.backend
        return backend.url if backend is not None else None

    def _ask_environment(self) -> Optional[str]:
        """Where to run a model whose packages are in the main environment.

        The choice remembered with "Do not ask again" (per environment, see
        `environment.env_choices_path`) is used without asking. Without
        `prompt_func` (e.g. `acdc -p`), the isolated environment is used.
        """
        remembered = environment.remembered_env_choice(self.env_name)
        if remembered is not None:
            is_main = remembered == environment.MAIN_ENV
            self.log(
                f'{self.model_name}: using the '
                f'{"main" if is_main else "isolated"} environment (choice '
                f'remembered in "{environment.env_choices_path()}").'
            )
            return MAIN_ENV_CHOICE if is_main else ISOLATED_ENV_CHOICE
        if self.prompt_func is None:
            return ISOLATED_ENV_CHOICE
        import sys
        prompt = prompts.choice(
            'Choose model environment',
            f'Compatible packages for {self.model_name} were found in the '
            f'main Cell-ACDC environment:\n{sys.executable}\n\n'
            'An isolated model environment keeps dependencies separate and '
            'reduces version conflicts. It may require extra downloads and '
            'disk space; an existing isolated environment will be reused.\n\n'
            'Using the main environment avoids a separate installation, '
            'but model dependencies share versions with Cell-ACDC. '
            'Package metadata was checked; runtime compatibility is not '
            'guaranteed.\n\n'
            'Please, choose where to run it. With "Do not ask again", the '
            'choice is also used by `acdc -p` and saved in '
            f'"{environment.env_choices_path()}" (delete it there to be '
            'asked again).\n\nThank you for your patience!',
            [ISOLATED_ENV_CHOICE, MAIN_ENV_CHOICE],
            default=ISOLATED_ENV_CHOICE,
            extra={prompts.REMEMBER: True},
        )
        answer = self.prompt_func(prompt)
        if answer is not None and prompt.extra.get(prompts.REMEMBERED):
            environment.remember_env_choice(
                self.env_name,
                environment.MAIN_ENV if answer == MAIN_ENV_CHOICE
                else environment.ISOLATED_ENV
            )
        return answer

    def prepare(self) -> Optional[Tuple[list, list, Any]]:
        """Choose the environment and return `(init_params, segment_params, url)`
        (for a tracker `(init_params, track_params, url, requires_image)`).

        Returns None if the user cancelled (nothing is cached then, so the
        next call asks again).
        """
        if self.spec is not None:
            return self.spec

        backend_type = (
            'local' if self.use_model_env and self.env_name is not None
            else 'in_process'
        )
        with startup_timer(f'{self.model_name}: main environment metadata', self.log):
            installed_in_main = backend_type == 'local' and self.run_in_background(
                model_installed_in_main_env, self.env_name
            )
        if installed_in_main:
            answer = self._ask_environment()
            if answer is None:
                return None
            if answer == MAIN_ENV_CHOICE:
                backend_type = 'in_process'

        if backend_type == 'local':
            self.log(f'Resolving environment for {self.model_name}...')
            with startup_timer(f'{self.model_name}: environment resolution', self.log):
                env_python = self.run_in_background(
                    get_or_create_model_env, self.env_name
                )
            if env_python is None:
                raise RuntimeError(
                    f'No model environment found for {self.model_name}'
                )
            self.env_python = env_python
            backend = self._new_backend({})
            env_key = required_env_fingerprint(self.env_name)
            try:
                with startup_timer(
                    f'{self.model_name}: worker preparation and spec', self.log
                ):
                    spec = self.run_in_background(backend.prepare)
            except Exception:
                self._stop_backend(backend)
                raise
            self._prepared_backend = backend
            self._prepared_env_key = env_key
        else:
            self.log(f'Importing {self.model_name}...')
            importer = {
                'promptable': segm_models.import_promptable_segment_module,
                'tracker': segm_models.import_tracker_module,
            }.get(self.model_kind, segm_models.import_segment_module)
            self.acdcSegment = importer(self.model_name)
            if self.model_kind == 'tracker':
                init_params, segment_params = segm_models.getTrackerArgSpec(
                    self.acdcSegment
                )
            else:
                init_params, segment_params = segm_models.getModelArgSpec(
                    self.acdcSegment
                )
            url = getattr(self.acdcSegment, 'url_help', lambda: None)()
            spec = (init_params, segment_params, url)
            if self.model_kind == 'tracker':
                spec += (segm_models.isIntensityImgRequiredForTracker(
                    self.acdcSegment
                ),)

        self.backend_type = backend_type
        self.spec = tuple(spec)
        return self.spec

    def init_model(
            self, init_kwargs: Dict[str, Any], posData=None, replace=None,
            *, is_rgb: Optional[bool] = None,
        ):
        """Return a model instance; returns None if the user cancelled.

        In isolated mode, data the model needs from the client (e.g. an
        auxiliary segmentation) is loaded here from `posData` and sent to the
        worker. Running workers are reused instead of restarted:

        1. a worker that already has the same parameters (and data) is
           shared, so nothing is reloaded (never for trackers: a tracker may
           keep state between calls, so each call gets a new one);
        2. otherwise an unused worker (released, or `replace`) receives the
           new parameters with `POST /init` (the process and its imports are
           kept, only the model is re-created);
        3. otherwise a new worker is started.

        Every returned instance must be given back with `release` (or by
        passing it as `replace` to the next call) once it is not used anymore.

        Parameters
        ----------
        is_rgb : bool, optional
            Channel mode, including RGB stacks made from a second channel.
            When provided, overrides the init kwarg and becomes part of the
            reuse identity, so mutable channel state cannot leak between modes.
            Models without an `is_rgb` init parameter ignore it during init.
        replace : model, optional
            Instance (from a previous call) that the caller replaces with the
            new one. It is released after the new instance is ready, and its
            worker may be re-initialized for it. If this fails, `replace`
            stays usable.
        """
        if self.backend_type is None:
            raise RuntimeError(
                f'{self.model_name}: call prepare() before init_model().'
            )
        init_kwargs = dict(init_kwargs)
        if is_rgb is not None:
            init_kwargs['is_rgb'] = is_rgb
        if self.env_name is not None and not ensure_required_env(
            self.env_name, init_kwargs, prompt_func=self.prompt_func
        ):
            self.log(
                f'{self.model_name} cannot start without the required '
                'environment variables.'
            )
            self.cancel_preparation()
            return None

        if self.backend_type == 'in_process':
            if self.model_kind == 'tracker':
                return self.acdcSegment.tracker(**init_kwargs)
            if self.model_kind == 'promptable':
                return segm_models.init_prompt_segm_model(
                    self.acdcSegment, posData, init_kwargs
                )
            return segm_models.init_segm_model(self.acdcSegment, posData, init_kwargs)

        if self.model_kind == 'segmentation':
            segm_data = segm_models.resolve_segm_model_init_data(
                posData, init_kwargs
            )
            if segm_data is not None:
                init_kwargs['segm_data'] = segm_data
        key = _kwargs_key(init_kwargs)
        env_key = required_env_fingerprint(self.env_name)
        if self._prepared_backend is not None and (
            self._prepared_env_key != env_key
            or not self._prepared_backend.is_running()
        ):
            self.cancel_preparation()

        self._discard_dead_workers()
        worker = (
            None if self.model_kind == 'tracker'
            else self._find_worker(key=key, env_key=env_key)
        )
        if worker is None:
            worker = self._find_worker(
                idle=True, replace=replace, env_key=env_key
            )
            if worker is not None:
                self.log(f'Re-initializing {self.model_name} model...')
                # The key is updated only if the worker accepted the kwargs
                self.run_in_background(worker.backend.reinitialize, init_kwargs)
                worker.key = key
            else:
                worker = self._start_worker(init_kwargs, key, env_key)
        else:
            self.log(f'Reusing running {self.model_name} model.')
        worker.users += 1
        if replace is not None:
            self.release(replace)
        return worker.model

    def _new_backend(self, init_kwargs):
        backend_kwargs = dict(
            model_name=self.model_name,
            env_python=self.env_python,
            init_model_kwargs=init_kwargs,
        )
        if self.model_kind != 'segmentation':
            backend_kwargs['model_kind'] = self.model_kind
        if self.output_func is not None:
            backend_kwargs['output_func'] = self.output_func
        return LocalBackend(**backend_kwargs)

    def _start_worker(self, init_kwargs, key, env_key) -> '_Worker':
        backend = self._prepared_backend
        self._prepared_backend = None
        self._prepared_env_key = None
        if backend is None:
            self.log(
                f'Starting model server for {self.model_name} in '
                f'{self.env_python}...'
            )
            backend = self._new_backend(init_kwargs)
        else:
            self.log(f'Initializing prepared {self.model_name} worker...')
            backend.init_model_kwargs = init_kwargs
        # Models downloading large weights at initialization (e.g.,
        # micro-sam) can allow more time (`init_timeout` in
        # `cellacdc/model_environments.py`)
        start_args = ()
        init_timeout = load_model_env_config(self.env_name).get(
            'init_timeout'
        )
        if init_timeout is not None:
            start_args = (float(init_timeout),)
        try:
            with startup_timer(f'{self.model_name}: worker startup and init', self.log):
                model = self.run_in_background(backend.start, *start_args)
        except Exception:
            backend.stop()
            raise
        worker = _Worker(
            backend=backend, model=model, key=key, env_key=env_key
        )
        self._workers.append(worker)
        self._last_started = worker
        return worker

    def _find_worker(self, key=None, idle=False, replace=None, env_key=None):
        if key is not None:
            for worker in self._workers:
                if worker.key == key and worker.env_key == env_key:
                    return worker
            return None
        # Prefer the instance being replaced, then the most recently released
        for worker in self._workers:
            if replace is not None and worker.model is replace:
                if worker.users <= 1 and worker.env_key == env_key:
                    return worker
        idle_workers = [
            worker for worker in self._workers
            if worker.users == 0 and worker.env_key == env_key
        ]
        if not idle_workers:
            return None
        return max(idle_workers, key=lambda w: w.released_at)

    def _discard_dead_workers(self):
        for worker in list(self._workers):
            if not worker.backend.is_running():
                self.log(f'{self.model_name} worker is not running anymore.')
                self._workers.remove(worker)
                self._stop_backend(worker.backend)

    def is_model_running(self, model) -> bool:
        """Return whether an existing model instance is still usable."""
        if self.backend_type == 'in_process':
            return True
        self._discard_dead_workers()
        return any(worker.model is model for worker in self._workers)

    def forget_init_kwargs(self, model) -> None:
        """Mark `model` as no longer matching the init kwargs it was created
        with (e.g., a trained model was loaded into it with `load_model`).

        Its worker is then never reused by `init_model` as an already
        initialized model with those kwargs (it can still be re-initialized
        with `POST /init` once released). No-op in-process.
        """
        for worker in self._workers:
            if worker.model is model:
                worker.key = None

    def release(self, model) -> None:
        """Give back an instance from `init_model` (no-op in-process).

        The worker keeps running so it can be reused; at most
        `MAX_IDLE_WORKERS` unused workers are kept per model (they hold
        memory, also on the GPU).
        """
        for worker in self._workers:
            if worker.model is model:
                worker.users = max(worker.users - 1, 0)
                if worker.users == 0:
                    worker.released_at = next(_release_counter)
                break
        else:
            return
        idle_workers = sorted(
            (w for w in self._workers if w.users == 0),
            key=lambda w: w.released_at,
        )
        for worker in idle_workers[:-MAX_IDLE_WORKERS or None]:
            self._workers.remove(worker)
            self._stop_backend(worker.backend)

    def stop(self) -> None:
        """Stop all workers started by this execution."""
        self.cancel_preparation()
        workers, self._workers = self._workers, []
        self._last_started = None
        for worker in workers:
            self._stop_backend(worker.backend)

    def cancel_preparation(self) -> None:
        """Discard only the uninitialized worker, preserving active models/specs."""
        backend, self._prepared_backend = self._prepared_backend, None
        self._prepared_env_key = None
        if backend is not None:
            self._stop_backend(backend)

    def _stop_backend(self, backend) -> None:
        try:
            backend.stop()
        except Exception as err:
            self.log(f'Error stopping {self.model_name} worker: {err}')
