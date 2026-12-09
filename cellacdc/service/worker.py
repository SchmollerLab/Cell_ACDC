"""HTTP worker that serves one Cell-ACDC segmentation model.

This process runs *inside the model's environment* (e.g. `_acdc_cellpose_v3`).
It loads `cellacdc/models/<model>/acdcSegment.py` and lets the Cell-ACDC GUI
(or CLI) call the model over HTTP. The client side is
`cellacdc/service/client.py` (`ModelClient`, `LocalBackend`, `RemoteBackend`).

Started as::

    <model env python> -m cellacdc.service.worker --server --model <name> --port 8520

FastAPI in a nutshell
---------------------
* `app = FastAPI()` creates the web application. It does not listen on a port
  by itself; `uvicorn.run(app, ...)` in `main()` starts the actual HTTP server
  and keeps it running until the process is stopped.
* A decorator such as `@app.post("/segment")` registers the function below it
  as the handler for HTTP `POST` requests to `http://<host>:<port>/segment`.
  `@app.get` handles `GET` requests (reading), `@app.delete` `DELETE`
  requests. We never call these functions ourselves; FastAPI calls them when a
  request arrives.
* The function arguments describe what the request must contain. FastAPI reads
  and converts them automatically:

  - `image: UploadFile = File(...)`: an uploaded file (here: a `.npy` array).
    `File(...)` means required, `File(None)` means optional.
  - `params: UploadFile = File(...)`: the keyword arguments for the model,
    encoded by `payload.encode` (JSON plus binary data such as arrays and
    files). Arguments are always sent as files, never as text fields of the
    form, because Starlette limits text fields to 1 MiB.
  - `job_id: str` matching `{job_id}` in the path: taken from the URL, e.g.
    `/jobs/abc123` -> `job_id = "abc123"`.

  Files are sent by the client as a "multipart" request (like a web form with
  a file upload); parsing them requires `python-multipart`.
* The return value is sent back to the client:

  - a `dict` or a pydantic model (from `schema.py`) is sent as JSON.
    `response_model=...` in the decorator validates/documents its structure.
  - `Response(content=bytes, ...)` sends raw bytes (here: the labels as `.npy`,
    with `_ChunkedResponse`, which writes large bodies in chunks).
* `raise HTTPException(status_code, detail)` sends an error response. The
  client (`ModelClient._raise_for_status`) turns it into a `RuntimeError`
  that includes `detail` (we put the full traceback there). Status codes used:
  400 = bad request, 404 = not found, 426 = the client uses another protocol
  version (see `protocol.py`), 500 = error in the model, 503 = model not
  initialized yet.
* `async def` handlers can `await` (e.g. reading the uploaded file) without
  blocking the server; plain `def` handlers are run in a thread pool by
  FastAPI. Both behave the same from the client's point of view.
  Async handlers offload model initialization and inference to the thread
  pool, including waiting for the shared model lock, so other requests can
  still be served while a model operation is running.
* While the worker runs, `http://<host>:<port>/docs` shows an interactive page
  listing all endpoints (generated automatically by FastAPI).

Typical sequence of requests (what `LocalBackend.start` + `ModelClient` do)
-------------------------------------------------------------------------
1. `GET /health` repeatedly until the server answers (startup is done), then
   `GET /version` to check that client and worker use the same protocol.
2. Optionally `POST /init` (only with `--defer-init`, to send data such as an
   auxiliary segmentation that cannot be passed on the command line).
3. `GET /info` to learn the model's capabilities.
4. `POST /segment` (or `/segment3DT`, or the `/jobs/...` endpoints) for each
   image. Promptable models (`--model-kind promptable`) first receive their
   prompts with `POST /add_prompt`; models that learn from the prompts
   (e.g. ConvPaint brush strokes) are then trained with `POST /train`, and
   can be saved and loaded with `POST /save_model` and `POST /load_model`.
   Trackers (`--model-kind tracker`, `cellacdc/trackers/<name>/`) are
   called with `POST /track` (and `POST /validate_input`) instead.
5. `POST /shutdown` when done.
"""

import io
import json
import os
import signal
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, Optional

import numpy as np
from fastapi import (
    BackgroundTasks, Depends, FastAPI, File, Header, HTTPException, UploadFile,
)
from fastapi.responses import JSONResponse, Response
from fastapi.concurrency import run_in_threadpool

from cellacdc.service.schema import (
    HealthResponse, InfoResponse, Capabilities, JobStatusResponse,
    VersionResponse,
)
from cellacdc.service.protocol import (
    PROTOCOL_HEADER, PROTOCOL_VERSION, TRACKER_CENTROIDS_OUTPUT,
    TRACKER_TABLE_OUTPUTS,
)
from cellacdc.service import worker_output
from cellacdc._model_startup import startup_timer
from cellacdc.service.protocol import EXIT_WITH_PARENT_ENV

# Endpoints that clients of any protocol version may call: the version check
# itself, liveness, shutdown and FastAPI's documentation pages.
_UNVERSIONED_PATHS = frozenset((
    '/health', '/version', '/shutdown', '/docs', '/docs/oauth2-redirect',
    '/redoc', '/openapi.json',
))

# Background jobs (`/jobs/...`) run in these threads, so that the HTTP request
# that submits a job returns immediately with a job id.
_executor = ThreadPoolExecutor(max_workers=2)
# job_id -> {"status", "progress", "error", "result"}; kept in memory only.
# A completed job is removed when its result is fetched. Of the jobs nobody
# collects, only the newest `MAX_FINISHED_JOBS` finished ones are kept, so a
# long-running worker does not accumulate results.
_jobs: Dict[str, Dict[str, Any]] = {}
MAX_FINISHED_JOBS = 50
_FINISHED_STATUSES = ("completed", "failed", "cancelled")
# Job threads and request handlers both update `_jobs`. All reads and writes go
# through this lock, so that a cancellation cannot be overwritten by a
# concurrent "running"/"completed"/"failed" transition.
_jobs_lock = threading.Lock()

# Maximum size of one write of a binary response body to the socket (see
# `_ChunkedResponse`). Must be smaller than 4 GiB and much larger than
# asyncio's write buffer limit (64 KiB)
RESPONSE_CHUNK_SIZE = 64 * 1024 * 1024


class _ChunkedResponse(Response):
    """Binary response whose body is written to the socket in chunks of at
    most `RESPONSE_CHUNK_SIZE` bytes.

    The response is the same as with `Response` (including `body` and the
    `Content-Length` header), only the way the body is sent changes. On
    Windows, uvicorn's asyncio event loop (`ProactorEventLoop`) sends each
    body message with one `WSASend` call, which fails for more than
    4 GiB - 1 bytes ("ValueError: buffer too large" in the worker,
    "IncompleteRead" in the client). This happened, for example, with the
    (1153, 358, 1822, 3) uint16 stack (4.2 GiB) returned by cellpose's
    `second_ch_img_to_stack`.
    """
    media_type = 'application/octet-stream'

    async def __call__(self, scope, receive, send):
        await send({
            'type': 'http.response.start',
            'status': self.status_code,
            'headers': self.raw_headers,
        })
        body = memoryview(self.body)
        chunk_size = RESPONSE_CHUNK_SIZE
        # Each chunk is much larger than asyncio's write buffer limit (64 KiB),
        # so the transport pauses uvicorn after every chunk and uvicorn waits
        # until it has been sent before writing the next one: chunks are never
        # merged into one larger write. An empty body is sent as one empty
        # message
        for start in range(0, len(body), chunk_size) or [0]:
            end = start + chunk_size
            await send({
                'type': 'http.response.body',
                'body': bytes(body[start:end]),
                'more_body': end < len(body),
            })
        if self.background is not None:
            await self.background()


def _npy_response(arr) -> _ChunkedResponse:
    """Send `arr` to the client as `.npy` bytes (read with `np.load`)."""
    buf = io.BytesIO()
    np.save(buf, arr)
    return _ChunkedResponse(content=buf.getvalue())


def _prune_finished_jobs():
    """Drop the oldest finished jobs beyond `MAX_FINISHED_JOBS`.

    Call with `_jobs_lock` held. Dicts keep insertion order, so the first
    entries are the oldest submissions.
    """
    finished = [
        job_id for job_id, job in _jobs.items()
        if job["status"] in _FINISHED_STATUSES
    ]
    for job_id in finished[:max(0, len(finished) - MAX_FINISHED_JOBS)]:
        del _jobs[job_id]


def _transition_job(job_id: str, status: str, **fields) -> bool:
    """Set the job's status (and `fields`) unless it was cancelled.

    Returns False (and changes nothing) if the job was cancelled (or already
    removed).
    """
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None or job["status"] == "cancelled":
            return False
        job["status"] = status
        job.update(fields)
        if status in _FINISHED_STATUSES:
            _prune_finished_jobs()
        return True

def _check_gpu() -> bool:
    try:
        import torch
        if torch.cuda.is_available():
            return True
    except Exception:
        pass
    try:
        import tensorflow as tf
        if tf.config.list_physical_devices('GPU'):
            return True
    except Exception:
        pass
    return False

def _filter_kwargs(func, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Drop kwargs the model method doesn't accept (e.g. frame_i, start_z_slice)."""
    import inspect
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}

def _json_safe(value):
    """Convert a model method's return value to JSON types (e.g. numpy
    scalars to Python numbers). Unknown objects become strings."""
    def default(obj):
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return str(obj)

    return json.loads(json.dumps(value, default=default))

async def _read_kwargs(upload) -> Dict[str, Any]:
    """Decode the model arguments sent as a file part (see `payload.encode`)."""
    from cellacdc.service import payload

    return payload.decode(await upload.read())

def _materialize_files(kwargs: Dict[str, Any], stack) -> Dict[str, Any]:
    """Replace uploaded files (`payload.ModelFile`) in `kwargs` by the paths
    of temporary copies, which are deleted when the `ExitStack` `stack` is
    closed. Returns a new dict."""
    import tempfile
    from cellacdc.service.payload import ModelFile

    kwargs = dict(kwargs)
    for key, value in kwargs.items():
        if not isinstance(value, ModelFile):
            continue
        directory = stack.enter_context(
            tempfile.TemporaryDirectory(prefix='cellacdc-model-')
        )
        path = os.path.join(directory, value.name)
        with open(path, 'wb') as stream:
            stream.write(value.data)
        kwargs[key] = path
    return kwargs


class _EmbeddingPosData:
    """SAM position data, accepting a z-map or one embedding at explicit ``z``."""

    def __init__(self, model, frame_i, embeddings, *, z=None):
        self.model = model
        self.frame_i = frame_i
        if z is not None:
            embeddings = {z: embeddings}
        self.sam_embeddings = {frame_i: embeddings}

    def getSamEmbeddings(self, frame_i=0, z=0):
        embedding = self.sam_embeddings.get(frame_i, {}).get(z)
        if embedding is None:
            return None
        return dict(embedding)

    def storeSamEmbeddings(self, sam_model, frame_i=0, z=0):
        from cellacdc import sam_embeddings
        predictor = getattr(sam_model.model, 'predictor', sam_model.model)
        embedding = sam_embeddings.from_predictor(predictor)
        self.sam_embeddings.setdefault(frame_i, {})[z] = embedding

    @property
    def frame_embeddings(self):
        return self.sam_embeddings.get(self.frame_i, {})

def instantiate_model(acdcSegment, init_kwargs: Dict[str, Any]):
    """Create `acdcSegment.Model` from decoded init kwargs.

    The worker may run on another machine, so it never receives client file
    paths: the client loads files itself and sends the data (`segm_data`,
    `input_points_df`), and uploads every argument that is the path of a file
    on its disk (see `payload.encode`). Uploaded files are stored in temporary
    directories until the model is released. Path-typed arguments that were
    not uploaded (files missing on the client, folders, or bare file names
    without a folder, see `payload.is_file_path`) are rejected with an
    error.
    Models whose `__init__` has a required positional argument receive the
    auxiliary segmentation as that argument.
    """
    from contextlib import ExitStack
    import inspect
    import weakref
    from cellacdc.myutils import model_modules
    from cellacdc.service.payload import ModelFile

    init_kwargs = dict(init_kwargs)
    init_params, _ = model_modules.getModelArgSpec(acdcSegment)
    path_params = {
        param.name: model_modules._serialize_model_param_type(param.type)['kind']
        for param in init_params
    }
    uploaded = {
        key for key, value in init_kwargs.items()
        if isinstance(value, ModelFile)
    }
    unsupported_paths = {
        key for key in (set(path_params) & set(init_kwargs)) - uploaded
        if path_params[key] in ('path', 'csv_path', 'folder')
        if init_kwargs[key] is not None and not (
            isinstance(init_kwargs[key], str)
            and init_kwargs[key] in ('', 'None')
        )
    }
    if unsupported_paths:
        paths = {key: init_kwargs[key] for key in sorted(unsupported_paths)}
        raise ValueError(
            f'Init kwargs {sorted(unsupported_paths)} reference client paths '
            f'that were not uploaded: {paths}. The client uploads only '
            'existing files given as absolute paths or with a folder (not '
            'folders or bare file names), and the worker cannot access '
            'client-side paths.'
        )
    # Empty selections ('' / 'None') mean "no file" and carry no client path
    for key in ('segm_endname', 'input_points_path'):
        if init_kwargs.get(key) in (None, '', 'None'):
            init_kwargs.pop(key, None)
    unresolved = (
        {'segm_endname', 'input_points_path'} & set(init_kwargs)
    ) - uploaded
    if unresolved:
        raise ValueError(
            f'Init kwargs {sorted(unresolved)} reference client files. The '
            'client must send the data instead (see '
            'resolve_segm_model_init_data in myutils/segm_models.py).'
        )
    segm_data = init_kwargs.pop('segm_data', None)
    args = inspect.getfullargspec(acdcSegment.Model.__init__).args
    if 'is_rgb' not in args:
        init_kwargs.pop('is_rgb', None)
    with ExitStack() as files:
        init_kwargs = _materialize_files(init_kwargs, files)
        if model_modules.model_init_requires_segm_data(acdcSegment):
            if segm_data is None:
                raise ValueError(
                    'This model requires an auxiliary segmentation (segm_data), '
                    'but none was sent.'
                )
            model = acdcSegment.Model(segm_data, **init_kwargs)
        else:
            model = acdcSegment.Model(**init_kwargs)
        if uploaded:
            model._acdc_uploaded_files_cleanup = weakref.finalize(
                model, files.pop_all().close
            )
        return model

def instantiate_tracker(tracker_module, init_kwargs: Dict[str, Any]):
    """Create `tracker_module.tracker` from decoded init kwargs. Uploaded
    files are passed as paths of temporary copies, kept until the tracker
    is released (as in `instantiate_model`)."""
    from contextlib import ExitStack
    import weakref

    with ExitStack() as files:
        tracker = tracker_module.tracker(
            **_materialize_files(init_kwargs, files)
        )
        tracker._acdc_uploaded_files_cleanup = weakref.finalize(
            tracker, files.pop_all().close
        )
        return tracker


def _tracker_outputs(tracker) -> Dict[str, Any]:
    """The outputs of the tracker's last `track` call, JSON-ready (decoded
    by `client.TrackerClient`; centroids as lists of tuples)."""
    # An output set to None is not sent (the client would have it)
    outputs = {
        name: [df.to_json(orient='table') for df in getattr(tracker, name)]
        for name in TRACKER_TABLE_OUTPUTS
        if getattr(tracker, name, None) is not None
    }
    if getattr(tracker, TRACKER_CENTROIDS_OUTPUT, None) is not None:
        outputs[TRACKER_CENTROIDS_OUTPUT] = {
            frame_i: [tuple(centroid) for centroid in centroids]
            for frame_i, centroids in getattr(
                tracker, TRACKER_CENTROIDS_OUTPUT
            ).items()
        }
    return outputs


def create_app(
        model_name: str,
        init_kwargs: Optional[Dict[str, Any]] = None,
        defer_init: bool = False,
        model_kind: str = 'segmentation',
    ) -> FastAPI:
    """Build the FastAPI application for `model_name`.

    The model module is imported once here (so import errors stop the worker
    at startup, with a clear traceback in its output). All endpoint functions
    below are defined inside this function, so they can use `acdcSegment`,
    `state` and `model_name` from here (closures).

    Parameters
    ----------
    model_name : str
        Folder name in `cellacdc/models` (`cellacdc/promptable_models` with
        `model_kind='promptable'`, `cellacdc/trackers` with
        `model_kind='tracker'`).
    init_kwargs : dict, optional
        Keyword arguments for `acdcSegment.Model` (JSON values only).
    defer_init : bool
        If True, do not create the model now: the client sends the init
        kwargs (possibly including arrays or model files) with `POST /init`.
    model_kind : {'segmentation', 'promptable', 'tracker'}
        A tracker module's `tracker` class takes the place of
        `acdcSegment.Model`, and `/track` that of `/segment`.
    """
    with startup_timer(f"{model_name}: worker runtime imports"):
        from cellacdc.myutils import model_modules
        from cellacdc.service import payload

    is_tracker = model_kind == 'tracker'
    importer = {
        'promptable': model_modules.import_promptable_segment_module,
        'tracker': model_modules.import_tracker_module,
    }.get(model_kind, model_modules.import_segment_module)
    with startup_timer(f"{model_name}: worker model module import"):
        acdcSegment = importer(model_name)
    # Mutable holder, so `/init` can replace the model for all endpoints
    state = {'model': None}
    model_lock = threading.Lock()

    def initialize_model(kwargs):
        instantiate = instantiate_tracker if is_tracker else instantiate_model
        with model_lock:
            with startup_timer(f"{model_name}: worker model construction"):
                state['model'] = instantiate(acdcSegment, kwargs)

    if not defer_init:
        initialize_model(init_kwargs or {})

    with startup_timer(f"{model_name}: worker model argument inspection"):
        if is_tracker:
            init_params, segment_params = model_modules.getTrackerArgSpec(
                acdcSegment
            )
        else:
            init_params, segment_params = model_modules.getModelArgSpec(
                acdcSegment
            )

    def serialize_params(params):
        return [
            [
                param.name,
                json.loads(json.dumps(param.default, default=str)),
                model_modules._serialize_model_param_type(param.type),
                param.desc,
                param.docstring,
            ]
            for param in params
        ]

    def call_model_method(method_name, *args, **kwargs):
        with model_lock:
            current_model = state['model']
            if current_model is None:
                raise HTTPException(
                    status_code=503,
                    detail='Model is not initialized yet. POST /init first.'
                )
            method = getattr(current_model, method_name)
            return method(*args, **_filter_kwargs(method, kwargs))

    def call_model_method_with_files(method_name, *args, **kwargs):
        """`call_model_method`, with uploaded files (`payload.ModelFile`)
        passed as paths of temporary copies, deleted after the call."""
        from contextlib import ExitStack

        with ExitStack() as files:
            return call_model_method(
                method_name, *args, **_materialize_files(kwargs, files)
            )

    class _ModelProxy:
        """Stands in for the model in the endpoints below.

        `model.segment(...)` is forwarded to the current `state['model']`, or
        answers with HTTP 503 if `/init` has not been called yet.
        """
        def __getattr__(self, name):
            if state['model'] is None:
                raise HTTPException(
                    status_code=503,
                    detail='Model is not initialized yet. POST /init first.'
                )
            return getattr(state['model'], name)

    model = _ModelProxy()

    def protocol_header(
            protocol: Optional[str] = Header(
                str(PROTOCOL_VERSION), alias=PROTOCOL_HEADER
            ),
        ):
        """Declares the protocol header in the OpenAPI schema, so that the
        `/docs` page sends it (pre-filled). The check itself is done by the
        `check_protocol_version` middleware on the raw request headers."""

    # Title/description/version only appear on the automatic /docs page
    app = FastAPI(
        title=f"Cell-ACDC {model_name} Worker",
        description="Worker service serving Cell-ACDC segmentation models.",
        version="1.0.0",
        dependencies=[Depends(protocol_header)],
    )

    @app.middleware("http")
    async def check_protocol_version(request, call_next):
        """Reject requests from clients with another protocol version.

        Runs before every endpoint. Clients send their version in the
        `PROTOCOL_HEADER` header (see `protocol.py`); clients with protocol 1
        send none. `_UNVERSIONED_PATHS` are answered for every client, so
        that it can check the version (`/version`) and stop the worker.
        """
        sent = request.headers.get(PROTOCOL_HEADER)
        if (
            request.url.path not in _UNVERSIONED_PATHS
            and sent != str(PROTOCOL_VERSION)
        ):
            import cellacdc
            client = (
                f"The client uses model worker protocol {sent}"
                if sent is not None else
                f"The request has no {PROTOCOL_HEADER} header (Cell-ACDC "
                "clients before protocol 2 do not send it)"
            )
            return JSONResponse(status_code=426, content={"detail": (
                f"{client}, but this worker (Cell-ACDC {cellacdc.__version__})"
                f" uses protocol {PROTOCOL_VERSION}. Use the same Cell-ACDC "
                "version for the client and the model environment."
            )})
        return await call_next(request)

    # ---------------------------------------------------------------- setup

    @app.get("/version", response_model=VersionResponse)
    def version():
        """Protocol and Cell-ACDC version of this worker (see `protocol.py`).

        Read by the client before it uses the worker. Answered for clients of
        any protocol version.
        """
        import cellacdc
        return VersionResponse(
            protocol_version=PROTOCOL_VERSION,
            cellacdc_version=str(cellacdc.__version__),
        )

    @app.post("/init")
    async def init(kwargs: UploadFile = File(...)):
        """Create (or re-create) the model from data sent by the client.

        Request (multipart form, see `client.post_init`):
            kwargs: the init kwargs encoded by `payload.encode`: arrays
                    (e.g. `segm_data`), DataFrames (e.g. `input_points_df`)
                    and uploaded files (e.g. a custom model's weights).
        Response: `{"status": "initialized"}` or HTTP 500 with the traceback.
        """
        try:
            decoded = await _read_kwargs(kwargs)
            await run_in_threadpool(initialize_model, decoded)
            return {"status": "initialized"}
        except Exception:
            import traceback
            raise HTTPException(status_code=500, detail=traceback.format_exc())

    @app.get("/health", response_model=HealthResponse)
    def health():
        """Liveness check: answers as soon as the server is running.

        `LocalBackend.start` polls this until it succeeds (or the process
        exits / the timeout expires). It does not require an initialized model.
        Response (JSON): `{"status": "ok", "model": "<model_name>"}`.
        """
        return HealthResponse(status="ok", model=model_name)

    @app.get("/spec")
    def spec():
        """Return model argument specs without requiring model initialization.

        For a tracker, `segment_params` are the parameters of its `track`
        method and `requires_image` tells whether `track` needs the
        intensity image.
        """
        data = {
            "init_params": serialize_params(init_params),
            "segment_params": serialize_params(segment_params),
            "url": getattr(acdcSegment, "url_help", lambda: None)(),
        }
        if is_tracker:
            data["requires_image"] = (
                model_modules.isIntensityImgRequiredForTracker(acdcSegment)
            )
        return data

    @app.get("/info", response_model=InfoResponse)
    def info():
        """Describe the loaded model (read by `ModelClient` when connecting).

        Response (JSON, see `schema.InfoResponse`): name, version, whether a
        GPU is available, which optional methods the model implements
        (`segment3DT`, `second_ch_img_to_stack`, `predictCcaState`, `train`),
        and the prompt types of promptable models (default `['point']`).
        HTTP 503 before `/init`.
        """
        with model_lock:
            model = state['model']
            if model is None:
                raise HTTPException(
                    status_code=503,
                    detail='Model is not initialized yet. POST /init first.'
                )
            has_segment3DT = hasattr(model, "segment3DT")
            has_second_ch = hasattr(model, "second_ch_img_to_stack")
            saved_model_ext = getattr(model, "saved_model_ext", None)
            can_save_load = bool(
                saved_model_ext
                and hasattr(model, "save_model")
                and hasattr(model, "load_model")
            )
            return InfoResponse(
                name=model_name,
                version=getattr(model, "version", "1.0.0"),
                gpu=_check_gpu(),
                capabilities=Capabilities(
                    segment=True,
                    segment3DT=has_segment3DT,
                    second_ch_img_to_stack=has_second_ch,
                    predictCcaState=hasattr(model, "predictCcaState"),
                    train=hasattr(model, "train"),
                    save_load=can_save_load,
                ),
                prompt_types=list(
                    getattr(model, "prompt_types", ("point",))
                ),
                saved_model_ext=saved_model_ext if can_save_load else None,
            )

    # ---------------------------------------------------- direct segmentation
    # The request waits until the result is ready (used by the GUI/CLI).

    @app.post("/segment")
    async def segment(
            image: UploadFile = File(...), params: UploadFile = File(...),
            embeddings: Optional[UploadFile] = File(None),
        ):
        """Run `model.segment(image, **params)` and return the labels.

        Request (multipart form, see `ModelClient.segment`):
            image:  the image saved with `np.save` (`.npy` bytes).
            params: the segment kwargs (e.g. `frame_i`, or the promptable
                    model's existing labels `lab`) encoded by
                    `payload.encode`. Kwargs the model's `segment` does not
                    accept are dropped.
            embeddings: optional SAM embeddings from the client-side position
                    data, encoded by `payload.encode_value_body`. Sent for
                    every SAM embedding operation (possibly empty).
        Response: the labels as `.npy` bytes, or HTTP 500 with the traceback.
                  SAM embedding operations return a safe payload containing
                  both labels and updated embeddings in the body (see
                  `payload.encode_value_body`), not in response headers.
        """
        try:
            p = await _read_kwargs(params)
            # Read the uploaded bytes and turn them back into a numpy array
            content = await image.read()
            arr = np.load(io.BytesIO(content))
            embedding_pos_data = None
            if embeddings is not None:
                frame_i = p.get('frame_i')
                frame_embeddings = payload.decode_value_body(
                    await embeddings.read()
                )
                embedding_pos_data = _EmbeddingPosData(
                    model, frame_i, frame_embeddings,
                    z=(
                        p.get('start_z_slice', 0)
                        if any(
                            key in frame_embeddings for key in ('features', '_features')
                        ) else None
                    ),
                )
                p['posData'] = embedding_pos_data
            out = await run_in_threadpool(
                call_model_method_with_files, "segment", arr, **p
            )
            if embedding_pos_data is not None:
                result_data = payload.encode_value_body({
                    'labels': out,
                    'embeddings': embedding_pos_data.frame_embeddings,
                })
                return _ChunkedResponse(content=result_data)
            # Send the result back the same way: as `.npy` bytes
            return _npy_response(out)
        except Exception as e:
            import traceback
            raise HTTPException(status_code=500, detail=traceback.format_exc())

    @app.post('/add_prompt')
    async def add_prompt(kwargs: UploadFile = File(...)):
        """Update a promptable model with one prompt (`kwargs` encoded by
        `payload.encode`, see `ModelClient.add_prompt`)."""
        if not hasattr(model, 'add_prompt'):
            raise HTTPException(
                status_code=400,
                detail=f'Model {model_name} does not support add_prompt',
            )
        try:
            decoded = await _read_kwargs(kwargs)
            await run_in_threadpool(
                call_model_method_with_files, 'add_prompt', **decoded
            )
            return {'status': 'ok'}
        except Exception:
            import traceback
            raise HTTPException(status_code=500, detail=traceback.format_exc())

    @app.post('/train')
    async def train(kwargs: UploadFile = File(...)):
        """Train a promptable model on the prompts added with `/add_prompt`
        (e.g. ConvPaint on brush strokes).

        Request (multipart form, see `ModelClient.train`): same as
        `/add_prompt` (`kwargs` encoded by `payload.encode`).
        Response (JSON): `{"status": "ok", "result": <model.train() return
        value converted to JSON, or None>}`. HTTP 400 if the model has no
        `train` method, 500 with the traceback on errors.
        """
        if not hasattr(model, 'train'):
            raise HTTPException(
                status_code=400,
                detail=f'Model {model_name} does not support train',
            )
        try:
            decoded = await _read_kwargs(kwargs)
            result = await run_in_threadpool(
                call_model_method_with_files, 'train', **decoded
            )
            return {'status': 'ok', 'result': _json_safe(result)}
        except Exception:
            import traceback
            raise HTTPException(status_code=500, detail=traceback.format_exc())

    async def _call_save_load_method(method_name, kwargs):
        if not getattr(model, 'saved_model_ext', None) or not hasattr(
                model, method_name
            ):
            raise HTTPException(
                status_code=400,
                detail=(
                    f'Model {model_name} does not support saving and '
                    'loading trained models'
                ),
            )
        try:
            decoded = await _read_kwargs(kwargs)
            result = await run_in_threadpool(
                call_model_method_with_files, method_name, **decoded
            )
            return {'status': 'ok', 'result': _json_safe(result)}
        except Exception:
            import traceback
            raise HTTPException(status_code=500, detail=traceback.format_exc())

    @app.post('/save_model')
    async def save_model(kwargs: UploadFile = File(...)):
        """Save the trained promptable model (e.g. ConvPaint) to a file.

        Request (multipart form, see `ModelClient.save_model`): `kwargs`
        encoded by `payload.encode` with the `filepath` as text, never
        uploaded (the worker runs on the same machine as the client and
        writes the file there).
        Response (JSON): `{"status": "ok", "result": <path of the saved
        file>}`. HTTP 400 if the model cannot be saved, 500 with the
        traceback on errors (e.g. the model is not trained).
        """
        return await _call_save_load_method('save_model', kwargs)

    @app.post('/load_model')
    async def load_model(kwargs: UploadFile = File(...)):
        """Replace the promptable model with a trained model loaded from a
        file (saved with `/save_model` or e.g. with napari-convpaint).

        Request (multipart form, see `ModelClient.load_model`): `kwargs`
        encoded by `payload.encode`, with the `filepath` uploaded (the model
        receives the path of a temporary copy, deleted after the call); a
        missing file is sent as its path, so the model reports it.
        Response (JSON): `{"status": "ok", "result": <model.load_model()
        return value converted to JSON>}`. HTTP 400 if the model cannot load
        trained models, 500 with the traceback on errors.
        """
        return await _call_save_load_method('load_model', kwargs)

    @app.post("/segment3DT")
    async def segment3DT(
            image: UploadFile = File(...), params: UploadFile = File(...),
        ):
        """Like `/segment`, but for a whole time-lapse via `model.segment3DT`.

        With `worker_output.RELAY_KWARG` in the kwargs, the model gets
        `signals` whose emits are printed as marker lines, followed by the
        end marker (see `worker_output`).

        HTTP 400 if the model has no `segment3DT` method.
        """
        if not hasattr(model, "segment3DT"):
            raise HTTPException(
                status_code=400,
                detail=f"Model {model_name} does not support segment3DT"
            )
        try:
            p = await _read_kwargs(params)
            content = await image.read()
            arr = np.load(io.BytesIO(content))
            inner_pbar_available = p.pop(worker_output.RELAY_KWARG, None)
            if inner_pbar_available is not None:
                p['signals'] = (
                    worker_output.WorkerSignals(), inner_pbar_available
                )
            try:
                out = await run_in_threadpool(
                    call_model_method_with_files, "segment3DT", arr, **p
                )
            finally:
                if inner_pbar_available is not None:
                    worker_output.print_end_marker()
            return _npy_response(out)
        except Exception as e:
            import traceback
            raise HTTPException(status_code=500, detail=traceback.format_exc())

    @app.post("/second_ch_img_to_stack")
    async def second_ch_img_to_stack(
            first: UploadFile = File(...), second: UploadFile = File(...)
        ):
        """Combine two channels with the model's own `second_ch_img_to_stack`.

        Each model stacks the channels differently (e.g. RGB for Cellpose,
        a two-channel float stack for InstanSeg), so the client must not
        reimplement it.

        Request (multipart form, see `ModelClient.second_ch_img_to_stack`):
            first, second: the two channel images as `.npy` bytes.
        Response: the stacked image as `.npy` bytes. HTTP 400 if the model has
        no `second_ch_img_to_stack` method, 500 with the traceback on errors.
        """
        if not hasattr(model, "second_ch_img_to_stack"):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Model {model_name} does not support "
                    "second_ch_img_to_stack"
                )
            )
        try:
            first_arr = np.load(io.BytesIO(await first.read()))
            second_arr = np.load(io.BytesIO(await second.read()))
            out = await run_in_threadpool(
                call_model_method, "second_ch_img_to_stack", first_arr, second_arr
            )
            return _npy_response(out)
        except Exception:
            import traceback
            raise HTTPException(status_code=500, detail=traceback.format_exc())

    @app.post("/predictCcaState")
    async def predictCcaState(
            image: UploadFile = File(...),
            precomputed_lab: UploadFile = File(...),
        ):
        """Run `model.predictCcaState(image, precomputed_lab)` (YeastMate).

        Request (multipart form, see `ModelClient.predictCcaState`):
            image, precomputed_lab: `.npy` bytes.
        Response (JSON): `{"cca_df": <DataFrame as JSON, orient="table">}`
        (`table` keeps the index name and dtypes). HTTP 400 if the model has
        no `predictCcaState` method, 500 with the traceback on errors.
        """
        if not hasattr(model, "predictCcaState"):
            raise HTTPException(
                status_code=400,
                detail=f"Model {model_name} does not support predictCcaState"
            )
        try:
            img = np.load(io.BytesIO(await image.read()))
            lab = np.load(io.BytesIO(await precomputed_lab.read()))
            cca_df = await run_in_threadpool(
                call_model_method, "predictCcaState", img, lab
            )
            return {"cca_df": cca_df.to_json(orient="table")}
        except Exception:
            import traceback
            raise HTTPException(status_code=500, detail=traceback.format_exc())

    # -------------------------------------------------------------- trackers

    def call_tracker(segm_video, kwargs, intensity_img):
        from cellacdc.core import segmentation as core_segmentation

        with model_lock:
            tracker = state['model']
            if tracker is None:
                raise HTTPException(
                    status_code=503,
                    detail='Model is not initialized yet. POST /init first.'
                )
            # Normally a new tracker (`ModelExecution.init_model`), but one
            # called again directly would keep the outputs of its previous
            # call: trackers set some of them only on some calls (e.g.
            # Trackastra's `cca_dfs`)
            for name in (*TRACKER_TABLE_OUTPUTS, TRACKER_CENTROIDS_OUTPUT):
                vars(tracker).pop(name, None)
            # Tries the call variants (with/without the intensity image and
            # `signals`) as for an in-process tracker
            tracked_video = core_segmentation.tracker_track(
                segm_video, tracker, kwargs, intensity_img=intensity_img
            )
            return tracked_video, _tracker_outputs(tracker)

    @app.post("/track")
    async def track(
            image: UploadFile = File(...), params: UploadFile = File(...),
        ):
        """Run the tracker's `track` on a segmentation video (trackers only).

        Request (multipart form, see `TrackerClient.track`):
            image:  the segmentation video as `.npy` bytes.
            params: the track kwargs encoded by `payload.encode` (paths,
                    e.g. `export_to`, as text: the local worker writes them),
                    with the intensity image as `intensity_img` (optional) and
                    `worker_output.RELAY_KWARG` (`describe_signals` of the
                    caller's signals, see `worker_output.WorkerSignals`) to
                    relay the progress.
        Response: `payload.encode_value_body` of `{"tracked_video": array,
        <name>: <output>}` with the outputs of `_tracker_outputs`. HTTP 400
        for a model that is not a tracker, 500 with the traceback on errors.
        """
        if not is_tracker:
            raise HTTPException(
                status_code=400, detail=f"{model_name} is not a tracker"
            )
        try:
            p = await _read_kwargs(params)
            segm_video = np.load(io.BytesIO(await image.read()))
            intensity_img = p.pop('intensity_img', None)
            caller_signals = p.pop(worker_output.RELAY_KWARG, None)
            if caller_signals is not None:
                p['signals'] = worker_output.WorkerSignals(
                    caller_signals['names'], **caller_signals['values']
                )
            try:
                tracked_video, outputs = await run_in_threadpool(
                    call_tracker, segm_video, p, intensity_img
                )
            finally:
                if caller_signals is not None:
                    worker_output.print_end_marker()
            return _ChunkedResponse(content=payload.encode_value_body(
                {'tracked_video': tracked_video, **outputs}
            ))
        except Exception:
            import traceback
            raise HTTPException(status_code=500, detail=traceback.format_exc())

    @app.post("/validate_input")
    async def validate_input(image: UploadFile = File(...)):
        """Run the tracker's `validate_input` on a segmentation video (`.npy`
        bytes). Response (JSON): `{"warning": <text or None>}`, None also for
        trackers without `validate_input`."""
        if not is_tracker:
            raise HTTPException(
                status_code=400, detail=f"{model_name} is not a tracker"
            )
        if not hasattr(model, 'validate_input'):
            return {'warning': None}
        try:
            segm_video = np.load(io.BytesIO(await image.read()))
            warning = await run_in_threadpool(
                call_model_method, 'validate_input', segm_video
            )
            return {'warning': warning}
        except Exception:
            import traceback
            raise HTTPException(status_code=500, detail=traceback.format_exc())

    # ------------------------------------------------------- background jobs
    # Alternative to `/segment` for long runs: submit the image, get a job id
    # immediately, then poll the status and fetch the result when completed.
    # Useful for remote servers, where one long HTTP request may time out.

    def _run_job(job_id: str, arr: np.ndarray, params: dict, is_3dt: bool):
        """Runs in an `_executor` thread (not an endpoint).

        A job cancelled while pending is not started; a job cancelled while
        running keeps the status `cancelled` and its result is discarded.
        """
        if not _transition_job(job_id, "running", progress=0.1):
            return
        try:
            out = call_model_method_with_files(
                "segment3DT" if is_3dt else "segment", arr, **params
            )
        except Exception:
            import traceback
            _transition_job(job_id, "failed", error=traceback.format_exc())
            return
        _transition_job(job_id, "completed", result=out, progress=1.0)

    @app.post("/jobs/segment")
    async def submit_job(
            image: UploadFile = File(...), params: UploadFile = File(...),
        ):
        """Start segmenting in the background (same request as `/segment`).

        Response (JSON): `{"job_id": "<id>"}`, returned immediately.
        """
        job_id = uuid.uuid4().hex
        try:
            p = await _read_kwargs(params)
            content = await image.read()
            arr = np.load(io.BytesIO(content))
        except Exception:
            import traceback
            raise HTTPException(status_code=500, detail=traceback.format_exc())
        new_job = {
            "status": "pending",
            "progress": 0.0,
            "error": None,
            "result": None
        }
        with _jobs_lock:
            _jobs[job_id] = new_job
        _executor.submit(_run_job, job_id, arr, p, False)
        return {"job_id": job_id}

    @app.get("/jobs/{job_id}", response_model=JobStatusResponse)
    def get_job_status(job_id: str):
        """`GET /jobs/<id>`: status (pending/running/completed/failed/
        cancelled), progress (0-1) and the traceback if it failed."""
        with _jobs_lock:
            if job_id not in _jobs:
                raise HTTPException(status_code=404, detail="Job not found")
            job = dict(_jobs[job_id])
        return JobStatusResponse(
            job_id=job_id,
            status=job["status"],
            progress=job["progress"],
            error=job.get("error")
        )

    @app.get("/jobs/{job_id}/result")
    def get_job_result(job_id: str):
        """`GET /jobs/<id>/result`: the labels as `.npy` bytes once completed
        (HTTP 400 before that).

        The result can be fetched only once: afterwards the job is removed
        (a later request answers 404), so its array is freed.
        """
        with _jobs_lock:
            if job_id not in _jobs:
                raise HTTPException(status_code=404, detail="Job not found")
            job = _jobs[job_id]
            if job["status"] != "completed":
                raise HTTPException(
                    status_code=400, 
                    detail=f"Job status is {job['status']}, result not ready"
                )
            out = _jobs.pop(job_id)["result"]
        return _npy_response(out)

    @app.delete("/jobs/{job_id}")
    def cancel_job(job_id: str):
        """`DELETE /jobs/<id>`: cancel a pending/running job, or delete a
        finished one.

        A pending job is never started. A running computation is not
        interrupted, but its result is discarded and the status stays
        `cancelled`. A finished (completed, failed or cancelled) job is
        removed together with its result.

        Response (JSON): `{"job_id", "status", "deleted"}`, where `status` is
        the job's status at the time of the request.
        """
        with _jobs_lock:
            if job_id not in _jobs:
                raise HTTPException(status_code=404, detail="Job not found")
            job = _jobs[job_id]
            if job["status"] in _FINISHED_STATUSES:
                del _jobs[job_id]
                return {
                    "job_id": job_id, "status": job["status"], "deleted": True
                }
            job["status"] = "cancelled"
            job["result"] = None
            _prune_finished_jobs()
        return {"job_id": job_id, "status": "cancelled", "deleted": False}

    # ------------------------------------------------------------- shutdown

    @app.post("/shutdown")
    def shutdown(background_tasks: BackgroundTasks):
        """Stop the worker process (called by `LocalBackend.stop`).

        `BackgroundTasks` runs `_kill` *after* the response has been sent, so
        the client still receives `{"status": "shutting down"}`.
        """
        with model_lock:
            cleanup = getattr(state['model'], '_acdc_uploaded_files_cleanup', None)
            if cleanup is not None:
                cleanup()
            state['model'] = None

        def _kill():
            import time
            time.sleep(0.5)
            os.kill(os.getpid(), signal.SIGTERM)
        background_tasks.add_task(_kill)
        return {"status": "shutting down"}

    return app

def _exit_when_stdin_closes():
    """Exit the process when its standard input reaches end of file.

    `LocalBackend` starts the worker with `EXIT_WITH_PARENT_ENV` and keeps
    its stdin pipe open without writing to it. The operating system closes
    the pipe when the client exits, also when it crashes or is killed: the
    worker then frees its RAM and GPU memory instead of running on.
    """
    # Read a private copy of the pipe and give the process an empty stdin:
    # on Windows, starting a subprocess (it inherits the standard handles)
    # waits for a read pending on the same pipe in another thread (a hang)
    pipe = os.dup(0)
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.close(devnull)

    def wait_for_end_of_file():
        while os.read(pipe, 1024):  # the client never writes
            pass
        # shortcut: skips the cleanup of uploaded model files (`/shutdown`
        # runs it), leaving them in the temp folder; call it here if needed
        os._exit(0)

    threading.Thread(target=wait_for_end_of_file, daemon=True).start()


def main():
    """Command-line entry point: parse arguments, build the app, serve it.

    `uvicorn` is the HTTP server that runs the FastAPI app. `uvicorn.run`
    blocks until the process is stopped (e.g. by `/shutdown`).
    """
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Cell-ACDC Model Worker Service")
    try:
        parser.add_argument(
            "-d", "--debug", action=argparse.BooleanOptionalAction, default=None
        )
    except AttributeError:
        # BooleanOptionalAction is not available in Python < 3.9
        parser.add_argument(
            "-d", "--debug", action="store_true", default=None
        )
        parser.add_argument(
            "-nd", "--no-debug", action="store_false", dest="debug"
        )
    parser.add_argument("--model", required=True, help="Segmentation model name")
    parser.add_argument(
        '--model-kind', choices=('segmentation', 'promptable', 'tracker'),
        default='segmentation',
    )
    parser.add_argument("--port", type=int, default=8520, help="Port to listen on")
    parser.add_argument("--host", default="127.0.0.1", help="Host address to bind to")
    parser.add_argument("--init-kwargs", default="{}", help="JSON string with init kwargs")
    parser.add_argument(
        "--defer-init", action="store_true",
        help="Start without a model; initialize it via POST /init (needed "
             "when init kwargs contain arrays or uploaded model files)"
    )

    parser.add_argument(
        "--server", action="store_true",
        help="Required. Runs Cell-ACDC in server mode (no GUI, no installs); "
             "read at import time by `cellacdc/__init__.py`."
    )

    args = parser.parse_args()
    if os.environ.get(EXIT_WITH_PARENT_ENV) == "1":
        _exit_when_stdin_closes()
    import cellacdc
    if args.debug is not None:
        from cellacdc.config import parser_args
        parser_args["debug"] = args.debug
    if not (args.server and cellacdc.RUNNING_AS_SERVER):
        parser.error(
            "the worker must be started with --server, e.g. "
            "`python -m cellacdc.service.worker --server --model <name>`"
        )
    init_kwargs = json.loads(args.init_kwargs) if args.init_kwargs else {}

    app = create_app(
        args.model, init_kwargs=init_kwargs, defer_init=args.defer_init,
        model_kind=args.model_kind,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")

if __name__ == "__main__":
    main()
