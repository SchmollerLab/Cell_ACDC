"""PyTorch installation, wheel discovery, version checks and device helpers
(fix_sparse_directML from core.py), and the log message when PyTorch is not
installed (log_pytorch_not_installed from _warnings.py).
"""

import ctypes
import functools
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import traceback
from typing import Callable, List, Literal, Optional, Tuple, Union
import requests
from packaging.specifiers import SpecifierSet

from cellacdc._model_startup import startup_timer
from cellacdc import urls
from cellacdc import error_below, error_close


def torch_version_specifier(torch_version: Optional[str]) -> str:
    """Accept a plain release or a PEP 440 version constraint."""
    if not torch_version:
        return ""
    constraint = torch_version.strip()
    if not constraint.startswith(("<", ">", "=", "!", "~")):
        constraint = f"=={constraint}"
    SpecifierSet(constraint)
    return constraint


def torch_requirement(torch_version: Optional[str], quoted: bool = False) -> str:
    """Build a pip requirement, quoting shell redirection operators if needed."""
    requirement = f"torch{torch_version_specifier(torch_version)}"
    if quoted and ("<" in requirement or ">" in requirement):
        return f'"{requirement}"'
    return requirement


def _warn_dll_torch(qparent=None):
    from cellacdc import html_utils
    from cellacdc.shared.widgets import message_box as widgets_message_box

    msg = widgets_message_box.myMessageBox()
    txt = html_utils.paragraph("""
    <b>An error message will occur after you close this message.</b><br>
    <b>Please save your data and restart Cell-ACDC.</b><br>
    Sorry for the inconvenience!<br>
    This error is not critical for the main functionality of Cell-ACDC,
    and only concerns the segmentation model. Your can save your data without
    a problem.<br>
    The specific reason is that PyTorch and QtPy have weird issues with
    DLL conflicts.
    """)
    msg.information(
    qparent, 'Please restart Cell-ACDC', txt,
    buttonsTexts=('Ok, I will save my data and restart Cell-ACDC'),
    )


def check_install_torch(is_cli=False, caller_name='Cell-ACDC', qparent=None, python_exec=None,
                        platform=None, found_cuda_version=None, possible_links=None):
    from . import installs
    from .installs import is_gui_running, is_server_mode

    is_main_env = python_exec in (None, sys.executable)
    if is_server_mode() and is_main_env:
        try:
            import torch
            import torchvision
            return
        except Exception as err:
            raise ModuleNotFoundError(
                f'PyTorch could not be imported in the model worker '
                f'environment ({err}). It is installed by the client when '
                f'`torch: True` is set in cellacdc/model_environments.py.'
            ) from err

    if is_main_env:
        try:
            import torch
            import torchvision
            return

        except OSError as err:
            if 'dll' in str(err):
                _warn_dll_torch(qparent=qparent)
                raise err
            else:
                traceback.print_exc()
        except Exception as err:
            traceback.print_exc()
            print(f'Failed to import PyTorch in venv ({sys.executable}): {err}')

    # Single installer for every env: detects CPU/CUDA and asks the user
    from cellacdc.service.environment import ensure_torch
    from cellacdc.service import prompts
    if is_cli or not is_gui_running():
        handler = prompts.CliHandler()
    else:
        handler = prompts.QtHandler(qparent)
    installed = ensure_torch(
        python_exec or sys.executable, prompt_func=handler.ask,
        platform=platform or sys.platform,
        found_cuda_version=found_cuda_version,
        possible_links=possible_links,
    )
    if not installed:
        if is_main_env:
            log_pytorch_not_installed()
            return
        raise ModuleNotFoundError(
            f'PyTorch is not installed in {python_exec} (installation '
            'cancelled or failed). The model cannot run without it.'
        )
    if not is_main_env:
        return

    try:
        import torch
    except OSError as e:
        if 'dll' in str(e):
            _warn_dll_torch(qparent=qparent)
        raise e

    installs.purge_module('torch')


def get_driver_cuda_version():
    """Max CUDA version supported by the driver, as (major, minor), or False."""
    # 1) CUDA driver API (no dependencies, no nvidia-smi parsing)


    def _decode(v: int):
        return v // 1000, (v % 1000) // 10  # 13040 -> (13, 4)

    libname = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
    try:
        lib = ctypes.CDLL(libname)
        v = ctypes.c_int()
        if lib.cuDriverGetVersion(ctypes.byref(v)) == 0:
            return _decode(v.value)
    except (OSError, AttributeError):
        pass

    # 2) NVML, if pynvml / nvidia-ml-py is installed
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            return _decode(pynvml.nvmlSystemGetCudaDriverVersion())
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass

    # 3) Last resort: parse nvidia-smi, tolerant of label changes
    #    ("CUDA Version: 12.4", "CUDA UMD Version: 13.4", ...)
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True,
                             check=True, timeout=15).stdout
        m = re.search(r"CUDA\s+(?:\w+\s+)?Version\s*:\s*(\d+)\.(\d+)", out)
        if m:
            return int(m.group(1)), int(m.group(2))
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        pass

    return False


@functools.lru_cache(maxsize=None)
def _get(url):
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    return r.text


BASE_PYTORCH_LINK = "https://download.pytorch.org/whl/"


def get_torch_options(driver_cuda_version=None, torch_max="", torch_min="",
                      compute_cap=None, min_cuda=None,
                      torch_version=None, exec_path=None, max_compute_cap=None):
    """
    Returns (options, preferred_index).

    options: list of (label, index_url) tuples, e.g.
        [('CPU', '.../cpu'), ('CUDA 12.6 (NVIDIA GPU)', '.../cu126'), ('CUDA 13.0 (NVIDIA GPU)', '.../cu130')]
        Every CUDA build on download.pytorch.org with a matching release is listed.
    index_url is None where the default PyPI install applies (macOS).
    preferred_index: the option that fits this machine: among the CUDA builds the
        driver and GPU support, the one whose newest torch release is the newest
        (pip installs the newest release of the index; ties -> highest CUDA),
        else CPU (also when no build serves both the weakest and the strongest GPU).

    torch_min / torch_max : inclusive bounds like '2.9' or '2.12'; builds without a release
                            in that range are not listed.
    compute_cap           : (major, minor) of the weakest GPU; < (7, 5) caps the preference at cu126.
    max_compute_cap       : (major, minor) of the strongest GPU; >= (10, 0) (Blackwell) needs
                            a build >= cu128 (cu126 wheels have no sm_100/sm_120 kernels).
    torch_version         : release or PEP 440 constraint (e.g. '<2'); only matching
                            CUDA indexes are listed.
    min_cuda              : oldest CUDA build to list; defaults to (12, 6), or (0, 0)
                            for a pinned release so older builds remain available.
    exec_path             : target Python executable. Wheel compatibility uses its
                            Python version, OS and architecture, not the host's.
                            Failure to query the interpreter is raised to the caller.
    """
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    release_spec = SpecifierSet(torch_version_specifier(torch_version))
    if min_cuda is None:
        min_cuda = (0, 0) if torch_version else (12, 6)

    python_version = sys.version_info[:2]
    target_platform = sys.platform
    machine = platform.machine()
    if exec_path is not None and exec_path != sys.executable:
        result = subprocess.run(
            [exec_path, "-c",
             "import json, platform, sys; "
             "print(json.dumps([sys.version_info[:2], sys.platform, platform.machine()]))"],
            capture_output=True, text=True, check=True, timeout=20,
        )
        python_version, target_platform, machine = json.loads(result.stdout)
    py = f"cp{python_version[0]}{python_version[1]}"
    plat = "win_amd64" if target_platform == "win32" and machine.lower() in (
        "amd64", "x86_64"
    ) else machine

    if target_platform == "darwin":       # no CUDA wheels, default PyPI wheel has MPS
        return [("Default (CPU / Apple GPU)", None)], 0

    def _cuda_tags():
        """CUDA builds on the server as {(12, 6): 'cu126', ...}."""
        return {(int(d[:-1]), int(d[-1])): f"cu{d}"
                for d in set(re.findall(r"\bcu(\d{3})\b", _get(BASE_PYTORCH_LINK)))}


    def _torch_versions(tag):
        """Torch versions on this index with a wheel for the target Python + OS/arch."""
        wheels = re.findall(r"torch-(\d+(?:\.\d+)*)(?:%2B|\+)[\w.]+-(cp\d+)-\w+-([\w.]+?)\.whl",
                            _get(f"{BASE_PYTORCH_LINK}{tag}/torch/"))
        return {tuple(map(int, v.split(".")))
                for v, cp, p in wheels if cp == py and plat in p}

    driver = driver_cuda_version or get_driver_cuda_version()
    lo = tuple(map(int, torch_min.split("."))) if torch_min else ()
    hi = tuple(map(int, torch_max.split("."))) if torch_max else None
    limit = (12, 6) if compute_cap and compute_cap < (7, 5) else driver  # Pascal/Volta
    floor = (12, 8) if max_compute_cap and max_compute_cap >= (10, 0) else ()  # Blackwell

    def newest_release(tag):
        return max((v for v in _torch_versions(tag)
                    if v[:len(lo)] >= lo and (hi is None or v[:len(hi)] <= hi)
                    and Version(".".join(map(str, v))) in release_spec), default=None)

    options = [("CPU", f"{BASE_PYTORCH_LINK}cpu")]
    preferred, preferred_release = 0, None
    for cuda, tag in sorted(_cuda_tags().items()):            # ascending
        if cuda < min_cuda:
            continue
        release = newest_release(tag)
        if release is None:
            continue
        options.append((f"CUDA {cuda[0]}.{cuda[1]} (NVIDIA GPU)", f"{BASE_PYTORCH_LINK}{tag}"))
        # E.g. cu128 stopped at torch 2.11 while cu126 got 2.14: prefer the newer torch
        if (driver and floor <= cuda <= driver and cuda <= limit
                and (preferred_release is None or release >= preferred_release)):
            preferred, preferred_release = len(options) - 1, release

    return options, preferred


def resolve_torch_link(*args, **kwargs):
    """Index URL of the preferred option (None -> default PyPI install)."""
    options, preferred = get_torch_options(*args, **kwargs)
    return options[preferred][1]


def get_pytorch_command(**options_kwargs):
    """Get the pip commands to install PyTorch (CPU or CUDA) for this machine.

    Parameters
    ----------
    **options_kwargs
        Passed to `get_torch_options` (torch_min, torch_max, min_cuda,
        driver_cuda_version, compute_cap, exec_path). `compute_cap` is detected
        automatically if not given.

    Returns
    -------
    dict
        {os_name: {'Pip': {label: command}}} for the OS we are running on.
        Labels are in display order (use `list(...)` for the combobox).
        See `get_preferred_pytorch_platform` for the label to preselect.

    Notes
    -----
    As of Oct 2024, the `pytorch` channel on Anaconda was deprecated.
    See here https://github.com/pytorch/pytorch/issues/138506
    Conda commands are therefore no longer generated.
    """

    from .installs import get_pip_conda_prefix

    _, pip_prefix = get_pip_conda_prefix(exec_path=options_kwargs.get('exec_path'))
    options, _ = get_torch_options_safe(**options_kwargs)

    os_name = {'win32': 'Windows', 'darwin': 'Mac'}.get(sys.platform, 'Linux')
    pip_commands = {}
    for label, index_url in options:
        torch_version = options_kwargs.get('torch_version')
        torch_spec = torch_requirement(torch_version, quoted=True)
        command = f'{pip_prefix} {torch_spec} torchvision'
        if index_url is not None:   # None -> default PyPI install (macOS)
            command += f' --index-url {index_url}'
        pip_commands[label] = command

    return {os_name: {'Pip': pip_commands}}


def get_torch_options_safe(**kwargs):
    if 'compute_cap' not in kwargs:   # weakest and strongest GPU from one query
        caps = _get_compute_caps()
        kwargs['compute_cap'] = min(caps, default=None)
        kwargs.setdefault('max_compute_cap', max(caps, default=None))
    try:
        return get_torch_options(**kwargs)
    except requests.RequestException:
        return [('CPU', f'{BASE_PYTORCH_LINK}cpu')], 0   # offline: plain CPU install


def _get_compute_caps():
    """(major, minor) compute capability of every NVIDIA GPU ([] if none)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=15).stdout
        return [tuple(int(x) for x in line.strip().split(".")) for line in out.splitlines() if line.strip()]
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError):
        return []


def get_min_compute_cap():
    return min(_get_compute_caps(), default=None)


def get_cuda_or_cpu_device(gpu=False):
    """Return 'cuda' if `gpu` is requested and torch can use CUDA, else 'cpu'.

    Unlike `get_torch_device`, never 'mps' (SAM, SAM2 and DeepSea run on the
    CPU on Apple silicon). A GPU request without CUDA (e.g. CPU-only torch)
    falls back to the CPU instead of failing with "Torch not compiled with
    CUDA enabled".
    """
    if not gpu:
        return 'cpu'
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def get_torch_device(gpu=False):
    import torch
    if torch.cuda.is_available() and gpu:
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    return device


def _torch_import_check(torch_version: Optional[str] = None) -> str:
    script = "import torch, torchvision"
    if torch_version:
        constraint = torch_version_specifier(torch_version)
        script += (
            "\nfrom importlib.metadata import version"
            "\nfrom packaging.specifiers import SpecifierSet"
            f"\nassert version('torch') in SpecifierSet({constraint!r}), "
            f"{('Expected torch' + constraint)!r}"
        )
    return script


def ensure_torch(
    python_exec: str,
    logger_func: Callable = print,
    prompt_func: Optional[Callable] = None,
    platform: str = sys.platform,
    found_cuda_version: Optional[Union[Tuple[int, int], Literal[False]]] = None,
    possible_links: Optional[Tuple[List[Tuple[str, Optional[str]]], int]] = None,
    torch_version: Optional[str] = None,
) -> bool:
    """Install PyTorch into the model environment.

    The build (CPU or CUDA) is detected from `nvidia-smi`. If `prompt_func`
    is given (see `cellacdc.service.prompts`), the user is asked on behalf
    of the worker with the detected build preselected. ``torch_version`` accepts
    a release or PEP 440 constraint; pip resolves a compatible torchvision.
    """
    from cellacdc.service.environment import run_streaming

    check_script = _torch_import_check(torch_version)
    with startup_timer("torch/torchvision import check", logger_func):
        check = subprocess.run(
            [python_exec, "-c", check_script], capture_output=True
        )
    if check.returncode == 0:
        return True

    if possible_links is None:
        with startup_timer("PyTorch installation options discovery", logger_func):
            if found_cuda_version is None:
                found_cuda_version = get_driver_cuda_version()
            options_kwargs = {
                'driver_cuda_version': found_cuda_version,
                'exec_path': python_exec,
            }
            if torch_version:
                options_kwargs['torch_version'] = torch_version
            possible_links = get_torch_options_safe(**options_kwargs)
    options, preferred = possible_links
    choices = [label for label, _ in options]
    default = choices[preferred]
    answer = default
    if prompt_func is not None:
        from cellacdc.service import prompts
        answer = prompt_func(prompts.choice(
            title='Install PyTorch',
            text=(
                f'Select the PyTorch {torch_version} build to install.'
                if torch_version else 'Select the PyTorch build to install.'
            ),
            choices=choices,
            default=default,
            dialog='pytorch',
            extra={'python': python_exec,
                   'platform': platform,
                   'found_cuda_version': found_cuda_version,
                   'possible_links': possible_links,
                   'torch_version': torch_version,},
        ))
        if answer is None:
            logger_func("PyTorch installation cancelled.")
            return False
    urls = dict(options)
    if answer in urls:
        cmd = [
            python_exec, '-m', 'pip', 'install',
            torch_requirement(torch_version), 'torchvision'
        ]
        index_url = urls[answer]
        if index_url is not None:
            cmd.extend(['--index-url', index_url])
    else:
        cmd = answer
        if isinstance(cmd, str) and os.name != 'nt':
            cmd = shlex.split(cmd)

    try:
        run_streaming(cmd, logger_func, check=True)
        if torch_version:
            check = subprocess.run(
                [python_exec, "-c", check_script], capture_output=True, text=True
            )
            if check.returncode:
                logger_func(
                    f"PyTorch {torch_version} verification failed:\n"
                    f"{check.stderr or check.stdout}"
                )
                return False
        return True
    except Exception as err:
        logger_func(f"PyTorch install failed ({err}), trying fallback...")
        print(f"Command attempted: {cmd}")
    return False


def log_pytorch_not_installed():
    print(error_below)
    print(
        'PyTorch is not installed. See here how to install it '
        f'{urls.install_pytorch}'
    )
    print(error_close)


def fix_sparse_directML(verbose=True):
    """DirectML does not support sparse tensors, so we need to fallback to CPU.
    This function replaces `torch.sparse_coo_tensor`, `torch._C._sparse_coo_tensor_unsafe`,
    `torch._C._sparse_coo_tensor_with_dims_and_tensors`, `torch.sparse.SparseTensor`
     with a wrapper that falls back to CPU.

    In the end, this could be handled better in the future. It would probably run faster if we
    just manually set the device to CPU, but my goal was to not modify the code too much,
    and this runs suprisingly fast.
    """
    import torch
    import functools
    import warnings

    def fallback_to_cpu_on_sparse_error(func, verbose=True):
        @functools.wraps(func) # wrapper shinanigans (thanks chatgpt)
        def wrapper(*args, **kwargs):
            device_arg = kwargs.get('device', None) # get desired device from kwargs

            # Ensure indices are int64 if args[0] looks like indices,
            # I got random errors from it not being int64
            if len(args) >= 1 and isinstance(args[0], torch.Tensor):
                if args[0].dtype != torch.int64:
                    args = (args[0].to(dtype=torch.int64),) + args[1:]

            try: # try to perform the operation and move to dml if possible
                result = func(*args, **kwargs) # run function with current args and kwargs
                if device_arg is not None and str(device_arg).lower() == "dml":
                    try: # try to move result to dml
                        result.to("dml")
                    except RuntimeError as e: # moving failed, falling back to cpu 
                        if verbose:
                            warnings.warn(f"Sparse op failed on DirectML, falling back to CPU: {e}")
                        kwargs['device'] = torch.device("cpu")
                        return func(*args, **kwargs) # try again, after setting device to cpu
                return result # just return result if all worked well

            except RuntimeError as e: # try and run on dlm, if it fails, fallback to cpu
                if "sparse" in str(e).lower() or "not implemented" in str(e).lower():
                    if verbose:
                        warnings.warn(f"Sparse op failed on DirectML, falling back to CPU: {e}")
                    kwargs['device'] = torch.device("cpu") # if rutime warning caused by sparse tensor, set device to cpu

                    # Re-apply indices dtype correction before retrying on CPU. Just in case (maybe first one not needed?)
                    if len(args) >= 1 and isinstance(args[0], torch.Tensor):
                        if args[0].dtype != torch.int64:
                            args = (args[0].to(dtype=torch.int64),) + args[1:]

                    return func(*args, **kwargs) # run function again with cpu device
                else:
                    raise e # catch and other runtime errors

        return wrapper

    # --- Patch Sparse Tensor Constructors ---

    # High-level API
    torch.sparse_coo_tensor = fallback_to_cpu_on_sparse_error(torch.sparse_coo_tensor, verbose=verbose)

    # Low-level API
    if hasattr(torch._C, "_sparse_coo_tensor_unsafe"):
        torch._C._sparse_coo_tensor_unsafe = fallback_to_cpu_on_sparse_error(torch._C._sparse_coo_tensor_unsafe, verbose=verbose)

    if hasattr(torch._C, "_sparse_coo_tensor_with_dims_and_tensors"):
        torch._C._sparse_coo_tensor_with_dims_and_tensors = fallback_to_cpu_on_sparse_error(
            torch._C._sparse_coo_tensor_with_dims_and_tensors, verbose=verbose
        )

    if hasattr(torch.sparse, 'SparseTensor'):
        torch.sparse.SparseTensor = fallback_to_cpu_on_sparse_error(torch.sparse.SparseTensor, verbose=verbose)
    
    # suppress warnings
    if not verbose:
        import warnings
        warnings.filterwarnings("once", message="Sparse op failed on DirectML*")
