"""C8: the runtime check of a model environment imports every module of the
core package.

`import cellacdc.core` was the check that the environment can run the
Cell-ACDC runtime: it imported the whole old core.py and with it cv2,
sympy, natsort and scikit-image. From C8 on cellacdc.core is a lazy
package whose __init__ imports no submodule, so the same statement checks
nothing. The new _CORE_IMPORT_CODE of service/environment.py (modelled on
_MYUTILS_IMPORT_CODE of fixup 02) imports every module of the core package
when cellacdc.core is a package and the old single module otherwise (a
model environment may hold an older Cell-ACDC than the client).
_RUNTIME_CHECK_CODE, is_cellacdc_cli_installed and
_check_environment_dependencies use it; the comment above
WORKER_RUNTIME_DEPENDENCIES names the packages. Runs after fixup 02.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _fixuplib import replace, run  # noqa: E402

ENVIRONMENT = 'cellacdc/service/environment.py'


def main(repo):
    replace(repo, ENVIRONMENT,
            "# Minimal runtime needed to import cellacdc.core/myutils/service.worker and run\n"
            "# models. Deliberately excludes GUI packages and heavy extras of the full\n"
            "# Cell-ACDC install (boto3, matplotlib, scikit-learn, imagecodecs, ...).\n",
            "# Minimal runtime needed to import every module of the cellacdc.core and\n"
            "# cellacdc.myutils packages (_CORE_IMPORT_CODE, _MYUTILS_IMPORT_CODE) and\n"
            "# service.worker and run models. Deliberately excludes GUI packages and\n"
            "# heavy extras of the full Cell-ACDC install (boto3, matplotlib,\n"
            "# scikit-learn, imagecodecs, ...).\n",
            items=[ENVIRONMENT + '::WORKER_RUNTIME_DEPENDENCIES'])

    replace(repo, ENVIRONMENT,
            "    from cellacdc import myutils as installs\n"
            "'''\n"
            "_RUNTIME_CHECK_CODE = _RUNTIME_IDENTITY_CODE + f'''\n"
            "import cellacdc.core\n"
            "{_MYUTILS_IMPORT_CODE}\n",
            "    from cellacdc import myutils as installs\n"
            "'''\n"
            "# Likewise for the core package (a single core.py in older versions):\n"
            "# importing every module of it needs cv2, sympy, natsort and\n"
            "# scikit-image, as `import cellacdc.core` of the old module did\n"
            "_CORE_IMPORT_CODE = '''\n"
            "import cellacdc.core\n"
            "if hasattr(cellacdc.core, \"__path__\"):\n"
            "    import importlib, pkgutil\n"
            "    for _acdc_module in pkgutil.iter_modules(cellacdc.core.__path__):\n"
            "        importlib.import_module(\"cellacdc.core.\" + _acdc_module.name)\n"
            "'''\n"
            "_RUNTIME_CHECK_CODE = _RUNTIME_IDENTITY_CODE + f'''\n"
            "{_CORE_IMPORT_CODE}\n"
            "{_MYUTILS_IMPORT_CODE}\n",
            items=[ENVIRONMENT + '::_RUNTIME_CHECK_CODE',
                   ENVIRONMENT + '::_CORE_IMPORT_CODE'])

    replace(repo, ENVIRONMENT,
            "        \"import cellacdc\\n\"\n"
            "        \"import cellacdc.core\\n\"\n"
            "        + _MYUTILS_IMPORT_CODE\n",
            "        \"import cellacdc\\n\"\n"
            "        + _CORE_IMPORT_CODE\n"
            "        + _MYUTILS_IMPORT_CODE\n",
            items=[ENVIRONMENT + '::is_cellacdc_cli_installed'])

    replace(repo, ENVIRONMENT,
            "with startup_timer(\"Cell-ACDC runtime imports\"):\n"
            "    import cellacdc.core\n"
            "    exec({_MYUTILS_IMPORT_CODE!r})\n",
            "with startup_timer(\"Cell-ACDC runtime imports\"):\n"
            "    exec({_CORE_IMPORT_CODE!r})\n"
            "    exec({_MYUTILS_IMPORT_CODE!r})\n",
            items=[ENVIRONMENT + '::_check_environment_dependencies'])


run(main)
