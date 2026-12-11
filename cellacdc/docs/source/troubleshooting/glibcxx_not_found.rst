.. _GitHub: https://github.com/SchmollerLab/Cell_ACDC/issues

.. _glibcxx-not-found:

Linux: version ``GLIBCXX_3.4.x`` not found
===========================================

If Cell-ACDC does not start on Linux (e.g., Ubuntu 24.04) and the terminal
shows an error like the following::

    ImportError: .../envs/acdc/lib/python3.10/site-packages/numexpr/../../../libstdc++.so.6: version `GLIBCXX_3.4.30' not found (required by .../scipy/fft/_pocketfft/pypocketfft.cpython-310-x86_64-linux-gnu.so)

the C++ standard library (``libstdc++``) of the ``acdc`` environment is older
than the one a compiled library needs (here ``scipy``). The version number
after ``GLIBCXX_`` can differ.

This usually happens when ``conda`` and ``pip`` install packages into the same
environment (e.g., ``conda install -c conda-forge seaborn`` or ``pytables``
after ``pip install cellacdc``), especially in environments created with
Miniconda or Anaconda, whose default channel provides an old ``libstdc++``.
Miniforge, which we recommend, creates environments with a current
``libstdc++``.

To solve it, activate the ``acdc`` environment and install a recent
``libstdc++`` with the following command::

    conda install -c conda-forge libstdcxx-ng

Alternatively, create a new ``acdc`` environment and install the GUI
libraries with ``pip`` only (see the ``pip`` tab of the GUI libraries in
:ref:`install-stable-version`), or let Cell-ACDC install them automatically the
first time you run it.

Other errors with the same cause, such as
``ValueError: All ufuncs must have type "numpy.ufunc"``, are solved by
the new environment too.

If you don't manage to solve your issue, feel free to contact us by opening a
new issue on our `GitHub`_ page.
