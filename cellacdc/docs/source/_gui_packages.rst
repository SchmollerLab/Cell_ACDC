.. seealso:: 
    This section is not valid for installation using the installer, where these libraries are installed automatically.
    If you prefer to **install the GUI libraries manually**, these are the 
    pacakges required:

    .. tabs::

        .. tab:: conda
            
            .. code-block::
                
                conda install -c conda-forge pyqt
                conda install -c conda-forge qtpy
                conda install -c conda-forge pyqtgraph
                conda install -c conda-forge seaborn
                conda install -c conda-forge pytables

            .. warning::

                If you installed Cell-ACDC with ``pip``, install the GUI
                libraries with ``pip`` too: ``conda`` may replace packages
                installed by ``pip`` with older versions and break the
                environment (see :ref:`glibcxx-not-found`).

        
        .. tab:: pip
            
            .. code-block::
        
                pip install PyQt6==6.6.0 PyQt6-Qt6==6.6.0
                pip install qtpy
                pip install pyqtgraph
                pip install seaborn
                pip install tables
