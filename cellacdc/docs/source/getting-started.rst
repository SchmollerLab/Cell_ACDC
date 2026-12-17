From 0 to Cell-ACDC mastery: A complete guide
=============================================

.. important:: 

    If you prefer a **video tutorial** as introduction to Cell-ACDC the workshop that we had at the 
    I2K Conference 2024 is available `here <https://youtu.be/u1cQ2MH5uEQ?si=-_hpBoJIccMRjrazs>`__.

This guide should provide you with everything that you need to know about Cell-ACDC to become a true master. In the future, a abridged version of this guide as well as video tutorials will be added.
During several points during the usage of Cell-ACDC, the program may become unresponsive. **DO NOT CLOSE CELL-ACDC**. Instead, check the console for progress or error massages.

.. contents::

Running Cell-ACDC
-----------------

1. Open a **terminal** (on Windows use the **Anaconda Prompt** if you installed with ``conda``)
2. **Activate** the **environment** (conda: ``conda activate acdc``, pip on Windows: ``.\env\Scripts\activate``, pip on Unix: ``source env/bin/activate``) 
3. **Run** the command ``acdc`` or ``cellacdc``

The Main Menu
-------------
The main menu is a **hub** through which you can access Module buttons
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Through the main menu, all modules of Cell-ACDC can be accessed. The module
buttons are grouped by analysis step into three boxes, from top to bottom in
the order of a typical analysis:

**Image preprocessing**

* Create data structure from microscopy/image file(s)...
    This module will allow you to **create a suitable data structure** from raw microscopy files.
* Launch data prep module...
    With this module you can **align** time-lapse microscopy data and select a **sharp image from a z-stack**, as well as **crop** images.

**Segmentation and tracking**

* Automatic: launch segmentation and tracking module...
    Using this module, you can perform **segmentation** and **tracking** tasks using common methods.
* Automatic workflow: launch workflow module...
    With this module you **build an analysis workflow** by dragging its
    steps (input data, pre-processing, segmentation, tracking,
    measurements) as cards onto a canvas and connecting them; the "Save
    image" and "Save segmentation" cards save the results into each
    Position. Workflows can be saved, loaded again and run on their
    Positions with "Run workflow...". A saved workflow can also be run
    without the GUI, e.g. on a cluster, with the command
    ``acdc -p <workflow folder>/workflow.ini``.
* Correct segmentation/tracking and annotate: launch GUI...
    Using the GUI the resulting data can be **inspected** and **corrected** for mistakes. Also, **cell cycle annotation** can be carried out.

**Downstream analysis**

* Launch measurements viewer...
    Lastly, the :doc:`measurements-viewer` **plots** the measurements of
    the ``acdc_output`` table over time for each cell, next to the images,
    and lets you mark **time points** and translate them into cell cycle
    **phases**.
* Launch SpotMAX...
    Shown only if SpotMAX is installed: **detection** and
    **quantification** of **spots** and subcellular structures.

Top ribbon options include:
~~~~~~~~~~~~~~~~~~~~~~~~~~~
* Recent paths
    * Here you can access a **history of recent paths** used in any of the modules.
* Utilities
    * Some **extra utilities** which might be useful, including:
  
        * Convert file formats
        * Segmentation: Creating 3D segmentation masks
        * Tracking: Tracking and counting sub-cellular objects as well as applying tracking information from tabular data
        * Measurements: Tools for computing measurements
        * Add lineage tree table to one or more experiments
        * Concatenate acdc output tables from multiple positions
        * Create required data structure from image files
        * Re-apply data prep steps to selected channels
        * Align or revert alignment
        * Rename files by appending additional text
 
* Settings
    * Allows manipulation of the **user profile** path.
    * Open user profile folder path
    * Open settings folder path
* napari
    * View the Napari lineage tree. 
* Help
    * Provides links to **user manuals and start up guide**, as well as a link to the **relevant paper** for citation and guides on how to contribute, viewing the **log files** and show **additional info** about Cell-ACDC, including the **installation path**.
    * Update Cell-ACDC
    * Show log files location
    * Open user profile folder path

Additional options include:
~~~~~~~~~~~~~~~~~~~~~~~~~~~
* **Restoring** all open windows
  
        Restores all windows which were minimized 
* **Closing** the application and all active modules
* Toggle switch for **dark mode**

.. _creating-data-structure:

Creating Data Structure
-----------------------
**Create data structure from microscopy/image file(s)...**

The first step in analysing data with Cell-ACDC is creating a
**suitable data structure** from raw microscopy files. This module can
convert supported microscopy files into this structure.

.. warning:: 

    If you are on **MacOS** you will need to use the **ImageJ/Fiji macros** to 
    create the data structure. See the section :ref:`data-structure-fiji` 
    for details about how to use the macros.
    
    This is because the library ``python-bioformats`` does not work on MacOS. 
    We are working on alternatives, but in the meantime the Fiji macros will 
    work just fine. Thank you for you patience.

Click **Create data structure from microscopy/image file(s)…** in the
main menu. The **Data conversion setup** form configures the BioIO-based
conversion for supported microscopy files and presents the options together.

In **Raw data structure**, choose the option that describes how the raw files
are organized:

* **Single microscopy file with multiple positions**: one file contains all
  positions or fields of view.
* **One or more microscopy files, one for each position**: each file contains
  a separate position or field of view.
* **One or more microscopy files, one for each channel**: each file contains
  a separate imaging channel.
* **NONE of the above**: the data layout is not currently supported by these
  options.

Select the **Source folder with raw files** and the **Destination folder**.
The source folder should contain only the microscopy files to convert, with
no unrelated files or folders. If the destination already contains
``Position_n`` folders, use the destination folder's settings button to
choose how to handle them.

You can also configure these optional settings:

* **Load entire field of view in RAM at once** can speed up processing, but
  uses more memory.
* **Use symbolic links** avoids copying the source image data. Keep the source
  files at their current location so the links remain valid.
* **Move raw microscopy files** moves the source files into a
  ``raw_microscopy_files`` subfolder inside the destination folder before
  conversion.

Click **OK** to start the conversion. Cell-ACDC creates a folder for each
position and stores the channel images in its ``Images`` subfolder.

After you confirm the metadata of the first file, Cell-ACDC asks whether to
**Run now** or **Save and run later**. **Save and run later** saves the
conversion to a workflow file (``.ini``) without moving or writing any file.
Run it later, also on a computer without a display, with
``acdc -p "path/to/workflow_file.ini"`` (see :ref:`data-cli-workflow-files`).

If your images are already TIFF files that need to be reorganized, open
**Create data structure from microscopy/image file(s)…**, choose
**Re-structure image files**, and follow the separate
:doc:`restructure-loose-tiff-files` guide.


Data-structure created by Cell-ACDC
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: 

    Experiment folder
    ├── Position_1
    │   └── Images
    │       ├── basename_s01_metadataXML.txt
    │       ├── basename_s01_metadata.csv
    │       ├── basename_s01_ChannelName1.tif
    │       ├── basename_s01_ChannelName2.tif
    │       ...
    ├── Position_2
    │   └── Images
    │       ├── basename_s01_metadataXML.txt
    │       ...
    └── Position_n
        └── Images
            ├── basename_s0n_metadataXML.txt
            ...

Command-line data tools (acdc-data)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``acdc-data`` command creates the same data structure without the
graphical user interface, for example on a computer without a display, in
a script, or for many experiments with the same settings. It uses the same
code as **Create data structure from microscopy/image file(s)...** and
**Re-structure image files**, so it writes the same files as the GUI.

``acdc-data`` is installed together with Cell-ACDC. To read microscopy
files, it needs BioIO and the reader plugin of your file format, for
example for TIFF files:

.. code-block:: bash

    pip install bioio bioio-tifffile

Alternatively, add ``--yes`` to ``acdc-data metadata`` or
``acdc-data convert`` to install the missing reader packages
automatically. ``acdc-data restructure`` needs no additional package.

Three typical commands:

.. code-block:: bash

    # Show the metadata of a raw microscopy file
    acdc-data metadata -i raw/position1.tif

    # Convert a folder with one raw file per position
    acdc-data convert -i raw -o exp --layout one-per-pos

    # Organize loose TIFF files (one file per channel and per timepoint)
    acdc-data restructure -i tiffs -o exp --channel GFP=_GFP --channel mCherry=_mCh --time-marker _t

The defaults are safe: existing ``Position_n`` folders are left untouched
unless you choose otherwise with ``--on-existing``, the raw files stay
where they are unless you pass ``--move-raw``, and all files and settings
are checked before anything is written. Add ``--dry-run`` to see what
would be written.

See :doc:`data-cli` for all the options, and
:doc:`restructure-loose-tiff-files` for how loose TIFF files are grouped
into positions.

Preparing data for further analysis (Data-prep)
-----------------------------------------------

**Launch data prep module…**

.. |starticon| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/main/cellacdc/resources/icons/start.svg
    :target: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/main/cellacdc/resources/icons/start.svg
    :alt: start icon
    :height: 16px
    :width: 16px

.. |bkgrRoiicon| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/main/cellacdc/resources/icons/bkgrRoi.svg
    :target: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/main/cellacdc/resources/icons/bkgrRoi.svg
    :alt: bkgrRoi icon
    :height: 16px
    :width: 16px

.. |add_crop_ROI| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/main/cellacdc/resources/icons/add_crop_ROI.svg
    :target: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/main/cellacdc/resources/icons/add_crop_ROI.svg
    :alt: add_crop_ROI icon
    :height: 16px
    :width: 16px

.. |crop| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/main/cellacdc/resources/icons/crop.svg
    :target: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/main/cellacdc/resources/icons/crop.svg
    :alt: crop icon
    :height: 16px
    :width: 16px

.. |save| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/main/cellacdc/resources/icons/file-save.svg
    :target: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/main/cellacdc/resources/icons/file-save.svg
    :alt: crop icon
    :height: 16px
    :width: 16px

.. |cropZ| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/main/cellacdc/resources/icons/cropZ.svg
    :target: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/main/cellacdc/resources/icons/cropZ.svg
    :alt: cropZ icon
    :height: 16px
    :width: 16px

.. |zforw| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/main/cellacdc/resources/icons/zforw.svg
    :target: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/main/cellacdc/resources/icons/zforw.svg
    :alt: zforw icon
    :height: 16px
    :width: 16px

.. |zback| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/main/cellacdc/resources/icons/zback.svg
    :target: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/main/cellacdc/resources/icons/zback.svg
    :alt: zback icon
    :height: 16px
    :width: 16px

.. |interp| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/main/cellacdc/resources/icons/interp.svg
    :target: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/main/cellacdc/resources/icons/interp.svg
    :alt: interp icon
    :height: 16px
    :width: 16px

Through pressing "Launch data prep module…" in the main menu, the module can be launched. In this step you can:

a) Select a z-slice or z-projection for segmentation of 3D z-stacks.
b) Align frames of time-lapse microscopy data (RECOMMENDED, it is revertible).
c) Calculate background metrics (median, mean etc.) from one or more rectangular areas. The median will be used later for background subtraction. The areas are movable and resizable.
d) Select a region of interest (ROI) for segmentation.
e) Crop images to reduce memory usage (RECOMMENDED, if possible).

The alignment process is done using the function ``skimage.registration.phase_cross_correlation`` from the `scikit-image library <https://scikit-image.org/>`__.

To start off, click **"File"** in the top ribbon and then select **"Open"**. Select the position folder, for example "Position_1", which you want to start preparing. A pop up will appear which asks you for the channel name. Here you should input the channel on which **basis you want to align**.

In the next menu, select the **desired number of frames and z-slices**. Here you can also add another custom field, which will be saved in the metadata table. Later, this will be added as a column to the output table.

Next, go through each frame and **select the z-slice which is the sharpest** (if your data is 3D). Using the **buttons in the top button row**, you can apply the current slice to all future (|zforw|) or past (|zback|) frames, as well as apply a gradient (|interp|) from the current frame to the first one. The selection is saved automatically in (almost) real time. If you only need to do this step, feel free to close the window after finishing.

Alternatively, a projection can be used. This is done through the projection drop down menu in the bottom right.

Next, select **"start"** (|starticon|) from the buttons bar. This will **start the alignment process**. **The window may become unresponsive**, please check the terminal for progress.

.. note::

    Do this even if you don't have a time lapse experiment, as it allows you to carry on to the next step and won't change the data.

    For time-lapse microscopy you can load only one position at a time. Select multiple positions only if you have single 3D z-stacks or single 2D images.

Afterwards, the **region of interest (ROI)** as well as the **background ROI 
(Bkgr. ROI)** can be adjusted. This is done through drag and drop on the edges 
and resizing on the turquoise rhombuses. Make sure that the ROI covers all cells 
of interest on all frames and that the Bkgr. ROI is on an area without cells. 
**Multiple ROIs** (|add_crop_ROI|) **and Bkgr. ROIs** (|bkgrRoiicon|) can be 
added through the corresponding buttons. **Right click** on one of the frames 
to show an interaction menu through which you can **remove** it. 

.. tip:: 

    The background ROIs are used to compute background values from those areas. 
    These values will be saved in the ``acdc_output`` CSV table that you can 
    create with the GUI (``Correct segmentation/tracking and annotate: launch GUI...``). The background values specific 
    to these ROIs will be called ``<ChannelName>_dataPrepBkgr_bkgrVal_<metric_name>``, where 
    ``<metric_name>`` will be the ``median``, ``mean``, etc. 

    Additionally, the median of the background will be used to compute background 
    corrected measurements like ``amount_dataPrepBkgr`` (i.e., background corrected 
    sum intensity) and ``concentration_dataPrepBkgr``.

If you are working with 3D z-stacks and you want to crop z-slices click on the 
**"Crop z-slices"** (|cropZ|) button. 
Once all is set, press the **"Crop XY"** (|crop|) button to preview the crop.

To save the cropped data, click on the **"Save cropped data"** (|save|) button. 
**This will overwrite the previous files**. The window may become **unresponsive**. 

.. note::

    If the Bkgr. ROI is not visible, background from data-prep will not be 
    computed. If you want to set a Bkgr. ROI, press the Bkgr. ROI button 
    (|bkgrRoiicon|) to add as many background ROIs as needed.

Data such as the selected frame is stored in segmInfo.csv, while aligned.npz stores the alignment data.

Segmentation and tracking
-------------------------
**Automatic: launch segmentation and tracking module…**

This module can be used to **segment and track objects** in your data. A plethora of options are available already, and new ones are added constantly. You can also add **your own models**, for this please see `this guide <https://cell-acdc.readthedocs.io/en/latest/models.html#adding-a-new-model>`__.

Upon launching the module, you first will be prompted to **select a folder**. This process is the same as before. Next, like before, you are prompted to select a channel which should be **used for segmentation**.

After a short wait, you are prompted to **select the model** you want to use for **segmentation**, after which one needs to confirm the parameters for segmentation as well as post processing.

Next, you can **select a stop frame** if you don't want to segment and track the entire experiment. Lastly, you need to **select the model** which should be used for **tracking**. The process now begins, and you can lay back and watch the computer work for you.

Correcting Tracking and Segmentation Mistakes, Cell Cycle Annotation
--------------------------------------------------------------------
**Correct segmentation/tracking and annotate: launch GUI…**

.. |loadfolder| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/3dcf5611281c35e3cf8b7676ca7c00c9b17ee8e7/cellacdc/resources/icons/folder-open.svg
    :target: https://github.com/SchmollerLab/Cell_ACDC/blob/main/cellacdc/resources/icons/folder-open.svg
    :alt: Eraser icon
    :height: 16px
    :width: 16px

The GUI is very useful to review and annotate data. For a full breakdown of all tools, please see the section `GUI tools <https://cell-acdc.readthedocs.io/en/latest/tooltips.html>`__.

Its main functions are:

    a) **Test** which **segmentation method** works best for your dataset.
    b) **Correct** segmentation and tracking errors.
    c) Cell cycle **annotations**.

Usage with time lapse data
~~~~~~~~~~~~~~~~~~~~~~~~~~
For time-lapse data, you can load one position (one video) at a time. With this data, the GUI has three modes that can be toggled from the selector on the toolbar: 

 1. Viewer mode (default mode, used only for visualisation).
 2. Cell cycle analysis mode.
 3. Segmentation and tracking mode.
   
The main idea is that when you visit a frame for the first time, some automatic functions are triggered: tracking in `"Segmentation and tracking" <https://cell-acdc.readthedocs.io/en/latest/getting-started.html#correcting-tracking-and-segmentation-mistakes>`__ mode, mother-bud pairing in `"Cell cycle analysis" <https://cell-acdc.readthedocs.io/en/latest/getting-started.html#cell-cycle-annotation>`__ mode. See the `GUI tools section <https://cell-acdc.readthedocs.io/en/latest/tooltips.html>`__ for a run down of all tools.

These functions are not triggered when you visualize a frame that you already visited before.

Usage with snapshot data (no time-lapse)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For snapshot data, you can load multiple positions at the same time. When prompted, simply click on multiple selection button, and then select the positions with ``Ctrl+click`` for selecting specific positions, or ``Shift+click`` to select a range, or ``Ctrl+A`` to select all.

Once loaded, you can navigate through positions with left and right arrow or with the position scrollbar below the left image.

See sections `"Segmentation and tracking" <https://cell-acdc.readthedocs.io/en/latest/getting-started.html#correcting-tracking-and-segmentation-mistakes>`__ and `"Cell cycle analysis" <https://cell-acdc.readthedocs.io/en/latest/getting-started.html#cell-cycle-annotation>`__ for further information. See the `GUI tools section <https://cell-acdc.readthedocs.io/en/latest/tooltips.html>`__ for a run down of all tools.

Correcting Tracking and Segmentation Mistakes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The first step in using the GUI is to load a file. For this, click on **"File"** in the top ribbon and select **"Load folder"**, or directly select the corresponding button (|loadfolder|). This will open a window which prompts you to select a folder. After selecting the folder containing the information for the position you want to analyse, you will be prompted to **select the channel you want to view** as well as double **check the metadata**.

Alternatively, if only a single image or video should be analysed, select ``File → Open image/video file…``.

.. note:: 
    If you load a single image or video file without the required data structure, the Cell-ACDC output will be saved in a sub-folder called ``<timestamp>_acdc_output``.

After first loading data, you will notice that the current mode is set to "Viewer". This allows you to freely browse through all images, which can be useful for gaining an overview of the data.

To start editing, change the mode to **"Segmentation and Tracking"**.

**Important tools:**

.. |eraser| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/3dcf5611281c35e3cf8b7676ca7c00c9b17ee8e7/cellacdc/resources/icons/eraser.svg
    :target: https://github.com/SchmollerLab/Cell_ACDC/blob/main/cellacdc/resources/icons/eraser.svg
    :alt: Eraser icon
    :height: 16px
    :width: 16px

.. |brush| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/3dcf5611281c35e3cf8b7676ca7c00c9b17ee8e7/cellacdc/resources/icons/brush.svg
    :target: https://github.com/SchmollerLab/Cell_ACDC/blob/main/cellacdc/resources/icons/brush.svg
    :alt: Brush icon
    :height: 16px
    :width: 16px

.. |separate| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/3dcf5611281c35e3cf8b7676ca7c00c9b17ee8e7/cellacdc/resources/icons/separate-bud.svg
    :target: https://github.com/SchmollerLab/Cell_ACDC/blob/main/cellacdc/resources/icons/separate-bud.svg
    :alt: Separate icon
    :height: 16px
    :width: 16px
    
.. |EditID| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/3dcf5611281c35e3cf8b7676ca7c00c9b17ee8e7/cellacdc/resources/icons/edit-id.svg
    :target: https://github.com/SchmollerLab/Cell_ACDC/blob/main/cellacdc/resources/icons/edit-id.svg
    :alt: Edit ID icon
    :height: 16px
    :width: 16px

.. |MergeIDs| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/3dcf5611281c35e3cf8b7676ca7c00c9b17ee8e7/cellacdc/resources/icons/merge-IDs.svg
    :target: https://github.com/SchmollerLab/Cell_ACDC/blob/main/cellacdc/resources/icons/merge-IDs.svg
    :alt: Merge IDs icon
    :height: 16px
    :width: 16px

.. |AnnotateAsDead| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/3dcf5611281c35e3cf8b7676ca7c00c9b17ee8e7/cellacdc/resources/icons/rip.svg
    :target: https://github.com/SchmollerLab/Cell_ACDC/blob/main/cellacdc/resources/icons/rip.svg
    :alt: Annotate as dead icon
    :height: 16px
    :width: 16px

.. |ExcludeFromAnalysis| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/3dcf5611281c35e3cf8b7676ca7c00c9b17ee8e7/cellacdc/resources/icons/bin.svg
    :target: https://github.com/SchmollerLab/Cell_ACDC/blob/main/cellacdc/resources/icons/bin.svg
    :alt: Exclude from analysis icon
    :height: 16px
    :width: 16px

.. |DeletionRegion| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/3dcf5611281c35e3cf8b7676ca7c00c9b17ee8e7/cellacdc/resources/icons/addDelRoi.svg
    :target: https://github.com/SchmollerLab/Cell_ACDC/blob/main/cellacdc/resources/icons/addDelRoi.svg
    :alt: Deletion region icon
    :height: 16px
    :width: 16px

.. |DelBorder| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/3dcf5611281c35e3cf8b7676ca7c00c9b17ee8e7/cellacdc/resources/icons/delBorderObj.svg
    :target: https://github.com/SchmollerLab/Cell_ACDC/blob/main/cellacdc/resources/icons/delBorderObj.svg
    :alt: Delete all objects touching ROI border icon
    :height: 16px
    :width: 16px

.. |ReinitLastSegm| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/3dcf5611281c35e3cf8b7676ca7c00c9b17ee8e7/cellacdc/resources/icons/reinitLastSegm.svg
    :target: https://github.com/SchmollerLab/Cell_ACDC/blob/main/cellacdc/resources/icons/reinitLastSegm.svg
    :alt: repeat segmentation icon
    :height: 16px
    :width: 16px

.. |Repeat-tracking| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/3dcf5611281c35e3cf8b7676ca7c00c9b17ee8e7/cellacdc/resources/icons/repeat-tracking.svg
    :target: https://github.com/SchmollerLab/Cell_ACDC/blob/main/cellacdc/resources/icons/repeat-tracking.svg
    :alt: Repeat tracking icon
    :height: 16px
    :width: 16px

.. |eye-plus| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/3dcf5611281c35e3cf8b7676ca7c00c9b17ee8e7/cellacdc/resources/icons/eye-plus.svg
    :target: https://github.com/SchmollerLab/Cell_ACDC/blob/main/cellacdc/resources/icons/eye-plus.svg
    :alt: eye-plus icon
    :height: 16px
    :width: 16px

* |eraser| **"Eraser"** and |brush| **"Brush"** function as you expect.
* |separate| **"Separation**" can be used to s**eparate two cells** which were not segmented properly.
* |EditID| **"Edit ID"** can be used to **change the ID** of a cell and mend tracking errors.
* |MergeIDs| **"Merge IDs"** for **merging two IDs** if a cell was segmented into two parts.
* |AnnotateAsDead| **"Annotate as dead"**, |ExcludeFromAnalysis| **"exclude from analysis"**, |DeletionRegion| **"deletion region"** and |DelBorder| "**delete all objects touching ROI border"** for **excluding cells** or regions from analysis.
* |Repeat-tracking| **"Repeat tracking"** and |reinitLastSegm| **"repeat segmentation"** for **repeating** the respective processes, which can be used to bring frame in line with previous frames.

**Important tips:**

* Cells with a **thick red contour** and **thick ID** are **new cells** which were not present in the previous frame.
* **Yellow contours** with a **yellow ID** and a question mark show the contours of cells which were present in the previous frame but are **missing** in the currently viewed frame.
* Most **key bindings** can be **viewed** and customized via the menu found in the **top ribbon "Settings" menu**. 
* **"H"**: **centre** the picture. Double pressing **"H"**: **resets zoom**.
* **"Alt+Click+Drag"**: **pan/move** image
* **middle mouse button** (Windows) or **Cmd+Click** (MacOS): **delete** a cell ID.
* **"Ctrl+P"**: Visualize **cell cycle annotations** in a **table**.
* **"Ctrl+L"**: **Relabel** object IDs sequentially (1,2,3...etc).
* **"Ctrl+F"**: **Search** and **highlight** specific object ID by typing its ID or search for a functionality in Cell-ACDC.
* **Right click** on any point in the picture to reveal **more options**. Most importantly, the option to show a **duplicate picture**. This is useful to both view the contours and the segmentation mask.
* **"Spacebar"**: **Hide/show contours** or **segmentation masks** on left image
* **Double tap a binding** for a tool to select the **"empowered" version**, which can **draw over any cells**. Otherwise, tools only influence the cell on which you start drawing. 
* **Shift while drawing with the brush** will force a **new ID** creation.
* You can use the **arrow keys** to **navigate** between frames.
* To **test** the available **segmentation models**, use the ``Segment`` menu.
* To **visualize** the **frames** of time-lapse data in a second window click on the |eye-plus| **"Slideshow"** button on the toolbar
* **Personalize settings** such as font Size, overlay colour and text's colour from the ``Edit`` menu.

Cell Cycle Annotation
~~~~~~~~~~~~~~~~~~~~~

After correcting all errors, change the mode to "Cell Cycle Analysis". You will be presented with a warning that suggests starting from the first frame, which you usually should heed. Important tools for CC-Ana:

.. |assign-motherbud| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/3dcf5611281c35e3cf8b7676ca7c00c9b17ee8e7/cellacdc/resources/icons/assign-motherbud.svg
    :target: https://github.com/SchmollerLab/Cell_ACDC/blob/main/cellacdc/resources/icons/assign-motherbud.svg
    :alt: Assign bud to mother icon
    :height: 16px
    :width: 16px

.. |history| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/3dcf5611281c35e3cf8b7676ca7c00c9b17ee8e7/cellacdc/resources/icons/history.svg
    :target: https://github.com/SchmollerLab/Cell_ACDC/blob/main/cellacdc/resources/icons/history.svg
    :alt: Annotate unknown history icon
    :height: 16px
    :width: 16px

.. |reinitCca| image:: https://raw.githubusercontent.com/SchmollerLab/Cell_ACDC/3dcf5611281c35e3cf8b7676ca7c00c9b17ee8e7/cellacdc/resources/icons/reinitCca.svg
    :target: https://github.com/SchmollerLab/Cell_ACDC/blob/main/cellacdc/resources/icons/reinitCca.svg
    :alt: Reinitialize cell cycle annotation icon
    :height: 16px
    :width: 16px

* |assign-motherbud| **"Assign bud to mother"** is used if automatic assignment is wrong. For this activate the tool, then press and hold the right mouse button on the bud, then drag to the mother and release.
* |history| **"Annotate unknown history"** can be used to annotate cells which have unknown history.
* |reinitCca| **"Reinitialize cell cycle annotation"** for running cell cycle annotation from this frame foreword to make them in line with current edits.
* **"Right click on mother/bud pair"** will **break the bond**. Right click **again** to **rebind** them. This needs to be done manually whenever a mother and bud separate.
  
After finishing annotating the first frame, you will be prompted to accept the current annotation. This is only to make sure that the initial annotations are correct.
entation and tracking

All functions
~~~~~~~~~~~~~

See the `GUI tools section <https://cell-acdc.readthedocs.io/en/latest/tooltips.html>`__ for a full run down of all tools.

``File → Load fluorescent images…``

    Used to **load additional images** (e.g., fluorescence signal).

    Loaded images will be used to **calculate metrics** such as mean, median, total amount etc. See this section for more details.

``Edit → Smart handling of enabling/disabling tracking``

    The GUI has built-in automatic tracking for time-lapse data with the following behaviour:

        * If tracking is active (Disable tracking checkbox on the toolbar is UNCHECKED): When you visit a frame that you have never visited before, objects will be **automatically tracked** compared to previous frame.
        * If tracking is deactivated (Disable tracking checkbox on the toolbar is CHECKED): When you visit a frame already visited before, it will **not** be tracked.
  
    You can disable this automatic behaviour by unchecking Smart handling of enabling/disabling tracking.

    When you disable smart handling, you can enforce tracking on all visited frames no matter if they were previously visited or not. To force this, use the "Disable tracking" checkbox on the toolbar.

.. tip:: 
    
    This is useful when you know you have to repeat tracking on already visited frames. 
    
``Image → Normalise intensities → …``

    You can choose to **normalise the intensities** of the displayed images (saved data will not be modified) with the following methods:

        * Do not normalise: Displays raw image.
        * Convert to floating point format with values [0, 1]: Simply converts image to **floating point**, no normalisation is involved.
        * Rescale to [0,1]: Intensities are first converted to **floating point** if needed and then **STRETCHED** to convert the entire [0,1] range.
        * Normalize by max value: Intensities are **divided by the max value**.

**Shared:**

* Top ribbon:
    * File: File manipulation menu with options to load different positions, saving etc.
        * New
        * Load folder...
        * Open image/video file...
        * Open Recent
        * Load older versions...
        * Save
        * Save as...
        * Save only segme file
        * Load fluorescence images...
        * Load different Position...
        * Exit 
    * Edit: Some edit settings
        * Customize keyboard shortcuts
        * Text annotation colour
        * Overlay colour
        * Edit cell cycle annotations
        * Smart handling of enabling/disabling tracking
        * Automatic zoom to all cells when pressing "Next/Previous"
    * View: Some view settings
        * View cell cycle annotations
        * Show segmentation image
        * Show duplicated left image
    * Image: Image viewing settings and options
        * Properties (from config files)
        * Filters
        * Normalize intensities
        * Invert black/white
        * Save labels colormap
        * Randomly shuffle colormap
        * Optimise colormap
        * Zoom to objects (shortcut: H key)
        * Zoom out (shortcut: double press H key)
    * Segment: Settings for re-segmentation
        * Segment displayed frame
        * Segment multiple frames
        * Random walker
        * Segmentation post- processing
        * Enable automatic segmentation
        * Relabel IDs sequentially
    * Tracking: Settings for re-tracking
        * Select real-time tracking algorithm
        * Repeat tracking on multiple frames
        * Repeat tracking on current frame...
    * Measurement: Settings for adding and managing custom measurements    
        * Set measurements
        * Add custom measurement
        * Add combined measurement
    * Settings: Settings for changing the behaviour of tools, including **warning behaviour** and **not disabling tools after usage** 
    * Mode: change the mode
        * Segmentation and Tracking, Cell cycle analysis, Viewer, Custom annotations
