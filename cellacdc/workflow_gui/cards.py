"""Workflow GUI cards: one `WorkflowBaseFunctions` subclass per card
type, which sets up, previews and reads the card's dialog.
"""
import logging
import weakref

from qtpy.QtWidgets import QApplication
from qtpy.QtCore import Qt

from cellacdc.myutils import segm_models
from cellacdc.service import model_execution
from cellacdc.shared.dialogs import model_selection as dialogs_model_selection
from cellacdc.shared.widgets import item_views as widgets_item_views
from . import data_types as workflow_data_types
from .dialogs import input_data as workflow_dialogs_input_data
from .dialogs import segmentation as workflow_dialogs_segmentation
from .dialogs import preprocessing as workflow_dialogs_preprocessing
from .dialogs import measurements as workflow_dialogs_measurements
from .dialogs import saving as workflow_dialogs_saving
from .dialogs import preview as workflow_dialogs_preview

# Default for dialogs created without the window's logger (card previews)
_logger = logging.getLogger(__name__)


def thumbnail(pixmap):
    """`pixmap` scaled to fit the thumbnails of the cards (220 x 110)."""
    return pixmap.scaled(
        220, 110, Qt.KeepAspectRatio, Qt.SmoothTransformation
    )


def _with_sizes(accepted, **sizes):
    """`accepted` type (or each type of a list) rebuilt with only `sizes`
    (`SizeT`, `SizeZ`, `SizeY`, `SizeX`) set."""
    if isinstance(accepted, list):
        return [_with_sizes(accepted_type, **sizes) for accepted_type in accepted]
    return workflow_data_types.make_workflow_data_class(
        workflow_data_types.workflow_type_name(accepted), **sizes
    )


class WorkflowBaseFunctions():
    """Base class of the card types: the "functions" side of a card, the
    dialogs themselves are in `dialogs/`.

    A subclass sets `card_key` (saved in main.json), `title` (shown on the
    card, saved as its `kind`) and implements `dryrunDialog`, `setupDialog`
    and `initializeDialog`. Optionally, `preInitWorkflowDialog(workflowGui)`
    asks a choice (model, tracker) when the card is dropped: its result is
    passed to `setupDialog` as `preInitWorkflow_res` and saved with the card,
    None cancels the card.

    The card widget (`widgets.WorkflowCardZoneWidget`) sets the callbacks
    `setAcceptedInputs`, `setOutputs`, `getCurrentOutputs`, `updatePreview`,
    `updateTitle`, `notifySelectionInvalid` and `notifySelectionValid` on
    the instance.

    Attributes:
        all_inputs_uniform (bool): If True, every input accepts only the
            sizes of the type connected to input 0.
        previews_input (bool): If True (Preview card), the eye button
            previews the output connected to input 0 and the thumbnail
            shows the image that the preview window showed of it.
    """
    all_inputs_uniform = False
    previews_input = False

    def dryrunDialog(self, workflowGui=None, posData=None):
        """Return the dialog rendered (not shown) as the sidebar preview."""
        raise NotImplementedError

    def setupDialog(
            self, workflowGui=None, posData=None, logger=_logger,
            preInitWorkflow_res=None
        ):
        """Return the card's dialog."""
        raise NotImplementedError

    def initializeDialog(self, dialog):
        """Set the accepted inputs and the outputs, connect the card's own
        signals of `dialog`."""
        raise NotImplementedError

    def runDialog_cb(self, dialog):
        """Show the workflow dialog."""
        # The dialog is hidden (not destroyed) between openings: re-apply
        # the UI state that depends on the input types (only some dialogs)
        if hasattr(dialog, 'updatedInputTypes'):
            dialog.updatedInputTypes()
        dialog.show()

    def getDialogPreview(self, dialog):
        """Return a screenshot of `dialog` scaled to fit 220 x 110."""
        return thumbnail(dialog.grab())

    def setupDialog_cb(
            self, workflowGui=None, posData=None, logger=_logger,
            preInitWorkflow_res=None
        ):
        """Return the card's dialog (`setupDialog`)."""
        return self.setupDialog(
            workflowGui=workflowGui, posData=posData, logger=logger,
            preInitWorkflow_res=preInitWorkflow_res
        )

    def initializeDialog_cb(self, dialog):
        """`initializeDialog`, then connect the signals that several
        dialogs share."""
        self.initializeDialog(dialog)
        dialog.sigOkClicked.connect(self.updatePreview)
        # Only the dialogs whose selection changes the output type or can be
        # invalid (input data, z-stack manipulation, crop) have these
        if hasattr(dialog, 'sigSetOutputs'):
            dialog.sigSetOutputs.connect(self.setOutputs)
        if hasattr(dialog, 'sigSelectionInvalid'):
            dialog.sigSelectionInvalid.connect(self.notifySelectionInvalid)
            dialog.sigSelectionValid.connect(self.notifySelectionValid)

    def renderDialogPreview(self, workflowGui=None, posData=None):
        """Return the sidebar preview: `dryrunDialog` rendered off screen."""
        dialog = self.dryrunDialog(workflowGui=workflowGui, posData=posData)
        dialog.setAttribute(Qt.WA_DontShowOnScreen, True)
        dialog.show()
        QApplication.processEvents()
        # Force layout update
        dialog.update()
        dialog.repaint()
        QApplication.processEvents()
        preview = self.getDialogPreview(dialog)
        dialog.close()
        dialog.deleteLater()
        return preview

    def updateInputTypes(self, dialog, input_types):
        """Pass the types connected to the inputs (`input_types`, index ->
        type) to `dialog` and re-apply the outputs, so that the sizes they
        inherit from input 0 reach the cards downstream, also for cards
        whose dialog does not react to the input types."""
        dialog.curr_input_types = input_types
        if hasattr(dialog, 'updatedInputTypes'):
            dialog.updatedInputTypes()
        self._applyInputUniformityRules(dialog, input_types)
        self.setOutputs(self.getCurrentOutputs())

    def _applyInputUniformityRules(self, dialog, input_types):
        first_input = input_types.get(0)
        # Unconnected, or measurements (no sizes): a wrong type that the
        # workflow validation reports
        sized_types = (workflow_data_types.WfImageDC, workflow_data_types.WfSegmDC)
        if not self.all_inputs_uniform or not isinstance(first_input, sized_types):
            return

        accepted = dialog.curr_input_types_accepted
        uniform = {
            idx: _with_sizes(
                accepted_type,
                SizeT=first_input.SizeT, SizeZ=first_input.SizeZ,
                SizeY=first_input.SizeY, SizeX=first_input.SizeX,
            )
            for idx, accepted_type in accepted.items()
        }
        if uniform != accepted:
            self.setAcceptedInputs(uniform)


class WorkflowCombineChannelsFunctions(WorkflowBaseFunctions):
    """Workflow card functions for combining and manipulating image channels.

    This workflow step allows users to combine multiple image or segmentation
    channels into a single output image through various mathematical operations.
    """
    card_key = 'combine_channels'
    title = "Combine and manipulate channels"
    all_inputs_uniform = True

    def dryrunDialog(self, workflowGui=None, posData=None):
        return workflow_dialogs_preprocessing.CombineChannelsSetupDialogWorkflow(
            parent=workflowGui
        )

    def setupDialog(
            self, workflowGui=None, posData=None, logger=_logger,
            preInitWorkflow_res=None
        ):
        return workflow_dialogs_preprocessing.CombineChannelsSetupDialogWorkflow(
            parent=workflowGui
        )

    def initializeDialog(self, dialog):
        self.numStepsChanged(1)
        self.setOutputs({0: workflow_data_types.WfImageDC()})
        dialog.sigNumStepsChanged.connect(self.numStepsChanged)
        dialog.sigSaveAsSegmCheckboxToggled.connect(self.saveAsSegmCheckboxToggled)

    def numStepsChanged(self, num_steps):
        """Accept `num_steps` inputs, each an image or a segmentation."""
        self.setAcceptedInputs({
            n: [workflow_data_types.WfImageDC(), workflow_data_types.WfSegmDC()]
            for n in range(num_steps)
        })

    def saveAsSegmCheckboxToggled(self, save_as_segm):
        """Output a segmentation if `save_as_segm`, else an image."""
        out_data_class = workflow_data_types.WfSegmDC() if save_as_segm else workflow_data_types.WfImageDC()
        self.setOutputs({0: out_data_class})


class _WorkflowInputFunctions(WorkflowBaseFunctions):
    """Base of the input cards: the subclass sets `data_type` ('image' or
    'segmentation') and `output_type` (the data class of its output)."""

    def _dialog(self, workflowGui, **kwargs):
        if self.data_type == 'image':
            options = workflowGui.img_channels
        else:
            options = workflowGui.segm_channels
        return workflow_dialogs_input_data.WorkflowInputDataDialog(
            options, self.data_type, parent=workflowGui, **kwargs
        )

    def dryrunDialog(self, workflowGui=None, posData=None):
        return self._dialog(workflowGui)

    def setupDialog(
            self, workflowGui=None, posData=None, logger=_logger,
            preInitWorkflow_res=None
        ):
        return self._dialog(workflowGui, logger=logger, posData=posData)

    def initializeDialog(self, dialog):
        self.setAcceptedInputs()
        self.setOutputs({0: self.output_type()})
        dialog.sigUpdateTitle.connect(self.updateTitle)


class WorkflowInputSegmFunctions(_WorkflowInputFunctions):
    """Workflow card functions for selecting segmentation data input.

    This workflow step allows users to select which segmentation data
    to use as input for subsequent workflow operations.
    """
    card_key = 'input_segmentation'
    title = "Select segmentation data"
    data_type = 'segmentation'
    output_type = workflow_data_types.WfSegmDC


class WorkflowInputImgFunctions(_WorkflowInputFunctions):
    """Workflow card functions for selecting image data input.

    This workflow step allows users to select which image channel
    to use as input for subsequent workflow operations.
    """
    card_key = 'input_image'
    title = "Select image data"
    data_type = 'image'
    output_type = workflow_data_types.WfImageDC


class WorkflowPreProcessFunctions(WorkflowBaseFunctions):
    """Workflow card functions for pre-processing image data."""
    card_key = 'preprocess_image'
    title = "Pre-process image"

    def dryrunDialog(self, workflowGui=None, posData=None):
        return workflow_dialogs_preprocessing.PreProcessSetupDialogWorkflow(
            parent=workflowGui
        )

    def setupDialog(
            self, workflowGui=None, posData=None, logger=_logger,
            preInitWorkflow_res=None
        ):
        return workflow_dialogs_preprocessing.PreProcessSetupDialogWorkflow(
            parent=workflowGui, logger=logger
        )

    def initializeDialog(self, dialog):
        self.setAcceptedInputs({0: workflow_data_types.WfImageDC()})
        self.setOutputs({0: workflow_data_types.WfImageDC()})


class WorkflowZStackManipulationFunctions(WorkflowBaseFunctions):
    """Workflow card functions for manipulating z-stack dimensionality."""
    card_key = 'zstack_manipulation'
    title = 'Z-stack manipulation'

    def dryrunDialog(self, workflowGui=None, posData=None):
        return workflow_dialogs_preprocessing.ZStackManipulationDialogWorkflow(
            parent=workflowGui
        )

    def setupDialog(
            self, workflowGui=None, posData=None, logger=_logger,
            preInitWorkflow_res=None
        ):
        return workflow_dialogs_preprocessing.ZStackManipulationDialogWorkflow(
            parent=workflowGui, logger=logger, posData=posData
        )

    def initializeDialog(self, dialog):
        self.setAcceptedInputs({0: [workflow_data_types.WfImageDC(), workflow_data_types.WfSegmDC()]})
        self.setOutputs({0: workflow_data_types.WfImageDC()})


class WorkflowCropImagesFunctions(WorkflowBaseFunctions):
    """Workflow card functions for copying data-prep crop settings."""
    card_key = 'crop_images'
    title = 'Crop images'

    def dryrunDialog(self, workflowGui=None, posData=None):
        return workflow_dialogs_preprocessing.CropImagesDialogWorkflow(
            parent=workflowGui
        )

    def setupDialog(
            self, workflowGui=None, posData=None, logger=_logger,
            preInitWorkflow_res=None
        ):
        return workflow_dialogs_preprocessing.CropImagesDialogWorkflow(
            parent=workflowGui, logger=logger, posData=posData
        )

    def initializeDialog(self, dialog):
        self.setAcceptedInputs({0: [workflow_data_types.WfImageDC(), workflow_data_types.WfSegmDC()]})
        self.setOutputs({0: workflow_data_types.WfImageDC()})


class WorkflowPostProcessSegmFunctions(WorkflowBaseFunctions):
    """Workflow card functions for post-processing segmentation masks."""
    card_key = 'postprocess_segmentation'
    title = "Post-process segmentation"
    all_inputs_uniform = True

    def dryrunDialog(self, workflowGui=None, posData=None):
        return workflow_dialogs_segmentation.PostProcessSegmDialogWorkflow(
            parent=workflowGui
        )

    def setupDialog(
            self, workflowGui=None, posData=None, logger=_logger,
            preInitWorkflow_res=None
        ):
        return workflow_dialogs_segmentation.PostProcessSegmDialogWorkflow(
            parent=workflowGui
        )

    def initializeDialog(self, dialog):
        self.setAcceptedInputs({0: workflow_data_types.WfSegmDC(), 1: workflow_data_types.WfMetricsDC()})
        self.setOutputs({0: workflow_data_types.WfSegmDC()})


class WorkflowSetMeasurementsFunctions(WorkflowBaseFunctions):
    """Workflow card functions for selecting measurements to extract."""
    card_key = 'set_measurements'
    title = 'Set measurements'

    def dryrunDialog(self, workflowGui=None, posData=None):
        return workflow_dialogs_measurements.SetMeasurementsDialogWorkflow(
            posData=posData, parent=workflowGui
        )

    def setupDialog(
            self, workflowGui=None, posData=None, logger=_logger,
            preInitWorkflow_res=None
        ):
        return workflow_dialogs_measurements.SetMeasurementsDialogWorkflow(
            posData=posData, parent=workflowGui
        )

    def initializeDialog(self, dialog):
        self.setAcceptedInputs({0: workflow_data_types.WfSegmDC(), 1: workflow_data_types.WfImageDC()})
        self.selectedMetricsChanged(dialog)
        dialog.sigInputsChanged.connect(self.setAcceptedInputs)
        dialog.sigSelectedMetricsChanged.connect(
            lambda: self.selectedMetricsChanged(dialog)
        )

    def selectedMetricsChanged(self, dialog):
        self.setOutputs({0: workflow_data_types.WfMetricsDC(setMetrics=dialog.selectedMetrics())})


class SegmentFunctions(WorkflowBaseFunctions):
    """Workflow card functions for segmenting images.

    This workflow step allows users to segment images using a selected
    segmentation model. The workflow consists of two steps:
    1. Select a segmentation model (shown when card is dropped)
    2. Configure model parameters
    """
    card_key = 'segment'
    title = "Segment image"
    # {workflow window: {model name: (init_params, segment_params, url)}}:
    # the cards rebuilt by undo/redo or loading reuse the parameters read in
    # the window (no new worker, no environment question)
    _modelSpecs = weakref.WeakKeyDictionary()

    def preInitWorkflowDialog(self, workflowGui=None):
        """Return the model chosen when the card is dropped (None cancels
        the card)."""
        window = dialogs_model_selection.QDialogSelectModel(parent=workflowGui, addSkipSegmButton=False)
        window.exec_()
        # Not set when the window is closed with its title bar button
        selectedModel = getattr(window, 'selectedModel', None)
        window.deleteLater()
        if selectedModel in (None, 'Automatic thresholding', 'thresholding'):
            return selectedModel
        # Prepared here so that cancelling (e.g. the environment choice)
        # cancels the card; setupDialog reuses the parameters
        spec = self._prepareModel(selectedModel, workflowGui)
        if spec is None:
            return None
        self._modelSpecs.setdefault(workflowGui, {})[selectedModel] = spec
        return selectedModel

    def _prepareModel(self, model_name, workflowGui):
        """Return `(init_params, segment_params, url)` of `model_name`, read
        in the model's environment like the segmentation module does
        (service/model_execution.py), or None if the user cancelled."""
        execution = model_execution.ModelExecution.for_qt(
            model_name, workflowGui, log_func=workflowGui.logger.info
        )
        try:
            return execution.prepare()
        finally:
            # The card only needs the parameters: stop the worker that read them
            execution.cancel_preparation()

    def dryrunDialog(self, workflowGui=None, posData=None):
        return dialogs_model_selection.QDialogSelectModel(parent=workflowGui, addSkipSegmButton=False)

    def setupDialog(
            self, workflowGui=None, posData=None, logger=_logger,
            preInitWorkflow_res=None
        ):
        """Return the thresholding dialog or the parameters dialog of the
        model chosen in `preInitWorkflowDialog`."""
        selected_model = preInitWorkflow_res
        # None: card restored without its model choice (not in main.json)
        if selected_model in (None, 'Automatic thresholding', 'thresholding'):
            return workflow_dialogs_segmentation.ThresholdSegmDialogWorkflow(
                parent=workflowGui
            )

        specs = self._modelSpecs.setdefault(workflowGui, {})
        if selected_model not in specs:
            # Loaded from a saved workflow: not prepared in this window yet
            spec = self._prepareModel(selected_model, workflowGui)
            if spec is None:
                raise RuntimeError(
                    f'Preparing the model "{selected_model}" was cancelled.'
                )
            specs[selected_model] = spec
        init_params, segment_params, help_url = specs[selected_model]

        return workflow_dialogs_segmentation.SegmModelParamsDialogWorkflow(
            init_params,
            segment_params,
            selected_model,
            parent=workflowGui,
            url=help_url,
            initLastParams=True,
            # No posData when the workflow has no images
            df_metadata=None if posData is None else posData.metadata_df,
            add_additional_segm_params=True,
            addPreProcessParams=False,
            addPostProcessParams=False,
            hideOnClosing=True,
            useInput2AsSecondChannelToggle=True,
        )

    def initializeDialog(self, dialog):
        self.setAcceptedInputs({0: workflow_data_types.WfImageDC()})
        self.setOutputs({0: workflow_data_types.WfSegmDC()})
        # The model parameters dialog (not the thresholding one) can ask
        # for a second input
        if hasattr(dialog, 'sigInputsChanged'):
            dialog.sigInputsChanged.connect(self.setAcceptedInputs)


class TrackingFunctions(WorkflowBaseFunctions):
    """Workflow card functions for tracking segmentation masks."""
    card_key = 'track'
    title = 'Track segmentation'

    def preInitWorkflowDialog(self, workflowGui=None):
        """Return the tracker chosen when the card is dropped (None cancels
        the card)."""
        # Built here, where it is read by index, so that
        # test_single_choices_read_by_index_require_a_selection sees it
        dialog = widgets_item_views.QDialogListbox(
            'Select tracker',
            'Select one of the following trackers:',
            segm_models.get_list_of_trackers(),
            multiSelection=False,
            parent=workflowGui,
            allowEmptySelection=False,
        )
        dialog.exec_()
        if dialog.cancel:
            return None
        return dialog.selectedItemsText[0]

    def dryrunDialog(self, workflowGui=None, posData=None):
        return widgets_item_views.QDialogListbox(
            'Select tracker',
            'Select one of the following trackers:',
            segm_models.get_list_of_trackers(),
            multiSelection=False,
            parent=workflowGui,
        )

    def setupDialog(
            self, workflowGui=None, posData=None, logger=_logger,
            preInitWorkflow_res=None
        ):
        selected_tracker = preInitWorkflow_res
        if selected_tracker is None:
            # Card restoration without pre-init payload: a bundled tracker,
            # the first of the list (BABY) installs its package on import
            selected_tracker = 'CellACDC'

        if selected_tracker == 'BayesianTracker':
            return workflow_dialogs_segmentation.BayesianTrackerDialogWorkflow(
                parent=workflowGui, posData=posData
            )
        if selected_tracker == 'CellACDC':
            return workflow_dialogs_segmentation.CellACDCTrackerDialogWorkflow(
                parent=workflowGui
            )
        if selected_tracker == 'delta':
            return workflow_dialogs_segmentation.DeltaTrackerDialogWorkflow(
                parent=workflowGui, posData=posData
            )

        tracker_module = segm_models.import_tracker_module(selected_tracker)
        init_params, track_params = segm_models.getTrackerArgSpec(
            tracker_module, realTime=False
        )
        return workflow_dialogs_segmentation.TrackingModelParamsDialogWorkflow(
            init_params,
            track_params,
            selected_tracker,
            parent=workflowGui,
            # Only some tracker modules have `url_help`
            url=getattr(tracker_module, 'url_help', lambda: None)(),
            is_tracker=True,
            initLastParams=True,
            # No posData when the workflow has no images
            df_metadata=None if posData is None else posData.metadata_df,
            posData=posData,
            addPreProcessParams=False,
            addPostProcessParams=False,
            hideOnClosing=True,
            requiresInputImage=segm_models.isIntensityImgRequiredForTracker(
                tracker_module
            ),
        )

    def initializeDialog(self, dialog):
        inputs = {0: workflow_data_types.WfSegmDC()}
        if dialog.requiresInputImage:
            inputs[1] = workflow_data_types.WfImageDC()
        self.setAcceptedInputs(inputs)
        self.setOutputs({0: workflow_data_types.WfSegmDC()})


class _WorkflowSaveFunctions(WorkflowBaseFunctions):
    """Base of the save cards (no outputs): the subclass sets
    `dialog_class` and implements `acceptedInputs`."""

    def dryrunDialog(self, workflowGui=None, posData=None):
        return self.dialog_class(workflowGui, posData=posData)

    def setupDialog(
            self, workflowGui=None, posData=None, logger=_logger,
            preInitWorkflow_res=None
        ):
        return self.dialog_class(workflowGui, posData=posData)

    def initializeDialog(self, dialog):
        self.setAcceptedInputs(self.acceptedInputs())
        self.setOutputs()


class SaveImageFunctions(_WorkflowSaveFunctions):
    """Save the image as a new channel (.tif file) into each Position."""
    card_key = 'save_image'
    title = 'Save image'
    dialog_class = workflow_dialogs_saving.SaveImageDialogWorkflow

    def acceptedInputs(self):
        return {0: workflow_data_types.WfImageDC()}


class SaveSegmentationFunctions(_WorkflowSaveFunctions):
    """Save the segmentation (.npz file) into each Position, with its
    measurements (optional input 2) in its acdc_output table."""
    card_key = 'save_segmentation'
    title = 'Save segmentation'
    dialog_class = workflow_dialogs_saving.SaveSegmDialogWorkflow

    def acceptedInputs(self):
        return {
            0: workflow_data_types.WfSegmDC(),
            1: workflow_data_types.WfMetricsDC(),
        }


class PreviewFunctions(WorkflowBaseFunctions):
    """Show the data connected to its input in the preview window.

    The card's eye button opens the preview window; runs of the workflow
    skip the card.
    """
    card_key = 'preview'
    title = 'Preview'
    previews_input = True

    def dryrunDialog(self, workflowGui=None, posData=None):
        return workflow_dialogs_preview.PreviewDialogWorkflow(parent=workflowGui)

    def setupDialog(
            self, workflowGui=None, posData=None, logger=_logger,
            preInitWorkflow_res=None
        ):
        return workflow_dialogs_preview.PreviewDialogWorkflow(parent=workflowGui)

    def initializeDialog(self, dialog):
        self.setAcceptedInputs({0: [
            workflow_data_types.WfImageDC(), workflow_data_types.WfSegmDC(),
            workflow_data_types.WfMetricsDC(),
        ]})
        self.setOutputs()

    def initializeDialog_cb(self, dialog):
        # Without the thumbnail update on OK: the dialog changes nothing,
        # the thumbnail keeps the image shown (the first OK sets it,
        # `WorkflowCardZoneWidget._onDialogAccepted`)
        self.initializeDialog(dialog)

    def updateInputTypes(self, dialog, input_types):
        super().updateInputTypes(dialog, input_types)
        # Another output connected (or its type changed): the image shown
        # may not be the input's anymore
        self.updatePreview()
