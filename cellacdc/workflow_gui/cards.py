"""Workflow GUI cards: one `WorkflowBaseFunctions` subclass per card
type, which sets up, previews and reads the card's dialog.
"""
import inspect
import copy
import logging

from qtpy.QtWidgets import QApplication
from qtpy.QtGui import QPixmap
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

# Default for dialogs created without the window's logger (card previews)
_logger = logging.getLogger(__name__)


class WorkflowBaseFunctions():
    """Base class for workflow card widgets.
    
    This class provides a template for creating workflow cards that can be added
    to the workflow GUI. Subclasses should implement dryrunDialog() and 
    setupDialog() methods. This is the "functions" side of things, the dialogs
    themselves are defined separately.
    
    Attributes:
        title (str): Display title for the workflow card.
        posData: Position data for the workflow.
        all_inputs_uniform (bool): If True, set all accepted inputs are of the same shape.
            If False, inputs can be of different shapes.
    
    Example:
        class MyWorkflowCard(WorkflowBaseFunctions):
            def __init__(self):
                self.title = "My Workflow Step"
            
            def dryrunDialog(self, parent=None):
                return MyDialog(parent=parent)
            
            def setupDialog(self, parent=None):
                self.setAcceptedInputs({0: WorkflowImageDataClass()})
                self.setOutputs({0: WorkflowImageDataClass()})
                return MyDialog(parent=parent)
    """
    def __init__(self):
        """Initialize the base workflow functions class."""
    
    def setupDialog(self, parent=None, workflowGui=None, posData=None, logger=_logger):
        """Configure to return the dialog widget for the workflow card.
        
        Args:
            parent: Parent widget (optional).
            workflowGui: Reference to the main WorkflowGui instance (optional).
            posData: Position data object (optional).
        
        Returns:
            The dialog widget created by the subclass setupDialog method.
        """
        raise NotImplementedError("Subclasses must implement setupDialog to return the dialog widget.")
        

    def initializeDialog(self, dialog, parent=None, workflowGui=None, posData=None):
        """Configure a dialog after it has been created and assigned.

        Args:
            dialog: The dialog widget to configure.

            parent: Parent widget (optional).
            workflowGui: Reference to the main WorkflowGui instance (optional).
            posData: Position data object (optional).
        
        """
        raise NotImplementedError("Subclasses must implement initializeDialog to configure the dialog widget.")
    
    def dryrunDialog(self, parent=None, workflowGui=None, posData=None):
        """Create a dialog instance for preview rendering without displaying it.
        
        This method should return a dialog instance that can be rendered to
        generate a preview image for the workflow card. The dialog will not be
        shown, but should be fully configured to reflect the expected appearance
        based on the current state of the workflow.
        
        Args:
            parent: Parent widget (optional).
            workflowGui: Reference to the main WorkflowGui instance (optional).
            posData: Position data object (optional).
        """
        raise NotImplementedError("Subclasses must implement dryrunDialog to return the dialog widget.")
        
    def runDialog_cb(self, dialog):
        """Show the workflow dialog.
        
        Args:
            dialog: The dialog widget to display.
        """
        # The dialog is usually hidden (not destroyed) between openings.
        # Re-apply input-type dependent UI state right before showing.
        if hasattr(dialog, 'updatedInputTypes'):
            dialog.updatedInputTypes()
        dialog.show()
    
    def getDialogPreview(self, dialog):
        """Capture a screenshot of the dialog for preview display.
        
        Args:
            dialog: The dialog widget to capture.
        
        Returns:
            QPixmap: A scaled (220x110) screenshot of the dialog, or None if capture fails.
        """
        try:
            # Grab a screenshot of the dialog to update preview
            pix = dialog.grab().scaled(220, 110, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            return pix
        except Exception as e:
            # If screenshot fails, just leave preview as is
            _logger.warning(f"Failed to update preview after dialog close: {e}")
        return None
    
    def setupDialog_cb(self, parent=None, workflowGui=None, posData=None, logger=_logger, preInitWorkflow_res=None):
        """Setup the dialog with only the required parameters for setupDialog.
        
        This method inspects the setupDialog signature and passes only the
        parameters that are required by the subclass implementation.
        
        Args:
            parent: Parent widget (optional).
            workflowGui: Reference to the main WorkflowGui instance (optional).
            posData: Position data object (optional).
        
        Returns:
        """
        kwargs = {'parent': parent, 'workflowGui': workflowGui, 'posData': posData, 'preInitWorkflow_res': preInitWorkflow_res, 'logger': logger}
        kwargs_required = inspect.getfullargspec(self.setupDialog).args
        kwargs_to_pass = {k: v for k, v in kwargs.items() if k in kwargs_required}
        dialog = self.setupDialog(**kwargs_to_pass)
        return dialog

    def initializeDialog_cb(self, dialog, parent=None, workflowGui=None, posData=None, preInitWorkflow_res=None, logger=_logger):
        """Call initializeDialog with only the supported arguments."""
        kwargs = {
            'dialog': dialog,
            'parent': parent,
            'workflowGui': workflowGui,
            'posData': posData,
            'preInitWorkflow_res': preInitWorkflow_res,
            'logger': logger
        }
        kwargs_required = inspect.getfullargspec(self.initializeDialog).args
        kwargs_to_pass = {k: v for k, v in kwargs.items() if k in kwargs_required}
        self.initializeDialog(**kwargs_to_pass)
        # check for the common signals sigSetOutputs
        if hasattr(dialog, 'sigSetOutputs'):
            dialog.sigSetOutputs.connect(self.setOutputs)

    def renderDialogPreview(self, size=None, scale=(220, 110), parent=None, workflowGui=None, posData=None):
        """Render a preview image of the workflow dialog without displaying it.
        
        Creates a hidden dialog instance (dryrunDialog), captures a screenshot,
        and returns it at the specified scale. This is used to generate preview
            posData: Position data object (optional).
        
        Returns:
            QPixmap: A screenshot of the dialog scaled to the specified size,
                    or a light gray placeholder if rendering fails.
        """
        try:
            kwargs = {'parent': parent, 'workflowGui': workflowGui, 'posData': posData}
            kwargs_required = inspect.getfullargspec(self.dryrunDialog).args
            kwargs_to_pass = {k: v for k, v in kwargs.items() if k in kwargs_required}
            dialog = self.dryrunDialog(**kwargs_to_pass)
    
            if size is not None:
                dialog.setFixedSize(*size)  # Use fixed size instead of minimum

            dialog.setAttribute(Qt.WA_DontShowOnScreen, True)
            dialog.show()

            QApplication.processEvents()
            
            # Force layout update
            dialog.update()
            dialog.repaint()
            QApplication.processEvents()

            # Grab the dialog content
            pix = dialog.grab().scaled(220, 110, Qt.KeepAspectRatio, Qt.SmoothTransformation)

            dialog.close()
            dialog.deleteLater()

            return pix.scaled(*scale, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        except Exception as e:
            # Fallback: create a simple placeholder image
            _logger.warning(f"Failed to render dialog preview: {e}")
            pix = QPixmap(*scale)
            pix.fill(Qt.lightGray)
            return pix

    def updateInputTypes(self, dialog, input_types):
        """Handle changes to connected input types and notify the dialog.
        
        Updates the dialog's curr_input_types attribute and calls the dialog's
        updatedInputTypes() callback if it exists, allowing the dialog to
        respond to changes in the types currently flowing through its inputs.
        Re-applies current outputs through setOutputs() so cards that inherit
        metadata from input 0 can propagate SizeT/SizeZ changes downstream.
        
        Args:
            dialog: The dialog widget with input types.
            input_types (dict): Updated concrete input type mapping.
        """
        dialog.curr_input_types = input_types # currently connected input types
        if hasattr(dialog, 'updatedInputTypes'):
            dialog.updatedInputTypes()
        self._applyInputUniformityRules(dialog, input_types)
        # Trigger output re-evaluation so inherited SizeT/SizeZ is propagated
        # even for cards that do not explicitly react to input-type changes.
        if hasattr(self, 'getCurrentOutputs') and callable(self.getCurrentOutputs):
            current_outputs = self.getCurrentOutputs()
            if current_outputs is not None:
                self.setOutputs(copy.deepcopy(current_outputs))
            
    def _applyInputUniformityRules(self, dialog, input_types):
        # check for empty input_types
        if not input_types:
            return
        
        curr_accepted_inputs = dialog.curr_input_types_accepted
        if hasattr(self, 'all_inputs_uniform') and self.all_inputs_uniform:
            first_input = input_types[0] if 0 in input_types else None
            if first_input is not None:
                curr_accepted_inputs ={
                    idx: self._setInputMetadataUniform(
                        curr_accepted_inputs[idx],
                        size_t=first_input.SizeT,
                        size_z=first_input.SizeZ,
                        size_y=first_input.SizeY,
                        size_x=first_input.SizeX,
                    )
                    for idx in curr_accepted_inputs.keys()
                }
                
        if hasattr(self, 'all_time_inputs_uniform') and self.all_time_inputs_uniform:
            # if all time inputs are uniform, then all inputs are uniform
            first_input = input_types[0] if 0 in input_types else None
            if first_input is not None:
                curr_accepted_inputs ={
                    idx: self._setInputMetadataUniform(
                        curr_accepted_inputs[idx],
                        size_t=first_input.SizeT,
                        size_y=first_input.SizeY,
                        size_x=first_input.SizeX,
                    )
                    for idx in curr_accepted_inputs.keys()
                }
                
        if hasattr(self, 'if_0_3d_others_3d') and self.if_0_3d_others_3d:
            # if segm input has 3D, img has to be 3D. If segm is 2D, img can be 2D or 3D
            # overrides all_inputs_uniform for the first two inputs
            first_input = input_types[0] if 0 in input_types else None
            if (first_input is not None 
                and first_input.SizeZ is not None 
                and first_input.SizeZ > 1):
                for idx in list(curr_accepted_inputs.keys())[1:]:
                    accepted_input = curr_accepted_inputs[idx]
                    accepted_size_z = None
                    if isinstance(accepted_input, list):
                        for accepted_type in accepted_input:
                            accepted_size_z = getattr(accepted_type, 'SizeZ', None)
                            if accepted_size_z is not None:
                                break
                    else:
                        accepted_size_z = getattr(accepted_input, 'SizeZ', None)

                    curr_accepted_inputs[idx] = self._setInputMetadataUniform(
                        accepted_input,
                        size_z=accepted_size_z,
                        size_y=first_input.SizeY,
                        size_x=first_input.SizeX,
                    )
                    
        # check for changes compared to original accepted inputs.
        for idx in curr_accepted_inputs:
            if (idx not in dialog.curr_input_types_accepted 
                or dialog.curr_input_types_accepted[idx] != curr_accepted_inputs[idx]):
                self.setAcceptedInputs(curr_accepted_inputs)
                break
            
    def _setInputMetadataUniform(self, input_type_ls,
                                    size_t=None, size_z=None,
                                    size_y=None, size_x=None):
        """Set input metadata to be uniform for all inputs of a specific slot (input_ls).
        """
        was_list = isinstance(input_type_ls, list)
        if not was_list:
            input_type_ls = [input_type_ls]
        
        new_input_type_ls = []
        for input_type in input_type_ls:
            input_type_name = workflow_data_types.workflow_type_name(input_type)
            new_input_type_ls.append(workflow_data_types.make_workflow_data_class(
                input_type_name,
                SizeT=size_t, SizeZ=size_z,
                SizeY=size_y, SizeX=size_x,
            ))

        if was_list:
            return new_input_type_ls
        return new_input_type_ls[0]


class WorkflowCombineChannelsFunctions(WorkflowBaseFunctions):
    """Workflow card functions for combining and manipulating image channels.
    
    This workflow step allows users to combine multiple image or segmentation
    channels into a single output image through various mathematical operations.
    
    Attributes:
        combineChannelDialog: The dialog class for channel combination.
        title (str): Display title "Combine and manipulate channels".
    """
    
    def __init__(self) -> None:
        """Initialize the combine channels workflow."""
        self.combineChannelDialog = workflow_dialogs_preprocessing.CombineChannelsSetupDialogWorkflow
        self.card_key = 'combine_channels'
        self.title = "Combine and manipulate channels"
        # define input uniformity rules
        self.all_inputs_uniform = True
    
    def dryrunDialog(self, parent=None, workflowGui=None):
        """Create a dry-run dialog instance for preview rendering.
        
        Args:
            parent: Parent widget for the dialog.
            workflowGui: Reference to the main WorkflowGui instance.
        
        Returns:
            CombineChannelsSetupDialogWorkflow: Dialog instance for preview.
        """
        return self.combineChannelDialog(parent=workflowGui)
        
    def setupDialog(self, workflowGui=None, logger=_logger, posData=None):
        """Create the dialog for the workflow card.
        
        Sets up input/output types and connects signals for dynamic updates
        when the number of channels changes or the save mode is toggled.
        
        Args:
            workflowGui: Reference to the main WorkflowGui instance.
        
        Returns:
            CombineChannelsSetupDialogWorkflow: Configured dialog instance.
        """
        dialog = self.combineChannelDialog(parent=workflowGui, logger=logger)
        return dialog

    def initializeDialog(self, dialog, workflowGui=None):
        """Configure the combine channels card after dialog creation."""
        self.setAcceptedInputs({0: [workflow_data_types.WfImageDC(), workflow_data_types.WfSegmDC()]})
        self.setOutputs({0: workflow_data_types.WfImageDC()})
        dialog.sigNumStepsChanged.connect(self.numStepsChanged)
        dialog.sigOkClicked.connect(self.updatePreview)
        dialog.sigSaveAsSegmCheckboxToggled.connect(self.saveAsSegmCheckboxToggled)
        
    def numStepsChanged(self, num_steps):
        """Handle changes to the number of input channels.
        
        Updates the input definition to accept the new number of channels,
        each capable of being either image or segmentation type.
        
        Args:
            num_steps (int): New number of input channels.
        """
        inputs = {
            n: [workflow_data_types.WfImageDC(), workflow_data_types.WfSegmDC()]
            for n in range(num_steps)
        }
        self.setAcceptedInputs(inputs)
    
    def saveAsSegmCheckboxToggled(self, save_as_segm):
        """Handle toggling the save output as segmentation checkbox.
        
        Updates the output type based on whether the result should be
        treated as a segmentation or image.
        
        Args:
            save_as_segm (bool): True to save as segmentation, False for image.
        """
        out_data_class = workflow_data_types.WfSegmDC() if save_as_segm else workflow_data_types.WfImageDC()
        self.setOutputs({0: out_data_class})


class WorkflowInputSegmFunctions(WorkflowBaseFunctions):
    """Workflow card functions for selecting segmentation data input.
    
    This workflow step allows users to select which segmentation data
    to use as input for subsequent workflow operations.
    
    Attributes:
        inputDataDialog: The dialog class for data selection.
        title (str): Display title "Select segmentation data".
    """
    
    def __init__(self) -> None:
        """Initialize the segmentation input workflow."""
        self.inputDataDialog = workflow_dialogs_input_data.WorkflowInputDataDialog
        self.card_key = 'input_segmentation'
        self.title = "Select segmentation data"
        
    def dryrunDialog(self, workflowGui=None):
        """Create a dry-run dialog instance for preview rendering.
        
        Args:
            workflowGui: Reference to the main WorkflowGui instance.
        
        Returns:
            WorkflowInputDataDialog: Dialog instance for preview.
        """
        segm_options = workflowGui.segm_channels
        return self.inputDataDialog(segm_options, 'segmentation', parent=workflowGui)
    
    def setupDialog(self, workflowGui=None, logger=_logger, posData=None):
        """Create the dialog for the workflow card.
        
        Args:
            workflowGui: Reference to the main WorkflowGui instance.
        
        Returns:
            WorkflowInputDataDialog: Configured dialog instance.
        """
        segm_options = workflowGui.segm_channels
        dialog = self.inputDataDialog(segm_options, 'segmentation', 
                                      parent=workflowGui, 
                                      logger=logger, 
                                      posData=posData)
        return dialog

    def initializeDialog(self, dialog, workflowGui=None):
        """Configure the segmentation input card after dialog creation."""
        self.setAcceptedInputs()
        self.setOutputs({0: workflow_data_types.WfSegmDC()})
        dialog.sigOkClicked.connect(self.updatePreview)
        dialog.sigUpdateTitle.connect(self.updateTitle)
        dialog.sigSelectionInvalid.connect(self.notifySelectionInvalid)
        if hasattr(self, 'notifySelectionValid'):
            dialog.sigSelectionValid.connect(self.notifySelectionValid)


class WorkflowInputImgFunctions(WorkflowBaseFunctions):
    """Workflow card functions for selecting image data input.
    
    This workflow step allows users to select which image channel
    to use as input for subsequent workflow operations.
    
    Attributes:
        inputDataDialog: The dialog class for data selection.
        title (str): Display title "Select image data".
    """
    
    def __init__(self) -> None:
        """Initialize the image input workflow."""
        self.inputDataDialog = workflow_dialogs_input_data.WorkflowInputDataDialog
        self.card_key = 'input_image'
        self.title = "Select image data"
        
    def dryrunDialog(self, workflowGui=None):
        """Create a dry-run dialog instance for preview rendering.
        
        Args:
            workflowGui: Reference to the main WorkflowGui instance.
        
        Returns:
            WorkflowInputDataDialog: Dialog instance for preview.
        """
        img_options = workflowGui.img_channels
        return self.inputDataDialog(img_options, 'image', parent=workflowGui)
    
    def setupDialog(self, workflowGui=None, logger=_logger, posData=None):
        """Create the dialog for the workflow card.
        
        Args:
            workflowGui: Reference to the main WorkflowGui instance.
        
        Returns:
            WorkflowInputDataDialog: Configured dialog instance.
        """
        img_options = workflowGui.img_channels
        dialog = self.inputDataDialog(img_options, 'image', parent=workflowGui,
                                      logger=logger, posData=posData)
        return dialog

    def initializeDialog(self, dialog, workflowGui=None):
        """Configure the image input card after dialog creation."""
        self.setAcceptedInputs()
        self.setOutputs({0: workflow_data_types.WfImageDC()})
        dialog.sigOkClicked.connect(self.updatePreview)
        dialog.sigUpdateTitle.connect(self.updateTitle)
        dialog.sigSelectionInvalid.connect(self.notifySelectionInvalid)
        if hasattr(self, 'notifySelectionValid'):
            dialog.sigSelectionValid.connect(self.notifySelectionValid)


class WorkflowPreProcessFunctions(WorkflowBaseFunctions):
    """Workflow card functions for pre-processing image data."""

    def __init__(self) -> None:
        self.preprocessDialog = workflow_dialogs_preprocessing.PreProcessSetupDialogWorkflow
        self.card_key = 'preprocess_image'
        self.title = "Pre-process image"

    def dryrunDialog(self, parent=None, workflowGui=None):
        return self.preprocessDialog(parent=workflowGui)

    def setupDialog(self, workflowGui=None, logger=_logger):
        dialog = self.preprocessDialog(parent=workflowGui, logger=logger)
        return dialog

    def initializeDialog(self, dialog, workflowGui=None):
        self.setAcceptedInputs({0: workflow_data_types.WfImageDC()})
        self.setOutputs({0: workflow_data_types.WfImageDC()})
        dialog.sigOkClicked.connect(self.updatePreview)


class WorkflowZStackManipulationFunctions(WorkflowBaseFunctions):
    """Workflow card functions for manipulating z-stack dimensionality."""

    def __init__(self) -> None:
        self.zStackDialog = workflow_dialogs_preprocessing.ZStackManipulationDialogWorkflow
        self.card_key = 'zstack_manipulation'
        self.title = 'Z-stack manipulation'

    def dryrunDialog(self, workflowGui=None):
        return self.zStackDialog(parent=workflowGui)

    def setupDialog(self, workflowGui=None, logger=_logger, posData=None):
        dialog = self.zStackDialog(parent=workflowGui, logger=logger, posData=posData)
        return dialog

    def initializeDialog(self, dialog, workflowGui=None):
        self.setAcceptedInputs({0: [workflow_data_types.WfImageDC(), workflow_data_types.WfSegmDC()]})
        self.setOutputs({0: workflow_data_types.WfImageDC()})
        dialog.sigOkClicked.connect(self.updatePreview)
        dialog.sigSelectionInvalid.connect(self.notifySelectionInvalid)
        if hasattr(self, 'notifySelectionValid'):
            dialog.sigSelectionValid.connect(self.notifySelectionValid)


class WorkflowCropImagesFunctions(WorkflowBaseFunctions):
    """Workflow card functions for copying data-prep crop settings."""

    def __init__(self) -> None:
        self.cropDialog = workflow_dialogs_preprocessing.CropImagesDialogWorkflow
        self.card_key = 'crop_images'
        self.title = 'Crop images'

    def dryrunDialog(self, workflowGui=None):
        return self.cropDialog(parent=workflowGui)

    def setupDialog(self, workflowGui=None, logger=_logger, posData=None):
        dialog = self.cropDialog(parent=workflowGui, logger=logger, posData=posData)
        return dialog

    def initializeDialog(self, dialog, workflowGui=None):
        self.setAcceptedInputs({0: [workflow_data_types.WfImageDC(), workflow_data_types.WfSegmDC()]})
        self.setOutputs({0: workflow_data_types.WfImageDC()})
        dialog.sigOkClicked.connect(self.updatePreview)
        dialog.sigSelectionInvalid.connect(self.notifySelectionInvalid)
        if hasattr(self, 'notifySelectionValid'):
            dialog.sigSelectionValid.connect(self.notifySelectionValid)


class WorkflowPostProcessSegmFunctions(WorkflowBaseFunctions):
    """Workflow card functions for post-processing segmentation masks."""

    def __init__(self) -> None:
        self.postProcessDialog = workflow_dialogs_segmentation.PostProcessSegmDialogWorkflow
        self.card_key = 'postprocess_segmentation'
        self.title = "Post-process segmentation"
        self.all_inputs_uniform = True
        self.if_0_3d_others_3d = True
        # define input uniformity rules

    def dryrunDialog(self, workflowGui=None, posData=None):
        return self.postProcessDialog(posData=posData, parent=workflowGui)

    def setupDialog(self, workflowGui=None, posData=None, logger=_logger):
        dialog = self.postProcessDialog(
            posData=posData,
            parent=workflowGui,
            logger=logger,
        )
        return dialog

    def initializeDialog(self, dialog, workflowGui=None):
        self.setAcceptedInputs({0: workflow_data_types.WfSegmDC(), 1: workflow_data_types.WfMetricsDC()})
        self.setOutputs({0: workflow_data_types.WfSegmDC()})
        dialog.sigInputsChanged.connect(self.setAcceptedInputs)
        dialog.sigOkClicked.connect(self.updatePreview)


class WorkflowSetMeasurementsFunctions(WorkflowBaseFunctions):
    """Workflow card functions for selecting measurements to extract."""

    def __init__(self) -> None:
        self.measurementsDialog = workflow_dialogs_measurements.SetMeasurementsDialogWorkflow
        self.card_key = 'set_measurements'
        self.title = 'Set measurements'

    def dryrunDialog(self, workflowGui=None, posData=None):
        return self.measurementsDialog(posData=posData, parent=workflowGui)

    def setupDialog(self, workflowGui=None, posData=None, logger=_logger):
        dialog = self.measurementsDialog(
            posData=posData,
            parent=workflowGui,
            logger=logger,
        )
        return dialog

    def initializeDialog(self, dialog, workflowGui=None):
        self.setAcceptedInputs({0: workflow_data_types.WfSegmDC(), 1: workflow_data_types.WfImageDC()})
        self.setOutputs({0: workflow_data_types.WfMetricsDC(setMetrics=dialog.selectedMetrics())})
        dialog.sigInputsChanged.connect(self.setAcceptedInputs)
        dialog.sigSelectedMetricsChanged.connect(
            lambda: self.selectedMetricsChanged(dialog)
        )
        dialog.sigOkClicked.connect(self.updatePreview)

    def selectedMetricsChanged(self, dialog):
        self.setOutputs({0: workflow_data_types.WfMetricsDC(setMetrics=dialog.selectedMetrics())})


class SegmentFunctions(WorkflowBaseFunctions):
    """Workflow card functions for segmenting images.
    
    This workflow step allows users to segment images using a selected
    segmentation model. The workflow consists of two steps:
    1. Select a segmentation model (shown when card is dropped)
    2. Configure model parameters
    
    Attributes:
        title (str): Display title "Segment image".
        card_key (str): Unique key 'segment'.
    """
    
    def __init__(self):
        super().__init__()
        self.card_key = 'segment'
        self.title = "Segment image"
        
    def preInitWorkflowDialog(self, workflowGui=None):
        """Create and return the initial dialog shown when the card is dropped.
        
        This method is called before the main setupDialog and allows for a
        dedicated first-run experience. In this case, it shows the model
        selection dialog immediately when the card is added to the workflow,
        and crucially BEFORE the main params dialog is initialized.
        This instance should be reusable and not destroyed after selection.
        
        Args:
            workflowGui: Reference to the main WorkflowGui instance.
            _onDialogCancelled: Callback function to handle dialog cancellation.
        """
        window = dialogs_model_selection.QDialogSelectModel(parent=workflowGui, addSkipSegmButton=False)
        window.exec_()
        selectedModel = window.selectedModel if hasattr(window, 'selectedModel') else None
        window.deleteLater()  # Clean up the dialog instance after use
        if selectedModel in (None, 'Automatic thresholding', 'thresholding'):
            return selectedModel
        # Prepared here so that cancelling (e.g. the environment choice)
        # cancels the card; setupDialog reuses the parameters
        self._modelSpec = self._prepareModel(selectedModel, workflowGui)
        if self._modelSpec is None:
            return None
        return selectedModel

    def _prepareModel(self, model_name, workflowGui, logger=_logger):
        """Return `(init_params, segment_params, url)` of `model_name`, read
        in the model's environment like the segmentation module does
        (service/model_execution.py), or None if the user cancelled."""
        log_func = getattr(getattr(workflowGui, 'logger', None), 'info', logger.info)
        execution = model_execution.ModelExecution.for_qt(
            model_name, workflowGui, log_func=log_func
        )
        try:
            return execution.prepare()
        finally:
            # The card only needs the parameters: stop the worker that read them
            execution.cancel_preparation()
        
        
    def dryrunDialog(self, parent=None, workflowGui=None, posData=None):
        """Create a dry-run dialog instance for preview rendering.
        
        Args:
            parent: Parent widget for the dialog.
            workflowGui: Reference to the main WorkflowGui instance.
            posData: Position data object.
        
        Returns:
            SelectSegmDialogWorkflow: Dialog instance for preview.
        """
        return dialogs_model_selection.QDialogSelectModel(parent=workflowGui, addSkipSegmButton=False)
    
    def setupDialog(self, workflowGui=None, posData=None, logger=_logger, preInitWorkflow_res=None):
        """Create the dialog for the workflow card.
        
        Creates a ModelParamsDialogWorkflow that will be configured
        with the selected model's parameters.
        
        Args:
            workflowGui: Reference to the main WorkflowGui instance.
            posData: Position data object.
            logger: Logging function.
        
        Returns:
            ModelParamsDialogWorkflow: Configured dialog instance.
        """
        selected_model = preInitWorkflow_res
        if selected_model is None:
            # Card restoration can instantiate dialogs without pre-init payload.
            # Fall back to a deterministic built-in model.
            selected_model = 'thresholding'

        if selected_model == 'Automatic thresholding':
            selected_model = 'thresholding'
            
        if selected_model == 'thresholding':
            dialog = workflow_dialogs_segmentation.ThresholdSegmDialogWorkflow(parent=workflowGui, logger=logger)
            dialog.logger = logger
            return dialog

        spec = getattr(self, '_modelSpec', None)
        if spec is None:
            # Restored from a saved workflow: no model choice before
            spec = self._prepareModel(selected_model, workflowGui, logger)
        if spec is None:
            raise RuntimeError(
                f'Preparing the model "{selected_model}" was cancelled.'
            )
        init_params, segment_params, help_url = spec

        dialog = workflow_dialogs_segmentation.SegmModelParamsDialogWorkflow(
            init_params,
            segment_params,
            selected_model,
            parent=workflowGui,
            url=help_url,
            initLastParams=True,
            # posData=posData, # for sam, need to double check if 3d, timelapse or additional img input or 
            # segmFileEndnames=existing_segm_endnames,
            # df_metadata=posData.metadata_df,
            add_additional_segm_params=True,
            addPreProcessParams=False,
            addPostProcessParams=False,
            hideOnClosing=True,
            useInput2AsSecondChannelToggle=True,
        )

        dialog.logger = logger
        return dialog
    
    def initializeDialog(self, dialog, workflowGui=None):
        """Configure the segmentation card after dialog creation.
        
        Sets up input/output types and connects signals.
        
        Args:
            dialog: The ModelParamsDialogWorkflow to configure.
            workflowGui: Reference to the main WorkflowGui instance.
        """
        self.setAcceptedInputs({0: workflow_data_types.WfImageDC()})
        self.setOutputs({0: workflow_data_types.WfSegmDC()})
        dialog.sigOkClicked.connect(self.updatePreview)
        if hasattr(dialog, 'sigInputsChanged'):
            dialog.sigInputsChanged.connect(self.setAcceptedInputs)

    def getPreInitWorkflowRes(self, dialog=None):
        if dialog is None:
            return None
        return getattr(dialog, 'model_name', None)


class TrackingFunctions(WorkflowBaseFunctions):
    """Workflow card functions for tracking segmentation masks."""

    def __init__(self):
        super().__init__()
        self.card_key = 'track'
        self.title = 'Track segmentation'

    def _getSelectableTrackers(self):
        trackers = segm_models.get_list_of_trackers()
        if trackers:
            return trackers
        return ['No compatible trackers available']

    def preInitWorkflowDialog(self, workflowGui=None):
        trackers = segm_models.get_list_of_trackers()
        if not trackers:
            return None

        dialog = widgets_item_views.QDialogListbox(
            'Select tracker',
            'Select one of the following trackers:',
            trackers,
            multiSelection=False,
            parent=workflowGui,
            allowEmptySelection=False,
        )

        dialog.exec_()
        if dialog.cancel or not dialog.selectedItemsText:
            return None
        return dialog.selectedItemsText[0]

    def dryrunDialog(self, parent=None, workflowGui=None, posData=None):
        return widgets_item_views.QDialogListbox(
            'Select tracker',
            'Select one of the following trackers:',
            self._getSelectableTrackers(),
            multiSelection=False,
            parent=workflowGui,
            allowEmptySelection=False,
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
            dialog = workflow_dialogs_segmentation.BayesianTrackerDialogWorkflow(
                parent=workflowGui, posData=posData, logger=logger
            )
            dialog.logger = logger
            return dialog

        if selected_tracker == 'CellACDC':
            dialog = workflow_dialogs_segmentation.CellACDCTrackerDialogWorkflow(
                parent=workflowGui, logger=logger
            )
            dialog.logger = logger
            return dialog

        if selected_tracker == 'delta':
            dialog = workflow_dialogs_segmentation.DeltaTrackerDialogWorkflow(
                parent=workflowGui, posData=posData, logger=logger
            )
            dialog.logger = logger
            return dialog

        tracker_module = segm_models.import_tracker_module(selected_tracker)
        init_params, track_params = segm_models.getTrackerArgSpec(
            tracker_module, realTime=False
        )
        requires_input_image = segm_models.isIntensityImgRequiredForTracker(
            tracker_module
        )
        try:
            help_url = tracker_module.url_help()
        except Exception:
            help_url = None

        try:
            df_metadata = posData.metadata_df
        except Exception:
            df_metadata = None

        dialog = workflow_dialogs_segmentation.TrackingModelParamsDialogWorkflow(
            init_params,
            track_params,
            selected_tracker,
            parent=workflowGui,
            url=help_url,
            is_tracker=True,
            initLastParams=True,
            df_metadata=df_metadata,
            posData=posData,
            addPreProcessParams=False,
            addPostProcessParams=False,
            hideOnClosing=True,
            logger=logger,
            requiresInputImage=requires_input_image,
        )
        dialog.logger = logger
        return dialog

    def initializeDialog(self, dialog, workflowGui=None):
        inputs = {0: workflow_data_types.WfSegmDC()}
        if getattr(dialog, 'requiresInputImage', False):
            inputs[1] = workflow_data_types.WfImageDC()
        self.setAcceptedInputs(inputs)
        self.setOutputs({0: workflow_data_types.WfSegmDC()})
        dialog.sigOkClicked.connect(self.updatePreview)

    def getPreInitWorkflowRes(self, dialog=None):
        if dialog is None:
            return None
        return getattr(dialog, 'model_name', None)
