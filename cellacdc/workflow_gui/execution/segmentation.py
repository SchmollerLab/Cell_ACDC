"""Runners of the segmentation cards: segment (model or thresholding),
post-process and track."""
from . import data as execution_data
from . import engine

WorkflowError = execution_data.WorkflowError
