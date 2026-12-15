"""Data types that flow between workflow GUI cards (image, segmentation,
measurements) with their sizes; their `str` is the type name shown on the
card ports ('img', 'segm', 'metrics')."""
from dataclasses import dataclass


@dataclass(frozen=True)
class _WfSizedDC:
    SizeZ: int = None
    SizeT: int = None
    SizeY: int = None
    SizeX: int = None


@dataclass(frozen=True)
class WfImageDC(_WfSizedDC):
    color: str = 'blue'

    def __str__(self):
        return 'img'


@dataclass(frozen=True)
class WfSegmDC(_WfSizedDC):
    color: str = 'red'

    def __str__(self):
        return 'segm'


@dataclass(frozen=True)
class WfMetricsDC:
    setMetrics: list = None
    color: str = '#2e8b57'

    def __str__(self):
        return 'metrics'


def workflow_type_name(type_value):
    """Return the type name of a workflow data-class instance, else None."""
    return str(type_value) if is_workflow_data_class(type_value) else None


def make_workflow_data_class(
        type_name, SizeZ=None, SizeT=None, SizeY=None, SizeX=None,
        setMetrics=None
    ):
    """Create a workflow data class instance from its type name."""
    if type_name == 'metrics':
        return WfMetricsDC(setMetrics=setMetrics)
    sized_classes = {'img': WfImageDC, 'segm': WfSegmDC}
    if type_name not in sized_classes:
        raise ValueError(f'Unknown workflow data type {type_name!r}')
    return sized_classes[type_name](
        SizeZ=SizeZ, SizeT=SizeT, SizeY=SizeY, SizeX=SizeX
    )


def is_workflow_data_class(type_value):
    """Return True when value is a supported workflow data-class instance."""
    return isinstance(type_value, (WfImageDC, WfSegmDC, WfMetricsDC))
