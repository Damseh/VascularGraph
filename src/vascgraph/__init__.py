"""Turn 3D vessel maps into graphs with centrelines, radii and branch points.

>>> import vascgraph
>>> graph = vascgraph.extract("vessels.nii.gz")
>>> graph.save("vessels.csv")

A raw image needs one more step first: ``vascgraph.extract(vascgraph.segment("raw.nii.gz"))``.
"""

from importlib.metadata import PackageNotFoundError, version

from .extraction import Settings, extract
from .graph import VesselGraph, load
from .io import ChoiceNeeded, Volume, read_volume, supported_formats
from .segmentation import MODELS, download_weights, save_volume, segment
from .surface import SurfaceMesh
from .synthetic import synthetic_vessels
from .web import view

try:
    __version__ = version("vascgraph")
except PackageNotFoundError:  # running from a source folder that is not installed
    __version__ = "unknown"

__all__ = [
    "MODELS",
    "ChoiceNeeded",
    "Settings",
    "SurfaceMesh",
    "VesselGraph",
    "Volume",
    "download_weights",
    "extract",
    "load",
    "read_volume",
    "save_volume",
    "segment",
    "supported_formats",
    "synthetic_vessels",
    "view",
]
