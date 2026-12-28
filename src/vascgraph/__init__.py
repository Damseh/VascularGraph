"""Turn 3D vessel maps into graphs with centrelines, radii and branch points.

>>> import vascgraph
>>> graph = vascgraph.extract("vessels.nii.gz")
>>> graph.save("vessels.csv")

A raw image needs one more step first: ``vascgraph.extract(vascgraph.segment("raw.nii.gz"))``.
``vascgraph.process("raw.nii.gz", "results", segment="vesselfm")`` does both and saves the files.
"""

from importlib.metadata import PackageNotFoundError, version

from .assistant import Proposal, ask_ai
from .check import check
from .compare import compare
from .diadem import diadem
from .editing import edit, paint, remove_piece
from .extraction import Settings, extract
from .flow import DirectedGraph
from .graph import VesselGraph, load
from .io import ChoiceNeeded, Volume, read_volume, supported_formats
from .masking import apply_mask, read_mask
from .openings import Opening, suggest_openings
from .pipeline import Result, process, process_folder
from .samples import SAMPLES, sample, sample_mask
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
    "SAMPLES",
    "ChoiceNeeded",
    "DirectedGraph",
    "Opening",
    "Proposal",
    "Result",
    "Settings",
    "SurfaceMesh",
    "VesselGraph",
    "Volume",
    "apply_mask",
    "ask_ai",
    "check",
    "compare",
    "diadem",
    "download_weights",
    "edit",
    "extract",
    "load",
    "paint",
    "process",
    "process_folder",
    "read_mask",
    "read_volume",
    "remove_piece",
    "sample",
    "sample_mask",
    "save_volume",
    "segment",
    "suggest_openings",
    "supported_formats",
    "synthetic_vessels",
    "view",
]
