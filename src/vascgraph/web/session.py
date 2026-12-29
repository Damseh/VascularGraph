"""What the browser interface works on: one volume, its vessel map and its graph."""

from __future__ import annotations

import gzip
import io
import json
import os
import shutil
import struct
import tempfile
import threading
import warnings
import weakref
import zipfile
from copy import copy
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .. import assistant, editing, extraction
from .. import io as files
from ..flow import DirectedGraph, check_marks, check_notes
from ..graph import VesselGraph, load
from ..masking import cut, read_mask
from ..openings import VESSELS, suggest_openings
from ..readers.base import TOPS, ChoiceNeeded, Volume, check_spacing, top_side, unit_name
from . import flow as flows
from . import measure
from .pyramid import Pyramid, look

_HEADERS = (".hdr", ".nhdr", ".mhd", ".oif")  # files that name a second file with the voxels
_MARKS = ("sources", "sinks", "levels_from", "openings")
_MOST_UNDONE = 100  # changes that can be undone, on the map and on the graph
_SHOWN = (OSError, ValueError, TypeError, ImportError, RuntimeError, MemoryError, KeyError)


class Stopped(Exception):
    """The user pressed Stop."""


class ChoiceNeededRaw(Exception):
    """A .raw file has no header, so the page must ask for its size and type."""


class Busy(RuntimeError):
    pass


class Layer:
    """A volume that can be shown. ``origin`` is the place of its first voxel, as x, y, z."""

    def __init__(self, volume, spacing, origin, pyramid):
        self.volume, self.spacing, self.origin, self.pyramid = volume, spacing, origin, pyramid


def _graph_top(graph) -> str:
    z = graph.positions[:, 2] if graph.n_nodes else np.zeros(1)
    return top_side(None, graph.unit, float(np.ptp(z)))


class Session:
    def __init__(self):
        self.folder = tempfile.mkdtemp(prefix="vascgraph-app-")
        self._clean = weakref.finalize(self, shutil.rmtree, self.folder, ignore_errors=True)
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._ids = 0
        self.busy: dict | None = None
        self.error: str | None = None
        self.notes: list[str] = []
        self.choice: dict | None = None
        self.smooth = 1.0  # how smooth the vessels are drawn
        self._clear()

    def _clear(self):
        self.source: dict | None = None  # what the open file says
        self.volume: Volume | None = None
        self.mask: Volume | None = None
        self.inside: np.ndarray | None = None  # the part of the volume that the mask keeps
        self.layers: dict[str, tuple[int, Layer]] = {}
        self.made: VesselGraph | None = None  # the graph as it was made or opened
        self.graph: VesselGraph | None = (
            None  # the same, or its largest part, or with nodes at equal distances
        )
        self.graph_id = 0
        self.graph_file: str | None = None  # the file of the graph, when it was opened and not made here
        self.vessels: dict | None = None
        self.drawing: dict | None = None
        self.flow: DirectedGraph | None = (
            None  # the graph with directions, once its sources or sinks are known
        )
        self.flow_id = 0
        self.flow_drawing: dict | None = None
        self.proposal: dict | None = None  # what the AI model proposed, for the user to check
        self.proposal_id = 0
        self._map_from = None  # the settings that made the vessel map
        self._map_how = None  # the same, for the notes in the graph
        self.map_start: dict | None = None  # where the vessel map that is changed by hand came from
        self.map_version = 0
        self.map_edits: list[dict] = []
        self.map_undo: list[tuple] = []  # box, voxels before as bits, and the change
        self.map_redo: list[tuple] = []
        self.made_id = 0  # a graph that was made or opened, however often it was changed since
        self.graph_undo: list[tuple] = []  # the graph before a change, and the graph that the change made
        self.graph_redo: list[tuple] = []
        self.edits_opened = 0  # changes that a saved graph already had

    def _id(self):
        self._ids += 1
        return self._ids

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(10)
        self._clear()
        self._clean()

    # ---- running work in the background

    def _start(self, stage, work):
        with self._lock:
            if self.busy:
                raise Busy("something is still running")
            self._stop.clear()
            self.busy, self.error, self.notes, self.choice = (
                dict(stage=stage, done=0, total=0),
                None,
                [],
                None,
            )

        def run():
            error = choice = None
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always", UserWarning)
                try:
                    work()
                except Stopped:
                    error = "Stopped."
                except ChoiceNeededRaw:
                    choice = dict(option="raw", choices=[])
                except ChoiceNeeded as e:
                    choice = dict(option=e.option, choices=e.choices)
                except _SHOWN as e:
                    error = str(e) or type(e).__name__
                    if isinstance(e, MemoryError):
                        error = "This computer has too little free memory for this step. Try a smaller crop."
                except Exception as e:  # noqa: BLE001 - the page must hear of every failure
                    error = f"{type(e).__name__}: {e}"
            with self._lock:
                said = [str(w.message) for w in said if w.category is UserWarning]
                # the page shows a download as progress, and asks for a missing voxel size itself
                self.notes = [t for t in dict.fromkeys(said) if not t.startswith("downloading ")]
                self.error, self.choice, self.busy = error, choice, None

        self._thread = threading.Thread(target=run, daemon=True, name="vascgraph-work")
        self._thread.start()

    def progress(self, stage, done, total):
        if self._stop.is_set():
            raise Stopped
        self.busy = dict(stage=stage, done=int(done), total=int(total))

    def stop(self):
        self._stop.set()

    def wait(self, timeout=None):
        if self._thread:
            self._thread.join(timeout)

    # ---- opening

    def open(self, path, **options):
        self._start("Opening the file", lambda: self._open(Path(path).expanduser(), options))

    def _open(self, path, options):
        if path.suffix.lower() in (".npz", ".json") and path.is_file():
            graph = _saved_graph(path)
            if graph is not None:
                with self._lock:
                    # a graph goes with the volume that is open when it lies inside that volume
                    if not (self.source and self._fits(graph)):
                        self._clear()
                        self.source = self._graph_source(graph, path.name)
                self._new_graph(graph)
                self.graph_file = path.name
                return
        spacing, unit = options.pop("spacing", None), options.pop("unit", None)
        options = {k: v for k, v in options.items() if v is not None}
        if path.suffix.lower() == ".raw" and path.is_file() and "shape" not in options:
            raise ChoiceNeededRaw
        volume = files.read_volume(path, **options)
        self._show_volume(volume, spacing, unit)
        self.source["read"] = options

    def _fits(self, graph):
        if not self.volume or not graph.n_nodes:
            return False
        size = np.array(self.volume.data.shape[::-1]) * self.source["spacing"]
        return bool(
            (graph.positions.min(0) > -size * 0.02).all() and (graph.positions.max(0) < size * 1.02).all()
        )

    def show(self, volume=None, graph=None, mask=None, mask_grow=0):
        """Show objects of the Python session."""

        def work():
            if volume is not None:
                v = volume
                if isinstance(v, (str, os.PathLike)):
                    v = files.read_volume(v)
                elif not isinstance(v, Volume):
                    v = Volume(np.asarray(v))
                self._show_volume(v)
            if mask is not None:
                if self.volume is None:
                    raise ValueError("a mask needs a volume")
                m = files.read_volume(mask) if isinstance(mask, (str, os.PathLike)) else mask
                self._show_mask(
                    m if isinstance(m, Volume) else Volume(np.asarray(m), name="mask"),
                    _distance(mask_grow),
                    {},
                )
            if graph is not None:
                g = load(graph) if isinstance(graph, (str, os.PathLike)) else graph
                if not self.source:
                    self.source = self._graph_source(g, "graph")
                self._new_graph(g)

        self._start("Opening the file", work)

    def _show_volume(self, volume, spacing=None, unit=None):
        found = look(volume.data)
        known = volume.spacing is not None
        spacing = check_spacing(spacing) if spacing else volume.spacing or (1.0, 1.0, 1.0)
        unit = unit_name(unit) if unit else volume.unit if known else "voxel"
        kind = "map" if found["is_map"] else "raw"
        layer = self._layer(volume, spacing, kind, found)
        with self._lock:
            self._clear()
            self.volume = volume
            self.source = dict(
                name=volume.name, size=volume.data.shape[::-1], type=volume.data.dtype.name, spacing=spacing,
                unit=unit, spacing_known=known, kind=kind, low=found["low"], high=found["high"],
                top=top_side(volume._head, unit, volume.data.shape[0] * spacing[2]),
            )  # fmt: skip
            self.layers["raw"] = (self._id(), layer)

    def _layer(self, volume, spacing, kind, found=None, origin=(0.0, 0.0, 0.0)):
        how = dict(threshold=0) if kind == "map" else dict(low=found["low"], high=found["high"])
        pyramid = Pyramid(volume.data, spacing, folder=self.folder, progress=self.progress, **how)
        return Layer(volume, spacing, origin, pyramid)

    def turn(self, top):
        """The side of the volume that the 3D view shows on top, such as "z-" for the first slice."""
        if top not in TOPS:
            raise ValueError(f"top must be one of {', '.join(TOPS)}")
        with self._lock:
            if self.source is None:
                raise ValueError("open a volume or a graph first")
            self.source = dict(self.source, top=top)

    @staticmethod
    def _graph_source(graph, name):
        top = graph.info.get("top")
        return dict(
            name=name, size=None, unit=graph.unit, spacing=None, top=top if top in TOPS else _graph_top(graph)
        )

    def respace(self, spacing, unit):
        """Another voxel size. The graph is dropped, because its lengths no longer hold."""
        spacing = check_spacing(spacing)
        volume, mask, had = self._need_volume(), self.mask, self.source.get("mask")
        read = self.source.get("read")

        def work():
            self._show_volume(volume, spacing, unit)
            self.source["read"] = read
            if mask is not None:
                self._show_mask(mask, had["grow"], had["read"])

        self._start("Preparing the view", work)

    # ---- the mask

    def open_mask(self, path, grow=0, **options):
        """Keep only what is inside the mask in this file."""
        volume, path, grow = self._need_volume(), Path(path).expanduser(), _distance(grow)

        def work():
            read = dict(options)
            if path.suffix.lower() == ".raw" and path.is_file():
                read.setdefault("shape", volume.data.shape[::-1])  # it has no header, and must fit the volume
            self._show_mask(files.read_volume(path, **read), grow, read)

        self._start("Opening the mask", work)

    def grow_mask(self, grow):
        if self.mask is None:
            raise ValueError("open a mask first")
        grow, mask, read = _distance(grow), self.mask, self.source["mask"]["read"]
        self._start("Applying the mask", lambda: self._show_mask(mask, grow, read))

    def drop_mask(self):
        volume, source = self._need_volume(), self.source

        def work():
            self._show_volume(volume, source["spacing"], source["unit"])
            self.source.update(
                read=source.get("read"), kind=source["kind"], spacing_known=source["spacing_known"]
            )

        self._start("Removing the mask", work)

    def _show_mask(self, mask, grow, read):
        """Show the volume without what is outside the mask. The graph goes, because it was made from another part."""
        volume, spacing = self.volume, self.source["spacing"]
        self.progress("Applying the mask", 0, 1)
        inside = read_mask(mask, volume, grow=grow, spacing=spacing)
        shown = cut(volume, inside)
        found = look(shown.data)
        layer = self._layer(shown, spacing, self.source["kind"], found)
        source = dict(
            self.source, low=found["low"], high=found["high"],
            mask=dict(name=mask.name, grow=grow, part=float(inside.mean()), read=read),
        )  # fmt: skip
        with self._lock:
            self._clear()
            self.volume, self.source, self.mask, self.inside = volume, source, mask, inside
            self.layers["raw"] = (self._id(), layer)

    def _need_volume(self):
        if self.volume is None:
            raise ValueError("open a volume first")
        return self.volume

    # ---- the pipeline

    def run(self, options):
        self._need_volume()
        kind = options.get("kind", self.source["kind"])
        if kind not in ("raw", "map"):
            raise ValueError("kind must be raw or map")
        crop = self._crop(options.get("crop"))
        if options.get("use_map") and "map" not in self.layers:
            raise ValueError("there is no vessel map yet")
        self._start("Starting", lambda: self._run(kind, crop, options))

    def _crop(self, crop):
        size = self.source["size"]
        if not crop:
            return tuple((0, n) for n in size)
        out = tuple((max(0, int(a)), min(n, int(b))) for (a, b), n in zip(crop, size))
        if len(out) != 3 or any(b - a < 2 for a, b in out):
            raise ValueError("the crop is empty")
        return out

    def _run(self, kind, crop, o):
        spacing, unit = self.source["spacing"], self.source["unit"]
        volume, inside, before = self.volume, self.inside, self.made
        if any(b - a < n for (a, b), n in zip(crop, self.source["size"])):
            (x0, x1), (y0, y1), (z0, z1) = crop
            volume = Volume(volume.data[z0:z1, y0:y1, x0:x1], name=volume.name)
            if inside is not None:
                inside = inside[z0:z1, y0:y1, x0:x1]
                if not inside.any():
                    raise ValueError("The cropped part lies outside the mask.")
        masked = {} if inside is None or inside.all() else dict(mask=inside)
        how = None
        origin = tuple(a * s for (a, _), s in zip(crop, spacing))
        threshold = float(o.get("threshold") or 0)
        by_hand = bool(o.get("use_map"))
        if by_hand:
            volume, origin = self._part_of_map(crop)
            threshold, masked, how = 0, {}, self._map_how
            spacing = volume.spacing
            if not volume.data.any():
                raise ValueError("The vessel map is empty. Paint some vessels first.")
        elif kind == "raw":
            how = dict(model=o.get("model", "vesselfm"), vessels=o.get("vessels", "bright"),
                       threshold=float(o.get("probability", 0.5)),
                       scales=(1, 0.5) if o.get("thick") else (1,))  # fmt: skip
            key = json.dumps([crop, how])
            if self._map_from != key or "map" not in self.layers or self.map_edits:
                from ..segmentation import segment

                found = segment(volume, spacing=spacing, unit=unit, progress=self.progress, **how, **masked)
                layer = self._layer(found, found.spacing, "map", origin=origin)
                with self._lock:
                    self.layers["map"] = (self._id(), layer)
                    self._map_from, self._map_how = key, how
                    self._map_begins(dict(how="segment"))
                    self.made = self.graph = self.vessels = self.drawing = self.flow = self.proposal = None
            volume, threshold, masked = self.layers["map"][1].volume, 0, {}
            spacing = volume.spacing
            if not volume.data.any():
                raise ValueError(
                    "No vessels were found. Check whether vessels are brighter or darker than their surroundings, "
                    "or lower the vessel probability."
                )
        graph = extraction.extract(
            volume, spacing=spacing, unit=unit, threshold=threshold, grid=o.get("grid") or None,
            accuracy=bool(o.get("accuracy", True)), block=int(o.get("block") or 100), margin=int(o.get("margin") or 16),
            threads=o.get("threads") or None, progress=self.progress, **masked,
        )  # fmt: skip
        if any(origin):
            graph = VesselGraph(
                graph.positions + origin, graph.radii, graph.edges, unit=graph.unit, info=graph.info
            )
            graph.info["crop"] = crop
        graph.info["source"] = self.source["name"]
        if "mask" in self.source:
            graph.info["mask"] = {k: self.source["mask"][k] for k in ("name", "grow", "read")}
        plain = dict(threshold=0, grid=None, accuracy=True, block=100, margin=16)
        given = dict(threshold=threshold, **{k: o[k] for k in plain if k in o and k != "threshold"})
        graph.info["options"] = {k: v for k, v in given.items() if v != plain[k]}
        if how and (kind == "raw" or by_hand):
            graph.info["segmentation"] = how
        if by_hand:
            graph.info["map_edits"] = dict(self.map_start, edits=list(self.map_edits))
        if not graph.n_nodes:
            raise ValueError(
                "The graph is empty. Is this volume a vessel map, with vessels above the threshold?"
            )
        self._new_graph(graph, before)
        self.graph_file = None

    # ---- changing the vessel map by hand

    def _map_begins(self, start):
        self.map_start, self.map_edits, self.map_undo, self.map_redo = start, [], [], []
        self.map_version += 1

    def _part_of_map(self, crop):
        """The vessel map inside the crop, which counts voxels of the whole volume, and the place of its first voxel."""
        layer = self.layers["map"][1]
        first = [round(o / s) for o, s in zip(layer.origin, layer.spacing)]
        size = layer.volume.data.shape[::-1]
        part = [(max(0, a - f), min(n, b - f)) for (a, b), f, n in zip(crop, first, size)]
        if any(b - a < 2 for a, b in part):
            raise ValueError("The cropped part lies outside the vessel map.")
        (x0, x1), (y0, y1), (z0, z1) = part
        volume = Volume(
            layer.volume.data[z0:z1, y0:y1, x0:x1], layer.spacing, self.source["unit"], layer.volume.name
        )
        return volume, tuple((a + f) * s for (a, _), f, s in zip(part, first, layer.spacing))

    def _own(self, data, threshold=0):
        """A copy of a vessel map, as 0 and 1, that can be changed. A large one goes to the temporary folder."""
        out = Pyramid._room(data.shape, self.folder)
        for z in range(0, len(data), 16):
            out[z : z + 16] = np.asarray(data[z : z + 16]) > threshold
            self.progress("Preparing the vessel map", min(z + 16, len(data)), len(data))
        return out

    def start_map(self, how, path=None, threshold=0, **options):
        """A vessel map to change by hand: a ``copy`` of the open one, an ``empty`` one, or one from a ``file``."""
        volume = self._need_volume()
        if how not in ("copy", "empty", "file"):
            raise ValueError("start must be copy, empty or file")
        threshold = float(threshold or 0)

        def work():
            shape, start = volume.data.shape, dict(how=how)
            if how == "file":
                given = files.read_volume(Path(path).expanduser(), **options)
                if given.data.shape != shape:
                    size = lambda s: " x ".join(map(str, s[::-1]))
                    raise ValueError(
                        f"this vessel map has {size(given.data.shape)} voxels and the open volume has {size(shape)}. "
                        "It must be the map of the whole volume"
                    )
                data = self._own(given.data, threshold)
                start.update(name=given.name, read=options)
            elif how == "copy":
                data = self._own(volume.data, threshold)
            else:
                data = Pyramid._room(shape, self.folder)
                data[:] = 0
            if threshold:
                start["threshold"] = threshold
            spacing = self.source["spacing"]
            layer = self._layer(Volume(data, spacing, self.source["unit"], volume.name), spacing, "map")
            with self._lock:
                self.layers["map"] = (self._id(), layer)
                self._map_from = self._map_how = None
                self._map_begins(start)

        self._start("Preparing the vessel map", work)

    def _map_layer(self) -> Layer:
        if self.busy:
            raise Busy("something is still running")
        if "map" not in self.layers:
            raise ValueError("there is no vessel map to change")
        layer = self.layers["map"][1]
        data = layer.volume.data
        if data.dtype != np.uint8 or not data.flags.writeable or layer.volume._file:
            data = editing.as_map(layer.volume).data
            layer.volume = Volume(data, layer.volume.spacing, layer.volume.unit, layer.volume.name)
            layer.pyramid.data = data
        return layer

    def edit_map(self, change) -> dict:
        """Paint, erase or remove a piece, as :func:`vascgraph.edit` does. Places are those of the whole volume."""
        with self._lock:
            layer = self._map_layer()
            for name in ("points", "at"):
                if name in change:
                    change = {**change, name: (np.asarray(change[name], float) - layer.origin).tolist()}
            data = layer.volume.data
            found = editing.change_map(data, layer.spacing, change)
            if found is None:
                return self._map_changed(None)
            box, before = found
            self.map_undo.append((box, before.shape, np.packbits(before > 0), change))
            del self.map_undo[:-_MOST_UNDONE], self.map_redo[:]
            self.map_edits.append(change)
            return self._map_changed(box)

    def undo_map(self, again=False) -> dict:
        with self._lock:
            layer = self._map_layer()
            take, give = (self.map_redo, self.map_undo) if again else (self.map_undo, self.map_redo)
            if not take:
                raise ValueError("there is nothing to " + ("do again" if again else "undo"))
            box, shape, bits, change = take.pop()
            data = layer.volume.data
            give.append((box, shape, np.packbits(data[box] > 0), change))
            data[box] = np.unpackbits(bits, count=int(np.prod(shape))).reshape(shape)
            if again:
                self.map_edits.append(change)
            else:
                self.map_edits.pop()
            return self._map_changed(box)

    def _map_changed(self, box) -> dict:
        pyramid = self.layers["map"][1].pyramid
        if box is not None:
            pyramid.update(box)
            self.map_version += 1
        return dict(
            version=self.map_version,
            box=None if box is None else [*(b.start for b in box[::-1]), *(b.stop for b in box[::-1])],
            maxima=pyramid.describe()["maxima"],
            edits=self._edits(),
        )

    def rays(self, i, rays, low, high, reach) -> list:
        """What each ray meets first in a layer, or None. Everything is in the lengths that are drawn.

        In a vessel map that is the surface of a vessel, with ``at`` moved to the middle of the vessel but by no more than
        ``reach``. In an image it is the brightest voxel.
        """
        layer, k = self.layer(i), self.scale()
        side, origin = np.array(layer.spacing) * k, np.array(layer.origin) * k
        size = np.array(layer.volume.data.shape[::-1])
        low = np.maximum((np.asarray(low, float) - origin) / side, -0.5)
        high = np.minimum((np.asarray(high, float) - origin) / side, size - 0.5)
        out = []
        for ray in np.asarray(rays, float).reshape(-1, 6)[:256]:
            along = ray[3:] / (np.linalg.norm(ray[3:]) or 1)
            start, step = (ray[:3] - origin) / side, along / side
            with np.errstate(divide="ignore", invalid="ignore"):
                a, b = (low - start) / step, (high - start) / step
            still = step == 0
            if (still & ((start < low) | (start > high))).any():
                out.append(None)
                continue
            near = max(0.0, np.where(still, -np.inf, np.minimum(a, b)).max())
            far = np.where(still, np.inf, np.maximum(a, b)).min()
            if not far > near:
                out.append(None)
                continue
            t = np.arange(near, far, max(0.4 * side.min(), (far - near) / 20000))
            at = np.clip(np.rint(start + t[:, None] * step).astype(int), 0, size - 1)
            v = np.asarray(layer.volume.data[at[:, 2], at[:, 1], at[:, 0]])
            if layer.pyramid.threshold is None:
                hit = depth = t[int(np.nan_to_num(v.astype("f8"), nan=-np.inf).argmax())]
            else:
                inside = v > layer.pyramid.threshold
                if not inside.any():
                    out.append(None)
                    continue
                first = int(inside.argmax())
                rest = ~inside[first:]
                last = first + int(rest.argmax()) if rest.any() else len(t)
                hit = t[first]
                depth = hit + min((t[last - 1] - hit) / 2, float(reach))
            out.append(dict(at=(ray[:3] + depth * along).tolist(), depth=float(depth), surface=float(hit)))
        return out

    # ---- changing the graph by hand

    def _new_graph(self, made, before=None):
        """Show a graph that was made or opened. The one ``before`` comes back with undo when it had changes."""
        old = before if self.graph_undo else None
        self._show_graph(made)
        with self._lock:
            self.made_id = self._id()
            self.edits_opened = len(made.info.get("edits", []))
            if old is not None:
                self._keep_graph(old)

    def _keep_graph(self, old):
        self.graph_undo.append((old, self.made))
        del self.graph_undo[:-_MOST_UNDONE], self.graph_redo[:]

    def _change_graph(self, stage, change):
        made, spacing, largest = self._need_graph(), self.about["node_spacing"], self.about["largest"]

        def work():
            new = change(made)
            if not new.n_edges:
                raise ValueError("This would remove the whole graph.")
            self._show_graph(new, spacing, largest)
            with self._lock:
                self._keep_graph(made)

        self._start(stage, work)

    def _new_points(self, points):
        """Points from the page: a node of the graph that is shown, or a place in the lengths that are drawn."""
        nodes = [int(p["node"]) for p in points if isinstance(p, dict)]
        if any(not 0 <= n < self.graph.n_nodes for n in nodes):
            raise ValueError("there is no such node")
        there = iter(_same_places(self.graph, self.made, nodes))
        k = self.scale()
        return [next(there) if isinstance(p, dict) else [float(v) / k for v in p] for p in points]

    def _to_follow(self, follow, dark):
        if not follow or not self.layers:
            return {}
        raw = "raw" in self.layers and self.source.get("kind") == "raw"
        layer = self.layers["raw" if raw or "map" not in self.layers else "map"][1]
        volume = Volume(layer.volume.data, layer.spacing, self.source["unit"])
        return dict(follow=volume, dark=bool(dark), origin=layer.origin)

    def trace(self, points, radius=None, follow=True, dark=False) -> list:
        """Where a new vessel would run, as x, y, z and radius of each point, in the lengths that are drawn."""
        self._need_graph()
        given = self._new_points(points), float(radius) if radius else None
        path, radii, _ = editing.new_vessel(self.made, *given, **self._to_follow(follow, dark))
        return (np.column_stack([path, radii]) * self.scale()).tolist()

    def add_vessel(self, points, radius=None, follow=True, dark=False):
        self._need_graph()
        points, radius = self._new_points(points), float(radius) if radius else None

        def change(made):
            path, radii, joins = editing.new_vessel(made, points, radius, **self._to_follow(follow, dark))
            e = dict(do="add vessel", path=path.tolist(), radii=radii.tolist(), joins=joins)
            ends = [p if j else None for p, j in zip((points[0], points[-1]), joins)]
            return editing.change_graph(made, e, ends)

        self._change_graph("Adding the vessel", change)

    def remove_vessels(self, vessels):
        """Remove these vessels, given by their numbers in the graph that is shown."""
        self._need_graph()
        vessels = np.unique(np.asarray(vessels, int))
        if not len(vessels) or vessels[0] < 0 or vessels[-1] >= len(self.vessels["length"]):
            raise ValueError("choose the vessels to remove")
        graph, link = self.graph, self.vessels["link"]

        def change(made):
            label = editing._vessel_of_links(made)
            if graph is made or graph.n_edges == made.n_edges and np.array_equal(graph.edges, made.edges):
                there = np.unique(label[np.isin(link, vessels)])
            else:
                there = _same_vessels(graph, link, vessels, made, label)
            return editing.change_graph(made, dict(do="remove vessels", at=editing.link_middles(made, there)))

        self._change_graph("Removing vessels", change)

    def undo_graph(self, again=False):
        self._need_graph()
        take, give = (self.graph_redo, self.graph_undo) if again else (self.graph_undo, self.graph_redo)
        if not take:
            raise ValueError("there is nothing to " + ("do again" if again else "undo"))
        spacing, largest = self.about["node_spacing"], self.about["largest"]

        def work():
            now = self.made
            other, then = take[-1]
            # sources and sinks that were set after the change stay where their places are still there
            back = other if now is then else _with_marks_of(now, other)
            self._show_graph(back, spacing, largest)
            with self._lock:
                take.pop()
                give.append((now, back))

        self._start("Putting the graph back", work)

    def _edits(self) -> dict:
        made = self.made.info.get("edits", []) if self.made else []
        return dict(
            map=dict(count=len(self.map_edits), undo=len(self.map_undo), redo=len(self.map_redo),
                     start=self.map_start["how"] if self.map_start else None),
            graph=dict(count=len(made) - self.edits_opened, undo=len(self.graph_undo), redo=len(self.graph_redo)),
        )  # fmt: skip

    def edits(self) -> dict:
        """All changes by hand, in the form that :func:`vascgraph.edit` takes."""
        graph = self.made.info.get("edits", [])[self.edits_opened :] if self.made else []
        used = self.made.info.get("map_edits") if self.made else None
        return dict(map=used["edits"] if used else self.map_edits, graph=graph)

    def scale(self):
        """Lengths are drawn in units of the finest voxel side."""
        return (
            1 / min(self.source["spacing"]) if self.source and self.source["spacing"] else self._graph_scale
        )

    _graph_scale = 1.0

    def nodes(self, spacing=None):
        """Nodes at this distance along each vessel, in voxels, or with None the nodes as they were made."""
        made, largest = self._need_graph(), self.about["largest"]
        if spacing is not None:
            spacing = float(spacing)
            if not 0.05 <= spacing <= 1000:
                raise ValueError("the distance between nodes must be between 0.05 and 1000 voxels")
        self._start("Placing the nodes", lambda: self._show_graph(made, spacing, largest))

    def largest(self, only):
        """Only the largest connected part, or every part."""
        if not isinstance(only, bool):
            raise TypeError("only must be true or false")
        made, spacing = self._need_graph(), self.about["node_spacing"]
        self._start("Choosing the parts", lambda: self._show_graph(made, spacing, only))

    def look(self, smooth):
        """How smooth the vessels are drawn. The graph stays as it is."""
        smooth = float(smooth)
        if not 0 <= smooth <= 10:
            raise ValueError("smooth must be between 0 and 10")
        made, spacing, largest = self._need_graph(), self.about["node_spacing"], self.about["largest"]

        def work():
            self.smooth = smooth
            self._show_graph(made, spacing, largest)

        self._start("Smoothing the vessels", work)

    def _need_graph(self):
        if self.made is None:
            raise ValueError("make or open a graph first")
        return self.made

    def _show_graph(self, made, spacing=None, largest=False):
        self.progress("Measuring vessels", 0, 1)
        graph = made
        if not (self.source and self.source["spacing"]):
            # without a volume, make the finest vessels about a voxel and a half thick
            r = float(np.percentile(graph.radii, 10)) if graph.n_nodes else 1.0
            self._graph_scale = 1.5 / r if r > 0 else 1.0
        marks = len(graph.sources) + len(graph.sinks)
        if largest:
            graph = graph.largest_part()
            lost = marks - len(graph.sources) - len(graph.sinks)
            if lost:
                warnings.warn(
                    f"{lost} of the {marks} sources and sinks are not in the largest part, so they are left out",
                    stacklevel=2,
                )
        if spacing is not None:
            graph = graph.resample(spacing / self.scale(), voxels=False)
        vessels = measure.vessels(graph)
        self.progress("Drawing the vessels", 0, 1)
        drawing = measure.drawing(graph, vessels, self.scale(), self.smooth)
        r = graph.radii
        about = dict(
            **graph.summary(),
            vessels=len(vessels["length"]),
            volume=float(vessels["volume"].sum()),
            # by length, so that it does not depend on the distance between nodes
            line_radius=float((vessels["radius"] * vessels["length"]).sum() / (vessels["length"].sum() or 1)),
            radius_range=[float(v) for v in np.percentile(r, [2, 98])] if len(r) else [0, 1],
            radii=measure.histogram((r[graph.edges[:, 0]] + r[graph.edges[:, 1]]) / 2, graph.edge_lengths),
            seconds=graph.info.get("seconds"),
            scale=self.scale(),
            node_spacing=spacing,
            largest=largest,
            parts_made=made.n_parts,
            length_share=graph.info["largest_part"]["length_share"] if largest else 1.0,
            voxel_known=bool(made.voxel),
            smooth=self.smooth,
            **drawing.pop("info"),
        )
        if graph.n_nodes:
            p, w = graph.positions * self.scale(), graph.radii.max() * self.scale()
            about["box"] = [*(p.min(0) - w).tolist(), *(p.max(0) + w).tolist()]
        flow = self._direct(graph, vessels)
        with self._lock:
            self.proposal = None
            self._set_flow(*flow)
            self.made, self.graph, self.vessels, self.drawing, self.about, self.graph_id = (
                made,
                graph,
                vessels,
                drawing,
                about,
                self._id(),
            )

    # ---- the direction of the blood

    def _direct(self, graph, vessels):
        """The graph with directions and what the page draws of it, or nothing when no source or sink is known."""
        if not graph.sources and not graph.sinks:
            return None, None
        self.progress("Finding the direction of the blood", 0, 1)
        start = graph.info.get("levels_from")
        flow = graph.directed(levels_from=start if getattr(graph, start or "", None) else None)
        return flow, flows.drawing(flow, vessels["link"], self.scale())

    def _set_flow(self, flow, drawing):
        self.flow, self.flow_drawing, self.flow_id = flow, drawing, self._id()

    def direct(self, sources, sinks, levels_from=None, notes=()):
        """Use these sources and sinks, given as nodes of the graph that is shown. Without any, take them away.

        ``notes`` says why, as dicts with ``node``, ``reason`` and ``confidence``. They are saved with the graph.
        """
        made, graph, vessels = self._need_graph(), self.graph, self.vessels
        sources, sinks = check_marks(graph, sources, sinks)
        if levels_from not in (None, "sources", "sinks"):
            raise ValueError("levels_from must be sources or sinks")
        openings = check_notes(notes, sources, sinks)

        def work():
            info = {k: v for k, v in graph.info.items() if k not in _MARKS}
            marks = (
                dict(sources=sources, sinks=sinks, levels_from=levels_from, openings=openings)
                if sources or sinks
                else {}
            )
            shown = VesselGraph(graph.positions, graph.radii, graph.edges, graph.unit, {**info, **marks})
            flow = self._direct(shown, vessels)
            # the graph as it was made has more nodes or others, so find the same places there
            back = _same_places(graph, made, [*sources, *sinks])
            info = {k: v for k, v in made.info.items() if k not in _MARKS}
            if marks:
                marks.update(sources=back[: len(sources)], sinks=back[len(sources) :])
                there = dict(zip([*sources, *sinks], back))
                marks["openings"] = [dict(o, node=there[o["node"]]) for o in openings]
            whole = VesselGraph(made.positions, made.radii, made.edges, made.unit, {**info, **marks})
            with self._lock:
                self.graph = whole if graph is made else shown
                self.made = whole
                self._set_flow(*flow)

        self._start("Finding the direction of the blood", work)

    def openings(self, vessels) -> list[dict]:
        """Suggestions for sources and sinks, from the shape of the graph alone."""
        self._need_graph()
        return [asdict(o) for o in suggest_openings(self.graph, vessels)]

    def ask_ai(self, vessels, about, key):
        """Ask an AI model for sources and sinks. The key is used for this and is not kept."""
        self._need_graph()
        if vessels not in VESSELS:
            raise ValueError("choose what the scan shows")
        if not key and not assistant.key_is_set():
            raise ValueError("enter your key for the AI service")
        graph, about = self.graph, str(about or "")[:4000]

        def work():
            step = lambda turn: self.progress(f"Asking the AI, step {turn}", 0, 0)
            found = assistant.ask(graph, vessels, about, key, step)
            with self._lock:
                self.proposal, self.proposal_id = found, self._id()

        self._start("Asking the AI", work)

    # ---- what the page asks for

    def state(self) -> dict:
        with self._lock:
            return dict(
                busy=self.busy, error=self.error, notes=self.notes, choice=self.choice, source=self.source,
                layers={k: i for k, (i, _) in self.layers.items()}, graph=self.graph_id if self.graph else None,
                flow=self.flow_id if self.flow else None, proposal=self.proposal_id if self.proposal else None,
                map_version=self.map_version, made=self.made_id, edits=self._edits(),
            )  # fmt: skip

    def layer(self, i) -> Layer:
        for key, layer in self.layers.values():
            if key == i:
                return layer
        raise KeyError("this volume is no longer open")

    def describe(self, i) -> dict:
        layer, k = self.layer(i), self.scale()
        return dict(
            **layer.pyramid.describe(),
            side=[s * k for s in layer.spacing],
            origin=[s * k for s in layer.origin],
        )

    def surface(self, i, tile, detail) -> bytes:
        with self._lock:
            if i != self.graph_id or self.drawing is None:
                raise KeyError("this graph is no longer open")
            drawing = self.drawing
        return measure.tile_mesh(drawing, tile, detail)

    @property
    def stem(self) -> str:
        name = Path(self.source["name"]).name.split(".")[0] if self.source else ""
        return "".join("_" if c in '<>:"/\\|?*' or ord(c) < 32 else c for c in name).strip() or "vessels"

    def export(self, name) -> tuple[str, bytes]:
        """A result as a file: its name and content."""
        stem = self.stem
        if name == "map":
            return f"{stem}_vessels.nii.gz", self._map_file()
        if name == "edits":
            return f"{stem}_edits.json", json.dumps(self.edits()).encode()
        if self.graph is None:
            raise ValueError("there is no graph to save")
        result = self.flow or self.graph
        if name == "vessels":
            table = flows if self.flow else measure
            return f"{stem}_vessels.csv", table.vessel_table(self.flow or self.graph, self.vessels).encode()
        if name == "all":
            return f"{stem}_vascgraph.zip", self._everything(stem)
        if name == "csv":
            return f"{stem}_graph_csv.zip", _zip(self._graph_files(result, f"{stem}_graph.csv"))
        if name not in ("npz", "json", "graphml", "vtp", "swc", "glb", "ply", "stl"):
            raise ValueError(f"unknown format {name}")
        if name in ("glb", "ply", "stl"):
            mesh = self.graph.surface(smooth=self.smooth)
            with tempfile.TemporaryDirectory(dir=self.folder) as d:
                return f"{stem}_surface.{name}", mesh.save(Path(d) / f"a.{name}").read_bytes()
        return self._graph_files(result, f"{stem}_graph.{name}")[0]

    def _graph_files(self, graph, name):
        top = self.source.get("top") if self.source else None
        graph = copy(graph)
        graph.info = {k: v for k, v in graph.info.items() if k != "top"}
        if top and top != _graph_top(graph):  # only what the graph alone does not say
            graph.info["top"] = top
        with tempfile.TemporaryDirectory(dir=self.folder) as d:
            return [(f.name, f.read_bytes()) for f in graph.save(Path(d) / name)]

    def _map_file(self):
        from ..segmentation import save_volume

        if "map" not in self.layers:
            raise ValueError("there is no vessel map to save")
        layer = self.layers["map"][1]
        with tempfile.TemporaryDirectory(dir=self.folder) as d:
            f = Path(d) / "map.nii"
            save_volume(layer.volume, f)
            with open(f, "r+b") as out:  # the place of a crop inside the whole volume
                for at, place in zip((292, 308, 324), layer.origin):
                    out.seek(at)
                    out.write(struct.pack("<f", place))
            return gzip.compress(f.read_bytes(), 4)

    def _everything(self, stem):
        from . import share

        files = [
            *self._graph_files(self.flow or self.graph, f"{stem}_graph.csv"),
            *self._graph_files(self.flow or self.graph, f"{stem}_graph.npz"),
        ]
        if self.flow:
            files += self._graph_files(self.flow, f"{stem}_graph.vtp")
        if self.graph is not self.made:
            files += self._graph_files(self.made, f"{stem}_graph_as_made.npz")
        files.append(self.export("vessels"))
        files.append(self.export("glb"))
        if "map" in self.layers:
            files.append(self.export("map"))
        if any(self.edits().values()):
            files.append(self.export("edits"))
        files.append((f"{stem}.html", share.page(self)))
        files.append(("how_this_was_made.txt", share.method(self).encode()))
        return _zip(files)


def _same_places(graph, other, nodes):
    """The nodes of another graph that are nearest to these nodes."""
    if graph is other or not nodes:
        return list(nodes)
    from scipy.spatial import cKDTree

    joined = np.flatnonzero(other.degrees > 0)
    return [int(joined[i]) for i in cKDTree(other.positions[joined]).query(graph.positions[nodes])[1]]


def _same_vessels(graph, link, vessels, made, label):
    """The vessels of the graph as it was made that are these vessels of the same graph with other nodes."""
    out = []
    order = np.argsort(link, kind="stable")
    start = np.searchsorted(link[order], np.arange(int(link.max()) + 2))
    inner, short = [], []
    for v in vessels.tolist():
        nodes = np.unique(graph.edges[order[start[v] : start[v + 1]]])
        middle = nodes[graph.degrees[nodes] == 2]
        if len(middle):  # it lies on the line of the vessel
            inner.append(graph.positions[middle[len(middle) // 2]])
        else:
            short.append(nodes)
    if inner:
        out += label[editing._nearest_links(made, np.array(inner))].tolist()
    d = made.edge_lengths
    for nodes in short:  # one link between two branch points or ends, which both graphs have
        a, b = _same_places(graph, made, nodes.tolist())
        both = np.intersect1d(label[(made.edges == a).any(1)], label[(made.edges == b).any(1)])
        if len(both):
            out.append(int(min(both, key=lambda v: d[label == v].sum())))
    return np.unique(out)


def _with_marks_of(now, other):
    """A graph with the sources and sinks of another one, where it has a vessel at the same place."""
    marks = [*now.sources, *now.sinks]
    info = {k: v for k, v in other.info.items() if k not in _MARKS}
    if marks:
        near = _same_places(now, other, marks)
        size = float(np.ptp(other.positions, axis=0).max()) or 1.0
        away = np.linalg.norm(now.positions[marks] - other.positions[near], axis=1)
        there = {m: n for m, n, d in zip(marks, near, away) if d < 1e-6 * size}
        for name in ("sources", "sinks"):
            info[name] = [there[m] for m in getattr(now, name) if m in there]
        info["openings"] = [
            dict(o, node=there[o["node"]]) for o in now.info.get("openings", []) if o["node"] in there
        ]
        info["levels_from"] = now.info.get("levels_from")
    return VesselGraph(other.positions, other.radii, other.edges, other.unit, info)


def _distance(grow):
    grow = float(grow or 0)
    if not 0 <= grow < float("inf"):
        raise ValueError("the mask can grow by 0 or more")
    return grow


def _zip(files) -> bytes:
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files:
            z.writestr(name, data)
    return packed.getvalue()


def _saved_graph(path):
    """The graph in a file written by VesselGraph.save, or None when the file holds something else."""
    if path.suffix.lower() == ".npz":
        try:
            with np.load(path, allow_pickle=False) as z:
                if not {"positions", "radii", "edges"} <= set(z.files):
                    return None
        except (ValueError, OSError, zipfile.BadZipFile):
            return None
    try:
        return load(path)
    except (KeyError, TypeError, json.JSONDecodeError):
        raise ValueError(f"{path.name} is not a graph saved by vascgraph") from None


def uploaded(folder: Path) -> Path:
    """What to open after an upload: the only file, the header of a pair, or the folder of slices."""
    while True:
        inside = [p for p in folder.iterdir() if not p.name.startswith(".")]
        if len(inside) != 1:
            break
        if inside[0].is_file():
            return inside[0]
        if inside[0].name.lower().endswith(".zarr"):
            return inside[0]
        folder = inside[0]
    if not inside:
        raise ValueError("nothing was uploaded")
    heads = [p for p in inside if p.suffix.lower() in _HEADERS]
    return heads[0] if len(heads) == 1 else folder
