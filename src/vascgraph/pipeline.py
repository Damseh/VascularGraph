"""From a scan to saved files in one call, for one scan or for many.

>>> import vascgraph
>>> result = vascgraph.process("scan.nii.gz", "results", segment="vesselfm")
>>> result.graph, result.files

Each step also exists alone: :func:`read_volume`, :func:`segment`, :func:`extract` and :meth:`VesselGraph.save`.
"""

from __future__ import annotations

import csv
import json
import os
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .extraction import extract as _extract
from .graph import VesselGraph, load
from .io import Volume, read_volume, supported_formats
from .segmentation import save_volume
from .segmentation import segment as _segment

FILES = {
    "npz": "_graph.npz", "json": "_graph.json", "csv": ".csv", "vessels": "_vessels.csv", "graphml": "_graph.graphml",
    "vtp": "_graph.vtp", "swc": "_graph.swc", "glb": "_surface.glb", "ply": "_surface.ply", "stl": "_surface.stl",
    "map": "_map.nii.gz",
}  # fmt: skip


@dataclass(eq=False)
class Result:
    """What :func:`process` made."""

    volume: Volume  #: the scan as it was read
    vessels: Volume  #: the vessel map; the scan itself when it was one already
    graph: VesselGraph
    files: list[Path] = field(default_factory=list)
    seconds: float = 0.0

    def __repr__(self):
        return f"Result({self.graph}, {len(self.files)} files, {self.seconds:.1f} s)"


def process(
    volume,
    folder=None,
    *,
    name: str | None = None,
    segment: str | Callable[[Volume], Volume | np.ndarray] | None = None,
    spacing=None,
    unit: str | None = None,
    largest_part: bool = False,
    node_spacing: float | None = None,
    save: Iterable[str] = ("npz", "csv", "vessels", "map"),
    read_options: dict | None = None,
    segment_options: dict | None = None,
    extract_options: dict | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> Result:
    """Read a scan, find its vessels when it is a raw image, make the graph and save the results.

    Parameters
    ----------
    volume
        A path, a :class:`Volume`, or an array with axes z, y, x.
    folder
        Where the files go. It is made when it does not exist. Without it nothing is saved.
    name
        Start of the file names. Default: the name of the scan.
    segment
        None when ``volume`` is a vessel map already. For a raw image, the name of a model (see ``vascgraph.MODELS``)
        or your own function: it gets the :class:`Volume` and returns the vessel map, as an array of the same shape
        or as a :class:`Volume`.
    spacing, unit
        Voxel size along x, y, z and its unit. They replace what the file says.
    largest_part
        Keep only the largest connected part of the graph, as :meth:`VesselGraph.largest_part` does. This comes before
        ``node_spacing``.
    node_spacing
        Put the nodes at equal distances along each vessel, this many voxels apart.
    save
        Files to write: ``"npz"``, ``"json"``, ``"csv"`` (nodes and edges), ``"vessels"`` (a table with a row for each
        vessel), ``"graphml"``, ``"vtp"``, ``"swc"``, ``"glb"``, ``"ply"``, ``"stl"`` (smooth walls), and ``"map"``
        (the vessel map, when this call made it).
    read_options, segment_options, extract_options
        More settings for :func:`read_volume`, for the model in :func:`segment` and for :func:`extract`, as dicts.
    progress
        Called as ``progress(stage, done, total)``. An error raised in it stops the run.
    """
    started = time.perf_counter()
    save = _kinds(save)
    if segment_options and not isinstance(segment, str):
        raise ValueError("segment_options are for a model: give its name as segment")
    if isinstance(volume, (str, os.PathLike)):
        volume = read_volume(volume, **(read_options or {}))
    elif read_options:
        raise ValueError("read_options are for a file")
    elif not isinstance(volume, Volume):
        volume = Volume(np.asarray(volume))

    if spacing is not None:
        given, had = volume, volume.spacing
        volume = Volume(
            given.data,
            spacing,
            unit or (given.unit if had else "unit"),
            given.name,
            given._file,
            given._place,
        )
        volume._behind = given  # a file that was unpacked for it stays as long as it is there

    if segment is None:
        vessels = volume
    elif callable(segment):
        vessels = segment(volume)
        if not isinstance(vessels, Volume):
            vessels = np.asarray(vessels)
            if vessels.shape != volume.data.shape:
                raise ValueError(
                    f"the segmentation has shape {vessels.shape} and the scan {volume.data.shape}; "
                    "return a Volume with its spacing if they should differ"
                )
            vessels = Volume(vessels, volume.spacing, volume.unit, f"{volume.name}, segmented")
    else:
        vessels = _segment(volume, model=segment, unit=unit, progress=progress, **(segment_options or {}))
    graph = _extract(vessels, unit=unit, progress=progress, **(extract_options or {}))
    if largest_part:
        graph = graph.largest_part()
    if node_spacing is not None:
        graph = graph.resample(node_spacing)
    result = Result(volume, vessels, graph)
    if folder is not None:
        result.files = _save(result, Path(folder), name or _stem(volume.name), save)
    result.seconds = time.perf_counter() - started
    return result


def _kinds(save):
    save = [save] if isinstance(save, str) else list(save)
    if wrong := [k for k in save if k not in FILES]:
        raise ValueError(f"cannot save {wrong[0]!r}. Available: {', '.join(FILES)}")
    return save


def _stem(name: str) -> str:
    """The name of a scan without its ending, such as .nii.gz."""
    name = Path(name).name
    for end in sorted(supported_formats(), key=len, reverse=True):
        if name.lower().endswith(end) and len(name) > len(end):
            return name[: -len(end)]
    return Path(name).stem or "scan"


def _save(result, folder, name, save):
    from .web.measure import vessel_table, vessels

    folder.mkdir(parents=True, exist_ok=True)
    graph, out, walls = result.graph, [], None
    for kind in sorted(save, key=lambda k: k == "npz"):  # last, because it marks a finished scan
        path = folder / (name + FILES[kind])
        if kind == "map":
            if result.vessels is not result.volume:
                out.append(save_volume(result.vessels, path))
        elif kind == "vessels":
            path.write_text(vessel_table(graph, vessels(graph)), encoding="utf-8", newline="")
            out.append(path)
        elif kind in ("glb", "ply", "stl"):
            walls = walls or graph.surface()
            out.append(walls.save(path))
        else:
            out += graph.save(path)
    return out


def process_folder(
    scans,
    folder,
    *,
    overwrite: bool = False,
    save: Iterable[str] = ("npz", "csv", "vessels", "map"),
    report: Callable[[dict], None] | None = None,
    **options,
) -> list[dict]:
    """Run :func:`process` on many scans and write ``summary.csv``, with one row for each.

    A scan that fails does not stop the others: its row holds the error. A scan that was finished before, with the
    same settings and unchanged since, is not run again, so a stopped run can be started again.

    Parameters
    ----------
    scans
        A folder, in which every file of a supported type and every subfolder is one scan, or a list of paths.
        For the slices of a single scan in a folder, use a list with that folder.
    folder
        Where the files go.
    overwrite
        Run finished scans again.
    save
        As in :func:`process`. The ``.npz`` is always written.
    report
        Called with the row of each scan when it is finished.
    options
        The other settings of :func:`process`, the same for all scans.

    Returns
    -------
    The rows of ``summary.csv`` as dicts: ``scan``, ``name``, ``status`` (``"done"``, ``"done before"`` or
    ``"failed"``), ``error``, ``seconds`` and the numbers of :meth:`VesselGraph.summary`. With ``largest_part``, ``parts_before``
    and ``length_share`` say how many parts there were and which share of the vessel length was kept.
    """
    folder = Path(folder)
    if "name" in options:
        raise TypeError("process_folder names the files after the scans")
    save = list(dict.fromkeys([*_kinds(save), "npz"]))
    paths = find_scans(scans, folder)
    if not paths:
        raise ValueError(f"no scans found in {scans}")
    folder.mkdir(parents=True, exist_ok=True)
    settings = json.dumps(
        {k: getattr(v, "__qualname__", str(v)) for k, v in sorted(options.items()) if k != "progress"} | {"save": sorted(save)}
    )  # fmt: skip
    rows = []
    for path, name in zip(paths, _names(paths)):
        row = dict(scan=str(path), name=name, status="done", error="", seconds="")
        try:
            mark = dict(settings=settings, scan=_state(path))
            saved = folder / (name + FILES["npz"])
            graph = None if overwrite else _finished(saved, mark)
            if graph:
                row["status"] = "done before"
            else:
                saved.unlink(missing_ok=True)
                result = process(path, **options)
                graph = result.graph
                graph.info["batch"] = mark
                _save(result, folder, name, save)
                row["seconds"] = round(result.seconds, 2)
                del result
            row.update(graph.summary())
            if options.get("largest_part"):
                kept = graph.info["largest_part"]
                row.update(parts_before=kept["parts"], length_share=round(kept["length_share"], 4))
        except Exception as e:  # noqa: BLE001 - one bad scan must not lose the others
            row.update(status="failed", error=f"{type(e).__name__}: {e}")
        rows.append(row)
        _summary(folder / "summary.csv", rows)
        if report:
            report(row)
    return rows


def find_scans(scans, results=None) -> list[Path]:
    """The scans in a folder, or the given paths."""
    if not isinstance(scans, (str, os.PathLike)):
        return [Path(p) for p in scans]
    top = Path(scans)
    if not top.is_dir():
        return [top]
    ends = tuple(supported_formats())
    found = [
        p for p in sorted(top.iterdir())
        if not p.name.startswith(".") and (p.is_dir() or p.name.lower().endswith(ends))
        and not (results and p.resolve() == Path(results).resolve())
    ]  # fmt: skip
    # .hdr and .img are one scan
    heads = {p.with_suffix("") for p in found if p.suffix.lower() == ".hdr"}
    return [p for p in found if not (p.suffix.lower() == ".img" and p.with_suffix("") in heads)]


def _names(paths):
    """A name for each scan. Scans that differ in the ending or the folder only get a longer one."""
    names = [_stem(p.name) for p in paths]
    count = {}
    for n in names:
        count[n.lower()] = count.get(n.lower(), 0) + 1
    out, used = [], set()
    for p, n in zip(paths, names):
        if count[n.lower()] > 1:
            n = p.name.replace(".", "_")
        base, k = n, 2
        while n.lower() in used:
            n, k = f"{base}_{k}", k + 1
        used.add(n.lower())
        out.append(n)
    return out


def _state(path):
    s = path.stat()
    return [str(path.resolve()), s.st_size, s.st_mtime_ns]


def _finished(saved, mark):
    try:
        graph = load(saved)
    except (OSError, ValueError, KeyError):
        return None
    return graph if graph.info.get("batch") == mark else None


def _summary(path, rows):
    names = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, names, restval="")
        w.writeheader()
        w.writerows(rows)
