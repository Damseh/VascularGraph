"""The graph in the forms that other programs and packages use. Reached through :class:`VesselGraph`."""

from __future__ import annotations

import base64
import warnings
from pathlib import Path

import numpy as np

from ._engine import core

_MICROMETRES = {"nm": 1e-3, "um": 1.0, "mm": 1e3, "cm": 1e4, "m": 1e6}


def _need(module):
    from importlib import import_module

    try:
        return import_module(module)
    except ImportError:
        raise ImportError(f"this needs one more package: pip install {module}") from None


def pandas_tables(graph):
    pd = _need("pandas")
    from .web.measure import vessels

    v = vessels(graph)
    nodes = pd.DataFrame(graph.positions, columns=["x", "y", "z"])
    nodes["radius"], nodes["degree"], nodes["part"] = graph.radii, graph.degrees, graph.parts
    edges = pd.DataFrame(graph.edges, columns=["a", "b"])
    edges["length"], edges["vessel"] = graph.edge_lengths, v["link"].astype(int)
    of_nodes, of_edges = graph._columns()
    for name, values in of_nodes.items():
        nodes[name] = values
    for name, values in of_edges.items():
        edges[name] = values
    if of_edges:
        edges = edges.rename(columns={"a": "from", "b": "to"})
    table = pd.DataFrame({k: v[k] for k in ("length", "radius", "volume", "tortuosity", "links")})
    table = table.rename(columns={"radius": "mean_radius"})
    for t, name in ((nodes, "node"), (edges, "edge"), (table, "vessel")):
        t.index.name = name
        t.attrs["unit"] = graph.unit
    return nodes, edges, table


def scipy_matrix(graph):
    from scipy.sparse import csr_matrix

    a, b = graph.edges.T
    rows, cols, d = a, b, graph.edge_lengths
    if not graph._columns()[1]:  # without directions, both ways
        rows, cols, d = np.concatenate([a, b]), np.concatenate([b, a]), np.tile(d, 2)
    order = np.lexsort((d, cols, rows))  # of two links between the same nodes, the shorter one counts
    rows, cols, d = rows[order], cols[order], d[order]
    first = np.ones(len(rows), bool)
    first[1:] = (np.diff(rows) != 0) | (np.diff(cols) != 0)
    return csr_matrix((d[first], (rows[first], cols[first])), (graph.n_nodes,) * 2)


def from_networkx(cls, g, unit):
    number = {n: i for i, n in enumerate(g.nodes)}
    positions, radii = [], []
    for n, a in g.nodes(data=True):
        if "pos" in a:
            p = a["pos"]
        elif {"x", "y", "z"} <= a.keys():
            p = (a["x"], a["y"], a["z"])
        else:
            raise ValueError(f"node {n!r} has no position: give it x, y and z, or pos")
        positions.append([float(v) for v in p])
        radii.append(float(a.get("radius", a.get("r", 0.0))))
    edges = [(number[a], number[b]) for a, b in g.edges()]
    info = {}
    for name in ("source", "sink"):
        nodes = [number[n] for n, a in g.nodes(data=True) if a.get("role") == name]
        if nodes:
            info[name + "s"] = nodes
    return cls(positions, radii, edges, unit or str(g.graph.get("unit", "voxel")), info)


def write_vtp(graph, path: Path):
    """VTK PolyData: one line for each vessel, which runs with the blood when the direction is known."""
    from .flow import DirectedGraph, directed_paths

    of_nodes, of_lines = {}, {}
    if isinstance(graph, DirectedGraph):
        path_nodes, start, row = directed_paths(graph)
        of_nodes, of_edges = graph._columns()
        role = of_nodes.pop("role")
        of_nodes["role"] = np.where(role == "source", 1, np.where(role == "sink", -1, 0))
        of_lines = {name: values[row] for name, values in of_edges.items()}
    elif graph.n_edges:
        path_nodes, start = core.vessel_paths(graph.n_nodes, np.ascontiguousarray(graph.edges))
    else:
        path_nodes, start = np.zeros(0, int), np.zeros(1, int)
    steps = np.linalg.norm(np.diff(graph.positions[path_nodes], axis=0), axis=1)
    r = graph.radii[path_nodes]
    inside = np.ones(len(steps), bool)
    inside[start[1:-1] - 1] = False  # from the end of one vessel to the start of the next
    owner = np.repeat(np.arange(len(start) - 1), np.diff(start))[1:]
    n = len(start) - 1
    length = np.bincount(owner[inside], steps[inside], n)
    weighted = np.bincount(owner[inside], ((r[1:] + r[:-1]) / 2 * steps)[inside], n)
    radius = np.divide(weighted, length, out=np.zeros(n), where=length > 0)

    def array(name, values, kind, n=1):
        raw = np.ascontiguousarray(values, "<f4" if kind == "Float32" else "<i8").tobytes()
        text = base64.b64encode(len(raw).to_bytes(8, "little") + raw).decode()
        return f'<DataArray type="{kind}" Name="{name}" NumberOfComponents="{n}" format="binary">{text}</DataArray>'

    def arrays(columns):
        return "".join(
            array(name, values, "Float32" if values.dtype.kind == "f" else "Int64")
            for name, values in columns.items()
        )

    path.write_text(
        '<?xml version="1.0"?>\n<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian" header_type="UInt64">'
        f'<PolyData><Piece NumberOfPoints="{graph.n_nodes}" NumberOfVerts="0" NumberOfLines="{n}" '
        'NumberOfStrips="0" NumberOfPolys="0">\n'
        f"<Points>{array('Points', graph.positions, 'Float32', 3)}</Points>\n"
        f'<PointData Scalars="radius">{array("radius", graph.radii, "Float32")}'
        f"{array('degree', graph.degrees, 'Int64')}{arrays(of_nodes)}</PointData>\n"
        f"<CellData>{array('length', length, 'Float32')}{array('mean_radius', radius, 'Float32')}"
        f"{arrays(of_lines)}</CellData>\n"
        f"<Lines>{array('connectivity', path_nodes, 'Int64')}{array('offsets', start[1:], 'Int64')}</Lines>\n"
        "</Piece></PolyData></VTKFile>\n",
        encoding="utf-8",
    )


def write_swc(graph, path: Path):
    """SWC holds trees only, so each loop is opened by leaving out one link. Lengths are in micrometres."""
    near = [[] for _ in range(graph.n_nodes)]
    for a, b in graph.edges.tolist():
        near[a].append(b)
        near[b].append(a)
    scale = _MICROMETRES.get(graph.unit, 1.0)
    unit = "um" if graph.unit in _MICROMETRES else graph.unit
    lines = [f"# vessel graph written by vascgraph, lengths in {unit}", "# id type x y z radius parent"]
    row = {}
    p, r = graph.positions * scale, graph.radii * scale
    # start at the sources, or at the trunk of a vein, and otherwise at a vessel end when the part has one
    late = (graph.degrees != 1).astype(int)
    late[graph.sinks if graph.info.get("levels_from") == "sinks" else graph.sources] = -1
    for root in np.argsort(late, kind="stable").tolist():
        if root in row:
            continue
        stack = [(root, -1)]
        while stack:
            node, parent = stack.pop()
            if node in row:
                continue
            row[node] = len(row) + 1
            x, y, z = p[node]
            lines.append(f"{row[node]} 0 {x:.6g} {y:.6g} {z:.6g} {r[node]:.6g} {parent}")
            stack += [(n, row[node]) for n in near[node] if n not in row]
    if graph.n_loops:
        warnings.warn(
            f"an .swc file cannot hold loops: {graph.n_loops} links were left out of {path.name}",
            stacklevel=3,
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_swc(cls, path: Path):
    unit, rows = "um", []
    for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if line.startswith("# vessel graph written by vascgraph, lengths in "):
            unit = line.split()[-1]
        words = line.split("#")[0].split()
        if not words:
            continue
        try:
            rows.append([float(w) for w in words[:7]])
            if len(rows[-1]) != 7:
                raise ValueError
        except ValueError:
            raise ValueError(
                f"{path.name}, line {number}: expected id, type, x, y, z, radius, parent"
            ) from None
    row = {int(r[0]): i for i, r in enumerate(rows)}
    if len(row) != len(rows):
        raise ValueError(f"{path.name}: two nodes have the same id")
    links = [(i, int(r[6])) for i, r in enumerate(rows) if int(r[6]) >= 0]
    for _, parent in links:
        if parent not in row:
            raise ValueError(f"{path.name}: the parent {parent} does not exist")
    return cls([r[2:5] for r in rows], [r[5] for r in rows], [(row[p], i) for i, p in links], unit)
