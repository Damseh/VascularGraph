"""The local web server of the browser interface.

It answers this computer only. Every request must carry the key that is in the address printed at the start,
and requests that other web pages send are refused.
"""

from __future__ import annotations

import json
import os
import platform
import secrets
import shutil
import sys
import tempfile
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath

import numpy as np

from .. import MODELS, __version__, assistant, supported_formats, synthetic_vessels
from ..readers.base import Volume
from . import share
from .session import Busy, Session, uploaded

_STATIC = Path(__file__).parent / "static"
_KINDS = {
    ".html": "text/html",
    ".css": "text/css",
    ".js": "text/javascript",
    ".svg": "image/svg+xml",
    ".txt": "text/plain",
}
_MOST_JSON = 1 << 24
_DRAWN = [f"{a}_{b}" for a in ("smooth", "exact") for b in ("fine", "fine_ids", "coarse", "coarse_ids")]
_FLOW = ["levels", "shares", "arrows", "arrow_levels", "estimates", "estimate_levels"]
_DRAWN += ["junctions", "ends", "end_nodes", "nodes", "vessels", "parts"]
_MOST_BRICKS = 64


class _Refused(Exception):
    def __init__(self, code, text):
        super().__init__(text)
        self.code = code


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # on Windows this would let another program take the port

    def __init__(self, port=0, host="127.0.0.1"):
        super().__init__((host, port), _Handler)
        self.key = secrets.token_urlsafe(24)
        self.session = Session()
        self.address = f"http://127.0.0.1:{self.server_port}/?key={self.key}"

    def handle_error(self, request, client_address):
        # the browser may drop a request it no longer needs
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)

    def start(self):
        threading.Thread(target=self.serve_forever, daemon=True, name="vascgraph-server").start()

    def close(self):
        self.shutdown()
        self.server_close()
        self.session.close()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "vascgraph"
    sys_version = ""
    timeout = 600
    server: Server

    def log_message(self, *a):
        pass

    # ---- who may ask

    def _check(self, query):
        host = (self.headers.get("Host") or "").lower()
        name = host.rsplit(":", 1)[0]
        if name not in ("127.0.0.1", "localhost"):
            raise _Refused(403, "this server answers its own computer only")
        origin = self.headers.get("Origin")
        if origin and origin.lower() != f"http://{host}":
            raise _Refused(403, "requests from other web pages are refused")
        cookies = dict(
            c.strip().split("=", 1) for c in (self.headers.get("Cookie") or "").split(";") if "=" in c
        )
        given = query.get("key") or cookies.get(self._cookie) or ""
        if not secrets.compare_digest(given.encode(), self.server.key.encode()):
            raise _Refused(403, "open the full address that vascgraph printed, with its key")

    @property
    def _cookie(self):
        return f"vascgraph-{self.server.server_port}"

    # ---- answering

    def _send(self, body, kind="application/octet-stream", code=200, **headers):
        body = body if isinstance(body, (bytes, memoryview)) else bytes(body)
        self.send_response(code)
        self.send_header("Content-Type", kind + ("; charset=utf-8" if kind.startswith("text") else ""))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; frame-ancestors 'none'",
        )
        for k, v in headers.items():
            self.send_header(k.replace("_", "-"), v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, code=200):
        self._send(json.dumps(data, default=_plain).encode(), "application/json", code)

    def _answer(self, table):
        url = urllib.parse.urlsplit(self.path)
        query = dict(urllib.parse.parse_qsl(url.query, keep_blank_values=True))
        try:
            self._check(query)
            for name, act in table.items():
                if url.path == name or (name.endswith("/") and name != "/" and url.path.startswith(name)):
                    return act(self, url.path[len(name) :], query)
            raise _Refused(404, "not found")
        except _Refused as e:
            code, text = e.code, str(e)
        except Busy as e:
            code, text = 409, str(e)
        except (KeyError, IndexError, ValueError, TypeError, ImportError) as e:
            code, text = 400, str(e.args[0]) if e.args else type(e).__name__
        except ConnectionError:
            raise
        except OSError as e:
            code, text = 400, e.strerror or str(e)
        # what is left of the request body would be read as the next request
        self.close_connection = True
        self._json(dict(error=text), code)

    def do_GET(self):
        self._answer(_GET)

    def do_POST(self):
        self._answer(_POST)

    # ---- pages

    def _page(self, rest, query):
        if (
            "key" in query
        ):  # Lax, so that a link in a notebook works; keep the key out of the address bar and the history
            cookie = f"{self._cookie}={self.server.key}; Path=/; HttpOnly; SameSite=Lax"
            return self._send(b"", "text/html", 303, Location="/", Set_Cookie=cookie)
        return self._file("index.html", query)

    def _file(self, name, query):
        f = (_STATIC / name).resolve()
        if not f.is_relative_to(_STATIC.resolve()) or not f.is_file():
            raise _Refused(404, "not found")
        self._send(f.read_bytes(), _KINDS.get(f.suffix, "application/octet-stream"))

    def _about(self, rest, query):
        try:
            import importlib.util

            torch = importlib.util.find_spec("torch") is not None
        except (ImportError, ValueError):
            torch = False
        models = [
            dict(id=k, title=m.title, megabytes=m.megabytes, licence=m.licence) for k, m in MODELS.items()
        ]
        self._json(
            dict(version=__version__, formats=[*supported_formats(), ".raw"], models=models, torch=torch,
                 ai=assistant.available(), ai_key=assistant.key_is_set(), ai_model=assistant.MODEL,
                 can_torch=not (sys.platform == "darwin" and platform.machine() == "x86_64"), threads=os.cpu_count())
        )  # fmt: skip

    # ---- data

    def _state(self, rest, query):
        self._json(self.server.session.state())

    def _layer(self, rest, query):
        self._json(self.server.session.describe(int(rest)))

    def _slice(self, rest, query):
        layer = self.server.session.layer(int(rest))
        axis = query["axis"]
        if axis not in ("x", "y", "z"):
            raise ValueError("axis must be x, y or z")
        a, step = layer.pyramid.slice(axis, int(query["index"]))
        self._send(
            np.ascontiguousarray(a).tobytes(),
            X_Rows=str(a.shape[0]),
            X_Columns=str(a.shape[1]),
            X_Step=str(step),
        )

    def _graph(self, rest, query):
        s = self.server.session
        with s._lock:
            if s.graph is None:
                raise ValueError("there is no graph yet")
            if rest not in ("info", *_DRAWN):
                raise _Refused(404, "not found")
            data = s.about if rest == "info" else s.drawing[rest]
        if rest == "info":
            self._json(data)
        else:
            self._send(data)

    def _flow(self, rest, query):
        s = self.server.session
        with s._lock:
            if s.flow is None:
                raise ValueError("choose the sources and sinks first")
            if rest not in ("info", *_FLOW):
                raise _Refused(404, "not found")
            data = s.flow_drawing[rest]
        if rest == "info":
            self._json(data)
        else:
            self._send(data)

    def _openings(self, rest, query):
        self._json(self.server.session.openings(query["vessels"]))

    def _proposal(self, rest, query):
        self._json(self.server.session.proposal)

    def _mesh(self, rest, query):
        graph, tile, detail = rest.split("/")
        self._send(self.server.session.surface(int(graph), int(tile), min(2.0, max(0.3, float(detail)))))

    def _export(self, rest, query):
        name, data = self.server.session.export(rest)
        self._send(data, Content_Disposition=f"attachment; filename*=UTF-8''{urllib.parse.quote(name)}")

    def _list(self, rest, query):
        """The folders and files of this computer, so that large files need no upload."""
        here = Path(query.get("path") or Path.cwd()).expanduser().resolve()
        if not here.is_dir():
            here = here.parent
        ends = (*supported_formats(), ".raw", ".json")
        folders, found = [], []
        with os.scandir(here) as entries:
            for e in entries:
                if e.name.startswith("."):
                    continue
                try:
                    if e.is_dir():
                        folders.append(dict(name=e.name, open=e.name.lower().endswith(".zarr")))
                    elif e.name.lower().endswith(ends) or not Path(e.name).suffix:
                        found.append(dict(name=e.name, bytes=e.stat().st_size))
                except OSError:
                    continue
        key = lambda e: e["name"].lower()
        up = None if here.parent == here else str(here.parent)
        self._json(dict(path=str(here), up=up, home=str(Path.home()), separator=os.sep,
                        folders=sorted(folders, key=key), files=sorted(found, key=key)))  # fmt: skip

    # ---- orders

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > _MOST_JSON:
            raise _Refused(413, "the request is too large")
        data = json.loads(self.rfile.read(n) or b"{}")
        if not isinstance(data, (dict, list)):
            raise TypeError("bad request")
        return data

    def _bricks(self, rest, query):
        asked = self._body()
        pyramid = self.server.session.layer(int(rest)).pyramid
        if len(asked) > _MOST_BRICKS:
            raise ValueError("too many bricks at once")
        self._send(b"".join(pyramid.brick(*(int(v) for v in b)) for b in asked))

    def _upload(self, rest, query):
        """One file of an upload. Files with the same batch name are opened together."""
        batch = "".join(c for c in query["batch"] if c.isalnum())
        name = PurePosixPath(query["name"].replace("\\", "/"))
        parts = [p for p in name.parts if p not in ("/", "..", ".")]
        if not batch or not parts or any(":" in p or "\0" in p for p in parts):
            raise ValueError("bad file name")
        left = int(self.headers["Content-Length"])
        out = Path(self.server.session.folder, "uploads", batch, *parts)
        if left > shutil.disk_usage(self.server.session.folder).free:
            raise _Refused(507, f"there is too little free space in {tempfile.gettempdir()} to copy this file. "
                                "Use Browse disk, which opens files where they are")  # fmt: skip
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(out, "wb") as f:
                while left:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        raise ConnectionError("the upload stopped")
                    f.write(chunk)
                    left -= len(chunk)
        except BaseException:
            out.unlink(missing_ok=True)
            raise
        self._json({})

    def _what(self, order):
        """The path and the reading options in an order to open something."""
        options = {
            k: order[k]
            for k in ("channel", "time", "image", "level", "shape", "dtype")
            if order.get(k) is not None
        }
        if "batch" in order:
            batch = "".join(c for c in order["batch"] if c.isalnum())
            folder = Path(self.server.session.folder, "uploads", batch)
            if not batch or not folder.is_dir():
                raise ValueError("nothing was uploaded")
            path = uploaded(folder)
        else:
            path = order["path"]
        return path, options

    def _open(self, rest, query):
        path, options = self._what(self._body())
        self.server.session.open(path, **options)
        self._json({})

    def _mask(self, rest, query):
        """Open a mask, change how far it grows, or with nothing in the order take it away."""
        order, session = self._body(), self.server.session
        if "batch" in order or "path" in order:
            path, options = self._what(order)
            session.open_mask(path, order.get("grow"), **options)
        elif "grow" in order:
            session.grow_mask(order["grow"])
        else:
            session.drop_mask()
        self._json({})

    def _edit(self, rest, query):
        """Change the vessel map or the graph by hand. A change of the map is made at once, and one of the graph starts."""
        o, session = self._body(), self.server.session
        what, _, do = rest.partition("/")
        if what == "map" and do in ("paint", "erase", "remove-piece"):
            k = session.scale()
            if do == "remove-piece":
                change = dict(do="remove piece", at=[float(v) / k for v in o["at"]])
            else:
                points = [[float(v) / k for v in p] for p in o["points"]]
                change = dict(do=do, points=points, radius=float(o["radius"]) / k)
                if o.get("flat"):
                    change["flat"] = o["flat"]
            return self._json(session.edit_map(change))
        if what == "map" and do in ("undo", "redo"):
            return self._json(session.undo_map(do == "redo"))
        if what == "map" and do == "start":
            path, options = self._what(o) if "batch" in o or "path" in o else (None, {})
            session.start_map(o["how"], path, o.get("threshold"), **options)
        elif what == "graph" and do == "trace":
            line = session.trace(o["points"], o.get("radius"), o.get("follow", True), o.get("dark"))
            return self._json(line)
        elif what == "graph" and do == "add":
            session.add_vessel(o["points"], o.get("radius"), o.get("follow", True), o.get("dark"))
        elif what == "graph" and do == "remove":
            session.remove_vessels(o["vessels"])
        elif what == "graph" and do in ("undo", "redo"):
            session.undo_graph(do == "redo")
        else:
            raise _Refused(404, "not found")
        self._json({})

    def _rays(self, rest, query):
        o = self._body()
        self._json(
            self.server.session.rays(int(rest), o["rays"], o["low"], o["high"], float(o.get("reach") or 0))
        )

    def _sample(self, rest, query):
        self._body()  # unread, it would be taken for the next request
        data, _ = synthetic_vessels(128)
        self.server.session.show(Volume(data.astype("u1"), (1.0, 1.0, 1.0), "um", "Example vessels"))
        self._json({})

    def _respace(self, rest, query):
        order = self._body()
        self.server.session.respace(order["spacing"], order.get("unit"))
        self._json({})

    def _run(self, rest, query):
        self.server.session.run(self._body())
        self._json({})

    def _nodes(self, rest, query):
        self.server.session.nodes(self._body().get("spacing"))
        self._json({})

    def _largest(self, rest, query):
        self.server.session.largest(self._body()["only"])
        self._json({})

    def _look(self, rest, query):
        self.server.session.look(self._body()["smooth"])
        self._json({})

    def _top(self, rest, query):
        self.server.session.turn(self._body()["top"])
        self._json({})

    def _direct(self, rest, query):
        o = self._body()
        self.server.session.direct(o["sources"], o["sinks"], o.get("levels_from"), o.get("notes") or ())
        self._json({})

    def _ask_ai(self, rest, query):
        o = self._body()
        self.server.session.ask_ai(o["vessels"], o.get("about"), str(o.get("key") or "").strip() or None)
        self._json({})

    def _share(self, rest, query):
        o = self._body()
        s = self.server.session
        data = share.page(s, str(o.get("title") or ""), str(o.get("notes") or ""), bool(o.get("image", True)))
        name = urllib.parse.quote(f"{s.stem}.html")
        self._send(data, "text/html", Content_Disposition=f"attachment; filename*=UTF-8''{name}")

    def _stop(self, rest, query):
        self._body()
        self.server.session.stop()
        self._json({})


def _plain(v):
    return v.tolist() if isinstance(v, (np.generic, np.ndarray)) else str(v)


_GET = {
    "/": _Handler._page,
    "/static/": _Handler._file,
    "/api/about": _Handler._about,
    "/api/state": _Handler._state,
    "/api/layer/": _Handler._layer,
    "/api/slice/": _Handler._slice,
    "/api/graph/": _Handler._graph,
    "/api/flow/": _Handler._flow,
    "/api/openings": _Handler._openings,
    "/api/proposal": _Handler._proposal,
    "/api/mesh/": _Handler._mesh,
    "/api/export/": _Handler._export,
    "/api/list": _Handler._list,
}
_POST = {
    "/api/bricks/": _Handler._bricks,
    "/api/upload": _Handler._upload,
    "/api/open": _Handler._open,
    "/api/mask": _Handler._mask,
    "/api/edit/": _Handler._edit,
    "/api/rays/": _Handler._rays,
    "/api/sample": _Handler._sample,
    "/api/spacing": _Handler._respace,
    "/api/run": _Handler._run,
    "/api/nodes": _Handler._nodes,
    "/api/largest": _Handler._largest,
    "/api/look": _Handler._look,
    "/api/top": _Handler._top,
    "/api/direct": _Handler._direct,
    "/api/ask-ai": _Handler._ask_ai,
    "/api/share": _Handler._share,
    "/api/stop": _Handler._stop,
}
