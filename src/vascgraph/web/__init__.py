"""The browser interface.

>>> import vascgraph
>>> window = vascgraph.view("raw.tif")  # or a graph, or both
>>> window.close()
"""

from __future__ import annotations

import webbrowser


class Window:
    """A running browser interface. ``address`` opens it, on this computer only."""

    def __init__(self, server):
        self._server = server
        self.address = server.address

    def show(self, volume=None, graph=None, mask=None, mask_grow=0):
        """Show another volume, another graph, or both. With a mask, only what is inside it is kept."""
        self._server.session.show(volume, graph, mask, mask_grow)

    @property
    def graph(self):
        """The graph made or opened in the browser, or None."""
        return self._server.session.graph

    @property
    def vessels(self):
        """A copy of the vessel map as a Volume, with the changes made in the browser, or None.

        It exists once the browser has found the vessels in a raw image, or once you started to change a map there.
        """
        session = self._server.session
        with session._lock:
            if "map" not in session.layers:
                return None
            from ..editing import as_map

            return as_map(session.layers["map"][1].volume)

    def close(self):
        """Stop the interface and delete its temporary files."""
        self._server.close()

    def __repr__(self):
        return f"Window({self.address})"


def view(
    volume=None,
    graph=None,
    *,
    mask=None,
    mask_grow: float = 0,
    port: int = 0,
    browser: bool = True,
    host: str = "127.0.0.1",
) -> Window:
    """Open the browser interface, with a volume, a graph or both when they are given.

    Parameters
    ----------
    volume
        A path, a :class:`~vascgraph.Volume` or a NumPy array with axes z, y, x.
    graph
        A :class:`~vascgraph.VesselGraph`, or the path of a saved one.
    mask, mask_grow
        Keep only what is inside this mask, as in :func:`~vascgraph.segment`.
    port
        Port of the local server. 0 takes a free one.
    browser
        Open the page in the default web browser. Otherwise open ``address`` yourself.
    host
        Network address to listen on. Change it only inside a container, where ``"0.0.0.0"`` lets the port be
        published to the computer that runs the container.
    """
    from .server import Server

    server = Server(port, host)
    server.start()
    window = Window(server)
    if volume is not None or graph is not None:
        window.show(volume, graph, mask, mask_grow)
    if browser:
        webbrowser.open(server.address)
    return window


def _stopped(*_):
    raise KeyboardInterrupt  # sending SIGINT would do nothing in a background job, where it is ignored


def main(argv=None) -> int:
    """Command line: vascgraph app [file]"""
    import argparse
    import signal
    import sys
    import threading

    p = argparse.ArgumentParser(prog="vascgraph app", description="Open VascGraph in the web browser.")
    p.add_argument("file", nargs="?", help="a volume or a saved graph to open")
    p.add_argument("--mask", metavar="FILE", help="show only what is inside this mask, such as a brain mask")
    p.add_argument("--port", type=int, default=0, help="port of the local server (default: a free one)")
    p.add_argument("--no-browser", action="store_true", help="print the address and do not open the browser")
    p.add_argument(
        "--host",
        default="127.0.0.1",
        help="address to listen on; 0.0.0.0 inside a container (default: 127.0.0.1)",
    )
    a = p.parse_args(argv)
    if a.mask and not a.file:
        p.error("--mask needs a volume to open")
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _stopped)  # "docker stop"
    window = None
    try:
        try:
            window = view(port=a.port, browser=False, host=a.host)
        except OSError as e:
            print(f"vascgraph: cannot use port {a.port}: {e.strerror or e}", file=sys.stderr)
            return 1
        if a.file:
            session = window._server.session
            session.open(a.file)
            if a.mask:
                session.wait()
                if session.volume is not None:
                    session.open_mask(a.mask)
        print(f"VascGraph is open at {window.address}\nPress Ctrl+C here to close it.", flush=True)
        if not a.no_browser:
            webbrowser.open(window.address)
        threading.Event().wait()
    except KeyboardInterrupt:
        print()
    finally:
        if window:
            window.close()
    return 0
