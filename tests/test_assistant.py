"""The button that asks an AI model. A small server on this computer stands in for the service."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import vascgraph
from vascgraph import assistant
from vascgraph.__main__ import main
from vascgraph.web.server import Server

pytest.importorskip("anthropic")


def call(name, **given):
    return "tool_use", [dict(type="tool_use", id=f"toolu_{name}", name=name, input=given)]


@pytest.fixture
def service(monkeypatch):
    """Answers with the turns in ``service.turns`` and keeps what it was sent."""

    class Service(HTTPServer):
        turns, got, keys, status = [], [], [], 200

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            s = self.server
            s.got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            s.keys.append(self.headers["x-api-key"] or self.headers["Authorization"])
            if s.status == 200:
                turn = s.turns[len(s.got) - 1]
                stop, content = turn(s.got[-1]) if callable(turn) else turn
                usage = dict(input_tokens=100, output_tokens=10)
                out = dict(id="msg_1", type="message", role="assistant", model="m", content=content,
                           stop_reason=stop, stop_sequence=None, usage=usage)  # fmt: skip
            else:
                out = dict(type="error", error=dict(type="authentication_error", message="no"))
            data = json.dumps(out).encode()
            self.send_response(s.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    s = Service(("127.0.0.1", 0), Handler)
    s.turns, s.got, s.keys = [], [], []
    threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{s.server_port}")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    yield s
    s.shutdown()
    s.server_close()


def last_result(request):
    content = request["messages"][-1]["content"][0]["content"]
    return content if isinstance(content, str) else content[0]["text"]


def test_a_proposal(service, graph):
    ends = graph.ends.tolist()
    mark = dict(node=ends[0], role="source", confidence="low", reason="It is wide.")
    seen = []

    def study(request):
        rows = json.loads(last_result(request))["rows"]
        seen.extend(r["node"] for r in rows)
        return call("follow", node=ends[0])

    def wrong(request):
        assert json.loads(last_result(request))["reached_share"] == 1
        return call("propose", openings=[dict(mark, node=10**6)], rest="sink", summary="No.")

    def right(request):
        assert "not a vessel end" in last_result(request)
        return call("propose", openings=[mark], rest="sink", summary="A guess.")

    service.turns = [
        call("vessel_ends"),
        study,
        call("try_directions", sources=ends[:1], sinks=[], rest="sink"),
        wrong,
        right,
        ("end_turn", [dict(type="text", text="Done.")]),
    ]
    found = assistant.ask(graph, "arteries", "a tree", "sk-secret")
    assert found["openings"] == [mark] and found["rest"] == "sink" and found["tokens"] > 0
    assert sorted(seen) == sorted(ends) and service.keys[0].endswith("sk-secret")
    assert "a tree" in service.got[0]["messages"][0]["content"]


def test_problems_are_said_in_words(service, graph):
    service.turns = [("end_turn", [dict(type="text", text="I cannot tell.")])]
    with pytest.raises(RuntimeError, match="gave no proposal"):
        assistant.ask(graph, "both", "", "k")
    service.status = 401
    with pytest.raises(RuntimeError, match="did not accept this key"):
        assistant.ask(graph, "both", "", "k")


def test_from_the_page(service, graph):
    server = Server()
    s = server.session
    try:
        s.show(graph=graph)
        s.wait()
        s.source["name"] = "patient-7.npz"
        with pytest.raises(ValueError, match="enter your key"):
            s.ask_ai("arteries", "", None)
        mark = dict(node=int(graph.ends[0]), role="sink", confidence="high", reason="r")
        service.turns = [call("propose", openings=[mark], rest="neither", summary="S."), ("end_turn", [])]
        s.ask_ai("arteries", "x", "sk-secret")
        s.wait()
        assert s.error is None and s.proposal["openings"] == [mark] and s.state()["proposal"]
        assert s.flow is None  # nothing is used before the user agrees
        assert "sk-secret" not in repr(vars(s)) and "patient-7" not in json.dumps(service.got[0])
    finally:
        server.server_close()
        s.close()


def test_from_python_and_the_command_line(service, graph, tmp_path, capsys, monkeypatch):
    ends = graph.ends.tolist()
    mark = dict(node=ends[0], role="source", confidence="low", reason="It is wide.")
    turns = [call("propose", openings=[mark], rest="sink", summary="A guess."), ("end_turn", [])]
    service.turns = turns * 2
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        vascgraph.ask_ai(graph)
    found = vascgraph.ask_ai(graph, "arteries", key="k")
    assert found.sources == ends[:1] and found.sinks == ends[1:] and found.summary == "A guess."

    service.got.clear()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    f, out = str(graph.save(tmp_path / "g.npz")[0]), str(tmp_path / "d.npz")
    assert main(["flow", f, out, "--ask-ai", "--about", "a mouse"]) == 0
    flow = vascgraph.load(out)
    assert flow.sources == ends[:1] and flow.sinks == ends[1:]
    assert flow.info["openings"][0] == mark and "A guess." in capsys.readouterr().out
    assert "a mouse" in json.dumps(service.got[0]) and "g.npz" not in json.dumps(service.got[0])
