"""`update-check` against a stub release service. No test here reaches the network."""

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from support import adapter_cli, fixture

from mantra_pharmpy import __version__
from mantra_pharmpy.update_check import URL_VARIABLE, update_check


@pytest.fixture
def stub(monkeypatch):
    """`stub(status, body)` serves one answer and records the requests made."""
    servers, release = [], threading.Event()

    def start(status=200, body=None, hang=False):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append(dict(self.headers))
                if hang:
                    release.wait(30)
                    return
                payload = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        monkeypatch.setenv(URL_VARIABLE, f"http://127.0.0.1:{server.server_port}/latest")
        return requests

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    yield start
    release.set()
    for server in servers:
        server.shutdown()
        server.server_close()


def release_of(tag):
    return {"tag_name": tag, "html_url": f"https://example.invalid/{tag}"}


def test_a_later_release_is_newer(stub):
    requests = stub(body=release_of("v99.0.0"))
    check = update_check()
    assert (check["status"], check["latest"], check["installed"]) == ("newer", "99.0.0", __version__)
    assert check["release_url"] == "https://example.invalid/v99.0.0"
    assert "Authorization" not in requests[0]


@pytest.mark.parametrize("tag", [f"v{__version__}", "v0.0.1", f"v{__version__}-rc.1"])
def test_an_equal_or_earlier_release_is_current(stub, tag):
    stub(body=release_of(tag))
    assert update_check()["status"] == "current"


def test_versions_compare_as_numbers(stub):
    stub(body=release_of("v0.10.0"))
    assert update_check("0.9.0")["status"] == "newer"


def test_offline_is_unavailable(monkeypatch):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    monkeypatch.setenv(URL_VARIABLE, f"http://127.0.0.1:{port}/latest")
    check = update_check()
    assert check["status"] == "unavailable" and check["detail"]


def test_a_service_that_never_answers_times_out(stub):
    stub(hang=True)
    check = update_check(timeout=0.2)
    assert (check["status"], check["detail"]) == ("unavailable", "no answer within 0.2 s")


@pytest.mark.parametrize("status,body", [
    (403, {"message": "API rate limit exceeded"}), (429, {}), (404, {"message": "Not Found"}),
    (500, {}), (200, b"<html>"), (200, {}), (200, []), (200, release_of("nightly")),
])
def test_what_cannot_be_read_is_unavailable_and_exits_zero(stub, status, body):
    stub(status, body)
    done = adapter_cli("update-check", "--json", check=False)
    assert done.returncode == 0, done.stderr
    check = json.loads(done.stdout)
    assert check["status"] == "unavailable" and check["detail"]
    assert done.stderr == ""


def test_text_names_both_versions_and_the_link(stub):
    stub(body=release_of("v99.0.0"))
    done = adapter_cli("update-check")
    assert done.stdout == (
        f"mantra-pharmpy 99.0.0 is available; this is {__version__}\nhttps://example.invalid/v99.0.0\n"
    )


def test_no_other_command_asks(stub, tmp_path):
    requests = stub(body=release_of("v99.0.0"))
    adapter_cli("--help")
    model = tmp_path / "model.json"
    model.write_bytes(json.dumps(fixture("one_compartment_oral.model.json")).encode())
    done = adapter_cli("export-model", model, tmp_path / "out.json")
    assert requests == [] and "99.0.0" not in done.stdout + done.stderr
