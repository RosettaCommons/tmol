"""Serve release candidates over HTTP so pip exercises package discovery."""

from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
from threading import Thread


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_head(self):
        # A development checkout can still carry the last public version.
        # Only third-party requirements may resolve from the public index.
        match = re.fullmatch(r"/simple/([a-z0-9]+(?:-[a-z0-9]+)*)/", self.path)
        if match and match[1] != "tmol" and not match[1].startswith("tmol-"):
            self.send_response(302)
            self.send_header("Location", "https://pypi.org" + self.path)
            self.end_headers()
            return None
        return super().send_head()


@contextmanager
def serve(directory: Path):
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(QuietHandler, directory=str(directory.resolve()))
    )
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
