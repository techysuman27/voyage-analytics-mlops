"""
Run the API with waitress, a production WSGI server (works on Windows and Linux).

    <venv python> 03_flask_api/serve.py            # http://127.0.0.1:8000
    PORT=8000 THREADS=4 MODEL_DIR=... are read from the environment (Docker sets them).

Why not `flask run`? Flask's built-in server is for development: it prints a warning saying so,
handles requests one at a time and isn't hardened. waitress handles several requests at once
(threads), times out slow clients and is pure Python (no compiler, no Windows issues).
"""
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from voyage_api import create_app  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")   # one JSON line per request
app = create_app()

if __name__ == "__main__":
    from waitress import serve
    host = os.environ.get("HOST", "127.0.0.1")    # Docker sets 0.0.0.0 so the container is reachable
    port = int(os.environ.get("PORT", "8000"))
    threads = int(os.environ.get("THREADS", "4"))
    logging.getLogger("voyage.api").info(f'{{"event": "serving", "host": "{host}", "port": {port}, "threads": {threads}}}')
    serve(app, host=host, port=port, threads=threads)
