"""Local userscript bridge. Only plain paragraphs and a profile cross the loopback socket."""

import json
import math
import os
import threading
import sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from korean_slop_killer.device import resolve_device
from scripts.score_pretrained import LocalEditor, NAMES, ROOT, StyleClassifier, torch
from korean_slop_killer.revision import candidates

ADDRESS = ("127.0.0.1", 17864)


class Engine:
    def __init__(self):
        self.device = resolve_device()
        if self.device == "cpu":
            torch.set_num_threads(min(8, torch.get_num_threads()))
        self.root = ROOT / ".venv/pretrained"
        self.editor = LocalEditor(self.root, self.device)
        self.models = {}
        self.score_lock = threading.Lock()
        self.edit_lock = threading.Lock()

    def run(self, path, profile, texts):
        if path == "/rewrite":
            original = texts[0]
            with self.edit_lock:
                generated = self.editor.suggest(original)
            rules = candidates(original)
            variants = candidates(original, generated)
            if not variants:
                return {"options": [], "draft": None}
            logits = self.run("/score", profile, variants)["logits"]
            options = [dict(text=t, logit=z, generated=t not in rules)
                       for t, z in zip(variants, logits)]
            # Only the client knows the active sliders and warning threshold.
            return {"options": options}
        with self.score_lock:
            if profile not in self.models:
                model = StyleClassifier(profile, self.root, self.device)
                model.restore(ROOT / "artifacts" / NAMES[profile] / "adapter.safetensors")
                self.models[profile] = model
            model = self.models[profile]
            # The same paragraph must score identically when pasted on its own.
            logits = [model.predict_logits([t])[0] for t in texts]
            if not all(map(math.isfinite, logits)):
                raise ValueError("Nonfinite logits")
            return {"logits": logits}


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def log_message(self, *args):
        pass  # No paragraph, URL or request logging.

    def reply(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        # No CORS or preflight. Ordinary page scripts cannot send this custom header.
        if (self.headers.get("Host") != "%s:%s" % ADDRESS or
                self.headers.get("X-KSK-Local") != "1" or
                self.headers.get_content_type() != "application/json"):
            return self.reply(403, {})
        if self.path not in ("/score", "/rewrite"):
            return self.reply(404, {})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 100000:
                return self.reply(413, {})
            obj = json.loads(self.rfile.read(size).decode("utf8"))
            profile, texts = obj["profile"], obj["texts"]
            editing = self.path == "/rewrite"
            if (profile not in ("exaone", "exaone-blog") or not isinstance(texts, list)
                    or not 1 <= len(texts) <= (1 if editing else 8)
                    or not all(isinstance(t, str) and t.strip() and len(t) <= (600 if editing else 3000)
                               for t in texts)):
                raise ValueError()
        except (ValueError, TypeError, KeyError, RecursionError):
            return self.reply(400, {})
        if not self.server.slots.acquire(blocking=False):
            return self.reply(503, {})
        try:
            response = self.server.engine.run(self.path, profile, texts)
        except Exception as exc:
            print("Local inference failed", type(exc).__name__, flush=True)
            return self.reply(500, {})
        finally:
            self.server.slots.release()
        self.reply(200, response)


def serve(engine):
    with ThreadingHTTPServer(ADDRESS, Handler) as server:
        server.engine = engine
        server.slots = threading.BoundedSemaphore(4)
        print(f"EXAONE {engine.device} http://{ADDRESS[0]}:{ADDRESS[1]}  (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    serve(Engine())
