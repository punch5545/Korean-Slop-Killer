import http.client
import importlib.util
import json
import threading
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(pkg) for pkg in (
    "torch", "transformers", "tokenizers", "safetensors"
)), "optional pretrained dependencies")
class BridgeTests(unittest.TestCase):
    def setUp(self):
        from scripts.browser_exaone import Handler, ThreadingHTTPServer

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.engine = None
        self.server.slots = threading.BoundedSemaphore(1)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(self, path="/score", method="POST", texts=None, **headers):
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=5)
        try:
            body = json.dumps({"profile": "exaone-blog", "texts": ["첫 문단"] if texts is None else texts})
            conn.request(method, path, body, {"Content-Type": "application/json",
                                            "Host": "127.0.0.1:17864", "X-KSK-Local": "1", **headers})
            res = conn.getresponse()
            self.assertIsNone(res.getheader("Access-Control-Allow-Origin"))
            return res.status, res.read()
        finally:
            conn.close()

    def test_validation(self):
        self.assertEqual(self.request(method="OPTIONS")[0], 501)
        self.assertEqual(self.request(Host="bad.example")[0], 403)
        self.assertEqual(self.request(**{"X-KSK-Local": ""})[0], 403)
        self.assertEqual(self.request(texts=["a"] * 9)[0], 400)
        self.assertEqual(self.request("/rewrite", texts=["a" * 601])[0], 400)
        self.assertEqual(self.request("/rewrite", texts=["a", "b"])[0], 400)
        self.assertEqual(self.request("/other")[0], 404)

    def test_round_trip(self):
        from unittest.mock import Mock
        engine = Mock()
        engine.run.return_value = {"logits": [0.5]}
        self.server.engine = engine
        status, result = self.request()
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(result), {"logits": [0.5]})
        engine.run.assert_called_once_with("/score", "exaone-blog", ["첫 문단"])
