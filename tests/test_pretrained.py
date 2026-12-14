"""Small offline checks. Integration checks run when both local base and adapter exist."""

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AVAILABLE = all(importlib.util.find_spec(pkg) for pkg in ("torch", "transformers", "safetensors", "tokenizers"))


@unittest.skipUnless(AVAILABLE, "optional pretrained dependencies")
class PretrainedTests(unittest.TestCase):
    def test_lora_only(self):
        import torch
        from korean_slop_killer.pretrained import LoRALinear
        base = torch.nn.Linear(4, 3)
        layer = LoRALinear(base)
        x = torch.eye(4)
        torch.testing.assert_close(layer(x), base(x))
        layer(x).sum().backward()
        self.assertIsNone(base.weight.grad)
        self.assertGreater(layer.up.weight.grad.abs().sum().item(), 0)

    def test_disjoint_splits(self):
        from scripts.train_pretrained import splits
        rows = [dict(blog_id=b, log_no=i) for b in ("a", "b") for i in range(4) for _ in range(2)]
        rows.append(dict(blog_id="a", log_no=8))
        for name, train, test in splits(rows, len(rows) - 1):
            self.assertNotIn(len(rows) - 1, train)
            posts = lambda indices: {(rows[i]["blog_id"], rows[i]["log_no"]) for i in indices}
            self.assertFalse(posts(train) & posts(test))
            if name != "post":
                self.assertTrue(all(rows[i]["blog_id"] != name for i in train))
                self.assertTrue(all(rows[i]["blog_id"] == name for i in test))

    def test_baseline_and_blend(self):
        from scripts.score_pretrained import blend_logit, load_baseline
        model = load_baseline()
        plain = model.score_paragraph("복사본을 저장한 다음 파일을 열었다.")
        marked = model.score_paragraph("⚠️ 복사본을 저장한 다음 파일을 열었다.")
        self.assertEqual(plain["logit_style"], marked["logit_style"])
        self.assertAlmostEqual(blend_logit(plain["logit_style"], plain), plain["logit_total"])
        self.assertAlmostEqual(blend_logit(1, marked) - blend_logit(1, plain),
                               marked["logit_emoji"] - plain["logit_emoji"])

    def check_model(self, key):
        import torch
        from korean_slop_killer.pretrained import MODELS, NAMES, StyleClassifier, LIMIT
        root = ROOT / ".venv/pretrained"
        path = ROOT / "artifacts" / NAMES[key] / "adapter.safetensors"
        if not path.exists() or not (root / MODELS[key][0].split("/")[-1]).exists():
            self.skipTest("no local weights")
        from korean_slop_killer.device import resolve_device
        device = resolve_device()
        model = StyleClassifier(key, root, device)
        model.restore(path)
        text = "파일을 열고 첫 줄을 읽었다."
        ids, lengths = model.encode([text, "⚠️ " + text, text * 100])
        self.assertEqual(lengths[2], LIMIT)
        self.assertTrue(torch.equal(ids[0], ids[1]))
        with torch.no_grad():
            actual = model.suffix(model.prefix(ids))
            if key.startswith("exaone"):
                ref = model.base(input_ids=ids, use_cache=False).last_hidden_state
            else:
                pos = torch.arange(ids.size(1), device=device)[None, None].expand(3, len(ids), -1)
                ref = model.base(model.base.embed_tokens(ids), pos)[0]
            torch.testing.assert_close(actual, ref)
        logits = model.predict_logits([text, "⚠️ " + text])
        self.assertAlmostEqual(*logits)
        self.assertTrue(torch.isfinite(torch.tensor(logits)).all())

    def test_exaone(self):
        self.check_model("exaone")

    def test_exaone_blog(self):
        self.check_model("exaone-blog")

    def test_kanana(self):
        self.check_model("kanana")
