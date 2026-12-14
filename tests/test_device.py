import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
class DeviceTests(unittest.TestCase):
    def test_mps(self):
        from korean_slop_killer.device import resolve_device, model_dtype, torch

        with patch.object(torch.cuda, "is_available", return_value=False), \
                patch.object(torch.backends.mps, "is_available", return_value=True), \
                patch.object(torch.cuda, "is_bf16_supported", side_effect=AssertionError):
            self.assertEqual(resolve_device("auto"), "mps")
            self.assertEqual(model_dtype("mps"), torch.float16)
            with patch.dict("os.environ", KSK_DEVICE="cpu"):
                self.assertEqual(resolve_device(), "cpu")
                self.assertEqual(resolve_device("mps"), "mps")

    def test_cpu_fallback(self):
        from korean_slop_killer.device import resolve_device, torch

        with patch.object(torch.cuda, "is_available", return_value=False), \
                patch.object(torch.backends.mps, "is_available", return_value=False):
            self.assertEqual(resolve_device("auto"), "cpu")
            with self.assertRaises(ValueError):
                resolve_device("mps")
