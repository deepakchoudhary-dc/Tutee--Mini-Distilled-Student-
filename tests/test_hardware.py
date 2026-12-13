import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tutee import hardware, models  # noqa: E402


def profile(vram=0.0, ram=16.0, disk=100.0):
    gpu = hardware.Gpu(name="GPU", vram_gb=vram, driver="1", backend="cuda" if vram else "cpu")
    return hardware.Profile("Windows", "AMD64", "3.13", 12, ram, disk, gpu)


class HardwareTests(unittest.TestCase):
    def test_small_gpu_gets_safe_defaults(self):
        result = models.recommend(profile(vram=4.0))
        self.assertEqual(result.key, "coder-0.5b")
        self.assertEqual(result.quant, "nf4")
        self.assertEqual(result.rank, 8)
        self.assertEqual(result.max_seq, 768)

    def test_larger_gpu_scales_model_and_window(self):
        result = models.recommend(profile(vram=10.0))
        self.assertEqual(result.key, "coder-3b")
        self.assertEqual(result.rank, 32)
        self.assertEqual(result.max_seq, 2048)

    def test_disk_can_limit_the_choice(self):
        result = models.recommend(profile(vram=10.0, disk=4.0))
        self.assertEqual(result.key, "coder-0.5b")

    def test_cpu_fallback(self):
        result = models.recommend(profile())
        self.assertEqual(result.key, "coder-0.5b")
        self.assertEqual(result.quant, "none")
        self.assertEqual(result.dtype, "float32")

    def test_parse_nvidia_smi(self):
        gpu = hardware.parse_nvidia_smi("NVIDIA GeForce GTX 1650 Ti, 4096, 592.82\n")
        self.assertEqual(gpu.name, "NVIDIA GeForce GTX 1650 Ti")
        self.assertEqual(gpu.vram_gb, 4.0)
        self.assertEqual(gpu.driver, "592.82")
        self.assertEqual(gpu.backend, "cuda")


if __name__ == "__main__":
    unittest.main()
