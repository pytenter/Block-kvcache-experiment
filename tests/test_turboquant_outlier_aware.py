import json
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "blockgtq"))
sys.path.insert(0, str(ROOT / "third_party" / "blockgtq" / "bench"))

from blockgtq.tq import OutlierAwareTurboQuantMSE, TurboQuantMSE
from bench_longbench import build_oa_tq_quantizers, build_uniform_tq_v_quantizers

ARTIFACT = ROOT / "results/experiment_records/turboquant_oa_stage_a_20260721/outlier_indices.json"


class RecordingQuantizer:
    instances = []

    def __init__(self, d, bit_width, seed=42, device=None):
        self.d = d
        self.bit_width = bit_width
        self.seed = seed
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self.calls = []
        RecordingQuantizer.instances.append(self)

    def compress_decompress(self, x):
        self.calls.append(tuple(x.shape))
        return x


class OutlierAwareTurboQuantMSETest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with ARTIFACT.open(encoding="utf-8") as f:
            cls.indices = json.load(f)

    def test_indices_integrity(self):
        entries = self.indices["per_layer_head"]
        self.assertEqual(len(entries), 32 * 8)
        seen = set()
        for entry in entries:
            layer = int(entry["layer"])
            head = int(entry["kv_head"])
            seen.add((layer, head))
            outliers = [int(i) for i in entry["top_indices"]]
            remaining = [i for i in range(128) if i not in set(outliers)]
            self.assertEqual(len(outliers), 32)
            self.assertEqual(len(set(outliers)), 32)
            self.assertTrue(all(0 <= i < 128 for i in outliers))
            self.assertEqual(len(remaining), 96)
            self.assertFalse(set(outliers) & set(remaining))
            self.assertEqual(set(outliers) | set(remaining), set(range(128)))
        self.assertEqual(seen, {(li, hi) for li in range(32) for hi in range(8)})

    def test_shape_preservation(self):
        q = OutlierAwareTurboQuantMSE(0, 8, 128, self.indices, device="cpu")
        for shape in [(1, 1, 8, 128), (2, 16, 8, 128), (1, 128, 8, 128)]:
            x = torch.randn(*shape)
            rec = q.compress_decompress(x)
            self.assertEqual(tuple(rec.shape), shape)
            self.assertTrue(torch.isfinite(rec).all())

    def test_projection_shape_preservation(self):
        q = OutlierAwareTurboQuantMSE(0, 8, 128, self.indices, device="cpu")
        x = torch.randn(2, 16, 8 * 128)
        rec = q.compress_decompress(x)
        self.assertEqual(tuple(rec.shape), tuple(x.shape))
        self.assertTrue(torch.isfinite(rec).all())

    def test_scatter_preserves_original_channel_order(self):
        RecordingQuantizer.instances = []
        q = OutlierAwareTurboQuantMSE(
            0, 8, 128, self.indices, device="cpu", quantizer_cls=RecordingQuantizer)
        values = torch.arange(8 * 128, dtype=torch.float32).reshape(1, 1, 8, 128)
        rec = q.compress_decompress(values)
        self.assertTrue(torch.equal(rec, values))

    def test_quantizer_path_uses_split_mse_instances(self):
        RecordingQuantizer.instances = []
        q = OutlierAwareTurboQuantMSE(
            2, 8, 128, self.indices, outlier_bits=4, normal_bits=3,
            base_seed=500, device="cpu", quantizer_cls=RecordingQuantizer)
        x = torch.randn(2, 3, 8, 128)
        q.compress_decompress(x)
        self.assertEqual(len(RecordingQuantizer.instances), 16)
        outlier_instances = RecordingQuantizer.instances[0::2]
        normal_instances = RecordingQuantizer.instances[1::2]
        self.assertTrue(all(inst.d == 32 and inst.bit_width == 4 for inst in outlier_instances))
        self.assertTrue(all(inst.d == 96 and inst.bit_width == 3 for inst in normal_instances))
        self.assertTrue(all(inst.d != 128 for inst in RecordingQuantizer.instances))
        self.assertEqual(outlier_instances[0].seed, 500 + 2 * 10000 + 1)
        self.assertEqual(normal_instances[7].seed, 500 + 2 * 10000 + 7 * 10 + 2)
        self.assertTrue(all(inst.calls for inst in RecordingQuantizer.instances))
        vq = build_uniform_tq_v_quantizers(1, 8, 128, 2, "cpu")
        self.assertTrue(all(isinstance(qh, TurboQuantMSE) and qh.bit_width == 2
                            for qh in vq[0]))

    def test_runner_builder_uses_correct_layer_indices(self):
        kq, vq = build_oa_tq_quantizers(2, 8, 128, self.indices, 4, 3, 123, 2, "cpu")
        self.assertEqual(len(kq), 2)
        self.assertEqual(len(vq), 2)
        self.assertNotEqual(kq[0].outlier_quantizers[0], kq[1].outlier_quantizers[0])
        self.assertTrue(torch.equal(
            kq[1].outlier_indices[3].cpu(),
            torch.tensor(next(e["top_indices"] for e in self.indices["per_layer_head"]
                              if e["layer"] == 1 and e["kv_head"] == 3))))

    def test_determinism(self):
        torch.manual_seed(7)
        x = torch.randn(2, 5, 8, 128)
        q1 = OutlierAwareTurboQuantMSE(0, 8, 128, self.indices, base_seed=99, device="cpu")
        q2 = OutlierAwareTurboQuantMSE(0, 8, 128, self.indices, base_seed=99, device="cpu")
        q3 = OutlierAwareTurboQuantMSE(0, 8, 128, self.indices, base_seed=100, device="cpu")
        y1 = q1.compress_decompress(x)
        y2 = q2.compress_decompress(x)
        y3 = q3.compress_decompress(x)
        self.assertTrue(torch.equal(y1, y2))
        self.assertFalse(torch.allclose(y1, y3))

    def test_finite_for_random_zero_tiny_and_large(self):
        q = OutlierAwareTurboQuantMSE(0, 8, 128, self.indices, device="cpu")
        inputs = [
            torch.randn(3, 4, 8, 128),
            torch.zeros(3, 4, 8, 128),
            torch.full((3, 4, 8, 128), 1e-30),
            torch.full((3, 4, 8, 128), 1e4),
            torch.randn(3, 4, 8, 128, dtype=torch.float16),
        ]
        for x in inputs:
            rec = q.compress_decompress(x)
            self.assertTrue(torch.isfinite(rec.float()).all())
            self.assertEqual(rec.dtype, x.dtype)


if __name__ == "__main__":
    unittest.main()
