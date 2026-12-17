import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from edgebench.__main__ import save
from edgebench.core import benchmark, measure, placement, plan, prepare_input, summarize, validate


class Metrics(unittest.TestCase):
    def test_fps_uses_total_time(self):
        got = summarize([1, 3, 8])
        self.assertEqual(got["fps"], 250)
        self.assertEqual(got["p50"], 3)
        self.assertAlmostEqual(got["p95"], 7.5)

    def test_invalid_timings(self):
        for invalid in ([], [0], [float("nan")], [-1], [float("inf")]):
            with self.assertRaises(ValueError):
                summarize(invalid)

    def test_warmup_excluded(self):
        infer = Mock()
        with patch("edgebench.core.perf_counter_ns", side_effect=[0, 1000000, 2000000, 5000000]):
            self.assertEqual(measure(infer, 4, 2), [1.0, 3.0])
        self.assertEqual(infer.call_count, 6)

    def test_letterbox(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "red.png"
            Image.new("RGB", (8, 4), (255, 0, 0)).save(path)
            a = prepare_input(path, [1, 3, 4, 4])
            self.assertEqual(a.dtype, np.float32)
            self.assertTrue(a.flags.c_contiguous)
            np.testing.assert_allclose(a[0, :, 0, 1], 114 / 255)
            np.testing.assert_allclose(a[0, :, 1, 1], [1, 0, 0])
            for shape in ([1, 3, "h", "w"], [2, 3, 640, 640], [1, 4, 4, 3]):
                with self.assertRaises(ValueError):
                    prepare_input(path, shape)

    def test_gpu_fallback_rejected(self):
        with self.assertRaises(RuntimeError):
            plan("cuda", ["CPUExecutionProvider"])
        events = [{"cat": "Node", "args": {"provider": "CPUExecutionProvider"}}]
        with self.assertRaises(RuntimeError):
            placement(events, "trt")
        self.assertEqual(placement(events, "cpu"), {"CPUExecutionProvider": 1})

    def test_tensorrt_settings(self):
        available = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
        regular = plan("trt", available)
        half = plan("trt16", available)
        self.assertFalse(regular[0][1]["trt_fp16_enable"])
        self.assertTrue(half[0][1]["trt_fp16_enable"])
        self.assertEqual(half[1:], available[1:])

    def test_output_validation(self):
        ref = [np.array([1.0, 2.0])]
        self.assertAlmostEqual(validate([np.array([1.0, 2.1])], ref), 0.1)
        for invalid in ([], [np.array([1.0, np.nan])], [np.array([1.0])]):
            with self.assertRaises(ValueError):
                validate(invalid, ref)

    def test_report_and_protection(self):
        payload = {
            "label": "</script><img src=x>",
            "cases": [{"backend": "cpu", "shape": [1, 3, 4, 4], "samples": [2.0, 4.0]}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report"
            save(payload, out)
            self.assertNotIn(payload["label"], (out / "report.html").read_text(encoding="utf-8"))
            self.assertEqual(json.loads((out / "results.json").read_text()), payload)
            with (out / "samples.csv").open() as f:
                self.assertEqual(len(list(csv.reader(f))), 3)
            with self.assertRaises(FileExistsError):
                save(payload, out)

    def test_actual_onnx_inference(self):
        import onnx
        from onnx import helper as h

        def tensor(name):
            return h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 3, 4, 4])

        graph = h.make_graph(
            [h.make_node("Relu", ["input"], ["output"])],
            "smoke",
            [tensor("input")],
            [tensor("output")],
        )
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "relu.onnx"
            onnx.save(model, path)
            image = Path(tmp) / "test.png"
            Image.new("RGB", (8, 6), (125, 0, 0)).save(image)
            r = benchmark(path, image, "cpu", 1, 1, 3)
            self.assertEqual(len(r["samples"]), 3)
            self.assertEqual(r["max_abs_delta"], 0)
            self.assertIn("CPUExecutionProvider", r["nodes"])

    def test_recorded_results_match_samples(self):
        report = Path(__file__).resolve().parents[1] / "docs/example/results.json"
        data = json.loads(report.read_text(encoding="utf8"))
        for case in data["cases"]:
            self.assertEqual(data["runs"], len(case["samples"]))
            for name, value in summarize(case["samples"]).items():
                self.assertAlmostEqual(value, case[name])


if __name__ == "__main__":
    unittest.main()
