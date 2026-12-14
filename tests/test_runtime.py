import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Node
from unittest.mock import Mock

import numpy as np

from data_reader import YOLOCalibrationDataReader
from npu_inference import check_graph, check_profile


class RuntimeTests(unittest.TestCase):
    def test_profile_rejects_missing_or_mixed_providers(self):
        qnn = {"cat": "Node", "args": {"provider": "QNNExecutionProvider"}}
        cpu = {"cat": "Node", "args": {"provider": "CPUExecutionProvider"}}
        self.assertEqual(check_profile([qnn], "htp"), ["QNNExecutionProvider"])
        for trace in ([], [cpu], [qnn, cpu]):
            with self.assertRaises(RuntimeError):
                check_profile(trace, "htp")

    def test_graph_contract(self):
        session = Mock()
        session.get_inputs.return_value = [
            Node(name="image", shape=[1, 3, 640, 640], type="tensor(float)")]
        session.get_outputs.return_value = [
            Node(name="boxes", shape=[1, 8400, 4]),
            Node(name="scores", shape=[1, 8400]),
            Node(name="class_ids", shape=[1, 8400])]
        check_graph(session)
        session.get_outputs.return_value = [Node(name="grid", shape=[1, 7, 7, 30])]
        with self.assertRaises(ValueError):
            check_graph(session)

    def test_calibration_shapes_range_and_rewind(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "one.npy"
            np.save(sample, np.zeros((3, 8, 8)))
            reader = YOLOCalibrationDataReader(tmp, input_name="image", image_size=8)
            self.assertEqual(reader.get_next()["image"].shape, (1, 3, 8, 8))
            self.assertIsNone(reader.get_next())
            for array in [np.full((3, 8, 8), 2.0), np.zeros((3, 7, 8))]:
                reader.rewind()
                np.save(sample, array)
                with self.assertRaises(ValueError):
                    reader.get_next()

    def test_published_measurements(self):
        folder = Path(__file__).resolve().parents[1] / "measurements"
        hashes = set()
        for name in ("cpu", "htp"):
            report = json.loads((folder / (name + ".json")).read_text())
            hashes.add(report["model_sha256"])
            self.assertEqual(report["runs"], len(report["samples_ms"]))
            for p in (50, 95):
                self.assertAlmostEqual(
                    report[f"p{p}_ms"], np.percentile(report["samples_ms"], p), delta=.001)
        self.assertEqual(len(hashes), 1)
