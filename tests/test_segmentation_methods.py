"""Exercise the actual upstream functions without importing the training stack."""
import ast
from itertools import groupby
from pathlib import Path
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d, gaussian_laplace, minimum_filter1d, maximum_filter1d
from skimage.filters import threshold_otsu


def load_segmentation():
    source = ast.parse((Path(__file__).resolve().parents[1] / "nn/utils.py").read_text())
    names = {"pad_left_right", "get_intervalls", "avg_pooling", "max_pooling",
             "filter_indicators", "canny", "fuse_to_segmented_predictions"}
    namespace = dict(globals())
    exec(compile(ast.Module(body=[item for item in source.body if isinstance(item, ast.FunctionDef)
                                 and item.name in names], type_ignores=[]), "nn/utils.py", "exec"), namespace)
    return namespace


class SegmentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.functions = load_segmentation()

    def test_avg_max_short_clips_and_tiny_kernels(self):
        for method in ("avg", "max"):
            for sigma in (.00001, 100):
                params = {"sample_rate": 8, "fe_sample_rate": 8, "sigma_s": sigma, "metric_threshold": .25}
                _, intervals = self.functions["fuse_to_segmented_predictions"](torch.tensor([0.]), torch.tensor([.9]), params, method)
                self.assertEqual(intervals, [(0, 0)])

    def test_canny_silence_and_single_frame(self):
        params = {"sigma_s": .1, "maxfilt_s": .1, "max_duration_s": .5, "lowP": .125}
        for count in (1, 50):
            result = self.functions["canny"](np.arange(count) / 50, np.full(count, .01), params)
            self.assertEqual(result.shape, (0, 2))

    def test_canny_singleton_extremum_is_not_dropped(self):
        result = self.functions["filter_indicators"](np.array([0., 3., 0.]), np.array([False, True, False]))
        self.assertEqual(result, [1])

    def test_canny_configured_finite_peak(self):
        time = np.arange(100) / 100
        signal = np.exp(-((time - .5) / .08) ** 2)
        params = {"sigma_s": .02, "maxfilt_s": .02, "max_duration_s": .3, "lowP": .125}
        result = self.functions["canny"](time, signal, params)
        self.assertTrue(len(result) > 0)
        self.assertTrue(np.all(result[:, 1] > result[:, 0]))

    def test_corrected_public_method_uses_real_fuser_and_half_open_matching(self):
        namespace = dict(self.functions)
        source = ast.parse((Path(__file__).resolve().parents[1] / "nn/utils.py").read_text())
        mixin = next(item for item in source.body if isinstance(item, ast.ClassDef) and item.name == "FusedSegmentationMixin")
        exec(compile(ast.Module(body=[mixin], type_ignores=[]), "nn/utils.py", "exec"), namespace)
        model = namespace["FusedSegmentationMixin"]()
        model.cfg = SimpleNamespace(sample_rate=8)
        targets = torch.tensor([[[0], [1], [1], [0], [0], [0], [0], [1]]])
        probs = torch.where(targets.bool(), .9, .01)
        sample = {"target": targets, "source_size": 8}
        params = {"sigma_s": .125, "metric_threshold": .25, "iou_threshold": 1.}
        for method in ("avg", "max"):
            result = model.get_segmented_probs_and_targets(sample, probs, dict(params), method)
            self.assertEqual(result["metrics"]["average_precision"], 1.)
            self.assertEqual((result["metrics"]["tp"], result["metrics"]["fp"], result["metrics"]["fn"]), (2, 0, 0))
            self.assertEqual([(p.start, p.end) for p in result["predictions"]], [(1, 3), (7, 8)])
            low = model.get_segmented_probs_and_targets(sample, torch.full_like(probs, .01), dict(params), method)
            self.assertEqual((low["metrics"]["average_precision"], low["metrics"]["fn"]), (0, 2))


if __name__ == "__main__":
    unittest.main()
