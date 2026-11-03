import tempfile
from pathlib import Path
import unittest

import h5py
import numpy as np
from scripts.get_ap_scores_from_predictions import get_results_from_predictions, remove_empty_rows


class EventExportTests(unittest.TestCase):
    def test_false_positive_on_background_is_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.h5"
            with h5py.File(path, "w") as file:
                group = file.create_group("recording")
                group.create_dataset("event_predictions", data=[[0, 3, 4, .9], [0, 0, 1, .8]])
                group.create_dataset("event_truths", data=[[0, 0, 1], [0, 6, 7]])
                group.create_dataset("target", data=[[1], [0], [0], [0], [0], [0], [1]])
            labels = ["call"]
            table = get_results_from_predictions(path, labels)
            row = table.iloc[0]
            self.assertEqual(labels, ["call"])
            self.assertEqual((row["TP"], row["FP"], row["FN"]), (1, 1, 1))
            self.assertEqual(row["Average Precision"], .25)

    def test_legacy_padded_export_is_not_silently_mislabeled_event_ap(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.h5"
            with h5py.File(path, "w") as file:
                file.create_group("recording").create_dataset("segmented_target", data=[[1]])
            with self.assertRaisesRegex(ValueError, "Legacy padded export"):
                get_results_from_predictions(path, ["call"])

    def test_all_background_rows_remain_for_frame_and_legacy_ap(self):
        pred, target = remove_empty_rows(np.array([[.99], [.8]]), np.array([[0], [1]]))
        self.assertEqual(len(pred), 2)
        self.assertEqual(len(target), 2)


if __name__ == "__main__":
    unittest.main()
