"""Regression tests for real extraction, padding exclusion and export scoring."""
import unittest
import torch

from event_evaluation import extract_events, evaluate_batches


class ThresholdModel:
    """Small actual proposal generator with upstream's inclusive-index contract."""
    def fuse_predict(self, sample_size, probs, method_dict, method="avg"):
        intervals = []
        for row in probs:
            classes = []
            for values in row.T:
                selected = values >= method_dict["metric_threshold"]
                changes = torch.diff(torch.cat((torch.tensor([False]), selected, torch.tensor([False]))).int())
                starts = (changes == 1).nonzero().flatten().tolist()
                ends = (changes == -1).nonzero().flatten().tolist()
                classes.append([[a, b - 1] for a, b in zip(starts, ends)])
            intervals.append(classes)
        return [], intervals, []


class EventEvaluationTests(unittest.TestCase):
    def batch(self, values, targets, padding=None):
        return {"probs": torch.tensor(values).float(), "targets": torch.tensor(targets),
                "source_size": 8, "padding_mask": padding}

    def test_missed_truth_has_no_synthetic_detection(self):
        batch = self.batch([[[.01], [.01], [.01]]], [[[0], [1], [0]]])
        predictions, truths = extract_events(ThresholdModel(), batch, {"metric_threshold": .25})
        self.assertEqual(predictions, [])
        self.assertEqual(len(truths), 1)
        result = evaluate_batches(ThresholdModel(), [batch], 1, {"metric_threshold": .25})
        self.assertEqual((result["average_precision"], result["fn"]), (0, 1))

    def test_final_single_frame_and_padding_are_not_lost_or_scored(self):
        batch = self.batch([[[.01], [.9], [.99]]], [[[0], [1], [1]]], torch.tensor([[False, False, True]]))
        predictions, truths = extract_events(ThresholdModel(), batch, {"metric_threshold": .25})
        self.assertEqual([(p.start, p.end) for p in predictions], [(1, 2)])
        self.assertAlmostEqual(predictions[0].score, .9, places=6)
        self.assertEqual([(t.start, t.end) for t in truths], [(1, 2)])

    def test_variable_length_batches_do_not_cross_match_recordings(self):
        batches = [self.batch([[[.9], [.01]]], [[[0], [0]]]),
                   self.batch([[[.01], [.01], [.01]]], [[[1], [0], [0]]])]
        result = evaluate_batches(ThresholdModel(), batches, 1, {"metric_threshold": .25})
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 1, 1))

    def test_confidence_cutoff_does_not_regenerate_proposals_or_change_ap(self):
        batch = self.batch([[[.4], [.01], [.9]]], [[[1], [0], [1]]])
        low = evaluate_batches(ThresholdModel(), [batch], 1, {"metric_threshold": .25}, confidence_threshold=.2)
        high = evaluate_batches(ThresholdModel(), [batch], 1, {"metric_threshold": .25}, confidence_threshold=.8)
        self.assertEqual((low["average_precision"], high["average_precision"]), (1, 1))
        self.assertEqual((low["fn"], high["fn"]), (0, 1))


if __name__ == "__main__":
    unittest.main()
