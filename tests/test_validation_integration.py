"""Execute upstream criterion/meter boundaries without loading fairseq models."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from event_evaluation import collect_validation_batches, global_validation_events, validation_event_metrics, retain_validation_batch
from test_event_evaluation import ThresholdModel
import event_evaluation


ROOT = Path(__file__).resolve().parents[1]


def load_method(class_name, method_name, namespace):
    tree = ast.parse((ROOT / "nn/criterions.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name)
    method.decorator_list = []
    exec(compile(ast.Module(body=[method], type_ignores=[]), "nn/criterions.py", "exec"), namespace)
    return namespace[method_name]


class MetricsBoundary:
    def __init__(self):
        self.meters = {}

    def log_scalar(self, *args, **kwargs):
        pass

    def log_derived(self, *args, **kwargs):
        pass

    def log_custom(self, factory, key, value):
        if key not in self.meters:
            self.meters[key] = factory()
        self.meters[key].update(value)


class ValidationIntegrationTests(unittest.TestCase):
    def test_dummy_and_oom_retry_batches_do_not_add_extra_truths(self):
        class Trainer:
            def valid_step(self, sample):
                # A failed attempt can retain model output before a later OOM;
                # Fairseq retries internally before returning one result.
                retain_validation_batch({"attempt": 1})
                retain_validation_batch({"attempt": 2})
                return {"loss": 1}
        with collect_validation_batches() as batches:
            event_evaluation.run_validation_step(Trainer(), None)
            event_evaluation.run_validation_step(Trainer(), {})
            event_evaluation.run_validation_step(Trainer(), {"id": 1})
        self.assertEqual(batches, [{"attempt": 2}])

    def test_nonverbose_forward_retains_real_validation_batch(self):
        namespace = {"torch": torch, "retain_validation_batch": retain_validation_batch}
        forward = load_method("FinetuneCrossEntropyCriterion", "forward", namespace)
        target = torch.tensor([[[0], [1], [0]]])
        mask = torch.tensor([[False, False, True]])
        class Model:
            training = False
            def __call__(self, **kwargs):
                return {"padding_mask": mask}
            def get_logits(self, output, reshape=True):
                return torch.tensor([[[-3.], [3.], [8.]]])
            def get_targets(self, sample, output, reshape=True):
                return target
        criterion = SimpleNamespace(use_focal_loss=False, sentence_avg=False, report_accuracy=False,
                                    segmentation_metrics=True, verbose_tensorboard_logging=False,
                                    compute_loss=lambda *args, **kwargs: (torch.tensor(4.), torch.tensor(0.)))
        with collect_validation_batches() as batches:
            _, _, logs = forward(criterion, Model(), {"net_input": {"source": torch.zeros(1, 8)},
                                                    "target": target, "ntokens": 3})
        self.assertNotIn("_event_batch", logs)
        self.assertTrue(torch.equal(batches[0]["padding_mask"], mask))
        self.assertEqual(batches[0]["probs"].shape, (1, 3, 1))

    def test_both_criteria_reduce_only_small_logs_and_local_batches_produce_checkpoint_scalar(self):
        for class_name in ("FinetuneCrossEntropyCriterion", "ExpandedModelCriterion"):
            boundary = MetricsBoundary()
            namespace = {"torch": torch, "math": math, "metrics": boundary,
                         "utils": SimpleNamespace(item=lambda value: value)}
            reduce_metrics = load_method(class_name, "reduce_metrics", namespace)
            logs = []
            for length in (2, 3):
                logs.append({"loss": 1., "nll_loss": 1., "ntokens": length, "nsentences": 1,
                             "sample_size": length, "_world_size": 1})
            if class_name == "FinetuneCrossEntropyCriterion":
                reduce_metrics(None, logs)
            else:
                reduce_metrics(logs)
            cfg = SimpleNamespace(task=SimpleNamespace(with_labels=True, unique_labels="['call']"),
                                  criterion=SimpleNamespace(segmentation_metrics=True, method="avg", metric_threshold=.25,
                                                            sigma_s=.1, maxfilt_s=.1, max_duration_s=.5, lowP=.125,
                                                            iou_threshold=.1, confidence_threshold=.5))
            with collect_validation_batches() as batches:
                for length in (2, 3):
                    retain_validation_batch({"probs": torch.full((1, length, 1), .01),
                                             "targets": torch.ones((1, length, 1)), "source_size": 8})
            result = validation_event_metrics(global_validation_events(ThresholdModel(), batches, cfg))
            self.assertEqual((result["event_average_precision"], result["event_fn"]), (0, 2))


if __name__ == "__main__":
    unittest.main()
