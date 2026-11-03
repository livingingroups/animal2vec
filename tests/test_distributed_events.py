"""Real Gloo coverage for event payloads exceeding Fairseq's 16 KiB budget."""
import os
import pickle
import tempfile
from types import SimpleNamespace

import torch
import torch.multiprocessing as mp

from event_evaluation import collect_validation_batches, retain_validation_batch, global_validation_events
from test_event_evaluation import ThresholdModel
from test_validation_integration import load_method


def _distributed_worker(rank, rendezvous, queue):
    torch.distributed.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        length = 2000 + 2 * rank
        prob = torch.full((1, length, 11), .01)
        target = torch.zeros((1, length, 11), dtype=torch.long)
        if rank == 0:
            target[:, ::2, 0] = 1
        else:
            prob[:, ::2, 0] = .9
        class Model:
            training = False
            def __call__(self, **kwargs):
                return {"padding_mask": None}
            def get_logits(self, output, reshape=True):
                return torch.logit(prob)
            def get_targets(self, sample, output, reshape=True):
                return target
        criterion = SimpleNamespace(use_focal_loss=False, sentence_avg=False, report_accuracy=False,
                                    segmentation_metrics=True, verbose_tensorboard_logging=False,
                                    compute_loss=lambda *args, **kwargs: (torch.tensor(4.), torch.tensor(0.)))
        forward = load_method("FinetuneCrossEntropyCriterion", "forward",
                              {"torch": torch, "retain_validation_batch": retain_validation_batch})
        with collect_validation_batches() as batches:
            _, _, logging_output = forward(criterion, Model(), {
                "net_input": {"source": torch.zeros(1, 80000)}, "target": target, "ntokens": length})
        assert len(pickle.dumps(batches)) > 16384
        assert len(pickle.dumps(logging_output)) < 16384
        assert "_event_batch" not in logging_output
        cfg = SimpleNamespace(task=SimpleNamespace(with_labels=True, unique_labels=repr([str(i) for i in range(11)])),
                              criterion=SimpleNamespace(segmentation_metrics=True, method="avg", metric_threshold=.25,
                                                        sigma_s=.1, maxfilt_s=.1, max_duration_s=.5, lowP=.125,
                                                        iou_threshold=.1, confidence_threshold=.5))
        # Count actual collective invocations. The master-only logger must reuse
        # this result, rather than enter a second collective and deadlock.
        original = torch.distributed.all_gather_object
        calls = []
        def gather(output, value):
            calls.append(len(pickle.dumps(value)))
            return original(output, value)
        torch.distributed.all_gather_object = gather
        result = global_validation_events(ThresholdModel(), batches, cfg)
        queue.put((rank, result["average_precision"], result["tp"], result["fp"], result["fn"], calls))
    finally:
        torch.distributed.destroy_process_group()


def test_two_rank_ragged_events_bypass_fixed_size_transport_and_never_cross_match():
    context = mp.get_context("spawn")
    queue = context.SimpleQueue()
    with tempfile.TemporaryDirectory() as directory:
        rendezvous = "file://" + os.path.join(directory, "gloo")
        mp.spawn(_distributed_worker, args=(rendezvous, queue), nprocs=2, join=True)
        results = sorted([queue.get(), queue.get()])
    for _, ap, tp, fp, fn, calls in results:
        assert (ap, tp, fp, fn) == (0, 0, 1001, 1000)
        assert len(calls) == 1
        assert calls[0] > 16384
