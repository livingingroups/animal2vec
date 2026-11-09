"""Tensor/model adapter for confidence-ranked, unpadded temporal event metrics.

Proposal generation is fixed by ``metric_threshold`` and avg/max/canny settings;
``confidence_threshold`` selects an operating point, never AP's proposals.
"""
import torch
from contextlib import contextmanager
from contextvars import ContextVar
from event_metrics import Detection, GroundTruth, evaluate_events


_validation_batches = ContextVar("animal2vec_validation_batches", default=None)


@contextmanager
def collect_validation_batches():
    """Keep local tensors outside Fairseq's size-limited logging transport."""
    batches = []
    token = _validation_batches.set(batches)
    try:
        yield batches
    finally:
        _validation_batches.reset(token)


def retain_validation_batch(batch):
    batches = _validation_batches.get()
    if batches is not None:
        batches.append(batch)


def run_validation_step(trainer, sample):
    """Commit one successful real batch; ignore sync dummies and OOM retries."""
    outer = _validation_batches.get()
    with collect_validation_batches() as attempts:
        result = trainer.valid_step(sample)
    if outer is not None and sample is not None and len(sample) > 0:
        # Fairseq retries a failed forward inside valid_step. Only the final
        # successful model timeline belongs to this dataset batch.
        outer.extend(attempts[-1:])
    return result


def target_intervals(values):
    """Half-open positive runs, including one-frame and final-frame events."""
    selected = (values > 0).tolist()
    start = None
    for index, active in enumerate(selected + [False]):
        if active and start is None:
            start = index
        elif not active and start is not None:
            yield start, index
            start = None


def extract_events(model, batch, method_dict, method="max", recording_prefix=""):
    """Extract real proposals/truths; no fake FN records or background padding.

    The existing fuser returns inclusive index endpoints. Conversion to the
    evaluator's half-open convention happens here exactly once.
    """
    predictions, truths = [], []
    probs, targets = batch["probs"].detach().cpu(), batch["targets"].detach().cpu()
    mask = batch.get("padding_mask")
    if mask is not None:
        mask = mask.detach().cpu()
        if mask.shape != probs.shape[:2]:
            raise ValueError("event padding_mask must have the model output's B x T shape")
    if targets.dim() != probs.dim():
        targets = torch.nn.functional.one_hot(targets.long(), probs.size(-1))
    for index, (prob, target) in enumerate(zip(probs, targets)):
        valid = prob.size(0)
        if mask is not None:
            # Audio batches use right padding; reject holes rather than joining events.
            valid = int((~mask[index]).sum())
            if mask[index, :valid].any() or (~mask[index, valid:]).any():
                raise ValueError("event evaluation requires right-padded audio")
        if not valid:
            continue
        prob, target = prob[:valid], target[:valid]
        recording = "{}:{}".format(recording_prefix, index)
        source_size = float(batch["source_size"]) * valid / probs.size(1)
        _, proposed, _ = model.fuse_predict(source_size, prob.unsqueeze(0), dict(method_dict), method=method)
        for label in range(prob.size(-1)):
            for start, end in target_intervals(target[:, label]):
                truths.append(GroundTruth(recording, label, start, end))
            if not proposed:
                continue
            for start, inclusive_end in proposed[0][label]:
                start, end = max(0, int(start)), min(valid, int(inclusive_end) + 1)
                if end > start:
                    predictions.append(Detection(recording, label, start, end,
                                                 float(prob[start:end, label].mean())))
    return predictions, truths


def evaluate_batches(model, batches, num_classes, method_dict, method="max",
                     iou_threshold=.1, confidence_threshold=.5):
    predictions, truths = [], []
    for index, batch in enumerate(batches):
        pred, truth = extract_events(model, batch, method_dict, method, str(index))
        predictions.extend(pred)
        truths.extend(truth)
    return evaluate_events(predictions, truths, num_classes,
                           iou_threshold=iou_threshold,
                           confidence_threshold=confidence_threshold)


def global_validation_events(model, batches, cfg):
    """Gather ragged events once at the epoch boundary, outside logging output."""
    if not cfg.criterion.segmentation_metrics or not cfg.task.with_labels:
        return None
    params = {key: getattr(cfg.criterion, key) for key in
              ("metric_threshold", "sigma_s", "maxfilt_s", "max_duration_s", "lowP")}
    import ast
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if distributed else 0
    predictions, truths = [], []
    for index, batch in enumerate(batches):
        pred, truth = extract_events(model, batch, params, cfg.criterion.method,
                                    "rank{}:batch{}".format(rank, index))
        predictions.extend(pred)
        truths.extend(truth)
    if distributed:
        gathered = [None] * torch.distributed.get_world_size()
        # all_gather_object sizes its buffers from the actual serialized objects;
        # it does not use Fairseq's fixed common.all_gather_list_size budget.
        torch.distributed.all_gather_object(gathered, (predictions, truths))
        predictions = [event for pred, _ in gathered for event in pred]
        truths = [event for _, truth in gathered for event in truth]
    return evaluate_events(predictions, truths, len(ast.literal_eval(cfg.task.unique_labels)),
                           iou_threshold=cfg.criterion.iou_threshold,
                           confidence_threshold=cfg.criterion.confidence_threshold)


def validation_event_metrics(result):
    """Convert the cached global result into checkpoint/logging scalar names."""
    if result is None:
        return {}
    values = {"event_" + key: result[key] for key in
              ("average_precision", "micro_average_precision", "precision", "recall", "f1", "tp", "fp", "fn")}
    for index, entry in enumerate(result["classwise"]):
        for key in ("average_precision", "precision", "recall", "f1", "tp", "fp", "fn"):
            values["event_class_{}_{}".format(index, key)] = entry[key]
    return values
