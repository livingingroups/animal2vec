"""Confidence-ranked temporal detection metrics, without synthetic samples.

Intervals are half-open and recording/class-local. AP integrates the all-points
precision envelope using the total truth count, not the number of detections.
Proposal generation is deliberately outside this dependency-free module.
"""

import math
from dataclasses import dataclass
from itertools import groupby
from numbers import Integral


@dataclass(frozen=True)
class GroundTruth:
    """One annotated event on a recording timeline."""

    recording: object
    label: int
    start: float
    end: float


@dataclass(frozen=True)
class Detection:
    """One predicted event and its confidence, before operating-point filtering."""

    recording: object
    label: int
    start: float
    end: float
    score: float


def _identity(value):
    """Order mixed hashable identifiers without comparing incompatible types."""
    return (type(value).__module__, type(value).__qualname__, repr(value))


def _validate_event(event, num_classes):
    """Reject invalid geometry, class identities and non-finite confidences."""
    hash(event.recording)
    if isinstance(event.label, bool) or not isinstance(event.label, Integral) or not 0 <= event.label < num_classes:
        raise ValueError("event label must identify a configured class")
    if not math.isfinite(event.start) or not math.isfinite(event.end) or event.start < 0 or event.end <= event.start:
        raise ValueError("event intervals must be finite, nonnegative and nonempty")
    if isinstance(event, Detection) and (not math.isfinite(event.score) or not 0 <= event.score <= 1):
        raise ValueError("event confidence must be finite and in [0,1]")


def _counts(tp, predicted, total):
    """Compute event counts and operating metrics; events have no true negatives."""
    fp, fn = predicted - tp, total - tp
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / total if total else 0.0,
            "f1": 2 * tp / (predicted + total) if predicted + total else 0.0}


def _summarize(outcomes, total, confidence_threshold):
    """Integrate tied-confidence PR points against the complete truth support."""
    outcomes = sorted(outcomes, key=lambda pair: -pair[0])
    curve = []
    tp = predicted = 0
    operating = _counts(0, 0, total)
    for score, group in groupby(outcomes, key=lambda pair: pair[0]):
        rows = list(group)
        predicted += len(rows)
        tp += sum(positive for _, positive in rows)
        counts = _counts(tp, predicted, total)
        curve.append({"threshold": score, **counts})
        if score >= confidence_threshold:
            operating = counts
    envelope = 0.0
    ap = 0.0
    for index in range(len(curve) - 1, -1, -1):
        envelope = max(envelope, curve[index]["precision"])
        previous_recall = curve[index - 1]["recall"] if index else 0.0
        ap += (curve[index]["recall"] - previous_recall) * envelope
    return {"average_precision": ap, **operating, "support": total, "curve": curve}


def evaluate_events(predictions, truths, num_classes, *, iou_threshold=0.1, confidence_threshold=0.5):
    """Match detections once, then report AP and confidence-cutoff metrics.

    Match highest-confidence detections first to the greatest eligible IoU
    among unclaimed truths in the same recording/class. IoU is inclusive at
    the configured threshold and always requires positive intersection.
    Equal scores use deterministic interval ordering and enter PR together.
    Macro AP averages classes with GT support; micro AP retains predictions
    from unsupported classes as false positives. Empty-support AP is zero.
    AP does not depend on confidence_threshold for a fixed proposal set.
    """
    if isinstance(num_classes, bool) or not isinstance(num_classes, Integral) or num_classes <= 0:
        raise ValueError("num_classes must be a positive integer")
    for value in (iou_threshold, confidence_threshold):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("thresholds must be finite and in [0,1]")
    predictions, truths = list(predictions), list(truths)
    for event in predictions + truths:
        _validate_event(event, num_classes)
    grouped_truths = {}
    support = [0] * num_classes
    for truth in sorted(truths, key=lambda t: (_identity(t.recording), t.label, t.start, t.end)):
        grouped_truths.setdefault((truth.recording, truth.label), []).append(truth)
        support[truth.label] += 1
    claimed = set()
    outcomes = [[] for _ in range(num_classes)]
    ordered = sorted(predictions, key=lambda p: (-p.score, _identity(p.recording), p.start, p.end, p.label))
    for prediction in ordered:
        key = (prediction.recording, prediction.label)
        best_iou, best_index = -1.0, None
        for index, truth in enumerate(grouped_truths.get(key, ())):
            if (key, index) in claimed:
                continue
            intersection = max(0.0, min(prediction.end, truth.end) - max(prediction.start, truth.start))
            union = prediction.end - prediction.start + truth.end - truth.start - intersection
            iou = intersection / union
            if intersection > 0 and iou >= iou_threshold and iou > best_iou:
                best_iou, best_index = iou, index
        matched = best_index is not None
        if matched:
            claimed.add((key, best_index))
        outcomes[prediction.label].append((prediction.score, matched))
    classwise = [_summarize(rows, count, confidence_threshold) for rows, count in zip(outcomes, support)]
    micro = _summarize([row for rows in outcomes for row in rows], sum(support), confidence_threshold)
    supported = [row["average_precision"] for row in classwise if row["support"]]
    return {**micro, "micro_average_precision": micro["average_precision"],
            "average_precision": sum(supported) / len(supported) if supported else 0.0,
            "classwise": classwise}
