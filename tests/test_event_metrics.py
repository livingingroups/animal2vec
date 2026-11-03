"""Detection AP regression fixtures and a deliberately slow independent oracle."""

import importlib
import itertools
import math
import random

import pytest


@pytest.fixture
def api():
    return importlib.import_module("event_metrics")


def _check(result, *, ap, tp, fp, fn, micro=None):
    assert result["average_precision"] == pytest.approx(ap)
    assert result["micro_average_precision"] == pytest.approx(ap if micro is None else micro)
    assert (result["tp"], result["fp"], result["fn"]) == (tp, fp, fn)
    assert result["precision"] == pytest.approx(tp / (tp + fp) if tp + fp else 0)
    assert result["recall"] == pytest.approx(tp / (tp + fn) if tp + fn else 0)
    assert result["f1"] == pytest.approx(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)


def test_no_proposals_cannot_rank_missed_ground_truth_as_true_positives(api):
    truths = [api.GroundTruth("r", 0, 0, 1), api.GroundTruth("r", 0, 2, 3)]
    _check(api.evaluate_events([], truths, 1), ap=0, tp=0, fp=0, fn=2)


def test_low_confidence_mislocalized_proposals_have_zero_ap(api):
    predictions = [api.Detection("r", 0, 5, 6, 0.01)]
    truths = [api.GroundTruth("r", 0, 0, 1)]
    _check(api.evaluate_events(predictions, truths, 1), ap=0, tp=0, fp=0, fn=1)


def test_perfect_localization_has_unit_ap_even_below_operating_threshold(api):
    predictions = [api.Detection("r", 0, 0, 1, 0.01)]
    truths = [api.GroundTruth("r", 0, 0, 1)]
    _check(api.evaluate_events(predictions, truths, 1), ap=1, tp=0, fp=0, fn=1)
    _check(api.evaluate_events(predictions, truths, 1, confidence_threshold=0.01), ap=1, tp=1, fp=0, fn=0)


def test_operating_threshold_changes_counts_but_not_ap(api):
    predictions = [api.Detection("r", 0, 4, 5, 0.9),
                   api.Detection("r", 0, 0, 1, 0.7),
                   api.Detection("r", 0, 2, 3, 0.2)]
    truths = [api.GroundTruth("r", 0, 0, 1), api.GroundTruth("r", 0, 2, 3)]
    for threshold, counts in [(0, (2, 1, 0)), (0.2, (2, 1, 0)),
                              (0.5, (1, 1, 1)), (0.9, (0, 1, 2)), (1, (0, 0, 2))]:
        result = api.evaluate_events(predictions, truths, 1, confidence_threshold=threshold)
        _check(result, ap=2 / 3, tp=counts[0], fp=counts[1], fn=counts[2])


def test_default_iou_threshold_is_point_one(api):
    predictions = [api.Detection("r", 0, 0, 1, 0.9)]
    truths = [api.GroundTruth("r", 0, 0, 10)]
    _check(api.evaluate_events(predictions, truths, 1), ap=1, tp=1, fp=0, fn=0)
    _check(api.evaluate_events(predictions, truths, 1, iou_threshold=0.5), ap=0, tp=0, fp=1, fn=1)


def test_unmatched_truth_stays_in_ap_recall_denominator(api):
    truths = [api.GroundTruth("r", 0, 0, 1), api.GroundTruth("r", 0, 2, 3)]
    predictions = [api.Detection("r", 0, 0, 1, 0.9)]
    _check(api.evaluate_events(predictions, truths, 1), ap=0.5, tp=1, fp=0, fn=1)


def test_higher_scoring_false_positive_reduces_ap(api):
    predictions = [api.Detection("r", 0, 5, 6, 0.9), api.Detection("r", 0, 0, 1, 0.8)]
    _check(api.evaluate_events(predictions, [api.GroundTruth("r", 0, 0, 1)], 1), ap=0.5, tp=1, fp=1, fn=0)


def test_ap_uses_all_points_interpolated_precision_envelope(api):
    # Ranked outcomes FP, TP, FP, TP: envelope precision is 1/2 throughout.
    predictions = [api.Detection("r", 0, start, start + 1, score)
                   for start, score in [(8, 0.9), (0, 0.8), (10, 0.7), (2, 0.6)]]
    truths = [api.GroundTruth("r", 0, 0, 1), api.GroundTruth("r", 0, 2, 3)]
    _check(api.evaluate_events(predictions, truths, 1), ap=0.5, tp=2, fp=2, fn=0)


@pytest.mark.parametrize("predicted,truths,threshold,expected", [
    ([(0, 1, 0.9), (1, 2, 0.8)], [(0, 2)], 0.5, (1, 1, 0, 1.0)),
    ([(0, 3, 0.9)], [(0, 1), (2, 3)], 0.3, (1, 0, 1, 0.5)),
    ([(0, 1, 0.9), (0, 1, 0.8)], [(0, 1)], 0.5, (1, 1, 0, 1.0)),
])
def test_splits_mergers_and_duplicates_match_each_truth_at_most_once(api, predicted, truths, threshold, expected):
    predictions = [api.Detection("r", 0, start, end, score) for start, end, score in predicted]
    ground_truth = [api.GroundTruth("r", 0, start, end) for start, end in truths]
    tp, fp, fn, ap = expected
    _check(api.evaluate_events(predictions, ground_truth, 1, iou_threshold=threshold), ap=ap, tp=tp, fp=fp, fn=fn)


def test_match_chooses_highest_iou_not_first_overlapping_truth(api):
    truths = [api.GroundTruth("r", 0, 0, 2), api.GroundTruth("r", 0, 1, 3)]
    predictions = [api.Detection("r", 0, 1, 3, 0.9), api.Detection("r", 0, 0, 2, 0.8)]
    _check(api.evaluate_events(predictions, truths, 1, iou_threshold=0.3), ap=1, tp=2, fp=0, fn=0)


def test_match_can_use_next_best_unclaimed_truth(api):
    truths = [api.GroundTruth("r", 0, 0, 2), api.GroundTruth("r", 0, 1, 3)]
    predictions = [api.Detection("r", 0, 0, 2, 0.9), api.Detection("r", 0, 0, 2, 0.8)]
    _check(api.evaluate_events(predictions, truths, 1, iou_threshold=0.3), ap=1, tp=2, fp=0, fn=0)


@pytest.mark.parametrize("start,end,threshold,tp", [
    (0, 1, 1, 1), (0, 0.5, 0.5, 1), (0, 0.499, 0.5, 0),
    (1, 2, 0, 0), (2, 3, 0, 0), (0.999, 2, 0, 1),
])
def test_iou_threshold_is_inclusive_but_zero_requires_positive_overlap(api, start, end, threshold, tp):
    result = api.evaluate_events([api.Detection("r", 0, start, end, 0.9)],
                                 [api.GroundTruth("r", 0, 0, 1)], 1, iou_threshold=threshold)
    _check(result, ap=float(tp), tp=tp, fp=1 - tp, fn=1 - tp)


def test_class_and_recording_identity_prevent_cross_matching(api):
    predictions = [api.Detection("wrong", 0, 0, 1, 0.9), api.Detection("r", 1, 0, 1, 0.8)]
    result = api.evaluate_events(predictions, [api.GroundTruth("r", 0, 0, 1)], 2)
    _check(result, ap=0, tp=0, fp=2, fn=1)


def test_recording_keys_can_be_different_hashable_types(api):
    predictions = [api.Detection(1, 0, 0, 1, 0.9), api.Detection("1", 0, 0, 1, 0.9),
                   api.Detection(("recording", 2), 0, 0, 1, 0.9)]
    truths = [api.GroundTruth(1, 0, 0, 1), api.GroundTruth(("recording", 2), 0, 0, 1)]
    _check(api.evaluate_events(predictions, truths, 1), ap=2 / 3, tp=2, fp=1, fn=0)


def test_macro_excludes_unsupported_class_but_micro_keeps_its_false_positives(api):
    predictions = [api.Detection("r", 1, 0, 1, 0.9), api.Detection("r", 0, 0, 1, 0.8)]
    result = api.evaluate_events(predictions, [api.GroundTruth("r", 0, 0, 1)], 3)
    _check(result, ap=1, micro=0.5, tp=1, fp=1, fn=0)
    assert [row["average_precision"] for row in result["classwise"]] == [1, 0, 0]


@pytest.mark.parametrize("with_prediction", [False, True])
def test_empty_ground_truth_is_finite_zero_even_with_false_positives(api, with_prediction):
    predictions = [api.Detection("r", 0, 0, 1, 0.9)] if with_prediction else []
    _check(api.evaluate_events(predictions, [], 2), ap=0, tp=0, fp=int(with_prediction), fn=0)


def test_tied_scores_are_integrated_as_a_group_and_input_order_independent(api):
    predictions = [api.Detection("r", 0, 0, 1, 0.8), api.Detection("r", 0, 4, 5, 0.8)]
    truths = [api.GroundTruth("r", 0, 0, 1)]
    for order in itertools.permutations(predictions):
        _check(api.evaluate_events(order, truths, 1), ap=0.5, tp=1, fp=1, fn=0)


def test_tied_detection_matching_has_deterministic_interval_order(api):
    truths = [api.GroundTruth("r", 0, 0, 2), api.GroundTruth("r", 0, 1, 3)]
    # Canonical start order matches [0,2] first, leaving [1,3] for [0,3].
    predictions = [api.Detection("r", 0, 0, 3, 0.8), api.Detection("r", 0, 0, 2, 0.8)]
    for order in itertools.permutations(predictions):
        for truth_order in itertools.permutations(truths):
            _check(api.evaluate_events(order, truth_order, 1, iou_threshold=0.5), ap=1, tp=2, fp=0, fn=0)


def _reference(predictions, truths, threshold, operating_threshold):
    """Scan every unmatched truth, then integrate upper-envelope rectangles.

    Unlike a production implementation this intentionally performs a quadratic
    scan and constructs the precision envelope separately at each recall jump.
    """
    remaining = sorted(truths, key=lambda t: (t.recording, t.start, t.end, t.label))
    outcomes = []
    for prediction in sorted(predictions, key=lambda p: (-p.score, p.recording, p.start, p.end, p.label)):
        candidates = []
        for index, truth in enumerate(remaining):
            if (prediction.recording, prediction.label) != (truth.recording, truth.label):
                continue
            overlap = min(prediction.end, truth.end) - max(prediction.start, truth.start)
            union = (prediction.end - prediction.start) + (truth.end - truth.start) - max(0, overlap)
            iou = max(0, overlap) / union
            if overlap > 0 and iou >= threshold:
                candidates.append((iou, -index))
        positive = bool(candidates)
        if positive:
            remaining.pop(-max(candidates)[1])
        outcomes.append((prediction.score, positive))
    points = []
    cumulative_tp = cumulative_count = 0
    for _, group in itertools.groupby(outcomes, key=lambda pair: pair[0]):
        group = list(group)
        cumulative_tp += sum(positive for _, positive in group)
        cumulative_count += len(group)
        points.append((cumulative_tp, cumulative_tp / cumulative_count))
    ap = 0.0
    previous_tp = 0
    for index, (tp, _) in enumerate(points):
        if truths:
            ap += (tp - previous_tp) / len(truths) * max(precision for _, precision in points[index:])
        previous_tp = tp
    selected = [positive for score, positive in outcomes if score >= operating_threshold]
    tp = sum(selected)
    fp = len(selected) - tp
    fn = len(truths) - tp
    return {"average_precision": ap, "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / len(selected) if selected else 0,
            "recall": tp / len(truths) if truths else 0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0}


def test_randomized_results_match_independent_slow_reference(api):
    generator = random.Random(51291)
    for _ in range(100):
        truths = []
        predictions = []
        for _ in range(generator.randrange(10)):
            start = generator.randrange(8)
            truths.append(api.GroundTruth(generator.choice(["a", "b"]), generator.randrange(3), start,
                                         start + generator.choice([1, 2, 3])))
        for _ in range(generator.randrange(16)):
            start = generator.randrange(8)
            predictions.append(api.Detection(generator.choice(["a", "b"]), generator.randrange(3), start,
                                              start + generator.choice([1, 2, 3]), generator.choice([0.2, 0.5, 0.9])))
        iou_threshold = generator.choice([0, 0.3, 0.5, 1])
        confidence_threshold = generator.choice([0, 0.5, 1])
        result = api.evaluate_events(predictions, truths, 3, iou_threshold=iou_threshold,
                                     confidence_threshold=confidence_threshold)
        expected = _reference(predictions, truths, iou_threshold, confidence_threshold)
        _check(result, ap=sum(_reference([p for p in predictions if p.label == label],
                                       [t for t in truths if t.label == label], iou_threshold,
                                       confidence_threshold)["average_precision"]
                             for label in range(3) if any(t.label == label for t in truths))
               / max(1, len({t.label for t in truths})),
               micro=expected["average_precision"], tp=expected["tp"], fp=expected["fp"], fn=expected["fn"])
        for label, row in enumerate(result["classwise"]):
            class_expected = _reference([p for p in predictions if p.label == label],
                                        [t for t in truths if t.label == label], iou_threshold,
                                        confidence_threshold)
            for key, value in class_expected.items():
                assert row[key] == pytest.approx(value), (key, predictions, truths)


@pytest.mark.parametrize("kind,changes", [
    ("prediction", {"start": 1, "end": 1}), ("truth", {"start": 2, "end": 1}),
    ("prediction", {"start": math.nan}), ("truth", {"end": math.inf}),
    ("prediction", {"score": math.nan}), ("prediction", {"score": math.inf}),
    ("prediction", {"label": -1}), ("truth", {"label": 1}),
    ("prediction", {"label": 0.5}),
])
def test_invalid_event_inputs_are_rejected(api, kind, changes):
    with pytest.raises((ValueError, TypeError)):
        values = {"recording": "r", "label": 0, "start": 0, "end": 1}
        if kind == "prediction":
            values["score"] = 0.9
        values.update(changes)
        event = api.Detection(**values) if kind == "prediction" else api.GroundTruth(**values)
        api.evaluate_events([event] if kind == "prediction" else [], [event] if kind == "truth" else [], 1)


@pytest.mark.parametrize("options", [
    {"num_classes": 0}, {"num_classes": -1}, {"num_classes": 1.5},
    {"iou_threshold": -0.01}, {"iou_threshold": 1.01}, {"iou_threshold": math.nan},
    {"confidence_threshold": -0.01}, {"confidence_threshold": 1.01},
    {"confidence_threshold": math.nan},
])
def test_invalid_evaluation_options_are_rejected(api, options):
    kwargs = {"num_classes": 1, **options}
    with pytest.raises((ValueError, TypeError)):
        api.evaluate_events([], [], **kwargs)
