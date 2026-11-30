"""Reproduce legacy segmented-event metric defects in official animal2vec.

Run from the official livingingroups/animal2vec checkout, in its Python env:
    PYTHONPATH=. python /path/to/animal2vec_legacy_segmented_metric_repro.py

Uses the repository's actual legacy and corrected scorers, without a model
checkpoint, audio files or GPU. Tested API: main at d90f15e4b579207ff1ebc03e3dbe898347058351.
"""
from types import SimpleNamespace

import torch
from sklearn.metrics import average_precision_score
from nn.utils import FusedSegmentationMixin, get_intervalls


class Evaluator(FusedSegmentationMixin):
    """Supply the two model attributes needed by the official mixin."""
    cfg = SimpleNamespace(sample_rate=8000)

    @staticmethod
    def prepare_shapes(out, transpose=True):
        if transpose:
            out = out.transpose(0, 2)
        return out.reshape(-1, out.size(-1))


def check(name, background, high_regions, truth_regions, iou,
          old_expected, new_expected, old_ap_expected=None, new_ap_expected=None):
    p = torch.full((1, 24, 1), background, dtype=torch.float32)
    y = torch.zeros_like(p, dtype=torch.long)
    for start, end, value in high_regions:
        p[0, start:end, 0] = value
    for start, end in truth_regions:
        y[0, start:end, 0] = 1

    model = Evaluator()
    # 50 output frames/s, 160 input samples per frame, one-frame pooling.
    sample = {"target": y, "source_size": p.size(1) * 160,
              "seg_target_idx": [[get_intervalls(y[0, :, 0])]]}
    params = {"metric_threshold": 0.5, "confidence_threshold": 0.5,
              "iou_threshold": iou, "sigma_s": 0.02}

    # The actual historical method retained in official animal2vec/main.
    scores, targets, *_ = model.get_legacy_segmented_probs_and_targets(
        sample, p, dict(params), method="avg")
    pred, target = scores >= 0.5, targets.bool()
    old_counts = (int((pred & target).sum()),
                  int((pred & ~target).sum()),
                  int((~pred & target).sum()))
    # Same binary AP as the archived sklearn logger; avoid its no-positive warning.
    old_ap = (average_precision_score(targets.flatten().numpy(),
                                      scores.flatten().numpy())
              if target.any() else 0.0)

    # The corrected official evaluator uses the same fuser and full truth support.
    result = model.get_segmented_probs_and_targets(
        sample, p, dict(params), method="avg")["metrics"]
    new_counts = tuple(result[k] for k in ("tp", "fp", "fn"))
    new_ap = result["average_precision"]

    print(f"{name:<29} legacy={old_counts} AP={old_ap:.3f}  "
          f"correct={new_counts} AP={new_ap:.3f}", flush=True)
    assert old_counts == old_expected, (name, old_counts, old_expected)
    assert new_counts == new_expected, (name, new_counts, new_expected)
    if old_ap_expected is not None:
        assert abs(old_ap - old_ap_expected) < 1e-6, (name, old_ap)
    if new_ap_expected is not None:
        assert abs(new_ap - new_ap_expected) < 1e-6, (name, new_ap)


if __name__ == "__main__":
    if not hasattr(Evaluator, "get_legacy_segmented_probs_and_targets"):
        raise SystemExit("This script requires official animal2vec/main with both "
                         "legacy and corrected event evaluators; update your checkout.")
    torch.set_num_threads(1)
    # Frame intervals in the fixtures are half-open; counts are (TP, FP, FN).
    check("No detections", .01, [], [(3, 7), (14, 18)], .5,
          (0, 0, 2), (0, 0, 2), 1., 0.)
    check("Bad IoU, low GT mean", .10, [(4, 6, .90)], [(2, 9)], .5,
          (0, 0, 0), (0, 1, 1), 0., 0.)
    check("Bad IoU, high GT mean", .49, [(4, 6, .99)], [(2, 9)], .5,
          (0, 1, 0), (0, 1, 1), 0., 0.)
    check("One long false detection", .90, [], [(3, 7), (14, 18)], .5,
          (0, 2, 0), (0, 1, 2), 0., 0.)
    check("Two predictions, one call", .10, [(4, 9, .90), (12, 17, .90)],
          [(2, 19)], .2, (2, 0, 0), (1, 1, 0), 1., .5)
    check("One prediction, two calls", .10, [(4, 18, .90)],
          [(2, 10), (13, 21)], .2, (2, 0, 0), (1, 0, 1), 1., .5)
    check("Perfect detection (control)", .01, [(3, 7, .90)], [(3, 7)], .5,
          (1, 0, 0), (1, 0, 0), 1., 1.)
    print("All seven fixtures passed.")