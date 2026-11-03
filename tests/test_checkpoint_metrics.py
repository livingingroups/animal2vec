"""Persist real checkpoint states and exercise the installed resume/save guard."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from checkpoint_metrics import install_checkpoint_metric_guard, metric_identity


def configuration(selector="event_average_precision", **overrides):
    criterion = dict(metric_threshold=.25, iou_threshold=.1, confidence_threshold=.5,
                     sigma_s=.1, maxfilt_s=.1, max_duration_s=.5, lowP=.125,
                     method="avg", use_focal_loss=True)
    criterion.update(overrides)
    return SimpleNamespace(checkpoint=SimpleNamespace(best_checkpoint_metric=selector, maximize_best_checkpoint_metric=True),
                           criterion=SimpleNamespace(**criterion), task=SimpleNamespace(unique_labels="['call']"))


class Trainer:
    def __init__(self):
        self.loads = []

    def load_checkpoint(self, filename, reset_optimizer=False, reset_lr_scheduler=False,
                        optimizer_overrides=None, reset_meters=False):
        self.loads.append(filename)
        return torch.load(filename, weights_only=False)["extra_state"]

    def save_checkpoint(self, filename, extra_state):
        torch.save({"extra_state": extra_state}, filename)


def utilities():
    def save_checkpoint():
        pass
    return SimpleNamespace(load_checkpoint_to_cpu=lambda path, **kwargs: torch.load(path, weights_only=False),
                           save_checkpoint=save_checkpoint)


def test_historical_frame_best_is_rejected_before_restore(tmp_path):
    path = tmp_path / "historical.pt"
    torch.save({"cfg": configuration("metrics/finetune/f1"), "extra_state": {"best": .98}}, path)
    trainer = Trainer()
    install_checkpoint_metric_guard(trainer, configuration(), utilities(), Path.exists)
    with pytest.raises(ValueError, match="checkpoint metric"):
        trainer.load_checkpoint(path)
    assert trainer.loads == []


def test_new_checkpoint_records_definition_and_matching_resume_succeeds(tmp_path):
    path = tmp_path / "corrected.pt"
    cfg = configuration()
    trainer = Trainer()
    install_checkpoint_metric_guard(trainer, cfg, utilities(), Path.exists)
    trainer.save_checkpoint(path, {"best": .4})
    saved = torch.load(path, weights_only=False)
    assert saved["extra_state"]["animal2vec_metric_identity"] == metric_identity(cfg)
    assert trainer.load_checkpoint(path)["best"] == .4


@pytest.mark.parametrize("change", [{"iou_threshold": .5}, {"metric_threshold": .1}, {"method": "max"}])
def test_changed_event_definition_rejects_historical_best(tmp_path, change):
    path = tmp_path / "incompatible.pt"
    torch.save({"extra_state": {"best": .9, "animal2vec_metric_identity": metric_identity(configuration())}}, path)
    trainer = Trainer()
    install_checkpoint_metric_guard(trainer, configuration(**change), utilities(), Path.exists)
    with pytest.raises(ValueError, match="checkpoint metric"):
        trainer.load_checkpoint(path)
    assert trainer.loads == []


@pytest.mark.parametrize("flag", ["reset_optimizer", "reset_meters"])
def test_explicit_reset_allows_model_only_migration_and_clears_process_best(tmp_path, flag):
    path = tmp_path / "historical.pt"
    torch.save({"cfg": configuration("metrics/finetune/f1"), "extra_state": {"best": .98}}, path)
    trainer, checkpoint_utils = Trainer(), utilities()
    checkpoint_utils.save_checkpoint.best = .98
    install_checkpoint_metric_guard(trainer, configuration(), checkpoint_utils, Path.exists)
    trainer.load_checkpoint(path, **{flag: True})
    assert trainer.loads == [path]
    assert not hasattr(checkpoint_utils.save_checkpoint, "best")


def test_legacy_unchanged_frame_objective_can_resume(tmp_path):
    path = tmp_path / "frame.pt"
    cfg = configuration("metrics/finetune/f1")
    torch.save({"cfg": cfg, "extra_state": {"best": .7}}, path)
    trainer = Trainer()
    install_checkpoint_metric_guard(trainer, cfg, utilities(), Path.exists)
    assert trainer.load_checkpoint(path)["best"] == .7


def test_legacy_event_name_without_version_is_not_trusted(tmp_path):
    path = tmp_path / "unversioned_event.pt"
    torch.save({"cfg": configuration(), "extra_state": {"best": .99}}, path)
    trainer = Trainer()
    install_checkpoint_metric_guard(trainer, configuration(), utilities(), Path.exists)
    with pytest.raises(ValueError, match="checkpoint metric"):
        trainer.load_checkpoint(path)


def test_legacy_flat_argparse_frame_objective_can_resume(tmp_path):
    path = tmp_path / "args_frame.pt"
    args = SimpleNamespace(task="audio_ccas", criterion="finetunecriterion",
                           best_checkpoint_metric="metrics/finetune/f1", maximize_best_checkpoint_metric=True,
                           unique_labels="['call']", metric_threshold=.25, use_focal_loss=True)
    torch.save({"args": args, "extra_state": {"best": .7}}, path)
    trainer = Trainer()
    install_checkpoint_metric_guard(trainer, configuration("metrics/finetune/f1"), utilities(), Path.exists)
    assert trainer.load_checkpoint(path)["best"] == .7
