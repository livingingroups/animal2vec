"""Prevent best-score comparisons across incompatible metric definitions."""
import ast
from collections.abc import Mapping


IDENTITY_KEY = "animal2vec_metric_identity"
EVENT_DEFINITION_VERSION = "confidence-ranked-one-to-one-iou-v1"


def _get(config, section, key, default=None):
    """Read current OmegaConf/dicts and historical flat argparse configs."""
    nested = config.get(section) if isinstance(config, Mapping) else getattr(config, section, None)
    if nested is not None and (isinstance(nested, Mapping) or hasattr(nested, key)):
        return nested.get(key, default) if isinstance(nested, Mapping) else getattr(nested, key, default)
    return config.get(key, default) if isinstance(config, Mapping) else getattr(config, key, default)


def metric_identity(cfg):
    selector = _get(cfg, "checkpoint", "best_checkpoint_metric", "loss")
    labels = _get(cfg, "task", "unique_labels")
    if isinstance(labels, str):
        labels = ast.literal_eval(labels)
    definition = {"labels": list(labels) if labels is not None else None}
    if selector.startswith("event_"):
        definition.update({"version": EVENT_DEFINITION_VERSION,
                           **{key: _get(cfg, "criterion", key, default) for key, default in
                              (("iou_threshold", .1), ("metric_threshold", .15), ("method", "max"),
                               ("sigma_s", .005), ("maxfilt_s", .1), ("max_duration_s", .5), ("lowP", .125))},
                           "sample_rate": _get(cfg, "task", "sample_rate"),
                           "conv_feature_layers": _get(cfg, "task", "conv_feature_layers")})
        if "average_precision" not in selector:
            definition["confidence_threshold"] = _get(cfg, "criterion", "confidence_threshold", .5)
    else:
        definition.update({"version": "frame-objective-v1",
                           "metric_threshold": _get(cfg, "criterion", "metric_threshold", .15),
                           "use_focal_loss": _get(cfg, "criterion", "use_focal_loss", True)})
    return {"selector": selector,
            "maximize": bool(_get(cfg, "checkpoint", "maximize_best_checkpoint_metric", False)),
            "definition": definition}


def _compatible_checkpoint(state, identity):
    extra = state.get("extra_state") or {}
    if extra.get("best") is None:
        return True
    saved = extra.get(IDENTITY_KEY)
    if saved is not None:
        return saved == identity
    # Historical frame objectives retain their unchanged semantics. An old
    # event-looking name alone cannot certify corrected AP/matching semantics.
    if identity["selector"].startswith("event_"):
        return False
    historical_cfg = state.get("cfg") or state.get("args")
    return historical_cfg is not None and metric_identity(historical_cfg) == identity


def install_checkpoint_metric_guard(trainer, cfg, checkpoint_utils, exists, early_stopping=None):
    """Guard the exact path Fairseq resolves; inject identity in every save.

    Fairseq calls trainer.load_checkpoint before it restores extra_state.best.
    Wrapping that boundary avoids guessing restore-file/suffix/finetune paths.
    Explicit optimizer or meter resets suppress historical best restoration in
    Fairseq and allow a deliberate metric migration.
    """
    identity = metric_identity(cfg)
    original_load, original_save = trainer.load_checkpoint, trainer.save_checkpoint

    def clear_history():
        if hasattr(checkpoint_utils.save_checkpoint, "best"):
            del checkpoint_utils.save_checkpoint.best
        if early_stopping is not None:
            for key in ("best", "num_runs"):
                if hasattr(early_stopping, key):
                    delattr(early_stopping, key)

    # A second Hydra invocation must not reuse another invocation's globals.
    clear_history()

    def guarded_load(filename, reset_optimizer=False, reset_lr_scheduler=False,
                     optimizer_overrides=None, reset_meters=False, **kwargs):
        if reset_optimizer or reset_meters:
            clear_history()
        elif exists(filename):
            state = checkpoint_utils.load_checkpoint_to_cpu(filename, load_on_all_ranks=True)
            if not _compatible_checkpoint(state, identity):
                raise ValueError(
                    "Incompatible checkpoint metric identity/definition. Historical best scores cannot compete "
                    "with the current objective. Resume the same definition, or explicitly set "
                    "checkpoint.reset_meters=true (and reset_optimizer/reset_dataloader as needed), "
                    "or use checkpoint.finetune_from_model for a model-only restart."
                )
        return original_load(filename, reset_optimizer, reset_lr_scheduler,
                             optimizer_overrides, reset_meters=reset_meters, **kwargs)

    def guarded_save(filename, extra_state, **kwargs):
        return original_save(filename, {**extra_state, IDENTITY_KEY: identity}, **kwargs)

    trainer.load_checkpoint = guarded_load
    trainer.save_checkpoint = guarded_save
