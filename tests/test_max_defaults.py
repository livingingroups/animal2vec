"""Exercise legacy criterion and adapter defaults without importing Fairseq."""
import ast
import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import torch
import yaml

from event_evaluation import extract_events

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize('name', ['LabelSmoothedCrossEntropyCriterionConfigModifiedLogs', 'ExpandedModelCriterionConfig'])
def test_criterion_config_defaults_select_tuned_max(name):
    """Fresh Fairseq configs must select MAX, 5 ms, and proposal cutoff .15."""
    tree = ast.parse((ROOT / 'nn/criterions.py').read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    namespace = dict(dataclass=dataclass, field=field, II=lambda x: x,
                     LabelSmoothedCrossEntropyCriterionConfig=object, ModelCriterionConfig=object)
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'criterions.py', 'exec'), namespace)
    cfg = namespace[name]()
    assert (cfg.method, cfg.sigma_s, cfg.metric_threshold) == ('max', .005, .15)
    if name == 'ExpandedModelCriterionConfig':
        for path in (ROOT / 'configs').rglob('finetune*.yaml'):
            recipe = yaml.safe_load(path.read_text())['criterion']
            selected = {key: recipe.get(key, getattr(cfg, key)) for key in ('method', 'sigma_s', 'metric_threshold')}
            assert tuple(selected.values()) == ('max', .005, .15), path


def test_event_adapter_defaults_to_max():
    """An omitted method must actually dispatch MAX to the model fuser."""
    seen = []
    class Model:
        def fuse_predict(self, sample_size, probs, method_dict, method):
            seen.append(method)
            return None, [[[(0, 0)]]], None
    predictions, truths = extract_events(Model(), dict(probs=torch.tensor([[[.9]]]),
        targets=torch.tensor([[[1]]]), source_size=1), dict(metric_threshold=.15))
    assert seen == ['max']
    assert len(predictions) == len(truths) == 1


@pytest.mark.parametrize('script', ['animal2vec_inference.py', 'get_results_for_single_manifest_split.py'])
def test_public_cli_parsers_default_to_tuned_max(script):
    """Actual CLI parsers must not silently reintroduce AVG or historical windows."""
    tree = ast.parse((ROOT / script).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {'get_parser', 'str2bool'}]
    namespace = dict(argparse=argparse, os=os, Path=Path)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), script, 'exec'), namespace)
    parser = namespace['get_parser']()
    assert parser.get_default('method') == 'max'
    assert parser.get_default('sigma_s') == .005
    assert parser.get_default('metric_threshold') == .15
