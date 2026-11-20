import copy
import json
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torchvision.transforms import ToTensor
import pe_stage


class TinyTrunk(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(3, 8)

    def forward_features(self, x):
        return x.mean((2, 3))

    def forward_head(self, x, pre_logits=False):
        return x if pre_logits else self.head(x)

    def forward(self, x):
        return self.forward_head(self.forward_features(x))


class TinyVisual(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = TinyTrunk()
        self.head = nn.Sequential()

    def forward(self, x):
        return self.head(self.trunk(x))


def test_projection_equivalence_and_unsupported_layout():
    visual = TinyVisual().eval()
    x = torch.randn(4, 3, 8, 8)
    torch.testing.assert_close(visual.trunk.head(pe_stage.preprojection(visual, x)), visual(x))
    visual.head = nn.Sequential(nn.Linear(8, 8))
    with pytest.raises(ValueError, match='layout'):
        pe_stage.preprojection(visual, x)


def test_fit_preserves_original_bias_and_learns():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    x = np.tile(np.eye(10, dtype=np.float32), (4, 1))
    y = np.tile(np.arange(10), 4)
    initial = nn.Linear(10, 10)
    before = copy.deepcopy(initial.state_dict())
    text = torch.eye(10)
    head, history = pe_stage.fit_projection(x, y, text, initial, steps=100, lr=.01,
        penalty=.01, seed=42, logit_scale=10., device=torch.device('cpu'))
    assert history[-1]['cross_entropy'] < history[0]['cross_entropy']
    assert not torch.equal(head.weight, initial.weight)
    torch.testing.assert_close(head.bias, initial.bias)
    for k, v in initial.state_dict().items():
        torch.testing.assert_close(v, before[k])


@pytest.mark.parametrize('mode', ['giant', 'siglip-giant', 'projector'])
def test_stage_cli_outputs_and_reuses_cache(tmp_path, monkeypatch, mode):
    rng = np.random.default_rng(42)
    data = tmp_path / 'data'
    data.mkdir()
    for split, n in [('train', 200), ('validation', 1000), ('test', 11)]:
        fields = dict(images=rng.integers(0, 256, (n, 8, 8, 3), dtype=np.uint8), ids=np.arange(n)+100)
        if split != 'test':
            fields['labels'] = np.arange(n) % 10
        np.savez(data / f'{split}.npz', **fields)
    pd.DataFrame(dict(id=np.arange(110, 99, -1), label=np.zeros(11, dtype=int))).to_csv(data / 'sample_submission.csv', index=False)
    visual = TinyVisual().eval().requires_grad_(False)
    initial = copy.deepcopy(visual.trunk.head)
    text = torch.nn.functional.normalize(torch.randn(10, 8), dim=-1)
    monkeypatch.setattr(pe_stage, 'load_vlm', lambda *args: (visual, ToTensor(), text, initial, 10.))
    base_args = ['pe_stage.py', '--mode', mode, '--device', 'cpu', '--data', str(data),
                 '--cache', str(tmp_path / 'cache'), '--workers', '0', '--batch-size', '8',
                 '--source-shots', '20', '--steps', '2']
    if mode == 'projector':
        base_args.append('--proxies')
    original_scores = None
    for attempt in range(3):
        output = tmp_path / f'run-{attempt}'
        monkeypatch.setattr(sys, 'argv', base_args + ['--output', str(output)])
        pe_stage.main()
        assert json.loads((output / 'completion.json').read_text())['status'] == 'completed'
        candidates = [output] if mode != 'projector' else [output / 'zero-shot', output / 'shots-16', output / 'shots-20']
        for candidate in candidates:
            csv = pd.read_csv(candidate / 'submission.csv')
            assert csv.id.tolist() == list(range(110, 99, -1))
            with np.load(candidate / 'test_scores.npz') as saved:
                expected = pd.Series(saved['scores'].argmax(1), index=saved['ids']).loc[csv.id].to_numpy()
                np.testing.assert_array_equal(csv.label, expected)
            if mode == 'projector':
                diagnostics = json.loads((candidate / 'metrics.json').read_text())['proxies']
                assert {k: v['n'] for k, v in diagnostics.items()} == {'posterize': 1000, 'blur': 1000}
        with np.load(candidates[0] / 'validation_scores.npz') as saved:
            if original_scores is None:
                original_scores = saved['scores'].copy()
            else:
                np.testing.assert_allclose(saved['scores'], original_scores, atol=1e-6)
        if attempt == 0:
            # Simulate interruption after a flushed block, corrupt the uncommitted
            # tail, and verify that resume recomputes it in the correct order.
            for folder in (tmp_path / 'cache').iterdir():
                if json.loads((folder / 'spec.json').read_text())['split'] == 'validation':
                    (folder / 'progress.json').write_text(json.dumps({'rows': 8}))
                    array = np.load(folder / 'features.npy', mmap_mode='r+')
                    array[8:] = np.nan
                    array.flush()
            continue
        # A repeated job must use the completed cache, with no encoder calls.
        def fail(*args, **kwargs):
            raise AssertionError('Unexpected re-extraction')
        monkeypatch.setattr(visual, 'forward', fail)
        monkeypatch.setattr(visual.trunk, 'forward_features', fail)
