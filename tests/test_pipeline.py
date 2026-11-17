import numpy as np
import pandas as pd
import pytest
import torch
from data import NpzImageDataset
from experiment import fit_ridge, save_submission
from model import build_model, freeze_backbone, run_epoch


def test_dataset_rejects_bad_labels_and_ids(tmp_path):
    path = tmp_path / 'data.npz'
    images = np.zeros((2, 32, 32, 3), dtype=np.uint8)
    np.savez(path, images=images, ids=[1, 1], labels=[0, 1])
    with pytest.raises(ValueError, match='IDs'):
        NpzImageDataset(path)
    np.savez(path, images=images, labels=[0, 10])
    with pytest.raises(ValueError, match='Labels'):
        NpzImageDataset(path)
    np.savez(path, images=images)
    with pytest.raises(ValueError, match='no labels'):
        NpzImageDataset(path, require_labels=True)


def test_submission_reorders_and_rejects_missing_ids(tmp_path):
    sample = tmp_path / 'sample.csv'
    pd.DataFrame({'id': [9, 3], 'label': [0, 0]}).to_csv(sample, index=False)
    scores = np.eye(10)[[2, 7]]
    output = tmp_path / 'submission.csv'
    save_submission(output, [3, 9], scores, sample)
    assert pd.read_csv(output).label.tolist() == [7, 2]
    with pytest.raises(ValueError, match='IDs'):
        save_submission(output, [3, 4], scores, sample)


def test_ridge_recovers_separable_data():
    labels = np.tile(np.arange(10), 4)
    x = np.eye(10)[labels]
    w, b = fit_ridge(x, labels, .01)
    assert np.array_equal((x @ w + b).argmax(1), labels)


def test_linear_probe_keeps_batchnorm_frozen():
    torch.set_num_threads(2)
    model = build_model()
    freeze_backbone(model)
    before = model.bn1.running_mean.clone()
    head_before = model.fc.weight.clone()
    opt = torch.optim.SGD(model.fc.parameters(), lr=.1)
    scaler = torch.amp.GradScaler('cpu', enabled=False)
    run_epoch(model, [(torch.randn(2,3,32,32), torch.tensor([0,1]))], opt,
              torch.device('cpu'), scaler)
    assert torch.equal(before, model.bn1.running_mean)
    assert not torch.equal(head_before, model.fc.weight)


def test_augmix_outputs_normalized_image():
    from PIL import Image
    from data import make_transforms
    train, evaluate = make_transforms(32, False, 'augmix')
    image = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
    assert train(image).shape == evaluate(image).shape == (3, 32, 32)


def test_supervised_cli_end_to_end(tmp_path):
    import os
    import subprocess
    import sys
    rng = np.random.default_rng(12)
    data = tmp_path / 'data'
    data.mkdir()
    for split in ('train', 'validation'):
        np.savez(data / f'{split}.npz', images=rng.integers(0, 256, (4,32,32,3), dtype=np.uint8),
                 labels=np.array([0, 1, 2, 3]))
    np.savez(data / 'test.npz', images=rng.integers(0, 256, (3,32,32,3), dtype=np.uint8),
             ids=[7, 11, 22])
    pd.DataFrame({'id': [7,11,22], 'label': [0,0,0]}).to_csv(data / 'sample_submission.csv', index=False)
    output = tmp_path / 'run'
    subprocess.run([sys.executable, 'main.py', '--data', str(data), '--output', str(output),
                    '--epochs', '2', '--cosine', '--batch-size', '2', '--workers', '0', '--device', 'cpu'],
                   check=True, capture_output=True, env={**os.environ, 'OMP_NUM_THREADS': '2'}, timeout=90)
    submission = pd.read_csv(output / 'submission.csv')
    assert submission.id.tolist() == [7,11,22]
    assert submission.label.between(0,9).all()
    assert (output / 'run.json').exists()
    assert (output / 'model.pth').exists()
    assert (output / 'best_state.pth').exists()
    history = pd.read_csv(output / 'history.csv')
    assert len(history) == 2 and history.lr.iloc[1] < history.lr.iloc[0]


def test_feature_runner_end_to_end_and_cache(tmp_path, monkeypatch):
    import json
    import sys
    import experiment
    import torchvision.transforms as T
    rng = np.random.default_rng(4)
    data = tmp_path / 'data'
    data.mkdir()
    for split in ('train', 'validation'):
        np.savez(data / f'{split}.npz', images=rng.integers(0,256,(20,32,32,3),dtype=np.uint8),
                 labels=np.tile(np.arange(10), 2))
    np.savez(data / 'test.npz', images=rng.integers(0,256,(3,32,32,3),dtype=np.uint8), ids=[4,2,8])
    pd.DataFrame({'id': [8,4,2], 'label': [0,0,0]}).to_csv(data / 'sample_submission.csv', index=False)
    model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
    calls = []
    def encode(x):
        calls.append(len(x))
        return model(x)
    monkeypatch.setattr(experiment, 'build_encoder', lambda a,d: (model,encode,T.ToTensor(),None))
    cache = tmp_path / 'cache'
    for i in range(2):
        output = tmp_path / f'run{i}'
        monkeypatch.setattr(sys, 'argv', ['experiment.py', '--data', str(data), '--output', str(output),
                                        '--cache', str(cache), '--submit', '--proxies', '--device', 'cpu'])
        experiment.main()
        result = json.loads((output / 'metrics.json').read_text())
        assert result['status'] == 'completed'
        assert result['validation']['n'] == 20
        assert len(result['proxies']) == 4
        assert pd.read_csv(output / 'submission.csv').id.tolist() == [8,4,2]
        if i == 0:
            first_call_count = len(calls)
        else:
            assert len(calls) == first_call_count
