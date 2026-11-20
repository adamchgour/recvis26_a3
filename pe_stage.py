"""Large vision-language model inference and regularized PE-L projection pilots.

Projector training is inspired by ProLIP, not a paper reproduction. Only labeled
source features fit the projection. Fixed 0.25 weight interpolation is not selected
on clean validation. Feature caches resume at flushed block boundaries.
"""
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault('HF_HOME', '.cache/huggingface')
os.environ.setdefault('TORCH_HOME', '.cache/torch')
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from data import CLASS_NAMES, NpzImageDataset
from experiment import PROMPTS, ProxyTransform, metrics, save_submission
from tracking import sha256, start_run, write_json

MODELS = {
    'giant': ('PE-Core-bigG-14-448', 'meta'),
    'siglip-giant': ('ViT-gopt-16-SigLIP2-256', 'webli'),
    'projector': ('PE-Core-L-14-336', 'meta'),
}


def balanced_indices(labels, shots, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for c in range(10):
        rows = np.flatnonzero(labels == c)
        if len(rows) < shots:
            raise ValueError(f'Class {c} has fewer than {shots} source examples')
        selected.extend(rng.choice(rows, shots, replace=False))
    return np.sort(selected)


def preprojection(visual, images):
    if not isinstance(visual.trunk.head, nn.Linear) or len(visual.head) != 0:
        raise ValueError('Unsupported PE projection layout; refusing an approximate feature cache')
    tokens = visual.trunk.forward_features(images)
    return visual.trunk.forward_head(tokens, pre_logits=True)


def load_vlm(name, weights, device):
    import open_clip
    # Keep the image tower on CPU while computing text. Never place both towers
    # of the giant model on the GPU together. P100 supports FP16, not BF16.
    model, _, transform = open_clip.create_model_and_transforms(name, pretrained=weights, device='cpu')
    model.eval().requires_grad_(False)
    tokenizer = open_clip.get_tokenizer(name)
    model.text.to(device)
    with torch.inference_mode():
        text = torch.stack([
            F.normalize(model.encode_text(tokenizer([p.format(c) for c in CLASS_NAMES]).to(device)).float(), dim=-1)
            for p in PROMPTS]).mean(0)
        text = F.normalize(text, dim=-1).cpu()
    logit_scale = min(float(model.logit_scale.detach().exp()), 100.)
    visual = model.visual
    # Save original FP32 projection before casting visual weights for inference.
    initial = copy.deepcopy(visual.trunk.head).float().cpu()
    del model
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        visual.half()
    visual.to(device).eval()
    return visual, transform, text.clone(), initial, logit_scale


def extract(a, split, visual, transform, device, metadata, *, proxy=None):
    name = f'{split}/{proxy}' if proxy else split
    if proxy:
        transform = ProxyTransform(transform, proxy)
    dataset = NpzImageDataset(a.data / f'{split}.npz', transform, require_labels=split != 'test')
    if split == 'test' and dataset.labels is not None:
        raise ValueError('Test data must be unlabeled')
    if proxy:
        indices = balanced_indices(dataset.labels, 100, a.seed)
    elif split == 'train':
        indices = balanced_indices(dataset.labels, a.source_shots, a.seed)
    else:
        indices = np.arange(len(dataset))
    # The transform wrapper has no stable repr. Record its kind and the actual
    # preprocessing pipeline separately.
    preprocess = transform.preprocess if proxy else transform
    spec = dict(model=a.model, weights=a.weights, split=split, proxy=proxy, representation=a.mode,
                indices_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
                data=metadata['data_sha256'][str(a.data / f'{split}.npz')],
                source={p: metadata['source_sha256'][p] for p in ('pe_stage.py', 'data.py', 'experiment.py')},
                packages=metadata['packages'], transform=repr(preprocess),
                dtype=str(next(visual.parameters()).dtype), device=str(device), batch_size=a.batch_size)
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    folder = a.cache / key
    folder.mkdir(parents=True, exist_ok=True)
    # Separate Slurm jobs may share the cache. Serialize writes to each key.
    import fcntl
    with (folder / 'lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        write_json(folder / 'spec.json', spec)
        progress = folder / 'progress.json'
        done = json.loads(progress.read_text())['rows'] if progress.exists() else 0
        array_path = folder / 'features.npy'
        out = np.load(array_path, mmap_mode='r+') if done else None
        loader = DataLoader(Subset(dataset, indices[done:]), batch_size=a.batch_size,
                            num_workers=a.workers, pin_memory=device.type == 'cuda')
        started, initial_done, buffered = time.monotonic(), done, 0
        for images, _ in loader:
            images = images.to(device=device, dtype=next(visual.parameters()).dtype)
            with torch.inference_mode():
                if a.mode == 'projector':
                    features = preprojection(visual, images)
                    if done == 0:
                        expected = visual(images)
                        reconstructed = visual.trunk.head(features)
                        torch.testing.assert_close(reconstructed, expected, rtol=2e-3, atol=2e-3)
                        print('Pre-projection equivalence check passed', flush=True)
                else:
                    features = F.normalize(visual(images).float(), dim=-1)
                values = features.float().cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError('Non-finite features; inspect precision before continuing')
            if out is None:
                out = np.lib.format.open_memmap(array_path, mode='w+', dtype=np.float32,
                                               shape=(len(indices), values.shape[1]))
            out[done:done + len(values)] = values
            done += len(values)
            buffered += len(values)
            if buffered >= 1024 or done == len(indices):
                out.flush()
                temp = progress.with_suffix('.tmp')
                write_json(temp, {'rows': done})
                temp.replace(progress)
                speed = (done - initial_done) / max(time.monotonic() - started, 1e-6)
                print(f'{name}: {done}/{len(indices)}; {speed:.1f} images/s; '
                      f'ETA {(len(indices)-done)/speed/60:.1f} min', flush=True)
                buffered = 0
        x = np.asarray(out).copy()
    if x.shape[0] != len(indices) or not np.isfinite(x).all():
        raise ValueError('Invalid feature cache')
    print(f'{name}: complete ({len(indices)} images)', flush=True)
    return x, dataset.labels[indices] if dataset.labels is not None else None, dataset.ids[indices]


def fit_projection(x, y, text, initial, *, steps, lr, penalty, seed, logit_scale, device):
    torch.manual_seed(seed)
    head = copy.deepcopy(initial).to(device).float()
    head.weight.requires_grad_(True)
    if head.bias is not None:
        head.bias.requires_grad_(False)
    origin = head.weight.detach().clone()
    text = text.to(device)
    x, y = torch.as_tensor(x, device=device), torch.as_tensor(y, device=device)
    optimizer = torch.optim.AdamW([head.weight], lr=lr, weight_decay=0.)
    history = []
    for step in range(steps):
        rows = torch.randperm(len(y), device=device)[:min(256, len(y))]
        logits = logit_scale * (F.normalize(head(x[rows]), dim=-1) @ text.T)
        ce = F.cross_entropy(logits, y[rows])
        anchor = (head.weight - origin).square().sum()
        loss = ce + penalty * anchor
        if not torch.isfinite(loss):
            raise ValueError('Non-finite training loss')
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 50 == 0 or step == steps - 1:
            history.append(dict(step=step + 1, loss=float(loss.detach()),
                                cross_entropy=float(ce.detach()), anchor=float(anchor.detach())))
    return head.cpu().eval(), history


@torch.inference_mode()
def project_scores(x, head, text):
    return torch.cat([F.normalize(head(torch.from_numpy(block)), dim=-1) @ text.T
                      for block in np.array_split(x, max(1, (len(x)+1023)//1024))]).numpy()


def projection_diagnostics(proxies, head, text):
    return {kind: metrics(project_scores(x, head, text), labels)
            for kind, (x, labels, _) in proxies.items()}


def emit(output, a, validation, test, val_scores, test_scores, info):
    output.mkdir(parents=True, exist_ok=True)
    _, y, ids = validation
    np.savez(output / 'validation_scores.npz', scores=val_scores, ids=ids, labels=y)
    np.savez(output / 'test_scores.npz', scores=test_scores, ids=test[2])
    save_submission(output / 'submission.csv', test[2], test_scores, a.data / 'sample_submission.csv')
    write_json(output / 'submission_verification.json', dict(rows=len(test[2]),
               ids_match_sample=True, integer_labels_0_to_9=True,
               submission_sha256=sha256(output / 'submission.csv'), kaggle_uploaded=False))
    validation_metrics = metrics(val_scores, y)
    write_json(output / 'metrics.json', dict(status='completed', validation=validation_metrics, **info))
    print(f'Submission: {output / "submission.csv"}; clean validation {validation_metrics["accuracy"]:.4%}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=MODELS, required=True)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cache', type=Path, default=Path('.cache/pe-stage'))
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--source-shots', type=int, default=500)
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--penalty', type=float, default=1.)
    p.add_argument('--alpha', type=float, default=.25)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--proxies', action='store_true', help='For projector mode, evaluate two fixed validation shifts')
    a = p.parse_args()
    if min(a.batch_size, a.steps, a.lr) <= 0 or a.source_shots < 16 or a.penalty < 0 or not 0 <= a.alpha <= 1:
        p.error('Invalid experiment settings')
    if a.proxies and a.mode != 'projector':
        p.error('--proxies is supported for projector mode')
    a.model, a.weights = MODELS[a.mode]
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    splits = ['validation', 'test'] + (['train'] if a.mode == 'projector' else [])
    metadata = start_run(a.output, a, [a.data / f'{s}.npz' for s in splits] + [a.data / 'sample_submission.csv'])
    started = time.monotonic()
    try:
        visual, transform, text, initial, scale = load_vlm(a.model, a.weights, device)
        write_json(a.output / 'encoder.json', dict(model=a.model, pretrained=a.weights, prompts=PROMPTS,
                   preprocess=repr(transform), precision=str(next(visual.parameters()).dtype),
                   logit_scale=scale, projection=str(initial), device=str(device)))
        data = {s: extract(a, s, visual, transform, device, metadata) for s in splits}
        proxies = ({kind: extract(a, 'validation', visual, transform, device, metadata, proxy=kind)
                    for kind in ('posterize', 'blur')} if a.proxies else {})
        del visual
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        validation, test = data['validation'], data['test']
        if a.mode != 'projector':
            method = 'PE-G zero-shot' if a.mode == 'giant' else 'SigLIP 2 Giant zero-shot'
            emit(a.output, a, validation, test, validation[0] @ text.numpy().T,
                 test[0] @ text.numpy().T, dict(method=method, elapsed_seconds=time.monotonic()-started))
        else:
            baseline = [project_scores(data[s][0], initial, text) for s in ('validation', 'test')]
            emit(a.output / 'zero-shot', a, validation, test, *baseline, dict(
                method='PE-L frozen reference', proxies=projection_diagnostics(proxies, initial, text)))
            for shots in sorted(set([16, a.source_shots])):
                rows = balanced_indices(data['train'][1], shots, a.seed)
                head, history = fit_projection(data['train'][0][rows], data['train'][1][rows], text, initial,
                    steps=a.steps, lr=a.lr, penalty=a.penalty, seed=a.seed, logit_scale=scale, device=device)
                full = [project_scores(data[s][0], head, text) for s in ('validation', 'test')]
                candidate = a.output / f'shots-{shots}'
                candidate.mkdir()
                torch.save(dict(weight=head.weight.detach(), bias=head.bias.detach() if head.bias is not None else None,
                                original_weight=initial.weight.detach(), text=text, alpha=a.alpha), candidate / 'projection.pt')
                write_json(candidate / 'history.json', history)
                np.savez(candidate / 'source_selection.npz', ids=data['train'][2][rows])
                emit(candidate / 'full-update', a, validation, test, *full, dict(
                    method='regularized projection', shots=shots, proxies=projection_diagnostics(proxies, head, text)))
                with torch.no_grad():
                    head.weight.copy_(initial.weight + a.alpha * (head.weight - initial.weight))
                scores = [project_scores(data[s][0], head, text) for s in ('validation', 'test')]
                emit(candidate, a, validation, test, *scores,
                     dict(method='regularized projection with fixed weight interpolation', shots=shots, alpha=a.alpha,
                          proxies=projection_diagnostics(proxies, head, text),
                          changed_from_zero_shot=float((scores[1].argmax(1) != baseline[1].argmax(1)).mean())))
            write_json(a.output / 'metrics.json', dict(status='completed', method='projection pilots',
                       elapsed_seconds=time.monotonic()-started, selection='No candidate selected using validation or leaderboard'))
        write_json(a.output / 'completion.json', dict(status='completed', elapsed_seconds=time.monotonic()-started,
                   peak_gpu_memory_bytes=torch.cuda.max_memory_allocated() if device.type == 'cuda' else None))
    except Exception as error:
        write_json(a.output / 'failure.json', dict(error=repr(error), elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main()
