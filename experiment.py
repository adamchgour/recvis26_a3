"""Cached frozen-feature ridge probes and prompt-ensemble OpenCLIP baselines."""
from __future__ import annotations
import argparse
import os
os.environ.setdefault('HF_HOME', '.cache/huggingface')
os.environ.setdefault('TORCH_HOME', '.cache/torch')
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from PIL import ImageOps, ImageFilter, ImageEnhance
from data import CLASS_NAMES, NpzImageDataset
from tracking import start_run, write_json

PROMPTS = ('a photo of a {}.', 'a drawing of a {}.', 'a rendering of a {}.',
           'a toy {}.', 'a close-up photo of a {}.')


def device_for(name='auto'):
    if name != 'auto':
        return torch.device(name)
    return torch.device('cuda' if torch.cuda.is_available() else
                        'mps' if torch.backends.mps.is_available() else 'cpu')


def metrics(scores, labels):
    predictions = scores.argmax(1)
    confusion = np.zeros((10, 10), dtype=int)
    np.add.at(confusion, (labels, predictions), 1)
    counts = confusion.sum(1)
    return {'accuracy': float((predictions == labels).mean()), 'n': len(labels),
            'per_class_accuracy': {name: float(confusion[i, i] / counts[i]) if counts[i] else None
                                   for i, name in enumerate(CLASS_NAMES)},
            'confusion_matrix': confusion.tolist()}


def fit_ridge(features, labels, regularization):
    """Centered least squares, unpenalized intercept; penalty on summed loss."""
    x = np.asarray(features, dtype=np.float64)
    mean = x.mean(0)
    y = np.eye(10)[labels]
    prior = y.mean(0)
    x = x - mean
    weights = np.linalg.solve(x.T @ x + regularization * np.eye(x.shape[1]), x.T @ (y - prior))
    return weights, prior - mean @ weights


def save_submission(path, ids, scores, sample_path):
    sample = pd.read_csv(sample_path)
    if sample.columns.tolist() != ['id', 'label'] or sample.id.duplicated().any():
        raise ValueError('Invalid sample submission schema or duplicate IDs')
    ids = np.asarray(ids)
    scores = np.asarray(scores)
    if scores.shape != (len(ids), 10) or not np.isfinite(scores).all():
        raise ValueError('Expected finite N x 10 scores')
    if len(np.unique(ids)) != len(ids) or set(ids) != set(sample.id):
        raise ValueError('Test IDs do not match the sample submission')
    predictions = pd.Series(scores.argmax(1), index=ids)
    sample['label'] = predictions.loc[sample.id].to_numpy(dtype=np.int64)
    sample.to_csv(path, index=False)


class ProxyTransform:
    """Fixed diagnostics only, not a simulation of the unknown target domain."""
    def __init__(self, preprocess, kind):
        self.preprocess, self.kind = preprocess, kind

    def __call__(self, image):
        if self.kind == 'grayscale':
            image = ImageOps.grayscale(image).convert('RGB')
        elif self.kind == 'posterize':
            image = ImageOps.posterize(image, 3)
        elif self.kind == 'blur':
            image = image.filter(ImageFilter.GaussianBlur(1))
        elif self.kind == 'contrast':
            image = ImageEnhance.Contrast(image).enhance(0.5)
        return self.preprocess(image)


def build_encoder(args, device):
    text = None
    if args.encoder == 'clip':
        import open_clip
        model, _, preprocess = open_clip.create_model_and_transforms(args.clip_model, pretrained=args.clip_weights)
        model = model.to(device).eval()
        tokenizer = open_clip.get_tokenizer(args.clip_model)
        templates = PROMPTS if args.prompts == 'ensemble' else PROMPTS[:1]
        with torch.inference_mode():
            text = torch.stack([F.normalize(model.encode_text(tokenizer([p.format(c) for c in CLASS_NAMES]).to(device)).float(), dim=-1)
                                for p in templates]).mean(0)
            text = F.normalize(text, dim=-1).cpu().numpy()
        encode = model.encode_image
    else:
        import timm
        name = 'resnet18.a1_in1k' if args.encoder == 'resnet18' else args.timm_model
        kwargs = {'img_size': args.image_size} if name.startswith('vit_') else {}
        model = timm.create_model(name, pretrained=True, num_classes=0, **kwargs).to(device).eval()
        config = timm.data.resolve_model_data_config(model)
        config['input_size'] = (3, args.image_size, args.image_size)
        preprocess = timm.data.create_transform(**config, is_training=False)
        encode = model
    return model, encode, preprocess, text


@torch.inference_mode()
def extract(args, split, encode, preprocess, device, metadata, kind='clean'):
    path = args.data / f'{split}.npz'
    spec = dict(encoder=args.encoder, clip_model=args.clip_model, clip_weights=args.clip_weights,
                timm_model=args.timm_model, image_size=args.image_size, limit=args.limit,
                seed=args.seed, split=split, kind=kind, transform=repr(preprocess),
                data_sha256=metadata['data_sha256'][str(path)], packages=metadata['packages'],
                source={name: metadata['source_sha256'][name] for name in ('experiment.py', 'data.py')})
    import hashlib
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    args.cache.mkdir(parents=True, exist_ok=True)
    cache = args.cache / f'{key}.npz'
    dataset = NpzImageDataset(path, ProxyTransform(preprocess, kind), require_labels=split != 'test')
    indices = np.arange(len(dataset))
    if args.limit and split != 'test':
        # The same seed and indices are used across encoders and proxy transforms.
        indices = np.sort(np.random.default_rng(args.seed).choice(indices, min(args.limit, len(indices)), replace=False))
    if cache.exists():
        with np.load(cache) as saved:
            features = saved['features']
    else:
        loader = DataLoader(Subset(dataset, indices), batch_size=args.batch_size, num_workers=args.workers,
                            pin_memory=device.type == 'cuda')
        chunks = []
        for step, (images, _) in enumerate(loader):
            with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                features = encode(images.to(device))
            chunks.append(F.normalize(features.float(), dim=-1).cpu().numpy())
            if step % 25 == 0:
                print(f'{split}/{kind}: {min((step+1)*args.batch_size,len(indices))}/{len(indices)}', flush=True)
        features = np.concatenate(chunks)
        import uuid
        temp = cache.with_name(f'.{key}.{uuid.uuid4().hex}.npz')
        np.savez(temp, features=features)
        temp.replace(cache)
        write_json(cache.with_suffix('.json'), spec)
    return features, dataset.labels[indices] if dataset.labels is not None else None, dataset.ids[indices]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cache', type=Path, default=Path('.cache/features'))
    p.add_argument('--encoder', choices=['resnet18', 'timm', 'clip'], default='resnet18')
    p.add_argument('--timm-model', default='vit_small_patch14_dinov2.lvd142m')
    p.add_argument('--clip-model', default='ViT-B-32')
    p.add_argument('--clip-weights', default='laion2b_s34b_b79k')
    p.add_argument('--method', choices=['ridge', 'zero-shot'], default='ridge')
    p.add_argument('--prompts', choices=['photo', 'ensemble'], default='ensemble')
    p.add_argument('--image-size', type=int, default=224)
    p.add_argument('--alphas', type=float, nargs='+', default=[0.01, 0.1, 1, 10, 100])
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--limit', type=int, default=0, help='Subset train/validation only; 0 uses full splits')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    p.add_argument('--proxies', action='store_true')
    p.add_argument('--submit', action='store_true', help='Run all test images and write a submission')
    return p.parse_args()


def main():
    args = parse_args()
    if args.limit < 0 or min(args.alphas) <= 0 or args.batch_size < 1:
        raise ValueError('Invalid limit, regularization or batch size')
    if args.method == 'zero-shot' and args.encoder != 'clip':
        raise ValueError('Zero-shot requires --encoder clip')
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = device_for(args.device)
    files = [args.data / f'{s}.npz' for s in ['train', 'validation']]
    if args.submit:
        files.extend([args.data / 'test.npz', args.data / 'sample_submission.csv'])
        with np.load(args.data / 'test.npz') as a:
            if 'labels' in a:
                raise ValueError('Test archive must be unlabeled')
    metadata = start_run(args.output, args, files)
    start = time.monotonic()
    try:
        model, encode, preprocess, text = build_encoder(args, device)
        write_json(args.output / 'encoder.json', {'preprocess': repr(preprocess), 'device': str(device),
                                                  'parameters': sum(p.numel() for p in model.parameters()),
                                                  'prompts': PROMPTS if args.prompts == 'ensemble' else PROMPTS[:1]})
        val_x, val_y, val_ids = extract(args, 'validation', encode, preprocess, device, metadata)
        trials = []
        if args.method == 'ridge':
            train_x, train_y, _ = extract(args, 'train', encode, preprocess, device, metadata)
            best = -1
            for alpha in args.alphas:
                w, b = fit_ridge(train_x, train_y, alpha)
                accuracy = metrics(val_x @ w + b, val_y)['accuracy']
                trials.append({'alpha': alpha, 'val_accuracy': accuracy})
                if accuracy > best:
                    best, weights, bias, chosen = accuracy, w, b, alpha
            np.savez(args.output / 'head.npz', weights=weights, bias=bias)
        else:
            weights, bias, chosen = text.T, 0., None
            np.savez(args.output / 'head.npz', weights=weights, bias=bias)
        scores = val_x @ weights + bias
        result = {'status': 'completed', 'device': str(device), 'subset': bool(args.limit),
                  'selected_alpha': chosen, 'trials': trials, 'validation': metrics(scores, val_y)}
        np.savez(args.output / 'validation_scores.npz', scores=scores, labels=val_y, ids=val_ids)
        if args.proxies:
            result['proxies'] = {}
            for kind in ['grayscale', 'posterize', 'blur', 'contrast']:
                x, y, _ = extract(args, 'validation', encode, preprocess, device, metadata, kind)
                result['proxies'][kind] = metrics(x @ weights + bias, y)
        if args.submit:
            x, _, ids = extract(args, 'test', encode, preprocess, device, metadata)
            test_scores = x @ weights + bias
            np.savez(args.output / 'test_scores.npz', scores=test_scores, ids=ids)
            save_submission(args.output / 'submission.csv', ids, test_scores, args.data / 'sample_submission.csv')
        result['elapsed_seconds'] = time.monotonic() - start
        write_json(args.output / 'metrics.json', result)
        print(json.dumps(result, indent=2), flush=True)
    except Exception as error:
        write_json(args.output / 'failure.json', {'error': repr(error), 'elapsed_seconds': time.monotonic()-start})
        raise

if __name__ == '__main__':
    main()
