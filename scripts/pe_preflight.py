"""Fail early on incompatible CUDA builds or missing cluster inputs."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import open_clip

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--data', type=Path, default=Path('data'))
p.add_argument('--model', required=True)
p.add_argument('--download-only', action='store_true')
a = p.parse_args()
config = open_clip.get_pretrained_cfg(a.model, 'meta')
if not config:
    raise RuntimeError('PE model missing from OpenCLIP; install the versions in docs/cluster-next-stage.md')
if a.download_only:
    from open_clip.pretrained import download_pretrained
    print('Downloading', a.model, flush=True)
    print(download_pretrained(config), flush=True)
else:
    for name in ('train.npz', 'validation.npz', 'test.npz', 'sample_submission.csv'):
        if not (a.data / name).is_file():
            raise FileNotFoundError(a.data / name)
    print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run with sbatch on a GPU node')
    print('GPU:', torch.cuda.get_device_name(), 'architectures:', torch.cuda.get_arch_list(), flush=True)
    x = torch.randn(64, 64, device='cuda', dtype=torch.float16)
    print('GPU FP16 test:', float((x @ x.T).sum()), flush=True)
    torch.cuda.synchronize()
