"""Portable, local experiment provenance; no account or tracking server needed."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + '\n')


def start_run(output, args, files):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    packages = {}
    for name in ('torch', 'torchvision', 'numpy', 'pandas', 'pillow', 'timm', 'open-clip-torch', 'transformers', 'tokenizers', 'sentencepiece'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    def git(*command):
        return subprocess.run(['git', *command], capture_output=True, text=True).stdout.strip()
    metadata = dict(started_utc=datetime.now(timezone.utc).isoformat(), args=vars(args),
                    command=sys.argv, python=sys.version, platform=platform.platform(),
                    packages=packages, git_commit=git('rev-parse', 'HEAD'),
                    git_status=git('status', '--porcelain'),
                    data_sha256={str(p): sha256(p) for p in files})
    # Also capture uncommitted source, since a git revision alone is insufficient.
    source_files = sorted(Path('.').glob('*.py')) + sorted(Path('scripts').glob('*.py'))
    source = output / 'source'
    source.mkdir()
    for p in source_files:
        dest = source / p
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(p.read_bytes())
    metadata['source_sha256'] = {str(p): sha256(p) for p in source_files}
    write_json(output / 'run.json', metadata)
    return metadata
