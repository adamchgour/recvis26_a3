"""Fetch the documented open pretrained checkpoints into the local cache."""
import os
os.environ.setdefault('HF_HOME', '.cache/huggingface')
os.environ.setdefault('TORCH_HOME', '.cache/torch')
import argparse
p = argparse.ArgumentParser()
p.add_argument('encoder', choices=['resnet18', 'dinov2', 'clip', 'siglip2'])
a = p.parse_args()
if a.encoder in ('clip', 'siglip2'):
    import open_clip
    name, weights = ('ViT-B-16-SigLIP2', 'webli') if a.encoder == 'siglip2' else ('ViT-B-32', 'laion2b_s34b_b79k')
    open_clip.create_model_and_transforms(name, pretrained=weights)
    open_clip.get_tokenizer(name)
else:
    import timm
    name = 'resnet18.a1_in1k' if a.encoder == 'resnet18' else 'vit_small_patch14_dinov2.lvd142m'
    timm.create_model(name, pretrained=True, num_classes=0)
print('Checkpoint downloaded:', a.encoder)
