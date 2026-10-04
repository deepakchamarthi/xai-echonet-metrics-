"""Verify the published fixed checkpoint without training or evaluating data."""
import argparse
import hashlib
import json
import pathlib
import sys

sys.dont_write_bytecode = True
import torch
from model_recovered import EFRegressor

EXPECTED_SHA256 = 'fe2d4cb465c39f4634b548d31b9f6af8da6e4ec2c47c75022fef69013b8c1771'
EXPECTED_BYTES = 125897468

def verify(path):
    path = pathlib.Path(path)
    if path.stat().st_size != EXPECTED_BYTES:
        raise ValueError('Checkpoint size differs; run git lfs pull before verification.')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != EXPECTED_SHA256:
        raise ValueError('Checkpoint SHA256 differs from the published fixed predictor.')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if set(checkpoint) != {'model', 'epoch'} or checkpoint['epoch'] != 2:
        raise ValueError('Unexpected checkpoint structure or epoch.')
    if not all(isinstance(v, torch.Tensor) and torch.isfinite(v).all().item()
               for v in checkpoint['model'].values()):
        raise ValueError('State dictionary contains non-tensor or non-finite values.')
    model = EFRegressor()
    model.load_state_dict(checkpoint['model'], strict=True)
    model.eval()
    return {'sha256': digest.hexdigest(), 'bytes': path.stat().st_size,
            'epoch': checkpoint['epoch'], 'strict_load': True,
            'parameter_count': sum(p.numel() for p in model.parameters()),
            'state_tensor_count': len(checkpoint['model']),
            'verification_device': 'cpu', 'torch_version': str(torch.__version__),
            'evaluation_or_training_performed': False}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=pathlib.Path,
                        default=pathlib.Path(__file__).resolve().parent.parent / 'results/checkpoints/best.pt')
    args = parser.parse_args()
    print(json.dumps(verify(args.checkpoint), indent=2))
