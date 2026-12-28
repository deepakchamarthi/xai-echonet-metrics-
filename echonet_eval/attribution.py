"""Positive Grad-CAM and Captum Integrated Gradients for scalar LVEF."""

import numpy as np
import torch
from captum.attr import IntegratedGradients
from torch.nn.functional import interpolate

from .conv_layout import convert
from .metrics import normalize, perturbations
from .model import EFRegressor


def make_model(state, device, condition='trained', seed=0, separable=False):
    if condition != 'trained':
        torch.manual_seed(seed)
        fresh = EFRegressor()
    if condition == 'full_random':
        model = fresh
    else:
        model = EFRegressor()
        model.load_state_dict(state, strict=True)
        if condition in ('head', 'layer4_head'):
            model.head.load_state_dict(fresh.head.state_dict())
            if condition == 'layer4_head':
                model.backbone.layer4.load_state_dict(fresh.backbone.layer4.state_dict())
        elif condition != 'trained':
            raise ValueError(f'Unknown model condition {condition!r}')
    if separable:
        convert(model)
    return model.to(device).eval().requires_grad_(False)


def input_tensor(frames, device):
    return (torch.from_numpy(frames).float()[None, None] / 255.).to(device)


class GradCAM:
    def __init__(self, model):
        self.model = model.eval().requires_grad_(False)
        self.handle = model.backbone.layer2[1].conv2.register_forward_hook(self._attach)

    def _attach(self, _module, _inputs, output):
        # Keep a non-leaf node because torchvision adds the residual in place.
        # This preserves the activation semantics of the frozen Grad-CAM hook.
        self.activation = output.detach().requires_grad_(True).clone()
        return self.activation

    def __call__(self, x):
        pred = self.model(x)[0]
        a = self.activation
        grad, = torch.autograd.grad(pred.sum(), a)
        native = (a.detach() * grad.mean((2, 3, 4), keepdim=True)).sum(1, keepdim=True).relu()
        up = interpolate(native, size=x.shape[2:], mode='trilinear', align_corners=False)
        self.activation = None
        return up[:, 0].cpu().numpy(), pred.detach().cpu().numpy()

    def close(self):
        self.handle.remove()
        self.activation = None


class IGMaps:
    def __init__(self, model, steps=128, batch=8):
        self.model = model.eval().requires_grad_(False)
        self.explainer = IntegratedGradients(lambda x: self.model(x)[0])
        self.steps = steps
        self.batch = batch

    def __call__(self, x):
        zero = torch.zeros_like(x)
        attr, delta = self.explainer.attribute(x, baselines=zero, n_steps=self.steps,
                                               method='gausslegendre', internal_batch_size=self.batch,
                                               return_convergence_delta=True)
        with torch.no_grad():
            pred = self.model(x)[0]
            baseline = self.model(zero)[0]
        self.absolute_residual = float(delta.abs().max().cpu())
        self.relative_residual = float((delta.abs()/(pred-baseline).abs().clamp(min=1.)).max().cpu())
        return attr.detach().sum(1).clamp(min=0).cpu().numpy(), pred.cpu().numpy()


def map_series(method, frames, device, video_id):
    x = input_tensor(frames, device)
    shifts = [torch.roll(x, shift, dims=(2, 3, 4)) for shift in perturbations(video_id)]
    if isinstance(method, IGMaps):
        maps, predictions = method(torch.cat([x, *shifts]))
        prediction = predictions[0]
        residual = {'ig_completeness_abs_ef':method.absolute_residual,
                    'ig_completeness_relative':method.relative_residual}
    else:
        base, predictions = method(x)
        prediction = predictions[0]
        shifted = (method(torch.cat(shifts))[0] if x.is_cuda else
                   np.concatenate([method(shift)[0] for shift in shifts]))
        maps = np.concatenate([base, shifted])
        residual = {}
    return np.stack([normalize(volume) for volume in maps]), float(prediction), residual
