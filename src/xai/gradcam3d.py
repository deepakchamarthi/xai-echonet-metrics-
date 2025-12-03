import torch
import torch.nn.functional as F

class GradCAM3D:
    """
    Grad-CAM for 3D CNNs without backward hooks.
    We retain grads on the forward activations and read `act.grad` after backward.
    target_layer must output (B, C, T, H, W)
    """
    def __init__(self, model, target_layer):
        self.model = model.eval()
        self.target_layer = target_layer
        self.activations = None

        # Forward hook only; retain gradient on the tensor
        def fwd_hook(module, inp, out):
            self.activations = out
            # make sure we can read gradients after backward
            if hasattr(self.activations, "retain_grad"):
                self.activations.retain_grad()

        # remove any existing hooks on that layer (defensive)
        try:
            for h in list(getattr(self.target_layer, "_forward_hooks", {}).values()):
                h.remove()
            for h in list(getattr(self.target_layer, "_backward_hooks", {}).values()):
                h.remove()
        except Exception:
            pass

        self.target_layer.register_forward_hook(fwd_hook)

    def __call__(self, x, target_index=None):
        """
        Returns normalized heatmaps: (B, T, H, W) in [0,1]
        """
        self.model.zero_grad(set_to_none=True)

        # Forward
        out, _ = self.model(x)  # regression scalar per sample
        if target_index is None:
            target = out.sum()
        else:
            target = out[:, target_index].sum()

        # Backward to get grad on activations captured by forward hook
        target.backward(retain_graph=False)

        act = self.activations                      # (B,C,T,H,W)
        grad = self.activations.grad                # (B,C,T,H,W)
        # Fallback in rare cases
        if grad is None:
            raise RuntimeError("Grad on activations is None. Ensure .retain_grad() was called in fwd hook.")

        # Channel-wise weights are average gradients over (T,H,W)
        weights = grad.mean(dim=(2,3,4), keepdim=True)   # (B,C,1,1,1)
        cams = (weights * act).sum(dim=1)                # (B,T,H,W)
        cams = F.relu(cams)

        # Normalize per-sample to [0,1]
        B = cams.shape[0]
        for b in range(B):
            m = cams[b].amax()
            if m > 0:
                cams[b] = cams[b] / m
        return cams.detach()
