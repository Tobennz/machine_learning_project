"""
Mechanistic interpretability utilities for the urban-morphology models.

This module provides two complementary saliency techniques so we can
look past raw accuracy and ask "what is the model actually looking at?"

  * GradCAM         - gradient-weighted class activation mapping for the
                      two CNNs (ResNet-18 / ResNet-50). Hooks the last
                      convolutional block (`layer4`) and produces a
                      coarse heatmap over the input image showing which
                      spatial regions most influenced the predicted
                      class logit.
                      Reference: Selvaraju et al., ICCV 2017.

  * ViTAttention    - attention extraction for ViT-B/16. Implements both
                        - last-layer CLS attention   (attention from the
                          [CLS] token to all 14x14 patch tokens, averaged
                          over heads), and
                        - attention rollout          (recursive product
                          of per-layer attention matrices with an
                          identity skip term, propagating CLS attention
                          back through every encoder layer; Abnar &
                          Zuidema, ACL 2020).
                      Both yield a 14x14 map upsampled to the input.

Both saliency outputs are returned as numpy arrays in [0, 1] at the
input image resolution (224x224 by default) so they can be overlaid on
the original tile with `overlay_heatmap`.

This module is imported by `models/interpretability.ipynb`, which adds
`scripts/` to `sys.path` before importing.

Authors: extension to the CSC 4850/6850 final project.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

try:
    import matplotlib.pyplot as plt
    from matplotlib import cm as mpl_cm
except Exception:  # pragma: no cover - matplotlib is a notebook dep
    plt = None
    mpl_cm = None


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------------------
# Image / tensor helpers
# ---------------------------------------------------------------------------

def denormalize(img_tensor: torch.Tensor) -> np.ndarray:
    """Undo ImageNet normalisation, return HxWx3 float array in [0,1]."""
    x = img_tensor.detach().cpu().numpy()
    if x.ndim == 4:
        x = x[0]
    x = x.transpose(1, 2, 0)
    x = x * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(x, 0.0, 1.0)


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray,
                    alpha: float = 0.45, cmap: str = "jet") -> np.ndarray:
    """Overlay a [0,1] heatmap onto an RGB image (HxWx3 in [0,1]).

    Returns an RGB image in [0,1] of the same spatial size as `image`.
    """
    if heatmap.shape != image.shape[:2]:
        # Resize heatmap to match the image using torch (so we don't
        # introduce a SciPy / PIL dependency just for a resize).
        h = torch.from_numpy(heatmap)[None, None, ...].float()
        h = F.interpolate(h, size=image.shape[:2], mode="bilinear",
                          align_corners=False)
        heatmap = h[0, 0].numpy()
    heatmap = np.clip(heatmap, 0.0, 1.0)
    if mpl_cm is None:
        # Greyscale fallback if matplotlib is missing.
        coloured = np.stack([heatmap] * 3, axis=-1)
    else:
        coloured = mpl_cm.get_cmap(cmap)(heatmap)[..., :3]
    return np.clip((1 - alpha) * image + alpha * coloured, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Grad-CAM for CNNs
# ---------------------------------------------------------------------------

class GradCAM:
    """Grad-CAM implementation that works on any CNN with an
    identifiable target convolutional module (default: `model.layer4`).

    Usage:
        cam = GradCAM(model, target_layer=model.layer4)
        heatmap, pred = cam(input_tensor, class_idx=None)   # shape (H, W)
        cam.remove()                                       # detach hooks
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients:   Optional[torch.Tensor] = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    # ---- hooks ------------------------------------------------------------
    def _save_activation(self, _module, _inp, out):
        self.activations = out.detach()

    def _save_gradient(self, _module, _grad_in, grad_out):
        # grad_out is a tuple
        self.gradients = grad_out[0].detach()

    # ---- public api -------------------------------------------------------
    def __call__(self, input_tensor: torch.Tensor,
                 class_idx: Optional[int] = None
                 ) -> Tuple[np.ndarray, int]:
        """Run a forward+backward pass and return (heatmap, predicted class).

        `input_tensor` must be shape (1, 3, H, W) on the same device as
        the model. If `class_idx` is None, the top-1 predicted class is
        used as the explanation target.
        """
        self.model.zero_grad()
        was_training = self.model.training
        self.model.eval()

        # Forward
        logits = self.model(input_tensor)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        # Backward on the chosen logit
        score = logits[0, class_idx]
        score.backward(retain_graph=False)

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not fire — is the target "
                               "layer actually used in the forward pass?")

        # Global-average-pool the gradients over spatial dims -> per-channel weights
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)        # (1, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)    # (1, 1, h, w)
        cam = F.relu(cam)                                              # only positive contributions

        # Upsample to input resolution and normalise to [0, 1]
        cam = F.interpolate(cam, size=input_tensor.shape[-2:],
                            mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        if was_training:
            self.model.train()
        return cam, class_idx

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    # context-manager sugar so notebooks can use `with GradCAM(...) as cam:`
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()


# ---------------------------------------------------------------------------
# ViT attention extraction
# ---------------------------------------------------------------------------

class ViTAttention:
    """Extract attention maps from a torchvision `vit_b_16` model.

    torchvision wraps each encoder block in
    `model.encoder.layers[i].self_attention`, which is an
    `nn.MultiheadAttention`. To pull per-head attention weights we
    monkey-patch the forward call of each `self_attention` to use
    `need_weights=True, average_attn_weights=False`. The patched module
    stashes the (B, H, N, N) attention tensor on itself so we can read
    it after a regular forward pass through the model.

    Two saliency maps are exposed:

      * `last_layer_cls()`  - attention from the [CLS] token to the 196
                               patch tokens in the LAST encoder layer,
                               averaged over heads.
      * `rollout()`          - attention rollout (Abnar & Zuidema 2020):
                               at each layer, A_hat = 0.5*A + 0.5*I,
                               normalised row-wise; the cumulative
                               product across all layers is then taken
                               and we read the [CLS] row.

    Both return a 14x14 numpy array normalised to [0, 1].
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.layers = list(model.encoder.layers)
        self._original_forwards = []
        self._install_hooks()

    # ---- monkey-patching --------------------------------------------------
    def _install_hooks(self) -> None:
        for blk in self.layers:
            attn = blk.self_attention
            attn._stored_weights = None  # type: ignore[attr-defined]
            self._original_forwards.append((attn, attn.forward))

            def make_forward(mod):
                orig = mod.forward
                def forward(query, key, value, **kwargs):
                    kwargs.pop("need_weights", None)
                    kwargs.pop("average_attn_weights", None)
                    out, weights = orig(query, key, value,
                                        need_weights=True,
                                        average_attn_weights=False,
                                        **kwargs)
                    mod._stored_weights = weights.detach()  # (B, H, N, N)
                    return out, weights
                return forward

            attn.forward = make_forward(attn)

    def remove(self) -> None:
        for mod, orig in self._original_forwards:
            mod.forward = orig
            if hasattr(mod, "_stored_weights"):
                del mod._stored_weights
        self._original_forwards = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()

    # ---- forward + readout ------------------------------------------------
    @torch.no_grad()
    def forward(self, input_tensor: torch.Tensor) -> int:
        """Run a forward pass, populate stored attention weights, and
        return the predicted class index."""
        was_training = self.model.training
        self.model.eval()
        logits = self.model(input_tensor)
        pred = int(logits.argmax(dim=1).item())
        if was_training:
            self.model.train()
        return pred

    def _stacked(self) -> torch.Tensor:
        """Returns the per-layer attention as a tensor (L, H, N, N)."""
        mats = []
        for blk in self.layers:
            w = blk.self_attention._stored_weights  # type: ignore[attr-defined]
            if w is None:
                raise RuntimeError("Attention weights missing — call "
                                   "ViTAttention.forward(x) first.")
            mats.append(w[0])  # drop batch dim -> (H, N, N)
        return torch.stack(mats, dim=0)  # (L, H, N, N)

    def last_layer_cls(self, grid: int = 14) -> np.ndarray:
        """[CLS]-row attention from the LAST encoder layer, head-averaged.

        Returns a normalised (grid, grid) array in [0, 1]. For ViT-B/16
        on 224x224 inputs there are 14x14 = 196 patches; `grid` should
        match the spatial layout (default 14)."""
        attn = self._stacked()[-1]               # (H, N, N)
        attn = attn.mean(dim=0)                  # (N, N) - average heads
        cls_to_patches = attn[0, 1:]             # drop [CLS]->[CLS]
        return self._to_grid(cls_to_patches, grid)

    def rollout(self, grid: int = 14,
                discard_ratio: float = 0.0) -> np.ndarray:
        """Attention rollout across all encoder layers.

        `discard_ratio` (in [0, 1)) optionally zeros the lowest-attention
        connections per layer before mixing in the residual identity,
        which can sharpen the resulting map. 0 = vanilla rollout.
        """
        attn = self._stacked()                   # (L, H, N, N)
        attn = attn.mean(dim=1)                  # (L, N, N) - head-average

        if discard_ratio > 0.0:
            flat = attn.flatten(1)
            k = int(flat.shape[-1] * discard_ratio)
            if k > 0:
                _, idx = flat.topk(k, largest=False)
                # zero the bottom-k connections per layer (but keep the
                # CLS->CLS self-attention so the rollout doesn't collapse)
                for i in range(flat.shape[0]):
                    flat[i, idx[i]] = 0.0
                attn = flat.view_as(attn)

        # Residual: A_hat = 0.5 * A + 0.5 * I, then row-normalise
        N = attn.shape[-1]
        eye = torch.eye(N, device=attn.device).expand_as(attn)
        a = 0.5 * attn + 0.5 * eye
        a = a / a.sum(dim=-1, keepdim=True)

        # Recursive product across layers
        roll = a[0]
        for i in range(1, a.shape[0]):
            roll = a[i] @ roll                   # (N, N)

        cls_to_patches = roll[0, 1:]             # drop [CLS]->[CLS]
        return self._to_grid(cls_to_patches, grid)

    # ---- helpers ----------------------------------------------------------
    @staticmethod
    def _to_grid(vec: torch.Tensor, grid: int) -> np.ndarray:
        if vec.numel() != grid * grid:
            # ViTs at other input sizes can have a different patch count
            grid = int(round(vec.numel() ** 0.5))
        m = vec.reshape(grid, grid).float().cpu().numpy()
        m = m - m.min()
        m = m / (m.max() + 1e-8)
        return m


# ---------------------------------------------------------------------------
# Convenience: produce a comparison figure for a single image
# ---------------------------------------------------------------------------

def explain_image(
    input_tensor: torch.Tensor,
    model_registry: dict,
    class_names: Sequence[str],
    true_label: Optional[int] = None,
    figsize: Tuple[float, float] = (16, 4),
    rollout_discard: float = 0.0,
    title: Optional[str] = None,
):
    """Generate a single comparison figure for one input image.

    `model_registry` is a dict like
        {'ResNet-18': model_r18, 'ResNet-50': model_r50, 'ViT-B/16': model_vit}
    Models are introspected by name; ResNet-* uses Grad-CAM on
    `model.layer4`, ViT-* uses attention rollout.

    Returns the matplotlib Figure.
    """
    if plt is None:
        raise ImportError("matplotlib is required for explain_image()")

    img = denormalize(input_tensor)
    panels: List[Tuple[str, np.ndarray, Optional[int]]] = [("Original", img, None)]

    for name, model in model_registry.items():
        device = next(model.parameters()).device
        x = input_tensor.to(device)
        if x.ndim == 3:
            x = x.unsqueeze(0)

        if "vit" in name.lower():
            with ViTAttention(model) as va:
                pred = va.forward(x)
                heat = va.rollout(discard_ratio=rollout_discard)
            label = f"{name} - rollout"
        else:
            target_layer = getattr(model, "layer4", None)
            if target_layer is None:
                # last child fallback
                target_layer = list(model.children())[-2]
            with GradCAM(model, target_layer=target_layer) as cam:
                heat, pred = cam(x.requires_grad_(True))
            label = f"{name} - Grad-CAM"

        panels.append((label, overlay_heatmap(img, heat), pred))

    fig, axes = plt.subplots(1, len(panels), figsize=figsize)
    for ax, (label, im, pred) in zip(axes, panels):
        ax.imshow(im)
        ax.set_axis_off()
        if pred is None:
            ax.set_title(label, fontsize=10)
        else:
            tag = class_names[pred]
            if true_label is not None:
                ok = "OK" if pred == true_label else "X"
                tag = f"{tag} ({ok})"
            ax.set_title(f"{label}\npred: {tag}", fontsize=10)
    if title:
        fig.suptitle(title, fontsize=12, y=1.02)
    fig.tight_layout()
    return fig
