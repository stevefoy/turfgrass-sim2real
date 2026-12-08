"""Project losses used by the audited native-400 CycleGAN experiment.

These are soft training penalties, not a forward/export pixel lock. Inputs to
the tensor functions are NCHW RGB tensors normalized to [-1, 1]. OpenCV is only
needed to reproduce the saved elliptical mask construction; PyTorch is only
needed when evaluating differentiable losses. No network is constructed here.
"""

import numpy as np


WEIGHTS = {"cycle": 10.0, "identity": 5.0, "divot_rgb": 10.0, "divot_sobel": 5.0}


def preservation_masks(primary, valid):
    """Return the exact RGB-support and boundary-support boolean arrays.

    ``primary`` is the visible divot/cavity mask P and ``valid`` is V, both
    native uint8 0/255 masks. The archived training formulation is:
    RGB = dilate_ellipse7(P) & V;
    edge = (dilate_ellipse11(P) & ~erode_ellipse11(P)) & V.
    Invalid fringe is excluded. This deliberately does not substitute the later
    P|~V formulation used in a separate preservation ablation.
    """
    import cv2

    for name, value in (("primary", primary), ("valid", valid)):
        if not isinstance(value, np.ndarray) or value.dtype != np.uint8:
            raise ValueError(name + " must be a uint8 array")
        if value.ndim != 2 or not np.all((value == 0) | (value == 255)):
            raise ValueError(name + " must be a binary 0/255 image")
    if primary.shape != valid.shape:
        raise ValueError("Mask geometries differ")
    p = (primary > 0).astype(np.uint8)
    v = valid > 0
    kernel_rgb = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    kernel_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    core = (cv2.dilate(p, kernel_rgb) > 0) & v
    boundary = ((cv2.dilate(p, kernel_edge) > 0)
                & (cv2.erode(p, kernel_edge) == 0)) & v
    return core, boundary


def masked_l1(a, b, mask):
    """Archived channel-normalized masked L1; an empty support returns zero.

    ``mask`` must be N1HW, with values zero or one and the same batch/spatial
    dimensions as ``a``/``b``. The denominator is shared across the batch,
    exactly as in the original batch-one trainer.
    """
    if a.shape != b.shape or a.ndim != 4:
        raise ValueError("Expected matching NCHW tensors")
    if (mask.ndim != 4 or mask.shape[1] != 1 or mask.shape[0] != a.shape[0]
            or mask.shape[2:] != a.shape[2:]):
        raise ValueError("Expected an aligned N1HW mask")
    return ((a - b).abs() * mask).sum() / (mask.sum() * a.shape[1]).clamp_min(1.0)


def sobel_luma(rgb):
    """Two signed Sobel channels: Rec.601 luma, kernels /8, reflection pad1."""
    import torch.nn.functional as functional

    if rgb.ndim != 4 or rgb.shape[1] != 3 or min(rgb.shape[-2:]) < 2:
        raise ValueError("Expected N3HW RGB with spatial dimensions at least2")
    grey = (rgb * rgb.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1, keepdim=True)
    kernels = rgb.new_tensor([
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
    ])[:, None] / 8
    return functional.conv2d(functional.pad(grey, (1, 1, 1, 1), mode="reflect"), kernels)


def preservation_loss(fake_b, source_a, core, boundary):
    """Return unweighted RGB/Sobel penalties and their 10/5 weighted sum."""
    rgb = masked_l1(fake_b, source_a, core)
    edge = masked_l1(sobel_luma(fake_b), sobel_luma(source_a), boundary)
    return {"divot_rgb": rgb, "divot_sobel": edge,
            "weighted": WEIGHTS["divot_rgb"] * rgb + WEIGHTS["divot_sobel"] * edge}


def generator_loss(source_a, real_b, fake_b, fake_a, cycle_a, cycle_b,
                   identity_a, identity_b, score_fake_b, score_fake_a,
                   core, boundary):
    """Exact constrained generator objective for both CycleGAN directions.

    A=synthetic, B=real; identity_a=G_BA(A), identity_b=G_AB(B).
    Scores must be linear discriminator outputs, without a sigmoid. Divot
    penalties apply only to G_AB(A). All returned values retain gradients.
    """
    adversarial = (score_fake_b - 1).square().mean() + (score_fake_a - 1).square().mean()
    cycle = (cycle_a - source_a).abs().mean() + (cycle_b - real_b).abs().mean()
    identity = (identity_a - source_a).abs().mean() + (identity_b - real_b).abs().mean()
    preserve = preservation_loss(fake_b, source_a, core, boundary)
    total = adversarial + WEIGHTS["cycle"] * cycle + WEIGHTS["identity"] * identity + preserve["weighted"]
    return {"total": total, "adversarial": adversarial, "cycle": cycle,
            "identity": identity, "divot_rgb": preserve["divot_rgb"],
            "divot_sobel": preserve["divot_sobel"]}


def discriminator_loss(score_real_a, score_pooled_fake_a, score_real_b, score_pooled_fake_b):
    """Exact joint LSGAN D objective; caller supplies detached replay-pool fakes."""
    return 0.5 * ((score_real_a - 1).square().mean() + score_pooled_fake_a.square().mean()
                  + (score_real_b - 1).square().mean() + score_pooled_fake_b.square().mean())
