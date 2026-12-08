"""Project-owned saved-mask labels and MANGO feature-centre ignore adapter.

No upstream PatchNCE implementation is vendored. Inject its criterion and,
optionally, the torch module. Label0 means valid non-cavity, not certified pure
grass; label1 means visible cavity;255 is ignored, not a third semantic class.
Feature receptive fields can still include neighbouring invalid pixels.
"""

import copy
import numpy as np

IGNORE_LABEL = 255
CONTRACT = {
    "version": "visible-divot-valid-nonV-ignore255/v1",
    "classes": {"0": "valid non-cavity; not certified pure grass", "1": "visible cavity"},
    "ignore": 255,
    "scope": "Filter sampled feature centres from modified PatchNCE and decoder intra-NCE",
    "limitation": "This does not mask the image or neighbouring receptive-field context",
    "all_valid_path": "Call the original criterion with identical tensors and options",
}


def source_labels(primary, valid):
    """Map frozen uint8 native400 P/V masks to uint8 labels0/1/255, immutably."""
    for value, name in ((primary, "primary"), (valid, "valid")):
        if not isinstance(value, np.ndarray) or value.dtype != np.uint8 or value.shape != (400, 400):
            raise ValueError(name + " must be a saved uint8 native400 mask")
        if not np.all((value == 0) | (value == 255)):
            raise ValueError(name + " must contain only0 and255")
    p, v = primary != 0, valid != 0
    if np.any(p & ~v):
        raise ValueError("Positive target must be valid")
    result = np.full(primary.shape, IGNORE_LABEL, dtype=np.uint8)
    result[v] = 0
    result[p] = 1
    return result


def wrap_criterion(original, torch_module=None):
    """Wrap the shared criterion BEFORE data-dependent initialization.

    Apply this once to the model's single criterion used by source encoder
    PatchNCE and decoder intra-NCE. Target calls with seg_id=None pass through.
    The private options copy prevents temporary retained-count changes from
    altering model.opt/netF's declared256-feature sampling budget. This is the
    archived batch-one filtering algorithm; it is not generalized to batches.
    """
    if torch_module is None:
        import torch as torch_module
    if hasattr(original, "_mown_ignore_wrapper"):
        raise ValueError("Criterion already wrapped")
    original.opt = copy.copy(original.opt)

    class IgnoreInvalidFeatureCentres(torch_module.nn.Module):
        _mown_ignore_wrapper = True

        def __init__(self):
            super().__init__()
            self.original = original
            self.calls = self.filtered_calls = self.ignored_feature_centres = 0
            self.minimum_retained = None

        def forward(self, feat_q, feat_k, seg_id=None, **kwargs):
            self.calls += 1
            if seg_id is None:
                return self.original(feat_q, feat_k, seg_id=None, **kwargs)
            labels = seg_id.reshape(-1)
            if feat_q.ndim != 2 or feat_k.shape != feat_q.shape or labels.numel() != feat_q.shape[0]:
                raise ValueError("Unexpected MANGO feature/label geometry")
            if not bool(((labels == 0) | (labels == 1) | (labels == IGNORE_LABEL)).all()):
                raise ValueError("Undeclared MANGO semantic class")
            keep = labels != IGNORE_LABEL
            retained = int(keep.sum().item())
            self.minimum_retained = retained if self.minimum_retained is None else min(self.minimum_retained, retained)
            if retained == labels.numel():
                return self.original(feat_q, feat_k, seg_id=seg_id, **kwargs)
            if retained < 2:
                raise ValueError("Fewer than two valid MANGO feature samples")
            if int(getattr(self.original.opt, "batch_size", 1)) != 1:
                raise ValueError("Ignored-feature protocol is declared only for batch size1")
            declared = self.original.opt.num_patches
            if labels.numel() != declared:
                raise ValueError("Unexpected upstream MANGO sampling budget")
            self.filtered_calls += 1
            self.ignored_feature_centres += labels.numel() - retained
            try:
                self.original.opt.num_patches = retained
                return self.original(feat_q[keep], feat_k[keep], seg_id=labels[keep], **kwargs)
            finally:
                self.original.opt.num_patches = declared

        def proof(self):
            return {"contract": CONTRACT, "calls": self.calls, "filtered_calls": self.filtered_calls,
                    "ignored_feature_centres": self.ignored_feature_centres,
                    "minimum_retained": self.minimum_retained,
                    "sampling_budget_restored": True, "ignore_is_not_a_semantic_class": True}

    return IgnoreInvalidFeatureCentres()
