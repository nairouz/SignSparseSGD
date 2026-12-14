"""Tensor-wise sparse sign updates for SignSparseSGD and DynSignSparseSGD."""

import torch
from torch import Tensor
from torch.optim import Optimizer
from typing import Iterable, Optional, Dict, Any


class SignSparseSGD(Optimizer):
    """Apply sign updates to a fixed or refreshed set of coordinates.

    For a parameter tensor with d entries, the sparse update selects
    k = max(1, floor(density_ratio * d)) coordinates. The default selection
    ranks the absolute values of the current gradient within each tensor.
    With zero weight decay, each selected coordinate i takes the step

        p[i] -= 0.1 * lr * sign(g[i])

    A fixed mask reuses the same coordinates with the current gradient signs.
    A dynamic mask with mask_refresh=1 recomputes the coordinates at every
    update. Both variants store indices and a step counter for each tensor.
    Neither accumulates first or second moments.

    Parameters
    ----------
    params : iterable
        Model parameters or PyTorch parameter-group dictionaries. The sparse
        branch uses flat views of the parameters and their dense gradients.
    lr : float, default 1e-3
        Base learning rate. The CLIP experiments use 1e-4, giving a sparse
        coordinate step of 1e-5 for a nonzero sign.
    density_ratio : float, default 1e-3
        Fraction of coordinates to select per tensor before rounding.
    weight_decay : float, default 0.0
        Add weight_decay * p to the gradient before taking its sign.
        Sparse selection uses the original gradient magnitudes.
    static_mask : bool, default True
        True fixes the first support for each tensor (SignSparseSGD).
        False enables support refresh (DynSignSparseSGD).
    sparse_mode : {"topk", "random"}, default "topk"
        Select the largest absolute gradients or sample without replacement.
    mask_refresh : int, default 1
        For dynamic selection, initialize at the first update and refresh
        whenever the tensor's update count is divisible by this interval.
    dense : bool, default False
        A dense group applies a sign step of size lr to all coordinates.

    Examples
    --------
    >>> p = torch.nn.Parameter(torch.zeros(3))
    >>> opt = SignSparseSGD([p], lr=1e-4, density_ratio=0.5, static_mask=False)
    >>> p.grad = torch.tensor([-2.0, 1.0, 3.0])
    >>> opt.step()
    >>> opt.state[p]["mask"].tolist()
    [2]
    >>> torch.testing.assert_close(p.detach(), torch.tensor([0.0, 0.0, -1e-5]))
    """

    def __init__(
        self,
        params: Iterable,
        *,
        lr: float = 1e-3,
        density_ratio: float = 1e-3,
        weight_decay: float = 0.0,
        static_mask: bool = True,
        sparse_mode: str = "topk",
        mask_refresh: int = 1,
        dense: bool = False
    ):
        if mask_refresh < 1:
            raise ValueError("mask_refresh must be a positive integer")
        if not (lr > 0):
            raise ValueError("lr must be positive")
        if not (0.0 < density_ratio <= 1.0):
            raise ValueError("density_ratio must be in (0, 1]")
        if weight_decay < 0.0:
            raise ValueError("weight_decay must be ≥ 0")
        if sparse_mode not in {"topk", "random"}:
            raise ValueError("sparse_mode must be 'topk' or 'random'")

        defaults = dict(
            lr=lr,
            density_ratio=density_ratio,
            weight_decay=weight_decay,
            static_mask=static_mask,
            sparse_mode=sparse_mode,
            mask_refresh=mask_refresh,
            dense=dense
        )
        super().__init__(params, defaults)

    @staticmethod
    @torch.no_grad()
    def _dense_step(p: Tensor, g: Tensor, lr: float, wd: float):
        """Apply the optional full-rate dense update in place."""
        if wd:
            g.add_(p, alpha=wd)
        g.sign_()
        p.add_(g, alpha=-lr)

    @staticmethod
    def _select_mask(g_flat: Tensor, k: int, mode: str) -> Tensor:
        """Return k flat indices. The state stores indices instead of a dense mask."""
        if mode == "topk":
            buf = g_flat.clone().abs_()
            _, idx = torch.topk(buf, k)
            del buf
            return idx
        return torch.randperm(g_flat.numel(), device=g_flat.device)[:k]

    @torch.no_grad()
    def step(self, closure: Optional[Any] = None):
        """Update tensors with gradients and clear their gradient fields.

        A missing gradient leaves the tensor's support and counter unchanged.
        If provided, closure runs once with gradients enabled and returns the
        loss. Without a closure, the caller computes gradients before step().
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            dr, static = group["density_ratio"], group["static_mask"]
            mode, dense_flag = group["sparse_mode"], group["dense"]
            refresh = group["mask_refresh"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("SignSparseSGD expects dense grads")
                g = p.grad

                if dense_flag:
                    self._dense_step(p.data, g, lr, wd)
                    p.grad = None
                    continue

                # Each tensor receives its own quota, including small bias vectors.
                k = max(1, int(p.numel() * dr))
                state: Dict[str, Any] = self.state[p]
                step_cnt = state.get("step_cnt", 0) + 1
                state["step_cnt"] = step_cnt
                need_new_mask = (("mask" not in state) or (not static and step_cnt % refresh == 0))
                if need_new_mask:
                    state["mask"] = self._select_mask(g.view(-1), k, mode)
                mask = state["mask"]
                # Reuse only the indices. Gather fresh values even for a fixed support.
                g_vals = g.view(-1).index_select(0, mask)
                if wd:
                    g_vals.add_(p.data.view(-1).index_select(0, mask), alpha=wd)
                g_vals.sign_()
                # The paper uses alpha = 0.1 in the signed sparse step lambda = alpha * lr.
                p.data.view(-1).index_add_(0, mask, g_vals, alpha=-lr*0.1)
                p.grad = None
                del g_vals

        return loss
