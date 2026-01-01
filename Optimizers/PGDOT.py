#PGDOT [Guo et. al., (2022 or 2024)]


from __future__ import annotations
from typing import Iterable, Callable
import random
import torch

class PGDOT(torch.optim.Optimizer):
    """ Perturbed Gradient Descent Adapted to Occupation Time algorithm.

    Notes
    _____

    See [1] for algorithm details.

    .. [1] Guo, Xin, et al.
    "Escaping Saddle Points Efficiently with Occupation-Time-Adapted Perturbations."
    arXiv preprint arXiv:2005.04507 (2020).
    """

    def __init__(
            self,
            params: Iterable[torch.Tensor] | Iterable[dict],
            lr: float = 0.01,
            momentum: float = 0.0,
            g_thres: float = 0.1,
            t_thres: int = 10,
            t_count: int = 100,
            h: float = 0.04,
            alpha: float = 5.0,
            pert_norm: float = 0.01,
            rseed: int = 0,
    ) -> None:
        """
        Attributes
        __________
        params
            Iterable of parameters to optimize or dicts defining
            parameter groups.
        lr
            Learning rate.
        g_thres
            Gradient norm threshold.
        t_thres
            Minimum number of iterations between two
            consequitive perturbation steps.
        t_count
            Buffer size.
        h
            determines the size of interval for calculating
            occupation time.
        alpha
            The only parameter of the weight function w, which is defined as
            w(n) = 1 + n ** alpha.
        pert_norm
            Norm of the perturbation.
        """
        self.lr = lr
        self.momentum = momentum
        self.g_thres = g_thres
        self.t_thres = t_thres
        self.t_count = t_count
        self.h = h
        self.alpha = alpha
        self.pert_norm = pert_norm
        defaults = {}
        super(PGDOT, self).__init__(params, defaults)
        if len(self.param_groups) > 1:
            raise ValueError("PGD accepts only 1 parameter group.")
        self.params_numel = []
        for p in self.param_groups[0]["params"]:
            self.params_numel.append(torch.numel(p))
        self.d = sum(self.params_numel)
        random.seed(rseed)
        torch.manual_seed(rseed)
        self.device = self.param_groups[0]["params"][0].device

    def step(self, closure: Callable | None = None) -> None:
        """ Performing one step of the algorithm.

        Args
        ____
        closure
            A closure that reevaluates the model
            and returns the loss.
        """

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Initial state
        if not self.state:
            self.state["step"] = 0
            self.state["last_pert"] = None
            self.state["y"] = []
            self.state["buffer"] = []
            for p in self.param_groups[0]["params"]:
                self.state["y"].append(torch.zeros_like(p, device=self.device))
                self.state["buffer"].append(p.clone().detach().reshape(-1).unsqueeze(0))

        # Perturbation condition
        g_norm = 0
        for p in self.param_groups[0]["params"]:
            try:
                g_norm += p.grad.data.pow(2).sum()
            except:
                raise ValueError("Gradient is required for all parameters.")
        g_norm = g_norm ** 0.5
        pert_gap = self.t_thres + 1 if not self.state["last_pert"] else self.state["step"] - self.state["last_pert"]
        pert_cond = g_norm <= self.g_thres and pert_gap > self.t_thres

        # Apply perturbation or skip
        if pert_cond:
            for i, p in enumerate(self.param_groups[0]["params"]):
                if self.state["step"] == 0:
                    probs = 0.5 * torch.ones_like(p)
                    signs = 2 * torch.bernoulli(probs) - 1.0
                else:
                    p_flat = p.reshape(-1)
                    buffer = self.state["buffer"][i][:-1]
                    n_l = torch.sum((p_flat - self.h <= buffer) & (buffer <= p_flat), dim=0)
                    n_r = torch.sum((p_flat + self.h >= buffer) & (buffer > p_flat), dim=0)
                    probs = (n_l ** self.alpha + 1.0) / (n_l ** self.alpha + 1.0 + n_r ** self.alpha + 1.0)
                    signs = 2 * torch.bernoulli(probs.reshape(p.shape)) - 1.0
                pert = self.pert_norm / (self.d ** 0.5) * torch.rand(p.shape, device=self.device) * signs
                p.data.add_(pert)
            self.state["last_pert"] = self.state["step"]
        else:
            for i, p in enumerate(self.param_groups[0]["params"]):
                self.state["y"][i].mul_(self.momentum).add_(p.grad.data)
                p.data.add_(p.grad.data + self.momentum * self.state["y"][i], alpha=-self.lr)

        # Update state
        self.state["step"] += 1
        for i, p in enumerate(self.param_groups[0]["params"]):
            self.state["buffer"][i] = torch.cat(
                (self.state["buffer"][i], p.clone().detach().reshape(-1).unsqueeze(0)), dim=0)[-self.t_count-1:]

        return loss